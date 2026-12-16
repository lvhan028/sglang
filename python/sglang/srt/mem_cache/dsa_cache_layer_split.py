# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Layer-sharded DSA KV cache pool for context-parallel prefill.

``LayerSplitDSATokenToKVPool`` splits the DSA (DeepSeek Sparse Attention) GPU
KV/indexer cache layers across context-parallel (CP) ranks so that each rank
only materializes the layers it owns, reducing per-rank KV memory. When a rank
needs to read a layer it does not own, the owning rank broadcasts that layer's
buffer into a small per-rank remote scratch buffer.

This subclass keeps the core ``KVCache`` / ``MLATokenToKVPool`` /
``DSATokenToKVPool`` pools untouched: all sharding, broadcast, and remote-scratch
bookkeeping lives here. Layer split is only ever enabled for DSA MLA models on
PD prefill workers under prefill-CP (see
``sglang.srt.layers.cp.utils.is_glm_dsa_cache_layer_split_enabled``).
"""

from __future__ import annotations

import ctypes
import logging
import os
import weakref
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch
import torch.distributed as dist

from sglang.kernels.ops.kvcache import dsa_index_k_cache
from sglang.kernels.ops.kvcache.dsa_rows import copy_active_rows
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    get_tensor_size_bytes,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import LayerDoneCounter

logger = logging.getLogger(__name__)

# Cap per-tile staging buffer allocation (4096 pages @ 64 tok/page = 256k tokens
# -> ~33 MiB Index-K + ~144 MiB MLA-KV = ~177 MiB/rank) so large multi-request
# warm batches cannot silently grow unbounded off-budget staging memory.
_DEFAULT_MAX_STAGING_PAGES = 4096


def _record_stream_if_supported(tensor: Optional[torch.Tensor], stream) -> None:
    if (
        tensor is None
        or stream is None
        or not tensor.is_cuda
        or not hasattr(stream, "cuda_stream")
    ):
        return
    tensor.record_stream(stream)


def _is_native_layer_done_counter(counter) -> bool:
    """True only for SGLang's CUDA-event ``LayerDoneCounter`` (not CPU-future
    or external-linker / FlexKV counters that may invoke collectives inside
    ``wait_until``)."""
    if counter is None:
        return False
    from sglang.srt.managers.cache_controller import LayerDoneCounter

    return isinstance(counter, LayerDoneCounter)


def _is_device_stream_capturing(device_module) -> bool:
    if device_module is None:
        return False
    if device_module is torch.cuda and not torch.cuda.is_available():
        return False
    fn = getattr(device_module, "is_current_stream_capturing", None)
    return bool(fn()) if fn is not None else False


def _coalesce_sorted_page_runs_np(pages: np.ndarray) -> list[tuple[int, int]]:
    """Coalesce a sorted unique 1D int64 numpy array into ``(start_page, num_pages)`` runs."""
    if pages.size == 0:
        return []
    if pages.size == 1:
        return [(int(pages[0]), 1)]
    diffs = np.diff(pages)
    breaks = np.flatnonzero(diffs != 1)
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks + 1
    ends[:-1] = breaks + 1
    ends[-1] = pages.size
    return [
        (int(pages[s]), int(e - s))
        for s, e in zip(starts.tolist(), ends.tolist())
    ]


def _coalesce_sorted_page_runs(page_ids: torch.Tensor) -> list[tuple[int, int]]:
    """Coalesce a sorted 1D tensor of physical page IDs into ``(start_page, num_pages)`` runs."""
    if page_ids.numel() == 0:
        return []
    pages = page_ids.detach().cpu().numpy().astype(np.int64, copy=False)
    if pages.size > 1 and not bool(np.all(pages[1:] > pages[:-1])):
        pages = np.unique(pages)
    return _coalesce_sorted_page_runs_np(pages)


def _close_ipc_handles(opened_bases: list[int]) -> None:
    if not opened_bases:
        return
    try:
        from cuda.bindings import driver as drv
    except Exception:
        opened_bases.clear()
        return
    for base in opened_bases:
        try:
            drv.cuIpcCloseMemHandle(base)
        except Exception:
            pass
    opened_bases.clear()


def _cu_memcpy_dtod_async(
    dst_ptr: int, src_ptr: int, nbytes: int, stream=None
) -> None:
    from cuda.bindings import driver as drv

    if nbytes <= 0:
        return
    stream_handle = (
        stream.cuda_stream
        if stream is not None and hasattr(stream, "cuda_stream")
        else torch.cuda.current_stream().cuda_stream
    )
    res = drv.cuMemcpyDtoDAsync(dst_ptr, src_ptr, nbytes, stream_handle)
    err = res[0] if isinstance(res, tuple) else res
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemcpyDtoDAsync failed: {err}")


class LayerSplitIndexKeyCache(IndexKeyCache):
    def __init__(self, pool: LayerSplitDSATokenToKVPool, index_buf_size: int):
        super().__init__(pool, index_buf_size)
        num_pages = (index_buf_size + pool.page_size + 1) // pool.page_size
        with (
            torch.cuda.use_mem_pool(pool.custom_mem_pool)
            if pool.custom_mem_pool
            else nullcontext()
        ):
            self.remote_buffer = torch.empty(
                self._buffer_shape(num_pages),
                dtype=pool.index_k_with_scale_buffer_dtype,
                device=pool.device,
            )
        self.remote_layer_id: Optional[int] = None
        self.pending_remote_layer_id: Optional[int] = None
        self.pending_remote_broadcast: bool = False
        self._prefetch_done_event = None
        self._index_staging_buf: Optional[torch.Tensor] = None

    def _layer_num_pages(self, layer_idx: int, num_pages: int) -> int:
        layer_id = self.pool.start_layer + layer_idx
        if not self.pool._is_layer_owned(layer_id):
            return 0
        return super()._layer_num_pages(layer_idx, num_pages)

    def clear(self) -> None:
        self._finalize_pending_broadcast(set_remote_layer_id=False)
        super().clear()
        del self.remote_buffer
        self.remote_layer_id = None
        self._prefetch_done_event = None
        self._index_staging_buf = None

    def _get_staging(self, num_pages: int) -> torch.Tensor:
        page_bytes = self.remote_buffer.shape[1]
        if (
            self._index_staging_buf is None
            or self._index_staging_buf.shape[0] < num_pages
        ):
            self._index_staging_buf = torch.empty(
                (num_pages, page_bytes),
                dtype=self.remote_buffer.dtype,
                device=self.remote_buffer.device,
            )
        return self._index_staging_buf[:num_pages]

    def _index_active_pages_compatible(self) -> bool:
        return (
            getattr(self.pool, "index_page_size", self.pool.page_size)
            == self.pool.page_size
        )

    def _broadcast_index_pages_from_owner(
        self,
        layer_id: int,
        page_ids: torch.Tensor,
        *,
        use_layer_broadcast_comm: bool,
        stream=None,
    ) -> None:
        n_pages = int(page_ids.numel())
        if n_pages == 0:
            return
        if page_ids.device != self.remote_buffer.device:
            if page_ids.device.type == "cpu" and self.remote_buffer.is_cuda:
                page_ids = page_ids.pin_memory()
            page_ids = page_ids.to(
                device=self.remote_buffer.device, dtype=torch.long, non_blocking=True
            )
        local_idx = self.pool._local_layer_idx(layer_id)
        if not self.pool._should_allocate_index_layer(local_idx):
            return
        is_owned = self.pool._is_layer_owned(layer_id)
        owner_rank = self.pool._get_layer_owner_rank(layer_id)
        max_tile = max(
            1, int(getattr(self.pool, "_max_staging_pages", _DEFAULT_MAX_STAGING_PAGES))
        )
        tile_pages = min(n_pages, max_tile)
        staging_full = self._get_staging(tile_pages)
        _record_stream_if_supported(page_ids, stream)
        _record_stream_if_supported(staging_full, stream)
        for start in range(0, n_pages, tile_pages):
            end = min(start + tile_pages, n_pages)
            tile_ids = page_ids[start:end]
            staging = staging_full[: end - start]
            if is_owned:
                if not copy_active_rows(
                    self.buffer[local_idx], tile_ids, staging, pack=True
                ):
                    torch.index_select(
                        self.buffer[local_idx], 0, tile_ids.long(), out=staging
                    )
            self.pool._broadcast_raw_tensor(
                staging,
                owner_rank,
                use_layer_broadcast_comm=use_layer_broadcast_comm,
            )
            if not is_owned:
                if not copy_active_rows(
                    self.remote_buffer, tile_ids, staging, pack=False
                ):
                    self.remote_buffer.index_copy_(0, tile_ids.long(), staging)

    def _finalize_pending_broadcast(
        self, *, set_remote_layer_id: bool = True
    ) -> None:
        if not self.pending_remote_broadcast:
            return
        if self._prefetch_done_event is not None:
            self.pool.device_module.current_stream().wait_event(
                self._prefetch_done_event
            )
        elif self.pool.kv_broadcast_stream is not None:
            self.pool.device_module.current_stream().wait_stream(
                self.pool.kv_broadcast_stream
            )
        self.pending_remote_broadcast = False
        if not getattr(self.pool, "pending_remote_kv_broadcast", False):
            self.pool._pending_uses_nccl_broadcast = False
        if set_remote_layer_id and self.pending_remote_layer_id is not None:
            self.remote_layer_id = self.pending_remote_layer_id
        self.pending_remote_layer_id = None

    def prefetch_buffer(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
    ) -> None:
        """Kick off an async owner-broadcast of ``layer_id``'s cached prefix Index-K.

        Runs ahead of the DSA layer (overlapped with preceding KDA layers on
        hybrid models) on ``kv_broadcast_stream`` and records a per-index
        completion event so the Indexer only waits for Index-K while latent-KV
        prefetch continues streaming in parallel. On a cold first chunk
        (``_active_prefix_page_ids`` empty), 0 bytes are broadcast and newly
        extended tokens are written directly into ``remote_buffer`` via
        ``prepare_write_buffer``.
        """
        if _is_device_stream_capturing(getattr(self.pool, "device_module", None)):
            return
        if self.remote_layer_id == layer_id:
            return
        if self.pending_remote_broadcast:
            if self.pending_remote_layer_id == layer_id:
                return
            self._finalize_pending_broadcast(set_remote_layer_id=False)

        local_idx = self.pool._local_layer_idx(layer_id)
        if not self.pool._should_allocate_index_layer(local_idx):
            self.remote_layer_id = layer_id
            return
        if not self._index_active_pages_compatible():
            return
        prefix_pages = getattr(self.pool, "_active_prefix_page_ids", None)
        if prefix_pages is None:
            return
        if prefix_pages.numel() == 0:
            self.remote_layer_id = layer_id
            return

        broadcast_stream = getattr(self.pool, "kv_broadcast_stream", None)
        if self.pool.can_zero_sm_prefetch_current_batch(layer_transfer_counter):
            self.pool._prefetch_via_dma(
                layer_id,
                prefix_pages,
                layer_transfer_counter=layer_transfer_counter,
                layer_transfer_idx=layer_transfer_idx,
                include_kv=False,
            )
            return

        effective_counter = (
            layer_transfer_counter
            if layer_transfer_counter is not None
            else getattr(self.pool, "layer_transfer_counter", None)
        )
        effective_idx = (
            layer_transfer_idx if layer_transfer_idx is not None else local_idx
        )
        prefix_pages_gpu = self.pool._get_prefix_page_ids_gpu(prefix_pages)
        if self.pool.layer_broadcast_comm is None or broadcast_stream is None:
            if effective_counter is not None:
                effective_counter.wait_until(effective_idx)
            self._broadcast_index_pages_from_owner(
                layer_id, prefix_pages_gpu, use_layer_broadcast_comm=True
            )
            self.remote_layer_id = layer_id
            return

        broadcast_stream.wait_stream(self.pool.device_module.current_stream())
        with self.pool.device_module.stream(broadcast_stream):
            if effective_counter is not None:
                effective_counter.wait_until(effective_idx)
            self._broadcast_index_pages_from_owner(
                layer_id,
                prefix_pages_gpu,
                use_layer_broadcast_comm=True,
                stream=broadcast_stream,
            )
            if self._prefetch_done_event is None and hasattr(
                self.pool.device_module, "Event"
            ):
                self._prefetch_done_event = self.pool.device_module.Event()
            if self._prefetch_done_event is not None:
                self._prefetch_done_event.record(broadcast_stream)
        self.pending_remote_layer_id = layer_id
        self.pending_remote_broadcast = True
        self.pool._pending_uses_nccl_broadcast = True

    def prepare_write_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        """Return the writable kernel-view buffer for newly extended Index-K.

        Inside an active-page extend scope where ``layer_id``'s prefix pages
        were prefetched, non-owner ranks write their already CP-gathered keys
        directly into ``remote_buffer``, eliminating any post-store broadcast.
        """
        local_idx = self.pool._local_layer_idx(layer_id)
        if not self.pool._should_allocate_index_layer(local_idx):
            return
        is_owned = self.pool._is_layer_owned(layer_id)
        if (
            self._index_active_pages_compatible()
            and getattr(self.pool, "_active_prefix_page_ids", None) is not None
        ):
            if self.pending_remote_layer_id == layer_id:
                self._finalize_pending_broadcast(set_remote_layer_id=True)
            if is_owned:
                return self._kernel_view(self.buffer[local_idx])
            if self.remote_layer_id == layer_id:
                return self._kernel_view(self.remote_buffer)
            return None

        self.invalidate(layer_id)
        if is_owned:
            return self._kernel_view(self.buffer[local_idx])
        return None

    def move(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        if tgt_loc.numel() == 0:
            return
        tgt_loc_flat = tgt_loc.view(-1).long()
        src_loc_flat = src_loc.view(-1).long()
        for index_k in self.buffer:
            if index_k.shape[0] != 0:
                index_k[tgt_loc_flat] = index_k[src_loc_flat]

    def get_buffer(self, layer_id: int) -> torch.Tensor:
        if self.pool.layer_transfer_counter is not None:
            self.pool.layer_transfer_counter.wait_until(
                layer_id - self.pool.start_layer
            )
        return self.get_broadcastable_buffer(layer_id)

    def get_k_and_scale(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        buf = self.get_buffer(layer_id)
        self.pool.prefetch_kv_buffer(layer_id)
        return dsa_index_k_cache.GetKAndS.execute(
            self.pool,
            buf,
            page_indices=page_indices,
            seq_len_tensor=seq_len_tensor,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )

    def store_quantized(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        buf = self.prepare_write_buffer(layer_id)
        if buf is None:
            return
        dsa_index_k_cache.SetKAndS.execute(
            pool=self.pool,
            buf=buf,
            loc=loc,
            index_k=index_k,
            index_k_scale=index_k_scale,
        )

    def invalidate(self, layer_id: int) -> None:
        if self.pending_remote_layer_id == layer_id:
            self._finalize_pending_broadcast(set_remote_layer_id=False)
        if self.remote_layer_id == layer_id:
            self.remote_layer_id = None

    def get_broadcastable_buffer(self, layer_id: int) -> torch.Tensor:
        local_idx = layer_id - self.pool.start_layer
        is_owned = self.pool._is_layer_owned(layer_id)
        if not self.pool._should_allocate_index_layer(local_idx):
            self.remote_layer_id = layer_id
            return self._kernel_view(
                self.buffer[local_idx] if is_owned else self.remote_buffer
            )
        if self.pending_remote_broadcast:
            self._finalize_pending_broadcast(
                set_remote_layer_id=self.pending_remote_layer_id == layer_id
            )
        if self.remote_layer_id != layer_id:
            active_pages = (
                self.pool._get_active_page_ids()
                if self._index_active_pages_compatible()
                else None
            )
            if active_pages is not None:
                self._broadcast_index_pages_from_owner(
                    layer_id, active_pages, use_layer_broadcast_comm=False
                )
            else:
                src_tensor = self.buffer[local_idx] if is_owned else None
                self.pool._broadcast_tensor_from_owner(
                    self.remote_buffer,
                    layer_id,
                    src_tensor=src_tensor,
                )
            self.remote_layer_id = layer_id
        return self._kernel_view(
            self.buffer[local_idx] if is_owned else self.remote_buffer
        )

    def state_buf_infos(self):
        owned_layer_ids = [
            i
            for i in range(self.pool.layer_num)
            if self.pool._is_layer_owned(self.pool.start_layer + i)
        ]
        data_ptrs = [self.buffer[i].data_ptr() for i in owned_layer_ids]
        data_lens = [self.buffer[i].nbytes for i in owned_layer_ids]
        item_lens = [self._item_len(i) for i in owned_layer_ids]
        return data_ptrs, data_lens, item_lens

    def cpu_copy(self, indices):
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        index_k_cpu = []
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for layer_id in range(self.pool.layer_num):
            index_k_cpu.append([])
            if self.buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = self.buffer[layer_id][chunk_page_indices].to(
                    "cpu", non_blocking=True
                )
                index_k_cpu[-1].append(idx_cpu)
        torch.cuda.synchronize()
        return index_k_cpu

    def load_cpu_copy(self, index_k_cpu, indices) -> None:
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for layer_id in range(self.pool.layer_num):
            if self.buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = index_k_cpu[layer_id][i // page_chunk_size]
                assert idx_cpu.shape[0] == len(chunk_page_indices)
                idx_chunk = idx_cpu.to(self.buffer[layer_id].device, non_blocking=True)
                self.buffer[layer_id][chunk_page_indices] = idx_chunk
        torch.cuda.synchronize()


class LayerSplitDSATokenToKVPool(DSATokenToKVPool):
    """DSA KV pool that shards layers across CP ranks with owner-broadcast reads."""

    def __init__(
        self,
        *args,
        layer_shard_rank: int,
        layer_shard_size: int,
        **kwargs,
    ):
        assert layer_shard_rank is not None and layer_shard_size > 1, (
            "LayerSplitDSATokenToKVPool requires layer_shard_size > 1"
        )
        self.layer_shard_rank = layer_shard_rank
        self.layer_shard_size = layer_shard_size
        self.layer_shard_enabled = True
        self.layer_broadcast_comm = None
        self.uses_zero_sm_prefetch: bool = False
        self._direct_dma_ready: bool = False
        self._parent_has_layer_transfer_counter: bool = False
        self._parent_counter_is_native: bool = True
        self._parent_layer_transfer_counter: Optional[LayerDoneCounter] = None
        self._pending_uses_nccl_broadcast: bool = False
        self._ipc_opened_bases: list[int] = []
        self._remote_kv_ptrs: dict[int, int] = {}
        self._remote_idx_ptrs: dict[int, int] = {}
        self._kv_page_stride_bytes: int = 0
        self._idx_page_stride_bytes: int = 0
        self._dma_memcpy_fn = _cu_memcpy_dtod_async
        self._active_prefix_page_ids: Optional[torch.Tensor] = None
        self._active_prefix_page_ids_gpu: Optional[torch.Tensor] = None
        self._active_prefix_page_runs: Optional[list[tuple[int, int]]] = None
        self._active_page_ids: Optional[torch.Tensor] = None
        self._active_page_ids_resolver: Optional[
            Callable[[], Optional[torch.Tensor]]
        ] = None
        self._kv_staging_buf: Optional[torch.Tensor] = None
        self._max_staging_pages: int = _DEFAULT_MAX_STAGING_PAGES
        self._page_plan_stream = None
        self._page_plan_done_event = None
        self._page_plan_pinned: Optional[torch.Tensor] = None
        self._page_plan_gpu_scratch: Optional[torch.Tensor] = None
        super().__init__(*args, **kwargs)
        # First global layer index owned by this rank (used by PD transfer to
        # label the contiguous owned-buffer range).
        my_start, _ = self._owned_local_layer_range()
        self.layer_shard_start = self.start_layer + my_start
        # Map peer CP ranks' owned KV & Index-K buffers once both buffers exist.
        self._init_layer_dma_ipc()
        # Pre-allocate page-plan stream and tiny (256 KB) pinned+GPU scratch
        # buffers at init so the first serving request never triggers a
        # stream-synchronizing cudaHostAlloc/cudaMalloc on plan_stream.
        if (
            self.layer_shard_enabled
            and torch.cuda.is_available()
            and torch.device(self.device).type == "cuda"
        ):
            self._get_page_plan_resources()
            self._get_page_plan_pinned(65536, torch.int32)
            self._get_page_plan_gpu_scratch(65536, torch.int32)

    # ---- layer ownership helpers ------------------------------------------

    def _local_layer_idx(self, layer_id: int) -> int:
        return layer_id - self.start_layer

    def _owned_local_layer_range(self) -> tuple[int, int]:
        return get_layer_shard_range(
            self.layer_shard_rank, self.layer_shard_size, self.layer_num
        )

    def _is_layer_owned(self, layer_id: int) -> bool:
        local_idx = self._local_layer_idx(layer_id)
        owned_start, owned_end = self._owned_local_layer_range()
        return owned_start <= local_idx < owned_end

    def _get_layer_owner_rank(self, layer_id: int) -> int:
        return get_layer_owner(
            self._local_layer_idx(layer_id), self.layer_shard_size, self.layer_num
        )

    def _log_layer_shard_plan(self) -> None:
        partitions = []
        for rank in range(self.layer_shard_size):
            st, ed = get_layer_shard_range(rank, self.layer_shard_size, self.layer_num)
            partitions.append(f"r{rank}:[{st},{ed})")
        my_start, my_end = self._owned_local_layer_range()
        logger.info(
            "Layer shard plan (continuous): "
            f"layer_num={self.layer_num}, shard_size={self.layer_shard_size}, "
            f"rank={self.layer_shard_rank}, local=[{my_start},{my_end}), "
            f"global=[{self.start_layer + my_start},{self.start_layer + my_end}), "
            f"partitions={'; '.join(partitions)}"
        )

    # ---- broadcast plumbing -----------------------------------------------

    def _init_layer_broadcast_comm(self) -> None:
        if self.layer_broadcast_comm is not None:
            return
        cp_group = get_parallel().attn_cp_group
        if cp_group.world_size <= 1 or cp_group.get_available_pynccl_comm() is None:
            return

        from sglang.srt.distributed.device_communicators.pynccl import (
            PyNcclCommunicator,
        )

        layer_broadcast_comm = PyNcclCommunicator(
            group=cp_group.cpu_group,
            device=cp_group.device,
        )
        if not layer_broadcast_comm.available:
            return
        self.layer_broadcast_comm = layer_broadcast_comm
        logger.info(
            "Initialized dedicated layer-shard broadcast NCCL communicator: "
            f"rank={cp_group.rank_in_group}, world_size={cp_group.world_size}"
        )

    def set_parent_has_layer_transfer_counter(
        self, active: bool, *, is_native: bool = True
    ) -> None:
        self._parent_has_layer_transfer_counter = bool(active)
        self._parent_counter_is_native = bool(is_native) if active else True

    @property
    def has_pending_nccl_broadcast(self) -> bool:
        return bool(self._pending_uses_nccl_broadcast)

    @property
    def _has_direct_dma(self) -> bool:
        return self._direct_dma_ready or self.uses_zero_sm_prefetch

    def _resolve_effective_counter(
        self, layer_transfer_counter: Optional[LayerDoneCounter] = None
    ):
        if layer_transfer_counter is not None:
            return layer_transfer_counter
        own = getattr(self, "layer_transfer_counter", None)
        if own is not None:
            return own
        return getattr(self, "_parent_layer_transfer_counter", None)

    def _has_layer_transfer_counter(
        self, layer_transfer_counter: Optional[LayerDoneCounter] = None
    ) -> bool:
        return (
            self._resolve_effective_counter(layer_transfer_counter) is not None
            or self._parent_has_layer_transfer_counter
        )

    def _has_active_layer_transfer_counter(
        self, layer_transfer_counter: Optional[LayerDoneCounter] = None
    ) -> bool:
        """Whether an in-flight HiCache H2D load-back may race owner reads.

        Native ``LayerDoneCounter`` sets ``consumer_index < 0`` when the current
        batch queued no host load-back; only ``consumer_index >= 0`` (or a
        non-native counter) requires cross-rank synchronization against H2D.
        """
        counter = self._resolve_effective_counter(layer_transfer_counter)
        if counter is not None:
            if _is_native_layer_done_counter(counter):
                consumer_index = getattr(counter, "consumer_index", None)
                if isinstance(consumer_index, int):
                    return consumer_index >= 0
                return True
            return True
        return self._parent_has_layer_transfer_counter

    def _can_use_dma_prefetch(
        self, layer_transfer_counter: Optional[LayerDoneCounter] = None
    ) -> bool:
        """Whether handshake-free direct copy-engine peer DMA pull is safe.

        Safe whenever direct IPC pointers are ready and no HiCache H2D
        load-back is in flight for the current batch (no counter, or native
        ``LayerDoneCounter`` with ``consumer_index < 0``). Batches with an
        active H2D load-back or an external linker counter defer to async NCCL
        broadcast.
        """
        if not self.uses_zero_sm_prefetch:
            return False
        return not self._has_active_layer_transfer_counter(layer_transfer_counter)

    def can_zero_sm_prefetch_current_batch(
        self, layer_transfer_counter: Optional[LayerDoneCounter] = None
    ) -> bool:
        """Whether the current batch should take the early zero-SM DMA schedule.

        Low-fragmentation L1-warm batches with direct IPC pointers and no
        active HiCache load-back run early zero-SM DMA (0 SMs, 0 CPU barriers).
        Fragmented batches and active HiCache load-back batches skip the early
        hook and use async NCCL broadcast joined before MegaMoE (0 CPU
        barriers, 0 SM contention).
        """
        if not self._can_use_dma_prefetch(layer_transfer_counter):
            return False
        prefix_pages = getattr(self, "_active_prefix_page_ids", None)
        if prefix_pages is None:
            return False
        if prefix_pages.numel() == 0:
            return True
        runs = self._get_active_prefix_page_runs()
        return self._should_use_direct_dma(runs)

    def _should_use_direct_dma(self, runs: list[tuple[int, int]]) -> bool:
        if not self._has_direct_dma:
            return False
        max_runs = envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.get()
        return len(runs) <= max_runs

    def _get_prefix_page_ids_gpu(
        self, page_ids: torch.Tensor
    ) -> torch.Tensor:
        if page_ids.device == self.remote_kv_buffer.device:
            return page_ids
        if (
            self._active_prefix_page_ids is page_ids
            and self._active_prefix_page_ids_gpu is not None
        ):
            return self._active_prefix_page_ids_gpu
        src = page_ids
        if src.device.type == "cpu" and self.remote_kv_buffer.is_cuda:
            src = src.pin_memory()
        gpu_ids = src.to(
            device=self.remote_kv_buffer.device,
            dtype=torch.long,
            non_blocking=True,
        )
        if self._active_prefix_page_ids is page_ids:
            self._active_prefix_page_ids_gpu = gpu_ids
        return gpu_ids

    def _close_layer_dma_ipc(self) -> None:
        self.uses_zero_sm_prefetch = False
        self._direct_dma_ready = False
        self._pending_uses_nccl_broadcast = False
        self._remote_kv_ptrs.clear()
        self._remote_idx_ptrs.clear()
        _close_ipc_handles(self._ipc_opened_bases)

    def _init_layer_dma_ipc(self) -> None:
        """Initialize single-node peer copy-engine direct DMA via CUDA IPC."""
        if envs.SGLANG_DISABLE_DSA_LAYER_SPLIT_DMA.get():
            return
        if self._direct_dma_ready:
            return
        if self.remote_kv_buffer.device.type != "cuda" or not torch.cuda.is_available():
            return
        cp_group = get_parallel().attn_cp_group
        if (
            cp_group is None
            or cp_group.world_size <= 1
            or getattr(cp_group, "cpu_group", None) is None
        ):
            return
        if (
            self.remote_kv_buffer.shape[0] % self.page_size != 0
            or not self.remote_kv_buffer.is_contiguous()
            or not self.index_key_cache._index_active_pages_compatible()
        ):
            return
        idx_remote = self.index_key_cache.remote_buffer
        idx_elem = idx_remote.element_size()
        idx_page_stride = idx_remote.stride(0) * idx_elem
        if idx_remote.stride(1) != 1 or idx_remote.shape[1] * idx_elem != idx_page_stride:
            return
        kv_page_stride = (
            self.page_size * self.kv_cache_dim * self.remote_kv_buffer.element_size()
        )
        try:
            from cuda.bindings import driver as drv
        except Exception as exc:
            logger.info("LayerSplit DMA IPC unavailable (cuda.bindings missing): %s", exc)
            return

        world_size = cp_group.world_size

        # 1) Try direct CUDA IPC peer pointers on owned KV & Index-K pools (0-SM path).
        exported_bases: dict[int, bytes] = {}
        kv_exports: dict[int, tuple[bytes, int]] = {}
        idx_exports: dict[int, tuple[bytes, int]] = {}
        export_ok = True

        def _export_ptr(ptr: int) -> Optional[tuple[bytes, int]]:
            res_range = drv.cuMemGetAddressRange(ptr)
            if res_range[0] != drv.CUresult.CUDA_SUCCESS:
                return None
            base_ptr = int(res_range[1])
            raw = exported_bases.get(base_ptr)
            if raw is None:
                res_ipc = drv.cuIpcGetMemHandle(base_ptr)
                if res_ipc[0] != drv.CUresult.CUDA_SUCCESS:
                    return None
                raw = ctypes.string_at(res_ipc[1].getPtr(), 64)
                exported_bases[base_ptr] = raw
            return raw, ptr - base_ptr

        for local_idx in range(self.layer_num):
            layer_id = self.start_layer + local_idx
            if not self._is_layer_owned(layer_id):
                continue
            kv_buf = self.kv_buffer[local_idx]
            has_idx_layer = self._should_allocate_index_layer(local_idx)
            idx_buf = self.index_key_cache.buffer[local_idx]
            if not kv_buf.is_contiguous() or kv_buf.shape != self.remote_kv_buffer.shape:
                export_ok = False
                break
            if has_idx_layer and (
                idx_buf.stride(1) != 1
                or idx_buf.stride(0) * idx_buf.element_size() != idx_page_stride
                or idx_buf.shape != idx_remote.shape
            ):
                export_ok = False
                break
            kv_entry = _export_ptr(int(kv_buf.data_ptr()))
            if kv_entry is None:
                export_ok = False
                break
            kv_exports[local_idx] = kv_entry
            if has_idx_layer:
                idx_entry = _export_ptr(int(idx_buf.data_ptr()))
                if idx_entry is None:
                    export_ok = False
                    break
                idx_exports[local_idx] = idx_entry

        local_meta = {
            "ok": export_ok,
            "node": os.uname().nodename,
            "kv_page_stride": kv_page_stride,
            "idx_page_stride": idx_page_stride,
            "kv": kv_exports if export_ok else {},
            "idx": idx_exports if export_ok else {},
        }
        all_meta = [None] * world_size
        dist.all_gather_object(all_meta, local_meta, group=cp_group.cpu_group)
        same_node = all(
            m is not None and m["node"] == local_meta["node"] for m in all_meta
        )
        if not same_node:
            logger.info(
                "LayerSplit DMA IPC disabled (multi-node CP); using NCCL broadcast."
            )
            return

        if all(
            m is not None
            and m["ok"]
            and m["kv_page_stride"] == kv_page_stride
            and m["idx_page_stride"] == idx_page_stride
            for m in all_meta
        ):
            opened_map: dict[tuple[int, bytes], int] = {}
            opened_bases: list[int] = []
            remote_kv_ptrs: dict[int, int] = {}
            remote_idx_ptrs: dict[int, int] = {}
            open_ok = True

            def _open_peer(peer_rank: int, raw: bytes, offset: int) -> Optional[int]:
                key = (peer_rank, raw)
                opened_base = opened_map.get(key)
                if opened_base is None:
                    h = drv.CUipcMemHandle()
                    ctypes.memmove(h.getPtr(), raw, 64)
                    res_open = drv.cuIpcOpenMemHandle(
                        h, drv.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
                    )
                    if res_open[0] != drv.CUresult.CUDA_SUCCESS:
                        return None
                    opened_base = int(res_open[1])
                    opened_map[key] = opened_base
                    opened_bases.append(opened_base)
                return opened_base + offset

            for local_idx in range(self.layer_num):
                layer_id = self.start_layer + local_idx
                if self._is_layer_owned(layer_id):
                    continue
                owner_rank = self._get_layer_owner_rank(layer_id)
                owner_meta = all_meta[owner_rank]
                kv_entry = owner_meta["kv"].get(local_idx)
                if kv_entry is None:
                    open_ok = False
                    break
                kv_ptr = _open_peer(owner_rank, kv_entry[0], kv_entry[1])
                if kv_ptr is None:
                    open_ok = False
                    break
                remote_kv_ptrs[local_idx] = kv_ptr
                if self._should_allocate_index_layer(local_idx):
                    idx_entry = owner_meta["idx"].get(local_idx)
                    if idx_entry is None:
                        open_ok = False
                        break
                    idx_ptr = _open_peer(owner_rank, idx_entry[0], idx_entry[1])
                    if idx_ptr is None:
                        open_ok = False
                        break
                    remote_idx_ptrs[local_idx] = idx_ptr

            open_statuses = [False] * world_size
            dist.all_gather_object(open_statuses, open_ok, group=cp_group.cpu_group)
            if all(open_statuses):
                self._ipc_opened_bases = opened_bases
                weakref.finalize(self, _close_ipc_handles, opened_bases)
                self._remote_kv_ptrs = remote_kv_ptrs
                self._remote_idx_ptrs = remote_idx_ptrs
                self._kv_page_stride_bytes = kv_page_stride
                self._idx_page_stride_bytes = idx_page_stride
                self._direct_dma_ready = True
            else:
                _close_ipc_handles(opened_bases)
                logger.info(
                    "LayerSplit direct pool IPC open failed; falling back to NCCL broadcast."
                )

        self.uses_zero_sm_prefetch = self._direct_dma_ready
        if self.uses_zero_sm_prefetch:
            logger.info(
                "Initialized LayerSplit DSA copy-engine direct DMA prefetch: "
                f"rank={cp_group.rank_in_group}, world_size={world_size}, "
                f"direct_ipc={self._direct_dma_ready} "
                f"(remote_layers={len(self._remote_kv_ptrs)}, "
                f"unique_ipc_blocks={len(self._ipc_opened_bases)}), "
                f"direct_max_runs={envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.get()}"
            )
        else:
            logger.info(
                "LayerSplit DMA IPC unavailable; falling back to NCCL broadcast."
            )

    def _get_active_prefix_page_runs(self) -> list[tuple[int, int]]:
        if self._active_prefix_page_runs is None:
            prefix_pages = self._active_prefix_page_ids
            if prefix_pages is None or prefix_pages.numel() == 0:
                self._active_prefix_page_runs = []
            else:
                self._active_prefix_page_runs = _coalesce_sorted_page_runs(prefix_pages)
        return self._active_prefix_page_runs

    def _dma_copy_index_pages(
        self, layer_id: int, runs: list[tuple[int, int]], stream=None
    ) -> None:
        if not runs or self._is_layer_owned(layer_id):
            return
        local_idx = self._local_layer_idx(layer_id)
        if not self._should_allocate_index_layer(local_idx):
            return
        src_base = self._remote_idx_ptrs[local_idx]
        dst_base = int(self.index_key_cache.remote_buffer.data_ptr())
        stride = self._idx_page_stride_bytes
        memcpy = self._dma_memcpy_fn
        for start_page, num_pages in runs:
            byte_off = start_page * stride
            memcpy(dst_base + byte_off, src_base + byte_off, num_pages * stride, stream)

    def _dma_copy_kv_pages(
        self, layer_id: int, runs: list[tuple[int, int]], stream=None
    ) -> None:
        if not runs or self._is_layer_owned(layer_id):
            return
        local_idx = self._local_layer_idx(layer_id)
        src_base = self._remote_kv_ptrs[local_idx]
        dst_base = int(self.remote_kv_buffer.data_ptr())
        stride = self._kv_page_stride_bytes
        memcpy = self._dma_memcpy_fn
        for start_page, num_pages in runs:
            byte_off = start_page * stride
            memcpy(dst_base + byte_off, src_base + byte_off, num_pages * stride, stream)

    def _get_page_plan_resources(self):
        if not torch.cuda.is_available() or torch.device(self.device).type != "cuda":
            return None, None
        if self._page_plan_stream is None:
            self._page_plan_stream = torch.cuda.Stream(device=self.device)
            self._page_plan_done_event = torch.cuda.Event()
        return self._page_plan_stream, self._page_plan_done_event

    def _get_page_plan_pinned(self, num_elems: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self._page_plan_pinned
        if buf is None or buf.dtype != dtype or buf.numel() < num_elems:
            cap = max(num_elems, 65536)
            cap = 1 << (cap - 1).bit_length()
            buf = torch.empty(cap, dtype=dtype, pin_memory=True)
            self._page_plan_pinned = buf
        return buf[:num_elems]

    def _get_page_plan_gpu_scratch(
        self, num_elems: int, dtype: torch.dtype
    ) -> torch.Tensor:
        buf = self._page_plan_gpu_scratch
        if buf is None or buf.dtype != dtype or buf.numel() < num_elems:
            cap = max(num_elems, 65536)
            cap = 1 << (cap - 1).bit_length()
            buf = torch.empty(cap, dtype=dtype, device=self.device)
            self._page_plan_gpu_scratch = buf
        return buf[:num_elems]

    def set_active_pages(
        self,
        prefix_page_ids: Optional[torch.Tensor],
        active_page_ids: Optional[torch.Tensor] = None,
        *,
        active_page_ids_resolver: Optional[
            Callable[[], Optional[torch.Tensor]]
        ] = None,
        prefix_page_runs: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        """Restrict owner-broadcasts to the batch's active physical pages.

        Every CP rank must pass identical sorted page-id tensors (or None) for
        each forward pass so collective calls remain symmetric. Invalidates any
        previously cached remote layer because its populated page subset belonged
        to an earlier batch.
        """
        if self.pending_remote_kv_broadcast:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
        if getattr(self.index_key_cache, "pending_remote_broadcast", False):
            self.index_key_cache._finalize_pending_broadcast(set_remote_layer_id=False)
        self.remote_kv_layer_id = None
        self.index_key_cache.remote_layer_id = None
        self._active_prefix_page_ids = prefix_page_ids
        self._active_prefix_page_ids_gpu = None
        self._active_prefix_page_runs = prefix_page_runs
        self._active_page_ids = active_page_ids
        self._active_page_ids_resolver = active_page_ids_resolver

    def _get_active_page_ids(self) -> Optional[torch.Tensor]:
        if (
            self._active_page_ids is None
            and self._active_page_ids_resolver is not None
        ):
            resolved = self._active_page_ids_resolver()
            if isinstance(resolved, tuple):
                self._active_page_ids = resolved[0]
            else:
                self._active_page_ids = resolved
            self._active_page_ids_resolver = None
        return self._active_page_ids

    def prepare_index_k_write_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        return self.index_key_cache.prepare_write_buffer(layer_id)

    def clear_active_pages(self) -> None:
        self.set_active_pages(None, None, active_page_ids_resolver=None)

    def _get_kv_staging(self, num_pages: int) -> torch.Tensor:
        if (
            self._kv_staging_buf is None
            or self._kv_staging_buf.shape[0] < num_pages
        ):
            self._kv_staging_buf = torch.empty(
                (num_pages, self.page_size, 1, self.kv_cache_dim),
                dtype=self.store_dtype,
                device=self.device,
            )
        return self._kv_staging_buf[:num_pages]

    def _broadcast_raw_tensor(
        self,
        tensor: torch.Tensor,
        owner_rank: int,
        use_layer_broadcast_comm: bool = False,
    ) -> torch.Tensor:
        cp_group = get_parallel().attn_cp_group
        comm = (
            self.layer_broadcast_comm
            if use_layer_broadcast_comm and self.layer_broadcast_comm is not None
            else cp_group.get_available_pynccl_comm()
        )
        if comm is not None:
            # PyNcclCommunicator defaults to disabled=True (it is only enabled
            # inside CUDA-graph capture via change_state). Without re-enabling it
            # here, comm.broadcast() is a silent no-op and non-owner CP ranks read
            # stale remote buffers, corrupting layer-split attention. Mirror the
            # standard usage in parallel_state.py.
            with comm.change_state(enable=True):
                comm.broadcast(tensor, src=owner_rank)
        elif tensor.is_cuda or getattr(cp_group, "cpu_group", None) is None:
            # GroupCoordinator.broadcast uses device_group and translates the
            # group-local owner_rank to cp_group.ranks[owner_rank] (required
            # under PP > 1 where global rank != local CP rank).
            cp_group.broadcast(tensor, src=owner_rank)
        else:
            ranks = getattr(cp_group, "ranks", None)
            global_src = ranks[owner_rank] if ranks is not None else owner_rank
            torch.distributed.broadcast(
                tensor, src=global_src, group=cp_group.cpu_group
            )
        return tensor

    def _broadcast_tensor_from_owner(
        self,
        tensor: torch.Tensor,
        layer_id: int,
        src_tensor: Optional[torch.Tensor] = None,
        use_layer_broadcast_comm: bool = False,
    ) -> torch.Tensor:
        owner_rank = self._get_layer_owner_rank(layer_id)
        if self.layer_shard_rank == owner_rank:
            assert src_tensor is not None
            if tensor.data_ptr() != src_tensor.data_ptr():
                tensor.copy_(src_tensor)
        return self._broadcast_raw_tensor(
            tensor,
            owner_rank,
            use_layer_broadcast_comm=use_layer_broadcast_comm,
        )

    def _broadcast_kv_pages_from_owner(
        self,
        layer_id: int,
        page_ids: torch.Tensor,
        use_layer_broadcast_comm: bool = False,
        stream=None,
    ) -> None:
        n_pages = int(page_ids.numel())
        if n_pages == 0:
            return
        if page_ids.device != self.remote_kv_buffer.device:
            if page_ids.device.type == "cpu" and self.remote_kv_buffer.is_cuda:
                page_ids = page_ids.pin_memory()
            page_ids = page_ids.to(
                device=self.remote_kv_buffer.device, dtype=torch.long, non_blocking=True
            )
        if self.remote_kv_buffer.shape[0] % self.page_size != 0:
            local_idx = self._local_layer_idx(layer_id)
            src_tensor = (
                self.kv_buffer[local_idx] if self._is_layer_owned(layer_id) else None
            )
            self._broadcast_tensor_from_owner(
                self.remote_kv_buffer,
                layer_id,
                src_tensor=src_tensor,
                use_layer_broadcast_comm=use_layer_broadcast_comm,
            )
            return
        owner_rank = self._get_layer_owner_rank(layer_id)
        max_tile = max(
            1, int(getattr(self, "_max_staging_pages", _DEFAULT_MAX_STAGING_PAGES))
        )
        tile_pages = min(n_pages, max_tile)
        staging_full = self._get_kv_staging(tile_pages)
        _record_stream_if_supported(page_ids, stream)
        _record_stream_if_supported(staging_full, stream)
        src_pages = (
            self.kv_buffer[self._local_layer_idx(layer_id)].view(
                -1, self.page_size, 1, self.kv_cache_dim
            )
            if self.layer_shard_rank == owner_rank
            else None
        )
        dst_pages = (
            self.remote_kv_buffer.view(-1, self.page_size, 1, self.kv_cache_dim)
            if self.layer_shard_rank != owner_rank
            else None
        )
        for start in range(0, n_pages, tile_pages):
            end = min(start + tile_pages, n_pages)
            tile_ids = page_ids[start:end]
            staging = staging_full[: end - start]
            if src_pages is not None:
                if not copy_active_rows(src_pages, tile_ids, staging, pack=True):
                    s_view = (
                        src_pages.view(torch.uint8)
                        if src_pages.element_size() == 1
                        else src_pages
                    )
                    c_view = (
                        staging.view(torch.uint8)
                        if staging.element_size() == 1
                        else staging
                    )
                    torch.index_select(s_view, 0, tile_ids.long(), out=c_view)
            self._broadcast_raw_tensor(
                staging,
                owner_rank,
                use_layer_broadcast_comm=use_layer_broadcast_comm,
            )
            if dst_pages is not None:
                if not copy_active_rows(dst_pages, tile_ids, staging, pack=False):
                    d_view = (
                        dst_pages.view(torch.uint8)
                        if dst_pages.element_size() == 1
                        else dst_pages
                    )
                    c_view = (
                        staging.view(torch.uint8)
                        if staging.element_size() == 1
                        else staging
                    )
                    d_view.index_copy_(0, tile_ids.long(), c_view)

    # ---- buffer allocation (owned-only + remote scratch) ------------------

    def layer_buffer_rows(self, layer_index: int) -> int:
        # Non-owned layers allocate a 0-row placeholder so ``kv_buffer`` stays
        # index-aligned by layer.
        if not self._is_layer_owned(self.start_layer + layer_index):
            return 0
        return super().layer_buffer_rows(layer_index)

    def _create_buffers(self):
        self._log_layer_shard_plan()
        super()._create_buffers()
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                self.remote_kv_buffer = torch.empty(
                    (self.size + self.page_size, 1, self.kv_cache_dim),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                self.remote_kv_layer_id: Optional[int] = None
                self.device_module = torch.get_device_module(self.device)
                self.kv_broadcast_stream = (
                    self.device_module.Stream()
                    if hasattr(self.device_module, "Stream")
                    else None
                )
                self.pending_remote_kv_layer_id: Optional[int] = None
                self.pending_remote_kv_broadcast = False
        self._init_layer_broadcast_comm()
        if hasattr(self, "index_key_cache"):
            self._init_layer_dma_ipc()

    def _create_index_key_cache(self) -> IndexKeyCache:
        return LayerSplitIndexKeyCache(self, self.index_buf_size)

    def _clear_buffers(self):
        self._close_layer_dma_ipc()
        del self.kv_buffer
        del self.remote_kv_buffer
        self._kv_staging_buf = None
        self._active_prefix_page_ids = None
        self._active_prefix_page_ids_gpu = None
        self._active_prefix_page_runs = None
        self._active_page_ids = None
        self._active_page_ids_resolver = None
        self.index_key_cache.clear()

    # ---- MLA latent KV: owned-only writes, owner-broadcast reads ----------

    def get_kv_size_bytes(self):
        kv_size_bytes = 0
        for kv_cache in self.kv_buffer:
            kv_size_bytes += get_tensor_size_bytes(kv_cache)
        for index_k_cache in self.index_k_with_scale_buffer:
            kv_size_bytes += get_tensor_size_bytes(index_k_cache)
        return kv_size_bytes

    def get_contiguous_buf_infos(self):
        # Only report buffers owned by the current CP rank; non-owned layers
        # are empty and are pulled from their owner via PD transfer.
        owned_layer_ids = [
            i
            for i in range(self.layer_num)
            if self._is_layer_owned(self.start_layer + i)
        ]
        kv_data_ptrs = [self.kv_buffer[i].data_ptr() for i in owned_layer_ids]
        kv_data_lens = [self.kv_buffer[i].nbytes for i in owned_layer_ids]
        kv_item_lens = [
            self.kv_buffer[i][0].nbytes * self.page_size for i in owned_layer_ids
        ]
        return kv_data_ptrs, kv_data_lens, kv_item_lens

    def get_key_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

        kv_buffer = self._get_broadcastable_kv_buffer(layer_id)
        if self.store_dtype != self.dtype:
            return kv_buffer.view(self.dtype)
        return kv_buffer

    def get_value_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

        kv_buffer = self._get_broadcastable_kv_buffer(layer_id)
        if self.store_dtype != self.dtype:
            return kv_buffer[..., : self.kv_lora_rank].view(self.dtype)
        return kv_buffer[..., : self.kv_lora_rank]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (MLA)")
        layer_id = layer.layer_id
        assert not self.dsa_kv_cache_store_fp8
        # A write invalidates any cached remote copy for this layer.
        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
        if self.remote_kv_layer_id == layer_id:
            self.remote_kv_layer_id = None
        if not self._is_layer_owned(layer_id):
            return
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
        if self.store_dtype != self.dtype:
            self.kv_buffer[layer_id - self.start_layer][loc] = cache_k.view(
                self.store_dtype
            )
        else:
            self.kv_buffer[layer_id - self.start_layer][loc] = cache_k

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_mla_kv_buffer (MLA)")
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=True)
        if self._is_layer_owned(layer_id):
            self._write_mla_kv_buffer(
                self.kv_buffer[layer_id - self.start_layer],
                loc,
                cache_k_nope,
                cache_k_rope,
            )
            return
        if self.remote_kv_layer_id == layer_id:
            self._write_mla_kv_buffer(
                self.remote_kv_buffer, loc, cache_k_nope, cache_k_rope
            )

    def _finalize_pending_kv_broadcast(
        self, *, set_remote_layer_id: bool = True
    ) -> None:
        if not self.pending_remote_kv_broadcast:
            return
        if self.kv_broadcast_stream is not None:
            self.device_module.current_stream().wait_stream(self.kv_broadcast_stream)
        self.pending_remote_kv_broadcast = False
        index_key_cache = getattr(self, "index_key_cache", None)
        if not getattr(index_key_cache, "pending_remote_broadcast", False):
            self._pending_uses_nccl_broadcast = False
        if set_remote_layer_id and self.pending_remote_kv_layer_id is not None:
            self.remote_kv_layer_id = self.pending_remote_kv_layer_id
        self.pending_remote_kv_layer_id = None

    def finalize_pending_broadcasts(self) -> None:
        """Join any in-flight async prefix broadcasts on the current stream.

        Preserves ``remote_kv_layer_id`` and ``index_key_cache.remote_layer_id``
        so the upcoming DSA layer consumes the prefetched buffers without
        re-broadcasting. Must be called before launching whole-grid cooperative
        collectives (e.g. Blackwell MegaMoE / MNNVL sp_collective) so
        ``kv_broadcast_stream`` NCCL CTAs cannot deadlock against them for SM
        residency.
        """
        if _is_device_stream_capturing(getattr(self, "device_module", None)):
            return
        if self.pending_remote_kv_broadcast:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=True)
        index_key_cache = getattr(self, "index_key_cache", None)
        if getattr(index_key_cache, "pending_remote_broadcast", False):
            index_key_cache._finalize_pending_broadcast(set_remote_layer_id=True)

    def _record_index_prefetch_done(self, stream) -> None:
        index_key_cache = getattr(self, "index_key_cache", None)
        if index_key_cache is None or stream is None:
            return
        if index_key_cache._prefetch_done_event is None and hasattr(
            self.device_module, "Event"
        ):
            index_key_cache._prefetch_done_event = self.device_module.Event()
        if index_key_cache._prefetch_done_event is not None:
            index_key_cache._prefetch_done_event.record(stream)

    def _prefetch_via_dma(
        self,
        layer_id: int,
        prefix_pages: torch.Tensor,
        *,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
        include_kv: bool = True,
    ) -> None:
        """Handshake-free direct copy-engine peer DMA prefetch for Index-K and latent KV."""
        local_idx = self._local_layer_idx(layer_id)
        index_key_cache = getattr(self, "index_key_cache", None)
        need_idx = False
        if (
            index_key_cache is not None
            and index_key_cache._index_active_pages_compatible()
        ):
            if not self._should_allocate_index_layer(local_idx):
                index_key_cache.remote_layer_id = layer_id
            else:
                if (
                    index_key_cache.pending_remote_broadcast
                    and index_key_cache.pending_remote_layer_id != layer_id
                ):
                    index_key_cache._finalize_pending_broadcast(
                        set_remote_layer_id=False
                    )
                if index_key_cache.remote_layer_id != layer_id and not (
                    index_key_cache.pending_remote_broadcast
                    and index_key_cache.pending_remote_layer_id == layer_id
                ):
                    need_idx = True
        need_kv = (
            include_kv
            and self.remote_kv_layer_id != layer_id
            and not (
                self.pending_remote_kv_broadcast
                and self.pending_remote_kv_layer_id == layer_id
            )
        )
        if not need_idx and not need_kv:
            return

        runs = self._get_active_prefix_page_runs()
        if not runs or self._is_layer_owned(layer_id):
            if need_idx:
                index_key_cache.remote_layer_id = layer_id
            if need_kv:
                self.remote_kv_layer_id = layer_id
            return

        broadcast_stream = getattr(self, "kv_broadcast_stream", None)
        if broadcast_stream is None:
            if need_idx:
                self._dma_copy_index_pages(layer_id, runs, stream=None)
                index_key_cache.remote_layer_id = layer_id
            if need_kv:
                self._dma_copy_kv_pages(layer_id, runs, stream=None)
                self.remote_kv_layer_id = layer_id
            return
        broadcast_stream.wait_stream(self.device_module.current_stream())
        with self.device_module.stream(broadcast_stream):
            if need_idx:
                self._dma_copy_index_pages(layer_id, runs, stream=broadcast_stream)
                self._record_index_prefetch_done(broadcast_stream)
            if need_kv:
                self._dma_copy_kv_pages(layer_id, runs, stream=broadcast_stream)
        if need_idx:
            index_key_cache.pending_remote_layer_id = layer_id
            index_key_cache.pending_remote_broadcast = True
        if need_kv:
            self.pending_remote_kv_layer_id = layer_id
            self.pending_remote_kv_broadcast = True

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
    ) -> None:
        """Kick off an async owner-broadcast or peer DMA pull of ``layer_id``'s prefix KV.

        Called ahead of the layer's attention so the remote scratch buffer is
        ready by the time a non-owner rank reads it (see the prefetch wiring in
        ``DeepseekV2DecoderLayer`` / ``KimiK3LinearModel``). When active pages
        are scoped to the current forward batch, only cached prefix pages are
        transferred (0 bytes on a cold first chunk); newly extended tokens are
        written locally by ``set_mla_kv_buffer`` (and ``prepare_write_buffer``
        for Index-K).
        """
        if _is_device_stream_capturing(getattr(self, "device_module", None)):
            return

        # Finalize any unconsumed latent-KV broadcast from a previous layer
        # BEFORE enqueuing the next layer's Index-K prefetch on the shared
        # broadcast stream, so wait_stream() never stalls behind the new layer.
        if (
            self.pending_remote_kv_broadcast
            and self.pending_remote_kv_layer_id != layer_id
        ):
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)

        prefix_pages = getattr(self, "_active_prefix_page_ids", None)
        if prefix_pages is not None and self.can_zero_sm_prefetch_current_batch(
            layer_transfer_counter
        ):
            if prefix_pages.numel() == 0:
                index_key_cache = getattr(self, "index_key_cache", None)
                if (
                    index_key_cache is not None
                    and index_key_cache._index_active_pages_compatible()
                ):
                    if (
                        index_key_cache.pending_remote_broadcast
                        and index_key_cache.pending_remote_layer_id != layer_id
                    ):
                        index_key_cache._finalize_pending_broadcast(
                            set_remote_layer_id=False
                        )
                    index_key_cache.remote_layer_id = layer_id
                self.remote_kv_layer_id = layer_id
                return
            self._prefetch_via_dma(
                layer_id,
                prefix_pages,
                layer_transfer_counter=layer_transfer_counter,
                layer_transfer_idx=layer_transfer_idx,
            )
            return

        # Prefetch Index-K first on the same broadcast stream (with its own
        # completion event) so the Indexer can proceed while latent-KV
        # broadcast continues overlapping in parallel.
        index_key_cache = getattr(self, "index_key_cache", None)
        if index_key_cache is not None:
            index_key_cache.prefetch_buffer(
                layer_id,
                layer_transfer_counter=layer_transfer_counter,
                layer_transfer_idx=layer_transfer_idx,
            )
        if self.remote_kv_layer_id == layer_id:
            return
        if (
            self.pending_remote_kv_broadcast
            and self.pending_remote_kv_layer_id == layer_id
        ):
            return

        broadcast_stream = getattr(self, "kv_broadcast_stream", None)
        local_idx = self._local_layer_idx(layer_id)
        effective_counter = (
            layer_transfer_counter
            if layer_transfer_counter is not None
            else getattr(self, "layer_transfer_counter", None)
        )
        effective_idx = (
            layer_transfer_idx if layer_transfer_idx is not None else local_idx
        )
        if prefix_pages is not None:
            if prefix_pages.numel() == 0:
                self.remote_kv_layer_id = layer_id
                return
            prefix_pages_gpu = self._get_prefix_page_ids_gpu(prefix_pages)
            if self.layer_broadcast_comm is None or broadcast_stream is None:
                if effective_counter is not None:
                    effective_counter.wait_until(effective_idx)
                self._broadcast_kv_pages_from_owner(
                    layer_id, prefix_pages_gpu, use_layer_broadcast_comm=True
                )
                self.remote_kv_layer_id = layer_id
                return
            broadcast_stream.wait_stream(self.device_module.current_stream())
            with self.device_module.stream(broadcast_stream):
                if effective_counter is not None:
                    effective_counter.wait_until(effective_idx)
                self._broadcast_kv_pages_from_owner(
                    layer_id,
                    prefix_pages_gpu,
                    use_layer_broadcast_comm=True,
                    stream=broadcast_stream,
                )
            self.pending_remote_kv_layer_id = layer_id
            self.pending_remote_kv_broadcast = True
            self._pending_uses_nccl_broadcast = True
            return

        src_tensor = (
            self.kv_buffer[local_idx] if self._is_layer_owned(layer_id) else None
        )
        if self.layer_broadcast_comm is None or broadcast_stream is None:
            if effective_counter is not None:
                effective_counter.wait_until(effective_idx)
            self._broadcast_tensor_from_owner(
                self.remote_kv_buffer,
                layer_id,
                src_tensor=src_tensor,
                use_layer_broadcast_comm=True,
            )
            self.remote_kv_layer_id = layer_id
            return

        broadcast_stream.wait_stream(self.device_module.current_stream())
        with self.device_module.stream(broadcast_stream):
            if effective_counter is not None:
                effective_counter.wait_until(effective_idx)
            self._broadcast_tensor_from_owner(
                self.remote_kv_buffer,
                layer_id,
                src_tensor=src_tensor,
                use_layer_broadcast_comm=True,
            )
        self.pending_remote_kv_layer_id = layer_id
        self.pending_remote_kv_broadcast = True
        self._pending_uses_nccl_broadcast = True

    def _get_broadcastable_kv_buffer(self, layer_id: int) -> torch.Tensor:
        if self.pending_remote_kv_broadcast:
            self._finalize_pending_kv_broadcast(
                set_remote_layer_id=self.pending_remote_kv_layer_id == layer_id
            )
        if self.remote_kv_layer_id != layer_id:
            active_pages = self._get_active_page_ids()
            if active_pages is not None:
                self._broadcast_kv_pages_from_owner(
                    layer_id, active_pages, use_layer_broadcast_comm=True
                )
            else:
                local_idx = self._local_layer_idx(layer_id)
                src_tensor = (
                    self.kv_buffer[local_idx] if self._is_layer_owned(layer_id) else None
                )
                self._broadcast_tensor_from_owner(
                    self.remote_kv_buffer,
                    layer_id,
                    src_tensor=src_tensor,
                    use_layer_broadcast_comm=True,
                )
            self.remote_kv_layer_id = layer_id
        if self._is_layer_owned(layer_id):
            return self.kv_buffer[self._local_layer_idx(layer_id)]
        return self.remote_kv_buffer

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        size_limit = self.size + self.page_size
        maybe_detect_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
        maybe_detect_oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
        if tgt_loc.numel() == 0:
            return
        tgt_loc_flat = tgt_loc.view(-1).long()
        src_loc_flat = src_loc.view(-1).long()
        for kv_cache in self.kv_buffer:
            if kv_cache.shape[0] == 0:
                continue
            kv_cache[tgt_loc_flat] = kv_cache[src_loc_flat]
        self.index_key_cache.move(tgt_loc, src_loc)

    # ---- DSA indexer buffer: owned-only writes, owner-broadcast reads -----

    def get_broadcastable_index_k_with_scale_buffer(
        self, layer_id: int
    ) -> torch.Tensor:
        return self.index_key_cache.get_buffer(layer_id)

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        self.index_key_cache.invalidate(layer_id)

    def _get_broadcastable_index_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_key_cache.get_broadcastable_buffer(layer_id)

    # ---- HiCache CPU offload: skip empty (non-owned) layers ---------------

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        from sglang.srt.platforms import current_platform

        current_platform.synchronize()
        kv_cache_cpu = []
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            kv_cache_cpu.append([])
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = self.kv_buffer[layer_id][chunk_indices].to(
                    "cpu", non_blocking=True
                )
                kv_cache_cpu[-1].append(kv_cpu)
        current_platform.synchronize()

        return {
            "kv": kv_cache_cpu,
            "index_k": self.index_key_cache.cpu_copy(indices),
        }

    def load_cpu_copy(
        self,
        kv_cache_cpu_dict,
        indices,
        mamba_indices=None,
        req_pool_index=None,
    ):
        from sglang.srt.platforms import current_platform

        kv_cache_cpu = kv_cache_cpu_dict["kv"]
        current_platform.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = kv_cache_cpu[layer_id][i // chunk_size]
                assert kv_cpu.shape[0] == len(chunk_indices)
                kv_chunk = kv_cpu.to(self.kv_buffer[layer_id].device, non_blocking=True)
                self.kv_buffer[layer_id][chunk_indices] = kv_chunk
        current_platform.synchronize()

        self.index_key_cache.load_cpu_copy(kv_cache_cpu_dict["index_k"], indices)


def _unique_physical_pages_with_runs(
    slot_chunks: list[torch.Tensor],
    page_size: int,
    device: torch.device | str,
    *,
    write_event=None,
    plan_stream=None,
    plan_done_event=None,
    get_pinned_fn=None,
    get_gpu_scratch_fn=None,
    prefer_cpu_tensor: bool = False,
) -> tuple[torch.Tensor, Optional[list[tuple[int, int]]]]:
    if not slot_chunks:
        target_device = "cpu" if prefer_cpu_tensor else device
        return torch.empty((0,), dtype=torch.long, device=target_device), []

    first = slot_chunks[0]
    if first.is_cuda and not _is_device_stream_capturing(torch.cuda):
        use_plan_stream = (
            plan_stream is not None
            and plan_done_event is not None
            and write_event is not None
        )
        if use_plan_stream:
            plan_stream.wait_event(write_event)
            stream_ctx = torch.cuda.stream(plan_stream)
        else:
            stream_ctx = nullcontext()
        with stream_ctx:
            n = sum(int(c.numel()) for c in slot_chunks)
            if n == 0:
                target_device = "cpu" if prefer_cpu_tensor else device
                return torch.empty((0,), dtype=torch.long, device=target_device), []
            if get_gpu_scratch_fn is not None:
                slots = get_gpu_scratch_fn(n, first.dtype)
                if len(slot_chunks) == 1:
                    slots.copy_(first)
                else:
                    torch.cat(slot_chunks, out=slots)
            else:
                slots = (
                    torch.cat(slot_chunks)
                    if len(slot_chunks) > 1
                    else first.contiguous()
                )
            if get_pinned_fn is not None:
                host_slots = get_pinned_fn(n, slots.dtype)
                host_slots.copy_(slots, non_blocking=True)
            else:
                host_slots = torch.empty(n, dtype=slots.dtype, pin_memory=True)
                host_slots.copy_(slots, non_blocking=True)
            if use_plan_stream:
                plan_done_event.record(plan_stream)
                plan_done_event.synchronize()
            else:
                torch.cuda.current_stream(slots.device).synchronize()
        arr = host_slots.numpy()
        valid = arr[arr >= 0]
        if valid.size == 0:
            target_device = "cpu" if prefer_cpu_tensor else device
            return torch.empty((0,), dtype=torch.long, device=target_device), []
        unique_pages_np = np.unique(valid.astype(np.int64, copy=False) // page_size)
        runs = _coalesce_sorted_page_runs_np(unique_pages_np)
        pages_cpu = torch.from_numpy(unique_pages_np)
        if prefer_cpu_tensor:
            return pages_cpu, runs
        return (
            pages_cpu.pin_memory().to(
                device=device, dtype=torch.long, non_blocking=True
            ),
            runs,
        )

    slots = torch.cat(slot_chunks) if len(slot_chunks) > 1 else first
    slots = slots[slots >= 0]
    if slots.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=device), []
    pages = torch.div(slots, page_size, rounding_mode="floor").to(
        device=device, dtype=torch.long
    )
    return torch.unique(pages, sorted=True), None


def _extract_layer_split_page_plan_impl(
    req_to_token: torch.Tensor,
    forward_batch,
    *,
    page_size: int,
    device: torch.device | str,
    write_event=None,
    plan_stream=None,
    plan_done_event=None,
    get_pinned_fn=None,
    get_gpu_scratch_fn=None,
    prefer_cpu_tensor: bool = False,
) -> tuple[
    Optional[torch.Tensor],
    Optional[Callable[[], Optional[torch.Tensor]]],
    Optional[list[tuple[int, int]]],
]:
    forward_mode = getattr(forward_batch, "forward_mode", None)
    if (
        forward_mode is None
        or not forward_mode.is_extend()
        or forward_mode.is_idle()
    ):
        return None, None, None
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    req_pool_indices = getattr(forward_batch, "req_pool_indices", None)
    if seq_lens_cpu is None or req_pool_indices is None or len(seq_lens_cpu) == 0:
        return None, None, None

    req_pool_indices_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
    if req_pool_indices_cpu is None:
        req_pool_indices_cpu = req_pool_indices.detach().cpu()
    prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)

    active_chunks: list[torch.Tensor] = []
    prefix_chunks: list[torch.Tensor] = []
    batch_size = min(len(seq_lens_cpu), len(req_pool_indices_cpu))
    for i in range(batch_size):
        seq_len = int(seq_lens_cpu[i])
        if seq_len <= 0:
            continue
        req_idx = int(req_pool_indices_cpu[i])
        active_chunks.append(req_to_token[req_idx, 0:seq_len:page_size])
        prefix_len = (
            int(prefix_lens_cpu[i]) if prefix_lens_cpu is not None else seq_len
        )
        if prefix_len > 0:
            prefix_chunks.append(
                req_to_token[req_idx, 0 : min(prefix_len, seq_len) : page_size]
            )

    prefix_pages, prefix_runs = _unique_physical_pages_with_runs(
        prefix_chunks,
        page_size,
        device,
        write_event=write_event,
        plan_stream=plan_stream,
        plan_done_event=plan_done_event,
        get_pinned_fn=get_pinned_fn,
        get_gpu_scratch_fn=get_gpu_scratch_fn,
        prefer_cpu_tensor=prefer_cpu_tensor,
    )

    def _resolve_active_pages() -> tuple[torch.Tensor, Optional[list[tuple[int, int]]]]:
        return _unique_physical_pages_with_runs(
            active_chunks,
            page_size,
            device,
            write_event=write_event,
            plan_stream=plan_stream,
            plan_done_event=plan_done_event,
            get_pinned_fn=get_pinned_fn,
            get_gpu_scratch_fn=get_gpu_scratch_fn,
            prefer_cpu_tensor=False,
        )

    return prefix_pages, _resolve_active_pages, prefix_runs


@contextmanager
def layer_split_active_pages_scope(
    token_to_kv_pool,
    req_to_token_pool,
    forward_batch,
):
    """Scope a forward pass's active physical pages on a layer-split KV pool.

    No-op when layer split is not enabled on ``token_to_kv_pool``.
    """
    if (
        token_to_kv_pool is None
        or not getattr(token_to_kv_pool, "layer_shard_enabled", False)
        or req_to_token_pool is None
        or not hasattr(token_to_kv_pool, "set_active_pages")
    ):
        yield
        return

    enable_tracking = getattr(req_to_token_pool, "enable_write_event_tracking", None)
    if enable_tracking is not None:
        enable_tracking()

    layer_split_pool = getattr(token_to_kv_pool, "full_kv_pool", token_to_kv_pool)
    get_plan_res = getattr(layer_split_pool, "_get_page_plan_resources", None)
    plan_stream, plan_done_event = (
        get_plan_res() if get_plan_res is not None else (None, None)
    )
    get_pinned_fn = getattr(layer_split_pool, "_get_page_plan_pinned", None)
    get_gpu_scratch_fn = getattr(layer_split_pool, "_get_page_plan_gpu_scratch", None)
    write_event = getattr(req_to_token_pool, "_write_event", None)
    prefer_cpu_tensor = bool(getattr(layer_split_pool, "_has_direct_dma", False))

    prefix_pages, active_resolver, prefix_runs = _extract_layer_split_page_plan_impl(
        req_to_token_pool.req_to_token,
        forward_batch,
        page_size=token_to_kv_pool.page_size,
        device=token_to_kv_pool.device,
        write_event=write_event,
        plan_stream=plan_stream,
        plan_done_event=plan_done_event,
        get_pinned_fn=get_pinned_fn,
        get_gpu_scratch_fn=get_gpu_scratch_fn,
        prefer_cpu_tensor=prefer_cpu_tensor,
    )
    if active_resolver is None:
        yield
        return

    token_to_kv_pool.set_active_pages(
        prefix_pages,
        None,
        active_page_ids_resolver=active_resolver,
        prefix_page_runs=prefix_runs,
    )
    try:
        yield
    finally:
        token_to_kv_pool.clear_active_pages()
