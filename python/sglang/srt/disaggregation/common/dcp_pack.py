from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import (
    build_mla_pack_metadata,
    copy_mla_rows_into_pack,
)
from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
from sglang.srt.utils import device_stream_context

logger = logging.getLogger(__name__)


def _get_cuda_i64_scratch(
    pack_buffer: StagingBuffer,
    attr: str,
    size: int,
    device: torch.device,
    slot_index: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return reusable per-slot (pinned_cpu, gpu) int64 scratch tensors on pack_buffer."""
    slots = getattr(pack_buffer, attr, None)
    if not isinstance(slots, dict):
        slots = {}
        setattr(pack_buffer, attr, slots)
    pair = slots.get(slot_index)
    if pair is None or pair[0].numel() < size:
        cap = max(size, 256)
        # Round up to next power of 2 to avoid repeated reallocations.
        cap = 1 << (cap - 1).bit_length()
        cpu_buf = torch.empty(cap, dtype=torch.int64, pin_memory=True)
        gpu_buf = torch.empty(cap, dtype=torch.int64, device=device)
        pair = (cpu_buf, gpu_buf)
        slots[slot_index] = pair
    return pair[0][:size], pair[1][:size]


def _get_cached_static_pack_metadata(
    pack_buffer: StagingBuffer,
    kv_data_ptrs: Sequence[int],
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]],
    page_size: int,
    src_page_bytes: Optional[Sequence[int]],
    src_in_page_offsets: Optional[Sequence[int]],
    device: torch.device,
) -> Tuple[torch.Tensor, int, bool, bool]:
    """Cache static per-layer pack metadata on GPU so high-frequency transfer
    worker calls avoid rebuilding Python lists and H2D metadata copies while
    holding the GIL."""
    cache = getattr(pack_buffer, "_dcp_static_meta_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(pack_buffer, "_dcp_static_meta_cache", cache)
    key = (
        tuple(int(p) for p in kv_data_ptrs),
        tuple(int(x) for x in token_item_lens),
        (
            tuple(int(x) for x in src_token_item_lens)
            if src_token_item_lens is not None
            else None
        ),
        int(page_size),
        tuple(int(x) for x in src_page_bytes) if src_page_bytes is not None else None,
        (
            tuple(int(x) for x in src_in_page_offsets)
            if src_in_page_offsets is not None
            else None
        ),
        device,
    )
    entry = cache.get(key)
    if entry is not None:
        return entry

    # num_rows=1 stores per-layer unit byte offsets; the kernel scales by num_rows.
    metadata = build_mla_pack_metadata(
        kv_data_ptrs,
        1,
        token_item_lens,
        src_token_item_lens,
        src_page_bytes=src_page_bytes,
        src_in_page_offsets=src_in_page_offsets,
    )
    meta_gpu = torch.tensor(metadata, dtype=torch.int64, device=device)
    max_item_len = max(int(item_len) for item_len in token_item_lens)
    has_paged = (
        page_size > 0
        and src_page_bytes is not None
        and any(int(pb) > 0 for pb in src_page_bytes)
    )
    static_i32_aligned = (
        all((p & 3) == 0 for p in key[0])
        and all((item_len & 3) == 0 for item_len in key[1])
        and (key[2] is None or all((item_len & 3) == 0 for item_len in key[2]))
        and (key[4] is None or all((pb & 3) == 0 for pb in key[4]))
        and (key[5] is None or all((off & 3) == 0 for off in key[5]))
    )
    entry = (meta_gpu, max_item_len, has_paged, static_i32_aligned)
    if len(cache) >= 32:
        cache.clear()
    cache[key] = entry
    return entry


def get_dcp_slot_event(pack_buffer: StagingBuffer, slot_index: int):
    """Return a reusable per-slot CUDA event on ``pack_buffer`` (or None off CUDA)."""
    if not pack_buffer.buffer.is_cuda:
        return None
    events = getattr(pack_buffer, "_dcp_slot_events", None)
    if not isinstance(events, dict):
        events = {}
        setattr(pack_buffer, "_dcp_slot_events", events)
    ev = events.get(slot_index)
    if ev is None:
        ev = pack_buffer.device_module.Event()
        events[slot_index] = ev
    return ev


def dcp_pack_buffer_bytes(
    kv_item_lens: Sequence[int], page_size: int, max_tokens: int, dcp_size: int = 1
) -> int:
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if dcp_size <= 0:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if any(item_len < page_size for item_len in kv_item_lens):
        raise ValueError(
            "PD DCP pack requires each kv_item_len to span at least one page, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    if any(item_len % page_size != 0 for item_len in kv_item_lens):
        raise ValueError(
            "PD DCP pack requires page-aligned kv_item_lens, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    token_item_lens = [item_len // page_size for item_len in kv_item_lens]
    rank_tokens = (max_tokens + dcp_size - 1) // dcp_size
    return dcp_size * rank_tokens * sum(token_item_lens)


def try_pack_dcp_src(
    *,
    pack_buffer: StagingBuffer,
    kv_data_ptrs: Sequence[int],
    src_token_indices: npt.NDArray[np.integer],
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
    pack_offset_bytes: int = 0,
    pack_capacity_bytes: Optional[int] = None,
    page_size: int = 0,
    src_page_bytes: Optional[Sequence[int]] = None,
    src_in_page_offsets: Optional[Sequence[int]] = None,
    wait_producer: bool = True,
    sync: bool = True,
    slot_index: int = 0,
    done_event=None,
) -> Optional[Tuple[List[int], npt.NDArray[np.int64]]]:
    if pack_offset_bytes < 0:
        raise ValueError(
            f"pack_offset_bytes must be non-negative, got {pack_offset_bytes}"
        )
    n = int(src_token_indices.size)
    if n == 0:
        empty = np.empty((0,), dtype=np.int64)
        return [], empty
    required = n * sum(int(item_len) for item_len in token_item_lens)
    required_end = pack_offset_bytes + required
    if (
        pack_capacity_bytes is not None and required > pack_capacity_bytes
    ) or not pack_buffer.fits(required_end):
        logger.warning(
            "PD DCP pack buffer too small for byte range [%s, %s) "
            "(have %s, region capacity %s); "
            "falling back to per-token RDMA",
            pack_offset_bytes,
            required_end,
            pack_buffer.get_size(),
            pack_capacity_bytes,
        )
        return None

    pack = pack_buffer.buffer.narrow(0, pack_offset_bytes, required)
    gather_stream = pack_buffer.get_gather_stream()
    if wait_producer:
        gather_stream.wait_stream(pack_buffer.producer_stream())
    has_paged = page_size > 0 and src_page_bytes is not None and any(
        int(pb) > 0 for pb in src_page_bytes
    )
    with device_stream_context(gather_stream):
        if pack.is_cuda:
            src_np = np.ascontiguousarray(src_token_indices, dtype=np.int64)
            row_cpu, row_indices = _get_cuda_i64_scratch(
                pack_buffer,
                "_dcp_row_scratch",
                n,
                pack.device,
                slot_index=slot_index,
            )
            row_cpu.copy_(torch.from_numpy(src_np))
            row_indices.copy_(row_cpu, non_blocking=True)

            meta_gpu, max_item_len, has_paged_cached, static_i32_aligned = (
                _get_cached_static_pack_metadata(
                    pack_buffer,
                    kv_data_ptrs,
                    token_item_lens,
                    src_token_item_lens,
                    page_size,
                    src_page_bytes,
                    src_in_page_offsets,
                    pack.device,
                )
            )
            use_i32 = (
                static_i32_aligned
                and pack.dtype == torch.uint8
                and pack.is_contiguous()
                and (pack.data_ptr() & 3) == 0
                and (pack.numel() & 3) == 0
            )
            extra_kwargs = {
                "src_metadata": meta_gpu,
                "scale_pack_offset": True,
                "max_item_len": max_item_len,
                "has_paged": has_paged_cached,
                "use_i32": use_i32,
            }
            if has_paged_cached:
                extra_kwargs["page_size"] = page_size
                extra_kwargs["src_page_bytes"] = src_page_bytes
                extra_kwargs["src_in_page_offsets"] = src_in_page_offsets
            copy_mla_rows_into_pack(
                kv_data_ptrs,
                row_indices,
                pack,
                token_item_lens,
                src_token_item_lens,
                **extra_kwargs,
            )
        else:
            row_indices = torch.as_tensor(
                src_token_indices, device=pack.device, dtype=torch.int64
            )
            if has_paged:
                copy_mla_rows_into_pack(
                    kv_data_ptrs,
                    row_indices,
                    pack,
                    token_item_lens,
                    src_token_item_lens,
                    page_size=page_size,
                    src_page_bytes=src_page_bytes,
                    src_in_page_offsets=src_in_page_offsets,
                )
            else:
                copy_mla_rows_into_pack(
                    kv_data_ptrs,
                    row_indices,
                    pack,
                    token_item_lens,
                    src_token_item_lens,
                )
    if sync:
        gather_stream.synchronize()
    elif done_event is not None:
        done_event.record(gather_stream)

    packed_ptrs: List[int] = []
    offset = 0
    base = pack_buffer.get_ptr() + pack_offset_bytes
    for item_len in token_item_lens:
        packed_ptrs.append(base + offset)
        offset += n * int(item_len)
    return packed_ptrs, np.arange(n, dtype=np.int64)


def dsa_index_k_item_lens(kv_args) -> List[int]:
    if kv_args.dsa_index_k_token_bytes is None:
        return []
    from sglang.srt.disaggregation.base.conn import StateType

    return [
        item_len
        for state_type, item_lens in zip(kv_args.state_types, kv_args.state_item_lens)
        if state_type == StateType.DSA
        for item_len in item_lens
    ]


def init_dcp_pack_buffers(
    register_fn,
    kv_args,
    count: int,
    dcp_size: int,
    max_tokens: int,
    *,
    device_type: str,
    include_draft: bool = False,
) -> List[StagingBuffer]:
    from sglang.srt.disaggregation.common.staging_handler import (
        _bare_device_type,
        _get_custom_mem_pool,
    )

    device_type = _bare_device_type(device_type)
    # copy_mla_rows_into_pack packs kv_data_ptrs as int64, which rejects XPU
    # pointers with bit 63 set; no buffers routes callers to per-token RDMA.
    if device_type != "cuda":
        logger.info("PD DCP pack disabled on %s; using per-token transfer", device_type)
        return []

    kv_item_lens = kv_args.kv_item_lens
    if not include_draft and kv_args.num_draft_entries:
        kv_item_lens = kv_item_lens[: -kv_args.num_draft_entries]
    # Note(kpham-sgl): size = dcp_size x ceil(max_tokens / dcp_size)
    # x sum(per-layer token bytes). At 32,768 tokens and 61 MLA layers
    # x 576 bf16 dims x 2 B: 2.14 GiB/buffer, 8.58 GiB for 4 queues.
    size_bytes = dcp_pack_buffer_bytes(
        kv_item_lens, kv_args.page_size, max_tokens, dcp_size
    )
    index_k_token_bytes = sum(
        item_len // kv_args.page_size for item_len in dsa_index_k_item_lens(kv_args)
    )
    size_bytes += dcp_size * -(-max_tokens // dcp_size) * index_k_token_bytes
    gpu_id = kv_args.gpu_id
    device = f"{device_type}:{gpu_id}"
    custom_mem_pool, _ = _get_custom_mem_pool(device)

    buffers = []
    for _ in range(count):
        buf = StagingBuffer(size_bytes, device, gpu_id, custom_mem_pool=custom_mem_pool)
        register_fn(buf.get_ptr(), buf.get_size())
        buffers.append(buf)
    logger.info(
        "PD DCP pack buffers allocated: %d x %.1f MB (max_tokens=%d)",
        count,
        size_bytes / (1024 * 1024),
        max_tokens,
    )
    return buffers
