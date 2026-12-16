"""Page-granular host-to-device copies for HiCache's ``direct`` io backend."""

from __future__ import annotations

import ctypes
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# One strided copy moves up to 2048 pages (128k tokens, 75 MB of one layer's latent KV).
MAX_PAGES_PER_COPY = 2048
# The batch copy API spends about 1 us of CPU per page, a strided copy about 10 us.
MIN_PAGES_PER_COPY = 16
_HOST_TO_DEVICE = 1

_MEMCPY_2D_UNSET = object()
_memcpy_2d_cached = _MEMCPY_2D_UNSET
_memcpy_2d_warned = False


class _MergeCopyTracker:
    __slots__ = ("merged",)

    def __init__(self) -> None:
        self.merged = False


_active_merge_tracker: ContextVar[Optional[_MergeCopyTracker]] = ContextVar(
    "_active_merge_tracker", default=None
)


@contextmanager
def track_merged_page_copies():
    """Track whether any layer inside this scope submitted a merged 2D copy."""
    tracker = _MergeCopyTracker()
    token = _active_merge_tracker.set(tracker)
    try:
        yield tracker
    finally:
        _active_merge_tracker.reset(token)


@cache
def merge_page_copies() -> bool:
    """Whether host-to-device page copies are merged (SGLANG_OPT_HICACHE_MERGE_PAGE_COPIES)."""
    return envs.SGLANG_OPT_HICACHE_MERGE_PAGE_COPIES.get()


def _reset_memcpy_2d_cache() -> None:
    global _memcpy_2d_cached, _memcpy_2d_warned
    _memcpy_2d_cached = _MEMCPY_2D_UNSET
    _memcpy_2d_warned = False


def _configure_memcpy_2d_fn(memcpy):
    memcpy.restype = ctypes.c_int
    # cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
    #                   size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream)
    memcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    return memcpy


def _load_memcpy_2d_async():
    try:
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            find_loaded_library,
        )

        so_path = find_loaded_library("libcudart")
        if so_path:
            return _configure_memcpy_2d_fn(ctypes.CDLL(so_path).cudaMemcpy2DAsync)
    except Exception:
        pass
    return _configure_memcpy_2d_fn(ctypes.CDLL(None).cudaMemcpy2DAsync)


def _memcpy_2d_async():
    """``cudaMemcpy2DAsync`` from the CUDA runtime this process has loaded.

    Returns ``None`` if unavailable. Negative results are cached only once the
    CUDA runtime is initialized so an early probe before CUDA init does not
    permanently disable merged copies.
    """
    global _memcpy_2d_cached, _memcpy_2d_warned
    if _memcpy_2d_cached is not _MEMCPY_2D_UNSET:
        return _memcpy_2d_cached
    try:
        fn = _load_memcpy_2d_async()
        _memcpy_2d_cached = fn
        return fn
    except (AttributeError, OSError):
        if torch.cuda.is_initialized():
            _memcpy_2d_cached = None
            if not _memcpy_2d_warned:
                _memcpy_2d_warned = True
                logger.warning(
                    "cudaMemcpy2DAsync symbol unavailable; falling back to unmerged "
                    "HiCache direct page copies."
                )
        return None


def copy_pages_direct(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    page_size: int,
    copy_pages,
) -> None:
    """Copy pages from the host tensor ``src`` to one layer's device tensor ``dst``.

    Every ``page_size``-th element of ``src_indices`` / ``dst_indices`` addresses one page,
    as in ``transfer_kv_per_layer_direct_pf_lf`` (``copy_pages``), which this falls back to.
    """
    merge = (
        merge_page_copies()
        and src_indices.numel()
        and not (src_indices.is_cuda or dst_indices.is_cuda)
    )
    if merge:
        _copy_merged_pages(
            src, dst, src_indices, dst_indices, layer_id, page_size, copy_pages
        )
    else:
        _copy_pages(src, dst, src_indices, dst_indices, layer_id, page_size, copy_pages)


def _copy_pages(
    src, dst, src_indices, dst_indices, layer_id, page_size, copy_pages
) -> None:
    copy_pages(
        src_ptrs=[src],
        dst_ptrs=[dst],
        src_indices=src_indices,
        dst_indices=dst_indices,
        layer_id=layer_id,
        page_size=page_size,
    )


def _copy_merged_pages(
    src, dst, src_indices, dst_indices, layer_id, page_size, copy_pages
) -> None:
    """Pages that follow each other on both sides go as strided copies, the rest as one batch.

    Pages of one layer are not contiguous in the host tensor (layers sit inside a page), so a
    run of ``n`` pages is one 2D copy of ``n`` rows spaced by the host page stride.
    """
    memcpy_2d = _memcpy_2d_async()
    if memcpy_2d is None:
        _copy_pages(src, dst, src_indices, dst_indices, layer_id, page_size, copy_pages)
        return
    src_pages = src_indices[::page_size].long() // page_size
    dst_starts = dst_indices[::page_size].long()
    num_pages = src_pages.numel()
    adjacent = (src_pages[1:] == src_pages[:-1] + 1) & (
        dst_starts[1:] == dst_starts[:-1] + page_size
    )
    run_starts = torch.cat(
        (torch.zeros(1, dtype=torch.int64), torch.nonzero(~adjacent).flatten() + 1)
    )
    run_lengths = torch.diff(run_starts, append=torch.tensor([num_pages]))
    merged = torch.zeros(num_pages, dtype=torch.bool)
    element_size = src.element_size()
    src_page, src_layer = (stride * element_size for stride in src.stride()[:2])
    dst_row = dst.stride(0) * element_size
    dst_page = page_size * dst_row
    did_merge = False
    for start, length in zip(run_starts.tolist(), run_lengths.tolist()):
        if length < MIN_PAGES_PER_COPY:
            continue
        merged[start : start + length] = True
        for offset in range(0, length, MAX_PAGES_PER_COPY):
            count = min(MAX_PAGES_PER_COPY, length - offset)
            code = memcpy_2d(
                dst.data_ptr() + int(dst_starts[start + offset]) * dst_row,
                dst_page,
                src.data_ptr()
                + int(src_pages[start + offset]) * src_page
                + layer_id * src_layer,
                src_page,
                dst_page,
                count,
                _HOST_TO_DEVICE,
                torch.cuda.current_stream().cuda_stream,
            )
            if code != 0:
                raise RuntimeError(f"cudaMemcpy2DAsync failed with error {code}")
            did_merge = True
    if did_merge:
        tracker = _active_merge_tracker.get()
        if tracker is not None:
            tracker.merged = True
    if not bool(merged.all()):
        # The batch copy reads only each entry's first index but needs all of them present.
        starts = torch.arange(0, src_indices.numel(), page_size)[
            torch.nonzero(~merged).flatten()
        ]
        entries = (starts[:, None] + torch.arange(page_size)[None, :]).flatten()
        _copy_pages(
            src,
            dst,
            src_indices[entries],
            dst_indices[entries],
            layer_id,
            page_size,
            copy_pages,
        )
