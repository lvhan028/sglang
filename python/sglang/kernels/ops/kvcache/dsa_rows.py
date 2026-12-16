"""Vectorized 16-byte (uint4) pack/scatter between DSA cache pages/rows and a staging buffer."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)


@cache_once
def _jit_dsa_rows():
    try:
        return load_jit(
            "dsa_rows",
            cuda_files=["dsa/active_rows.cuh"],
            cuda_wrappers=[("copy_active_rows", "copy_active_rows")],
        ).copy_active_rows
    except Exception as exc:
        logger.warning("DSA row copy JIT unavailable, using PyTorch: %s", exc)
        return None


def _as_u8_rows(tensor: torch.Tensor) -> torch.Tensor | None:
    if tensor.ndim < 2 or not tensor.is_contiguous():
        return None
    n_rows = tensor.shape[0]
    if n_rows == 0:
        row_elems = 1
        for dim in tensor.shape[1:]:
            row_elems *= dim
        row_bytes = row_elems * tensor.element_size()
        return tensor.view(torch.uint8).reshape(0, row_bytes)
    row_bytes = (tensor.numel() // n_rows) * tensor.element_size()
    if row_bytes <= 0 or row_bytes % 16 != 0:
        return None
    return tensor.view(torch.uint8).reshape(n_rows, row_bytes)


def copy_active_rows(
    pool: torch.Tensor,
    ids: torch.Tensor,
    compact: torch.Tensor,
    *,
    pack: bool,
) -> bool:
    """Pack or scatter deduplicated pages/rows with 16-byte vectorized accesses.

    Accepts any contiguous CUDA tensor whose per-row/page byte width and base
    pointer are 16-byte aligned (e.g. raw FP8 KV pages 36864 B, scaled FP8 KV
    pages 41984 B, BF16 KV pages 73728 B, FP4 Index-K pages 4352 B, FP8
    Index-K pages 8448 B, or token-level 576 B rows). Returns False when the
    caller should fall back to PyTorch indexing.
    """
    if (
        torch.version.cuda is None
        or not pool.is_cuda
        or not compact.is_cuda
        or not ids.is_cuda
        or pool.dtype != compact.dtype
        or ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
    ):
        return False
    pool_u8 = _as_u8_rows(pool)
    compact_u8 = _as_u8_rows(compact)
    if (
        pool_u8 is None
        or compact_u8 is None
        or pool_u8.shape[1] != compact_u8.shape[1]
        or compact_u8.shape[0] != ids.shape[0]
    ):
        return False
    if ids.shape[0] == 0:
        return True
    kernel = _jit_dsa_rows()
    return kernel is not None and bool(kernel(pool_u8, ids, compact_u8, pack))
