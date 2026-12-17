"""Pure 0-SM C++ batched host<->device page copy for HiCache ``direct`` io backend.

Uses CUDA Copy Engines exclusively (zero GPU SM launches):
- Contiguous multi-page runs (>= ``min_pages_for_3d``) go through
  ``cudaMemcpy3DBatchAsync`` on CUDA 13.0+ (falling back to ``cudaMemcpy2DAsync``).
- Short/scattered runs go through ``cudaMemcpyBatchAsync`` on CUDA 12.8+
  (falling back to ``cudaMemcpyAsync``) in layer-outer, page-inner order.
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch

from sglang.kernels.jit.utils import cache_once, is_hip_runtime, load_jit

logger = logging.getLogger(__name__)

_DEV_PTRS_CACHE: dict[tuple[int, ...], torch.Tensor] = {}
_DEV_PTRS_CACHE_MAX = 128


def _get_cached_dev_ptrs(dev_tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    key = tuple(t.data_ptr() for t in dev_tensors)
    cached = _DEV_PTRS_CACHE.get(key)
    if cached is not None:
        return cached
    tensor = torch.tensor(key, dtype=torch.int64, device="cpu")
    if len(_DEV_PTRS_CACHE) >= _DEV_PTRS_CACHE_MAX:
        _DEV_PTRS_CACHE.clear()
    _DEV_PTRS_CACHE[key] = tensor
    return tensor


@cache_once
def _jit_direct_batch_copy_module():
    if is_hip_runtime() or torch.version.cuda is None:
        return None
    try:
        mod = load_jit(
            "hicache_direct_batch_copy",
            cpp_files=["kvcacheio/direct_batch_copy.h"],
            cpp_wrappers=[
                ("init_direct_batch_copy", "sglang::init_direct_batch_copy"),
                ("copy_pages_direct_batch", "sglang::copy_pages_direct_batch"),
            ],
            extra_ldflags=["-ldl"],
        )
    except Exception as exc:
        logger.warning(
            "HiCache direct batch copy JIT unavailable, using Python fallback: %s",
            exc,
        )
        return None

    mod.init_direct_batch_copy("")
    return mod


def copy_pages_direct_batch(
    host_tensor: torch.Tensor,
    dev_tensors: Sequence[torch.Tensor],
    host_indices: torch.Tensor,
    dev_indices: torch.Tensor,
    *,
    start_layer_id: int = 0,
    page_size: int = 1,
    min_pages_for_3d: int = 16,
    max_pages_per_op: int = 2048,
    is_d2h: bool = False,
) -> int | None:
    """Copy paged KV/state tensors between page-first host memory and layer-first device buffers.

    Returns the number of merged 2D/3D run operations submitted (``>= 0``), or ``None``
    when the JIT backend is unavailable or inputs do not satisfy the fast-path contract
    so the caller should fall back.
    """
    if (
        not dev_tensors
        or host_indices.numel() == 0
        or host_indices.is_cuda
        or dev_indices.is_cuda
        or host_tensor.is_cuda
        or host_tensor.ndim < 2
        or page_size <= 0
        or host_indices.numel() != dev_indices.numel()
        or host_indices.numel() % page_size != 0
    ):
        return None

    first_dev = dev_tensors[0]
    if not first_dev.is_cuda:
        return None
    elem_size = host_tensor.element_size()
    if first_dev.element_size() != elem_size:
        return None
    dev_row_stride = first_dev.stride(0)
    dev_device = first_dev.device
    for t in dev_tensors[1:]:
        if (
            t.device != dev_device
            or t.element_size() != elem_size
            or t.stride(0) != dev_row_stride
        ):
            return None

    mod = _jit_direct_batch_copy_module()
    if mod is None:
        return None

    if host_indices.dtype not in (torch.int64, torch.int32):
        host_indices = host_indices.to(dtype=torch.int64)
    if dev_indices.dtype not in (torch.int64, torch.int32):
        dev_indices = dev_indices.to(dtype=torch.int64)
    if not host_indices.is_contiguous():
        host_indices = host_indices.contiguous()
    if not dev_indices.is_contiguous():
        dev_indices = dev_indices.contiguous()

    dev_ptrs = _get_cached_dev_ptrs(dev_tensors)
    host_page_stride_bytes = host_tensor.stride(0) * elem_size
    host_layer_stride_bytes = host_tensor.stride(1) * elem_size
    dev_row_stride_bytes = dev_row_stride * elem_size
    stream_ptr = int(torch.cuda.current_stream(dev_device).cuda_stream)
    device_id = (
        dev_device.index
        if dev_device.index is not None
        else torch.cuda.current_device()
    )

    merged_ops = int(
        mod.copy_pages_direct_batch(
            int(host_tensor.data_ptr()),
            int(host_page_stride_bytes),
            int(host_layer_stride_bytes),
            dev_ptrs,
            int(dev_row_stride_bytes),
            int(start_layer_id),
            int(page_size),
            int(min_pages_for_3d),
            int(max_pages_per_op),
            bool(is_d2h),
            int(device_id),
            stream_ptr,
            host_indices,
            dev_indices,
        )
    )
    if merged_ops < 0:
        return None
    return merged_ops
