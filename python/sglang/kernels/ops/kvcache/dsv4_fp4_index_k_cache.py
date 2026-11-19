from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_K_SLOT_BYTES
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_row,
    quantize_fp4_indexer_tensor,
)

# quantize_fp4_indexer_tensor batches rows per CTA from this many tokens.
_FUSED_STORE_MAX_TOKENS = 4096


@triton.jit
def _quantize_store_fp4_index_k_cache_kernel(
    x,
    cache,
    loc,
    page_size: tl.constexpr,
    cache_stride: tl.constexpr,
    dcp_size: tl.constexpr,
    dcp_rank: tl.constexpr,
    RNE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token_id = tl.program_id(0)
    # int64: a strided page offset can exceed int32 range.
    cache_loc = tl.load(loc + token_id).to(tl.int64)
    if cache_loc < 0:
        return
    if dcp_size > 1:
        if (cache_loc % dcp_size) != dcp_rank:
            return
        cache_loc = cache_loc // dcp_size

    offsets = tl.arange(0, BLOCK)
    row = x + token_id * (2 * BLOCK)
    values = tl.load(row + tl.arange(0, 2 * BLOCK)).to(tl.float32)
    v0 = tl.load(row + offsets * 2).to(tl.float32)
    v1 = tl.load(row + offsets * 2 + 1).to(tl.float32)
    k, sf = quantize_fp4_indexer_row(
        values, v0, v1, BLOCK_N=2 * BLOCK, GROUP_N=32, RNE=RNE
    )

    page = cache_loc // page_size
    page_offset = cache_loc - page * page_size
    tl.store(
        cache + page * cache_stride + page_offset * BLOCK + offsets,
        k,
    )
    sf_offsets = tl.arange(0, 4)
    tl.store(
        cache + page * cache_stride + page_size * BLOCK + page_offset * 4 + sf_offsets,
        (sf >> (sf_offsets * 8)) & 0xFF,
    )


@triton.jit
def _store_fp4_index_k_cache_kernel(
    k_fp4,
    k_sf,
    cache,
    loc,
    page_size: tl.constexpr,
    cache_stride: tl.constexpr,
    BLOCK: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    dcp_rank,
):
    token_id = tl.program_id(0)
    # int64: a strided page offset can exceed int32 range.
    cache_loc = tl.load(loc + token_id).to(tl.int64)
    if cache_loc < 0:
        return
    if DCP_SIZE > 1:
        if (cache_loc % DCP_SIZE) != dcp_rank:
            return
        cache_loc = cache_loc // DCP_SIZE

    offsets = tl.arange(0, BLOCK)
    page = cache_loc // page_size
    page_offset = cache_loc - page * page_size

    k = tl.load(k_fp4 + token_id * BLOCK + offsets)
    tl.store(cache + page * cache_stride + page_offset * BLOCK + offsets, k)

    sf = tl.load(k_sf + token_id)
    sf_offsets = tl.arange(0, 4)
    sf_bytes = (sf >> (sf_offsets * 8)) & 0xFF
    tl.store(
        cache + page * cache_stride + page_size * BLOCK + page_offset * 4 + sf_offsets,
        sf_bytes,
    )


def store_fp4_index_k_cache(
    input: torch.Tensor,
    cache: torch.Tensor,
    loc: torch.Tensor,
    *,
    page_size: int,
    rne: bool = False,
    dcp_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    assert input.shape[-1] == 128
    assert dcp_size >= 1 and 0 <= dcp_rank < dcp_size, (
        f"invalid dcp_size/dcp_rank: {dcp_size}, {dcp_rank}"
    )
    input = input.contiguous()
    n_tokens = input.numel() // input.shape[-1]
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES
    # Pages may be slices of larger per-page entries; the kernel follows stride(0).
    assert cache.stride(1) == 1, f"{cache.stride()=}"
    if not loc.is_contiguous():
        loc = loc.contiguous()
    assert loc.numel() == n_tokens, f"{loc.shape=} != ({n_tokens},)"

    if n_tokens == 0:
        return
    cache_stride = cache.stride(0) if cache.shape[0] > 1 else cache.shape[1]
    if n_tokens < _FUSED_STORE_MAX_TOKENS:
        _quantize_store_fp4_index_k_cache_kernel[(n_tokens,)](
            input,
            cache,
            loc,
            page_size,
            cache_stride,
            dcp_size,
            dcp_rank,
            RNE=rne,
            BLOCK=64,
        )
        return
    k_fp4, k_sf = quantize_fp4_indexer_tensor(input, rne=rne)
    assert k_fp4.shape == (n_tokens, 64)
    assert k_sf.shape == (n_tokens,)
    _store_fp4_index_k_cache_kernel[(n_tokens,)](
        k_fp4.view(torch.uint8),
        k_sf,
        cache,
        loc,
        page_size,
        cache_stride,
        BLOCK=64,
        DCP_SIZE=dcp_size,
        dcp_rank=dcp_rank,
    )


@triton.jit
def _gather_fp4_index_k_kernel(
    cache,
    cache_stride,
    slots,
    payload,
    scales,
    n,
    page_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # int32 view of a page: page_size * 16 payload words, then page_size scale words.
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_valid = rows < n
    slot = tl.load(slots + rows, row_valid, -1).to(tl.int64)
    slot_valid = row_valid & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)
    page = safe_slot // page_size
    offset = safe_slot - page * page_size
    page_base = cache + page * cache_stride
    words = tl.arange(0, 16)
    payload_words = tl.load(
        page_base[:, None] + offset[:, None] * 16 + words[None, :],
        slot_valid[:, None],
        0,
    )
    tl.store(
        payload + rows[:, None].to(tl.int64) * 16 + words[None, :],
        payload_words,
        row_valid[:, None],
    )
    tl.store(
        scales + rows,
        tl.load(page_base + page_size * 16 + offset, slot_valid, 0),
        row_valid,
    )


def gather_fp4_index_k(
    cache: torch.Tensor, slots: torch.Tensor, *, page_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed fp4 rows at ``slots`` of the index-K ``cache`` (``[pages, page_size *
    68]`` uint8, ``store_fp4_index_k_cache``'s layout): (payload int8 ``[n, 64]``,
    ue8m0 scales packed int32 ``[n]``), the layout ``quantize_fp4_indexer_tensor``
    returns."""
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES and cache.stride(1) == 1
    # The kernel addresses slots as `slots + rows`, so a strided view would be read
    # as if its elements were packed.
    assert slots.is_contiguous()
    words = cache.view(torch.int32)
    n = slots.shape[0]
    payload = torch.empty((n, 16), device=cache.device, dtype=torch.int32)
    scales = torch.empty((n,), device=cache.device, dtype=torch.int32)
    if n > 0:
        block_rows = 64
        _gather_fp4_index_k_kernel[(triton.cdiv(n, block_rows),)](
            words,
            words.stride(0),
            slots,
            payload,
            scales,
            n,
            page_size,
            BLOCK_ROWS=block_rows,
            num_warps=4,
        )
    return payload.view(torch.int8), scales
