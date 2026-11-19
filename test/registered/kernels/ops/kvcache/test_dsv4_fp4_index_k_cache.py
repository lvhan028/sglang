from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
    gather_fp4_index_k,
    store_fp4_index_k_cache,
)
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import (
    quantize_fp4_indexer_ref,
    store_fp4_index_cache_ref,
)

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEAD_DIM = 128
FP4_DIM = HEAD_DIM // 2
SCALE_BYTES = 4
PAGE_SIZE = 64


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
def test_fp4_index_cache_store_layout(num_tokens: int) -> None:
    torch.manual_seed(num_tokens)
    num_pages = max(1, (num_tokens + PAGE_SIZE - 1) // PAGE_SIZE)
    x = torch.randn(num_tokens, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    loc = torch.randperm(num_pages * PAGE_SIZE, device=get_device())[:num_tokens].to(
        torch.int64
    )
    cache = torch.zeros(
        num_pages,
        PAGE_SIZE * (FP4_DIM + SCALE_BYTES),
        device=get_device(),
        dtype=torch.uint8,
    )

    store_fp4_index_k_cache(x, cache, loc, page_size=PAGE_SIZE)

    ref_fp4, ref_sf = quantize_fp4_indexer_ref(x)
    expected = store_fp4_index_cache_ref(ref_fp4, ref_sf, loc, num_pages)
    torch.testing.assert_close(cache, expected)


def test_fp4_index_cache_store_negative_slots() -> None:
    torch.manual_seed(42)
    num_pages = 2
    num_tokens = 24
    x = torch.randn(num_tokens, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    valid_locs = torch.tensor(
        [0, 5, 63, 64, 99, 127], device=get_device(), dtype=torch.int64
    )
    loc = torch.full((num_tokens,), -1, device=get_device(), dtype=torch.int64)
    loc[1] = -64
    loc[3] = -129
    valid_rows = torch.tensor([0, 4, 7, 11, 15, 23], device=get_device())
    loc[valid_rows] = valid_locs

    sentinel = 0x5A
    cache = torch.full(
        (num_pages, PAGE_SIZE * (FP4_DIM + SCALE_BYTES)),
        sentinel,
        device=get_device(),
        dtype=torch.uint8,
    )
    store_fp4_index_k_cache(x, cache, loc, page_size=PAGE_SIZE)

    ref_fp4, ref_sf = quantize_fp4_indexer_ref(x[valid_rows])
    expected = torch.full_like(cache, sentinel)
    ref_zero = store_fp4_index_cache_ref(ref_fp4, ref_sf, valid_locs, num_pages)
    for slot in valid_locs.tolist():
        page, off = divmod(slot, PAGE_SIZE)
        expected[page, off * FP4_DIM : (off + 1) * FP4_DIM] = ref_zero[
            page, off * FP4_DIM : (off + 1) * FP4_DIM
        ]
        s_off = PAGE_SIZE * FP4_DIM + off * SCALE_BYTES
        expected[page, s_off : s_off + SCALE_BYTES] = ref_zero[
            page, s_off : s_off + SCALE_BYTES
        ]
    torch.testing.assert_close(cache, expected)


@pytest.mark.parametrize("dcp_size", [2, 8])
def test_fp4_index_cache_store_dcp_sharding(dcp_size: int) -> None:
    torch.manual_seed(100 + dcp_size)
    num_pages = 2
    local_slots = num_pages * PAGE_SIZE
    global_slots = dcp_size * local_slots
    num_tokens = 128
    x = torch.randn(num_tokens, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    # Widened global slots exceed local_slots by up to dcp_size x (plus -1 sentinels).
    loc = torch.randperm(global_slots, device=get_device())[:num_tokens].to(torch.int64)
    loc[::17] = -1

    ref_fp4, ref_sf = quantize_fp4_indexer_ref(x)
    for dcp_rank in range(dcp_size):
        cache = torch.zeros(
            num_pages,
            PAGE_SIZE * (FP4_DIM + SCALE_BYTES),
            device=get_device(),
            dtype=torch.uint8,
        )
        store_fp4_index_k_cache(
            x,
            cache,
            loc,
            page_size=PAGE_SIZE,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        owned = (loc >= 0) & ((loc % dcp_size) == dcp_rank)
        local_loc = loc[owned] // dcp_size
        expected = store_fp4_index_cache_ref(
            ref_fp4[owned], ref_sf[owned], local_loc, num_pages
        )
        torch.testing.assert_close(cache, expected)


def test_fp4_index_cache_gather_negative_slots() -> None:
    torch.manual_seed(7)
    num_pages = 2
    x = torch.randn(10, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    write_loc = torch.tensor(
        [0, 3, 17, 63, 64, 65, 80, 95, 110, 127],
        device=get_device(),
        dtype=torch.int64,
    )
    cache = torch.zeros(
        num_pages,
        PAGE_SIZE * (FP4_DIM + SCALE_BYTES),
        device=get_device(),
        dtype=torch.uint8,
    )
    store_fp4_index_k_cache(x, cache, write_loc, page_size=PAGE_SIZE)
    ref_fp4, ref_sf = quantize_fp4_indexer_ref(x)

    query_slots = torch.tensor(
        [-1, 0, -64, 64, 127, -1], device=get_device(), dtype=torch.int64
    )
    payload, scales = gather_fp4_index_k(cache, query_slots, page_size=PAGE_SIZE)
    assert payload.shape == (6, FP4_DIM)
    assert scales.shape == (6,)
    assert (payload[[0, 2, 5]] == 0).all()
    assert (scales[[0, 2, 5]] == 0).all()
    payload_u8 = payload.view(torch.uint8)
    ref_sf_i32 = ref_sf.view(torch.int32)
    torch.testing.assert_close(payload_u8[1], ref_fp4[0])
    torch.testing.assert_close(scales[1], ref_sf_i32[0])
    torch.testing.assert_close(payload_u8[3], ref_fp4[4])
    torch.testing.assert_close(scales[3], ref_sf_i32[4])
    torch.testing.assert_close(payload_u8[4], ref_fp4[9])
    torch.testing.assert_close(scales[4], ref_sf_i32[9])


@pytest.mark.parametrize("rne", [False, True])
def test_fp4_index_cache_fused_store_matches_batched_store(rne: bool) -> None:
    """Below 4096 tokens the store quantizes in the store kernel; the bytes must
    equal the batched quantize-then-store path."""
    num_tokens, num_pages = 4096, 4096 // PAGE_SIZE
    torch.manual_seed(int(rne))
    x = torch.randn(num_tokens, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    x[0] = 0
    x[1] *= 1e-6
    loc = torch.randperm(num_tokens, device=get_device()).to(torch.int64)
    shape = (num_pages, PAGE_SIZE * (FP4_DIM + SCALE_BYTES))
    batched = torch.zeros(shape, device=get_device(), dtype=torch.uint8)
    fused = torch.zeros(shape, device=get_device(), dtype=torch.uint8)

    store_fp4_index_k_cache(x, batched, loc, page_size=PAGE_SIZE, rne=rne)
    for part in (slice(0, 2048), slice(2048, 4096)):
        store_fp4_index_k_cache(x[part], fused, loc[part], page_size=PAGE_SIZE, rne=rne)

    torch.testing.assert_close(fused, batched)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
