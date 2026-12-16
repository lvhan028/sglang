from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsa_rows import copy_active_rows
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=6, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize(
    "shape_tail,dtype",
    [
        ((576,), torch.uint8),  # token-level raw FP8 KV
        ((4352,), torch.uint8),  # FP4 Index-K page (64 * 68)
        ((8448,), torch.uint8),  # FP8 Index-K page (64 * 132)
        ((64, 1, 576), torch.float8_e4m3fn),  # raw FP8 latent KV page (36864 B)
        ((64, 1, 656), torch.uint8),  # scaled FP8 latent KV page (41984 B)
        ((64, 1, 576), torch.bfloat16),  # BF16 latent KV page (73728 B)
    ],
)
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n_active", [0, 1, 7, 16, 64])
def test_copy_active_rows_pack_and_scatter_exact(
    shape_tail: tuple[int, ...],
    dtype: torch.dtype,
    id_dtype: torch.dtype,
    n_active: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    capacity = 128
    g = torch.Generator(device="cpu").manual_seed(1234 + n_active)

    if dtype == torch.float8_e4m3fn:
        raw = torch.randint(
            0, 256, (capacity, *shape_tail), dtype=torch.uint8, generator=g
        )
        src = raw.to(device).view(torch.float8_e4m3fn)
        compact = torch.empty((n_active, *shape_tail), dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
        dst = torch.full((capacity, *shape_tail), 0xA5, dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
    elif dtype == torch.bfloat16:
        src = torch.randn((capacity, *shape_tail), dtype=dtype, generator=g).to(device)
        compact = torch.empty((n_active, *shape_tail), dtype=dtype, device=device)
        dst = torch.full((capacity, *shape_tail), -7.5, dtype=dtype, device=device)
    else:
        src = torch.randint(
            0, 256, (capacity, *shape_tail), dtype=dtype, generator=g
        ).to(device)
        compact = torch.empty((n_active, *shape_tail), dtype=dtype, device=device)
        dst = torch.full((capacity, *shape_tail), 0xA5, dtype=dtype, device=device)

    perm = torch.randperm(capacity, generator=g)[:n_active].to(
        device=device, dtype=id_dtype
    )

    assert copy_active_rows(src, perm, compact, pack=True)
    expected = src.index_select(0, perm.long())
    assert torch.equal(compact.view(torch.uint8), expected.view(torch.uint8))

    dst_ref = dst.clone()
    if n_active > 0:
        dst_ref.view(torch.uint8)[perm.long()] = compact.view(torch.uint8)
    assert copy_active_rows(dst, perm, compact, pack=False)
    assert torch.equal(dst.view(torch.uint8), dst_ref.view(torch.uint8))


def test_copy_active_rows_oob_and_fallback() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    pool = torch.randint(0, 256, (8, 4352), dtype=torch.uint8, device=device)
    ids = torch.tensor([-1, 2, 8, 5], dtype=torch.int32, device=device)
    compact = torch.full((4, 4352), 0x77, dtype=torch.uint8, device=device)

    assert copy_active_rows(pool, ids, compact, pack=True)
    assert torch.all(compact[0] == 0)
    assert torch.equal(compact[1], pool[2])
    assert torch.all(compact[2] == 0)
    assert torch.equal(compact[3], pool[5])

    dst = torch.full((8, 4352), 0x33, dtype=torch.uint8, device=device)
    assert copy_active_rows(dst, ids, compact, pack=False)
    assert torch.equal(dst[2], pool[2])
    assert torch.equal(dst[5], pool[5])
    for untouched in (0, 1, 3, 4, 6, 7):
        assert torch.all(dst[untouched] == 0x33)

    # Unaligned row width or CPU tensor must return False so callers fall back.
    unaligned_pool = torch.empty((4, 24), dtype=torch.uint8, device=device)
    unaligned_compact = torch.empty((2, 24), dtype=torch.uint8, device=device)
    ok_ids = torch.tensor([0, 1], dtype=torch.int64, device=device)
    assert not copy_active_rows(unaligned_pool, ok_ids, unaligned_compact, pack=True)
    assert not copy_active_rows(
        pool.cpu(), ok_ids.cpu(), compact[:2].cpu(), pack=True
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
