"""Unit tests for Fp4Indexer prefill LiteTopK integration."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa import dsa_fp4_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_stub_fp4_indexer(*, n_heads: int = 32, head_dim: int = 128, topk: int = 2048):
    indexer = Fp4Indexer.__new__(Fp4Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_heads = n_heads
    indexer.head_dim = head_dim
    indexer.index_topk = topk
    indexer.num_init_tokens = 0
    indexer.num_local_tokens = 0
    return indexer


def _init_use_prefill_lite_topk(
    *,
    env_lite: bool = True,
    env_fuse: bool = True,
    fp4_supported: bool = True,
    n_heads: int = 32,
    head_dim: int = 128,
    index_topk: int = 2048,
    num_init_tokens: int = 0,
    num_local_tokens: int = 0,
) -> bool:
    def fake_super_init(self, *args, **kwargs):
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = index_topk
        self.num_init_tokens = num_init_tokens
        self.num_local_tokens = num_local_tokens
        self.use_prefill_lite_topk = False

    with (
        patch.object(dsa_fp4_indexer.Indexer, "__init__", fake_super_init),
        patch.object(
            dsa_fp4_indexer.envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK,
            "get",
            return_value=env_lite,
        ),
        patch.object(
            dsa_fp4_indexer.envs.SGLANG_DSA_FUSE_TOPK,
            "get",
            return_value=env_fuse,
        ),
        patch.object(
            dsa_fp4_indexer, "is_fp4_indexer_supported", return_value=fp4_supported
        ),
    ):
        indexer = Fp4Indexer()
    return indexer.use_prefill_lite_topk


class TestFp4IndexerLiteTopK(CustomTestCase):
    def test_enablement_gates(self):
        self.assertTrue(_init_use_prefill_lite_topk())
        self.assertTrue(_init_use_prefill_lite_topk(n_heads=64, index_topk=512))
        self.assertTrue(_init_use_prefill_lite_topk(n_heads=32, index_topk=1024))

        for name, overrides in (
            ("env_lite_off", dict(env_lite=False)),
            ("env_fuse_off", dict(env_fuse=False)),
            ("arch_unsupported", dict(fp4_supported=False)),
            ("bad_heads", dict(n_heads=16)),
            ("bad_head_dim", dict(head_dim=64)),
            ("bad_topk", dict(index_topk=256)),
            ("init_tokens", dict(num_init_tokens=4)),
            ("local_tokens", dict(num_local_tokens=8)),
        ):
            with self.subTest(name=name):
                self.assertFalse(_init_use_prefill_lite_topk(**overrides))

    def test_prefill_lite_topk_pads_kv_to_multiple_of_4_and_transforms_paged(self):
        indexer = _make_stub_fp4_indexer(n_heads=32, head_dim=128, topk=512)
        rows, keys = 6, 13  # keys % 4 == 1 -> requires 3 rows of tail padding

        q_bf16 = torch.randn((rows, 32, 128), dtype=torch.bfloat16)
        weights_fp32 = torch.randn((rows, 32), dtype=torch.float32)
        k_raw = torch.randint(-128, 127, (keys, 64), dtype=torch.int8)
        k_fp8 = k_raw.view(torch.float8_e4m3fn)
        k_sf_i32 = torch.arange(1, keys + 1, dtype=torch.int32)
        k_scale = k_sf_i32.view(torch.float32)
        ks = torch.zeros((rows,), dtype=torch.int32)
        ke = torch.full((rows,), keys, dtype=torch.int32)
        out = torch.full((rows, 512), -1, dtype=torch.int32)

        captured = {}
        page_table = torch.tensor([[10, 20]], dtype=torch.int32)
        token_to_batch = torch.zeros((rows + 2,), dtype=torch.int32)
        metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(topk_indices_offset=None, page_size=64),
            topk_transform_method=TopkTransformMethod.PAGED,
            get_page_table_64=lambda: page_table,
            get_token_to_batch_idx=lambda: token_to_batch,
        )

        def fake_quant(q):
            return (
                torch.full((rows, 32, 64), 7, dtype=torch.int8),
                torch.full((rows, 32), 127, dtype=torch.int32),
            )

        def fake_fp4_topk(
            q_fp4, q_sf, weights, kv_fp4, kv_sf, ks_arg, ke_arg, topk, *, out_offsets, out
        ):
            captured["q_fp4"] = q_fp4
            captured["q_sf"] = q_sf
            captured["weights"] = weights
            captured["kv_fp4"] = kv_fp4
            captured["kv_sf"] = kv_sf
            captured["out_offsets"] = out_offsets
            captured["topk"] = topk
            out[:, 0] = 3
            return out

        def fake_page_transform(out_tensor, pt, t2b, page_size):
            captured["pt_shape"] = tuple(pt.shape)
            captured["t2b_len"] = t2b.shape[0]
            captured["page_size"] = page_size
            out_tensor[:, 0] = pt[t2b, 0] * page_size + out_tensor[:, 0]

        with (
            patch.object(indexer, "_quantize_fp4", side_effect=fake_quant),
            patch.object(dsa_fp4_indexer, "fp4_indexer_topk", side_effect=fake_fp4_topk),
            patch.object(
                dsa_fp4_indexer,
                "topk_page_table_transform_",
                side_effect=fake_page_transform,
            ),
        ):
            indexer._prefill_lite_topk(
                q_bf16, weights_fp32, k_fp8, k_scale, ks, ke, metadata, out
            )

        self.assertEqual(captured["q_fp4"].dtype, torch.int8)
        self.assertEqual(captured["q_sf"].dtype, torch.int32)
        self.assertEqual(captured["weights"].dtype, torch.bfloat16)
        self.assertTrue(captured["weights"].is_contiguous())
        self.assertEqual(captured["kv_fp4"].shape, (16, 64))
        self.assertEqual(captured["kv_fp4"].dtype, torch.int8)
        self.assertTrue(torch.equal(captured["kv_fp4"][:keys], k_raw))
        self.assertTrue(torch.equal(captured["kv_fp4"][keys:], torch.zeros((3, 64), dtype=torch.int8)))
        self.assertEqual(captured["kv_sf"].shape, (16,))
        self.assertEqual(captured["kv_sf"].dtype, torch.int32)
        self.assertTrue(torch.equal(captured["kv_sf"][:keys], k_sf_i32))
        self.assertTrue(torch.equal(captured["kv_sf"][keys:], torch.zeros((3,), dtype=torch.int32)))
        self.assertIsNone(captured["out_offsets"])
        self.assertEqual(captured["topk"], 512)
        self.assertEqual(captured["t2b_len"], rows)
        self.assertEqual(captured["page_size"], 64)
        self.assertTrue(torch.equal(out[:, 0], torch.full((rows,), 643, dtype=torch.int32)))

    def test_prefill_lite_topk_ragged_slices_offsets_and_skips_page_transform(self):
        indexer = _make_stub_fp4_indexer(n_heads=32, head_dim=128, topk=2048)
        rows, keys = 4, 16  # already a multiple of 4
        q_bf16 = torch.randn((rows, 32, 128), dtype=torch.bfloat16)
        weights_fp32 = torch.randn((rows, 32), dtype=torch.float32)
        k_fp8 = torch.zeros((keys, 64), dtype=torch.int8).view(torch.float8_e4m3fn)
        k_scale = torch.zeros((keys,), dtype=torch.int32).view(torch.float32)
        ks = torch.zeros((rows,), dtype=torch.int32)
        ke = torch.full((rows,), keys, dtype=torch.int32)
        out = torch.full((rows, 2048), -1, dtype=torch.int32)
        offsets = torch.tensor([100, 100, 200, 200, 300, 300], dtype=torch.int32)
        metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(topk_indices_offset=offsets, page_size=64),
            topk_transform_method=TopkTransformMethod.RAGGED,
        )

        captured = {}

        def fake_quant(q):
            return (
                torch.zeros((rows, 32, 64), dtype=torch.int8),
                torch.zeros((rows, 32), dtype=torch.int32),
            )

        def fake_fp4_topk(
            q_fp4, q_sf, weights, kv_fp4, kv_sf, ks_arg, ke_arg, topk, *, out_offsets, out
        ):
            captured["kv_rows"] = kv_fp4.shape[0]
            captured["out_offsets"] = out_offsets.clone()
            out[:, 0] = out_offsets + 5
            return out

        def fail_page_transform(*args, **kwargs):
            raise AssertionError("RAGGED mode must not run page table transform")

        with (
            patch.object(indexer, "_quantize_fp4", side_effect=fake_quant),
            patch.object(dsa_fp4_indexer, "fp4_indexer_topk", side_effect=fake_fp4_topk),
            patch.object(
                dsa_fp4_indexer,
                "topk_page_table_transform_",
                side_effect=fail_page_transform,
            ),
        ):
            indexer._prefill_lite_topk(
                q_bf16, weights_fp32, k_fp8, k_scale, ks, ke, metadata, out
            )

        self.assertEqual(captured["kv_rows"], keys)
        self.assertTrue(torch.equal(captured["out_offsets"], offsets[:rows]))
        self.assertTrue(
            torch.equal(out[:, 0], torch.tensor([105, 105, 205, 205], dtype=torch.int32))
        )

    def test_prefill_lite_topk_empty_q_or_k_is_noop(self):
        indexer = _make_stub_fp4_indexer(n_heads=32, head_dim=128, topk=512)
        metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(topk_indices_offset=None, page_size=64),
            topk_transform_method=TopkTransformMethod.RAGGED,
        )
        out = torch.full((0, 512), -1, dtype=torch.int32)
        with patch.object(
            dsa_fp4_indexer,
            "fp4_indexer_topk",
            side_effect=AssertionError("must not launch on empty rows"),
        ):
            indexer._prefill_lite_topk(
                torch.empty((0, 32, 128), dtype=torch.bfloat16),
                torch.empty((0, 32), dtype=torch.float32),
                torch.zeros((8, 64), dtype=torch.int8).view(torch.float8_e4m3fn),
                torch.zeros((8,), dtype=torch.int32).view(torch.float32),
                torch.empty((0,), dtype=torch.int32),
                torch.empty((0,), dtype=torch.int32),
                metadata,
                out,
            )

    def test_write_index_k_cache_passes_dcp_sharding(self):
        indexer = _make_stub_fp4_indexer()
        buf = torch.zeros((2, 64 * 68), dtype=torch.uint8)
        key = torch.randn((4, 128), dtype=torch.bfloat16)
        loc = torch.tensor([0, 3, 11, 1000], dtype=torch.int64)
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_with_scale_buffer=lambda layer_id: buf,
        )
        captured = {}

        def fake_store(k, cache_buf, loc_arg, *, page_size, rne, dcp_size=1, dcp_rank=0):
            captured["k"] = k
            captured["buf"] = cache_buf
            captured["loc"] = loc_arg
            captured["page_size"] = page_size
            captured["rne"] = rne
            captured["dcp_size"] = dcp_size
            captured["dcp_rank"] = dcp_rank

        with (
            patch.object(dsa_fp4_indexer, "_index_k_dcp", return_value=(8, 3)),
            patch.object(
                dsa_fp4_indexer, "store_fp4_index_k_cache", side_effect=fake_store
            ),
        ):
            indexer._write_index_k_cache(
                forward_batch=SimpleNamespace(),
                pool=pool,
                layer_id=4,
                key=key,
                act_quant=None,
                out_cache_loc=loc,
            )

        self.assertIs(captured["buf"], buf)
        self.assertEqual(captured["page_size"], 64)
        self.assertTrue(captured["rne"])
        self.assertEqual(captured["dcp_size"], 8)
        self.assertEqual(captured["dcp_rank"], 3)
        self.assertTrue(torch.equal(captured["loc"], loc))

    def test_prepare_merged_k_gate_allows_fp4_indexer_with_fused_q_quant(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer

        indexer = _make_stub_fp4_indexer(n_heads=32, head_dim=128)
        indexer.rocm_nope_prologue = None
        indexer.bf16_head_gate = True
        indexer.skip_rope = True
        indexer.use_dsa_indexer_fusion = False
        indexer._wk_gate_weight = None
        indexer.wk = SimpleNamespace(weight=torch.randn((128, 3584), dtype=torch.bfloat16))
        indexer.weights_proj = SimpleNamespace(
            weight=torch.randn((32, 3584), dtype=torch.bfloat16)
        )

        with patch.object(dsa_indexer, "_is_cuda", True):
            indexer.prepare_merged_k_gate()

        # Fp4Indexer overrides _fused_q_quant to keep BF16 Q + indexer_head_gate,
        # so the merged [wk | weights_proj] path is safe to enable when tiny_gemm supports it.
        self.assertIsNotNone(indexer._wk_gate_weight)


if __name__ == "__main__":
    unittest.main()
