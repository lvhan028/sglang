"""CPU unit tests for sharded-index-K DCP routing in DeepseekSparseAttnBackend._forward_trtllm.

Under sharded index-K DCP (Kimi-K3.1), the decode / target-verify indexer runs
``dcp_local_topk`` which already compacts this rank's owned physical KV slots
into ``topk_indices`` and writes their per-row counts into
``metadata.dcp_topk_length``. Re-running ``localize_dcp_page_table`` in
``_forward_trtllm`` double-filters (``slot % dcp_size == dcp_rank``) and
double-divides (``slot // dcp_size``), corrupting both ``prims_ts`` and
``trtllm`` DCP decode attention.
"""

from __future__ import annotations

import unittest
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_dcp import DcpPageTableCache
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _routed(pool):
    pool.start_layer, pool.layer_transfer_counter = 0, None
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _cpu_reference_sparse_mla(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sm_scale: float,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sparse MLA reference returning (out [B, H, v_dim], base-e lse [B, H])."""
    rows, heads, _ = q.shape
    out = torch.zeros((rows, heads, v_dim), dtype=torch.float32)
    lse = torch.full((rows, heads), float("-inf"), dtype=torch.float32)
    for r in range(rows):
        n = int(lengths[r].item())
        if n == 0:
            continue
        slots = indices[r, :n].long()
        k = kv_rows[slots]  # [n, D]
        logits = (q[r] @ k.T) * sm_scale  # [H, n]
        lse[r] = torch.logsumexp(logits, dim=-1)
        out[r] = torch.softmax(logits, dim=-1) @ k[:, :v_dim]
    return out, lse


def _make_backend(
    *,
    kv_buffer: torch.Tensor,
    metadata: SimpleNamespace,
    dcp_size: int,
    dcp_rank: int,
    dsa_shards_index_k: bool,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    prims_ts: object = None,
) -> SimpleNamespace:
    dim = kv_lora_rank + qk_rope_head_dim
    backend = SimpleNamespace(
        forward_metadata=metadata,
        _trtllm_fused_q=False,
        kv_cache_dtype=torch.float32,
        kv_layers=_routed(
            SimpleNamespace(get_key_buffer=lambda _layer_id: kv_buffer)
        ).layer_router,
        physical_page_size=1,
        kv_cache_dim=dim,
        use_fused_topk=True,
        qk_nope_head_dim=4,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        workspace_buffer=None,
        dsa_index_topk=64,
        _multi_ctas_kv_counter_buffer=None,
        device="cpu",
        num_q_heads=8,
        num_dcp_q_heads=8,
        attn_dcp_size=dcp_size,
        attn_dcp_rank=dcp_rank,
        dsa_shards_index_k=dsa_shards_index_k,
        _dcp_page_table_cache=DcpPageTableCache(),
        _prims_ts=prims_ts,
        dcp_gather_kv_cache=lambda k_cache, fb, md: k_cache,
    )
    backend._pad_topk_indices = MethodType(
        DeepseekSparseAttnBackend._pad_topk_indices, backend
    )
    backend._pad_trtllm_sparse_page_table = MethodType(
        DeepseekSparseAttnBackend._pad_trtllm_sparse_page_table, backend
    )
    backend._multi_ctas_kv_counter_for = MethodType(
        DeepseekSparseAttnBackend._multi_ctas_kv_counter_for, backend
    )
    backend._get_fused_topk_page_table = lambda indices: indices
    backend._forward_prims_ts = MethodType(
        DeepseekSparseAttnBackend._forward_prims_ts, backend
    )
    backend.get_device_int32_arange = lambda n: torch.arange(n, dtype=torch.int32)
    return backend


class TestDSADcpShardedTrtllmPrimsTs(CustomTestCase):
    def test_sharded_dcp_prims_ts_decode_uses_local_slots_without_relocalizing(self):
        """429-token Needle-style prompt across DCP8 with sharded index-K:
        dcp_local_topk already hands _forward_trtllm local physical slots and
        dcp_topk_length. Combining all 8 ranks' base-e partials must match
        single-rank full attention exactly."""
        dcp_size = 8
        seq_len = 429
        heads = 8
        v_dim, rope_dim = 8, 4
        dim = v_dim + rope_dim
        sm_scale = dim**-0.5
        topk_width = 64

        gen = torch.Generator().manual_seed(42)
        full_kv = torch.randn((seq_len, dim), generator=gen)
        q = torch.randn((1, heads, dim), generator=gen)

        ref_out, ref_lse = _cpu_reference_sparse_mla(
            q,
            full_kv,
            torch.arange(seq_len, dtype=torch.int32).unsqueeze(0),
            torch.tensor([seq_len], dtype=torch.int32),
            sm_scale,
            v_dim,
        )

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer.decode = flashinfer_decode

        rank_outs = []
        rank_lses = []
        for rank in range(dcp_size):
            local_kv = full_kv[rank::dcp_size].contiguous()
            local_n = local_kv.shape[0]
            local_slots = torch.full((1, topk_width), -1, dtype=torch.int32)
            local_slots[0, :local_n] = torch.arange(local_n, dtype=torch.int32)
            dcp_topk_length = torch.tensor([local_n], dtype=torch.int32)

            metadata = SimpleNamespace(
                cache_seqlens_int32=torch.tensor([seq_len], dtype=torch.int32),
                page_table_1=torch.zeros((1, seq_len), dtype=torch.int32),
                max_seq_len_k=seq_len,
                dcp_topk_length=dcp_topk_length,
            )

            captured = {}

            class _FakePrimsTS:
                def forward(
                    self, *, q, kv_cache, indices, lengths, sm_scale, kv_scale
                ):
                    captured["indices"] = indices.clone()
                    captured["lengths"] = lengths.clone()
                    kv_rows = kv_cache.reshape(-1, dim)
                    return _cpu_reference_sparse_mla(
                        q, kv_rows, indices, lengths, sm_scale, v_dim
                    )

            backend = _make_backend(
                kv_buffer=local_kv.unsqueeze(1),
                metadata=metadata,
                dcp_size=dcp_size,
                dcp_rank=rank,
                dsa_shards_index_k=True,
                kv_lora_rank=v_dim,
                qk_rope_head_dim=rope_dim,
                prims_ts=_FakePrimsTS(),
            )
            layer = SimpleNamespace(
                layer_id=0,
                tp_q_head_num=heads,
                head_dim=dim,
                v_head_dim=v_dim,
                k_scale_float=None,
                scaling=sm_scale,
            )
            fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

            with (
                patch.dict(
                    "sys.modules",
                    {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
                ),
                patch(
                    "sglang.srt.layers.attention.dsa_backend.localize_dcp_page_table",
                    side_effect=AssertionError(
                        "localize_dcp_page_table must not be called on dcp_partial "
                        "when dsa_shards_index_k=True"
                    ),
                ),
            ):
                out, lse = DeepseekSparseAttnBackend._forward_trtllm(
                    backend,
                    q=q,
                    k=None,
                    v=None,
                    layer=layer,
                    forward_batch=fb,
                    seq_lens=metadata.cache_seqlens_int32,
                    save_kv_cache=False,
                    topk_indices=local_slots,
                    is_prefill=False,
                    use_prims_ts=True,
                )

            self.assertTrue(torch.equal(captured["indices"], local_slots))
            self.assertEqual(captured["lengths"].tolist(), [local_n])
            rank_outs.append(out)
            rank_lses.append(lse)

        lses = torch.stack(rank_lses, dim=0)
        outs = torch.stack(rank_outs, dim=0)
        lse_max = lses.max(dim=0).values
        weights = torch.exp(lses - lse_max)
        merged_out = (weights.unsqueeze(-1) * outs).sum(dim=0) / weights.sum(
            dim=0
        ).unsqueeze(-1)
        merged_lse = torch.log(weights.sum(dim=0)) + lse_max

        torch.testing.assert_close(merged_out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(merged_lse, ref_lse, atol=1e-5, rtol=1e-5)

    def test_sharded_dcp_trtllm_decode_uses_local_slots_without_relocalizing(self):
        """--dsa-decode-backend trtllm under sharded index-K DCP must also pass
        dcp_local_topk slots and dcp_topk_length straight to dcp_trtllm_sparse_attention."""
        # 96 heads = Kimi-K3.1 DCP8 (12 local * 8); trtllm pads 96 -> 128 then slices back.
        heads, v_dim, rope_dim = 96, 8, 4
        dim = v_dim + rope_dim
        local_slots = torch.tensor(
            [[0, 1, 2, 3, 4, 5, -1, -1], [10, 11, -1, -1, -1, -1, -1, -1]],
            dtype=torch.int32,
        )
        dcp_topk_length = torch.tensor([6, 2], dtype=torch.int32)
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([50, 20], dtype=torch.int32),
            page_table_1=torch.zeros((2, 50), dtype=torch.int32),
            max_seq_len_k=50,
            dcp_topk_length=dcp_topk_length,
        )
        backend = _make_backend(
            kv_buffer=torch.zeros((32, 1, dim)),
            metadata=metadata,
            dcp_size=8,
            dcp_rank=3,
            dsa_shards_index_k=True,
            kv_lora_rank=v_dim,
            qk_rope_head_dim=rope_dim,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            head_dim=dim,
            v_head_dim=v_dim,
            k_scale_float=None,
            scaling=1.0,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        q = torch.zeros((2, heads, dim))

        captured = {}

        def fake_dcp_trtllm(**kwargs):
            captured.update(kwargs)
            rows = kwargs["query"].shape[0]
            k_heads = kwargs["query"].shape[2]
            return (
                torch.zeros((rows, 1, k_heads, v_dim), dtype=torch.bfloat16),
                torch.zeros((rows, k_heads), dtype=torch.float32),
            )

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer.decode = flashinfer_decode

        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.localize_dcp_page_table",
                side_effect=AssertionError("must not relocalize"),
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.dcp_trtllm_sparse_attention",
                side_effect=fake_dcp_trtllm,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.grow_multi_ctas_kv_counter_buffer_if_needed",
                return_value=None,
            ),
        ):
            out, lse = DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                seq_lens=metadata.cache_seqlens_int32,
                save_kv_cache=False,
                topk_indices=local_slots,
                is_prefill=False,
                use_prims_ts=False,
            )

        self.assertTrue(torch.equal(captured["block_tables"].squeeze(1), local_slots))
        self.assertEqual(captured["seq_lens"].tolist(), [6, 2])
        self.assertEqual(out.shape, (2, heads, v_dim))
        self.assertEqual(lse.shape, (2, heads))

    def test_sharded_dcp_target_verify_pads_dcp_topk_length_for_dp_rows(self):
        """TARGET_VERIFY with DP/TP padding has more rows in page_table_1 than
        in metadata.dcp_topk_length; trailing padded rows must receive length 0."""
        heads, v_dim, rope_dim = 8, 8, 4
        dim = v_dim + rope_dim
        local_slots = torch.full((4, 8), -1, dtype=torch.int32)
        local_slots[0, :3] = torch.tensor([2, 5, 9], dtype=torch.int32)
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([100, 100], dtype=torch.int32),
            dsa_cache_seqlens_int32=torch.tensor([100, 100, 0, 0], dtype=torch.int32),
            page_table_1=torch.zeros((4, 100), dtype=torch.int32),
            max_seq_len_k=100,
            dcp_topk_length=torch.tensor([3, 0], dtype=torch.int32),
        )
        captured = {}

        class _FakePrimsTS:
            def forward(self, *, q, kv_cache, indices, lengths, sm_scale, kv_scale):
                captured["indices"] = indices.clone()
                captured["lengths"] = lengths.clone()
                rows = q.shape[0]
                return (
                    torch.zeros((rows, heads, v_dim), dtype=torch.bfloat16),
                    torch.full((rows, heads), float("-inf"), dtype=torch.float32),
                )

        backend = _make_backend(
            kv_buffer=torch.zeros((32, 1, dim)),
            metadata=metadata,
            dcp_size=8,
            dcp_rank=0,
            dsa_shards_index_k=True,
            kv_lora_rank=v_dim,
            qk_rope_head_dim=rope_dim,
            prims_ts=_FakePrimsTS(),
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            head_dim=dim,
            v_head_dim=v_dim,
            k_scale_float=None,
            scaling=1.0,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        q = torch.zeros((4, heads, dim))

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer.decode = flashinfer_decode

        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.localize_dcp_page_table",
                side_effect=AssertionError("must not relocalize"),
            ),
        ):
            DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                seq_lens=metadata.dsa_cache_seqlens_int32,
                save_kv_cache=False,
                topk_indices=local_slots,
                is_prefill=True,
                use_prims_ts=True,
            )

        self.assertTrue(torch.equal(captured["indices"], local_slots))
        self.assertEqual(captured["lengths"].tolist(), [3, 0, 0, 0])

    def test_replicated_dcp_trtllm_still_calls_localize_dcp_page_table(self):
        """Replicated index-K (non-K3.1 DSA models) hands _forward_trtllm global
        widened slots and MUST still call localize_dcp_page_table."""
        heads, v_dim, rope_dim = 8, 8, 4
        dim = v_dim + rope_dim
        global_slots = torch.tensor([[0, 1, 2, 3, 8, 9, 10, 11]], dtype=torch.int32)
        localized_slots = torch.tensor(
            [[0, 1, -1, -1, -1, -1, -1, -1]], dtype=torch.int32
        )
        localized_counts = torch.tensor([2], dtype=torch.int32)
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([12], dtype=torch.int32),
            page_table_1=torch.zeros((1, 12), dtype=torch.int32),
            max_seq_len_k=12,
            dcp_topk_length=None,
        )
        backend = _make_backend(
            kv_buffer=torch.zeros((16, 1, dim)),
            metadata=metadata,
            dcp_size=8,
            dcp_rank=0,
            dsa_shards_index_k=False,
            kv_lora_rank=v_dim,
            qk_rope_head_dim=rope_dim,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            head_dim=dim,
            v_head_dim=v_dim,
            k_scale_float=None,
            scaling=1.0,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        q = torch.zeros((1, heads, dim))

        captured = {}

        def fake_dcp_trtllm(**kwargs):
            captured.update(kwargs)
            rows = kwargs["query"].shape[0]
            k_heads = kwargs["query"].shape[2]
            return (
                torch.zeros((rows, 1, k_heads, v_dim), dtype=torch.bfloat16),
                torch.zeros((rows, k_heads), dtype=torch.float32),
            )

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer.decode = flashinfer_decode

        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.localize_dcp_page_table",
                return_value=(localized_slots, localized_counts),
            ) as mock_localize,
            patch(
                "sglang.srt.layers.attention.dsa_backend.dcp_trtllm_sparse_attention",
                side_effect=fake_dcp_trtllm,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.grow_multi_ctas_kv_counter_buffer_if_needed",
                return_value=None,
            ),
        ):
            DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                seq_lens=metadata.cache_seqlens_int32,
                save_kv_cache=False,
                topk_indices=global_slots,
                is_prefill=False,
                use_prims_ts=False,
            )

        mock_localize.assert_called_once()
        self.assertTrue(
            torch.equal(captured["block_tables"].squeeze(1), localized_slots)
        )
        self.assertEqual(captured["seq_lens"].tolist(), [2])

    def test_sharded_dcp_prefill_gathers_kv_and_returns_tensor_only(self):
        """Sharded index-K prefill (is_prefill=True, EXTEND) sets dcp_partial=False,
        gathers KV across DCP ranks, clamps prefill lengths, and returns out only."""
        heads, v_dim, rope_dim = 8, 8, 4
        dim = v_dim + rope_dim
        prefill_slots = torch.arange(16, dtype=torch.int32).view(2, 8)
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([20], dtype=torch.int32),
            dsa_cache_seqlens_int32=torch.tensor([19, 20], dtype=torch.int32),
            page_table_1=torch.zeros((1, 20), dtype=torch.int32),
            max_seq_len_k=20,
            dcp_topk_length=None,
        )
        captured = {"gathered": False}

        class _FakePrimsTS:
            def forward(self, *, q, kv_cache, indices, lengths, sm_scale, kv_scale):
                captured["indices"] = indices.clone()
                captured["lengths"] = lengths.clone()
                rows = q.shape[0]
                return (
                    torch.ones((rows, heads, v_dim), dtype=torch.bfloat16),
                    torch.zeros((rows, heads), dtype=torch.float32),
                )

        backend = _make_backend(
            kv_buffer=torch.zeros((32, 1, dim)),
            metadata=metadata,
            dcp_size=8,
            dcp_rank=0,
            dsa_shards_index_k=True,
            kv_lora_rank=v_dim,
            qk_rope_head_dim=rope_dim,
            prims_ts=_FakePrimsTS(),
        )

        def fake_gather(k_cache, fb, md):
            captured["gathered"] = True
            return k_cache

        backend.dcp_gather_kv_cache = fake_gather
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            head_dim=dim,
            v_head_dim=v_dim,
            k_scale_float=None,
            scaling=1.0,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        q = torch.zeros((2, heads, dim))

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer.decode = flashinfer_decode

        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.localize_dcp_page_table",
                side_effect=AssertionError("must not localize on gathered prefill"),
            ),
        ):
            out = DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                seq_lens=metadata.dsa_cache_seqlens_int32,
                save_kv_cache=False,
                topk_indices=prefill_slots,
                is_prefill=True,
                use_prims_ts=True,
            )

        self.assertTrue(captured["gathered"])
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(captured["lengths"].tolist(), [8, 8])

    def test_prims_ts_prepare_specs_skips_prefill_on_fixed_decode_and_keeps_on_role_switch(
        self,
    ):
        from sglang.srt.layers.attention.dsa_backend import (
            _prims_ts_decode_max_rows,
            _prims_ts_prepare_specs,
        )

        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend._prims_ts_prefill_max_rows",
                return_value=16384,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend._prims_ts_decode_max_rows",
                return_value=768,
            ),
        ):
            # Fixed 1D decode (TP8 x DCP8): skip local_num_q_heads=16 prefill table.
            decode_specs = _prims_ts_prepare_specs(
                dsa_prefill_impl="prims_ts",
                dsa_decode_impl="prims_ts",
                local_num_q_heads=16,
                num_q_heads=128,
                max_context_len=1048576,
                max_running_requests=128,
                disaggregation_mode="decode",
                enable_pd_role_switch=False,
            )
            self.assertEqual(decode_specs, {128: 768})

            # Role-switchable decode keeps both so decode -> prefill has no JIT stall.
            switch_specs = _prims_ts_prepare_specs(
                dsa_prefill_impl="prims_ts",
                dsa_decode_impl="prims_ts",
                local_num_q_heads=16,
                num_q_heads=128,
                max_context_len=1048576,
                max_running_requests=128,
                disaggregation_mode="decode",
                enable_pd_role_switch=True,
            )
            self.assertEqual(switch_specs, {16: 16384, 128: 768})

            # Prefill compiles both (deduped when local_num_q_heads == num_q_heads).
            prefill_specs = _prims_ts_prepare_specs(
                dsa_prefill_impl="prims_ts",
                dsa_decode_impl="prims_ts",
                local_num_q_heads=32,
                num_q_heads=32,
                max_context_len=1048576,
                max_running_requests=128,
                disaggregation_mode="prefill",
                enable_pd_role_switch=False,
            )
            self.assertEqual(prefill_specs, {32: 16384})

        # _prims_ts_decode_max_rows tolerates max_running_requests=None.
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend.get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(cuda_graph_config=None)
                ),
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.max_speculative_num_draft_tokens",
                return_value=6,
            ),
        ):
            self.assertEqual(_prims_ts_decode_max_rows(None), 6)


if __name__ == "__main__":
    unittest.main()
