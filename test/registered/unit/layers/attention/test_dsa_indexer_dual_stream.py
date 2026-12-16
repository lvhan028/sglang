"""Regression tests for Indexer._fused_q_prepare_and_store dual-stream lifetimes.

Covers:
  - FP4 (uncopied q passthrough) and FP8 (quantized q) dual-stream overlap inside
    CUDA-graph capture followed immediately by alt_stream allocations that mimic
    forward_mla's q_b_proj / bmm overlap (decode, target_verify, replicated Q).
  - Forwarding of enable_dual_stream from Indexer.forward_cuda.
"""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


def _make_stub_indexer(
    *,
    alt_stream: torch.cuda.Stream,
    n_heads: int,
    head_dim: int,
    q_lora_dim: int,
    hidden_dim: int,
    fp4_passthrough: bool,
    device: torch.device,
):
    g = torch.Generator(device=device).manual_seed(42)
    wq_b_weight = torch.randn(
        n_heads * head_dim, q_lora_dim, dtype=torch.bfloat16, device=device, generator=g
    ) * 0.05
    wk_gate_weight = torch.randn(
        head_dim + n_heads, hidden_dim, dtype=torch.bfloat16, device=device, generator=g
    ) * 0.05
    k_store_sink = torch.zeros(1, head_dim, dtype=torch.bfloat16, device=device)

    def wq_b(q_lora):
        return (torch.matmul(q_lora, wq_b_weight.t()), None)

    def fused_k_weights(x):
        kw = torch.matmul(x, wk_gate_weight.t())
        return kw[:, :head_dim], kw[:, head_dim:]

    def fused_q_quant(q, weights_raw, _positions):
        # Simulate slower current_stream consumer so an unprotected alt_stream
        # allocation/free race deterministically aliases under CUDA graph replay.
        weights = (weights_raw.float() * 0.125).to(torch.bfloat16)
        if fp4_passthrough:
            # Mirrors Fp4Indexer._fused_q_quant: returns q uncopied.
            return q, weights
        # Mirrors FP8 Indexer._fused_q_quant: reads q and produces a new tensor.
        return (q.float() * 0.5).to(torch.bfloat16), weights

    def fused_k_prepare_and_store(
        key, _positions, _forward_batch, _layer_id, _act_quant, out_cache_loc=None
    ):
        # Touch key on alt_stream and store a deterministic summary into k_store_sink.
        k_store_sink.copy_(key.mean(dim=0, keepdim=True))

    stub = types.SimpleNamespace(
        alt_stream=alt_stream,
        n_heads=n_heads,
        head_dim=head_dim,
        wq_b=wq_b,
        _fused_k_weights=fused_k_weights,
        _fused_q_quant=fused_q_quant,
        _fused_k_prepare_and_store=fused_k_prepare_and_store,
        k_store_sink=k_store_sink,
    )
    return stub


class TestDSAIndexerDualStream(CustomTestCase):
    def test_cuda_graph_alt_stream_clobber_does_not_corrupt_q_or_weights(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

        device = torch.device("cuda")
        alt_stream = torch.cuda.Stream(device=device)
        n_heads, head_dim, q_lora_dim, hidden_dim = 64, 128, 256, 512

        for fp4_passthrough in (True, False):
            for bs, mode_name in (
                (16, "decode"),
                (48, "target_verify"),
                (32, "replicated_q_verify"),
            ):
                with self.subTest(fp4_passthrough=fp4_passthrough, mode=mode_name):
                    stub = _make_stub_indexer(
                        alt_stream=alt_stream,
                        n_heads=n_heads,
                        head_dim=head_dim,
                        q_lora_dim=q_lora_dim,
                        hidden_dim=hidden_dim,
                        fp4_passthrough=fp4_passthrough,
                        device=device,
                    )
                    g = torch.Generator(device=device).manual_seed(100 + bs)
                    x = torch.randn(
                        bs, hidden_dim, dtype=torch.bfloat16, device=device, generator=g
                    )
                    q_lora = torch.randn(
                        bs, q_lora_dim, dtype=torch.bfloat16, device=device, generator=g
                    )
                    positions = torch.arange(bs, dtype=torch.int64, device=device)
                    out_cache_loc = torch.arange(bs, dtype=torch.int64, device=device)
                    forward_batch = types.SimpleNamespace(out_cache_loc=out_cache_loc)

                    # Single-stream reference.
                    ref_q, ref_w = Indexer._fused_q_prepare_and_store(
                        stub,
                        x,
                        q_lora,
                        positions,
                        forward_batch,
                        0,
                        None,
                        enable_dual_stream=False,
                    )
                    ref_q_out = (ref_q.float() * 1.25).sum(dim=-1)
                    ref_w_out = ref_w.float().clone()
                    ref_k_out = stub.k_store_sink.clone()
                    torch.cuda.synchronize()

                    # Mimic forward_mla.py:526-586 inside CUDA graph capture:
                    # run _fused_q_prepare_and_store, consume returned q/weights on
                    # current_stream (like _paged_mqa_logits -> _quantize_fp4(q)),
                    # drop q, and immediately allocate & clobber matching-size
                    # buffers on alt_stream WITHOUT alt_stream.wait_stream(current).
                    q_out = torch.empty_like(ref_q_out)
                    w_out = torch.empty_like(ref_w_out)
                    alt_clobber_sink = torch.empty(
                        bs, n_heads, head_dim, dtype=torch.bfloat16, device=device
                    )

                    def step():
                        cur = torch.cuda.current_stream()
                        alt_stream.wait_stream(cur)
                        q_ret, w_ret = Indexer._fused_q_prepare_and_store(
                            stub,
                            x,
                            q_lora,
                            positions,
                            forward_batch,
                            0,
                            None,
                            enable_dual_stream=True,
                        )
                        # Delay current_stream consumption slightly so any UAF on
                        # alt_stream overlaps with reading q_ret/w_ret.
                        torch.cuda._sleep(50_000)
                        q_out.copy_((q_ret.float() * 1.25).sum(dim=-1))
                        w_out.copy_(w_ret.float())
                        del q_ret, w_ret
                        # Immediate alt_stream allocations matching q & kw sizes
                        # (mirrors forward_mla.py:543 q_b_proj_forward on alt_stream).
                        with torch.cuda.stream(alt_stream):
                            clobber_q = torch.full(
                                (bs, n_heads, head_dim),
                                -77.0,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            clobber_kw = torch.full(
                                (bs, head_dim + n_heads),
                                -99.0,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            alt_clobber_sink.copy_(clobber_q + clobber_kw[:, :1].unsqueeze(-1) * 0)
                        cur.wait_stream(alt_stream)

                    # Warmup + capture + multiple replays.
                    step()
                    torch.cuda.synchronize()

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        step()
                    torch.cuda.synchronize()

                    for _ in range(5):
                        q_out.zero_()
                        w_out.zero_()
                        stub.k_store_sink.zero_()
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(q_out, ref_q_out, atol=0.0, rtol=0.0)
                        torch.testing.assert_close(w_out, ref_w_out, atol=0.0, rtol=0.0)
                        torch.testing.assert_close(
                            stub.k_store_sink, ref_k_out, atol=0.0, rtol=0.0
                        )

    def test_forward_cuda_forwards_enable_dual_stream(self):
        captured_kwargs = {}

        def fake_fused(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            *,
            enable_dual_stream=True,
        ):
            captured_kwargs["enable_dual_stream"] = enable_dual_stream
            return torch.zeros(2, 4, 8), torch.zeros(2, 4)

        indexer = types.SimpleNamespace(
            alt_stream=object(),
            index_topk=4,
            use_gfx950_fused_indexer=False,
            use_dsa_indexer_fusion=False,
            weights_proj=types.SimpleNamespace(set_lora=False),
            _aiter_fused_fp8_active=lambda _fb: False,
            _wk_gate_weight=torch.zeros(1),
            rocm_nope_prologue=None,
            dsa_enable_prefill_cp=False,
            _should_skip_logits_computation=lambda _fb: False,
            _fused_q_prepare_and_store=fake_fused,
            _get_topk_paged=lambda *_a, **_k: torch.zeros(2, 4, dtype=torch.int32),
        )
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            attn_cp_metadata=None,
            out_cache_loc=torch.zeros(2, dtype=torch.int64),
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )

        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(f"{_INDEXER}.is_cp_active", return_value=False),
            patch(
                f"{_INDEXER}.get_attn_backend",
                return_value=types.SimpleNamespace(
                    get_indexer_metadata=lambda _l, _fb: object()
                ),
            ),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda r: r,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _l, r: r,
            ),
        ):
            Indexer.forward_cuda(
                indexer,
                x=torch.zeros(2, 8),
                q_lora=torch.zeros(2, 8),
                positions=torch.zeros(2, dtype=torch.int64),
                forward_batch=batch,
                layer_id=0,
            )

        self.assertIn("enable_dual_stream", captured_kwargs)
        self.assertFalse(captured_kwargs["enable_dual_stream"])


if __name__ == "__main__":
    unittest.main()
