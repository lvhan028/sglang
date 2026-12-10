"""Unit tests for KimiK3MoE SBO shared-expert overlap token threshold."""

import contextlib
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models.kimi_k3 import KimiK3MoE
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeStream:
    def __init__(self, name: str, log: list[str]):
        self.name = name
        self.log = log

    def wait_stream(self, other) -> None:
        self.log.append(f"{self.name}.wait_stream({other.name})")

    def wait_event(self, event) -> None:
        self.log.append(f"{self.name}.wait_event({event})")

    def record_event(self) -> str:
        ev = f"{self.name}.event"
        self.log.append(f"{self.name}.record_event")
        return ev


def _make_stub_moe(*, sbo_enabled: bool, max_tokens: int, log: list[str]):
    alt_stream = _FakeStream("alt", log) if sbo_enabled else None

    def shared_experts(x: torch.Tensor) -> torch.Tensor:
        log.append(f"shared_experts(T={x.shape[0]})")
        return x * 2.0

    def gate(x: torch.Tensor) -> torch.Tensor:
        log.append("gate")
        return x

    def topk(x: torch.Tensor, logits: torch.Tensor):
        log.append("topk")
        return (logits,)

    def routed_down(x: torch.Tensor):
        log.append("routed_down")
        return x * 0.5, None

    def experts(x: torch.Tensor, topk_output):
        log.append(f"experts(T={x.shape[0]})")
        return x * 3.0

    def routed_up(x: torch.Tensor):
        log.append("routed_up")
        return x + 1.0, None

    moe = KimiK3MoE.__new__(KimiK3MoE)
    moe._sbo_shared_overlap = sbo_enabled
    moe._sbo_shared_overlap_max_tokens = max_tokens
    moe.alt_stream = alt_stream
    moe.shared_experts = shared_experts
    moe._shared_experts_tp_comm = False
    moe._shared_experts_tp1 = True
    moe.tp_size = 4
    moe.use_latent_moe = True
    moe._use_mega_moe = False
    moe._ep_front = lambda x: None
    moe._ep_front_overlap = lambda x: None
    moe.gate = gate
    moe.topk = topk
    moe.routed_expert_down_proj = routed_down
    moe.experts = experts
    moe._reduce_latent = lambda x: x
    moe.routed_expert_up_proj = routed_up
    return moe


class TestKimiK3SboSharedOverlapThreshold(CustomTestCase):
    def test_default_env_is_unbounded(self):
        self.assertEqual(envs.SGLANG_K3_SBO_SHARED_OVERLAP_MAX_TOKENS.get(), -1)

    def test_should_overlap_predicate_modes(self):
        log: list[str] = []

        # Default unbounded (<0): overlaps every non-zero size when SBO is on.
        moe_unbounded = _make_stub_moe(sbo_enabled=True, max_tokens=-1, log=log)
        for t in (1, 128, 4096):
            self.assertTrue(moe_unbounded._should_overlap_shared_experts(t))

        # 0 disables dual-stream overlap for all non-empty batches.
        moe_serial = _make_stub_moe(sbo_enabled=True, max_tokens=0, log=log)
        for t in (1, 128, 4096):
            self.assertFalse(moe_serial._should_overlap_shared_experts(t))

        # Positive threshold overlaps <= N and serializes > N.
        moe_capped = _make_stub_moe(sbo_enabled=True, max_tokens=256, log=log)
        self.assertTrue(moe_capped._should_overlap_shared_experts(1))
        self.assertTrue(moe_capped._should_overlap_shared_experts(256))
        self.assertFalse(moe_capped._should_overlap_shared_experts(257))
        self.assertFalse(moe_capped._should_overlap_shared_experts(4096))

        # Disabled SBO stays disabled regardless of threshold.
        moe_disabled = _make_stub_moe(sbo_enabled=False, max_tokens=-1, log=log)
        self.assertFalse(moe_disabled._should_overlap_shared_experts(1))

    def test_forward_unfused_routes_serial_above_threshold_with_exact_parity(self):
        x_small = torch.randn(16, 8)
        x_large = torch.randn(32, 8)
        current_stream = _FakeStream("main", [])

        @contextlib.contextmanager
        def fake_stream_ctx(stream):
            stream.log.append(f"enter({stream.name})")
            try:
                yield
            finally:
                stream.log.append(f"exit({stream.name})")

        def run_case(max_tokens: int, x: torch.Tensor):
            log: list[str] = []
            current_stream.log = log
            moe = _make_stub_moe(sbo_enabled=True, max_tokens=max_tokens, log=log)
            with (
                patch("torch.cuda.current_stream", return_value=current_stream),
                patch("torch.cuda.stream", side_effect=fake_stream_ctx),
                patch.object(torch.Tensor, "record_stream", return_value=None),
            ):
                out = moe._forward_unfused(x, prefix_sum=None)
            return out, log

        # Threshold = 16: small batch overlaps on alt_stream, large batch runs serially.
        out_small_ov, log_small_ov = run_case(16, x_small)
        out_small_ser, log_small_ser = run_case(0, x_small)
        self.assertIn("enter(alt)", log_small_ov)
        self.assertNotIn("enter(alt)", log_small_ser)
        self.assertTrue(torch.equal(out_small_ov, out_small_ser))

        out_large_cap, log_large_cap = run_case(16, x_large)
        out_large_unb, log_large_unb = run_case(-1, x_large)
        self.assertNotIn("enter(alt)", log_large_cap)
        self.assertIn("enter(alt)", log_large_unb)
        self.assertTrue(torch.equal(out_large_cap, out_large_unb))


if __name__ == "__main__":
    unittest.main()
