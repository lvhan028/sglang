"""Unit tests for K3 SP collective CP-TP group sharing and B300 TP4 config."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.communication import sp_collective
from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.cp import interleave
from sglang.srt.layers.layer_boundary import ops as boundary_ops
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reset_sp_collective_state():
    k3_sp_collective._STATE = None
    k3_sp_collective._INITIALIZED = False
    k3_sp_collective._O_PROJ_RESULT_BUFFERS.clear()


class TestB300TP4SpCollectiveConfig(CustomTestCase):
    def test_b300_world4_dispatch_and_push_slot_advancement(self):
        sp_collective._TABLES.clear()
        with patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA B300 SXM6 AC"
        ):
            dev = torch.device("cpu")
            # Small bucket fits inside 4 MiB push slot -> push
            d_small = sp_collective.get_dispatch(
                "reduce_scatter",
                4,
                7168,
                512,
                dev,
                element_size=2,
                max_push_size=4 * 1024 * 1024,
            )
            self.assertIsNotNone(d_small)
            self.assertEqual(d_small.strategy, "push")

            # T=2048 shard = 2048 * 7168 * 2 / 4 = 7.34 MiB > 4 MiB -> advances to pull
            d_adv = sp_collective.get_dispatch(
                "reduce_scatter",
                4,
                7168,
                2048,
                dev,
                element_size=2,
                max_push_size=4 * 1024 * 1024,
            )
            self.assertIsNotNone(d_adv)
            self.assertEqual(d_adv.strategy, "pull")

            # T=4096 / 8192 / 9364 / 16384 -> pull RS and direct AG
            for n_tok in (4096, 8192, 9364, 16384):
                d_rs = sp_collective.get_dispatch(
                    "reduce_scatter", 4, 7168, n_tok, dev, max_push_size=4 * 1024 * 1024
                )
                d_ag = sp_collective.get_dispatch(
                    "all_gather", 4, 7168, n_tok, dev, max_push_size=4 * 1024 * 1024
                )
                self.assertEqual(d_rs.strategy, "pull")
                self.assertEqual(d_ag.strategy, "direct")

            # T>=32768 -> explicit NCCL fallback
            for n_tok in (32768, 65536):
                self.assertIsNone(
                    sp_collective.get_dispatch("reduce_scatter", 4, 7168, n_tok, dev)
                )
                self.assertIsNone(
                    sp_collective.get_dispatch("all_gather", 4, 7168, n_tok, dev)
                )


class TestK3SpCollectiveCPMode(CustomTestCase):
    def setUp(self):
        super().setUp()
        _reset_sp_collective_state()

    def tearDown(self):
        _reset_sp_collective_state()
        super().tearDown()

    def test_init_cp_mode_keeps_attn_tp_enabled_false(self):
        cp_group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        attn_tp_group = SimpleNamespace(world_size=1, ranks=[0])
        parallel = SimpleNamespace(
            attn_tp_group=attn_tp_group,
            attn_cp_group=cp_group,
            enable_cp_tp_group_sharing=True,
        )
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
            get_communicator=MagicMock(),
        )
        created_bufs = []

        def fake_symm_buffer(name, rows, width, dtype, group_name=None):
            created_bufs.append((name, group_name))
            return torch.empty((rows, width), dtype=dtype)

        with (
            patch.object(k3_sp_collective, "get_parallel", return_value=parallel),
            patch.object(
                k3_sp_collective,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(moe_a2a_backend="megamoe")
                ),
            ),
            patch(
                "sglang.srt.utils.device.get_device_sm",
                return_value=103,
            ),
            patch(
                "sglang.srt.distributed.device_communicators.symm_workspace.request_group_workspace",
                return_value=lease,
            ),
            patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA B300 SXM6 AC"
            ),
            patch.object(sp_collective, "register_comm") as mock_reg_sp,
            patch(
                "sglang.kernels.ops.communication.attn_res_collective.register_comm"
            ) as mock_reg_ar,
            patch.object(k3_ar_fusion, "symm_buffer", side_effect=fake_symm_buffer),
            k3_sp_collective.envs.SGLANG_K3_SP_ATTN_RES.override(True),
        ):
            self.assertFalse(k3_sp_collective.enabled())
            self.assertTrue(k3_sp_collective.cp_enabled())
            mock_reg_sp.assert_called_once()
            mock_reg_ar.assert_not_called()

        self.assertEqual(
            created_bufs,
            [
                (k3_sp_collective._O_PROJ, "cp_tp_0"),
                (k3_sp_collective._ALL_GATHER, "cp_tp_0"),
            ],
        )

    def test_cp_helpers_do_not_lazy_init_for_non_k3_models(self):
        x = torch.zeros((16, 7168), dtype=torch.bfloat16)
        with patch.object(
            k3_sp_collective,
            "_init_state",
            side_effect=AssertionError("non-K3 callers must not trigger lazy init"),
        ):
            self.assertIsNone(k3_sp_collective.cp_all_gather(x))
            self.assertIsNone(k3_sp_collective.cp_reduce_scatter(x))

    def test_symm_buffer_row_cap_guards_requires_and_direct_ag(self):
        cp_group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
        )
        k3_sp_collective._STATE = k3_sp_collective._State(
            cp_group, lease, mode="attn_cp"
        )
        k3_sp_collective._INITIALIZED = True

        with (
            patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA B300 SXM6 AC"
            ),
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=4096),
        ):
            # 4096 fits -> pull RS needed; 8192 exceeds buffer cap -> False (fallback NCCL)
            self.assertTrue(
                k3_sp_collective.requires_symmetric_rs(4096, torch.device("cpu"), 2)
            )
            self.assertFalse(
                k3_sp_collective.requires_symmetric_rs(8192, torch.device("cpu"), 2)
            )
            # Local 2048 -> global 8192 exceeds 4096 buffer cap -> direct AG returns None
            x = torch.zeros((2048, 7168), dtype=torch.bfloat16)
            self.assertIsNone(k3_sp_collective.cp_all_gather(x))

    def test_group_reduce_scatter_disallows_pull_without_warning(self):
        cp_group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        other_group = SimpleNamespace(world_size=4, ranks=[4, 5, 6, 7])
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
        )
        k3_sp_collective._STATE = k3_sp_collective._State(
            cp_group, lease, mode="attn_cp"
        )
        k3_sp_collective._INITIALIZED = True

        x = torch.zeros((4096, 7168), dtype=torch.bfloat16)
        with (
            patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA B300 SXM6 AC"
            ),
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=16384),
            patch.object(k3_sp_collective.logger, "warning") as mock_warn,
        ):
            # Pull strategy selected for T=4096, allow_pull=False -> silent None
            self.assertIsNone(
                k3_sp_collective.group_reduce_scatter(cp_group, x, allow_pull=False)
            )
            mock_warn.assert_not_called()
            # Different group ranks -> None
            self.assertIsNone(
                k3_sp_collective.group_reduce_scatter(other_group, x, allow_pull=True)
            )

    def test_interleave_gather_and_reduce_scatter_use_sp_collective_and_fallback(self):
        x_local = torch.ones((64, 7168), dtype=torch.bfloat16)
        expected_ag = torch.full((256, 7168), 2.0, dtype=torch.bfloat16)
        with patch.object(
            k3_sp_collective, "cp_all_gather", return_value=expected_ag
        ):
            out = interleave.attn_cp_interleave_gather(x_local)
        self.assertIs(out, expected_ag)

        x_global = torch.ones((256, 7168), dtype=torch.bfloat16)
        expected_rs = torch.full((64, 7168), 3.0, dtype=torch.bfloat16)
        with patch.object(
            k3_sp_collective, "cp_reduce_scatter", return_value=expected_rs
        ):
            out_rs = boundary_ops.attn_cp_interleave_reduce_scatter(x_global)
        self.assertIs(out_rs, expected_rs)

        # Fallback to NCCL when cp_reduce_scatter returns None
        parallel = SimpleNamespace(attn_cp_size=4, attn_cp_rank=1)

        def fake_nccl_rs(dst, src):
            dst.fill_(5.0)

        with (
            patch.object(k3_sp_collective, "cp_reduce_scatter", return_value=None),
            patch.object(boundary_ops, "get_parallel", return_value=parallel),
            patch.object(
                boundary_ops, "attn_cp_reduce_scatter_tensor", side_effect=fake_nccl_rs
            ),
        ):
            out_fallback = boundary_ops.attn_cp_interleave_reduce_scatter(x_global)
        self.assertEqual(out_fallback.shape, (64, 7168))
        self.assertTrue(
            torch.equal(out_fallback, torch.full((64, 7168), 5.0, dtype=torch.bfloat16))
        )

    def test_interleave_gather_sequence_order_and_skip_reorder(self):
        mode = SimpleNamespace(is_context_parallel_extend=lambda: True)
        metadata = interleave.InterleaveContextParallelMetadata(
            per_rank_actual_token=[4, 4, 4, 4],
            max_rank_len=[4, 4, 4, 4],
            total_seq_lens=15,
            bs=1,
        )
        fb = SimpleNamespace(forward_mode=mode, attn_cp_metadata=metadata)
        x_local = torch.randn((4, 7168), dtype=torch.bfloat16)
        seq_gathered = torch.randn((16, 7168), dtype=torch.bfloat16)

        with patch.object(
            k3_sp_collective, "cp_all_gather", return_value=seq_gathered
        ) as mock_ag:
            out = interleave.attn_cp_interleave_gather_sequence_order(x_local, fb)
        mock_ag.assert_called_once()
        self.assertTrue(mock_ag.call_args.kwargs["interleaved"])
        self.assertIs(out, seq_gathered)
        self.assertTrue(fb._cp_gathered_in_sequence_order)

        # cp_interleave_to_sequence_order consumes the flag and returns a zero-copy slice.
        reordered = interleave.cp_interleave_to_sequence_order(out, fb)
        self.assertFalse(fb._cp_gathered_in_sequence_order)
        self.assertEqual(reordered.shape, (15, 7168))
        self.assertEqual(reordered.data_ptr(), seq_gathered.data_ptr())

        # Graph capture shape returns full bucket without copy.
        metadata.graph_num_tokens = 16
        fb._cp_gathered_in_sequence_order = True
        reordered_graph = interleave.cp_interleave_to_sequence_order(out, fb)
        self.assertEqual(reordered_graph.shape, (16, 7168))
        self.assertEqual(reordered_graph.data_ptr(), seq_gathered.data_ptr())

        # gather_index forces rank-major fallback.
        metadata.gather_index = torch.arange(15)
        with patch.object(
            interleave, "attn_cp_interleave_gather", return_value=seq_gathered
        ) as mock_plain:
            out_idx = interleave.attn_cp_interleave_gather_sequence_order(x_local, fb)
        mock_plain.assert_called_once()
        self.assertIs(out_idx, seq_gathered)
        self.assertFalse(fb._cp_gathered_in_sequence_order)

    def test_cp_reduce_scatter_output_interleaved_and_fused_residual(self):
        mode = SimpleNamespace(is_context_parallel_extend=lambda: True)
        metadata = interleave.InterleaveContextParallelMetadata(
            per_rank_actual_token=[4, 4, 4, 4],
            max_rank_len=[4, 4, 4, 4],
            total_seq_lens=16,
            bs=1,
        )
        fb = SimpleNamespace(
            forward_mode=mode,
            attn_cp_metadata=metadata,
            _cp_o_proj_in_sequence_order=True,
        )
        x_global = torch.randn((16, 7168), dtype=torch.bfloat16)
        residual = torch.randn((4, 7168), dtype=torch.bfloat16)
        fused_out = torch.randn((4, 7168), dtype=torch.bfloat16)

        with patch.object(
            k3_sp_collective, "cp_reduce_scatter", return_value=fused_out
        ) as mock_rs:
            out, rem_res = boundary_ops.attn_cp_reduce_scatter_output(
                x_global, residual, fb, fuse_residual=True
            )
        mock_rs.assert_called_once_with(
            x_global, residual=residual, interleaved=True
        )
        self.assertIs(out, fused_out)
        self.assertIsNone(rem_res)
        self.assertFalse(fb._cp_o_proj_in_sequence_order)

        # If fused residual declines, retries interleaved without residual and preserves residual.
        fb._cp_o_proj_in_sequence_order = True
        calls = []

        def retry_without_res(tensor, residual=None, *, interleaved=False):
            calls.append((residual is not None, interleaved))
            return None if residual is not None else fused_out

        with patch.object(
            k3_sp_collective, "cp_reduce_scatter", side_effect=retry_without_res
        ):
            out2, rem_res2 = boundary_ops.attn_cp_reduce_scatter_output(
                x_global, residual, fb, fuse_residual=True
            )
        self.assertEqual(calls, [(True, True), (False, True)])
        self.assertIs(out2, fused_out)
        self.assertIs(rem_res2, residual)

        # If SP collective declines completely, restores rank-major before NCCL fallback.
        fb._cp_o_proj_in_sequence_order = True
        parallel = SimpleNamespace(attn_cp_size=4, attn_cp_rank=0)
        nccl_seen = {}

        def fake_nccl_rs(dst, src):
            nccl_seen["src"] = src.clone()
            dst.copy_(src[:4])

        with (
            patch.object(k3_sp_collective, "cp_reduce_scatter", return_value=None),
            patch.object(boundary_ops, "get_parallel", return_value=parallel),
            patch.object(interleave, "get_parallel", return_value=parallel),
            patch.object(
                boundary_ops, "attn_cp_reduce_scatter_tensor", side_effect=fake_nccl_rs
            ),
        ):
            out3, rem_res3 = boundary_ops.attn_cp_reduce_scatter_output(
                x_global, residual, fb, fuse_residual=True
            )
        expected_rank_major = x_global.reshape(4, 4, 7168).transpose(0, 1).flatten(0, 1)
        self.assertTrue(torch.equal(nccl_seen["src"], expected_rank_major))
        self.assertTrue(torch.equal(out3, expected_rank_major[:4]))
        self.assertIs(rem_res3, residual)

    def test_can_cp_reduce_scatter_gating(self):
        cp_group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
        )
        k3_sp_collective._STATE = k3_sp_collective._State(
            cp_group, lease, mode="attn_cp"
        )
        k3_sp_collective._INITIALIZED = True
        dev = torch.device("cpu")
        with (
            patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA B300 SXM6 AC"
            ),
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=24576),
        ):
            # Push bucket works even without allow_pull.
            self.assertTrue(
                k3_sp_collective.can_cp_reduce_scatter(
                    512, dev, torch.bfloat16, allow_pull=False
                )
            )
            # Pull bucket requires allow_pull=True and <= _max_buffer_rows.
            self.assertTrue(
                k3_sp_collective.can_cp_reduce_scatter(
                    24576, dev, torch.bfloat16, allow_pull=True
                )
            )
            self.assertFalse(
                k3_sp_collective.can_cp_reduce_scatter(
                    24576, dev, torch.bfloat16, allow_pull=False
                )
            )
            # T >= 32768 -> NCCL fallback -> False.
            self.assertFalse(
                k3_sp_collective.can_cp_reduce_scatter(
                    32768, dev, torch.bfloat16, allow_pull=True
                )
            )

    def test_kda_cp_gate_norm_fallback_vs_seq_order_fast_path(self):
        from sglang.srt.models import kimi_k3

        def _run_case(*, tokens: int, gathered_rows: int, can_rs: bool):
            heads, head_dim = 4, 128
            seq_out = torch.randn((1, tokens, heads, head_dim), dtype=torch.bfloat16)
            gate_flat = torch.randn((tokens, heads * head_dim), dtype=torch.bfloat16)
            norm_calls = []
            fused_calls = []
            reorder_calls = []

            def fake_o_norm(x, g):
                norm_calls.append(x.shape)
                return x

            def fake_cp_gate_norm(x, g, w, eps, cp_size, out_rows):
                fused_calls.append((x.shape, cp_size, out_rows))
                return torch.zeros((out_rows, heads * head_dim), dtype=torch.bfloat16)

            def fake_reorder(x, fb, rows):
                reorder_calls.append((x.shape, rows))
                return x

            class _Norm:
                activation = "sigmoid"
                bias = None
                weight = torch.ones(head_dim, dtype=torch.bfloat16)
                eps = 1e-6

                def __call__(self, x, g):
                    return fake_o_norm(x, g)

            attn_mod = SimpleNamespace(
                _kda_hip_fused_decode_ready=False,
                _kda_fused_decode_ready=False,
                do_fuse_qkvbfg=False,
                use_full_rank_gate=False,
                head_dim=head_dim,
                head_group="tp",
                all_reduce_fusion=False,
                hidden_size=7168,
                _sp_o_proj_routed=True,
                forward_qkvbfg=lambda hs: (
                    None,
                    torch.zeros((tokens, heads), dtype=torch.bfloat16),
                    torch.zeros((tokens, heads * head_dim), dtype=torch.bfloat16),
                    gate_flat,
                ),
                attn=lambda fb, **kw: seq_out,
                o_norm=_Norm(),
            )

            mode = SimpleNamespace(
                is_decode=lambda: False,
                is_target_verify=lambda: False,
                is_context_parallel_extend=lambda: True,
            )
            fb = SimpleNamespace(
                forward_mode=mode,
                logical_forward_mode=mode,
                attn_cp_metadata=SimpleNamespace(gather_index=None),
            )
            hidden_states = torch.zeros((gathered_rows, 7168), dtype=torch.bfloat16)

            with (
                torch.no_grad(),
                patch.object(
                    kimi_k3, "cp_interleave_to_sequence_order", return_value=hidden_states[:tokens]
                ),
                patch.object(kimi_k3, "is_interleave_extend", return_value=True),
                patch.object(
                    kimi_k3.k3_sp_collective,
                    "can_cp_reduce_scatter",
                    return_value=can_rs,
                ),
                patch.object(
                    kimi_k3, "get_platform", return_value=SimpleNamespace(is_cuda=True)
                ),
                patch.object(
                    kimi_k3, "get_parallel", return_value=SimpleNamespace(attn_cp_size=4)
                ),
                patch.object(kimi_k3, "cp_gate_norm", side_effect=fake_cp_gate_norm),
                patch.object(
                    kimi_k3, "cp_sequence_to_interleave_order", side_effect=fake_reorder
                ),
            ):
                out = kimi_k3.KimiK3DeltaAttention.forward_pre_o_proj(
                    attn_mod,
                    hidden_states=hidden_states,
                    positions=None,
                    forward_batch=fb,
                    zero_allocator=None,
                )
            return out, fb, norm_calls, fused_calls, reorder_calls

        # 1) Unpadded T % 4 == 0 + sp_collective eligible -> keep contiguous o_norm
        #    and sequence-order interleaved RS fast path (no cp_gate_norm, no reorder).
        out, fb, norm_calls, fused_calls, reorder_calls = _run_case(
            tokens=16, gathered_rows=16, can_rs=True
        )
        self.assertEqual(out.shape, (16, 512))
        self.assertTrue(getattr(fb, "_cp_o_proj_in_sequence_order", False))
        self.assertEqual(len(norm_calls), 1)
        self.assertEqual(fused_calls, [])
        self.assertEqual(reorder_calls, [])

        # 2) Padded T % 4 != 0 -> fuse o_norm + zero-pad + rank-major into cp_gate_norm!
        out, fb, norm_calls, fused_calls, reorder_calls = _run_case(
            tokens=13, gathered_rows=16, can_rs=True
        )
        self.assertEqual(out.shape, (16, 512))
        self.assertFalse(getattr(fb, "_cp_o_proj_in_sequence_order", False))
        self.assertEqual(norm_calls, [])
        self.assertEqual(fused_calls, [((1, 13, 4, 128), 4, 16)])
        self.assertEqual(reorder_calls, [])

        # 3) T % 4 == 0 but outside sp_collective bounds -> also fuse into cp_gate_norm!
        out, fb, norm_calls, fused_calls, reorder_calls = _run_case(
            tokens=16, gathered_rows=16, can_rs=False
        )
        self.assertEqual(out.shape, (16, 512))
        self.assertFalse(getattr(fb, "_cp_o_proj_in_sequence_order", False))
        self.assertEqual(norm_calls, [])
        self.assertEqual(fused_calls, [((1, 16, 4, 128), 4, 16)])
        self.assertEqual(reorder_calls, [])


if __name__ == "__main__":
    unittest.main()
