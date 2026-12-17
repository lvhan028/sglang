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

    def test_gather_hidden_states_uses_sp_collective_with_copy_while_kv_stays_nccl(
        self,
    ):
        """gather_hidden_states (main stream, e.g. DFlash aux capture) routes
        through k3_sp_collective.cp_all_gather(..., interleaved=True, copy_output=True)
        while gather_kv_cache (concurrent DSA side streams) stays on NCCL."""
        strat = interleave.InterleaveCPStrategy(cp_size=4)
        meta = interleave.InterleaveContextParallelMetadata(
            per_rank_actual_token=[4, 4, 4, 4],
            per_rank_logical_token=[4, 4, 4, 4],
            total_seq_lens=16,
            gather_index=None,
        )
        fb = SimpleNamespace(attn_cp_metadata=meta)
        x = torch.randn((4, 7168), dtype=torch.bfloat16)
        sentinel = torch.randn((16, 7168), dtype=torch.bfloat16)
        mock_parallel = SimpleNamespace(attn_cp_rank=1, attn_cp_group=SimpleNamespace())

        with (
            patch(
                "sglang.srt.layers.cp.base.get_parallel", return_value=mock_parallel
            ),
            patch.object(
                k3_sp_collective, "cp_all_gather", return_value=sentinel
            ) as mock_sp_ag,
            patch.object(
                interleave, "attn_cp_all_gather_into_tensor"
            ) as mock_nccl_ag,
        ):
            out_h = strat.gather_hidden_states(x, fb)
            self.assertIs(out_h, sentinel)
            mock_sp_ag.assert_called_once()
            self.assertTrue(mock_sp_ag.call_args.kwargs["interleaved"])
            self.assertTrue(mock_sp_ag.call_args.kwargs["copy_output"])
            mock_nccl_ag.assert_not_called()

        with (
            patch(
                "sglang.srt.layers.cp.base.get_parallel", return_value=mock_parallel
            ),
            patch.object(
                k3_sp_collective,
                "cp_all_gather",
                side_effect=AssertionError("side-stream KV gather must not use SP"),
            ),
            patch.object(interleave, "get_parallel", return_value=mock_parallel),
            patch.object(interleave, "is_allocation_symmetric", return_value=False),
            patch.object(
                interleave, "attn_cp_all_gather_into_tensor"
            ) as mock_nccl_ag,
            patch.object(interleave, "_use_interleave_rows", return_value=False),
        ):
            out_kv = strat.gather_kv_cache(x, fb)
            self.assertEqual(out_kv.shape, (16, 7168))
            mock_nccl_ag.assert_called_once()

    def test_cp_all_gather_direct_copy_output_avoids_symm_aliasing(self):
        """copy_output=True clones direct multicast output so multiple gathered
        aux tensors stay independent."""
        group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
            get_communicator=MagicMock(),
        )
        k3_sp_collective._STATE = k3_sp_collective._State(
            group, lease, mode="attn_cp"
        )
        k3_sp_collective._INITIALIZED = True
        symm_out = torch.zeros((16, 7168), dtype=torch.bfloat16)
        x = torch.ones((4, 7168), dtype=torch.bfloat16)
        dispatch = SimpleNamespace(strategy="direct", tuning=sp_collective.DEFAULT_TUNING)

        with (
            patch.object(sp_collective, "get_dispatch", return_value=dispatch),
            patch.object(k3_sp_collective, "_fits_symm_buffer", return_value=True),
            patch.object(k3_sp_collective, "_symm_buffer", return_value=symm_out),
            patch.object(k3_ar_fusion, "get_mc_ptr", return_value=0x1000),
            patch.object(
                sp_collective, "all_gather_direct", return_value=symm_out
            ),
        ):
            aliased = k3_sp_collective.cp_all_gather(
                x, interleaved=True, copy_output=False
            )
            cloned = k3_sp_collective.cp_all_gather(
                x, interleaved=True, copy_output=True
            )
            self.assertEqual(aliased.data_ptr(), symm_out.data_ptr())
            self.assertNotEqual(cloned.data_ptr(), symm_out.data_ptr())

    def test_cp_all_gather_packed_multi_width_aux_hidden_states(self):
        """Packed multi-layer aux hidden states (width = k * 7168) gather
        slice-by-slice over NVLS SP collective into a fresh non-aliased tensor."""
        group = SimpleNamespace(
            world_size=4,
            ranks=[0, 1, 2, 3],
            cpu_group=SimpleNamespace(group_name="cp_tp_0"),
        )
        lease = SimpleNamespace(
            has_multicast=True,
            world_size=4,
            request=SimpleNamespace(push_slot_bytes=4 * 1024 * 1024),
            get_communicator=MagicMock(),
        )
        k3_sp_collective._STATE = k3_sp_collective._State(
            group, lease, mode="attn_cp"
        )
        k3_sp_collective._INITIALIZED = True
        symm_out = torch.zeros((16, 7168), dtype=torch.bfloat16)
        packed = torch.randn((4, 5 * 7168), dtype=torch.bfloat16)
        seen_slices = []

        def fake_ag_with_state(state, t, *, interleaved=False, copy_output=False):
            self.assertTrue(interleaved)
            self.assertFalse(copy_output)
            self.assertEqual(t.shape, (4, 7168))
            self.assertTrue(t.is_contiguous())
            seen_slices.append(t.clone())
            symm_out.copy_(t.repeat_interleave(4, dim=0))
            return symm_out

        with patch.object(
            k3_sp_collective,
            "_all_gather_with_state",
            side_effect=fake_ag_with_state,
        ):
            out = k3_sp_collective.cp_all_gather(
                packed, interleaved=True, copy_output=True
            )

        self.assertIsNotNone(out)
        self.assertEqual(len(seen_slices), 5)
        self.assertEqual(out.shape, (16, 5 * 7168))
        self.assertNotEqual(out.data_ptr(), symm_out.data_ptr())
        for i in range(5):
            s = i * 7168
            e = s + 7168
            self.assertTrue(
                torch.equal(out[:, s:e], packed[:, s:e].repeat_interleave(4, dim=0))
            )

    def test_embed_cp_sharded_matches_all_reduce_and_interleave_shard(self):
        """_embed_cp_sharded reduces local vocab shards via interleaved RS and
        zero-pads trailing slots on non-divisible token counts."""
        from sglang.srt.layers.cp.utils import cp_shard_model_inputs
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from sglang.srt.models import kimi_k3

        vocab = torch.randn((32, 7168), dtype=torch.bfloat16)
        # Ensure token 0 has a non-zero embedding so unzeroed padding rows fail loudly.
        vocab[0].fill_(7.0)
        input_ids = torch.tensor([1, 5, 9, 13, 17, 21, 25, 29, 3, 7], dtype=torch.long)
        # 10 tokens over cp=4 after pad_logical_token_to_physical:
        # per_rank_logical_token=[3, 3, 2, 2], per_rank_actual_token=[4, 4, 4, 4].
        meta = interleave.InterleaveContextParallelMetadata(
            per_rank_actual_token=[4, 4, 4, 4],
            per_rank_logical_token=[3, 3, 2, 2],
            max_rank_len=[4, 4, 4, 4],
            total_seq_lens=10,
            gather_index=None,
        )
        fb = SimpleNamespace(attn_cp_metadata=meta)

        for cp_rank in range(4):
            embed = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
            embed.tp_size = 4
            embed.use_attn_tp_group = False
            embed.output_dtype = torch.bfloat16
            embed.embedding_dim = 7168
            embed.num_embeddings = 32
            embed.weight = vocab
            embed.embed_local_shard = lambda toks: vocab[toks]

            parallel = SimpleNamespace(
                tp_size=4,
                attn_cp_size=4,
                attn_cp_rank=cp_rank,
                tp_group=SimpleNamespace(ranks=[0, 1, 2, 3]),
                attn_cp_group=SimpleNamespace(ranks=[0, 1, 2, 3]),
            )

            def fake_cp_rs(tensor, residual=None, interleaved=False):
                self.assertIsNone(residual)
                self.assertTrue(interleaved)
                return tensor[cp_rank::4].clone()

            with (
                patch.object(kimi_k3, "is_interleave_extend", return_value=True),
                patch.object(kimi_k3, "get_parallel", return_value=parallel),
                patch.object(k3_sp_collective, "cp_enabled", return_value=True),
                patch.object(
                    k3_sp_collective, "can_cp_reduce_scatter", return_value=True
                ),
                patch.object(
                    k3_sp_collective, "requires_symmetric_rs", return_value=False
                ),
                patch.object(
                    k3_sp_collective, "cp_reduce_scatter", side_effect=fake_cp_rs
                ),
            ):
                got = kimi_k3._embed_cp_sharded(embed, input_ids, fb)

            self.assertIsNotNone(got)
            self.assertEqual(got.shape, (4, 7168))
            expected_actual = vocab[input_ids[cp_rank::4]]
            local_n = meta.per_rank_logical_token[cp_rank]
            self.assertTrue(torch.equal(got[:local_n], expected_actual))
            self.assertTrue(torch.equal(got[local_n:], torch.zeros_like(got[local_n:])))

        # Unpadded unequal shards (per_rank_logical_token=None) must fall back cleanly.
        meta_unpadded = interleave.InterleaveContextParallelMetadata(
            per_rank_actual_token=[3, 3, 2, 2],
            per_rank_logical_token=None,
            total_seq_lens=10,
            gather_index=None,
        )
        fb_unpadded = SimpleNamespace(attn_cp_metadata=meta_unpadded)
        with (
            patch.object(kimi_k3, "is_interleave_extend", return_value=True),
            patch.object(kimi_k3, "get_parallel", return_value=parallel),
            patch.object(k3_sp_collective, "cp_enabled", return_value=True),
        ):
            self.assertIsNone(kimi_k3._embed_cp_sharded(embed, input_ids, fb_unpadded))

        # cp_shard_model_inputs(..., pre_sharded_hidden_states=True) must pass
        # pre-sharded embeds through without re-sharding them.
        pre_sharded = torch.randn((4, 7168), dtype=torch.bfloat16)
        pos = torch.arange(10, dtype=torch.long)
        with (
            patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=True),
            patch(
                "sglang.srt.layers.cp.utils.cp_shard_position_ids",
                return_value=pos[:4],
            ),
            patch(
                "sglang.srt.layers.cp.utils.cp_shard_hidden_states",
                side_effect=lambda t, _fb: t[:4],
            ) as mock_shard,
            patch(
                "sglang.srt.layers.cp.utils.cp_interleave_input_ids",
                return_value=input_ids,
            ),
        ):
            with cp_shard_model_inputs(
                pre_sharded,
                pos,
                fb,
                input_ids,
                pre_sharded_hidden_states=True,
            ) as (sharded_h, _, _):
                self.assertIs(sharded_h, pre_sharded)
            # Called once for input_ids only, NOT for pre_sharded hidden states.
            self.assertEqual(mock_shard.call_count, 1)


if __name__ == "__main__":
    unittest.main()
