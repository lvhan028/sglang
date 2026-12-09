"""Unit tests for KdaDwdp under DP, CP, and pipeline parallelism."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups import parallel_hook
from sglang.srt.layers.communication.kda_dwdp import layout as dwdp_layout
from sglang.srt.layers.communication.kda_dwdp import manager as dwdp_manager
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_fake_server_args(
    *,
    kda_dwdp_size=4,
    disaggregation_mode="prefill",
    tp_size=4,
    pp_size=2,
    attn_dp_size=1,
    attn_cp_size=4,
    enable_cp_tp_group_sharing=True,
    moe_a2a_backend="megamoe",
    shared_experts_tp_size=None,
    enable_shared_experts_attn_tp=False,
    load_format="auto",
    weight_cache_mode="off",
    prefill_graph_backend=Backend.BREAKABLE,
    decode_graph_backend=Backend.DISABLED,
    arch="KimiK31ForConditionalGeneration",
    num_shared_experts=2,
    full_attention_layer_ids=None,
    routed_expert_hidden_size=None,
):
    cfg = SimpleNamespace(
        kda_dwdp_size=kda_dwdp_size,
        disaggregation_mode=disaggregation_mode,
        tp_size=tp_size,
        pp_size=pp_size,
        attn_dp_size=attn_dp_size,
        shared_experts_tp_size=shared_experts_tp_size,
        enable_shared_experts_attn_tp=enable_shared_experts_attn_tp,
        load_format=load_format,
        weight_cache_mode=weight_cache_mode,
        model_path="/fake/Kimi-K3.1-Pro",
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=prefill_graph_backend),
            decode=SimpleNamespace(backend=decode_graph_backend),
        ),
    )
    view = SimpleNamespace(
        attn_cp_size=attn_cp_size,
        enable_cp_tp_group_sharing=enable_cp_tp_group_sharing,
        moe_a2a_backend=moe_a2a_backend,
    )
    text_cfg = SimpleNamespace(
        num_shared_experts=num_shared_experts,
        full_attention_layer_ids=full_attention_layer_ids,
        routed_expert_hidden_size=routed_expert_hidden_size,
    )
    hf_config = SimpleNamespace(
        architectures=[arch],
        model_type="kimi_k31" if "KimiK3" in arch else "llama",
        text_config=text_cfg,
    )
    model_config = SimpleNamespace(hf_config=hf_config)
    return cfg, view, model_config


def _run_handle_kda_dwdp(**kwargs):
    cfg, view, model_config = _make_fake_server_args(**kwargs)
    is_k3 = "KimiK3" in model_config.hf_config.architectures[0]
    with (
        patch.object(parallel_hook, "resolving_view", return_value=cfg),
        patch.object(parallel_hook, "resolved_view", return_value=view),
        patch.object(parallel_hook, "model_config_of", return_value=model_config),
        patch.object(
            parallel_hook,
            "parse_connector_type",
            return_value=None,
        ),
        patch("sglang.srt.configs.model_config.is_kimi_k3", return_value=is_k3),
    ):
        parallel_hook.handle_kda_dwdp(SimpleNamespace())


class TestKdaDwdpLayoutAndGroups(CustomTestCase):
    def test_shard_group_layout_cp4_pp_stages(self):
        # PP0: ranks [0, 1, 2, 3], attn_tp=1, group_size=4
        members, my_group, group_rank = dwdp_layout.shard_group_layout(
            [0, 1, 2, 3], attn_tp=1, group_size=4, tp_rank=2
        )
        self.assertEqual(members, [[0, 1, 2, 3]])
        self.assertEqual((my_group, group_rank), (0, 2))

        # PP1: ranks [4, 5, 6, 7], attn_tp=1, group_size=2
        members, my_group, group_rank = dwdp_layout.shard_group_layout(
            [4, 5, 6, 7], attn_tp=1, group_size=2, tp_rank=3
        )
        self.assertEqual(members, [[4, 5], [6, 7]])
        self.assertEqual((my_group, group_rank), (1, 1))

    def test_shard_group_layout_mixed_attn_tp_and_cp(self):
        # TP8 = attn_tp=2 x attn_cp=4, group_size=4 -> identical attn_tp slices grouped
        members, my_group, group_rank = dwdp_layout.shard_group_layout(
            list(range(8)), attn_tp=2, group_size=4, tp_rank=5
        )
        self.assertEqual(members, [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertEqual((my_group, group_rank), (1, 2))

    def test_resolve_dwdp_group_reuses_tp_cpu_group_when_full_tp(self):
        sentinel_cpu_group = object()
        tp_group = SimpleNamespace(ranks=[4, 5, 6, 7], cpu_group=sentinel_cpu_group)
        with patch.object(
            dwdp_manager.dist,
            "new_group",
            side_effect=AssertionError("full-TP DWDP should reuse tp_group.cpu_group"),
        ):
            grp = dwdp_manager._resolve_dwdp_group(tp_group, [[4, 5, 6, 7]], 0)
        self.assertIs(grp, sentinel_cpu_group)

    def test_resolve_dwdp_group_creates_all_pp_subgroups_in_global_order(self):
        tp_group = SimpleNamespace(ranks=[4, 5, 6, 7], cpu_group=object())
        world_group = SimpleNamespace(world_size=8, cpu_group=object())
        created = []

        def fake_all_gather_object(out_list, obj, group=None):
            # PP0 ranks report [[0,1],[2,3]]; PP1 ranks report [[4,5],[6,7]].
            for r in range(4):
                out_list[r] = [[0, 1], [2, 3]]
            for r in range(4, 8):
                out_list[r] = [[4, 5], [6, 7]]

        def fake_new_group(members, backend=None):
            token = (tuple(members), backend)
            created.append(token)
            return token

        with (
            patch.object(dwdp_manager, "get_world_group", return_value=world_group),
            patch.object(
                dwdp_manager.dist,
                "all_gather_object",
                side_effect=fake_all_gather_object,
            ),
            patch.object(dwdp_manager.dist, "new_group", side_effect=fake_new_group),
        ):
            selected = dwdp_manager._resolve_dwdp_group(tp_group, [[4, 5], [6, 7]], 1)

        self.assertEqual(
            created,
            [
                ((0, 1), "gloo"),
                ((2, 3), "gloo"),
                ((4, 5), "gloo"),
                ((6, 7), "gloo"),
            ],
        )
        self.assertEqual(selected, ((6, 7), "gloo"))

    def test_kda_dwdp_shared_only_mode_under_cp_tp_sharing(self):
        tp_group = SimpleNamespace(
            ranks=[4, 5, 6, 7], rank_in_group=1, cpu_group=MagicMock()
        )
        par = SimpleNamespace(tp_group=tp_group, attn_tp_size=1)
        with (
            patch.object(dwdp_manager, "get_parallel", return_value=par),
            patch.object(torch.cuda, "current_device", return_value=1),
        ):
            dwdp = dwdp_manager.KdaDwdp(
                group_size=4,
                kda_layers=(),
                shared_expert_layers=[48, 49, 50],
                dummy_load=True,
            )

        self.assertIsNone(dwdp.kda)
        self.assertIsNotNone(dwdp.shared)
        self.assertIsNone(dwdp.mla)
        self.assertIsNone(dwdp.latent)
        self.assertEqual(dwdp.shared.layers, [48, 49, 50])
        self.assertFalse(dwdp.needs_layer_hook(47))
        self.assertTrue(dwdp.needs_layer_hook(48))
        self.assertTrue(dwdp.needs_layer_hook(50))
        self.assertTrue(dwdp.needs_layer_hook(51))

    def test_kda_dwdp_mla_and_latent_families_and_on_attn_end(self):
        tp_group = SimpleNamespace(
            ranks=[4, 5, 6, 7], rank_in_group=1, cpu_group=MagicMock()
        )
        par = SimpleNamespace(tp_group=tp_group, attn_tp_size=1)
        with (
            patch.object(dwdp_manager, "get_parallel", return_value=par),
            patch.object(torch.cuda, "current_device", return_value=1),
        ):
            dwdp = dwdp_manager.KdaDwdp(
                group_size=4,
                kda_layers=(),
                shared_expert_layers=[48, 49, 50],
                mla_layers=[48],
                latent_layers=[48, 49, 50],
                dummy_load=True,
            )

        self.assertIsNone(dwdp.kda)
        self.assertIsNotNone(dwdp.mla)
        self.assertIsNotNone(dwdp.latent)
        self.assertTrue(dwdp.mla._release_after_attn)
        self.assertFalse(dwdp.latent._release_after_attn)

        # Simulate layer 48 running: on_attn_end releases MLA early and drains issued prefetches.
        for fam in (dwdp.shared, dwdp.latent, dwdp.mla):
            fam._prefetch = MagicMock()
            fam._running = 0
        dwdp.on_attn_end(48)
        dwdp.mla._prefetch.release.assert_called_once_with(0)
        self.assertIsNone(dwdp.mla._running)
        dwdp.shared._prefetch.release.assert_not_called()
        dwdp.latent._prefetch.release.assert_not_called()
        for fam in (dwdp.shared, dwdp.latent, dwdp.mla):
            fam._prefetch.wait_issued.assert_called_once()

    def test_dwdp_weights_register_commits_valid_and_skips_incompatible(self):
        weights = dwdp_manager.DwdpWeights(
            "latent projections",
            [48, 49],
            group=MagicMock(),
            group_rank=0,
            group_size=4,
            device=torch.device("cpu"),
            dummy_load=True,
        )
        bound_labels = []
        for li in (48, 49):
            owner = SimpleNamespace()
            down = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.zeros((8, 16), dtype=torch.bfloat16), requires_grad=False
                )
            )
            up = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.zeros((16, 8), dtype=torch.bfloat16), requires_grad=False
                )
            )
            # Odd row count cannot be sharded across group_size=4 -> skipped cleanly.
            bad = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.zeros((5, 16), dtype=torch.bfloat16), requires_grad=False
                )
            )
            weights.register(
                li,
                owner=owner,
                projs=(
                    ("routed_expert_down_proj", "replicated", down),
                    ("routed_expert_up_proj", "replicated", up),
                    ("bad_proj", "replicated", bad),
                ),
                on_bind=bound_labels.append,
            )

        weights.commit_registered()
        self.assertTrue(weights.is_bound)
        self.assertEqual(
            bound_labels,
            [
                ("routed_expert_down_proj", "routed_expert_up_proj"),
                ("routed_expert_down_proj", "routed_expert_up_proj"),
            ],
        )
        self.assertEqual(len(weights._store.layouts[0].specs), 2)
        self.assertEqual(
            [s.row_blocks for s in weights._store.layouts[0].specs], [1, 1]
        )


class TestHandleKdaDwdpValidation(CustomTestCase):
    def test_accepts_pp2_cp4_megamoe_p4_mega(self):
        _run_handle_kda_dwdp(
            kda_dwdp_size=4,
            tp_size=4,
            pp_size=2,
            attn_dp_size=1,
            attn_cp_size=4,
            enable_cp_tp_group_sharing=True,
            moe_a2a_backend="megamoe",
            shared_experts_tp_size=None,
            prefill_graph_backend=Backend.BREAKABLE,
        )
        _run_handle_kda_dwdp(
            kda_dwdp_size=2,
            tp_size=4,
            pp_size=2,
            attn_dp_size=1,
            attn_cp_size=4,
            enable_cp_tp_group_sharing=True,
            moe_a2a_backend="megamoe",
            shared_experts_tp_size=None,
        )

    def test_accepts_pp2_dp8(self):
        _run_handle_kda_dwdp(
            kda_dwdp_size=4,
            tp_size=8,
            pp_size=2,
            attn_dp_size=8,
            attn_cp_size=1,
            enable_cp_tp_group_sharing=False,
            moe_a2a_backend="megamoe",
        )

    def test_accepts_cp_tp_sharing_with_replicated_mla_or_latent_only(self):
        _run_handle_kda_dwdp(
            kda_dwdp_size=4,
            tp_size=4,
            pp_size=2,
            attn_dp_size=1,
            attn_cp_size=4,
            enable_cp_tp_group_sharing=True,
            moe_a2a_backend="megamoe",
            shared_experts_tp_size=4,
            full_attention_layer_ids=[3, 7],
            routed_expert_hidden_size=3584,
        )

    def test_rejects_cp_tp_sharing_when_no_weights_are_replicated(self):
        with self.assertRaisesRegex(ValueError, "no replicated KDA"):
            _run_handle_kda_dwdp(
                kda_dwdp_size=4,
                tp_size=4,
                pp_size=2,
                attn_dp_size=1,
                attn_cp_size=4,
                enable_cp_tp_group_sharing=True,
                moe_a2a_backend="megamoe",
                shared_experts_tp_size=4,
            )
        with self.assertRaisesRegex(ValueError, "no replicated KDA"):
            _run_handle_kda_dwdp(
                kda_dwdp_size=4,
                tp_size=4,
                pp_size=2,
                attn_dp_size=1,
                attn_cp_size=4,
                enable_cp_tp_group_sharing=True,
                moe_a2a_backend="none",
                shared_experts_tp_size=None,
            )

    def test_rejects_invalid_modes_and_divisors(self):
        with self.assertRaisesRegex(ValueError, "PD prefill workers only"):
            _run_handle_kda_dwdp(disaggregation_mode="decode")
        with self.assertRaisesRegex(ValueError, "attention replica size"):
            _run_handle_kda_dwdp(attn_dp_size=1, attn_cp_size=1, kda_dwdp_size=2)
        with self.assertRaisesRegex(ValueError, "full prefill CUDA graph"):
            _run_handle_kda_dwdp(prefill_graph_backend=Backend.FULL)
        with self.assertRaisesRegex(ValueError, "only supported for Kimi-K3"):
            _run_handle_kda_dwdp(arch="LlamaForCausalLM")


if __name__ == "__main__":
    unittest.main()
