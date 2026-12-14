"""K3 wrappers must expose the local layer range to runner buffer sizing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components import misc_utils
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    resolve_layer_indices,
)
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestKimiK3PipelineLayers(CustomTestCase):
    def _build_text_model(self, start, end):
        with (
            patch.object(
                kimi_k3,
                "KimiK3LinearModel",
                return_value=SimpleNamespace(start_layer=start, end_layer=end),
            ),
            patch.object(
                kimi_k3,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_group=SimpleNamespace(is_last_rank=False)
                ),
            ),
            patch.object(kimi_k3, "LogitsProcessor"),
        ):
            return kimi_k3.KimiK3LinearForCausalLM(
                SimpleNamespace(vocab_size=16, hidden_size=8)
            )

    def _assert_runner_bank(self, model, arch, start, end):
        text_config = SimpleNamespace(attn_res_block_size=4)
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch]),
            hf_text_config=text_config,
            num_hidden_layers=6,
            num_attention_layers=6,
            num_nextn_predict_layers=None,
            swa_attention_layer_ids=None,
        )
        info = resolve_layer_indices(
            model=model, model_config=model_config, is_draft_worker=False
        )
        self.assertEqual((info.start_layer, info.end_layer), (start, end))
        self.assertEqual(info.num_effective_layers, end - start)
        with patch.object(
            misc_utils,
            "get_parallel",
            return_value=SimpleNamespace(pp_size=2, pp_rank=1),
        ):
            blocks = misc_utils.resolve_pp_proxy_residual_num_blocks(
                model_config=model_config, start_layer=info.start_layer
            )
        self.assertEqual(blocks, (start + 3) // 4)
        buffers = allocate_pp_proxy_tensors(
            max_num_tokens=3,
            max_hidden_tokens=3,
            hidden_size=8,
            dtype=torch.float32,
            pp_proxy_residual_num_blocks=blocks,
        )
        self.assertEqual(buffers["attn_res_bank"].shape, (3, blocks, 8))

    def test_text_model_sizes_inherited_bank_at_both_cuts(self):
        for start in (3, 4):
            with self.subTest(start=start):
                self._assert_runner_bank(
                    self._build_text_model(start, 6),
                    "KimiK3LinearForCausalLM",
                    start,
                    6,
                )

    def test_multimodal_model_exposes_language_layer_range(self):
        for start in (3, 4):
            with (
                self.subTest(start=start),
                patch.object(kimi_k3, "KimiK3VisionTower"),
                patch.object(kimi_k3, "KimiK3MultiModalProjector"),
                patch.object(
                    kimi_k3,
                    "KimiK3LinearForCausalLM",
                    return_value=self._build_text_model(start, 6),
                ),
            ):
                model = kimi_k3.KimiK3ForConditionalGeneration(
                    SimpleNamespace(
                        encoder_only=False,
                        vision_config=SimpleNamespace(),
                        text_config=SimpleNamespace(),
                    )
                )
                self._assert_runner_bank(
                    model, "KimiK3ForConditionalGeneration", start, 6
                )

    def test_encoder_only_keeps_existing_layer_range(self):
        with (
            patch.object(kimi_k3, "KimiK3VisionTower"),
            patch.object(kimi_k3, "KimiK3MultiModalProjector"),
        ):
            model = kimi_k3.KimiK3ForConditionalGeneration(
                SimpleNamespace(
                    encoder_only=True,
                    vision_config=SimpleNamespace(),
                    text_config=SimpleNamespace(num_hidden_layers=6),
                )
            )
        self.assertIsNone(model.language_model)
        self.assertEqual((model.start_layer, model.end_layer), (0, 6))


class _DummyVisionTower(torch.nn.Module):
    def __init__(self, _cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self.precompiled_rope = 0
        self.precompiled_attn = 0

    def precompile_fused_rope(self):
        self.precompiled_rope += 1
        return True

    def precompile_attention_backend(self):
        self.precompiled_attn += 1
        return True


class _DummyProjector(torch.nn.Module):
    def __init__(self, _cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))


class _DummyLanguageModel(torch.nn.Module):
    def __init__(self, *, is_first_rank: bool):
        super().__init__()
        self.pp_group = SimpleNamespace(
            is_first_rank=is_first_rank, is_last_rank=not is_first_rank
        )
        self.loaded_names = []

    def load_weights(self, weights):
        self.loaded_names = [name for name, _ in weights]
        return set(self.loaded_names)


class TestKimiK3VisionTowerSkip(CustomTestCase):
    """Skip constructing/loading the 0.895 GB vision tower on non-first PP
    ranks and PD decode workers without requiring --language-only."""

    def _build_model(
        self,
        *,
        is_first_rank: bool = True,
        disaggregation_mode: str = "null",
        enable_pd_role_switch: bool = False,
        language_only: bool = False,
        encoder_only: bool = False,
        model_cls=kimi_k3.KimiK31ForConditionalGeneration,
    ):
        lm = _DummyLanguageModel(is_first_rank=is_first_rank)
        config = SimpleNamespace(
            encoder_only=encoder_only,
            language_only=language_only,
            vision_config=SimpleNamespace(),
            text_config=SimpleNamespace(num_hidden_layers=6),
        )
        with (
            get_context().override_server_args(
                disaggregation_mode=disaggregation_mode,
                enable_pd_role_switch=enable_pd_role_switch,
            ),
            patch.object(kimi_k3, "KimiK3VisionTower", _DummyVisionTower),
            patch.object(kimi_k3, "KimiK3MultiModalProjector", _DummyProjector),
            patch.object(kimi_k3, "KimiK3LinearForCausalLM", return_value=lm),
        ):
            model = model_cls(config)
        return model, lm

    def test_pp0_prefill_builds_loads_and_precompiles_vision(self):
        model, lm = self._build_model(
            is_first_rank=True, disaggregation_mode="prefill"
        )
        self.assertIsInstance(model.vision_tower, _DummyVisionTower)
        self.assertIsInstance(model.mm_projector, _DummyProjector)

        sample_weights = [
            ("vision_tower.weight", torch.tensor([1.0, 2.0])),
            ("mm_projector.weight", torch.tensor([3.0, 4.0])),
            ("language_model.model.embed_tokens.weight", torch.ones(2)),
        ]
        model.load_weights(sample_weights)
        torch.testing.assert_close(
            model.vision_tower.weight.data, torch.tensor([1.0, 2.0])
        )
        torch.testing.assert_close(
            model.mm_projector.weight.data, torch.tensor([3.0, 4.0])
        )
        self.assertEqual(lm.loaded_names, ["model.embed_tokens.weight"])

        model.precompile_kernels_after_loading()
        self.assertEqual(model.vision_tower.precompiled_rope, 1)
        self.assertEqual(model.vision_tower.precompiled_attn, 1)

    def test_pp1_and_decode_skip_vision_without_language_only(self):
        cases = [
            ("pp1_prefill", dict(is_first_rank=False, disaggregation_mode="prefill")),
            ("pp1_single", dict(is_first_rank=False, disaggregation_mode="null")),
            ("decode_pp0", dict(is_first_rank=True, disaggregation_mode="decode")),
            (
                "language_only_pp0",
                dict(is_first_rank=True, disaggregation_mode="prefill", language_only=True),
            ),
        ]
        for label, kwargs in cases:
            with self.subTest(case=label):
                model, lm = self._build_model(**kwargs)
                self.assertIsNone(model.vision_tower)
                self.assertIsNone(model.mm_projector)
                self.assertEqual(list(model.named_parameters()), [])

                sample_weights = [
                    ("vision_tower.weight", torch.tensor([1.0, 2.0])),
                    ("mm_projector.weight", torch.tensor([3.0, 4.0])),
                    ("language_model.model.layers.0.weight", torch.ones(2)),
                ]
                with patch.object(kimi_k3.logger, "warning") as mock_warn:
                    model.load_weights(sample_weights)
                mock_warn.assert_not_called()
                self.assertEqual(lm.loaded_names, ["model.layers.0.weight"])

                # Precompile must be a clean no-op when vision_tower is absent.
                model.precompile_kernels_after_loading()
                with self.assertRaisesRegex(RuntimeError, "vision tower is not loaded"):
                    model.get_image_feature([])

    def test_decode_with_pd_role_switch_and_encoder_only_keep_vision(self):
        role_switch_model, _ = self._build_model(
            is_first_rank=True,
            disaggregation_mode="decode",
            enable_pd_role_switch=True,
        )
        self.assertIsInstance(role_switch_model.vision_tower, _DummyVisionTower)
        self.assertIsInstance(role_switch_model.mm_projector, _DummyProjector)

        enc_model, _ = self._build_model(
            is_first_rank=False,
            disaggregation_mode="decode",
            encoder_only=True,
        )
        self.assertIsNone(enc_model.language_model)
        self.assertIsInstance(enc_model.vision_tower, _DummyVisionTower)
        self.assertIsInstance(enc_model.mm_projector, _DummyProjector)


if __name__ == "__main__":
    unittest.main()
