"""Bailing V3 must keep LLaDA3 shards, routing precision and masks model-local."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.layers.moe.utils import (
    initialize_moe_config,
    resolve_shared_experts_config,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _partial_weight_update_scope,
)
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBailingLLaDA3(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        initialize_moe_config()
        # Rank 1 sees the second half of each projection, not of the packed tensor.
        tp = SimpleNamespace(cpu_group=None, rank_in_group=1, world_size=2)
        self.enterContext(
            get_parallel().override(
                pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                pp_rank=0,
                pp_size=1,
                tp_group=tp,
                tp_size=2,
                tp_rank=1,
                attn_tp_group=tp,
                attn_tp_size=2,
                attn_tp_rank=1,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=2,
                moe_tp_rank=1,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )

    def _model(self, *, llada3=True, fp64=False):
        config = BailingHybridConfig(
            architectures=["BailingMoeV3ForCausalLM"],
            vocab_size=64,
            pad_token_id=4,
            eos_token_id=5,
            hidden_size=16,
            num_hidden_layers=1,
            layer_group_size=[1],
            head_dim=8,
            v_head_dim=8,
            num_attention_heads=2,
            num_key_value_heads=2,
            short_conv_kernel_size=4,
            no_kda_lora=True,
            num_experts=4,
            num_experts_per_tok=2,
            n_group=0,
            topk_group=0,
            moe_intermediate_size=16,
            first_k_dense_replace=0,
            router_dtype="fp32",
            moe_router_fp64_accumulation=fp64,
            llada3_config=(
                dict(
                    block_size=16,
                    mask_token_id=6,
                    valid_vocab_size=61,
                    prediction_alignment="same_position",
                    preview_mixer="bidirectional",
                )
                if llada3
                else None
            ),
        )
        layout = resolve_shared_experts_config(BailingMoeV3ForCausalLM, config, None)
        with get_model().override(shared_experts=layout):
            return BailingMoeV3ForCausalLM(config=config)

    def test_only_sampled_preview_skips_anchor_projection(self):
        from sglang.srt.layers.logits_layout import VocabSlice
        from sglang.srt.layers.logits_processor import LogitsMetadata
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.runtime_context import get_spec

        processor = self._model().logits_processor
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        for width, bs in ((16, 1), (8, 4)):
            ids = torch.arange(width * bs)
            hidden = ids[:, None].expand(-1, 16).float().contiguous()
            for label in (
                "llada3_sample_preview",
                "llada3_sample_verify",
                "llada3_preview",
                None,
            ):
                expected = (
                    hidden[ids % width != 0]
                    if label == "llada3_sample_preview"
                    else hidden
                )
                for shard in (False, True):
                    layout = (
                        VocabSlice(start=0, valid=32, vocab_size=64) if shard else None
                    )
                    method = "_get_shard_logits" if shard else "_get_logits"
                    with (
                        self.subTest(width=width, label=label, shard=shard),
                        get_spec().override(speculative_num_draft_tokens=width),
                        patch(
                            "sglang.srt.model_executor.runner_utils.capture_mode.get_capture_attention_variant",
                            return_value=label,
                        ),
                        patch.object(
                            processor, "_verify_vocab_shard", return_value=layout
                        ),
                        patch.object(
                            processor,
                            method,
                            return_value=torch.zeros(
                                len(expected), 32 if shard else 64
                            ),
                        ) as project,
                    ):
                        output = processor(ids, hidden, None, metadata)
                        torch.testing.assert_close(project.call_args.args[0], expected)
                        torch.testing.assert_close(output.hidden_states, hidden)

    def test_cache_only_still_runs_causal_model(self):
        model = self._model()
        batch = SimpleNamespace(is_llada3_cache_only=True)
        ids = torch.arange(2)
        with (
            patch.object(
                model.model, "forward", return_value=torch.zeros(2, 16)
            ) as body,
            patch.object(model.logits_processor, "forward") as head,
        ):
            result = model(ids, ids, batch)
            body.assert_called_once()
            head.assert_not_called()
            self.assertIsNone(result.next_token_logits)
            batch.is_llada3_cache_only = False
            model(ids, ids, batch)
            head.assert_called_once()

    def test_llada3_shard_masks_are_local(self):
        from sglang.srt.layers.logits_processor import LogitsProcessor

        processor = self._model().logits_processor
        head = SimpleNamespace(shard_indices=SimpleNamespace())
        # The left shard contains MASK. Only the right shard owns padding.
        for offset, masked in [(0, [6]), (32, [29, 30, 31])]:
            head.shard_indices.org_vocab_start_index = offset
            with patch.object(
                LogitsProcessor, "_get_shard_logits", return_value=torch.zeros(2, 32)
            ):
                logits = processor._get_shard_logits(None, head, None)
            for row in logits:
                self.assertEqual(
                    torch.isneginf(row).nonzero().flatten().tolist(), masked
                )
        self.assertIsNone(processor._verify_vocab_shard(head, None))

    def test_shared_expert_reduction_is_llada3_only(self):
        config = self._model().config
        reason = BailingMoeV3ForCausalLM.shared_experts_fusion_disable_reason
        with (
            patch("sglang.srt.models.bailing_moe_v3._is_cuda", True),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            self.assertIn("LLaDA3", reason(config, None))
            config.llada3_config = None
            self.assertIsNone(reason(config, None))

    def test_air_kda_output_projection_keeps_linear_contracts(self):
        attn = self._model().model.layers[0].attention
        layer = attn.o_proj
        x = torch.zeros(8, layer.weight.shape[1], dtype=layer.weight.dtype)
        # Keep the fixture small. Exercise the projection dispatch with the
        # Air topology and leave device and matrix checks to the kernel test.
        sentry = torch.full((8, 16), 1.0)
        normal = torch.full_like(sentry, 2.0)
        with (
            patch.object(attn, "hidden_size", 2560),
            patch.object(attn, "shard_tp_size", 4),
            patch.object(attn, "tp_size", 4),
            patch("sglang.srt.runtime_context.get_spec") as spec,
            patch("sglang.srt.runtime_context.get_forward") as flags,
            patch(
                "sglang.kernels.ops.gemm.llada3_kda.try_air_kda_linear",
                return_value=sentry,
            ) as fast,
            patch.object(type(layer), "__call__", return_value=(normal, None)) as base,
        ):
            spec.return_value.llada3_sharded_vocab = True
            spec.return_value.llada3_adaptive_verify = True
            flags.return_value.sp_active = False
            run = attn._llada3_output_projection
            self.assertIs(run(x), sentry)
            fast.assert_called_once_with(x, layer.weight)
            base.assert_not_called()
            fast.reset_mock()
            for obj, name, value in (
                (layer, "reduce_results", True),
                (layer, "use_decode_attn_tp", True),
                (layer, "input_is_parallel", False),
                (attn, "tp_size", 2),
                (flags.return_value, "sp_active", True),
                (spec.return_value, "llada3_sharded_vocab", False),
            ):
                with self.subTest(name=name), patch.object(obj, name, value):
                    self.assertIs(run(x), normal)
            for backend in ("torch", "gemv", "cutedsl"):
                with (
                    self.subTest(backend=backend),
                    get_context().override_server_args(bf16_gemm_backend=backend),
                ):
                    self.assertIs(run(x), normal)
            with layer.register_forward_hook(lambda *args: None):
                self.assertIs(run(x), normal)
            fast.assert_not_called()
            fast.return_value = None
            self.assertIs(run(x), normal)
            fast.assert_called_once_with(x, layer.weight)

    def test_tp_shards_and_partial_reload(self):
        """Both export layouts require every right filter on a full load."""
        model = self._model()
        prefix = "model.layers.0.attention."
        weights = {
            f"{p}_proj.weight": torch.zeros((2 if p == "b" else 16, 16))
            for p in "qkvbfg"
        }
        for i, p in enumerate("qkv"):
            weights[f"{p}_conv1d.weight"] = torch.zeros(16, 1, 4)
            weights[f"{p}_conv1d_right.weight"] = (
                torch.arange(48).view(16, 1, 3) + 50 * i
            )
        model.load_weights((prefix + key, val) for key, val in weights.items())
        attn = model.model.layers[0].attention
        right = attn.attn.llada3_params.qkv_conv1d_right.weight
        expected = torch.cat([weights[f"{p}_conv1d_right.weight"][8:] for p in "qkv"])
        torch.testing.assert_close(right, expected.to(right.dtype))

        # Older exports also supplied unused per-head softmax tensors.
        legacy = {
            f"bd_softmax_{name}": torch.tensor([1.0, 2.0])
            for name in ("logit_scale", "history_bias", "history_c")
        }
        loaded = model.load_weights(
            (prefix + key, val) for key, val in (weights | legacy).items()
        )
        self.assertTrue(loaded.isdisjoint(prefix + key for key in legacy))
        torch.testing.assert_close(right, expected.to(right.dtype))

        # A full reload cannot silently leave one fused shard stale.
        value = weights.pop("v_conv1d_right.weight") + 1
        with self.assertRaisesRegex(ValueError, "v_conv1d_right"):
            model.load_weights((prefix + key, val) for key, val in weights.items())
        with _partial_weight_update_scope():
            model.load_weights([(prefix + "v_conv1d_right.weight", value)])
        expected[-8:] = value[8:]
        torch.testing.assert_close(right, expected.to(right.dtype))

    @torch.no_grad()
    def test_router_and_vocab_isolation(self):
        for llada3, fp64, dtype in (
            (True, True, torch.float64),
            (True, False, torch.bfloat16),
            (False, True, torch.float32),
        ):
            with self.subTest(llada3=llada3, fp64=fp64):
                model = self._model(llada3=llada3, fp64=fp64)
                gate = model.model.layers[0].mlp.gate
                self.assertEqual(gate.weight.dtype, dtype)
                gate.weight.zero_()
                gate.weight[:, :2] = torch.tensor([1.0, 1 / 512])
                scores = gate(torch.ones(1, 16, dtype=torch.bfloat16))
                torch.testing.assert_close(scores, torch.full((1, 4), 1 + 1 / 512))
                logits = model.logits_processor._mask_invalid_vocab_columns(
                    torch.zeros(1, 64)
                )
                expected = [6, 61, 62, 63] if llada3 else []
                self.assertEqual(
                    torch.isneginf(logits[0]).nonzero().flatten().tolist(), expected
                )


if __name__ == "__main__":
    unittest.main()
