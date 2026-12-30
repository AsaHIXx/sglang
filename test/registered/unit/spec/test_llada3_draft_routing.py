# SPDX-License-Identifier: Apache-2.0
"""Scope the optional block router to the LLaDA3 preview."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.moe import llada3_br16, llada3_verify
from sglang.srt.arg_groups.fields.spec import Spec
from sglang.srt.arg_groups.speculative_hook import _validate_llada3_draft_routing
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import bailing_moe_v3 as bailing
from sglang.srt.models.bailing_llada3 import batch_moe_mode, use_expert_projection
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLLaDA3DraftRouting(CustomTestCase):
    def test_default_and_supported_configs(self):
        self.assertIsNone(Spec().llada3_draft_expert_capacity)
        _validate_llada3_draft_routing(Spec(), None)
        cfg = SimpleNamespace(
            llada3_draft_expert_capacity=16,
            max_running_requests=None,
            moe_runner_backend="auto",
            moe_a2a_backend=None,
        )
        hf = SimpleNamespace(
            num_experts=128,
            num_experts_per_tok=8,
            norm_topk_prob=True,
            moe_router_enable_expert_bias=True,
            score_function="sigmoid",
        )
        _validate_llada3_draft_routing(cfg, hf)
        cfg.max_running_requests = 8
        _validate_llada3_draft_routing(cfg, hf)
        hf.num_experts = 512
        cfg.max_running_requests = 2
        cfg.moe_a2a_backend = "none"
        _validate_llada3_draft_routing(cfg, hf)
        for obj, field, value in (
            (cfg, "llada3_draft_expert_capacity", 8),
            (cfg, "moe_runner_backend", "flashinfer_trtllm"),
            (cfg, "moe_a2a_backend", "deepep"),
            (hf, "num_experts", 256),
            (hf, "num_experts_per_tok", 4),
            (hf, "norm_topk_prob", False),
            (hf, "moe_router_enable_expert_bias", False),
            (hf, "score_function", "softmax"),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                with self.assertRaises(ValueError):
                    _validate_llada3_draft_routing(cfg, hf)

    def test_only_preview_bypasses_grouped_topk(self):
        preview = SimpleNamespace(is_llada3_preview=True)
        causal = SimpleNamespace(is_llada3_preview=False)
        for enabled, batch, use_block in (
            (False, preview, False),
            (True, None, False),
            (True, causal, False),
            (True, preview, True),
        ):
            with self.subTest(enabled=enabled, batch=batch):
                moe = Mock(llada3_br16=enabled)
                moe._forward_gate.return_value = (moe.logits, None)
                bailing.BailingMoE._forward_router_experts(moe, moe.hidden, batch)
                if use_block:
                    moe._llada3_block_topk.assert_called_once_with(moe.logits)
                    moe.topk.assert_not_called()
                else:
                    moe.topk.assert_called_once_with(
                        moe.hidden, moe.logits, dynamic_expert_bias=None
                    )
                    moe._llada3_block_topk.assert_not_called()

    def test_sampled_verify_defers_reduction(self):
        for variant, width, bs, interleaved, dwdp, specialized in (
            ("llada3_sample_verify", 4, 1, False, False, True),
            ("llada3_sample_verify", 8, 1, False, False, True),
            ("llada3_sample_verify", 16, 1, False, False, True),
            ("llada3_sample_verify", 12, 1, False, False, False),
            ("llada3_sample_verify", 8, 2, False, False, False),
            ("llada3_sample_verify", 8, 1, True, False, False),
            ("llada3_sample_verify", 8, 1, False, True, False),
            ("llada3_sample_preview", 8, 1, False, False, False),
            ("llada3_verify", 8, 1, False, False, False),
            (None, 8, 1, False, False, False),
        ):
            batch = SimpleNamespace(
                batch_size=bs,
                is_llada3_preview=variant == "llada3_sample_preview",
            )
            moe = Mock(
                llada3_br16=False,
                llada3_short_verify=True,
                tp_size=4,
                hidden_size=2560,
                llada3_batch_moe=None,
            )
            moe.experts.quant_method.w13_swiglu_interleaved = interleaved
            moe.experts._dwdp_bound = dwdp
            moe._forward_gate.return_value = (moe.logits, None)
            routes = bailing.StandardTopKOutput(moe.weights, moe.ids, moe.logits)
            moe.topk.return_value = routes
            hidden = torch.empty(width, 16)
            with (
                self.subTest(variant=variant, width=width, bs=bs),
                patch.object(
                    bailing, "get_capture_attention_variant", return_value=variant
                ),
                patch.object(llada3_verify, "short_verify_experts") as project,
            ):
                result = bailing.BailingMoE._forward_router_experts(moe, hidden, batch)
                if specialized:
                    self.assertIs(result, project.return_value)
                    moe.experts.assert_not_called()
                    # Unsupported layouts must still reach the standard runner.
                    project.return_value = None
                    result = bailing.BailingMoE._forward_router_experts(
                        moe, hidden, batch
                    )
                else:
                    project.assert_not_called()
                self.assertIs(result, moe.experts.return_value)
                moe.experts.assert_called_once_with(hidden, routes)

    def test_b16_projections_are_scoped_to_sampled_graphs(self):
        for preview, br16, size, bs, specialized in (
            (False, False, 1536, 1, True),
            (True, True, 1536, 1, True),
            (True, False, 1536, 1, False),
            (True, True, 1536, 2, False),
            (False, True, 2560, 1, True),
            (True, True, 2560, 1, True),
            (True, False, 2560, 1, False),
            (False, True, 2560, 2, False),
        ):
            batch = SimpleNamespace(batch_size=bs, is_llada3_preview=preview)
            moe = Mock(
                llada3_br16=br16,
                llada3_short_verify=True,
                hidden_size=size,
                llada3_batch_moe=None,
                tp_size=1 if size == 1536 else 4,
            )
            moe.experts.quant_method.w13_swiglu_interleaved = False
            moe.experts._dwdp_bound = False
            moe._forward_gate.return_value = (moe.logits, None)
            routes = bailing.StandardTopKOutput(moe.weights, moe.ids, moe.logits)
            moe.topk.return_value = moe._llada3_block_topk.return_value = routes
            label = "llada3_sample_preview" if preview else "llada3_sample_verify"
            with (
                self.subTest(preview=preview, br16=br16, size=size, bs=bs),
                patch.object(
                    bailing, "get_capture_attention_variant", return_value=label
                ),
                patch.object(llada3_verify, "short_verify_experts") as project,
            ):
                hidden = torch.empty(16, size)
                result = bailing.BailingMoE._forward_router_experts(moe, hidden, batch)
                if specialized:
                    self.assertIs(result, project.return_value)
                    self.assertEqual(project.call_args.kwargs["preview"], preview)
                    moe.experts.assert_not_called()
                else:
                    project.assert_not_called()
                    moe.experts.assert_called_once_with(hidden, routes)

    def test_aligned_projections(self):
        for tp, bs, rows, label, prefill, specialized in (
            (2, 8, 64, "llada3_sample_verify", False, True),
            (2, 3, 24, "llada3_sample_preview", False, True),
            (2, 2, 16, "llada3_sample_verify", False, False),
            (2, 8, 56, "llada3_sample_preview", False, False),
            (2, 8, 64, "llada3_verify", False, False),
            (4, 1, 4096, None, True, True),
            (4, 1, 8192, None, True, True),
            (4, 1, 4096, None, False, False),
            (4, 2, 4096, None, True, False),
            (4, 1, 4095, None, True, False),
        ):
            preview = label == "llada3_sample_preview"
            batch = SimpleNamespace(
                batch_size=bs, is_llada3_preview=preview, forward_mode=Mock()
            )
            batch.forward_mode.is_extend_without_speculative.return_value = prefill
            moe = Mock(
                llada3_br16=True,
                llada3_short_verify=True,
                tp_size=tp,
                hidden_size=1536 if tp == 2 else 2560,
                llada3_batch_moe=None,
            )
            moe.experts.quant_method.w13_swiglu_interleaved = False
            moe.experts._dwdp_bound = False
            moe._forward_gate.return_value = (moe.logits, None)
            routes = bailing.StandardTopKOutput(moe.weights, moe.ids, moe.logits)
            moe.topk.return_value = moe._llada3_block_topk.return_value = routes
            hidden = torch.empty(rows, 1536 if tp == 2 else 2560, device="meta")
            with (
                self.subTest(tp=tp, bs=bs, rows=rows, label=label, prefill=prefill),
                patch.object(
                    bailing, "get_capture_attention_variant", return_value=label
                ),
                patch.object(llada3_verify, "short_verify_experts") as project,
            ):
                result = bailing.BailingMoE._forward_router_experts(moe, hidden, batch)
                if specialized:
                    self.assertIs(result, project.return_value)
                    self.assertIsNotNone(project.call_args.kwargs["align"])
                    moe.experts.assert_not_called()
                else:
                    project.assert_not_called()
                    moe.experts.assert_called_once_with(hidden, routes)

    def test_ar_padding_must_not_capture_singleton_into_batched_tiles(self):
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=Backend.FULL, bs=[4, 8])
            ),
            disable_cuda_graph_padding=False,
        )
        overlap = SimpleNamespace(enable_two_batch_overlap=False)
        parallel = SimpleNamespace(moe_dense_tp_size=None)
        spec = SimpleNamespace(llada3_fast="ar")

        def mode():
            return batch_moe_mode(
                spec, SimpleNamespace(graph=graph, overlap=overlap), parallel, 8
            )

        self.assertIsNone(mode())
        graph.disable_cuda_graph_padding = True
        self.assertEqual(mode(), "ar")
        graph.disable_cuda_graph_padding = False
        graph.cuda_graph_config.decode.bs.insert(0, 1)
        self.assertEqual(mode(), "ar")
        overlap.enable_two_batch_overlap = True
        self.assertIsNone(mode())
        overlap.enable_two_batch_overlap = False
        parallel.moe_dense_tp_size = 1
        self.assertIsNone(mode())

    def test_batch_tiles_respect_forward_mode_and_actual_rows(self):
        layer = SimpleNamespace(tp_size=2, hidden_size=2560, llada3_br16=True)
        batch = SimpleNamespace(is_llada3_preview=False)
        for mode, forward, bs, rows, expected in (
            ("ar", ForwardMode.DECODE, 1, 1, False),
            ("ar", ForwardMode.DECODE, 4, 4, True),
            ("ar", ForwardMode.EXTEND, 4, 4, False),
            ("bd", ForwardMode.DLLM_EXTEND, 3, 96, True),
            ("bd", ForwardMode.DLLM_EXTEND, 2, 32, True),
            ("bd", ForwardMode.DLLM_EXTEND, 1, 32, False),
            ("bd", ForwardMode.EXTEND, 2, 64, False),
            ("self-spec", ForwardMode.TARGET_VERIFY, 1, 16, False),
            ("self-spec", ForwardMode.TARGET_VERIFY, 2, 16, True),
            ("self-spec", ForwardMode.TARGET_VERIFY, 32, 256, True),
            ("self-spec", ForwardMode.TARGET_VERIFY, 33, 264, False),
            ("self-spec", ForwardMode.TARGET_VERIFY, 4, 64, False),
        ):
            layer.llada3_batch_moe = mode
            batch.batch_size = bs
            batch.forward_mode = forward
            with self.subTest(mode=mode, bs=bs, rows=rows, forward=forward):
                self.assertEqual(
                    use_expert_projection(layer, batch, rows, "llada3_sample_verify"),
                    expected,
                )

    def test_batched_air_verify_keeps_native_topk(self):
        for tp in (1, 2, 4):
            for preview in (False, True):
                layer = Mock(
                    llada3_br16=True,
                    llada3_short_verify=True,
                    llada3_batch_moe="self-spec",
                    tp_size=tp,
                    hidden_size=2560,
                )
                batch = SimpleNamespace(
                    batch_size=2,
                    is_llada3_preview=preview,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                )
                layer.experts.quant_method.w13_swiglu_interleaved = False
                layer.experts._dwdp_bound = False
                layer._forward_gate.return_value = (layer.logits, None)
                routes = bailing.StandardTopKOutput(
                    layer.weights, layer.ids, layer.logits
                )
                layer.topk.return_value = layer._llada3_block_topk.return_value = routes
                x = torch.empty(16, 2560, device="meta")
                label = "llada3_sample_preview" if preview else "llada3_sample_verify"
                with (
                    self.subTest(tp=tp, preview=preview),
                    patch.object(
                        bailing, "get_capture_attention_variant", return_value=label
                    ),
                    patch.object(llada3_verify, "short_verify_experts") as project,
                ):
                    result = bailing.BailingMoE._forward_router_experts(layer, x, batch)
                    self.assertIs(result, project.return_value)
                    self.assertIsNotNone(project.call_args.kwargs["align"])
                    self.assertEqual(layer.topk.called, not preview)
                    self.assertEqual(layer._llada3_block_topk.called, preview)

    def test_expert_scaling_and_recording(self):
        moe = Mock(layer_id=4, routed_scaling_factor=2.5)
        ids = torch.arange(8, dtype=torch.int32)[None]
        weights = torch.full((1, 8), 0.125)
        for fuse in (False, True):
            moe.topk.topk_config.apply_routed_scaling_factor_on_output = fuse
            moe.topk.topk_config.allow_routed_experts_capture = False
            with (
                self.subTest(fuse=fuse),
                patch.object(
                    bailing,
                    "get_spec",
                    return_value=SimpleNamespace(speculative_num_draft_tokens=8),
                ),
                patch.object(
                    llada3_br16, "llada3_br16", return_value=(weights, ids)
                ) as route,
                patch.object(bailing, "get_global_expert_distribution_recorder") as get,
            ):
                out = bailing.BailingMoE._llada3_block_topk(moe, moe.logits)
                route.assert_called_once_with(moe.logits, moe.correction_bias, width=8)
                self.assertIs(out.router_logits, moe.logits)
                self.assertIs(out.topk_ids, ids)
                torch.testing.assert_close(
                    out.topk_weights, weights * (2.5 if fuse else 1.0)
                )
                get.return_value.on_select_experts.assert_called_once_with(topk_ids=ids)


if __name__ == "__main__":
    unittest.main()
