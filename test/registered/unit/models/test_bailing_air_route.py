# SPDX-License-Identifier: Apache-2.0
"""The fast Air router is scoped to registered TVCE heads and sampled graphs."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.moe import llada3_air_route as router
from sglang.kernels.ops.moe import llada3_verify as verify
from sglang.srt.models import bailing_moe_v3 as bailing
from sglang.srt.speculative import llada3_head_config as heads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestAirRouter(CustomTestCase):
    def test_only_air_tvce_loads_router(self):
        layer = Mock(
            tp_size=4,
            num_shared_experts=1,
            llada3_air_fused_draft=False,
            norm_expert_prob=True,
            score_function="sigmoid",
            num_expert_group=8,
            topk_group=4,
        )
        layer.gate.weight.dtype = torch.bfloat16
        prepare = bailing.BailingMoE._prepare_air_router
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bailing, "get_spec") as spec,
            patch.object(bailing, "get_exec") as runtime,
            patch.object(router, "prepare_air_router") as jit,
        ):
            spec.return_value.llada3_fast = "self-spec"
            spec.return_value.llada3_air_fused_moe = True
            runtime.return_value.moe.expert_distribution_recorder_mode = None
            runtime.return_value.features.enable_return_routed_experts = False
            for export in heads._EXPORTS.values():
                for digest in (export.fixed, export.tvce):
                    if digest is None:
                        continue
                    path = Path(tmp) / digest
                    path.touch()
                    spec.return_value.llada3_correction_head = str(path)
                    with patch.object(heads, "_digest", return_value=digest) as read:
                        for _ in range(2):
                            result = prepare(layer)
                            if export.model == "air" and digest == export.tvce:
                                self.assertIs(result, jit.return_value)
                            else:
                                self.assertIsNone(result)
                        read.assert_called_once()
            # The draft-only kernel needs block routing. A global fusion
            # request still has a valid causal path when BR16 is disabled.
            with (
                patch.object(spec.return_value, "llada3_air_fused_moe", False),
                patch.object(layer, "llada3_air_fused_draft", True),
                patch.object(heads, "is_air_tvce_head", return_value=True),
            ):
                layer.llada3_br16 = False
                self.assertIsNone(prepare(layer))
                layer.llada3_br16 = True
                self.assertIs(prepare(layer), jit.return_value)
            jit.reset_mock()
            for obj, key, value in (
                (layer, "tp_size", 2),
                (layer, "num_expert_group", 1),
                (layer, "correction_bias", None),
                (layer.gate.weight, "dtype", torch.float32),
                (spec.return_value, "llada3_fast", None),
                (spec.return_value, "llada3_air_fused_moe", False),
                (runtime.return_value.features, "enable_return_routed_experts", True),
                (runtime.return_value.moe, "expert_distribution_recorder_mode", "stat"),
            ):
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.assertIsNone(prepare(layer))
            jit.assert_not_called()

    def test_preview_and_verify_only(self):
        layer = Mock(
            llada3_br16=True,
            gate=torch.nn.Identity(),
            topk=torch.nn.Identity(),
            tp_size=4,
            llada3_batch_moe=None,
            llada3_air_fused_draft=False,
        )
        layer.gate.weight = torch.empty(0)
        layer.experts._dwdp_bound = False
        layer.experts.quant_method.w13_swiglu_interleaved = False
        run = bailing.BailingMoE._try_air_experts
        for label, preview, br16, bs, active in (
            ("llada3_sample_preview", True, True, 1, True),
            ("llada3_sample_preview", True, False, 1, False),
            ("llada3_sample_verify", False, False, 1, True),
            ("llada3_sample_verify", False, True, 2, False),
            ("llada3_sample_verify", True, True, 1, False),
            ("llada3_verify", False, True, 1, False),
            (None, False, True, 1, False),
        ):
            layer.llada3_br16 = br16
            batch = SimpleNamespace(batch_size=bs, is_llada3_preview=preview)
            with (
                self.subTest(label=label, preview=preview, br16=br16, bs=bs),
                patch.object(
                    bailing, "get_capture_attention_variant", return_value=label
                ),
                patch.object(
                    router,
                    "air_route",
                    return_value=(layer.weights, layer.ids, layer.layout),
                ) as route,
                patch.object(verify, "short_verify_experts") as project,
            ):
                out = run(layer, layer.hidden, batch)
                if active:
                    self.assertIs(out, project.return_value)
                    self.assertIs(project.call_args.kwargs["air_layout"], layer.layout)
                    self.assertEqual(project.call_args.kwargs["preview"], preview)
                    with layer.gate.register_forward_hook(lambda *args: None):
                        self.assertIsNone(run(layer, layer.hidden, batch))
                    route.assert_called_once()
                else:
                    self.assertIsNone(out)
                    route.assert_not_called()

    def test_multi_slot_singletons_and_causal_fallback(self):
        layer = Mock(
            llada3_br16=True,
            gate=torch.nn.Identity(),
            topk=torch.nn.Identity(),
            llada3_batch_moe="self-spec",
        )
        layer.gate.weight = torch.empty(0)
        layer.experts._dwdp_bound = False
        layer.experts.quant_method.w13_swiglu_interleaved = False
        for tp in (1, 2, 4):
            layer.tp_size = tp
            for bs, rows in ((1, 16), (2, 16), (8, 64), (8, 56)):
                for preview in (False, True):
                    batch = SimpleNamespace(batch_size=bs, is_llada3_preview=preview)
                    variant = (
                        "llada3_sample_preview" if preview else "llada3_sample_verify"
                    )
                    expected = (
                        tp == 4 if bs == 1 else rows == bs * 8 and (preview or tp == 4)
                    )
                    with (
                        self.subTest(tp=tp, bs=bs, rows=rows, preview=preview),
                        patch.object(
                            bailing,
                            "get_capture_attention_variant",
                            return_value=variant,
                        ),
                        patch.object(
                            router,
                            "air_route",
                            return_value=(layer.weights, layer.ids, layer.layout),
                        ) as route,
                        patch.object(verify, "short_verify_experts") as project,
                    ):
                        x = torch.empty(rows, 2560, device="meta")
                        run = bailing.BailingMoE._try_air_experts
                        layer.llada3_air_fused_draft = True
                        draft_only = run(layer, x, batch)
                        self.assertEqual(draft_only is not None, expected and preview)
                        route.reset_mock()
                        layer.llada3_air_fused_draft = False
                        bailing.BailingMoE._try_air_experts(layer, x, batch)
                        self.assertEqual(route.called, expected)
                        if expected:
                            self.assertEqual(route.call_args.kwargs["batched"], bs > 1)
                            self.assertEqual(
                                project.call_args.kwargs["align"] is not None, bs > 1
                            )

    def test_dual_stream_alias_requires_out_of_place_route(self):
        x = torch.ones((4, 16))
        for fast in (True, False):
            layer = Mock()
            layer._try_air_experts.return_value = layer.values if fast else None
            with (
                self.subTest(fast=fast),
                patch.object(torch.cuda, "current_stream") as current,
                patch.object(torch.cuda, "stream"),
            ):
                bailing.BailingMoE.forward_normal_dual_stream(layer, x, layer.batch)
                shared = layer._forward_shared_experts.call_args.args[0]
                self.assertEqual(shared.data_ptr() == x.data_ptr(), fast)
                self.assertEqual(layer._forward_router_experts.called, not fast)
                current.return_value.wait_stream.assert_called_once_with(
                    layer.alt_stream
                )
