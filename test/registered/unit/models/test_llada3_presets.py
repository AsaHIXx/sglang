# SPDX-License-Identifier: Apache-2.0
"""Launch-time selection of text and correction weights for LLaDA3."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.speculative_hook import handle_llada3_fast
from sglang.srt.configs.llada3_vl import INDEX, configure_llada3_vl
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_config
from sglang.srt.parser.template_detection import resolve_auto_parsers
from sglang.srt.server_args import ServerArgs, prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLLaDA3Presets(CustomTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def parse(self, *flags):
        return prepare_server_args(["--model-path", str(self.root), *flags])

    def launch(self, *flags):
        args = self.parse(*flags)
        handle_llada3_fast(args)
        configure_llada3_vl(args)
        return resolving_view(args)

    def unified(self):
        (self.root / "preprocessor_config.json").write_text("{}")
        cfg = {
            "model_type": "llada3_moe_vl",
            "architectures": ["LLaDA3MoeVLModelLM"],
            "auto_map": {"AutoConfig": "configuration_llada3_moe_vl.LLaDA3MoeVLConfig"},
            "correction_head_config": {"variant": "TVCE", "tensor_sha256": "1" * 64},
            "soldiff_config": {
                "format": "llada3-soldiff-sglang-v1",
                "prior": {"architecture": "OrderPrior"},
            },
            "text_config": {
                "architectures": ["LLaDA3MoeModelLM"],
                "model_type": "llada3_moe",
                "max_position_embeddings": 262144,
                "llada3_mla_rope_semantics": {"runtime_layout": "half_split"},
                "mrope_section": [8, 12, 12],
            },
        }
        (self.root / "config.json").write_text(json.dumps(cfg))
        weights = {}
        for file, names in (
            ("text", ["lm_head.weight"]),
            (
                "mixed",
                [
                    "model.visual.w",
                    "correction_head.a",
                    "model.norm.weight",
                    "p_head.gate_up.weight",
                    "p_head.score.weight",
                    "p_head.norm.weight",
                ],
            ),
            ("suffix", ["linear_proj.w", "correction_head.b"]),
        ):
            shard = file + ".safetensors"
            save_file({key: torch.ones(1) for key in names}, self.root / shard)
            weights.update(dict.fromkeys(names, shard))
        (self.root / INDEX).write_text(json.dumps({"weight_map": weights}))

    def test_auto_resolves_the_existing_algorithm(self):
        self.assertIsNone(self.parse().llada3_fast)
        for flags, mode in (
            ([], "ar"),
            (["--dllm-algorithm", "LLaDA3LowConfidence"], "bd"),
            (["--speculative-algorithm", "LLADA3"], "self-spec"),
        ):
            for value in ([], ["auto"]):
                with self.subTest(flags=flags, value=value):
                    self.assertEqual(
                        self.launch("--llada3-fast", *value, *flags).llada3_fast,
                        mode,
                    )
        for flags in (
            ["auto", "--speculative-algorithm", "EAGLE"],
            ["bd", "--speculative-algorithm", "LLADA3"],
            [
                "auto",
                "--speculative-algorithm",
                "LLADA3",
                "--dllm-algorithm",
                "LLaDA3LowConfidence",
            ],
        ):
            with (
                self.subTest(flags=flags),
                self.assertRaisesRegex(ValueError, "matching algorithm"),
            ):
                self.launch("--llada3-fast", *flags)

    def test_release_flags_in_server_help(self):
        parser = argparse.ArgumentParser(prog="sglang serve")
        ServerArgs.add_cli_args(parser)
        help_text = parser.format_help()
        for option in (
            "--llada3-fast",
            "--llada3-correction-head",
            "--disable-llada3-vision",
            "--no-llada3-adaptive-verify",
        ):
            self.assertIn(option, help_text)

    def test_release_flags_in_yaml_and_cli(self):
        self.unified()
        cfg = self.root / "config.yaml"
        cfg.write_text(
            "llada3-fast: self-spec\n"
            "llada3-adaptive-verify: true\n"
            "llada3-draft-expert-capacity: 16\n"
        )
        args = self.launch("--config", str(cfg), "--no-llada3-adaptive-verify")
        self.assertEqual(args.speculative_algorithm, "LLADA3")
        self.assertFalse(args.llada3_adaptive_verify)
        self.assertEqual(args.llada3_draft_expert_capacity, 16)
        self.assertEqual(args.llada3_correction_head, str(self.root / INDEX))

    def test_unified_cli_defaults_and_explicit_overrides(self):
        self.unified()
        args = self.parse()
        self.assertEqual((args.tp_size, args.max_running_requests), (4, 1))
        self.assertEqual(args.mem_fraction_static, 0.65)
        self.assertEqual(args.context_length, 73728)
        self.assertEqual(args.max_total_tokens, 77824)
        self.assertEqual(args.cuda_graph_max_bs_decode, 1)
        self.assertEqual(args.reasoning_parser, "ling3")
        self.assertEqual(args.flashinfer_allreduce_fusion_backend, "auto")
        self.assertTrue(args.enable_dllm_tpf)
        for tp in (1, 2, 4, 8):
            with self.subTest(tp=tp):
                args = self.parse("--tp-size", str(tp), "--context-length", "8192")
                self.assertEqual(args.tp_size, tp)
                self.assertEqual(args.mem_fraction_static, 0.65 if tp == 4 else None)
                self.assertEqual(args.max_total_tokens, 12288)
        args = self.parse("--disable-llada3-vision", "--max-running-requests", "8")
        self.assertEqual(args.tp_size, 4)
        self.assertIsNone(args.mem_fraction_static)
        self.assertIsNone(args.max_total_tokens)
        self.assertFalse(args.enable_dllm_tpf)
        self.assertIsNone(args.cuda_graph_max_bs_decode)
        cfg = self.root / "config.yaml"
        cfg.write_text(
            "tp-size: 1\nenable-dllm-tpf: false\nmem-fraction-static: 0.91\n"
        )
        args = self.parse("--config", str(cfg))
        self.assertEqual((args.tp_size, args.mem_fraction_static), (1, 0.91))
        self.assertFalse(args.enable_dllm_tpf)
        args = self.parse(
            "--enable-dllm-tpf", "--config", str(cfg), "--tensor-parallel-size", "2"
        )
        self.assertTrue(args.enable_dllm_tpf)
        self.assertEqual(args.tp_size, 2)
        args = self.parse(
            "--no-enable-dllm-tpf", "--enforce-disable-flashinfer-allreduce-fusion"
        )
        self.assertFalse(args.enable_dllm_tpf)
        self.assertIsNone(args.flashinfer_allreduce_fusion_backend)
        self.assertIsNone(self.parse("--speculative-algorithm", "EAGLE").llada3_fast)

    def test_embedded_head_and_mixed_language_view(self):
        self.unified()
        original = (self.root / "config.json").read_bytes()
        cfg = self.launch()
        self.assertEqual(cfg.llada3_fast, "self-spec")
        self.assertEqual(cfg.llada3_vision_path, str(self.root))
        self.assertEqual(cfg.llada3_correction_head, str(self.root / INDEX))
        view = cfg._llada3_checkpoint
        self.assertEqual(view.whole, {"text.safetensors"})
        self.assertEqual(set(view.partial), {"mixed.safetensors"})
        self.assertEqual(
            set(view.partial["mixed.safetensors"]),
            {
                "model.norm.weight",
                "p_head.gate_up.weight",
                "p_head.norm.weight",
                "p_head.score.weight",
            },
        )
        self.assertNotIn("mrope_section", view.text_config)
        self.assertEqual(view.text_config["model_type"], "bailing_hybrid")
        self.assertEqual(view.text_config["architectures"], ["BailingMoeV3ForCausalLM"])
        self.assertEqual(
            view.text_config["llada3_mla_rope_semantics"]["runtime_layout"],
            "half_split",
        )
        self.assertEqual(
            view.text_config["soldiff_config"]["format"], "llada3-soldiff-sglang-v1"
        )
        self.assertEqual((self.root / "config.json").read_bytes(), original)
        cfg = self.launch(
            "--llada3-fast",
            "--speculative-algorithm",
            "LLADA3",
            "--disable-llada3-vision",
        )
        self.assertIsNone(cfg.llada3_vision_path)
        self.assertEqual(cfg.llada3_correction_head, str(self.root / INDEX))
        for flags in (
            ["--llada3-fast"],
            ["--llada3-fast", "auto"],
            ["--llada3-fast", "ar"],
            ["--llada3-fast", "bd"],
            ["--disable-llada3-correction-head"],
        ):
            with self.subTest(flags=flags):
                self.assertIsNone(self.launch(*flags).llada3_correction_head)
        external = ["--llada3-correction-head", "head.pt"]
        self.assertEqual(self.launch(*external).llada3_correction_head, "head.pt")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.launch(*external, "--disable-llada3-correction-head")

    def test_public_config_and_parser_detection_without_remote_code(self):
        self.unified()
        public = get_config(str(self.root), trust_remote_code=False)
        self.assertEqual(public.model_type, "llada3_moe_vl")
        self.assertEqual(public.architectures, ["LLaDA3MoeVLModelLM"])
        self.assertEqual(public.text_config.model_type, "llada3_moe")
        self.assertEqual(public.text_config.architectures, ["LLaDA3MoeModelLM"])
        args = self.parse("--reasoning-parser", "auto", "--tool-call-parser", "auto")
        with patch("sglang.srt.hf_transformers.get_tokenizer", return_value=None):
            resolve_auto_parsers(args)
        cfg = resolving_view(args)
        self.assertEqual(
            (cfg.reasoning_parser, cfg.tool_call_parser), ("ling3", "ling3")
        )

    def test_text_view_applies_only_to_the_main_model(self):
        self.unified()
        args = self.parse()
        handle_llada3_fast(args)
        configure_llada3_vl(args)
        with patch.object(ModelConfig, "__init__", return_value=None) as init:
            ModelConfig.from_server_args(args)
            kwargs = init.call_args.kwargs
            self.assertIn("soldiff_config", kwargs["llada3_text_config"])
            self.assertNotIn("mrope_section", kwargs["llada3_text_config"])
            self.assertEqual(kwargs["safetensors_shards"], {"text.safetensors"})
            self.assertEqual(
                set(kwargs["safetensors_partial_shards"]), {"mixed.safetensors"}
            )
            ModelConfig.from_server_args(args, model_path="draft", is_draft_model=True)
            self.assertNotIn("llada3_text_config", init.call_args.kwargs)
            self.assertNotIn("safetensors_shards", init.call_args.kwargs)
            self.assertNotIn("safetensors_partial_shards", init.call_args.kwargs)

    def test_other_vl_models_do_not_get_air_defaults(self):
        self.unified()
        path = self.root / "config.json"
        cfg = json.loads(path.read_bytes())
        cfg["model_type"] = "bailing_moe_v3_vl"
        cfg["architectures"] = ["BailingMoeV3VLForConditionalGeneration"]
        path.write_text(json.dumps(cfg))
        args = self.parse()
        self.assertIsNone(args.llada3_fast)
        self.assertEqual(args.tp_size, 1)

    def test_reject_inconsistent_release_metadata(self):
        self.unified()
        path = self.root / "config.json"
        original = path.read_bytes()
        for section, key, value in (
            (None, "architectures", ["OtherVLModel"]),
            ("text_config", "model_type", "bailing_hybrid"),
            ("text_config", "architectures", ["OtherModel"]),
            ("soldiff_config", "format", "unknown"),
        ):
            with self.subTest(section=section, key=key):
                cfg = json.loads(original)
                target = cfg[section] if section else cfg
                target[key] = value
                path.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError, "LLaDA3|SolDiff"):
                    self.launch("--llada3-fast", "ar")

    def test_bad_manifest_fails_before_loading_weights(self):
        self.unified()
        with patch(
            "safetensors.safe_open", side_effect=AssertionError("opened a shard")
        ):
            with self.assertRaisesRegex(ValueError, "mmap"):
                self.launch("--weight-loader-disable-mmap")
        path = self.root / INDEX
        weights = json.loads(path.read_bytes())
        del weights["weight_map"]["correction_head.a"]
        path.write_text(json.dumps(weights))
        with self.assertRaisesRegex(ValueError, "weight map"):
            self.launch()
        config = self.root / "config.json"
        raw = json.loads(config.read_bytes())
        raw["text_config"]["soldiff_config"] = {}
        config.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "single root"):
            self.launch()


if __name__ == "__main__":
    unittest.main()
