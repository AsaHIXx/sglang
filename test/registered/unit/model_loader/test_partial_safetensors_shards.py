# SPDX-License-Identifier: Apache-2.0
"""Whole and mixed safetensors shards must preserve the same weight selection
on startup, disk reload and rollback, without consuming other components.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_loader import loader
from sglang.srt.runtime_context import (
    ParallelContext,
    RuntimeContext,
    get_context,
    get_model,
    use_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPartialSafetensorsShards(CustomTestCase):
    prior = ("p_head.norm.weight", "p_head.gate_up.weight", "p_head.score.weight")

    def _checkpoint(self, name, value):
        root = self.root / name
        root.mkdir()
        shards = {
            "text.safetensors": ("lm_head.weight",),
            "mixed1.safetensors": self.prior[:2] + ("model.visual.weight",),
            "mixed2.safetensors": self.prior[2:] + ("correction_head.preview",),
            "vision.safetensors": ("linear_proj.weight",),
        }
        index = {}
        for shard, keys in shards.items():
            save_file({key: torch.tensor([value]) for key in keys}, root / shard)
            index.update(dict.fromkeys(keys, shard))
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        return str(root)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self._checkpoint("original", 1)
        self.config = SimpleNamespace(
            model_path=self.original,
            dtype=torch.float32,
            revision=None,
            quantization=None,
            hf_config=SimpleNamespace(architectures=["ExampleForCausalLM"]),
            safetensors_shards=frozenset({"text.safetensors"}),
            safetensors_partial_shards={
                "mixed1.safetensors": self.prior[:2],
                "mixed2.safetensors": self.prior[2:],
            },
        )
        self.model = torch.nn.Identity()
        self.loads = []

        def load(weights):
            self.loads.append({k: v.item() for k, v in weights})

        self.model.load_weights = load
        enter_scope(self, use_context(RuntimeContext(ParallelContext())))
        override = get_context().override_server_args(
            model_path=self.original, weight_loader_prefetch_checkpoints=False
        )
        override.install()
        self.addCleanup(override.restore)
        enter_scope(self, patch.object(loader, "is_cuda_alike", return_value=False))
        enter_scope(
            self,
            patch.object(weight_updater, "get_available_gpu_memory", return_value=1.0),
        )
        self.loader = loader.DefaultModelLoader(LoadConfig())
        self.updater = weight_updater.WeightUpdater(
            tp_rank=0,
            gpu_id=0,
            device="cpu",
            model_config=self.config,
            custom_weight_loaders={},
            get_model=lambda: self.model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: self.fail("Unexpected graph recapture"),
            get_model_runner=lambda: self.loader,
        )

    def _update(self, path):
        return self.updater.update_weights_from_disk(path, "auto")

    def test_startup_and_reload_only_select_language_weights(self):
        other = self._checkpoint("other", 2)
        self.model.load_weights(self.loader._get_all_weights(self.config, self.model))
        resolved = self.loader.resolve_model_weights(self.config, self.model)
        # Prefetch whole language shards only, even when another shard
        # contains a language tensor alongside a large unused component.
        self.assertEqual(
            resolved[0].weight_files, (str(Path(self.original) / "text.safetensors"),)
        )
        self.loader.commit_model_weights(
            model=self.model,
            model_config=self.config,
            resolved_sources=resolved,
            target_device=torch.device("cpu"),
            startup_prefetch_active=False,
        )
        for path in (self.original, other):
            success, message = self._update(path)
            self.assertTrue(success, message)
        expected = ("lm_head.weight", *self.prior)
        self.assertEqual(self.loads, [dict.fromkeys(expected, n) for n in (1, 1, 1, 2)])
        self.assertEqual(self.config.model_path, other)
        _, files = loader.loaded_checkpoint_files(other, None)
        self.assertEqual(
            {Path(f).name for f in files},
            {"text.safetensors", "mixed1.safetensors", "mixed2.safetensors"},
        )

    def test_failed_reload_rereads_original_selection(self):
        load = self.model.load_weights

        def fail_once(weights):
            load(weights)
            if len(self.loads) == 1:
                raise ValueError("injected load failure")

        self.model.load_weights = fail_once
        success, message = self._update(self._checkpoint("other", 2))
        self.assertFalse(success)
        self.assertIn("injected load failure", message)
        self.assertEqual(
            self.loads,
            [dict.fromkeys(("lm_head.weight", *self.prior), n) for n in (2, 1)],
        )
        self.assertEqual(self.config.model_path, self.original)
        self.assertIsNone(self.model._weights_invalid_error)

    def test_reject_changed_layout_before_update(self):
        other = self._checkpoint("other", 2)
        index = Path(other) / "model.safetensors.index.json"
        state = json.loads(index.read_bytes())
        state["weight_map"]["p_head.norm.weight"] = "mixed2.safetensors"
        index.write_text(json.dumps(state))
        success, message = self._update(other)
        self.assertFalse(success)
        self.assertIn("different weight map", message)
        self.assertEqual(self.loads, [])
        self.assertEqual(self.config.model_path, self.original)

    def test_reject_missing_mixed_shard_before_update(self):
        other = self._checkpoint("other", 2)
        (Path(other) / "mixed2.safetensors").unlink()
        success, message = self._update(other)
        self.assertFalse(success)
        self.assertIn("mixed2.safetensors", message)
        self.assertEqual(self.loads, [])
        self.assertEqual(self.config.model_path, self.original)

    def test_disk_filter_intersects_the_selected_mixed_keys(self):
        requested = {"p_head.score.weight", "correction_head.preview"}
        success, message = self.updater.update_weights_from_disk(
            self._checkpoint("other", 2),
            "auto",
            weight_name_filter=lambda name: name in requested,
        )
        self.assertTrue(success, message)
        self.assertEqual(self.loads, [{"p_head.score.weight": 2}])

    def test_mixed_only_has_no_full_shard_to_prefetch_or_bulk_load(self):
        self.config.safetensors_shards = frozenset()
        for fmt in ("auto", "safetensors", "instanttensor", "fastsafetensors"):
            with self.subTest(load_format=fmt):
                reader = loader.DefaultModelLoader(LoadConfig(load_format=fmt))
                (resolved,) = reader.resolve_model_weights(self.config, self.model)
                self.assertEqual(resolved.weight_files, ())
                weights = dict(
                    reader._get_weights_iterator(
                        resolved.source, resolved_source=resolved
                    )
                )
                self.assertEqual(set(weights), set(self.prior))
                self.assertEqual(weights["p_head.score.weight"].item(), 1)

    def test_named_tensors_only_in_secondary_source(self):
        self.model.secondary_weights = (
            loader.DefaultModelLoader.Source(
                self.original,
                revision=None,
                prefix="secondary.",
                safetensors_partial_shards={"mixed1.safetensors": self.prior[:1]},
            ),
        )
        weights = dict(self.loader._get_all_weights(self.config, self.model))
        self.assertEqual(
            set(weights),
            {"lm_head.weight", *self.prior, "secondary.p_head.norm.weight"},
        )

    def test_require_mmap_before_loading(self):
        with get_model().override(weight_loader_disable_mmap=True):
            success, message = self._update(self.original)
        self.assertFalse(success)
        self.assertIn("require mmap", message)
        self.assertEqual(self.loads, [])

    def test_reject_incomplete_or_overlapping_selection(self):
        for extra in ("absent.safetensors", "mixed1.safetensors"):
            with self.subTest(extra=extra):
                self.config.safetensors_shards = frozenset({"text.safetensors", extra})
                success, message = self._update(self.original)
                self.assertFalse(success)
                self.assertIn("Incomplete safetensors shard selection", message)
                self.assertEqual(self.loads, [])


if __name__ == "__main__":
    unittest.main()
