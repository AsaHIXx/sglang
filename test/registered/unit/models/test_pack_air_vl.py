# SPDX-License-Identifier: Apache-2.0
"""Pack mixed safetensors shards without publishing a partial or unverified model."""

import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.speculative import llada3_head_config as registry
from sglang.srt.speculative.llada3_packed import packed_head, tensor_digest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestPackAirVL(CustomTestCase):
    def setUp(self):
        super().setUp()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.source = src = Path(tmp) / "src"
        self.output = src.with_name("out")
        hybrid = src / "hybrid"
        hybrid.mkdir(parents=True)
        script = Path(__file__).resolve().parents[4] / "examples/llada3/pack_air_vl.py"
        module = runpy.run_path(str(script))
        self.pack = module["pack"]
        write, sha = module["write_json"], module["sha256"]

        text = {
            "model_type": "bailing_hybrid",
            "architectures": ["BailingMoeV3ForCausalLM"],
            "ling3_mla_rope_semantics": {"runtime_layout": "half_split"},
            "soldiff_config": {
                "format": "ling3-soldiff-sglang-v1",
                "prior": {"architecture": "OrderPrior"},
            },
            "archive_config": {
                "block_size": 32,
                "mask_token_id": 156894,
                "valid_vocab_size": 157179,
                "prediction_alignment": "same_position",
            },
            "kda_archive_bidirectional_preview": True,
        }
        write(
            src / "config.json",
            dict(
                model_type="bailing_moe_v3_vl",
                text_config=text,
                auto_map={"AutoConfig": "source.SourceConfig"},
            ),
        )
        write(hybrid / "text-config.json", text)
        write(src / "soldiff_prior.json", {})
        self.key = "model.layers.1.norm.weight"
        self.tensor = torch.ones(2, dtype=torch.bfloat16)
        save_file({self.key: self.tensor}, src / "text.safetensors")
        checksums = {
            self.key: dict(
                shape=[2],
                dtype="torch.bfloat16",
                sha256=hashlib.sha256(
                    self.tensor.view(torch.uint8).numpy()
                ).hexdigest(),
            )
        }
        write(hybrid / "llada3-export-proof.json", dict(tensor_checksums=checksums))
        prior = {
            f"p_head.{k}.weight": torch.ones(2) for k in ("norm", "gate_up", "score")
        }
        vision = {
            "model.visual.weight": torch.ones(2),
            "linear_proj.weight": torch.ones(2),
        }
        save_file(prior, src / "prior.safetensors")
        save_file(vision, src / "vision.safetensors")
        text_map = {
            self.key: "text.safetensors",
            **dict.fromkeys(prior, "prior.safetensors"),
        }
        write(hybrid / "text-index.json", dict(weight_map=text_map))
        full = {**text_map, **dict.fromkeys(vision, "vision.safetensors")}
        write(src / module["INDEX"], dict(weight_map=full))
        proof = dict(
            prior_weights="prior.safetensors",
            prior_weights_sha256=sha(src / "prior.safetensors"),
            model_index_sha256=sha(hybrid / "text-index.json"),
            model_config_sha256=sha(hybrid / "text-config.json"),
            prior_manifest_sha256=sha(src / "soldiff_prior.json"),
            backbone_proof_sha256=sha(hybrid / "llada3-export-proof.json"),
        )
        write(hybrid / "soldiff-export-proof.json", proof)
        self.head = src / "head.pt"
        self.state = {
            "preview": torch.ones(3),
            "scale": torch.arange(2, dtype=torch.float32),
        }
        torch.save(self.state, self.head)
        registered = registry._Export(
            model="air",
            embedding="a" * 64,
            lm_head="b" * 64,
            tvce=sha(self.head),
            tensor_sha256=tensor_digest(self.state),
        )
        self.enterContext(
            patch.dict(registry._EXPORTS, {proof["backbone_proof_sha256"]: registered})
        )

    def test_unified_index_round_trips_mixed_and_split_weights(self):
        self.pack(self.source, self.head, self.output, workers=2, max_shard_size=16)
        index = self.output / "model.safetensors.index.json"
        contents = json.loads(index.read_bytes())
        weights = contents["weight_map"]
        self.assertNotEqual(
            weights["correction_head.preview"], weights["correction_head.scale"]
        )
        self.assertEqual(
            weights["correction_head.scale"], weights["linear_proj.weight"]
        )
        torch.testing.assert_close(packed_head(index), self.state, rtol=0, atol=0)
        config = json.loads((self.output / "config.json").read_bytes())
        text = config["text_config"]
        self.assertNotIn("auto_map", config)
        self.assertEqual(config["model_type"], "llada3_moe_vl")
        self.assertEqual(config["architectures"], ["LLaDA3MoeVLModelLM"])
        self.assertEqual(text["model_type"], "llada3_moe")
        self.assertEqual(text["architectures"], ["LLaDA3MoeModelLM"])
        self.assertNotIn("ling3_mla_rope_semantics", text)
        self.assertEqual(
            text["llada3_mla_rope_semantics"], {"runtime_layout": "half_split"}
        )
        self.assertEqual(config["soldiff_config"]["format"], "llada3-soldiff-sglang-v1")
        self.assertNotIn("soldiff_config", text)
        self.assertNotIn("archive_config", text)
        self.assertNotIn("kda_archive_bidirectional_preview", text)
        self.assertEqual(text["llada3_config"]["block_size"], 32)
        self.assertTrue(text["kda_llada3_bidirectional_preview"])
        self.assertEqual(
            config["soldiff_config"]["prior"]["architecture"], "OrderPrior"
        )
        self.assertEqual(
            list((self.output / "provenance").iterdir()),
            [self.output / "provenance/repack.json"],
        )
        with patch.dict(registry._EXPORTS, clear=True):
            self.assertEqual(
                registry.lookup_export(self.output).tensor_sha256,
                config["correction_head_config"]["tensor_sha256"],
            )
        self.assertEqual(contents["metadata"]["total_size"], 64)

    def test_reject_unregistered_head_before_publishing(self):
        torch.save({"wrong": torch.ones(3)}, self.head)
        with self.assertRaisesRegex(ValueError, "Unregistered Air TVCE"):
            self.pack(self.source, self.head, self.output, workers=1)
        self.assertFalse(self.output.exists())

    def test_reject_changed_backbone(self):
        for weight in (
            torch.zeros_like(self.tensor),
            self.tensor.view(1, 2),
            self.tensor.float(),
        ):
            with self.subTest(shape=weight.shape, dtype=weight.dtype):
                save_file({self.key: weight}, self.source / "text.safetensors")
                with self.assertRaisesRegex(ValueError, self.key):
                    self.pack(self.source, self.head, self.output, workers=1)
                self.assertFalse(self.output.exists())

    def test_reject_unregistered_tensor_name(self):
        index = self.source / "hybrid/text-index.json"
        weights = json.loads(index.read_bytes())["weight_map"]
        weights["extra.weight"] = "text.safetensors"
        index.write_text(json.dumps({"weight_map": weights}))
        proof = self.source / "hybrid/soldiff-export-proof.json"
        updated = json.loads(proof.read_bytes())
        updated["model_index_sha256"] = hashlib.sha256(index.read_bytes()).hexdigest()
        proof.write_text(json.dumps(updated))
        full = self.source / "model.safetensors.index.json"
        config = json.loads(full.read_bytes())
        config["weight_map"].update(weights)
        full.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "tensor names"):
            self.pack(self.source, self.head, self.output, workers=1)

    def test_failed_write_cleans_staging_and_allows_retry(self):
        def interrupted(tensors, path, metadata):
            self.assertFalse(self.output.exists())
            save_file(tensors, path, metadata)
            if self.key in tensors:
                self.assertGreater(len(list(path.parent.glob("*.safetensors"))), 1)
                raise OSError("write interrupted")

        with patch.dict(self.pack.__globals__, save_file=interrupted):
            with self.assertRaisesRegex(OSError, "write interrupted"):
                self.pack(
                    self.source, self.head, self.output, workers=1, max_shard_size=8
                )
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])
        self.pack(self.source, self.head, self.output, workers=2, max_shard_size=8)
        self.assertTrue((self.output / "provenance/repack.json").is_file())

    def test_existing_destination_untouched(self):
        self.output.mkdir()
        marker = self.output / "marker"
        marker.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self.pack(self.source, self.head, self.output, workers=1)
        self.assertEqual(list(self.output.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
