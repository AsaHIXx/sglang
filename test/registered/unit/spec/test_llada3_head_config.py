# SPDX-License-Identifier: Apache-2.0
"""Exercise correction export selection and frozen table checks on CPU."""

import hashlib
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.speculative import llada3_head_config as heads
from sglang.srt.speculative.llada3_packed import PREFIX, packed_head, tensor_digest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class TestLLaDA3HeadConfig(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.proof = self.root / "llada3-export-proof.json"
        self.path = self.root / "weights.pt"
        self.hf = SimpleNamespace(
            vocab_size=157184,
            mask_token_id=156894,
            llada3_config={"mask_token_id": 156894},
        )
        self.embedding = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
        self.lm_head = self.embedding + 1
        exports = {
            _sha(model.encode()): heads._Export(
                model=model,
                embedding=_sha(self.embedding.view(torch.int16).numpy()),
                lm_head=_sha(self.lm_head.view(torch.int16).numpy()),
                fixed=_sha(f"{model}-fixed".encode()),
                tvce=_sha(f"{model}-tvce".encode()),
            )
            for model in ("tiny", "air")
        }
        self.enterContext(patch.dict(heads._EXPORTS, exports))
        self._select("tiny", "fixed")

    def _select(self, model, variant):
        self.hf.hidden_size = heads.WIDTHS[model]
        self.hf.llada3_config["valid_vocab_size"] = heads.VALID_END[model]
        self.proof.write_text(model)
        self.path.write_text(f"{model}-{variant}")

    def _resolve(self, tp=2, slots=None):
        return heads.resolve_head(
            self.root, os.path.relpath(self.path), self.hf, tp, slots
        )

    def test_pre_release_proof_name_and_precedence(self):
        previous = self.proof.with_name("lladahybrid-export-proof.json")
        self.proof.rename(previous)
        self.assertEqual(self._resolve().model, "tiny")
        self.proof.write_text("unknown")
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            self._resolve()

    def test_legacy_export_keeps_its_backbone_proof(self):
        from sglang.srt.configs.llada3 import resolve_llada3_config

        self.hf.archive_config = vars(self.hf).pop("llada3_config")
        self.hf.archive_config.update(
            block_size=32, prediction_alignment="same_position"
        )
        self.hf.kda_archive_bidirectional_preview = True
        self.hf.use_kda = True
        resolve_llada3_config(self.hf)
        self.proof.rename(self.root / "archive-export-proof.json")
        (self.root / "soldiff-export-proof.json").write_bytes(b"unrelated")
        self.assertEqual(self._resolve().model, "tiny")
        # Never bypass a failed canonical proof with a second file.
        self.proof.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "proof"):
            self._resolve()

    def test_tiny_fixed_preset(self):
        head = self._resolve()
        self.assertEqual(head.path, str(self.path.resolve()))
        self.assertEqual(head.sha256, _sha(b"tiny-fixed"))
        self.assertFalse(head.learned_power)
        self.assertFalse(head.batched)
        self.assertTrue(self._resolve(1, 2).batched)
        self.assertTrue(self._resolve(2, 32).batched)
        for tp, slots in ((4, 1), (2, 0), (2, 33)):
            with self.subTest(tp=tp, slots=slots), self.assertRaises(ValueError):
                self._resolve(tp, slots)

    def test_tiny_tvce_single_request(self):
        self._select("tiny", "tvce")
        self.assertTrue(self._resolve(2, 1).learned_power)
        for tp, slots in ((2, 2), (1, 1), (4, 1)):
            with self.subTest(tp=tp, slots=slots), self.assertRaises(ValueError):
                self._resolve(tp, slots)

    def test_air_presets_depend_on_export_not_shard_count(self):
        for variant in ("fixed", "tvce"):
            self._select("air", variant)
            for tp in (1, 2, 4, 8):
                for slots in (1, 2, 32):
                    with self.subTest(variant=variant, tp=tp, slots=slots):
                        head = self._resolve(tp, slots)
                        self.assertEqual(head.model, "air")
                        self.assertEqual(head.learned_power, variant == "tvce")
                        self.assertEqual(head.batched, slots > 1)
            for tp, slots in ((3, 1), (16, 1), (4, 0), (2, 33)):
                with self.subTest(tp=tp, slots=slots), self.assertRaises(ValueError):
                    self._resolve(tp, slots)

    def test_packed_air_binds_only_nested_proof(self):
        self._select("air", "tvce")
        hybrid = self.root / "hybrid"
        hybrid.mkdir()
        self.proof.rename(hybrid / self.proof.name)
        self.proof.write_text("tiny")
        with patch.object(heads, "is_llada3_air_vl", return_value=True):
            self.assertEqual(self._resolve(8, 3).model, "air")
            self.proof.write_text("air")
            (hybrid / self.proof.name).unlink()
            with self.assertRaisesRegex(ValueError, "proof"):
                self._resolve(8, 3)

    def test_unified_air_checks_metadata_and_each_indexed_tensor(self):
        self._select("air", "tvce")
        export = heads.lookup_export(self.root)
        self.proof.unlink()
        state = {"preview": torch.tensor([[2.0]]), "scale_weight": torch.tensor([5.0])}
        digest = tensor_digest(state)
        self.assertEqual(tensor_digest(dict(reversed(list(state.items())))), digest)
        spec = dict(variant="TVCE", tensor_sha256=digest)
        config = self.root / "config.json"

        def write_config():
            config.write_text(
                json.dumps(
                    {
                        "model_type": "bailing_moe_v3_vl",
                        "correction_head_config": spec,
                    }
                )
            )

        write_config()

        # The index, shard filenames and blobs have different names in an HF snapshot.
        self.path = self.root / heads.INDEX
        self.path.symlink_to("index-blob")
        weights = {}
        for i, (name, tensor) in enumerate(state.items()):
            key = PREFIX + name
            weights[key] = f"{i}.safetensors"
            aux = ("lm_head.weight", "model.visual.weight")[i]
            weights[aux] = weights[key]
            blob = self.root / f"blob-{i}"
            save_file({key: tensor, aux: tensor + 1}, blob)
            (self.root / weights[key]).symlink_to(blob.name)
        self.path.write_text(json.dumps({"weight_map": weights}))
        torch.testing.assert_close(packed_head(self.path), state)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self._resolve()
        # A new TVCE model declares the exact tables it expects in config.json.
        spec["tables_sha256"] = export.tables_sha256
        write_config()
        head = self._resolve()
        self.assertEqual(head.tables_sha256, export.tables_sha256)
        self.assertTrue(heads.is_air_tvce_head(head.path))
        wrong = {**export.tables_sha256, "lm_head.weight": "bad"}
        for tables in (None, {}, wrong):
            spec["tables_sha256"] = tables
            write_config()
            with self.assertRaisesRegex(ValueError, "tables_sha256"):
                self._resolve()
        del spec["tables_sha256"]
        write_config()
        export = replace(export, tensor_sha256=digest)
        with patch.dict(heads._EXPORTS, {_sha(b"air"): export}):
            head = self._resolve(4, 8)
            self.assertEqual(Path(head.path).name, heads.INDEX)
            self.assertTrue(head.learned_power)
            self.assertTrue(head.batched)
            self.assertTrue(heads.is_air_tvce_head(head.path))
            self.assertEqual(head.sha256, digest)
            # Stripping or editing training records must not affect the binding.
            directory = self.root / "provenance"
            directory.mkdir()
            (directory / self.proof.name).write_text("{}")
            self.assertEqual(self._resolve().sha256, digest)
            spec["tables_sha256"] = dict(export.tables_sha256)
            spec["tables_sha256"]["lm_head.weight"] = "0" * 64
            write_config()
            with self.assertRaisesRegex(ValueError, "checksum"):
                self._resolve()
            del spec["tables_sha256"]
            spec["tensor_sha256"] = "unregistered"
            write_config()
            with self.assertRaisesRegex(ValueError, "checksum"):
                self._resolve()
            spec["tensor_sha256"] = digest
            write_config()
            save_file({PREFIX + "preview": torch.zeros(1, 1)}, self.root / "blob-0")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self._resolve()
            # A registered external .pt can still override the embedded head.
            self.path = self.root / "weights.pt"
            self.assertEqual(self._resolve().sha256, export.tvce)

    def test_legacy_snapshot_uses_the_named_shard_and_nested_proof(self):
        self._select("air", "tvce")
        directory = self.root / "hybrid"
        directory.mkdir()
        (directory / "text-config.json").write_text("{}")
        self.proof.rename(directory / self.proof.name)
        state = {"preview": torch.tensor([3.0])}
        digest = tensor_digest(state)
        (self.root / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "bailing_moe_v3_vl",
                    "clover_correction_head": {
                        "variant": "TVCE",
                        "tensor_sha256": digest,
                    },
                }
            )
        )
        self.path = self.root / "mixed.safetensors"
        save_file(
            {
                PREFIX + "preview": state["preview"],
                "p_head.norm.weight": torch.zeros(2),
            },
            self.root / "blob",
        )
        self.path.symlink_to("blob")
        export = replace(heads.lookup_export(self.root), tensor_sha256=digest)
        with patch.dict(heads._EXPORTS, {_sha(b"air"): export}):
            head = self._resolve()
            self.assertEqual(Path(head.path).name, self.path.name)
            self.assertEqual(head.sha256, digest)
            self.assertTrue(heads.is_air_tvce_head(head.path))

    def test_rejects_unsafe_indexed_head_path(self):
        index = self.root / heads.INDEX
        for name in (
            "../outside.safetensors",
            "/tmp/outside.safetensors",
            "file.pt",
            None,
        ):
            with self.subTest(name=name):
                index.write_text(json.dumps({"weight_map": {PREFIX + "preview": name}}))
                with self.assertRaisesRegex(ValueError, "indexed TVCE"):
                    packed_head(index)

    def test_air_equal_merge_only_accepts_its_tvce_head(self):
        self._select("air", "tvce")
        proof = "355d27e472403e086ab5d3bc55414696f6fa65f3476382e241030a9026bcf817"
        head = "8afe6e9f0c2403e8ceea175b64e8eb025895d9f13b727874b188b81477239e68"
        self.assertIsNone(heads._EXPORTS[proof].fixed)
        with patch.object(heads, "_digest", side_effect=[proof, head]):
            selected = self._resolve(4, 1)
            self.assertEqual(selected.model, "air")
            self.assertTrue(selected.learned_power)
        for variant in ("fixed", "tvce"):
            with (
                self.subTest(variant=variant),
                patch.object(
                    heads,
                    "_digest",
                    side_effect=[proof, _sha(f"air-{variant}".encode())],
                ),
                self.assertRaisesRegex(ValueError, "checksum"),
            ):
                self._resolve(4, 1)

    def test_head_and_proof_must_match(self):
        self.path.write_bytes(b"air-fixed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self._resolve()
        self.proof.write_bytes(b"unknown")
        with self.assertRaisesRegex(ValueError, "proof"):
            self._resolve()
        self.proof.unlink()
        with self.assertRaisesRegex(ValueError, "proof"):
            self._resolve()

    def test_hf_config_must_match_proof(self):
        for field in ("hidden_size", "vocab_size", "mask_token_id"):
            with self.subTest(field=field), patch.object(self.hf, field, 1):
                with self.assertRaisesRegex(ValueError, "HF config"):
                    self._resolve()
        self.hf.llada3_config["valid_vocab_size"] -= 1
        with self.assertRaisesRegex(ValueError, "HF config"):
            self._resolve()

    def test_both_shards_are_verified(self):
        head = self._resolve()
        tables = {
            "model.word_embeddings.weight": self.embedding,
            "lm_head.weight": self.lm_head,
        }
        weight_map = {key: f"{i}.safetensors" for i, key in enumerate(tables)}
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        for name, table in tables.items():
            save_file({name: table}, self.root / weight_map[name])
        with patch.object(heads, "VOCAB_SIZE", 4), patch.dict(heads.WIDTHS, tiny=2):
            heads.validate_tables(self.root, head)
            for name, table in tables.items():
                path = self.root / weight_map[name]
                for error, bad in (
                    ("shape", table.reshape(2, 4)),
                    ("BF16", table.float()),
                    ("checksum", table + 1),
                ):
                    with self.subTest(name=name, error=error):
                        save_file({name: bad}, path)
                        with self.assertRaisesRegex(ValueError, error):
                            heads.validate_tables(self.root, head)
                save_file({name: table}, path)


if __name__ == "__main__":
    unittest.main()
