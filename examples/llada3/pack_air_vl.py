# SPDX-License-Identifier: Apache-2.0
"""Repack a registered LLaDA3 Air VL export and its TVCE head on CPU."""

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.configs.llada3 import legacy_export_namespace
from sglang.srt.configs.llada3_vl import (
    INDEX,
    SOLDIFF_FORMAT,
    TEXT_ARCH,
    TEXT_MODEL_TYPE,
    VISION,
    VL_ARCH,
    VL_MODEL_TYPE,
)
from sglang.srt.speculative.llada3_head_config import export_proof, lookup_export
from sglang.srt.speculative.llada3_packed import PREFIX, tensor_digest

TEXT_CONFIG = "hybrid/text-config.json"
TEXT_INDEX = "hybrid/text-index.json"
AUX = (*VISION, "p_head.")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def plan(root, weights, head, limit):
    """Use a single size budget for all weights, including the visual modules."""
    if limit <= 0:
        raise ValueError("Expected a positive shard size")
    if not all(any(k.startswith(p) for k in weights) for p in AUX):
        raise ValueError("Missing vision, projection or SOLDIFF weights")
    files = defaultdict(list)
    for name, filename in weights.items():
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid shard name: {filename}")
        files[filename].append(name)
    sizes = {PREFIX + name: t.nbytes for name, t in head.items()}
    for filename, keys in files.items():
        with safe_open(root / filename, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(keys):
                raise ValueError(f"Source index disagrees with {filename}")
            for key in keys:
                # Read only the header when planning. Accessing tensor data here
                # would fault the whole checkpoint in twice on network storage.
                view = f.get_slice(key)
                itemsize = {"BF16": 2, "F32": 4}.get(view.get_dtype())
                if not itemsize:
                    raise ValueError(f"Expected a BF16/FP32 source tensor: {key}")
                sizes[key] = math.prod(view.get_shape()) * itemsize

    def order(name):
        # Like the Air release, place non-layer modules first and group
        # transformer blocks in numeric order. Never split one tensor.
        layer = re.match(r"model[.]layers[.](\d+)[.]", name)
        return (int(layer[1]) if layer else -1, name)

    groups = []
    used = 0
    for name in sorted(sizes, key=order):
        if not groups or used + sizes[name] > limit:
            groups.append(defaultdict(list))
            used = 0
        groups[-1][weights.get(name)].append(name)
        used += sizes[name]
    return groups


def verify_source(source, weights, config, proof, backbone_proof):
    prior = proof["prior_weights"]
    if (
        not isinstance(prior, str)
        or Path(prior).name != prior
        or not prior.endswith(".safetensors")
        or {v for k, v in weights.items() if k.startswith("p_head.")} != {prior}
    ):
        raise ValueError("Source SOLDIFF prior shard mismatch")
    expected = {
        TEXT_CONFIG: "model_config_sha256",
        TEXT_INDEX: "model_index_sha256",
        backbone_proof.relative_to(source): "backbone_proof_sha256",
        "soldiff_prior.json": "prior_manifest_sha256",
        prior: "prior_weights_sha256",
    }
    for name, key in expected.items():
        if sha256(source / name) != proof[key]:
            raise ValueError(f"Source proof mismatch for {name}")
    text = json.loads((source / TEXT_CONFIG).read_bytes())
    embedded = dict(config["text_config"])
    embedded.pop("mrope_section", None)
    if embedded != text or "soldiff_config" not in embedded:
        raise ValueError("Source text_config disagrees with the registered text config")
    text_index = json.loads((source / TEXT_INDEX).read_bytes())["weight_map"]
    if {k: v for k, v in weights.items() if not k.startswith(VISION)} != text_index:
        raise ValueError("Source text and VL indexes disagree")
    backbone = json.loads(backbone_proof.read_bytes())
    checksums = backbone.get("tensor_checksums")
    expected_keys = {k for k in text_index if not k.startswith("p_head.")}
    if not isinstance(checksums, dict) or checksums.keys() != expected_keys:
        raise ValueError("Source backbone tensor names disagree with export proof")
    return checksums


def verify_tensor(name, tensor, expected):
    if (
        not isinstance(expected, dict)
        or expected.get("dtype") != str(tensor.dtype)
        or expected.get("shape") != list(tensor.shape)
        or expected.get("sha256")
        != hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy()).hexdigest()
    ):
        raise ValueError(f"Source backbone tensor disagrees with export proof: {name}")


def pack(source, head, output, workers, max_shard_size=10 << 30):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    # Keep the destination invisible until all workers and verification finish.
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        staged = Path(tmp) / "model"
        summary = _pack(source, head, staged, workers, max_shard_size)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    print(summary)


def _pack(source, head, output, workers, max_shard_size):
    config = json.loads((source / "config.json").read_bytes())
    if (
        config.get("model_type") != "bailing_moe_v3_vl"
        or not (source / TEXT_CONFIG).is_file()
    ):
        raise ValueError("Expected a complete local LLaDA3 Air VL export")
    source_text = SimpleNamespace(**config["text_config"])
    info = lookup_export(source / "hybrid", source_text)
    if info.model != "air" or not info.tensor_sha256 or sha256(head) != info.tvce:
        raise ValueError("Unregistered Air TVCE checkpoint")
    state = torch.load(head, map_location="cpu", weights_only=True)
    digest = tensor_digest(state)
    if digest != info.tensor_sha256:
        raise ValueError("TVCE tensor digest mismatch")
    weights = json.loads((source / INDEX).read_bytes())["weight_map"]
    if any(k.startswith(PREFIX) for k in weights):
        raise ValueError("Input already contains a correction head")
    proof = json.loads((source / "hybrid/soldiff-export-proof.json").read_bytes())
    backbone_proof = export_proof(source / "hybrid", source_text)
    checksums = verify_source(source, weights, config, proof, backbone_proof)
    # Verify the original export before normalizing the published config.
    text = config["text_config"]
    # The split export's custom model classes implement the source architecture.
    # The converted directory uses SGLang's native LLaDA3 config registration.
    config.pop("auto_map", None)
    config.update(model_type=VL_MODEL_TYPE, architectures=[VL_ARCH])
    text.update(model_type=TEXT_MODEL_TYPE, architectures=[TEXT_ARCH])
    if "ling3_mla_rope_semantics" in text:
        text["llada3_mla_rope_semantics"] = text.pop("ling3_mla_rope_semantics")
    config["soldiff_config"] = text.pop("soldiff_config")
    config["soldiff_config"]["format"] = SOLDIFF_FORMAT
    if "llada3_config" not in text:
        namespace = legacy_export_namespace(SimpleNamespace(**text))
        if namespace:
            text["llada3_config"] = text.pop(f"{namespace}_config")
            flag = f"kda_{namespace}_bidirectional_preview"
            if flag in text:
                text["kda_llada3_bidirectional_preview"] = text.pop(flag)
    config["correction_head_config"] = {
        "variant": "TVCE",
        "tensor_sha256": digest,
        "tables_sha256": info.tables_sha256,
    }
    groups = plan(source, weights, state, max_shard_size)
    output.mkdir()
    provenance = output / "provenance"
    provenance.mkdir()
    # Publish only inference assets. Keep training paths and export proofs
    # on the source side of the conversion.
    for path in source.iterdir():
        if (
            path.is_file()
            and path.name
            not in (INDEX, "config.json", "serve_vl.py", "soldiff_prior.json")
            and not path.name.endswith("-export-proof.json")
            and path.suffix in (".py", ".json", ".jinja", ".txt", ".model")
        ):
            shutil.copyfile(path, output / path.name)

    def convert(i):
        filename = f"model-{i + 1:05d}-of-{len(groups):05d}.safetensors"
        tensors = {}
        for old, keys in groups[i].items():
            if old is None:
                tensors.update((k, state[k.removeprefix(PREFIX)]) for k in keys)
                continue
            with safe_open(source / old, framework="pt", device="cpu") as f:
                for key in keys:
                    tensor = f.get_tensor(key)
                    if key in checksums:
                        verify_tensor(key, tensor, checksums[key])
                    tensors[key] = tensor
        save_file(tensors, output / filename, metadata={"format": "pt"})
        sizes = {}
        with safe_open(output / filename, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(tensors):
                raise ValueError(f"Key mismatch in {filename}")
            for k, v in tensors.items():
                other = f.get_tensor(k)
                if (
                    other.dtype != v.dtype
                    or other.shape != v.shape
                    or not torch.equal(
                        other.reshape(-1).view(torch.uint8),
                        v.reshape(-1).view(torch.uint8),
                    )
                ):
                    raise ValueError(f"Repacking changed {k}")
                sizes[k] = v.nbytes
        print(f"Verified {filename}: {len(sizes)} tensors", flush=True)
        return filename, sizes

    mapping, sizes = {}, {}
    with ThreadPoolExecutor(workers) as pool:
        for filename, group in pool.map(convert, range(len(groups))):
            mapping.update((k, filename) for k in group)
            sizes.update(group)
    write_json(
        output / INDEX,
        {"metadata": {"total_size": sum(sizes.values())}, "weight_map": mapping},
    )
    write_json(output / "config.json", config)
    write_json(
        provenance / "repack.json",
        {
            "source_model_index_sha256": sha256(source / INDEX),
            "source_head_sha256": info.tvce,
            "model_index_sha256": sha256(output / INDEX),
            "model_config_sha256": sha256(output / "config.json"),
            "max_shard_size": max_shard_size,
        },
    )
    return f"Ready: {len(groups)} shards, {len(mapping)} tensors, {sum(sizes.values())} bytes"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Original Air Merged VL root with hybrid/ and a trained SolDiff prior",
    )
    parser.add_argument(
        "--head", type=Path, required=True, help="Matching registered Air TVCE head.pt"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New export directory under an existing parent",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--max-shard-size",
        type=int,
        default=10 << 30,
        help="Target bytes per shard (default 10 GiB)",
    )
    opts = parser.parse_args()
    pack(opts.source, opts.head, opts.output, opts.workers, opts.max_shard_size)
