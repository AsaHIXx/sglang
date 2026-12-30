# SPDX-License-Identifier: Apache-2.0
"""Read the TVCE tensors only, independent of Air VL shard boundaries."""

import hashlib
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from sglang.srt.configs.llada3_vl import INDEX, _weight_map

PREFIX = "correction_head."


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    """Hash the unprefixed names, types, shapes and exact CPU bytes in key order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def packed_head(path: str | Path) -> dict[str, torch.Tensor]:
    """Select a legacy one-file head or just the indexed keys in mixed shards."""
    path = Path(path)
    if path.name != INDEX:
        with safe_open(path, framework="pt", device="cpu") as handle:
            return {
                key.removeprefix(PREFIX): handle.get_tensor(key)
                for key in handle.keys()
                if key.startswith(PREFIX)
            }

    shards = defaultdict(list)
    for key, filename in _weight_map(path).items():
        if key.startswith(PREFIX):
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not filename.endswith(".safetensors")
            ):
                raise ValueError("Invalid indexed TVCE shard")
            shards[filename].append(key)
    result = {}
    for filename, keys in shards.items():
        with safe_open(path.parent / filename, framework="pt", device="cpu") as handle:
            for key in keys:
                result[key.removeprefix(PREFIX)] = handle.get_tensor(key)
    return result
