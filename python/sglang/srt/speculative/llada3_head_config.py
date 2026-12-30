# SPDX-License-Identifier: Apache-2.0
"""Bind a sampled LLaDA3 correction head to its frozen HF export."""

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.configs.llada3 import LEGACY_EXPORT_NAME, legacy_export_namespace
from sglang.srt.configs.llada3_vl import (
    INDEX,
    _vl_config,
    head_metadata,
    is_llada3_air_vl,
)

WIDTHS = {"tiny": 1536, "air": 2560}
VALID_END = {"tiny": 157153, "air": 157179}
VOCAB_SIZE = 157184
MASK = 156894


@dataclass(frozen=True)
class LLaDA3HeadConfig:
    model: str
    path: str
    sha256: str
    learned_power: bool
    tables_sha256: dict[str, str]
    batched: bool


@dataclass(frozen=True)
class _Export:
    model: str
    embedding: str
    lm_head: str
    fixed: str | None = None
    tvce: str | None = None
    tensor_sha256: str | None = None

    @property
    def tables_sha256(self) -> dict[str, str]:
        return {
            "model.word_embeddings.weight": self.embedding,
            "lm_head.weight": self.lm_head,
        }


# Keys hash the original backbone proof bytes. Only Tiny R-709 and
# Air GT-CE are registered fixed-power presets. TVCE uses a learned exponent.
_EXPORTS = {
    "77103d4d12368afa96169a10f176521367f3a289faf158ab9facaca267836c1c": _Export(
        model="tiny",
        embedding="bbb29a365db64157f9c5c2a364c0d87b041b74c6641b80a73e5e3f42033cbfc8",
        lm_head="398a276fe04820891df57324818759f60c28258595c6f8ea6d11ff17d414ddd2",
        fixed="2c7b9b2b1b83797cf55c456d32741cde1823300c580ef4195b91ac3075433c4d",
    ),
    # Tiny SOLDiff step 3780.
    "fe1b1d889f5a84a82c2e14928b0e954636a3d347fd21f18309e55351c29d3c08": _Export(
        model="tiny",
        embedding="e48eb05ce9ae8a12c902e33281ba1cd9918b2b44cb300a28589a9cbfdfbe184e",
        lm_head="5cea115b2d110b02b18e6a2f0049c30a9431598801a1152507129a6fbff33457",
        fixed="85ed880494a184af67f5877cbc971acd2161947ec9563808c4dba22dce2ab854",
        tvce="421a67551ba906dbf65377084e6dcf7136c36c3ee3e3432abae3c5e094d5970d",
    ),
    # Air BR48-ID32 step 2960.
    "5c76cd1a0f6d089ab3892a20fe0670c42ec33a69d9465eedb990417ad75badf4": _Export(
        model="air",
        embedding="bb8d4711c6daa791cecb8a3f14b2500e6f6b8b92e17a0012bb99ffb276eca2e7",
        lm_head="44eb71bbb0fcdf09a8ef7c75daa1658fddc5506650d3991dfa68d665dad5bc79",
        fixed="d7a46498d0f770646629ed0f63c733dbf092acb45176b28b0936d16e0f8c2361",
        tvce="532f53cc53fd27b634e2064015df93e17b9e7613d04e98e2a53f35a32640d1e2",
    ),
    # Air BR48-ID32 equal merge of steps 2775 and 2960, TVCE s491520 only.
    "355d27e472403e086ab5d3bc55414696f6fa65f3476382e241030a9026bcf817": _Export(
        model="air",
        embedding="b5e22b65f844151f2c3631d1dcd19835ec3b3a46c7b1eceb808618646991f875",
        lm_head="d464a7fc82fa33180e1e129e860997a85da3ce131ce8f642c1d1ed9a10861951",
        tvce="8afe6e9f0c2403e8ceea175b64e8eb025895d9f13b727874b188b81477239e68",
        tensor_sha256="c9dd9d29f62022f9309b3387c4cc1f7717883a210a2562665f7a5f87eccb2a60",
    ),
}


def _digest(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ValueError(f"Cannot read LLaDA3 correction file {path}") from exc


def export_proof(root: str | Path, hf=None) -> Path:
    """Select only the backbone proof associated with this export's text view."""
    root = Path(root)
    directory = root
    if is_llada3_air_vl(root):
        directory = root / "hybrid"
    proof = directory / "llada3-export-proof.json"
    if proof.exists():
        return proof
    previous = directory / f"{LEGACY_EXPORT_NAME}-export-proof.json"
    if previous.exists():
        return previous
    if hf is None:
        # The offline packer has no initialized ModelConfig.
        config = json.loads((root / "config.json").read_bytes())
        hf = SimpleNamespace(**config.get("text_config", config))
    namespace = legacy_export_namespace(hf)
    return directory / f"{namespace}-export-proof.json" if namespace else proof


def _unified_air_export(spec) -> _Export:
    """Resolve TVCE by its tensors, independently of the training export."""
    if not isinstance(spec, dict) or spec.get("variant") != "TVCE":
        raise ValueError("Expected a TVCE correction head")
    digest = spec.get("tensor_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid TVCE tensor checksum")

    # Early unified exports only named the head. Keep their table binding
    # and external .pt override even when the export records are absent.
    for export in _EXPORTS.values():
        if export.model == "air" and export.tensor_sha256 == digest:
            if spec.get("tables_sha256", export.tables_sha256) != export.tables_sha256:
                raise ValueError("TVCE backbone table checksum mismatch")
            return export

    tables = spec.get("tables_sha256")
    if (
        not isinstance(tables, dict)
        or tables.keys() != {"model.word_embeddings.weight", "lm_head.weight"}
        or not all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
            for value in tables.values()
        )
    ):
        raise ValueError("Expected embedding and LM head checksums in tables_sha256")
    return _Export(
        model="air",
        embedding=tables["model.word_embeddings.weight"],
        lm_head=tables["lm_head.weight"],
        tensor_sha256=digest,
    )


def lookup_export(root: str | Path, hf=None) -> _Export:
    config = _vl_config(Path(root))
    if "correction_head_config" in config:
        return _unified_air_export(config["correction_head_config"])

    # Legacy text and split VL exports do not carry a weight binding.
    proof = export_proof(root, hf)
    export = _EXPORTS.get(_digest(proof))
    if export is None:
        raise ValueError(f"Unregistered LLaDA3 export proof {proof}")
    return export


def is_packed_head(path: Path) -> bool:
    return path.name == INDEX or path.suffix == ".safetensors"


def _head_digest(path: Path) -> str:
    if is_packed_head(path):
        from sglang.srt.speculative.llada3_packed import packed_head, tensor_digest

        return tensor_digest(packed_head(path))
    return _digest(path)


@lru_cache(maxsize=1)
def _air_tvce_digest(path: Path, inode: int, mtime_ns: int, size: int) -> bool:
    digest = _head_digest(path)
    if is_packed_head(path):
        config = _vl_config(path.parent)
        if "correction_head_config" in config:
            return (
                digest
                == _unified_air_export(config["correction_head_config"]).tensor_sha256
            )
    return any(
        export.model == "air" and digest in (export.tvce, export.tensor_sha256)
        for export in _EXPORTS.values()
    )


def is_air_tvce_head(path: str) -> bool:
    """Classify a head already validated by resolve_head, before model capture."""
    file = Path(path)
    stat = file.stat()
    return _air_tvce_digest(file, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def resolve_head(
    model_path, head_path, hf, tp_size: int, max_running_requests: int | None
) -> LLaDA3HeadConfig:
    """Select the preset by export and head digests before worker creation."""
    root = Path(model_path)
    export = lookup_export(root, hf)
    model = export.model
    contract = hf.llada3_config
    if (
        hf.hidden_size != WIDTHS[model]
        or hf.vocab_size != VOCAB_SIZE
        or contract.get("valid_vocab_size") != VALID_END[model]
        or contract.get("mask_token_id") != MASK
        or hf.mask_token_id != MASK
    ):
        raise ValueError(f"LLaDA3 {model} correction head incompatible with HF config")

    path = Path(head_path).expanduser()
    packed = is_packed_head(path)
    # Preserve snapshot symlinks. The index and its shards can point at
    # extensionless blobs in different directories.
    path = path.absolute() if packed else path.resolve()
    if packed:
        spec = head_metadata(_vl_config(root))
        if (
            model != "air"
            or not export.tensor_sha256
            or not isinstance(spec, dict)
            or spec.get("variant") != "TVCE"
            or spec.get("tensor_sha256") != export.tensor_sha256
            or path.parent.resolve() != root.resolve()
        ):
            raise ValueError(
                "Unregistered packed Air TVCE head or metadata checksum mismatch"
            )
    digest = _head_digest(path)
    expected = (export.tensor_sha256,) if packed else (export.fixed, export.tvce)
    if digest not in expected:
        raise ValueError(f"LLaDA3 correction head checksum mismatch for {model}")

    slots = 1 if max_running_requests is None else max_running_requests
    learned_power = packed or digest == export.tvce
    if model == "air":
        if tp_size not in (1, 2, 4, 8) or not 1 <= slots <= 32:
            raise ValueError("Air GT-CE and TVCE require TP1/2/4/8 and 1 to 32 slots")
    elif not learned_power:
        if tp_size not in (1, 2) or not 1 <= slots <= 32:
            raise ValueError("Tiny R-709 requires TP1 or TP2 and 1 to 32 slots")
    elif tp_size != 2 or slots != 1:
        raise ValueError("Tiny TVCE requires BS1 with TP2")

    return LLaDA3HeadConfig(
        model=model,
        path=str(path),
        sha256=digest,
        learned_power=learned_power,
        tables_sha256=export.tables_sha256,
        batched=slots > 1,
    )


def validate_tables(model_path, head: LLaDA3HeadConfig) -> None:
    """Verify full, unsharded BF16 rows on CPU before building correction tables."""
    import torch
    from safetensors import safe_open

    root = Path(model_path)
    index = root / INDEX
    weights = json.loads(index.read_text())["weight_map"]
    for name, expected in head.tables_sha256.items():
        if name not in weights:
            raise ValueError(f"Missing LLaDA3 table {name} in {index}")
        with safe_open(root / weights[name], framework="pt", device="cpu") as shard:
            table = shard.get_tensor(name)
            if table.shape != (VOCAB_SIZE, WIDTHS[head.model]):
                raise ValueError(f"Wrong {head.model} table shape for {name}")
            if table.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 weights for LLaDA3 table {name}")
            # NumPy has no native BF16 dtype. View the original mapped bytes.
            if hashlib.sha256(table.view(torch.int16).numpy()).hexdigest() != expected:
                raise ValueError(f"LLaDA3 table checksum mismatch for {name}")
