# SPDX-License-Identifier: Apache-2.0
"""Expose a text-only view of a local LLaDA3 Air VL root to the TP workers."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

INDEX = "model.safetensors.index.json"
VISION = ("model.visual.", "linear_proj.")
NON_TEXT = (*VISION, "correction_head.")
TEXT_CONFIG = "hybrid/text-config.json"
TEXT_INDEX = "hybrid/text-index.json"


def _weight_map(path):
    weights = json.loads(path.read_bytes()).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Expected a nonempty weight_map in {path}")
    return weights


def _vl_config(root: Path):
    path = root / "config.json"
    legacy = (root / "hybrid/text-config.json").is_file()
    # Unified exports identify themselves in config.json. Optional export
    # records may be removed or edited independently of the weights.
    if not path.is_file():
        return {}
    try:
        config = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError):
        if legacy:
            raise
        return {}
    if (
        isinstance(config, dict)
        and config.get("model_type") == "bailing_moe_v3_vl"
        and ("correction_head_config" in config or legacy)
    ):
        return config
    return {}


def is_llada3_air_vl(root: Path) -> bool:
    return bool(_vl_config(root))


def head_metadata(config):
    # Historical exports use the training-time field name.
    return config.get("correction_head_config", config.get("clover_correction_head"))


@dataclass(frozen=True)
class AirCheckpoint:
    # Legacy roots supply a separate HF text config. Unified exports embed
    # the text config and optionally interleave text and image tensors.
    text_config: dict | None
    whole: frozenset[str]
    partial: dict[str, tuple[str, ...]]


def apply_packed_air_defaults(parser, argv, args):
    """Supply the CLI preset only for a local, head-bearing VL export.

    Parse the already merged YAML/CLI over a fresh namespace. Explicit TP1,
    disabled switches and other values equal to parser defaults must win.
    Do not mutate a parser that can be reused by a caller.
    """
    if not args.model_path:
        return args
    config = _vl_config(Path(args.model_path))
    if not {"clover_correction_head", "correction_head_config"}.intersection(config):
        return args
    defaults = argparse.Namespace(llada3_fast="self-spec", tp_size=4)
    if args.max_running_requests not in (None, 1):
        return parser.parse_args(argv, namespace=defaults)

    defaults.max_running_requests = 1
    defaults.attention_backend = "fa3"
    defaults.enable_dllm_tpf = True
    defaults.reasoning_parser = "ling3"
    defaults.max_mamba_cache_size = 48
    defaults.context_length = 73728
    defaults.chunked_prefill_size = 8192
    defaults.model_loader_extra_config = '{"enable_multithread_load":false}'
    if not args.cuda_graph_bs_decode:
        defaults.cuda_graph_max_bs_decode = 1
    args = parser.parse_args(argv, namespace=defaults)
    if args.max_total_tokens is None:
        args.max_total_tokens = args.context_length + 4096
    if args.tp_size == 4 and args.mem_fraction_static is None:
        args.mem_fraction_static = 0.65
    # Upstream replaced the old enable flag with a backend selector.
    if (
        args.tp_size > 1
        and not args.enforce_disable_flashinfer_allreduce_fusion
        and args.flashinfer_allreduce_fusion_backend is None
    ):
        args.flashinfer_allreduce_fusion_backend = "auto"
    return args


def _split_shards(root, full):
    """Read only language keys from mixed shards, including trained p weights."""
    from safetensors import safe_open

    by_shard = defaultdict(list)
    for name, shard in full.items():
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid LLaDA3 VL shard: {shard}")
        by_shard[shard].append(name)
    whole, partial = set(), {}
    for shard, keys in by_shard.items():
        path = root / shard
        if not path.is_file():
            raise ValueError(f"Missing LLaDA3 VL shard: {shard}")
        text = tuple(k for k in keys if not k.startswith(NON_TEXT))
        if len(text) == len(keys):
            whole.add(shard)
        elif text or any(k.startswith("correction_head.") for k in keys):
            with safe_open(path, framework="pt", device="cpu") as f:
                if set(f.keys()) != set(keys):
                    raise ValueError(
                        f"LLaDA3 Air shard disagrees with its weight map: {shard}"
                    )
            if text:
                partial[shard] = text
    return frozenset(whole), partial


def _embedded_head(args, root, full, spec, *, legacy):
    """Validate the export in every mode. Only self-spec uses its head."""
    if (
        not isinstance(spec, dict)
        or spec.get("variant") != "TVCE"
        or not isinstance(spec.get("tensor_sha256"), str)
    ):
        raise ValueError("Expected a TVCE correction head")
    if {k for k in full if k.startswith("p_head.")} != {
        "p_head.norm.weight",
        "p_head.gate_up.weight",
        "p_head.score.weight",
    }:
        raise ValueError("Expected the three SOLDIFF p_head weights")
    if (
        args.llada3_fast != "self-spec"
        or args.disable_llada3_correction_head
        or args.llada3_correction_head is not None
    ):
        return None
    shards = {v for k, v in full.items() if k.startswith("correction_head.")}
    source = next(iter(shards)) if legacy and len(shards) == 1 else INDEX
    return str(root / source)


def configure_llada3_vl(server_args):
    """Resolve the text view without changing the tokenizer or public HF root."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    args = resolving_view(server_args)
    if args.disable_llada3_vision and args.llada3_vision_path is not None:
        raise ValueError("--disable-llada3-vision conflicts with --llada3-vision-path")
    if (
        getattr(args, "disable_llada3_correction_head", False)
        and args.llada3_correction_head is not None
    ):
        raise ValueError(
            "--disable-llada3-correction-head conflicts with --llada3-correction-head"
        )
    if args.llada3_fast is None:
        raise ValueError("LLaDA3 Air vision flags require --llada3-fast")
    root = Path(args.model_path)
    vl = _vl_config(root)
    if not vl:
        return
    if args.load_format not in (
        "auto",
        "safetensors",
        "fastsafetensors",
        "instanttensor",
    ):
        raise ValueError("Packed LLaDA3 Air VL requires a safetensors loader")

    full = _weight_map(root / INDEX)
    if not all(any(k.startswith(prefix) for k in full) for prefix in VISION):
        raise ValueError("Expected both vision tower and projector in the VL index")
    if not (root / "preprocessor_config.json").is_file():
        raise ValueError(f"Missing preprocessor_config.json in {root}")
    if not any(not k.startswith((*NON_TEXT, "p_head.")) for k in full):
        raise ValueError("Missing LLaDA3 Air language weights")

    legacy = "correction_head_config" not in vl
    if legacy:
        config = root / "hybrid/text-config.json"
        text = json.loads(config.read_bytes())
        index = _weight_map(config.with_name("text-index.json"))
        if {k: v for k, v in full.items() if not k.startswith(NON_TEXT)} != index:
            raise ValueError("LLaDA3 text-index.json disagrees with the VL weight map")
    else:
        text = vl.get("text_config")
        prior = vl.get("soldiff_config")
        if not isinstance(text, dict) or text.get("model_type") != "bailing_hybrid":
            raise ValueError("Expected an embedded LLaDA3 Air text_config")
        if (
            not isinstance(prior, dict)
            or not prior.get("prior")
            or "soldiff_config" in text
        ):
            raise ValueError("Expected a single root soldiff_config")
        # M-RoPE sections belong to the image path. The text model keeps its
        # normal rotary configuration and receives the prior in memory only.
        text = dict(text, soldiff_config=prior)
        text.pop("mrope_section", None)
    spec = head_metadata(vl)
    if text.get("architectures") != ["BailingMoeV3ForCausalLM"]:
        raise ValueError(f"Expected a LLaDA3 Air language model in {root}")
    if not legacy and spec is None:
        raise ValueError("Missing LLaDA3 Air correction head metadata")
    if any(k.startswith("correction_head.") for k in full) != (spec is not None):
        raise ValueError("LLaDA3 Air correction head metadata and index disagree")

    if spec is not None and getattr(args, "weight_loader_disable_mmap", False):
        # Selective reads avoid materializing all vision weights on each TP rank.
        raise ValueError(
            "Unified LLaDA3 Air checkpoints require mmap for selective weight "
            "loading. Remove --weight-loader-disable-mmap."
        )
    whole, partial = _split_shards(root, full)
    if args.decrypted_config_file is not None and not (
        legacy and args.decrypted_config_file == TEXT_CONFIG
    ):
        raise ValueError("A packed LLaDA3 Air VL export provides its own text config")

    overrides = {"llada3_packed_vl": True}
    if spec is not None:
        head = _embedded_head(args, root, full, spec, legacy=legacy)
        if head is not None:
            overrides["llada3_correction_head"] = head
    elif partial:
        raise ValueError("Legacy LLaDA3 VL requires separate text and vision shards")
    if not args.disable_llada3_vision and args.llada3_vision_path is None:
        overrides["llada3_vision_path"] = args.model_path
    # This is a validated weight manifest, not a user-facing setting. Keep
    # it on this launch record rather than caching across model reloads.
    server_args._llada3_checkpoint = AirCheckpoint(
        None if legacy else text, whole, partial
    )
    declare_resolution(server_args, "llada3_vl", **overrides)
