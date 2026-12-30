"""Serving metadata for Bailing V3 bidirectional KDA checkpoints."""

from collections.abc import Mapping
from typing import Any

# Early exports used this namespace even without a separate KDA training flag.
LEGACY_EXPORT_NAME = "lladahybrid"


def legacy_export_namespace(config: Any) -> str | None:
    """Match a namespaced KDA training flag to its serving metadata.

    Older Bailing exports use the same namespace for both config fields
    and their backbone proof. Ignore unrelated HF and order-prior configs.
    """
    fields = vars(config)
    required = {
        "block_size",
        "mask_token_id",
        "valid_vocab_size",
        "prediction_alignment",
    }
    matches = []
    for key, contract in fields.items():
        if not key.endswith("_config") or not isinstance(contract, Mapping):
            continue
        name = key.removesuffix("_config")
        if name == "llada3" or not name.isidentifier():
            continue
        if name == LEGACY_EXPORT_NAME or (
            f"kda_{name}_bidirectional_preview" in fields
            and required.issubset(contract)
        ):
            matches.append(name)
    if len(matches) > 1:
        raise ValueError("Ambiguous LLaDA3 export metadata")
    return matches[0] if matches else None


def is_llada3(config: Any) -> bool:
    """Plain Ling3 and the older softmax preview use the native Bailing path."""
    contract = getattr(config, "llada3_config", None)
    return (
        isinstance(contract, Mapping)
        and contract.get("preview_mixer") == "bidirectional"
        and contract.get("prediction_alignment") == "same_position"
    )


def resolve_llada3_config(config: Any) -> None:
    """Normalize export aliases once, before model construction or allocation."""
    namespace = "llada3"
    contract = getattr(config, "llada3_config", None)
    if contract is None:
        namespace = legacy_export_namespace(config)
        if namespace is None:
            return
        contract = getattr(config, f"{namespace}_config")
        config.llada3_config = contract
    if not contract:
        return
    if not isinstance(contract, Mapping):
        raise ValueError("llada3_config must be a mapping")

    training_flag = getattr(config, f"kda_{namespace}_bidirectional_preview", None)
    mixer = contract.get("preview_mixer")
    if training_flag is not None:
        if not isinstance(training_flag, bool):
            raise ValueError("kda_llada3_bidirectional_preview must be a boolean")
        trained = "bidirectional" if training_flag else "softmax"
        if mixer is not None and mixer != trained:
            raise ValueError("Conflicting LLaDA3 training and serving preview mixers")
        if mixer is None:
            config.llada3_config = contract = dict(contract, preview_mixer=trained)
            mixer = trained
    if mixer != "bidirectional":
        return

    if not is_llada3(config):
        raise ValueError(
            "Bidirectional LLaDA3 requires same_position prediction_alignment"
        )
    if not config.use_kda:
        raise ValueError("Bidirectional LLaDA3 requires KDA layers")
    width = contract.get("block_size")
    if type(width) is not int or width <= 0:
        raise ValueError("LLaDA3 block_size must be a positive integer")
    valid = contract.get("valid_vocab_size")
    if type(valid) is not int or not 1 < valid <= config.vocab_size:
        raise ValueError("LLaDA3 valid_vocab_size must fit the model vocabulary")
    mask = contract.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < config.vocab_size:
        raise ValueError("LLaDA3 mask_token_id must be a valid embedding index")
    if getattr(config, "mask_token_id", None) not in (None, mask):
        raise ValueError("Conflicting LLaDA3 mask_token_id values")
    config.mask_token_id = mask
