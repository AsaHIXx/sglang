# Adapted from the Ling-3.2-air vision tower and image processor.
# Copyright 2025 Antgroup and The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

"""Single-image encoder for LLaDA3 Air checkpoints.

The tokenizer process owns one copy of the frozen release vision weights.
No remote Python code or language weights are loaded from the vision directory.
"""

import asyncio
import base64
import io
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.models.llada3_image import END, IMAGE, START, LLaDA3Image

_MAX_TOKENS = 1024


def _read_image(uri):
    from PIL import Image

    if not isinstance(uri, str) or len(uri) > 8 << 20:
        raise ValueError("Expected an image data URL up to 8 MiB encoded")
    header, _, data = uri.partition(",")
    formats = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
    if header not in formats:
        raise ValueError("LLaDA3 accepts only PNG or JPEG data URLs")
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=[formats[header]]) as image:
            if (
                min(image.size) < 32
                or image.width * image.height > 12_000_000
                or getattr(image, "is_animated", False)
            ):
                raise ValueError(
                    "Expected a still image at least 32x32 and at most 12 MP"
                )
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError) as exc:
        raise ValueError("Invalid or oversized LLaDA3 image") from exc


def _load_weights(directory, vision, projector):
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    shards = defaultdict(list)
    for name, shard in index.items():
        if name.startswith(("model.visual.", "linear_proj.")):
            shards[shard].append(name)
    weights = {}
    for shard, keys in shards.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Invalid filename in the Air vision weight map")
        with safe_open(directory / shard, framework="pt", device="cpu") as handle:
            for name in keys:
                weights[name] = handle.get_tensor(name)
    if any(t.dtype != torch.bfloat16 for t in weights.values()):
        raise ValueError("Expected BF16 Air vision and projector weights")
    for prefix, module in (("model.visual.", vision), ("linear_proj.", projector)):
        state = {
            k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)
        }
        module.load_state_dict(state, strict=True, assign=True)


class _AirVision(nn.Module):
    """Release Qwen3 ViT with a norm-only merger and a separate language projector."""

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLVisionBlock,
            Qwen3VLVisionPatchEmbed,
        )

        config._attn_implementation = "sdpa"
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.blocks = nn.ModuleList(
            Qwen3VLVisionBlock(config) for _ in range(config.depth)
        )
        self.merger = nn.Module()
        self.merger.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)

    def _positions(self, h, w):
        # Air interpolates the 48x48 table with BF16 weights, in 2x2 merge order.
        weight = self.pos_embed.weight
        device = weight.device

        def merge_order(x):
            return x.view(h // 2, 2, w // 2, 2).transpose(1, 2).reshape(-1)

        i, j = (
            merge_order(x)
            for x in torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij",
            )
        )
        y = torch.linspace(0, 47, h, device=device)[i]
        x = torch.linspace(0, 47, w, device=device)[j]
        dy, dx = y.frac(), x.frac()
        corner = dy * dx
        mix = torch.stack((1 - dy - (dx - corner), dx - corner, dy - corner, corner))
        y0, x0 = y.long(), x.long()
        y1, x1 = (y0 + 1).clamp_max(47), (x0 + 1).clamp_max(47)
        indices = torch.stack((48 * y0 + x0, 48 * y0 + x1, 48 * y1 + x0, 48 * y1 + x1))
        absolute = (self.pos_embed(indices) * mix.to(weight.dtype).unsqueeze(-1)).sum(0)

        inv = 1.0 / (
            10000.0 ** (torch.arange(0, 36, 2, device=device, dtype=torch.float32) / 36)
        )
        phases = (
            (torch.stack((i, j), dim=1).unsqueeze(-1) * inv).flatten(1).repeat(1, 2)
        )
        return absolute, (phases.cos(), phases.sin())

    def forward(self, pixels, h, w):
        # Preserve the release linear patch projection order in BF16.
        proj = self.patch_embed.proj
        x = F.linear(pixels.to(proj.weight), proj.weight.flatten(1), proj.bias)
        absolute, rotary = self._positions(h, w)
        x = x + absolute
        # Transformers SDPA reads the lengths on the host.
        lengths = torch.tensor([0, h * w], dtype=torch.int32, device="cpu")
        for block in self.blocks:
            x = block(x, cu_seqlens=lengths, position_embeddings=rotary)
        return self.merger.norm(x).view(-1, 4608)


class LLaDA3Vision:
    @classmethod
    def from_server_args(cls, args, hf, tokenizer):
        if (
            args.llada3_fast not in ("ar", "bd", "self-spec")
            or args.device != "cuda"
            or args.tp_size not in (1, 2, 4, 8)
            or (args.pp_size, args.dp_size, args.ep_size, args.nnodes) != (1, 1, 1, 1)
            or args.max_running_requests != 1
            or args.tokenizer_worker_num != 1
            or args.allow_auto_truncate
            or args.disaggregation_mode != "null"
            or args.skip_tokenizer_init
            or args.chat_template is not None
        ):
            raise ValueError(
                "--llada3-vision-path requires --llada3-fast ar/bd/self-spec on one "
                "CUDA node with TP1/TP2/TP4/TP8, one tokenizer and request slot, "
                "without custom chat templates, "
                "disaggregation or auto-truncation"
            )
        if (
            getattr(args, "enable_flexkv", False)
            or getattr(args, "radix_cache_backend", None) == "flexkv"
        ):
            # FlexKV looks up bare token IDs and drops the per-image key.
            raise ValueError("LLaDA3 Air vision cannot share image KV through FlexKV.")
        prefill_backend = getattr(args, "prefill_attention_backend", None) or getattr(
            args, "attention_backend", None
        )
        if prefill_backend == "cutedsl_mla":
            # Its fused FP8 cache writer applies scalar RoPE before the
            # model can supply the spatial and temporal phases.
            raise ValueError(
                "LLaDA3 Air vision requires unfused prefill RoPE. Use fa3."
            )
        layout = getattr(hf, "ling3_mla_rope_semantics", None) or {}
        if (
            hf.architectures[0] != "BailingMoeV3ForCausalLM"
            or hf.hidden_size != 2560
            or hf.qk_rope_head_dim != 64
            or hf.rope_parameters.get("rope_theta") != 6000000
            or hf.rope_parameters.get("partial_rotary_factor", 1) != 1
            or layout.get("projection_layout") != "pair_interleaved"
            or layout.get("runtime_layout") != "half_split"
            or tokenizer.convert_tokens_to_ids(
                ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
            )
            != [START, IMAGE, END]
        ):
            raise ValueError(
                "--llada3-vision-path requires a LLaDA3 Air model and tokenizer"
            )
        return cls(args.llada3_vision_path, f"cuda:{args.base_gpu_id}")

    def __init__(self, directory, device):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )
        from transformers.models.qwen3_vl.configuration_qwen3_vl import (
            Qwen3VLVisionConfig,
        )

        directory = Path(directory)
        config = json.loads((directory / "config.json").read_bytes())
        if config.get("model_type") != "bailing_moe_v3_vl":
            raise ValueError(
                "--llada3-vision-path requires the original Ling-3.2-air directory"
            )
        cfg = config["vision_config"]
        processor = json.loads((directory / "preprocessor_config.json").read_bytes())
        if (
            (
                config["vision_start_token_id"],
                config["image_token_id"],
                config["vision_end_token_id"],
            )
            != (START, IMAGE, END)
            or not cfg["disable_merger_proj"]
            or cfg["deepstack_visual_indexes"]
            or (cfg["num_position_embeddings"], cfg["hidden_size"], cfg["num_heads"])
            != (2304, 1152, 16)
            or (
                cfg["patch_size"],
                cfg["temporal_patch_size"],
                cfg["spatial_merge_size"],
            )
            != (16, 2, 2)
            or (
                processor["patch_size"],
                processor["temporal_patch_size"],
                processor["merge_size"],
            )
            != (16, 2, 2)
            or config["text_config"]["mrope_section"] != [8, 12, 12]
        ):
            raise ValueError("Incompatible Ling-3.2-air vision configuration")
        self.processor = Qwen2VLImageProcessor(
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=processor["min_pixels"],
            max_pixels=processor["max_pixels"],
            image_mean=processor["image_mean"],
            image_std=processor["image_std"],
        )
        with torch.device("meta"):
            self.vision = _AirVision(Qwen3VLVisionConfig(**cfg))
            self.projector = nn.Sequential(
                nn.Linear(4608, 2560), nn.GELU(), nn.Linear(2560, 2560)
            )
        _load_weights(directory, self.vision, self.projector)
        self.vision.eval().to(device)
        self.projector.eval().to(device)
        self.lock = asyncio.Lock()

    @staticmethod
    def content_format(message, request, default):
        # LLaDA3 uses a text architecture, but the release Jinja template
        # understands structured input. Preserve ordinary text formatting.
        parts = message.get("content")
        if not isinstance(parts, list) or all(p.get("type") == "text" for p in parts):
            return default
        if (
            message["role"] != "user"
            or any(p.get("type") not in ("text", "image_url") for p in parts)
            or request.n != 1
            or request.tools
        ):
            raise ValueError(
                "LLaDA3 vision expects one user image with n=1 and no tools"
            )
        return "openai"

    @torch.inference_mode()
    def encode(self, uri):
        image = _read_image(uri)
        inputs = self.processor(images=image, return_tensors="pt")
        _, h, w = inputs.image_grid_thw[0].tolist()
        if h * w // 4 > _MAX_TOKENS:
            raise ValueError("Resize the image to at most 1024 merged visual tokens")
        features = (
            self.projector(self.vision(inputs.pixel_values, h, w)).contiguous().cpu()
        )
        if features.shape != (h * w // 4, 2560) or not torch.isfinite(features).all():
            raise ValueError("Invalid Air vision embeddings")
        return h // 2, w // 2, features

    async def prepare(self, obj, ids):
        images = obj.image_data
        # Chat supplies an image object. The HTTP warmup renders the same
        # prompt and posts its data URL directly through /generate.
        image = images[0] if isinstance(images, list) and len(images) == 1 else None
        uri = getattr(image, "url", image)
        if (
            not isinstance(uri, str)
            or obj.audio_data
            or obj.video_data
            or obj.session_params
            or getattr(obj, "session_id", None)
            or getattr(obj, "positional_embed_overrides", None) is not None
            or obj.input_embeds is not None
            or (obj.sampling_params or {}).get("n", 1) != 1
        ):
            raise ValueError("Expected a single user image in a chat request with n=1")
        ids = list(ids)
        offset = LLaDA3Image.find_placeholder(ids)
        async with self.lock:
            h, w, features = await asyncio.to_thread(self.encode, uri)
        return (
            LLaDA3Image(offset, h, w, features),
            ids[:offset] + [ids[offset]] * (h * w) + ids[offset + 1 :],
        )
