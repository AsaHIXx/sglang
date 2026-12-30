"""LLaDA3-specific vocabulary and checkpoint handling for Bailing V3."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    is_partial_weight_update,
)

if TYPE_CHECKING:
    from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM


class LLaDA3LogitsProcessor(LogitsProcessor):
    def __init__(self, config):
        # DLLM_EXTEND needs every position. Causal prefill still prunes rows,
        # and greedy TARGET_VERIFY uses the ordinary full-vocabulary gather.
        super().__init__(config, return_full_logits=True)
        self.valid_vocab_size = config.llada3_config["valid_vocab_size"]
        self.mask_token_id = config.llada3_config["mask_token_id"]

    def _get_pruned_states(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    ):
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )
        from sglang.srt.runtime_context import get_spec

        # Only the sampled Preview graph consumes compact logits. The known
        # token still participates in attention and FULL hidden capture.
        if (
            logits_metadata.forward_mode.is_target_verify()
            and get_capture_attention_variant() == "llada3_sample_preview"
        ):
            width = get_spec().speculative_num_draft_tokens
            hidden_states = hidden_states.unflatten(0, (-1, width))[:, 1:].flatten(0, 1)
        return super()._get_pruned_states(
            hidden_states, hidden_states_before_norm, aux_hidden_states, logits_metadata
        )

    def _verify_vocab_shard(self, lm_head, logits_metadata):
        # The sampled attention variants contain the only consumer of
        # compact LLaDA3 packets. Do not opt into the generic greedy-only
        # logits_graph_variants or shard any eager/greedy fallback.
        from sglang.srt.layers.logits_layout import VocabSlice
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )
        from sglang.srt.runtime_context import get_parallel, get_spec
        from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE

        if (
            get_capture_attention_variant()
            not in ("llada3_sample_preview", "llada3_sample_verify")
            or not logits_metadata.forward_mode.is_target_verify()
            or not get_spec().llada3_sharded_vocab
        ):
            return None

        tp = get_parallel().tp_group
        if (
            tp.world_size not in (2, 4, 8)
            or not self.do_tensor_parallel_all_gather
            or self.use_attn_tp_group
            or self.do_tensor_parallel_all_gather_dp_attn
            or self.use_tp_lm_head_all_to_all
            or self._lm_head_vp_group is not None
            or self.final_logit_softcapping is not None
            or self.vocab_size != VOCAB_SIZE
            or not isinstance(lm_head, VocabParallelEmbedding)
            or lm_head.tp_group is not tp
            or lm_head.shard_indices.num_added_elements_padded
            or lm_head.org_vocab_size_padded != VOCAB_SIZE
            or torch.version.cuda is None
            or not lm_head.weight.is_cuda
            or torch.cuda.get_device_capability(lm_head.weight.device) != (9, 0)
        ):
            return None
        width = VOCAB_SIZE // tp.world_size
        start = tp.rank_in_group * width
        return VocabSlice(
            start=start,
            valid=self._shard_valid_width(start, width),
            vocab_size=VOCAB_SIZE,
        )

    def _get_shard_logits(self, hidden_states, lm_head, logits_metadata):
        logits = super()._get_shard_logits(hidden_states, lm_head, logits_metadata)
        start = lm_head.shard_indices.org_vocab_start_index
        width = logits.size(-1)
        valid = self._shard_valid_width(start, width)
        if valid < width:
            logits[..., valid:] = -torch.inf
        if 0 <= self.mask_token_id - start < width:
            logits[..., self.mask_token_id - start] = -torch.inf
        return logits

    def _get_dllm_logits(self, hidden_states, lm_head, logits_metadata):
        output = super()._get_dllm_logits(hidden_states, lm_head, logits_metadata)
        if logits_metadata.capture_hidden_mode.is_full():
            # The correction head consumes the post-norm LM-head input.
            output.hidden_states = hidden_states
        return output

    def _mask_invalid_vocab_columns(self, logits: torch.Tensor) -> torch.Tensor:
        # Apply before computing logprobs as well as before sampling.
        logits = super()._mask_invalid_vocab_columns(logits)
        logits[..., self.mask_token_id] = -torch.inf
        return logits


class SoldiffOrderPrior(nn.Module):
    def __init__(self, config, hidden_size):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        if (
            config["architecture"] != "OrderPrior"
            or config["activation"] != "silu"
            or config["bias"] is not False
            or config["rms_norm_eps"] != 1e-6
            or width != hidden_size
            or type(inner) is not int
            or inner < 1
        ):
            raise ValueError("Unsupported SolDiff order prior")
        dtype = {
            "torch.float32": torch.float32,
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
        }[config["dtype"]]
        self.norm = nn.RMSNorm(width, eps=1e-6, dtype=dtype)
        self.gate_up = nn.Linear(width, 2 * inner, bias=False, dtype=dtype)
        self.score = nn.Linear(inner, 1, bias=False, dtype=dtype)

    def forward(self, hidden):
        gate, up = self.gate_up(self.norm(hidden.to(self.norm.weight.dtype))).chunk(
            2, -1
        )
        return self.score(F.silu(gate) * up).squeeze(-1)


def validate_llada3_projections(
    model: BailingMoeV3ForCausalLM, loaded: set[str]
) -> None:
    """Check the source shards, since a fused destination can be partially loaded."""
    if is_partial_weight_update():
        return

    required = set()
    for i in range(model.start_layer, model.end_layer):
        prefix = f"model.layers.{i}.attention."
        if model.model.decoder_attention_types[i] == 0:
            for proj in ("q", "k", "v"):
                required.add(f"{prefix}{proj}_conv1d.weight")
                required.add(f"{prefix}{proj}_conv1d_right.weight")
            if model.config.no_kda_lora:
                for proj in ("q", "k", "v", "b", "f", "g"):
                    required.add(f"{prefix}{proj}_proj.weight")
        else:
            required.add(prefix + "kv_a_proj_with_mqa.weight")
            if model.config.q_lora_rank is None:
                required.add(prefix + "q_proj.weight")
            else:
                required.add(prefix + "q_a_proj.weight")
                required.add(prefix + "q_b_proj.weight")

    if hasattr(model, "p_head"):
        required.update(f"p_head.{name}" for name, _ in model.p_head.named_parameters())

    if missing := required - loaded:
        raise ValueError(f"Missing LLaDA3 projection weights: {sorted(missing)}")


def batch_moe_mode(spec, runtime, parallel, max_requests):
    """Select multi-row tiles without replacing the single-request or prefill path."""
    mode = spec.llada3_fast
    if mode not in ("ar", "bd", "self-spec") or not 2 <= (max_requests or 1) <= 32:
        return None
    if mode == "self-spec":
        if spec.speculative_num_draft_tokens != 8 and not spec.llada3_batch_decode:
            return None
    if mode == "ar":
        from sglang.srt.model_executor.cuda_graph_config import Backend

        graph = runtime.graph
        decode = graph.cuda_graph_config.decode
        # A singleton must not pick the batched tiles just because its
        # smallest graph pads one row up to a larger captured batch.
        if decode.backend != Backend.DISABLED and not graph.disable_cuda_graph_padding:
            if (
                runtime.overlap.enable_two_batch_overlap
                or parallel.moe_dense_tp_size == 1
                or 1 not in (decode.bs or ())
            ):
                return None
    return mode


def use_expert_projection(layer, batch, rows, variant):
    """Only the active decode layout can opt into the aligned expert tiles."""
    bs = batch.batch_size
    mode = layer.llada3_batch_moe
    preview = batch.is_llada3_preview
    if mode == "ar":
        return 2 <= bs <= 32 and rows == bs and batch.forward_mode.is_decode()
    if mode == "bd":
        return (
            2 <= bs <= 32
            and rows in (bs * 16, bs * 32)
            and batch.forward_mode.is_dllm_extend()
        )
    if bs == 1:
        # These two shards have separate BS1 kernels. The B8 tiles below
        # must never be inferred from a matching number of token rows.
        if (layer.tp_size, layer.hidden_size) not in ((1, 1536), (4, 2560)):
            return False
        if preview:
            return (
                layer.llada3_br16 and rows == 16 and variant == "llada3_sample_preview"
            )
        return (
            layer.tp_size == 4
            and rows in (4096, 8192)
            and batch.forward_mode.is_extend_without_speculative()
        ) or (variant == "llada3_sample_verify" and rows in (4, 8, 16))

    if not (2 <= bs <= 32 and rows == bs * 8):
        return False
    if mode != "self-spec":
        # Preserve the existing explicit Tiny TP2 sampled graph without
        # enabling other layouts outside the fast preset.
        if not (
            layer.tp_size == 2
            and layer.hidden_size == 1536
            and 3 <= bs <= 8
            and variant in ("llada3_sample_preview", "llada3_sample_verify")
        ):
            return False
    if preview:
        return layer.llada3_br16 and variant in (
            "llada3_preview",
            "llada3_sample_preview",
        )
    return variant in ("llada3_verify", "llada3_sample_verify")


def supports_batched_attention(hidden_size: int, local_heads: int) -> bool:
    """B8 Tiny TP1/2/4 and Air TP1/2/4. Check the actual attention shard."""
    return (hidden_size == 1536 and local_heads in (4, 8, 16)) or (
        hidden_size == 2560 and local_heads in (8, 16, 32)
    )


def try_store_mla(module, positions, q, latent, k, batch):
    """Use the physical destination selected by the owner's MLA layer."""
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.mem_cache.memory_pool import (
        KVWriteLoc,
        MLATokenToKVPool,
        maybe_detect_oob,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    rotary = module.rotary_emb
    n, heads = q.shape[:2]
    if not (
        type(rotary) is RotaryEmbedding
        and not rotary.use_fallback_kernel
        and rotary._forward_method == rotary.forward_cuda
        and rotary.head_size == rotary.rotary_dim == 64
        and q.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and (
            (n in (4, 8, 16) and batch.batch_size == 1)
            or (
                2 <= batch.batch_size <= 32
                and n == batch.batch_size * 8
                and heads == module.num_local_heads
                and supports_batched_attention(module.hidden_size, heads)
            )
        )
        and heads in (4, 8, 16, 32)
        and q.shape == (n, heads, 64)
        and latent.shape == (n, 1, 512)
        and k.shape == (n, 1, 64)
        and q.dtype == k.dtype == latent.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == latent.stride(-1) == 1
        and positions.shape == (n,)
        and positions.is_contiguous()
        and positions.dtype in (torch.int64, torch.int32)
        and module.dcp_size == 1
    ):
        return False
    table = rotary.cos_sin_cache
    layer = module.attn_mqa
    route = get_token_to_kv_pool().layer_router.layer(layer.layer_id)
    if not (route.owner or route.plain) or type(route.view) is not MLATokenToKVPool:
        return False
    view = route.view
    loc_info = KVWriteLoc.for_layer(batch, layer)
    loc = loc_info.loc
    out = route.key()
    if not (
        view._write_loc_dcp_span == 1
        and table.dtype == torch.float32
        and table.shape[1:] == (64,)
        and table.is_contiguous()
        and out.dtype == torch.bfloat16
        and out.shape[1:] == (1, 576)
        and out.is_contiguous()
        and loc.shape == (n,)
        and loc.is_contiguous()
        and loc.dtype in (torch.int32, torch.int64)
        and q.device
        == k.device
        == latent.device
        == table.device
        == out.device
        == loc.device
        == positions.device
    ):
        return False
    from sglang.kernels.ops.attention.llada3_mla import rope_store

    view._check_physical_write_loc(loc_info, "LLaDA3 MLA")
    maybe_detect_oob(loc, 0, view.size + view.page_size, "LLaDA3 MLA")
    rope_store(q, k, latent, table, positions, loc, out, neox=rotary.is_neox_style)
    return True


def try_terminal_prefill(attn, q, k, v, batch, gate):
    """Compute the last FA3 query tile after one-shot MLA stored all KV rows."""
    from sglang.srt.model_executor.forward_mode import ForwardMode

    n = q.shape[0]
    if not (
        n >= 4096
        and batch.batch_size == 1
        and batch.forward_mode == ForwardMode.EXTEND
        and batch.extend_seq_lens_cpu == [n]
        and batch.seq_lens_sum == k.shape[0] == v.shape[0]
        and not batch.return_logprob
        and not batch.capture_hidden_mode
        and not batch.return_hidden_states_before_norm
        and not batch.return_pooled_hidden_states
        and not batch.is_prefill_only
        and not batch.is_llada3_preview
        and not batch.is_llada3_cache_only
        and batch.mamba_track_mask is None
        and not batch.contains_mm_inputs()
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    ):
        return None

    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func

    # FA3's bottom-right causal mask aligns the final queries with the end
    # of the full prefix, even when the one-shot KV includes a Radix hit.
    tail = 256
    total = k.shape[0]
    q_ptr = torch.arange(0, tail + 1, tail, device=q.device, dtype=torch.int32)
    k_ptr = torch.arange(0, total + 1, total, device=q.device, dtype=torch.int32)
    result = flash_attn_varlen_func(
        q=q[-tail:],
        k=k,
        v=v,
        cu_seqlens_q=q_ptr,
        cu_seqlens_k=k_ptr,
        max_seqlen_q=tail,
        max_seqlen_k=total,
        softmax_scale=attn.attn_mha.scaling,
        causal=True,
    ).reshape(tail, -1)
    if gate is not None:
        result = attn._apply_gated(result, gate[-tail:])
    projected, _ = attn.o_proj(result)
    # Preserve the row layout expected by the pending residual and TP sum.
    # Only the last logits are consumed, with no subsequent attention layer.
    return F.pad(projected, (0, 0, n - tail, 0))
