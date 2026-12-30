"""Fixed-block decoding for bidirectional Bailing KDA exports."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm, DllmRunOutput
from sglang.srt.dllm.config import DllmConfig, resolved_algorithm_config
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode


# Limit each int64 vocabulary sort to 64 MiB, independent of the largest
# captured batch. The native graph runner already shares its logits buffer.
_PREVIEW_ELEMENTS = 8 * 1024 * 1024


def _sample_preview(logits, info):
    """Draw once in request order, bound scratch and score the TP-agreed IDs."""
    from sglang.srt.distributed import get_tp_group, model_parallel_is_initialized
    from sglang.srt.speculative.llada3_sampling import filtered

    bs, width, vocab = logits.shape
    draws = torch.rand((bs, width), device=logits.device)
    # Keep complete canvases together, including the final short batch.
    chunk = max(1, _PREVIEW_ELEMENTS // (width * vocab))
    if bs <= chunk:
        dist = filtered(logits, info)
        ids = dist.sample(draws)
        valid = dist.weights[..., 0].isfinite()
        del dist
    else:
        ids = torch.empty_like(draws, dtype=torch.long)
        valid = torch.empty_like(draws, dtype=torch.bool)
        for start in range(0, bs, chunk):
            rows = slice(start, start + chunk)
            filters = replace(
                info,
                temperatures=info.temperatures[rows],
                top_ks=info.top_ks[rows],
                top_ps=info.top_ps[rows],
            )
            dist = filtered(logits[rows], filters)
            ids[rows] = dist.sample(draws[rows])
            valid[rows] = dist.weights[..., 0].isfinite()
            del dist
    if model_parallel_is_initialized():
        get_tp_group().broadcast(ids, src=0)
    # Confidence is untempered and uses the broadcast token, not the local draw.
    for start in range(0, bs, chunk):
        rows = slice(start, start + chunk)
        draws[rows] = (
            logits[rows]
            .float()
            .softmax(-1)
            .gather(-1, ids[rows].unsqueeze(-1))
            .squeeze(-1)
        )
    return ids.flatten(), draws.flatten(), (valid & draws.isfinite()).flatten()


@dataclass
class _PriorHistory:
    ids: torch.Tensor
    stats: torch.Tensor


class LLaDA3LowConfidence(DllmAlgorithm):
    """Denoise a response-only canvas. Only context passes advance KDA state."""

    supported_architectures = ("BailingMoeV3ForCausalLM",)
    requires_separate_context_encoding = True
    required_attention_backend = "fa3"
    supported_attention_backends = ("fa3",)

    @classmethod
    def configure_server_args(cls, server_args):
        cfg = resolving_view(server_args)
        if cfg.device != "cuda" or any(
            size != 1
            for size in (
                cfg.pp_size,
                cfg.dp_size,
                cfg.ep_size,
                cfg.attn_cp_size,
                cfg.dcp_size,
            )
        ):
            raise ValueError("LLaDA3 BD requires CUDA with tensor parallelism only")
        options = resolved_algorithm_config(cfg)
        # Only the read-only fixed-width canvas uses the decode runner. The
        # causal context pass (including Clean) always plans in eager mode.
        graph = with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        )
        if not cls._preview_graph_enabled(options):
            graph = with_phase(graph, Phase.DECODE, backend=Backend.DISABLED)
        elif graph.decode.backend != Backend.DISABLED:
            if graph.decode.backend != Backend.FULL or cfg.tp_size not in (1, 2, 4, 8):
                raise ValueError(
                    "LLaDA3 BD preview graphs require full decode and TP1, TP2, TP4 or TP8"
                )
            if cfg.speculative_algorithm is not None or cfg.enable_two_batch_overlap:
                raise ValueError(
                    "LLaDA3 BD preview graphs cannot use speculative decoding or two-batch overlap"
                )
        declare_resolution(server_args, cls.__name__, cuda_graph_config=graph)

    @staticmethod
    def _preview_graph_enabled(options):
        enabled = options.get("preview_cuda_graph", False)
        if not isinstance(enabled, bool):
            raise ValueError("preview_cuda_graph must be a boolean")
        if enabled and options.get("position_selection", "confidence") != "confidence":
            raise ValueError("LLaDA3 BD preview graphs require confidence selection")
        return enabled

    @staticmethod
    def can_replay_preview(batch, width):
        return (
            batch.forward_mode.is_dllm_extend()
            and batch.is_llada3_preview
            and batch.batch_size > 0
            and batch.input_embeds is None
            and batch.input_ids.numel() == batch.batch_size * width
            and batch.mamba_cow_dst_indices is None
            and batch.extend_seq_lens_cpu == [width] * batch.batch_size
            and batch.capture_hidden_mode in (None, CaptureHiddenMode.NULL)
            and batch.mamba_track_indices is None
            and batch.mamba_track_mask is None
            # Decode graph replay bypasses the eager runner's deferred state
            # initialization. Let it resolve the prefix on the first preview.
            and batch.mamba_cow_src_indices is None
            and batch.mamba_clear_indices is None
        )

    @staticmethod
    def prepare_preview_capture(batch, width):
        # Keep the fixed-width preview bidirectional and read-only. Only
        # the separate causal EXTEND pass owns checkpoint publication.
        batch.is_llada3_preview = True
        batch.llada3_preview_single_split = True
        batch.extend_seq_lens_cpu = [width] * batch.batch_size
        batch.extend_num_tokens = width * batch.batch_size
        batch.mamba_track_indices = None
        batch.mamba_track_mask = None

    @classmethod
    def validate_request(cls, req):
        if error := super().validate_request(req):
            return error
        sp = req.sampling_params
        if sp.min_p or sp.sampling_seed is not None or sp.watermark is not None:
            return "LLaDA3 BD does not support min_p, per-request seeds or watermarking"
        if req.return_logprob or req.custom_logit_processor or sp.logit_bias:
            return "LLaDA3LowConfidence does not support logprobs or logit processors"
        if any(
            getattr(sp, k) is not None
            for k in ("json_schema", "regex", "ebnf", "structural_tag")
        ):
            return "LLaDA3LowConfidence does not support constrained generation"
        return None

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        options = config.algorithm_config
        unknown = options.keys() - {
            "block_size",
            "threshold",
            "maximum_unroll",
            "greedy_sample",
            "cache_only_clean",
            "preview_cuda_graph",
            "reuse_preview_metadata",
            "ema_prefix",
            "ema_raw_floor",
            "ema_floor",
            "position_selection",
            "prior_max_reveal",
            "prior_ema_floor",
            "prior_ema_raw_floor",
            "prior_ema_min_streak",
        }
        if unknown:
            raise ValueError(f"Unsupported LLaDA3 BD options: {sorted(unknown)}")
        self.threshold = options.get("threshold", 0.95)
        self.max_rounds = options.get("maximum_unroll", self.block_size)
        if type(self.threshold) not in (int, float) or not 0 <= self.threshold <= 1:
            raise ValueError("LLaDA3 threshold must be in [0, 1]")
        if (
            type(self.max_rounds) is not int
            or not 1 <= self.max_rounds <= self.block_size
        ):
            raise ValueError("LLaDA3 maximum_unroll must be in [1, block_size]")

        self.preview_graph = self._preview_graph_enabled(options)
        self.fused_greedy = options.get("greedy_sample", False)
        self.cache_only_clean = options.get("cache_only_clean", False)
        self.reuse_preview_metadata = options.get("reuse_preview_metadata", False)
        if not isinstance(self.reuse_preview_metadata, bool):
            raise ValueError("reuse_preview_metadata must be a boolean")
        # In graph mode the native loop marks only a successful graph plan.
        # An eager first pass may clear pending COW and enable replay next round.
        self.reuse_forward_metadata = self.preview_graph and self.reuse_preview_metadata
        if not isinstance(self.cache_only_clean, bool):
            raise ValueError("cache_only_clean must be a boolean")
        self.ema = None
        self.selection = options.get("position_selection", "confidence")
        if not isinstance(self.fused_greedy, bool) or not isinstance(
            options.get("ema_prefix", False), bool
        ):
            raise ValueError("greedy_sample and ema_prefix must be booleans")
        if self.selection not in (
            "confidence",
            "soldiff-prior-top1",
            "soldiff-prior-prefix",
            "soldiff-prior-ema",
        ):
            raise ValueError("Unknown LLaDA3 position_selection")
        if self.selection != "confidence":
            if self.max_rounds != self.block_size or options.get("ema_prefix"):
                raise ValueError(
                    "SolDiff requires a full block budget without ema_prefix"
                )
            self.max_reveal = options.get("prior_max_reveal", self.block_size)
            self.raw_floor = options.get("prior_ema_raw_floor", 0.90)
            self.ema_floor = options.get("prior_ema_floor", 0.90)
            self.min_streak = options.get("prior_ema_min_streak", 2)
            if (
                type(self.max_reveal) is not int
                or not 1 <= self.max_reveal <= self.block_size
            ):
                raise ValueError("prior_max_reveal must fit the block")
            if self.selection == "soldiff-prior-ema" and not (
                0 <= self.raw_floor <= self.ema_floor <= self.threshold <= 1
                and type(self.min_streak) is int
                and self.min_streak >= 1
            ):
                raise ValueError("Invalid SolDiff EMA gates")
        elif options.get("ema_prefix"):
            from sglang.srt.dllm.llada3_ema import Config, load_risk

            if (self.block_size, self.max_rounds, self.threshold) != (32, 32, 0.95):
                raise ValueError(
                    "LLaDA3 EMA requires B32, 32 previews and threshold 0.95"
                )
            self.ema = Config(
                self.mask_id,
                raw_floor=options.get("ema_raw_floor", 0.90),
                ema_floor=options.get("ema_floor", 0.90),
            )
            self.risk = load_risk()

    def run(
        self, model_runner, forward_batch: ForwardBatch, algo_states=None
    ) -> DllmRunOutput:
        if not forward_batch.forward_mode.is_dllm_extend():
            # Only the next bidirectional canvas supplies token predictions.
            # Leave all causal layers, cache writes and deferred Mamba COW intact.
            if (
                self.cache_only_clean
                and forward_batch.forward_mode == ForwardMode.EXTEND
                and not forward_batch.return_logprob
                and forward_batch.capture_hidden_mode in (None, CaptureHiddenMode.NULL)
                and not forward_batch.return_hidden_states_before_norm
                and not forward_batch.return_pooled_hidden_states
                and not forward_batch.defer_logits_to_eager
                and forward_batch.token_indices_to_pool is None
                and forward_batch.multi_item_delimiter_indices is None
            ):
                forward_batch.is_llada3_cache_only = True
                try:
                    out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
                finally:
                    forward_batch.is_llada3_cache_only = False
            else:
                out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], None, None, out.can_run_graph

        # Separate context encoding reserves a private, initially zero-filled
        # canvas. The scheduler discards its KV and re-encodes committed IDs
        # causally on the next context pass. Never checkpoint a preview.
        batch = copy(forward_batch)
        batch.llada3_preview_single_split = self.preview_graph
        if self.selection != "confidence":
            batch.capture_hidden_mode = CaptureHiddenMode.FULL
        batch.is_llada3_preview = True
        batch.mamba_track_indices = None
        batch.mamba_track_mask = None
        batch.mamba_track_seqlens = None
        batch.mamba_prefill_track_mask_cpu = None
        batch.mamba_track_seqlens_cpu = None
        return super().run(model_runner, batch, algo_states)

    def _block_start_list(self, forward_batch):
        # The prompt has already been encoded. Even a literal prompt mask
        # cannot occupy a slot of this response-only block.
        return [0] * forward_batch.batch_size

    def init_step_state(self, forward_batch):
        if self.ema is not None:
            from sglang.srt.dllm.llada3_ema import EMAPrefix

            return [
                EMAPrefix(self.ema, self.risk) for _ in range(forward_batch.batch_size)
            ]
        return [0] * forward_batch.batch_size

    def prepare_inputs(self, model_runner, forward_batch, states):
        # FDFO may mix fresh canvases with partially resolved, reordered rows.
        blocks = forward_batch.input_ids.view(-1, self.block_size)
        if self.ema is not None:
            states = [controller.version + 1 for controller in states]
        if not any(states):
            blocks.fill_(self.mask_id)
        elif 0 in states:
            for row, step in enumerate(states):
                if step == 0:
                    blocks[row].fill_(self.mask_id)
        elif (
            self.reuse_preview_metadata
            and not self.reuse_forward_metadata
            and not self.fdfo
            and forward_batch.global_num_tokens_cpu is None
            and not forward_batch.forward_metadata_ready
        ):
            # Later previews of this synchronous canvas change only token IDs.
            # FA3 reads the same page table, KDA reads the same causal slots.
            # The mark belongs to run()'s private copy, never to a resumed row.
            forward_batch.mark_forward_metadata_ready(replan_equivalent=True)

    def _step_from_output(self, model_runner, forward_batch, output, states):
        prior = None
        if self.selection != "confidence":
            if output.hidden_states is None:
                raise RuntimeError(
                    "SolDiff requires the preview's post-norm hidden states"
                )
            prior = model_runner.model.p_head(output.hidden_states)
        return self.step(forward_batch, output.full_logits, states, prior=prior)

    def step(self, forward_batch, full_logits, states, *, prior=None):
        blocks = forward_batch.input_ids.view(-1, self.block_size)
        if (
            full_logits is None
            or full_logits.ndim != 2
            or full_logits.shape[0] != blocks.numel()
        ):
            raise RuntimeError("LLaDA3 preview requires one logit row per position")

        info = getattr(forward_batch, "sampling_info", None)
        sampled = info is not None and not info.facts.all_greedy
        confidence = None
        if sampled:
            ids, confidence, valid = _sample_preview(
                full_logits.view(*blocks.shape, -1), info
            )
        elif self.fused_greedy and full_logits.is_cuda and full_logits.is_contiguous():
            from sglang.kernels.ops.sampling.llada3_bd import greedy_sample

            ids, confidence = greedy_sample(full_logits)
            valid = confidence.isfinite()
        else:
            scores, ids = full_logits.max(-1)
            valid = scores.isfinite()
        if self.ema is not None or self.selection != "confidence":
            if confidence is None and self.selection != "soldiff-prior-top1":
                confidence = (
                    full_logits.float().softmax(-1).gather(1, ids[:, None]).flatten()
                )
            if self.ema is not None:
                return self._ema_step(blocks, ids, confidence, valid, states)
            return self._prior_step(blocks, ids, prior, confidence, valid, states)
        masked = blocks.eq(self.mask_id)
        next_steps = [step + 1 for step in states]
        if min(next_steps) >= self.max_rounds:
            take = masked
        else:
            # Keep the reference softmax rounding at the reveal threshold.
            if confidence is None:
                confidence = full_logits.softmax(-1).gather(1, ids[:, None])
            confidence = confidence.view_as(blocks)
            confidence.masked_fill_(~masked, -torch.inf)
            take = confidence > self.threshold
            # If no position passes, still resolve the best masked position.
            take.scatter_(1, confidence.argmax(1, keepdim=True), True)
            for row, step in enumerate(next_steps):
                if step >= self.max_rounds:
                    take[row].fill_(True)
            take &= masked

        next_ids = torch.where(take, ids.view_as(blocks), blocks)
        # Collect validation and per-row completion in one host transfer.
        valid, *done = torch.cat(
            (
                valid.all().view(1),
                next_ids.ne(self.mask_id).all(dim=1),
            )
        ).tolist()
        if not valid:
            raise RuntimeError("LLaDA3 preview produced invalid logits")
        if any(
            step >= self.max_rounds and not ready
            for step, ready in zip(next_steps, done)
        ):
            raise RuntimeError("LLaDA3 preview predicted a mask on the final step")
        states[:] = next_steps
        blocks.copy_(next_ids)
        return done

    def _ema_step(self, blocks, ids, confidence, valid, states):
        # Validate the whole batch before advancing any controller. Keep IDs
        # exact and include the validity flag in the same host transfer.
        ok = (valid & ids.ne(self.mask_id)).all().view(1)
        host = torch.cat((ids.double(), confidence, ok)).tolist()
        if not host[-1]:
            raise RuntimeError("LLaDA3 preview produced invalid logits")
        count = blocks.numel()
        done = []
        for row, controller in enumerate(states):
            start = controller.expected_frontier or 0
            if start < self.block_size:
                offset = row * self.block_size
                stop = offset + self.block_size
                words = host[offset:stop]
                probs = host[count + offset : count + stop]
                event = controller.step(
                    words,
                    probs,
                    range(start, self.block_size),
                    context_version=controller.version + 1,
                )
                end = event["positions"][-1] + 1
                blocks[row, start:end].copy_(ids.view_as(blocks)[row, start:end])
            done.append(controller.expected_frontier == self.block_size)
        return done

    def _prior_step(self, blocks, ids, prior, confidence, valid, states):
        if prior is None or prior.numel() != blocks.numel():
            raise ValueError("SolDiff requires one prior score per position")
        active = blocks.eq(self.mask_id)
        ids = ids.view_as(blocks)
        scores = prior.view_as(blocks).float()
        valid = scores.isfinite() & valid.view_as(blocks) & ids.ne(self.mask_id)
        scores = scores.masked_fill(~active, -torch.inf)
        history = None
        if self.selection == "soldiff-prior-top1":
            selected = torch.zeros_like(active).scatter_(
                1, scores.argmax(1, keepdim=True), True
            )
        else:
            confidence = confidence.view_as(blocks)
            valid &= (confidence >= 0) & (confidence <= 1)
            eligible = confidence >= self.threshold
            if self.selection == "soldiff-prior-ema":
                # Track by request. FDFO can compact or reorder rows each step.
                old_ids = torch.full_like(ids, -1)
                stats = confidence.new_zeros((4, *blocks.shape))
                for row, state in enumerate(states):
                    if isinstance(state, _PriorHistory):
                        old_ids[row].copy_(state.ids)
                        stats[:, row].copy_(state.stats)
                same = ids == old_ids
                fast = torch.where(
                    same, 0.50 * stats[0] + 0.50 * confidence, confidence
                )
                slow = torch.where(
                    same, 0.85 * stats[1] + 0.15 * confidence, confidence
                )
                streak = torch.where(same, stats[2] + 1, 1.0)
                eligible |= (
                    (confidence >= self.raw_floor)
                    & (torch.minimum(fast, slow) >= self.ema_floor)
                    & (streak >= self.min_streak)
                    & (~same | (stats[3] - confidence <= 0.02))
                )
                history = torch.stack((fast, slow, streak, confidence))
            order = scores.argsort(dim=-1, descending=True, stable=True)
            rank = torch.arange(self.block_size, device=blocks.device)
            prefix = (eligible & active).gather(1, order).int().cumprod(1).bool()
            selected = torch.zeros_like(active).scatter_(
                1, order, (prefix | (rank == 0)) & (rank < self.max_reveal)
            )
        chosen = torch.where(active & selected, ids, blocks)
        ok, *done = torch.cat(
            ((~active | valid).all().view(1), chosen.ne(self.mask_id).all(1))
        ).tolist()
        if not ok:
            raise RuntimeError("Invalid SolDiff prior or token proposal")
        blocks.copy_(chosen)
        states[:] = [
            1 if history is None else _PriorHistory(ids[i], history[:, i])
            for i in range(len(states))
        ]
        return done


Algorithm = LLaDA3LowConfidence
