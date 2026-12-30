"""Exact LLaDA3 sampling for a linear chain of same-position draft tokens.

The worker stages independent uniforms for draft, acceptance and correction
outside CUDA graphs. TP ranks use the same request seed or share the draws.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


def supports_compact_draft(facts):
    # A full-vocabulary row must not read the 32-entry sampling graph.
    return facts.max_top_k is not None and facts.max_top_k <= 32


class SeededDraws:
    """Position-keyed coins for single-request B16 correction, outside graphs.

    Match the original sampler's absolute block end even when Verify only
    checks a prefix. The prefill draw has its own domain. No discarded early
    draft or unrelated request can advance this sequence.
    """

    def __init__(self, device, width: int):
        self.device = device
        self.width = width
        self._window = None

    @staticmethod
    def _row(seed: int, end: int, width: int) -> list[float]:
        key = ((seed & ((1 << 64) - 1)) << 33) | (end << 1) | (width == 1)
        rng = random.Random(key)
        return [rng.getrandbits(24) * (2.0**-24) for _ in range(2 * width - 1)]

    def draw(self, seed: int, prefix: int, *, prefill: bool = False) -> torch.Tensor:
        end = prefix if prefill else prefix + self.width
        row = self._row(seed, end, 1 if prefill else self.width)
        return torch.tensor([row], dtype=torch.float32, device="cpu").to(
            self.device, non_blocking=True
        )

    def next_round(self, seed: int, prefix: int, advance: torch.Tensor) -> torch.Tensor:
        """Select the next round without waiting for the Verify count on CPU."""
        width = self.width
        end = prefix + width
        key, start, bank = self._window or (None, 0, None)
        if bank is None or key != seed or not 0 <= end - start < 2 * width:
            start = end
            # Keep just three blocks. A full acceptance still fits at the
            # last usable offset, leaving two blocks to amortize each refill.
            rows = [self._row(seed, start + i, width) for i in range(3 * width)]
            bank = torch.tensor(
                rows, dtype=torch.float32, device="cpu", pin_memory=advance.is_cuda
            ).to(self.device, non_blocking=True)
            self._window = (seed, start, bank)
        return bank.narrow(0, end - start, width + 1).index_select(0, advance)


@dataclass(frozen=True)
class Distribution:
    """Normalized weights and their token IDs, both shaped [batch, width, support]."""

    weights: torch.Tensor
    ids: torch.Tensor
    vocab: int

    def sample(self, uniforms: torch.Tensor) -> torch.Tensor:
        return _draw(self.weights, self.ids, uniforms)


def _draw(
    weights: torch.Tensor, ids: torch.Tensor, uniforms: torch.Tensor
) -> torch.Tensor:
    """Inverse CDF for nonnegative weights, including sparse residuals."""
    cdf = weights.cumsum(-1)
    total = cdf[..., -1:]
    index = (cdf <= uniforms.unsqueeze(-1) * total).sum(-1, keepdim=True)
    # Rounding at the right endpoint must never select a trailing zero.
    last = (cdf < total).sum(-1, keepdim=True)
    return ids.gather(-1, torch.minimum(index, last)).squeeze(-1)


def filtered(
    logits: torch.Tensor, info: SamplingBatchInfo, top_k: int | None = None
) -> Distribution:
    """Apply per-request temperature and joint top-k/top-p to [B, W, V] logits.

    The caller masks invalid vocabulary IDs beforehand. Greedy rows have k=1.
    An explicit top_k can reserve a wider support for fixed-size buffers.
    """
    ranked = _ranked(logits, info, top_k)
    if top_k is None and info.facts.max_top_k is None and not info.facts.truncates:
        return ranked
    return _nucleus(ranked, info)


def short_draft_distribution(
    logits: torch.Tensor, info: SamplingBatchInfo
) -> Distribution:
    """Native B8 proposals sharpen only Q. Verify retains the original filters."""
    return filtered(logits, replace(info, temperatures=info.temperatures * 0.75))


def _grouped_b16(logits: torch.Tensor, info: SamplingBatchInfo) -> bool:
    # Only full-vocabulary, sampled B16 graphs on one row. B8, compact
    # vocabulary shards and the general-purpose filters stay independent.
    if not logits.is_cuda or torch.version.cuda is None:
        return False
    from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE

    return (
        logits.shape[0] == 1
        and logits.shape[1] in (4, 8, 16)
        and logits.shape[-1] == VOCAB_SIZE
        and info.facts.max_top_k == 20
        and info.temperatures.dtype == info.top_ps.dtype == torch.float32
        and torch.cuda.get_device_capability(logits.device) == (9, 0)
    )


def _ranked(
    logits: torch.Tensor,
    info: SamplingBatchInfo,
    top_k: int | None,
    *,
    grouped: bool = False,
) -> Distribution:
    if info.facts.need_min_p:
        raise ValueError("LLaDA3 rejection sampling does not support min_p")
    vocab = logits.shape[-1]
    if top_k is None:
        top_k = info.facts.max_top_k
    elif top_k < min(info.facts.max_top_k or vocab, vocab):
        raise ValueError("LLaDA3 support cannot truncate the requested top_k")
    temperatures = info.temperatures.reshape(-1, 1, 1)
    probs = (logits.float() / temperatures.masked_fill(temperatures == 0, 1)).softmax(
        -1
    )
    if top_k is None and not info.facts.truncates:
        ids = torch.arange(vocab, device=logits.device).expand_as(probs)
        return Distribution(probs, ids, vocab)

    k = vocab if top_k is None else min(top_k, vocab)
    if k < vocab and probs.is_cuda and torch.version.cuda is not None:
        from sglang.kernels.ops.speculative.llada3_filter import (
            can_select_top32,
            grouped_top32,
            top32,
        )

        tiled = can_select_top32(probs, k)
    else:
        tiled = False
    if tiled:
        weights, ids = (grouped_top32 if grouped else top32)(probs, k)
    elif k < vocab and probs.is_cuda:
        # Break ties by smaller token ID even at the top-k boundary. Positive
        # FP32 bit patterns sort in numeric order, leaving 32 bits for the ID.
        keys = probs.view(torch.int32).long().bitwise_left_shift_(32)
        keys.sub_(torch.arange(vocab, device=logits.device))
        ids = keys.topk(k, dim=-1).indices
        weights = probs.gather(-1, ids)
    else:
        weights, ids = probs.sort(dim=-1, descending=True, stable=True)
        weights, ids = weights[..., :k], ids[..., :k].contiguous()

    return Distribution(weights, ids, vocab)


def _nucleus(
    ranked: Distribution, info: SamplingBatchInfo, *, grouped: bool = False
) -> Distribution:
    weights, ids, vocab = ranked.weights, ranked.ids, ranked.vocab
    if grouped:
        from sglang.kernels.ops.speculative.llada3_filter import normalize_nucleus

        return Distribution(
            normalize_nucleus(weights, info.top_ks, info.top_ps), ids, vocab
        )
    k = weights.shape[-1]
    ranks = torch.arange(k, device=weights.device)
    keep = ranks < info.top_ks.reshape(-1, 1, 1)
    # Nucleus mass uses the full distribution before top-k renormalization.
    keep = keep & (weights.cumsum(-1) - weights <= info.top_ps.reshape(-1, 1, 1))
    weights = weights.masked_fill(~keep, 0)
    return Distribution(weights / weights.sum(-1, keepdim=True), ids, vocab)


def preview_distributions(
    logits: torch.Tensor, info: SamplingBatchInfo
) -> tuple[Distribution, Distribution]:
    """Share the B16 confidence pass with the first proposal, before top-p.

    Keep the original shapes for the two scans. The FP32 prefix sum of
    one 32-wide row need not round like that of eight 20-wide rows.
    """
    if info.facts.max_top_k != 20:
        raise ValueError("LLaDA3 adaptive preview requires top_k=20")
    grouped = _grouped_b16(logits, info)
    ranked = _ranked(logits, info, 32, grouped=grouped)
    first = Distribution(ranked.weights[:, :1], ranked.ids[:, :1], ranked.vocab)
    raw = Distribution(
        ranked.weights[..., :20].contiguous(), ranked.ids[..., :20], ranked.vocab
    )
    return _nucleus(raw, info, grouped=grouped), _nucleus(first, info, grouped=grouped)


def rejection_accept(
    target: Distribution,
    proposal: Distribution,
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coin: torch.Tensor,
    *,
    last_is_pending: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return accepted counts excluding pending, and the next pending token.

    The [B, N] candidates exclude the anchor. Target has N+1 steps, with the
    last supplying the bonus on full acceptance. In the short W4 policy,
    P has N steps and an accepted last draft becomes the pending token.
    A shorter Verify may consume
    only the first N proposal steps. Invalid rows return -1 and must be dropped.
    """
    batch, n = candidates.shape
    p, q = target.weights, proposal.weights
    if (
        target.vocab != proposal.vocab
        or (last_is_pending and n == 0)
        or p.shape[:2] != (batch, n if last_is_pending else n + 1)
        or q.shape[0] != batch
        or q.shape[1] < n
        or coins.shape != candidates.shape
        or final_coin.shape != (batch,)
    ):
        raise ValueError(
            "Incompatible LLaDA3 target, proposal, candidate or draw dimensions"
        )

    word = candidates.unsqueeze(-1)
    px = (p[:, :n] * (target.ids[:, :n] == word)).sum(-1)
    qx = (q[:, :n] * (proposal.ids[:, :n] == word)).sum(-1)
    passed = coins * qx < px
    accepted = passed.long().cumprod(-1).sum(-1)
    rows = torch.arange(batch, device=p.device)
    next_step = accepted.clamp_max(n - 1) if last_is_pending else accepted
    weights, ids = p[rows, next_step], target.ids[rows, next_step]
    if n:
        # Only the first rejection needs (P-Q)+. Align independently filtered
        # supports by vocabulary ID, even when they differ in width or order.
        step = accepted.clamp_max(n - 1)
        q_ids, q_weights = proposal.ids[rows, step], q[rows, step]
        if max(ids.shape[-1], q_ids.shape[-1]) <= 64:
            match = ids.unsqueeze(-1) == q_ids.unsqueeze(-2)
            aligned = (match * q_weights.unsqueeze(-2)).sum(-1)
        else:
            dense = q.new_zeros((batch, target.vocab))
            aligned = dense.scatter_(1, q_ids, q_weights).gather(1, ids)
        residual = (weights - aligned).clamp_min_(0)
        use_residual = (accepted < n) & (residual.sum(-1) > 0)
        weights = torch.where(use_residual[:, None], residual, weights)

    # All-masked logits make the whole normalized row NaN. A sampled draft
    # token must also have positive probability under its actual proposal.
    valid = p[..., 0].isfinite().all(-1) & (qx > 0).all(-1)
    bonus = _draw(weights, ids, final_coin)
    if last_is_pending:
        bonus = torch.where(accepted == n, candidates[:, -1], bonus)
    return torch.where(valid, next_step, -1), bonus


def verify_proposal(
    logits: torch.Tensor,
    info: SamplingBatchInfo,
    proposal: Distribution,
    candidates: torch.Tensor,
    draws: torch.Tensor,
    *,
    last_is_pending: bool,
    target: Distribution | None = None,
    grouped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share the candidate window and the final independent draw across graph and eager."""
    n = logits.shape[1] - int(not last_is_pending)
    if target is None:
        if grouped and candidates.shape == (1, 15) and _grouped_b16(logits, info):
            target = _nucleus(
                _ranked(logits, info, 20, grouped=True), info, grouped=True
            )
        else:
            target = filtered(logits, info)
    if logits.is_cuda and candidates.shape[1] in (7, 15):
        from sglang.kernels.ops.speculative.llada3_rejection import try_rejection
        from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE

        if (
            target.vocab == proposal.vocab == VOCAB_SIZE
            and target.weights.shape[1] == logits.shape[1]
        ):
            result = try_rejection(target, proposal, candidates, draws, last_is_pending)
            if result is not None:
                return result
    return rejection_accept(
        target,
        proposal,
        candidates[:, :n],
        draws[:, :n],
        draws[:, -1],
        last_is_pending=last_is_pending,
    )


def validate_llada3_request(req):
    """Reject unsupported features before a request can enter a shared batch."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.sampling.penalties import uses_penalty

    sp = req.sampling_params
    supports_seed = False
    if sp.top_k != 1:
        spec = get_spec()
        if not spec.speculative_use_rejection_sampling:
            return "LLADA3 sampling requires --speculative-use-rejection-sampling"
        if spec.llada3_correction_head is not None:
            # A multi-slot service reserves 16 positions even when it must
            # consume a B8 row. Never advertise seeded draws on that path.
            supports_seed = (
                spec.speculative_num_draft_tokens == 16 and not spec.llada3_batch_decode
            )
            if supports_seed and sp.top_k != 20:
                return "LLADA3 single-request correction requires top_k=20"
            if not 2 <= sp.top_k <= 32:
                return "LLADA3 batched correction requires top_k between 2 and 32"
    if sp.watermark is not None:
        return "LLADA3 does not support watermarking"
    if sp.min_p:
        return "LLADA3 does not support min_p"
    if sp.sampling_seed is not None and not supports_seed:
        return "LLADA3 sampling_seed requires sampled B16 correction at BS1"
    if uses_penalty(sp) or sp.logit_bias is not None or req.custom_logit_processor:
        return "LLADA3 does not support penalties, logit bias or custom processors"
    if req.grammar is not None or any(
        getattr(sp, k) is not None
        for k in ("json_schema", "regex", "ebnf", "structural_tag")
    ):
        return "LLADA3 does not support constrained generation"
    if req.return_logprob or req.return_hidden_states_mode.need_capture():
        return "LLADA3 does not support returned logprobs or hidden states"
    return None
