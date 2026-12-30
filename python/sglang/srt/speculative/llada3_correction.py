# SPDX-License-Identifier: Apache-2.0
"""LLaDA3's conditional GRU proposal and TVCE exports.

Only the sampled draft changes. The first proposal is native. Each later
proposal conditions on the token actually drawn from the preceding one.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.ops.speculative.llada3_rejection import POSITION_POWERS
from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE, WIDTHS, is_packed_head
from sglang.srt.speculative.llada3_sampling import Distribution, filtered

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


_POOL = 20
_SUPPORT = 32


def batched_draft_options(width, hidden_size):
    """Native B8 and Tiny R-709 reduce the proposal temperature.

    Air GT-CE and TVCE already calibrate the proposal after filtering.
    """
    if width == 8 and hidden_size != WIDTHS["air"]:
        return dict(position_powers=(1.0,) * 4, temperature_scale=0.75)
    return {}


def _candidates(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the training shortlist and its full-vocabulary log probabilities.

    Each half-vocabulary has 128 interleaved buckets. Only the best two
    entries in each bucket compete for the 20 slots, even on unsharded TP1.
    """
    vocab = logits.size(-1)
    if vocab < 512 or vocab % 256:
        raise ValueError("LLaDA3 needs two equal halves of 128 interleaved buckets")
    scores = logits.float()
    buckets = scores.unflatten(-1, (2, vocab // 256, 128)).clone()
    first = buckets.argmax(-2, keepdim=True)
    buckets.scatter_(-2, first, -torch.inf)
    second = buckets.argmax(-2, keepdim=True)
    # When a bucket has a single finite token at offset zero, argmax on
    # the remaining -inf entries also returns zero. Never duplicate its mass.
    second = torch.where(second == first, 1, second)
    offsets = torch.arange(2, device=scores.device)[:, None] * (vocab // 2)
    offsets = offsets + torch.arange(128, device=scores.device)
    rows = torch.cat((first, second), dim=-2)
    ids = (rows * 128 + offsets[:, None, :]).flatten(-3).sort(-1).values
    values = scores.gather(-1, ids)
    # Resolve equal scores by lower global ID, including at the cutoff.
    order = values.argsort(dim=-1, descending=True, stable=True)[..., :_POOL]
    return ids.gather(-1, order), values.gather(-1, order) - scores.logsumexp(
        -1, keepdim=True
    )


class CorrectionHead(nn.Module):
    """Checkpoint layout shared by Tiny R-709, Air GT-CE and their TVCE heads."""

    def __init__(self, width: int, *, learned_power: bool = False):
        super().__init__()
        self.width = width
        self.gru = nn.GRU(
            2 * width, 512, bias=False, batch_first=True, dtype=torch.float32
        )
        self.gate = nn.Linear(width, 1024, dtype=torch.float32)
        self.key = nn.Linear(width, 1024, bias=False, dtype=torch.float32)
        self.proj = nn.Linear(512, 1024, bias=False, dtype=torch.float32)
        self.strength = nn.Sequential(
            nn.Linear(4, 32, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(32, 1, dtype=torch.float32),
        )
        self.scale_weight = self.preview = None
        if learned_power:
            self.scale_weight = nn.Parameter(torch.zeros(32, dtype=torch.float32))
            self.preview = nn.Parameter(torch.zeros(1, width, dtype=torch.float32))

    def _calibration(self, lp: torch.Tensor, hidden: torch.Tensor):
        # Precompute for every parent rank. The first draw can be outside
        # the shortlist, represented by rank 20 and a log probability of -10.
        prior = F.pad(lp[:, :-1].clamp(-10, 0), (0, 1), value=-10)
        gap = (lp[:, 1:, :1] - lp[:, 1:, 1:2]).clamp(0, 10)
        # The export uses B16 coordinates even for a shorter preview.
        depth = torch.arange(2, lp.size(1) + 1, device=lp.device, dtype=lp.dtype).view(
            1, -1, 1
        )
        rank = torch.arange(_POOL + 1, device=lp.device, dtype=lp.dtype)
        features = torch.stack(
            torch.broadcast_tensors(depth / 15, gap / 10, prior / 10, rank / _POOL),
            dim=-1,
        )
        eta_in, alpha = self._strength_terms(features, hidden)
        return 2 * eta_in.sigmoid(), alpha

    def _strength_terms(self, features, hidden, *, alpha_out=None):
        # Keep the exported FP32 MLP, norm and reduction order for TVCE.
        # The deferred suffix reads alpha from its own persistent buffer.
        shared = self.strength[1](self.strength[0](features))
        eta_in = self.strength[2](shared).squeeze(-1)
        if self.scale_weight is None:
            return eta_in, None
        log_power = (shared * self.scale_weight).sum(-1)
        log_power += F.linear(F.normalize(hidden[:, 1:].float(), dim=-1), self.preview)
        power = log_power.clamp(math.log(0.25), math.log(8))
        return eta_in, torch.exp(power, out=alpha_out)

    @torch.no_grad()
    def draft(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        anchor: torch.Tensor,
        info: SamplingBatchInfo,
        draws: torch.Tensor,
        embedding: Callable[[torch.Tensor], torch.Tensor],
        *,
        position_powers: tuple[float, ...] = POSITION_POWERS,
        temperature_scale: float = 1.0,
        use_triton: bool = True,
        native: Distribution | None = None,
        shortlist: tuple[torch.Tensor, torch.Tensor] | None = None,
        continuation=None,
    ) -> tuple[torch.Tensor, Distribution]:
        """Return the drawn token IDs and their conditional Q for rejection.

        Logits [B,N,V] have already had mask and padding IDs suppressed.
        Hidden states [B,N,D] are the corresponding inputs to the LM head.
        Both exclude the pending token, supplied separately as anchor [B].
        """
        batch, n, vocab = logits.shape
        if native is not None:
            # A full-vocabulary preview can reuse d1 while still computing
            # the trained shortlist here. Shards must supply a global one.
            options = batched_draft_options(n + 1, self.width)
            if (
                shortlist is None and (vocab != native.vocab or n == 7)
            ) or temperature_scale != options.get("temperature_scale", 1.0):
                raise ValueError("Invalid LLaDA3 precomputed correction inputs")
            vocab = native.vocab
        if (
            n not in (7, 15)
            or hidden.shape != (batch, n, self.width)
            or anchor.shape != (batch,)
            or draws.shape != (batch, n)
        ):
            raise ValueError("LLaDA3 Correction Head needs matching B8 or B16 previews")
        if temperature_scale != 1.0:
            info = replace(info, temperatures=info.temperatures * temperature_scale)

        first = (
            filtered(logits[:, :1], info, top_k=_SUPPORT)
            if native is None
            else Distribution(native.weights[:, :1], native.ids[:, :1], vocab)
        )
        parent = first.sample(draws[:, :1]).squeeze(1)
        weights = first.weights.new_zeros((batch, n, _SUPPORT))
        support = first.ids.new_full((batch, n, _SUPPORT), -1)
        weights[:, :1] = first.weights
        support[:, :1] = first.ids

        fused = (
            use_triton
            and logits.is_cuda
            and torch.version.hip is None
            and logits.dtype in (torch.float32, torch.bfloat16)
            and vocab == VOCAB_SIZE
            and logits.stride(-1) == 1
            and torch.cuda.get_device_capability(logits.device)[0] >= 8
        )
        if continuation is not None and not fused:
            raise ValueError(
                "Deferred LLaDA3 correction requires the CUDA proposal kernels"
            )
        if fused:
            from sglang.kernels.ops.speculative import llada3_correction as kernels

            ids, lp = kernels.candidates(logits) if shortlist is None else shortlist
        else:
            ids, lp = _candidates(logits) if shortlist is None else shortlist
        # One embedding call for the whole round, including on TP. No global
        # embedding replica or persistent vocabulary-sized feature tables.
        lookup = torch.cat(
            (anchor.long()[:, None], parent[:, None], ids[:, 1:].flatten(1)), dim=1
        )
        raw = embedding(lookup).bfloat16().float()
        words = raw[:, 2:].unflatten(1, (n - 1, _POOL))
        normalized = words * torch.rsqrt(words.square().mean(-1, keepdim=True) + 1e-5)
        keys = F.linear(normalized.bfloat16(), self.key.weight.bfloat16())
        prepare_tiny = (
            fused
            and self.width == WIDTHS["tiny"]
            and self.scale_weight is None
            and continuation is not None
            and shortlist is None
            and (batch, n) == (1, 15)
            and (
                not torch.distributed.is_initialized()
                or torch.distributed.get_world_size() == 1
            )
        )
        # The TP4 filter emits a global shortlist alongside the local logits.
        # The preparation kernels operate on the 14 x 21 rank features and
        # the 512-wide GRU state, independent of the hidden dimension.
        prepare_air = (
            fused
            and self.width == WIDTHS["air"]
            and self.scale_weight is not None
            and continuation is not None
            and continuation.features.alpha is not None
            and shortlist is not None
            and logits.shape == (1, 15, VOCAB_SIZE // 4)
            and lp.is_contiguous()
            and ids.is_contiguous()
        )
        prepare_batch = (
            fused
            and batch > 1
            and n == 7
            and self.width == WIDTHS["air"]
            and shortlist is not None
            and logits.size(-1) in (VOCAB_SIZE // 2, VOCAB_SIZE // 4)
            and lp.is_contiguous()
            and ids.is_contiguous()
        )
        if prepare_tiny or prepare_air or prepare_batch:
            eta_in, alpha = self._strength_terms(
                kernels.strength_features(lp),
                hidden,
                alpha_out=None if prepare_batch else continuation.features.alpha,
            )
        else:
            eta, alpha = self._calibration(lp, hidden)

        token_weight, context_weight = self.gru.weight_ih_l0.chunk(2, dim=1)
        # R-709 was exported with B16 projection geometry. Running shorter
        # GEMMs can change which BF16 bin a recurrent query rounds into.
        preview = F.pad(hidden, (0, 0, 0, 8)) if n == 7 else hidden
        context = F.linear(F.normalize(preview[:, :-1].float(), dim=-1), context_weight)
        context = context[:, : n - 1].contiguous()
        gate_in = F.linear(
            preview[:, 1:].bfloat16(),
            self.gate.weight.bfloat16(),
            self.gate.bias.bfloat16(),
        )
        proj = self.proj.weight.bfloat16()
        # Zero initial state and no preview context for the pending token.
        if fused:
            # Anchor, first draw and pools for all subsequent possible parents.
            # The final proposal can never be a parent in this round.
            parents = raw[:, :-_POOL]
            inputs = F.linear(parents, token_weight)
            initial = inputs[:, 0]
        else:
            initial = F.linear(raw[:, 0], token_weight)
        if prepare_batch:
            gate, eta, state, rank = kernels.batch_init(
                gate_in, eta_in, inputs, ids, parent
            )
        elif prepare_tiny or prepare_air:
            state, rank = kernels.gate_init(
                gate_in, eta_in, inputs, ids, parent, continuation.features
            )
            gate, eta = continuation.features.gate, continuation.features.eta
        else:
            gate = (gate_in.float().sigmoid() * 2)[:, : n - 1].contiguous()
            _, z, value = initial.chunk(3, -1)
            state = (1 - z.sigmoid()) * value.tanh()
            hit = ids[:, 0] == parent[:, None]
            rank = hit.int().argmax(-1).masked_fill(~hit.any(-1), _POOL)
        if fused:
            features = kernels.CorrectionFeatures(
                inputs, parents.norm(dim=-1), context, gate, keys, ids, lp, eta, alpha
            )
            candidates = kernels.corrected_tokens(
                features,
                state,
                self.gru.weight_hh_l0,
                proj,
                parent,
                rank,
                info,
                draws,
                position_powers,
                weights,
                support,
                continuation,
            )
            return candidates, Distribution(weights, support, vocab)

        tokens = [parent]
        parent_word = raw[:, 1]
        rows = torch.arange(batch, device=logits.device)

        for i in range(1, n):
            # Feed the selected parent and its own preview into the GRU.
            gi = F.linear(parent_word, token_weight)
            gi += context[:, i - 1] * parent_word.norm(dim=-1, keepdim=True)
            ir, iz, inn = gi.chunk(3, -1)
            hr, hz, hn = F.linear(state, self.gru.weight_hh_l0).chunk(3, -1)
            new = (inn + (ir + hr).sigmoid() * hn).tanh()
            state = new + (iz + hz).sigmoid() * (state - new)

            query = (
                F.linear(state.bfloat16(), proj).float() * gate[:, i - 1]
            ).bfloat16()
            delta = (keys[:, i - 1].float() * query.float()[:, None]).sum(-1)
            score = lp[:, i] + eta[rows, i - 1, rank, None] * delta.bfloat16().float()
            local = filtered(score[:, None], info, top_k=_POOL)
            mass = local.weights[:, 0]
            order = local.ids[:, 0]
            if alpha is not None and n == 7:
                power = alpha[rows, i - 1, rank, None]
                mass = (mass / mass.amax(-1, keepdim=True)).pow(power)
                mass = mass / mass.sum(-1, keepdim=True)
            elif alpha is not None:
                # TVCE replaces the fixed power *after* nucleus selection.
                temperature = info.temperatures.reshape(-1, 1)
                scaled = score.gather(1, order) / temperature.masked_fill(
                    temperature == 0, 1
                )
                scaled *= alpha[rows, i - 1, rank, None]
                mass = scaled.masked_fill(mass == 0, -torch.inf).softmax(-1)
            elif (power := position_powers[1 if i == 1 else 2 if i < 4 else 3]) != 1:
                mass = (mass / mass.amax(-1, keepdim=True)).pow(power)
                mass = mass / mass.sum(-1, keepdim=True)

            weights[:, i, :_POOL] = mass
            support[:, i, :_POOL] = ids[:, i].gather(1, order)
            # Sampling a local column also gives the next parent rank and
            # embedding. Store global IDs in Q for alignment with Verify.
            rank = Distribution(mass, order, _POOL).sample(draws[:, i])
            tokens.append(ids[rows, i, rank])
            parent_word = words[rows, i - 1, rank]
        return torch.stack(tokens, dim=1), Distribution(weights, support, vocab)


def load_head(
    model: str, path: str | Path, *, sha256: str, device="cpu", learned_power=False
) -> CorrectionHead:
    """Load registered weights without consuming the server's random stream."""
    if model not in WIDTHS:
        raise ValueError(f"Unsupported LLaDA3 Correction Head model: {model}")
    path = Path(path)
    if model == "air" and learned_power and is_packed_head(path):
        from sglang.srt.speculative.llada3_packed import packed_head, tensor_digest

        state = packed_head(path)
        if tensor_digest(state) != sha256:
            raise ValueError("Packed Air correction head checksum mismatch")
    else:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError(f"Correction head checksum mismatch for {model}")
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
    if learned_power and model == "tiny":
        if state.get("format") != "tiny_joint_v1" or state.get("config") != {
            "pool": _POOL,
            "mode": "post",
            "depth": False,
        }:
            raise ValueError("Expected a Tiny Top-20 post-filter TVCE export")
        state = state["state_dict"]
    for name, param in state.items():
        if (
            not isinstance(param, torch.Tensor)
            or param.dtype != torch.float32
            or not param.isfinite().all()
        ):
            raise ValueError(f"Invalid Correction Head parameter: {name}")
    with torch.device("meta"):
        head = CorrectionHead(WIDTHS[model], learned_power=learned_power)
    head.load_state_dict(state, strict=True, assign=True)
    return head.to(device).eval()
