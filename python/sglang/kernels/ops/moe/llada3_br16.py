# SPDX-License-Identifier: Apache-2.0
"""Block routing for bidirectional LLaDA3 previews with a 16-expert shortlist."""

import torch
import triton
import triton.language as tl


@triton.jit
def _llada3_br16(
    Logits, Bias, Weights, Ids, E: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr
):
    # CUDA graph padding may append dummy requests. Each has its own block.
    block_start = tl.program_id(0) // (WIDTH // ROWS) * WIDTH
    rows = block_start + tl.arange(0, WIDTH)
    experts = tl.arange(0, E)
    logits = tl.load(Logits + rows[:, None] * E + experts[None, :])
    bias = tl.load(Bias + experts)
    finite = (tl.abs(logits) < float("inf")) & (tl.abs(bias)[None, :] < float("inf"))
    valid = tl.min(tl.min(finite.to(tl.int32), 0), 0) == 1
    scores = tl.where(finite, tl.sigmoid(logits) + bias[None, :], 0.0)

    # The original proposal uses a score offset at *both* thresholds. Clip
    # ties in expert-ID order and preserve its finite out-of-block sentinel.
    offset = experts.to(tl.float32) * 3e-7
    block = tl.max(scores, 0) - offset
    allowed = block >= tl.min(tl.topk(block, 16), 0)
    allowed = allowed & (tl.cumsum(allowed.to(tl.int32), 0) <= 16)
    if ROWS < WIDTH:
        # Spreading the row sorts across SMs can outweigh
        # repeating the small block reduction. Reload just our rows so the
        # full score matrix is dead before the per-token selection.
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        local = tl.load(Logits + rows[:, None] * E + experts[None, :])
        if E == 128:
            # Match the unsplit preview even when one expert is non-finite.
            finite = (tl.abs(local) < float("inf")) & (
                tl.abs(bias)[None, :] < float("inf")
            )
            scores = tl.where(finite, tl.sigmoid(local) + bias[None, :], 0.0)
        else:
            scores = tl.where(valid, tl.sigmoid(local) + bias[None, :], 0.0)
    ranked = tl.where(allowed[None, :], scores, -10000.0) - offset[None, :]
    chosen = ranked >= tl.min(tl.topk(ranked, 8), 1)[:, None]
    # A missing winner encodes as E. Never pass it to the gather or the
    # expert runner. Invalid inputs poison only their own block's weights.
    winners = tl.topk(tl.where(chosen, E - experts[None, :], 0), 8)
    ids = E - tl.maximum(winners, 1)

    # The bias affects selection only. Normalize unmodified sigmoid scores.
    raw = tl.sigmoid(tl.load(Logits + rows[:, None] * E + ids))
    peak = tl.max(raw, 1)
    safe = peak > 1e-30
    scaled = raw * (1.0 / tl.where(safe, peak, 1.0))[:, None]
    weights = tl.where(safe[:, None], scaled / tl.sum(scaled, 1)[:, None], 0.125)
    out = rows[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(Ids + out, ids)
    tl.store(Weights + out, tl.where(valid & (winners > 0), weights, float("nan")))


def llada3_br16(
    logits: torch.Tensor, bias: torch.Tensor, *, width: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select 16 experts per request, then eight per position within its preview."""
    if not (
        logits.ndim == 2
        and logits.shape[1] in (128, 512)
        and logits.shape[0] > 0
        and width in (8, 16)
        and logits.shape[0] % width == 0
        and bias.shape == (logits.shape[1],)
        and logits.dtype == bias.dtype == torch.float32
        and logits.is_cuda
        and logits.device == bias.device
        and logits.is_contiguous()
        and bias.is_contiguous()
    ):
        raise ValueError("LLaDA3 BR16 requires contiguous FP32 CUDA logits and bias")
    weights = logits.new_empty((logits.shape[0], 8))
    ids = logits.new_empty((logits.shape[0], 8), dtype=torch.int32)
    rows, warps = (2, 8) if logits.shape[1] == 512 else (width, 4)
    if logits.shape == (16, 128) and width == 16:
        rows = 1
    _llada3_br16[(logits.shape[0] // rows,)](
        logits, bias, weights, ids, logits.shape[1], width, rows, num_warps=warps
    )
    return weights, ids
