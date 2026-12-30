"""Greedy IDs and original FP32 confidence without materializing softmax."""

import torch
import triton
import triton.language as tl


@triton.jit
def _greedy_partials(
    logits,
    partials,
    token_ids,
    token_probs,
    vocab_size: tl.constexpr,
    chunks: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    indices = chunk * block + tl.arange(0, block)
    values = tl.load(
        logits + row * vocab_size + indices, indices < vocab_size, other=-float("inf")
    ).to(tl.float32)
    maximum = tl.max(values, 0)
    invalid = (
        tl.sum(((values != values) | (values == float("inf"))).to(tl.int32), 0) > 0
    )
    # Empty masked chunks contribute zero; an entirely masked row fails below.
    normalizer = tl.sum(
        tl.exp(values - tl.where(maximum == -float("inf"), 0.0, maximum)), 0
    )
    normalizer = tl.where(invalid, float("nan"), normalizer)
    index = tl.min(tl.where(values == maximum, indices, 2147483647), 0)
    if chunks == 1:
        tl.store(token_ids + row, index)
        tl.store(
            token_probs + row, tl.where(normalizer > 0, 1.0 / normalizer, float("nan"))
        )
    else:
        offset = 3 * (row * chunks + chunk)
        tl.store(partials + offset, maximum)
        tl.store(partials + offset + 1, normalizer)
        # Preserve the integer index exactly in a single scratch allocation.
        tl.store(partials + offset + 2, index.to(tl.float32, bitcast=True))


@triton.jit
def _greedy_finish(
    partials, token_ids, token_probs, chunks: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    positions = tl.arange(0, block)
    offset = 3 * (row * chunks + positions)
    maxima = tl.load(partials + offset, positions < chunks, other=-float("inf"))
    sums = tl.load(partials + offset + 1, positions < chunks, other=0.0)
    indices = tl.load(partials + offset + 2, positions < chunks, other=0.0).to(
        tl.int32, bitcast=True
    )
    maximum = tl.max(maxima, 0)
    normalizer = tl.sum(sums * tl.exp(maxima - maximum), 0)
    index = tl.min(
        tl.where((positions < chunks) & (maxima == maximum), indices, 2147483647), 0
    )
    tl.store(token_ids + row, index)
    tl.store(
        token_probs + row, tl.where(normalizer > 0, 1.0 / normalizer, float("nan"))
    )


def greedy_sample(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expects a nonempty contiguous CUDA matrix in FP32, FP16, or BF16."""
    if torch.cuda.current_device() != logits.device.index:
        with torch.cuda.device(logits.device):
            return greedy_sample(logits)
    rows, vocab_size = logits.shape
    block = triton.next_power_of_2(vocab_size) if vocab_size <= 32768 else 4096
    chunks = triton.cdiv(vocab_size, block)
    partials = (
        torch.empty((rows, chunks, 3), dtype=torch.float32, device=logits.device)
        if chunks > 1
        else None
    )
    token_ids = torch.empty(rows, dtype=torch.long, device=logits.device)
    token_probs = torch.empty(rows, dtype=torch.float32, device=logits.device)
    _greedy_partials[(rows, chunks)](
        logits, partials, token_ids, token_probs, vocab_size, chunks, block
    )
    if chunks > 1:
        _greedy_finish[(rows,)](
            partials, token_ids, token_probs, chunks, triton.next_power_of_2(chunks)
        )
    return token_ids, token_probs
