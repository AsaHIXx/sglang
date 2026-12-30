# SPDX-License-Identifier: Apache-2.0
"""Tiny LLaDA3 router for B8 batches and B16 draft/verify graphs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _llada3_fp64_gate_kernel(
    X,
    Weight,
    Scores,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    experts = tl.program_id(1) * 2 + tl.arange(0, 2)
    cols = tl.arange(0, BLOCK_K)
    # Convert activations on load. Keep both the products and the reduction
    # in FP64, rounding only the final router logits to FP32 before top-k.
    acc = tl.full((BLOCK_M, 2, BLOCK_K), 0.0, tl.float64)
    for start in tl.static_range(0, 1536, BLOCK_K):
        x = tl.load(X + rows[:, None] * 1536 + start + cols[None, :])
        w = tl.load(Weight + experts[:, None] * 1536 + start + cols[None, :])
        acc += x[:, None, :].to(tl.float64) * w[None, :, :]
    logits = tl.sum(acc, axis=2)
    tl.store(Scores + rows[:, None] * 128 + experts[None, :], logits.to(tl.float32))


def maybe_llada3_fp64_router(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor | None:
    """Return None for an unsupported layout so the native FP64 gate runs."""
    if not (
        hidden_states.ndim == 2
        and (hidden_states.shape[0] == 4 or hidden_states.shape[0] in range(8, 257, 8))
        and hidden_states.shape[1] == 1536
        and weight.shape == (128, 1536)
        and hidden_states.dtype == torch.bfloat16
        and weight.dtype == torch.float64
        and hidden_states.is_contiguous()
        and weight.is_contiguous()
        and hidden_states.is_cuda
        and hidden_states.device == weight.device
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(hidden_states.device) == (9, 0)
    ):
        return None
    rows = hidden_states.shape[0]
    # Keep the B16 reduction layout. The batched B8 router amortizes the
    # expert loads across more rows as the number of active blocks grows.
    block_m, block_k = (4, 256) if rows == 16 else (1, 128)
    if rows > 16:
        block_m = 4 if rows <= 40 else 8
    scores = hidden_states.new_empty((rows, 128), dtype=torch.float32)
    _llada3_fp64_gate_kernel[(rows // block_m, 64)](
        hidden_states, weight, scores, block_m, block_k, num_warps=8
    )
    return scores
