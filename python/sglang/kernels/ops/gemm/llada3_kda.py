# SPDX-License-Identifier: Apache-2.0
"""Local Air TP4 KDA output projection for sampled B16 and its narrow Verify graphs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _llada3_air_kda_linear(X, W, Y, M: tl.constexpr):
    # Each CTA owns 32 output columns and the entire K reduction. Repeat
    # narrow rows in registers to fill the MMA tile without padded storage.
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * 32 + tl.arange(0, 32)
    acc = tl.full((16, 32), 0.0, tl.float32)
    for i in range(8):
        k = i * 128 + tl.arange(0, 128)
        x = tl.load(X + (rows % M)[:, None] * 1024 + k[None, :])
        w = tl.load(W + cols[:, None] * 1024 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    tl.store(Y + rows[:, None] * 2560 + cols[None, :], acc, rows[:, None] < M)


def try_air_kda_linear(x, weight):
    """Return None on unvalidated shapes, dtypes and targets."""
    if not (
        x.ndim == 2
        and x.shape[0] in (4, 8, 16)
        and x.shape[1] == 1024
        and weight.shape == (2560, 1024)
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.is_cuda
        and torch.version.cuda is not None
        and triton.__version__ == "3.9.0"
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    ):
        return None
    m = x.shape[0]
    out = x.new_empty((m, 2560))
    _llada3_air_kda_linear[(80,)](
        x, weight, out, m, num_warps=4 if m == 16 else 2, num_stages=6
    )
    return out
