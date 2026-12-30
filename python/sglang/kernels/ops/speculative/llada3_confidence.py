# SPDX-License-Identifier: Apache-2.0
"""Air TVCE width features for a single sharded B16 preview."""

import triton
import triton.language as tl


@triton.jit
def _air_tvce_confidence(Top1, LogP, Out, STRIDE: tl.constexpr):
    i = tl.arange(0, 8)
    # Only the first eight positions have a filtered native distribution.
    p = tl.load(Top1 + i * STRIDE)
    tl.store(Out, tl.sum(tl.where(i < 4, p, 0.0), 0) / 4.0)
    tl.store(Out + 1, tl.sum(p, 0) / 8.0)

    # Read d9..15 from the global shortlist before any conditional draws.
    offset = (8 + i) * 20
    top = tl.exp(tl.load(LogP + offset, i < 7, other=-float("inf")))
    second = tl.exp(tl.load(LogP + offset + 1, i < 7, other=-float("inf")))
    tl.store(Out + 2, tl.sum(top, 0) / 7.0)
    tl.store(Out + 3, tl.sum(top - second, 0) / 7.0)


def air_tvce_confidence(top1, logp, out):
    """Reduce all four statistics directly into the preview graph's buffer."""
    _air_tvce_confidence[(1,)](top1, logp, out, top1.stride(1), num_warps=1)
