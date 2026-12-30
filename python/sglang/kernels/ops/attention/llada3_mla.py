# SPDX-License-Identifier: Apache-2.0
"""FA3 reads the split query directly. Rotate Q and write both MLA cache slices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _llada3_rope_store(
    Q,
    K,
    Latent,
    CosSin,
    Positions,
    Loc,
    Out,
    Capacity,
    NHEAD: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    KS: tl.constexpr,
    LS: tl.constexpr,
    NEOX: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    i = tl.arange(0, 32)
    table = CosSin + tl.load(Positions + t).to(tl.int64) * 64
    c = tl.load(table + i)
    s = tl.load(table + i + 32)
    if h == NHEAD:
        row = tl.load(Loc + t).to(tl.int64)
        if (row < 0) | (row >= Capacity):
            tl.inline_asm_elementwise(
                "trap; mov.b32 $0, $1;",
                constraints="=r,r",
                args=[row.to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            return
        src = K + t * KS
        dst = Out + row * 576
        cols = tl.arange(0, 512)
        tl.store(dst + cols, tl.load(Latent + t * LS + cols))
        dst += 512
    else:
        src = Q + t * QS + h * QH
        dst = src
    lo = i if NEOX else 2 * i
    hi = i + 32 if NEOX else 2 * i + 1
    x = tl.load(src + lo).to(tl.float32)
    y = tl.load(src + hi).to(tl.float32)
    tl.store(dst + lo, tl.fma(x, c, -(y * s)))
    tl.store(dst + hi, tl.fma(y, c, x * s))


def rope_store(q, k, latent, table, positions, loc, out, *, neox):
    """Rotate the query in place. Store the rotated key beside its latent."""
    rows, heads, _ = q.shape
    _llada3_rope_store[(heads + 1, rows)](
        q,
        k,
        latent,
        table,
        positions,
        loc,
        out,
        out.size(0),
        heads,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        latent.stride(0),
        neox,
        num_warps=1,
        enable_fp_fusion=False,
    )


@triton.jit
def _expand_gate(A, W, G, Y, M: tl.constexpr, HEADS: tl.constexpr):
    # One warp per head and 16 output columns. Keep the contiguous K order
    # of the original BMM. Split-K changes the final BF16 rounding.
    pid = tl.program_id(0)
    h = pid // 8
    n = pid % 8 * 16 + tl.arange(0, 16)
    m = tl.arange(0, 16)
    k = tl.arange(0, 128)
    # The model supplies the already rounded BF16 sigmoid.
    scale = tl.load(G + m * HEADS + h, m < M, 0.0)
    acc = tl.full((16, 16), 0.0, tl.float32)
    for j in tl.static_range(4):
        kk = j * 128 + k
        x = tl.load(
            A + (m[:, None] * HEADS + h) * 512 + kk[None, :], m[:, None] < M, 0.0
        )
        w = tl.load(W + (h * 128 + n[:, None]) * 512 + kk[None, :])
        acc = tl.dot(w, tl.trans(x), acc)
    v = tl.trans(acc).to(tl.bfloat16)
    tl.store(
        Y + (m[:, None] * HEADS + h) * 128 + n[None, :],
        v * scale[:, None],
        m[:, None] < M,
    )


def try_expand_gate(value, w_vc, gate):
    """Fuse absorbed V projection and BF16 gate for the measured layout."""
    if value.ndim != 3:
        return None
    m, heads = value.shape[:2]
    if not (
        heads in (4, 8, 16, 32)
        and m in (4, 8, 16)
        and value.shape == (m, heads, 512)
        and value.is_contiguous()
        and gate.shape == (m, heads)
        and gate.is_contiguous()
        and w_vc.shape == (heads, 512, 128)
        and w_vc.stride() == (65536, 1, 512)
        and value.dtype == w_vc.dtype == gate.dtype == torch.bfloat16
        and gate.device == value.device == w_vc.device
        and gate.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(gate.device) == (9, 0)
    ):
        return None
    y = value.new_empty((m, heads, 128))
    _expand_gate[(heads * 8,)](
        value, w_vc, gate, y, m, heads, num_warps=1, num_stages=1
    )
    return y
