# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 rejection sampling for single-request B16 and batched B8."""

import torch
import triton
import triton.language as tl

# Apply only after filtering, at d1, d2, d3-d4, and d5-d15 respectively.
POSITION_POWERS = (1.0, 1.8, 3.0, 4.0)


@triton.jit
def _calibrated_draft(Q, Ids, Saved, SavedIds, U, Output, Powers: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 32)
    index = r * 32 + j
    p = tl.load(Q + index)
    token = tl.load(Ids + index)
    power = tl.where(
        r == 0,
        Powers[0],
        tl.where(r == 1, Powers[1], tl.where(r < 4, Powers[2], Powers[3])),
    )
    # Scale by the maximum to avoid underflow of the entire row. Preserve
    # exactly zero mass outside the filtered support, including for u == 0.
    z = tl.exp2(tl.log2(p / tl.max(p, 0)) * power)
    w = tl.where(power == 1.0, p, z / tl.sum(z, 0))
    tl.store(Saved + index, w)
    tl.store(SavedIds + index, token)
    cdf = tl.cumsum(w, 0)
    total = tl.max(cdf, 0)
    cutoff = tl.load(U + r) * total
    picked = tl.min(tl.where((cdf > cutoff) & (w > 0), j, 32), 0)
    last = tl.max(tl.where(w > 0, j, 0), 0)
    tl.store(Output + r, tl.load(Ids + r * 32 + tl.minimum(picked, last)))


def calibrated_draft(raw, uniforms, *, weights, ids, candidates) -> None:
    """Sample a native B16 draft and save the identical Q for P/Q and P-Q.

    d1..d7 or d1..d15 exclude the pending token. Short Preview writes only
    the live prefix of the persistent B16 buffers.
    """
    p = raw.weights
    n = p.shape[1]
    if (
        n not in (7, 15)
        or p.shape != (1, n, 32)
        or raw.ids.shape != p.shape
        or uniforms.ndim != 2
        or uniforms.shape[0] != 1
        or uniforms.shape[1] < n
        or weights.shape != (1, 15, 32)
        or ids.shape != weights.shape
        or candidates.shape != (1, 15)
        or not p.dtype == weights.dtype == uniforms.dtype == torch.float32
        or not raw.ids.dtype == ids.dtype == candidates.dtype == torch.long
        or any(
            t.device != p.device for t in (raw.ids, uniforms, weights, ids, candidates)
        )
        or not all(t.is_contiguous() for t in (weights, ids, candidates))
    ):
        raise ValueError("Unexpected LLaDA3 native B16 draft buffers")
    if p.is_cuda and torch.version.cuda is not None:
        _calibrated_draft[(n,)](
            p.contiguous(),
            raw.ids.contiguous(),
            weights,
            ids,
            uniforms.contiguous(),
            candidates,
            POSITION_POWERS,
            num_warps=1,
        )
        return

    a, b, c, d = POSITION_POWERS
    powers = p.new_tensor([a, b, c, c] + [d] * (n - 4)).view(1, n, 1)
    z = (p / p.amax(-1, keepdim=True)).pow(powers)
    q = torch.where(powers == 1, p, z / z.sum(-1, keepdim=True))
    weights[:, :n].copy_(q)
    ids[:, :n].copy_(raw.ids)
    cdf = q.cumsum(-1)
    cutoff = uniforms[:, :n, None] * cdf[..., -1:]
    j = torch.arange(32, device=p.device)
    picked = torch.where((cdf > cutoff) & (q > 0), j, 32).amin(-1, keepdim=True)
    last = torch.where(q > 0, j, 0).amax(-1, keepdim=True)
    candidates[:, :n].copy_(raw.ids.gather(-1, picked.minimum(last)).squeeze(-1))


@triton.jit
def _accept_and_correct(
    P,
    Pid,
    Q,
    Qid,
    X,
    U,
    Count,
    Mass,
    W: tl.constexpr,
    K: tl.constexpr,
    QN: tl.constexpr,
    X_STRIDE: tl.constexpr,
    U_STRIDE: tl.constexpr,
):
    # B8 rows can be slices of the pending-token and shared draw buffers.
    b = tl.program_id(0)
    P += b * W * K
    Pid += b * W * K
    Q += b * QN * 32
    Qid += b * QN * 32
    X += b * X_STRIDE
    U += b * U_STRIDE
    Count += b
    Mass += b * K
    # W4 tests four drafts. W8/W16 reserve the final P row for a bonus.
    # The correction head may leave every Q row beyond N uninitialized.
    N: tl.constexpr = 4 if W == 4 else W - 1
    t = tl.arange(0, W)
    j = tl.arange(0, 32)
    live = t < N
    i = t[:, None] * K + j[None, :]
    k = t[:, None] * 32 + j[None, :]
    p = tl.load(P + i, j[None, :] < K, other=0.0)
    q = tl.load(Q + k, live[:, None], other=0.0)
    pid = tl.load(Pid + i, j[None, :] < K, other=-1)
    qid = tl.load(Qid + k, live[:, None], other=-1)
    word = tl.load(X + t, live, other=-1)
    u = tl.load(U + t, live, other=0.0)
    px = tl.sum(tl.where(pid == word[:, None], p, 0.0), 1)
    qx = tl.sum(tl.where(qid == word[:, None], q, 0.0), 1)
    first = tl.min(tl.where(live & (u * qx >= px), t, N), 0)
    finite = (tl.abs(p) < float("inf")) & (tl.abs(q) < float("inf"))
    valid = tl.min(finite.to(tl.int32)) & tl.min((~live | (qx > 0)).to(tl.int32), 0)
    tl.store(Count, tl.where(valid != 0, first, -1))

    # Only the first rejection needs (P-Q)+. Q is not in target rank order.
    ip = tl.minimum(first, W - 1) * K + j
    iq = tl.minimum(first, N - 1) * 32 + j
    x = tl.load(Pid + ip, j < K, other=-1)
    y = tl.load(Qid + iq)
    pw = tl.load(P + ip, j < K, other=0.0)
    qw = tl.load(Q + iq)
    aligned = tl.sum(tl.where(x[:, None] == y[None, :], qw[None, :], 0.0), 1)
    residual = tl.maximum(pw - aligned, 0.0)
    use_residual = (first < N) & (tl.max(residual, 0) > 0.0)
    tl.store(Mass + j, tl.where(use_residual, residual, pw), j < K)


@triton.jit
def _draw_bonus(
    Cdf,
    Pid,
    X,
    U,
    Count,
    Bonus,
    W: tl.constexpr,
    K: tl.constexpr,
    QN: tl.constexpr,
    U_STRIDE: tl.constexpr,
):
    b = tl.program_id(0)
    Cdf += b * K
    Pid += b * W * K
    U += b * U_STRIDE
    Count += b
    Bonus += b
    j = tl.arange(0, 32)
    cdf = tl.load(Cdf + j, j < K, other=float("inf"))
    total = tl.load(Cdf + K - 1)
    cutoff = tl.load(U + QN) * total
    index = tl.sum(((j < K) & (cdf <= cutoff)).to(tl.int32), 0)
    last = tl.sum(((j < K) & (cdf < total)).to(tl.int32), 0)
    count = tl.load(Count)
    row = tl.maximum(0, tl.minimum(count, W - 1))
    token = tl.load(Pid + row * K + tl.minimum(index, last))
    if W == 4:
        # A full short verification leaves d4 pending, without a fifth P row.
        token = tl.where(count == 4, tl.load(X + 3), token)
        tl.store(Count, tl.minimum(count, 3))
    tl.store(Bonus, token)


def try_rejection(
    target,
    proposal,
    candidates: torch.Tensor,
    draws: torch.Tensor,
    last_is_pending: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    p, q = target.weights, proposal.weights
    bs, width, k = p.shape
    # B16 short verification also has W8, but it keeps the full 15-row Q
    # and uses the final coin at offset 15. B8 uses seven proposals.
    qn = q.shape[1]
    b8 = qn == 7 and width == 8 and k == 32
    b16 = bs == 1 and qn == 15 and width in (4, 8, 16) and k in (20, 32)
    if (
        not (b8 or b16)
        or bs == 0
        or last_is_pending != (width == 4)
        or q.shape != (bs, qn, 32)
        or target.ids.shape != p.shape
        or proposal.ids.shape != q.shape
        or candidates.shape != (bs, qn)
        or draws.shape != (bs, qn + 1)
        or candidates.stride(1) != 1
        or draws.stride(1) != 1
        or candidates.device != p.device
        or draws.device != p.device
        or not p.dtype == q.dtype == draws.dtype == torch.float32
        or not target.ids.dtype == proposal.ids.dtype == candidates.dtype == torch.long
        or not all(
            x.is_contiguous() and x.device == p.device
            for x in (p, q, target.ids, proposal.ids)
        )
        or not p.is_cuda
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(p.device) != (9, 0)
    ):
        return None
    count = candidates.new_empty(bs)
    bonus = candidates.new_empty(bs)
    weights = p.new_empty((bs, k))
    _accept_and_correct[(bs,)](
        p,
        target.ids,
        q,
        proposal.ids,
        candidates,
        draws,
        count,
        weights,
        width,
        k,
        qn,
        candidates.stride(0),
        draws.stride(0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    # Match the reference FP32 scan order at inverse-CDF boundaries.
    cdf = weights.cumsum(-1)
    _draw_bonus[(bs,)](
        cdf,
        target.ids,
        candidates,
        draws,
        count,
        bonus,
        width,
        k,
        qn,
        draws.stride(0),
        num_warps=1,
    )
    return count, bonus
