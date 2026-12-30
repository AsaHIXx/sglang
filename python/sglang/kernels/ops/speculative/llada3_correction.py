# SPDX-License-Identifier: Apache-2.0
"""CUDA proposal kernels for the optional LLaDA3 correction head.

The caller has masked logits and looked up the shortlisted
embeddings across TP. Adaptive B16 keeps its prefix state in caller-owned storage across replays.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra import libdevice


@triton.jit
def _buckets(
    X,
    Part,
    BS: tl.constexpr,
    TS: tl.constexpr,
    N: tl.constexpr,
    COUNT: tl.constexpr = 256,
    WIDTH: tl.constexpr = 157184,
    START: tl.constexpr = 0,
):
    # Each half vocabulary has 614 entries per interleaved bucket.
    r = tl.program_id(1)
    x = X + (r // N) * BS + (r % N) * TS
    bucket = tl.program_id(0) * 8 + tl.arange(0, 8)
    # TP8 shards contain 153 complete rows plus 64 tokens. The last
    # partial row must not read into the next position of the preview.
    HEIGHT: tl.constexpr = tl.cdiv(WIDTH, COUNT)
    row = tl.arange(0, 1024 if HEIGHT == 614 else (512 if HEIGHT == 307 else 256))[
        :, None
    ]
    ids = (bucket[None, :] // 128 * HEIGHT + row) * 128 + bucket[None, :] % 128
    valid = (row < HEIGHT) & (ids < WIDTH)
    raw = tl.load(x + ids, valid, other=-float("inf")).to(tl.float32)
    # Propagate NaNs in the normalizer, but always return safe embedding IDs.
    score = tl.where(raw == raw, raw, -float("inf"))
    peak = tl.max(score, 0)
    best = tl.min(tl.where(valid & (score == peak[None, :]), ids, 2147483647), 0)
    shift = tl.where(peak == -float("inf"), 0.0, peak)
    mass = tl.sum(tl.exp(raw - shift[None, :]), 0)
    left = valid & (ids != best[None, :])
    second = tl.max(tl.where(left, score, -float("inf")), 0)
    runner = tl.min(tl.where(left & (score == second[None, :]), ids, 2147483647), 0)

    # Pack exact token IDs as FP32 alongside their scores.
    # Odd TP8 ranks start at global column 64. Normalize the column
    # order locally before merging corresponding buckets across ranks.
    p = Part + r * (5 * COUNT) + (bucket + START) % COUNT
    tl.store(p, peak)
    tl.store(p + COUNT, best + START)
    tl.store(p + 2 * COUNT, mass)
    tl.store(p + 3 * COUNT, second)
    tl.store(p + 4 * COUNT, runner + START)


@triton.jit
def _shortlist(Part, Ids, Logp):
    r = tl.program_id(0)
    p = Part + r * 1280
    b = tl.arange(0, 256)
    maxima = tl.load(p + b)
    mass = tl.load(p + 512 + b)
    peak = tl.max(maxima, 0)
    log_z = peak + tl.log(tl.sum(mass * tl.exp(maxima - peak), 0))
    j = tl.arange(0, 512)
    offset = j + (j // 256) * 512
    scores = tl.load(p + offset)
    ids = tl.load(p + offset + 256).to(tl.int32)
    # Lower global IDs win ties, including when all remaining logits are -inf.
    for k in tl.range(20):
        top = tl.max(scores, 0)
        winner = tl.min(tl.where(scores == top, ids, 2147483647), 0)
        tl.store(Ids + r * 20 + k, winner)
        tl.store(Logp + r * 20 + k, top - log_z)
        selected = ids == winner
        ids = tl.where(selected, 2147483647, ids)
        scores = tl.where(selected, -float("inf"), scores)


def candidates(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the trained shortlist without cloning the masked vocabulary."""
    batch, n, vocab = logits.shape
    assert vocab == 157184 and logits.stride(-1) == 1
    rows = batch * n
    part = logits.new_empty((rows, 5, 256), dtype=torch.float32)
    ids = logits.new_empty((batch, n, 20), dtype=torch.int64)
    lp = logits.new_empty((batch, n, 20), dtype=torch.float32)
    _buckets[(32, rows)](logits, part, logits.stride(0), logits.stride(1), n)
    _shortlist[(rows,)](part, ids, lp, num_warps=1)
    return ids, lp


@triton.jit
def _sigmoid(x):
    return libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _features(LP, Out, N: tl.constexpr):
    # One warp per prediction d2..N. The last rank denotes an absent parent.
    row, b = tl.program_id(0), tl.program_id(1)
    LP += b * N * 20
    Out += b * (N - 1) * 21 * 4
    rank = tl.arange(0, 32)
    prior = tl.load(LP + row * 20 + rank, rank < 20, other=-10.0)
    prior = tl.where(prior < -10.0, -10.0, tl.where(prior > 0.0, 0.0, prior))
    cur = LP + (row + 1) * 20
    gap = tl.load(cur) - tl.load(cur + 1)
    gap = tl.where(gap < 0.0, 0.0, tl.where(gap > 10.0, 10.0, gap))
    depth = (row + 2).to(tl.float32)
    r = rank.to(tl.float32)
    # PyTorch CUDA division by a host scalar multiplies by its FP32 inverse.
    depth = depth * (1.0 / 15.0)
    gap = gap * (1.0 / 10.0)
    prior = prior * (1.0 / 10.0)
    r = r * (1.0 / 20.0)
    dst = Out + (row * 21 + rank) * 4
    tl.store(dst, depth, rank < 21)
    tl.store(dst + 1, gap, rank < 21)
    tl.store(dst + 2, prior, rank < 21)
    tl.store(dst + 3, r, rank < 21)


def strength_features(lp):
    """Keep training depth in B16 coordinates, even for B8 previews."""
    batch, n, ranks = lp.shape
    assert n in (7, 15) and ranks == 20
    assert lp.dtype == torch.float32 and lp.is_contiguous()
    out = lp.new_empty((batch, n - 1, 21, 4))
    _features[(n - 1, batch)](lp, out, n, num_warps=1, enable_fp_fusion=False)
    return out


@triton.jit
def _twice_sigmoid(x):
    # Preserve PyTorch's two FP32 rounding points even for subnormals.
    # libdevice.div_rn can lower to div.rn.ftz and lose sigmoid(-88).
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, 0f3f800000, $1; mul.rn.f32 $0, $0, 0f40000000;",
        constraints="=f,f",
        args=[1.0 + libdevice.exp(-x)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gate_init(
    GateIn, EtaIn, Inputs, Ids, Parent, Gate, Eta, State, Rank, DEPTH: tl.constexpr
):
    # B8 uses the first six rows of the padded B16 projection. The local
    # GRU table starts with the pending token and d1 for each request.
    b = tl.program_id(1)
    GateIn += b * 14 * 1024
    EtaIn += b * DEPTH * 21
    Inputs += b * (2 + (DEPTH - 1) * 20) * 1536
    Ids += b * (DEPTH + 1) * 20
    Parent += b
    Gate += b * DEPTH * 1024
    Eta += b * DEPTH * 21
    State += b * 512
    Rank += b
    # Independent tiles for the gate, anchor state, per-rank strengths, and d1.
    idx = tl.program_id(0) * 128
    col = tl.arange(0, 128)
    if idx < DEPTH * 1024:
        j = idx + col
        x = tl.load(GateIn + j).to(tl.float32)
        tl.store(Gate + j, _twice_sigmoid(x))
    elif idx < DEPTH * 1024 + 512:
        # Row zero of the local GRU projection is the pending token.
        j = idx - DEPTH * 1024 + col
        z = tl.load(Inputs + j + 512)
        n = tl.load(Inputs + j + 1024)
        tl.store(State + j, (1.0 - _sigmoid(z)) * libdevice.tanh(n))
    elif idx < DEPTH * 1024 + 512 + DEPTH * 21:
        j = idx - (DEPTH * 1024 + 512) + col
        x = tl.load(EtaIn + j, j < DEPTH * 21, other=0.0)
        tl.store(Eta + j, _twice_sigmoid(x), j < DEPTH * 21)
    else:
        ids = tl.load(Ids + col, col < 20, other=-1)
        first = tl.load(Parent)
        tl.store(Rank, tl.min(tl.where((col < 20) & (ids == first), col, 20), 0))


def gate_init(gate_in, eta_in, inputs, ids, parent, features):
    """Write the two scaled sigmoids into persistent B16 suffix inputs."""
    gate, eta = features.gate, features.eta
    return _prepare_rows(gate_in, eta_in, inputs, ids, parent, gate, eta)


def batch_init(gate_in, eta_in, inputs, ids, parent):
    """Fuse initialization for independent B8 rows with graph-local scratch."""
    gate = eta_in.new_empty((len(parent), 6, 1024))
    eta = torch.empty_like(eta_in)
    state, rank = _prepare_rows(gate_in, eta_in, inputs, ids, parent, gate, eta)
    return gate, eta, state, rank


def _prepare_rows(gate_in, eta_in, inputs, ids, parent, gate, eta):
    batch, depth, _ = eta.shape
    assert depth in (6, 14) and gate_in.shape == (batch, 14, 1024)
    assert eta_in.shape == (batch, depth, 21)
    assert inputs.shape == (batch, 2 + (depth - 1) * 20, 1536)
    assert ids.shape == (batch, depth + 1, 20) and parent.shape == (batch,)
    assert all(x.is_contiguous() for x in (gate_in, eta_in, inputs, ids, parent))
    state = inputs.new_empty((batch, 512))
    rank = ids.new_empty((batch,))
    blocks = triton.cdiv(depth * 1024 + 512 + depth * 21, 128) + 1
    _gate_init[(blocks, batch)](
        gate_in,
        eta_in,
        inputs,
        ids,
        parent,
        gate,
        eta,
        state,
        rank,
        depth,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return state, rank


@triton.jit(do_not_specialize=["i"])
def _gru_query(
    Prev,
    Recurrent,
    Inputs,
    Norms,
    Context,
    Rank,
    Proj,
    Gate,
    State,
    Query,
    i,
    N: tl.constexpr,
    Ticket,
):
    # The lookup rows are [anchor, d1, pool(d2), ..., pool(dN-1)].
    # Each CTA recomputes the 512 gates for four independent projected rows.
    b = tl.program_id(1)
    tile = tl.program_id(0)
    col = tl.arange(0, 512)
    rank = tl.load(Rank + b).to(tl.int32)
    pos = b * (2 + (N - 2) * 20) + tl.where(i == 1, 1, 2 + (i - 2) * 20 + rank)
    gi = Inputs + pos * 1536 + col
    ctx = Context + (b * (N - 1) + i - 1) * 1536 + col
    hh = Recurrent + b * 1536 + col
    norm = tl.load(Norms + pos)
    ir = tl.load(gi) + tl.load(ctx) * norm
    iz = tl.load(gi + 512) + tl.load(ctx + 512) * norm
    inn = tl.load(gi + 1024) + tl.load(ctx + 1024) * norm
    new = libdevice.tanh(inn + _sigmoid(ir + tl.load(hh)) * tl.load(hh + 1024))
    state = new + _sigmoid(iz + tl.load(hh + 512)) * (
        tl.load(Prev + b * 512 + col) - new
    )
    if tile == 0:
        tl.store(State + b * 512 + col, state)
        if Ticket is not None:
            tl.store(Ticket, 0)
    row = tile * 4 + tl.arange(0, 4)
    w = tl.load(Proj + row[:, None] * 512 + col[None, :]).to(tl.float32)
    s = state.to(tl.bfloat16).to(tl.float32)
    q = tl.sum(w * s[None, :], 1).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(Gate + (b * (N - 1) + i - 1) * 1024 + row)
    tl.store(Query + b * 1024 + row, q * gate)


@triton.jit(do_not_specialize=["i"])
def _scores(Query, Keys, Logp, Eta, Rank, Scores, i, N: tl.constexpr):
    b = tl.program_id(1)
    k = tl.program_id(0)
    c = tl.arange(0, 1024)
    step = b * (N - 1) + i - 1
    key = tl.load(Keys + (step * 20 + k) * 1024 + c).to(tl.float32)
    query = tl.load(Query + b * 1024 + c).to(tl.float32)
    delta = tl.sum(key * query, 0).to(tl.bfloat16).to(tl.float32)
    rank = tl.load(Rank + b).to(tl.int32)
    eta = tl.load(Eta + step * 21 + rank)
    lp = tl.load(Logp + (b * N + i) * 20 + k)
    tl.store(Scores + b * 20 + k, lp + eta * delta)


@triton.jit(do_not_specialize=["i"])
def _filter_draw(
    Scores,
    Ids,
    Temp,
    TopK,
    TopP,
    Alpha,
    Rank,
    Draws,
    Q,
    Support,
    Tokens,
    i,
    power,
    N: tl.constexpr,
    Ticket=None,
    Query=None,
    Keys=None,
    Logp=None,
    Eta=None,
):
    if Ticket is not None:
        # Air TVCE, BS1. Each CTA publishes one of 20 scores. Only the
        # last CTA draws, using the same Q that Verify will read.
        _scores(Query, Keys, Logp, Eta, Rank, Scores, i, N)
        tl.debug_barrier()
        slot = tl.atomic_add(Ticket, 1, sem="acq_rel", scope="gpu")
        if slot != 19:
            return
        tl.debug_barrier()
        b = 0
    else:
        b = tl.program_id(0)
    r = b * N + i
    j = tl.arange(0, 32)
    temp = tl.load(Temp + b)
    x = tl.load(Scores + b * 20 + j, j < 20, other=-float("inf"))
    x = tl.div_rn(x, tl.where(temp == 0, 1.0, temp))
    exp = tl.exp(x - tl.max(x, 0))
    p = exp / tl.sum(exp, 0)
    # Filter on the uncalibrated shortlist. Ties favor lower original ranks.
    bits = p.to(tl.int32, bitcast=True).to(tl.int64)
    key = (bits << 32) | (31 - j)
    ordered = tl.sort(tl.where(j < 20, key, -1), descending=True)
    idx = 31 - (ordered & 31).to(tl.int32)
    prob = (ordered >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    prob = tl.where(j < 20, prob, 0.0)
    top_p = tl.load(TopP + b)
    keep = (j < tl.load(TopK + b)) & (
        (top_p == 1.0) | (tl.cumsum(prob, 0) - prob <= top_p)
    )
    keep = keep & (j < 20) & (prob > 0)
    if N == 7:
        # Air B8 calibrates after nucleus selection. GT-CE uses fixed
        # powers. TVCE conditions on the sampled parent's raw bucket rank.
        mass = tl.where(keep, prob, 0.0)
        if Alpha is not None or power != 1.0:
            if Alpha is not None:
                rank = tl.load(Rank + b).to(tl.int32)
                exponent = tl.load(Alpha + (b * (N - 1) + i - 1) * 21 + rank)
            else:
                exponent = power
            kept = mass / tl.sum(mass, 0)
            log_weight = tl.log2(kept / tl.max(kept, 0)) * exponent
            # CUDA exp2 can flush a representable FP32 tail to zero.
            small = log_weight < -126.0
            weight = tl.exp2(tl.where(small, log_weight + 24.0, log_weight))
            mass = tl.where(small, weight * (1.0 / 16777216.0), weight)
    elif Alpha is not None:
        rank = tl.load(Rank + b).to(tl.int32)
        alpha = tl.load(Alpha + (b * (N - 1) + i - 1) * 21 + rank)
        ranked = tl.load(Scores + b * 20 + idx, j < 20, other=0.0)
        scaled = tl.div_rn(ranked, tl.where(temp == 0, 1.0, temp)) * alpha
        scaled = tl.where(keep, scaled, -float("inf"))
        mass = tl.exp(scaled - tl.max(scaled, 0))
    else:
        mass = tl.where(keep, prob, 0.0)
        if power != 1.0:
            mass = tl.exp2(tl.log2(mass / tl.max(mass, 0)) * power)
    q = mass / tl.sum(mass, 0)
    token = tl.load(Ids + r * 20 + idx, j < 20, other=-1)
    tl.store(Q + r * 32 + j, q)
    tl.store(Support + r * 32 + j, token)
    # Keep the draw and the distribution saved for rejection on the same Q.
    cdf = tl.cumsum(q.to(tl.float64), 0)
    cutoff = tl.load(Draws + r).to(tl.float64) * tl.max(cdf, 0)
    pick = tl.min(tl.where((cdf > cutoff) & (q > 0), j, 32), 0)
    last = tl.max(tl.where(q > 0, j, 0), 0)
    selected = j == tl.minimum(pick, last)
    tl.store(Rank + b, tl.sum(tl.where(selected, idx, 0), 0))
    tl.store(Tokens + r, tl.sum(tl.where(selected, token, 0), 0))


class CorrectionFeatures(NamedTuple):
    """Batch projections and calibration shared by all conditional draws."""

    inputs: torch.Tensor
    norms: torch.Tensor
    context: torch.Tensor
    gate: torch.Tensor
    keys: torch.Tensor
    ids: torch.Tensor
    lp: torch.Tensor
    eta: torch.Tensor
    alpha: torch.Tensor | None


class CorrectionContinuation:
    """Static BS1 scratch for the interval between Preview and Verify.

    These tensors must outlive both captures. The runner can share its
    temporary allocator pool across the two attention directions.
    """

    def __init__(self, device, learned, *, fuse_draw=False):
        self.fuse_draw = fuse_draw

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros((1, *shape), device=device, dtype=dtype)

        # B16 has 15 proposals. Only d1..d14 can be parents, with 20
        # possible parent ranks after the unconditionally sampled d1.
        self.features = CorrectionFeatures(
            inputs=zeros(2 + 13 * 20, 1536),
            norms=zeros(2 + 13 * 20),
            context=zeros(14, 1536),
            gate=zeros(14, 1024),
            keys=zeros(14, 20, 1024, dtype=torch.bfloat16),
            ids=zeros(15, 20, dtype=torch.long),
            lp=zeros(15, 20),
            eta=zeros(14, 21),
            alpha=zeros(14, 21) if learned else None,
        )
        self.state = zeros(512)
        self.rank = zeros(dtype=torch.long)

    def save(self, features, state, rank):
        for dst, src in zip(self.features, features, strict=True):
            if src is not None and dst is not src:
                dst.copy_(src)
        self.state.copy_(state)
        self.rank.copy_(rank)

    def finish(
        self,
        width,
        recurrent_weight,
        proj,
        info,
        draws,
        powers,
        weights,
        support,
        tokens,
    ):
        # W4 can leave d4 pending. W8/W16 need only d1..d7 or d1..d15,
        # since the final target row supplies the bonus on full acceptance.
        assert width in (8, 16)
        _advance(
            4,
            width - 1,
            self.features,
            self.state,
            self.rank,
            recurrent_weight,
            proj,
            info,
            draws,
            powers,
            weights,
            support,
            tokens,
            fuse_draw=self.fuse_draw,
        )


def corrected_tokens(
    features,
    state,
    recurrent_weight,
    proj,
    parent,
    rank,
    info,
    draws,
    powers,
    weights,
    support,
    continuation=None,
):
    """Run only the conditional d2..dN steps. d1 is the native filtered draw."""
    end = draws.shape[1]
    if continuation is None:
        tokens = features.ids.new_empty(draws.shape)
    else:
        assert draws.shape == (1, 15)
        end = 4
        tokens = features.ids.new_zeros(draws.shape)
    tokens[:, 0] = parent
    state = _advance(
        1,
        end,
        features,
        state,
        rank,
        recurrent_weight,
        proj,
        info,
        draws,
        powers,
        weights,
        support,
        tokens,
        fuse_draw=continuation is not None and continuation.fuse_draw,
    )
    if continuation is not None:
        continuation.save(features, state, rank)
    return tokens


def _advance(
    start,
    end,
    features,
    state,
    rank,
    recurrent_weight,
    proj,
    info,
    draws,
    powers,
    weights,
    support,
    tokens,
    *,
    fuse_draw,
):
    inputs, norms, context, gate, keys, ids, lp, eta, alpha = features
    batch, n = draws.shape
    query = keys.new_empty((batch, 1024))
    if fuse_draw:
        assert (batch, n) == (1, 15) and alpha is not None
        # The preceding GRU launch resets this private ticket every step,
        # including on graph replay. No extra memset or stream barrier.
        scores = state.new_empty((1, 21))
        ticket = scores.view(torch.int32)[0, 20:]
        draw_grid = (20, 1)
        draw_options = dict(
            Ticket=ticket,
            Query=query,
            Keys=keys,
            Logp=lp,
            Eta=eta,
            num_warps=4,
            enable_fp_fusion=False,
        )
    else:
        scores = state.new_empty((batch, 20))
        ticket = None
        draw_grid = (batch,)
        draw_options = dict(num_warps=1)
    temps = info.temperatures.contiguous()
    ks, ps = info.top_ks.contiguous(), info.top_ps.contiguous()
    draws = draws.contiguous()
    for i in range(start, end):
        recurrent = F.linear(state, recurrent_weight)
        new_state = torch.empty_like(state)
        _gru_query[(256, batch)](
            state,
            recurrent,
            inputs,
            norms,
            context,
            rank,
            proj,
            gate,
            new_state,
            query,
            i,
            n,
            ticket,
            enable_fp_fusion=False,
        )
        state = new_state
        if not fuse_draw:
            _scores[(20, batch)](
                query, keys, lp, eta, rank, scores, i, n, enable_fp_fusion=False
            )
        _filter_draw[draw_grid](
            scores,
            ids,
            temps,
            ks,
            ps,
            alpha,
            rank,
            draws,
            weights,
            support,
            tokens,
            i,
            float(powers[1 if i == 1 else 2 if i < 4 else 3]),
            n,
            **draw_options,
        )
    return state
