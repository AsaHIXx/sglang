"""LLaDA3's read-only noisy-block preview. Only the forward lane sees the prefix."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _conv_tile(
    X,
    History,
    Slots,
    Left,
    Right,
    batch,
    pos,
    c,
    nslots,
    slot_stride,
    XS: tl.constexpr,
    HS: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    mask = c < C
    slot = tl.load(Slots + batch * slot_stride).to(tl.int64)
    live = (slot >= 0) & (slot < nslots)
    base = X + batch * XS[0] + c * XS[2]
    left = tl.full((BLOCK,), 0, tl.float32)
    right = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(4):
        src = pos + tap - 3
        if src < 0:
            x = tl.load(
                History + slot * HS[0] + (src + 3) * HS[1] + c * HS[2],
                mask & live,
                other=0,
            ).to(tl.float32)
        else:
            x = tl.load(base + src * XS[1], mask, other=0).to(tl.float32)
        w = tl.load(Left + c * LS[0] + tap * LS[1], mask, other=0)
        left = tl.fma(x, w.to(tl.float32), left)
    for tap in tl.static_range(3):
        src = pos + tap + 1
        x = tl.load(base + src * XS[1], mask & (src < T), other=0)
        w = tl.load(Right + c * RS[0] + tap * RS[1], mask, other=0)
        right = tl.fma(x.to(tl.float32), w.to(tl.float32), right)
    z = left + right
    silu = tl.div_rn(z, 1.0 + libdevice.exp(-z))
    return tl.where(live, silu, 0.0)


@triton.jit
def _bidir_conv4(
    X,
    History,
    Slots,
    Left,
    Right,
    Out,
    nslots,
    slot_stride,
    XS: tl.constexpr,
    HS: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = _conv_tile(
        X,
        History,
        Slots,
        Left,
        Right,
        row // T,
        row % T,
        c,
        nslots,
        slot_stride,
        XS,
        HS,
        LS,
        RS,
        T,
        C,
        BLOCK,
    )
    tl.store(Out + row * C + c, value, c < C)


def bidir_conv4(x, history, slots, left_weight, right_weight):
    """Four taps through the current position, three strictly to its right."""
    batch, width, channels = x.shape
    if history.ndim != 3 or history.shape[1:] != (3, channels):
        raise ValueError("LLaDA3 convolution needs history [slot, 3, channels]")
    if left_weight.shape != (channels, 4) or right_weight.shape != (channels, 3):
        raise ValueError("LLaDA3 convolution requires four left and three right taps")
    _check_slots(slots, batch)
    out = x.new_empty(x.shape)
    block = 128
    _bidir_conv4[(batch * width, triton.cdiv(channels, block))](
        x,
        history,
        slots,
        left_weight,
        right_weight,
        out,
        history.shape[0],
        slots.stride(0),
        x.stride(),
        history.stride(),
        left_weight.stride(),
        right_weight.stride(),
        width,
        channels,
        block,
    )
    return out


def _check_slots(slots, batch):
    if slots.shape != (batch,) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("LLaDA3 preview requires one integer state slot per request")


@triton.jit
def _sigmoid(x):
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _head_vector(X, batch, pos, head, cols, strides: tl.constexpr, dim: tl.constexpr):
    row = X + batch * strides[0] + pos * strides[1] + head * strides[2]
    return tl.load(row + cols * strides[3], cols < dim, other=0).to(tl.float32)


@triton.jit
def _bidir_scan(
    Q,
    K,
    V,
    A,
    B,
    State,
    Slots,
    LogRate,
    Bias,
    Out,
    nslots,
    slot_stride,
    out_stride,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    LS: tl.constexpr,
    DS: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    LOWER: tl.constexpr,
    SCALE: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    bh, reverse = tl.program_id(0), tl.program_id(2)
    batch, head = bh // H, bh % H
    keys = tl.arange(0, BK)
    vals = tl.program_id(1) * BV + tl.arange(0, BV)
    slot = tl.load(Slots + batch * slot_stride).to(tl.int64)
    live = (slot >= 0) & (slot < nslots)
    # Unified memory can interleave layers and exceed 2^31 elements. Read
    # the actual pool strides in place, without gathering or transposing it.
    state = tl.full((BV, BK), 0, tl.float32)
    if reverse == 0:
        base = State + slot * SS[0] + head * SS[1]
        state = tl.load(
            base + vals[:, None] * SS[2] + keys[None, :] * SS[3],
            live & (keys[None, :] < DK) & (vals[:, None] < DV),
            other=0,
        ).to(tl.float32)
    # Prepared self-spec inputs carry normalized Q/K and activated decay/beta.
    if LogRate is not None:
        rate = libdevice.exp(tl.load(LogRate + head * LS).to(tl.float32))
        bias = tl.load(Bias + head * DS[0] + keys * DS[1], keys < DK, other=0).to(
            tl.float32
        )
    for step in range(T):
        pos = tl.where(reverse == 0, step, T - 1 - step)
        q = _head_vector(Q, batch, pos, head, keys, QS, DK)
        k = _head_vector(K, batch, pos, head, keys, KS, DK)
        v = _head_vector(V, batch, pos, head, vals, VS, DV)
        if LogRate is None:
            decay = _head_vector(A, batch, pos, head, keys, AS, DK)
            beta = tl.load(B + batch * BS[0] + pos * BS[1] + head * BS[2])
        else:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * SCALE
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
            a = _head_vector(A, batch, pos, head, keys, AS, DK)
            beta = _sigmoid(
                tl.load(B + batch * BS[0] + pos * BS[1] + head * BS[2]).to(tl.float32)
            )
            x = a + bias
            if LOWER is None:
                g = -rate * tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
            else:
                g = LOWER * _sigmoid(rate * x)
            decay = tl.exp(g)
        # Read the suffix before updating: the current token belongs only
        # to the forward lane, so its contribution is counted exactly once.
        read = tl.full((BV,), 0, tl.float32)
        if reverse != 0:
            read = tl.sum(state * q[None, :], axis=1)
        state = state * decay[None, :]
        residual = v - tl.sum(state * k[None, :], axis=1)
        state = state + residual[:, None] * (beta * k)[None, :]
        if reverse == 0:
            read = tl.sum(state * q[None, :], axis=1)
        row = (batch * T + pos) * H + head
        tl.store(
            Out + reverse * out_stride + row * DV + vals,
            tl.where(live, read, 0.0),
            vals < DV,
        )


@triton.jit
def _pack_gate(
    A,
    B,
    LogRate,
    Bias,
    Decay,
    Beta,
    AS: tl.constexpr,
    BS: tl.constexpr,
    row,
    pos,
    head,
    col,
    dst,
    LOWER: tl.constexpr,
):
    h = tl.load(A + pos * AS + col).to(tl.float32)
    rate = libdevice.exp(tl.load(LogRate + head))
    beta = tl.load(B + pos * BS + head).to(tl.float32)
    tl.store(Decay + dst, tl.exp(LOWER * _sigmoid(rate * (h + tl.load(Bias + col)))))
    tl.store(Beta + row, _sigmoid(beta))


@triton.jit
def _conv_pack(
    X,
    History,
    Slots,
    Left,
    Right,
    A,
    B,
    LogRate,
    Bias,
    Q,
    K,
    V,
    Decay,
    Beta,
    nslots,
    slot_stride,
    XS: tl.constexpr,
    HS: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    LOWER: tl.constexpr,
    SCALE: tl.constexpr,
):
    # Each CTA owns one head of Q, K, V or gates for a single token.
    row = tl.program_id(0)
    part = tl.program_id(1)
    pos, head = row // H, row % H
    lane = tl.arange(0, 128)
    col = head * 128 + lane
    dst = row * 128 + lane
    if part == 3:
        _pack_gate(
            A, B, LogRate, Bias, Decay, Beta, AS, BS, row, pos, head, col, dst, LOWER
        )
        return
    c = part * H * 128 + col
    y = _conv_tile(
        X,
        History,
        Slots,
        Left,
        Right,
        pos // T,
        pos % T,
        c,
        nslots,
        slot_stride,
        XS,
        HS,
        LS,
        RS,
        T,
        3 * H * 128,
        128,
    )
    # Match the BF16 convolution store and the four-warp reduction tree.
    y = y.to(tl.bfloat16)
    if part == 2:
        tl.store(V + dst, y)
    else:
        z = y.to(tl.float32)
        normalized = z * tl.rsqrt(tl.sum(z * z, 0) + 1e-6)
        if part == 0:
            tl.store(Q + dst, normalized * SCALE)
        else:
            tl.store(K + dst, normalized)


def try_fused_bidir_preview(
    x, history, slots, left, right, a, b, state, log, dt, lower, *, output_gate=None
):
    """Fuse convolution and scan preparation for B16 or independent B8 blocks."""
    if x.ndim != 3:
        return None
    batch, width, _ = x.shape
    rows = batch * width
    heads = log.numel()
    channels = heads * 128
    if not (
        heads in (4, 8, 16, 32)
        and ((batch == 1 and width == 16) or (2 <= batch <= 32 and width == 8))
        and x.shape[-1] == 3 * channels
        and history.ndim == 3
        and history.shape[1:] == (3, 3 * channels)
        and state.ndim == 4
        and state.shape[1:] == (heads, 128, 128)
        and left.shape == (3 * channels, 4)
        and right.shape == (3 * channels, 3)
        and lower is not None
        and a.numel() == rows * channels
        and b.numel() == rows * heads
        and dt.numel() == channels
        and x.dtype == a.dtype == b.dtype == torch.bfloat16
        and log.dtype == dt.dtype == torch.float32
        and log.is_contiguous()
        and dt.is_contiguous()
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    ):
        return None
    _check_slots(slots, batch)
    a = a.reshape(rows, channels)
    b = b.reshape(rows, heads)
    if a.stride(1) != 1 or b.stride(1) != 1:
        return None
    q, k, decay = x.new_empty(
        (3, batch, width, heads, 128), dtype=torch.float32
    ).unbind()
    v = x.new_empty(q.shape)
    beta = x.new_empty((batch, width, heads), dtype=torch.float32)
    _conv_pack[(rows * heads, 4)](
        x,
        history,
        slots,
        left,
        right,
        a,
        b,
        log,
        dt,
        q,
        k,
        v,
        decay,
        beta,
        history.shape[0],
        slots.stride(0),
        x.stride(),
        history.stride(),
        left.stride(),
        right.stride(),
        a.stride(0),
        b.stride(0),
        heads,
        width,
        lower,
        128**-0.5,
        num_warps=4,
    )
    return _scan_preview(
        q,
        k,
        v,
        decay,
        beta,
        state,
        slots,
        log.reshape(heads),
        dt.reshape(heads, 128),
        lower,
        True,
        width == 8,
        output_gate,
    )


@triton.jit
def _pack_scan_inputs(
    Q,
    K,
    A,
    B,
    LogRate,
    Bias,
    QN,
    KN,
    Decay,
    Beta,
    QS: tl.constexpr,
    KS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    LOWER: tl.constexpr,
    SCALE: tl.constexpr,
):
    # Compute once per (token, head), shared across all V tiles and both directions.
    row = tl.program_id(0)
    pos, head = row // H, row % H
    lane = tl.arange(0, 128)
    col = head * 128 + lane
    dst = row * 128 + lane
    q = tl.load(Q + pos * QS + col).to(tl.float32)
    k = tl.load(K + pos * KS + col).to(tl.float32)
    tl.store(QN + dst, q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * SCALE)
    tl.store(KN + dst, k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6))
    _pack_gate(
        A, B, LogRate, Bias, Decay, Beta, AS, BS, row, pos, head, col, dst, LOWER
    )


def llada3_bidir_kda_preview(
    q,
    k,
    v,
    a,
    b,
    state_vk,
    slots,
    A_log,
    dt_bias,
    lower_bound,
    *,
    self_spec=False,
    output_gate=None,
):
    """Scan [batch, width, heads, dim] with raw gate and beta projections.

    The two directions accumulate in FP32, rounding only after their sum.
    Slot indices select physical [slot, head, value, key] prefix states.
    """
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if k.shape != q.shape or v.shape[:-1] != q.shape[:-1]:
        raise ValueError("LLaDA3 preview requires matching Q/K/V token and head counts")
    if state_vk.ndim != 4 or state_vk.shape[1:] != (heads, value_dim, key_dim):
        raise ValueError("LLaDA3 KDA needs recurrent state [slot, head, value, key]")
    _check_slots(slots, batch)
    a = a.reshape_as(q)
    b = b.reshape(batch, width, heads)
    dt_bias = dt_bias.reshape(heads, key_dim)
    A_log = A_log.reshape(heads)
    # The preparation kernel flattens batch and token. The fused
    # projection may pad each token, but cannot leave gaps between requests.
    batched_b8 = (
        self_spec
        and width == 8
        and heads in (4, 8, 16, 32)
        and 1 <= batch <= 32
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and all(t.stride(0) == width * t.stride(1) for t in (q, k, a, b))
    )
    # Amortize Q/K normalization and gates across V tiles and directions.
    prepared = (
        self_spec
        and ((batch == 1 and width == 16) or batched_b8)
        and key_dim == value_dim == 128
        and heads in (4, 8, 16, 32)
        and lower_bound is not None
        and q.dtype == k.dtype == v.dtype == a.dtype == b.dtype == torch.bfloat16
        and A_log.dtype == dt_bias.dtype == torch.float32
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and all(t.stride(-1) == 1 and t.stride(-2) == 128 for t in (q, k, a))
        and b.stride(-1) == 1
    )
    if prepared:
        qn, kn, decay = q.new_empty((3, *q.shape), dtype=torch.float32).unbind()
        beta = b.new_empty(b.shape, dtype=torch.float32)
        _pack_scan_inputs[(batch * width * heads,)](
            q,
            k,
            a,
            b,
            A_log,
            dt_bias,
            qn,
            kn,
            decay,
            beta,
            q.stride(1),
            k.stride(1),
            a.stride(1),
            b.stride(1),
            heads,
            lower_bound,
            key_dim**-0.5,
        )
        q, k, a, b = qn, kn, decay, beta
    return _scan_preview(
        q,
        k,
        v,
        a,
        b,
        state_vk,
        slots,
        A_log,
        dt_bias,
        lower_bound,
        prepared,
        batched_b8,
        output_gate,
    )


def _scan_preview(
    q,
    k,
    v,
    a,
    b,
    state_vk,
    slots,
    A_log,
    dt_bias,
    lower_bound,
    prepared,
    batched_b8,
    output_gate,
):
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    parts = torch.empty((2, *v.shape), dtype=torch.float32, device=v.device)
    bv = 4 if prepared else 16
    if prepared and batched_b8:
        # Eight local heads underfill SM90 with the wider tile at BS5/6.
        if heads == 8:
            bv = 4 if batch <= 5 else 8 if batch == 6 else 16
        else:
            bv = 4 if batch <= 2 else 8 if batch <= 4 else 16
    _bidir_scan[(batch * heads, triton.cdiv(value_dim, bv), 2)](
        q,
        k,
        v,
        a,
        b,
        state_vk,
        slots,
        None if prepared else A_log,
        dt_bias,
        parts,
        state_vk.shape[0],
        slots.stride(0),
        parts.stride(0),
        q.stride(),
        k.stride(),
        v.stride(),
        a.stride(),
        b.stride(),
        state_vk.stride(),
        A_log.stride(0),
        dt_bias.stride(),
        width,
        heads,
        key_dim,
        value_dim,
        lower_bound,
        key_dim**-0.5,
        triton.next_power_of_2(key_dim),
        bv,
        num_warps=1 if prepared else 4,
    )
    out = v.new_empty(v.shape)
    if output_gate is not None:
        gate, weight, eps = output_gate
        if not (
            ((batch == 1 and width == 16) or (2 <= batch <= 32 and width == 8))
            and heads in (4, 8, 16, 32)
            and value_dim == 128
            and gate.shape == (batch * width, heads, value_dim)
            and gate.stride()[1:] == (128, 1)
            and weight.shape == (128,)
            and weight.is_contiguous()
            and v.dtype == gate.dtype == weight.dtype == torch.bfloat16
            and v.device == gate.device == weight.device
        ):
            raise ValueError("Invalid LLaDA3 fused output-gate layout")
        rows = batch * width
        _merge_gated[(rows, heads // 2)](
            parts, gate, weight, out, gate.stride(0), eps, rows, heads, num_warps=1
        )
        return out
    return torch.add(parts[0], parts[1], out=out)


@triton.jit
def _merge_gated(
    X,
    Gate,
    Weight,
    Out,
    stride,
    eps,
    T: tl.constexpr,
    H: tl.constexpr,
    BIDIRECTIONAL: tl.constexpr = True,
):
    # Two heads per warp preserve the native 128-column reduction order.
    token = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    addr = token * H * 128 + col
    g = tl.load(Gate + token * stride + col).to(tl.float32)
    value = tl.load(X + addr)
    if BIDIRECTIONAL:
        # Match torch.add(..., out=bf16) before sigmoid-gated RMSNorm.
        value = (value + tl.load(X + T * H * 128 + addr)).to(tl.bfloat16)
    x = tl.reshape(value, (2, 128)).to(tl.float32)
    inv = 1 / tl.sqrt(tl.sum(x * x, 1) / 128 + eps)
    w = tl.load(Weight + tl.arange(0, 128)).to(tl.float32)
    y = tl.reshape((x * inv[:, None]) * w[None, :], (256,))
    tl.store(Out + addr, y * tl.sigmoid(g))


def _supports_gated_rows(norm, gate):
    return (
        gate.shape[2] == 128
        and gate.stride()[1:] == (128, 1)
        and norm.activation == "sigmoid"
        and norm.bias is None
        and norm.weight is not None
        and norm.weight.shape == (128,)
        and norm.weight.is_contiguous()
        and norm.weight.device == gate.device
        and norm.weight.dtype == gate.dtype == torch.bfloat16
        and gate.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(gate.device) == (9, 0)
    )


def can_merge_gated(norm, gate, *, batch_size=1):
    return (
        gate.ndim == 3
        and (
            (batch_size == 1 and gate.shape[0] == 16)
            or (2 <= batch_size <= 32 and gate.shape[0] == batch_size * 8)
        )
        and gate.shape[1] in (4, 8, 16, 32)
        and _supports_gated_rows(norm, gate)
    )


def try_air_verify_gate(x, gate, norm, *, batch_size=1):
    """Normalize one causal scan without reading a second direction or saving rstd."""
    if not (
        gate.ndim == 3
        and (
            (batch_size == 1 and gate.shape[0] in (4, 8, 16))
            or (2 <= batch_size <= 32 and gate.shape[0] == batch_size * 8)
        )
        and gate.shape[1] in (4, 8, 16, 32)
        and x.shape == (1, *gate.shape)
        and x.is_contiguous()
        and x.device == gate.device
        and x.dtype == gate.dtype
        and _supports_gated_rows(norm, gate)
    ):
        return None

    width, heads, _ = gate.shape
    out = torch.empty_like(x)
    _merge_gated[(width, heads // 2)](
        x,
        gate,
        norm.weight,
        out,
        gate.stride(0),
        norm.eps,
        width,
        heads,
        BIDIRECTIONAL=False,
        num_warps=1,
    )
    return out
