"""Single-request LLaDA3 KDA verification with dense prefix checkpoints.

One warp per (token, head, projection) prepares the four-tap convolution
and gates. Independent warps then scan small groups of value lanes. The
live SSM state stays read-only. As in causal_conv1d_update, the live
conv window advances to the final step before upstream commits a prefix.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(
    mixed,
    weight,
    history,
    forget,
    beta,
    alog,
    dt,
    slots,
    scratch_ids,
    windows,
    packed,
    live_rows,
    scratch_rows,
    lower,
    XS: tl.constexpr,
    HS: tl.constexpr,
    WS: tl.constexpr,
    FS: tl.constexpr,
    BS: tl.constexpr,
    WINS: tl.constexpr,
    H: tl.constexpr,
):
    row = tl.program_id(0)
    head, t = row % H, row // H
    slot = tl.load(slots).to(tl.int64)
    scratch = tl.load(scratch_ids).to(tl.int64)
    if slot < 0 or slot >= live_rows or scratch < 0 or scratch >= scratch_rows:
        return
    i = tl.arange(0, 128)
    c = head * 128 + i
    ch = tl.program_id(1)
    out = packed + row * 512
    if ch == 3:
        a = tl.load(forget + t * FS + c).to(tl.float32)
        d = tl.load(dt + c).to(tl.float32)
        rate = tl.exp(tl.load(alog + head).to(tl.float32))
        decay = tl.exp(lower * tl.sigmoid(rate * (a + d)))
        b = tl.load(beta + t * BS + head).to(tl.float32)
        tl.store(out + 384 + i, decay)
        tl.store(packed + tl.num_programs(0) * 512 + row, tl.sigmoid(b))
        return

    channels: tl.constexpr = 3 * H * 128
    c += ch * H * 128
    window = windows + scratch * WINS + t * 3 * channels
    acc = tl.full((128,), 0.0, tl.float32)
    for j in tl.static_range(4):
        pos = t + j - 3
        past = history + slot * HS + (pos + 3) * channels
        current = mixed + pos * XS
        x = tl.load(tl.where(pos < 0, past, current) + c)
        w = tl.load(weight + c * WS + j)
        acc += x * w
        if j > 0:
            tl.store(window + (j - 1) * channels + c, x)
    y = (acc / (1 + tl.exp(-acc))).to(mixed.dtype.element_ty).to(tl.float32)
    if ch < 2:
        y *= 1.0 / tl.sqrt(tl.sum(y * y) + 1e-6)
        if ch == 0:
            y *= 0.08838834764831845
    tl.store(out + ch * 128 + i, y)


@triton.jit
def _materialize(x):
    # Preserve the native one-warp FP32 reduction order under LLVM unrolling.
    return tl.inline_asm_elementwise(
        "mov.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _scan(
    packed,
    state,
    slots,
    scratch_ids,
    checkpoints,
    out,
    live_rows,
    scratch_rows,
    history,
    windows,
    HS: tl.constexpr,
    WINS: tl.constexpr,
    SS: tl.constexpr,
    CS: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    BV: tl.constexpr,
):
    head = tl.program_id(1)
    slot = tl.load(slots).to(tl.int64)
    scratch = tl.load(scratch_ids).to(tl.int64)
    k = tl.arange(0, 128)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    if slot < 0 or slot >= live_rows or scratch < 0 or scratch >= scratch_rows:
        for t in range(T):
            tl.store(out + (t * H + head) * 128 + v, 0.0)
        return

    # causal_conv1d_update advances the live conv history to the last
    # candidate. Copy from the final checkpoint in this second launch only,
    # after *all* _prepare warps have read their share of the old history.
    lane = tl.program_id(0)
    if lane < 9:
        c = (lane * H + head) * 128 + k
        last = windows + scratch * WINS + (T - 1) * 9 * H * 128
        tl.store(history + slot * HS + c, tl.load(last + c))

    offsets = head * 128 * 128 + k[:, None] + v[None, :] * 128
    s = tl.load(state + slot * SS + offsets)
    for t in tl.range(T, loop_unroll_factor=4):
        row = t * H + head
        p = packed + row * 512
        query = _materialize(tl.load(p + k))
        key = _materialize(tl.load(p + 128 + k))
        val = tl.load(p + 256 + v)
        decay = tl.load(p + 384 + k)
        beta = tl.load(packed + H * T * 512 + row)
        s *= decay[:, None]
        resid = (val - tl.sum(s * key[:, None], 0)) * beta
        s = tl.fma(key[:, None], resid[None, :], s)
        result = tl.sum(s * query[:, None], 0)
        tl.store(out + row * 128 + v, result)
        tl.store(checkpoints + scratch * CS + t * H * 128 * 128 + offsets, s)


def try_llada3_kda_verify(
    mixed,
    weight,
    history,
    forget,
    beta,
    alog,
    dt,
    slots,
    state,
    scratch_ids,
    windows,
    checkpoints,
    lower,
):
    """Return None for unsupported layouts, leaving all buffers untouched."""
    width, channels = mixed.shape
    beta = beta.squeeze(0)
    forget = forget.squeeze(0)
    heads = state.shape[1]
    dim = heads * 128
    if (
        width not in (4, 8, 16)
        or heads not in (4, 8, 16)
        or lower is None
        or channels != 3 * dim
        or mixed.dtype != torch.bfloat16
        or mixed.stride(-1) != 1
        or weight.dtype != torch.float32
        or forget.dtype != torch.bfloat16
        or beta.dtype != torch.bfloat16
        or alog.dtype != torch.float32
        or dt.dtype != torch.float32
        or weight.shape != (channels, 4)
        or weight.stride(-1) != 1
        or history.shape[1:] != (3, channels)
        or history.stride()[1:] != (channels, 1)
        or history.dtype != mixed.dtype
        or windows.dtype != mixed.dtype
        or state.shape[2:] != (128, 128)
        or state.stride()[1:] != (16384, 128, 1)
        or state.dtype != torch.float32
        or checkpoints.dtype != torch.float32
        or windows.shape[1] < width
        or windows.shape[2:] != (3, channels)
        or not windows.is_contiguous()
        or checkpoints.shape[1] < width
        or checkpoints.shape[2:] != state.shape[1:]
        or not checkpoints.is_contiguous()
        or slots.numel() != 1
        or scratch_ids.numel() != 1
        or alog.numel() != heads
        or not alog.is_contiguous()
        or dt.numel() != dim
        or not dt.is_contiguous()
        or forget.shape != (width, dim)
        or forget.stride(-1) != 1
        or beta.shape != (width, heads)
        or beta.stride(-1) != 1
    ):
        return None

    live_rows = min(history.shape[0], state.shape[0])
    scratch_rows = min(windows.shape[0], checkpoints.shape[0])
    packed = state.new_empty(width * heads * 513)
    output = mixed.new_empty((1, width, heads, 128))
    _prepare[(width * heads, 4)](
        mixed,
        weight,
        history,
        forget,
        beta,
        alog,
        dt,
        slots,
        scratch_ids,
        windows,
        packed,
        live_rows,
        scratch_rows,
        lower,
        mixed.stride(0),
        history.stride(0),
        weight.stride(0),
        forget.stride(0),
        beta.stride(0),
        windows.stride(0),
        heads,
        num_warps=1,
    )
    # Two value columns per warp also keep register pressure low at 16 heads.
    bv = 2
    _scan[(128 // bv, heads)](
        packed,
        state,
        slots,
        scratch_ids,
        checkpoints,
        output,
        live_rows,
        scratch_rows,
        history,
        windows,
        history.stride(0),
        windows.stride(0),
        state.stride(0),
        checkpoints.stride(0),
        width,
        heads,
        bv,
        num_warps=1,
    )
    return output
