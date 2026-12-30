# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 correction sampling with one compact all-gather per TP projection."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.llada3_correction import _buckets, _shortlist
from sglang.kernels.ops.speculative.llada3_filter import _reduce_topk


@triton.jit
def _global_filter(
    Packet,
    TopP,
    Weights,
    Ids,
    TP: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    TopK=None,
    POSITIONS: tl.constexpr = 1,
):
    row = tl.program_id(0)
    ranks = tl.arange(0, TP)
    stats = tl.load(Packet + ranks * STRIDE + row * 33 + 32)
    peaks = (stats >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    mass = stats.to(tl.int32).to(tl.float32, bitcast=True)
    maximum = tl.max(peaks, 0)
    denom = tl.sum(mass * tl.exp(peaks - maximum), 0)

    i = tl.arange(0, 32 * TP)
    keys = tl.load(Packet + (i // 32) * STRIDE + row * 33 + (i % 32))
    winners = tl.topk(keys, 32)
    token = (~winners) & 0xFFFFFF
    z = ((winners >> 24) - 2147483648).to(tl.int32)
    value = (z ^ ((z >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    probs = tl.exp(value - maximum) / denom
    if TopK is None:
        # B16 correction always has top_k=20.
        top_k = 20
        top_p = tl.load(TopP)
    else:
        # B8 shares the same packet format across sampled and greedy rows.
        top_k = tl.load(TopK + row // POSITIONS)
        top_p = tl.load(TopP + row // POSITIONS)
    col = tl.arange(0, 32)
    keep = (col < top_k) & (tl.cumsum(probs, 0) - probs <= top_p)
    kept = tl.where(keep, probs, 0.0)
    tl.store(Weights + row * K + col, kept / tl.sum(kept, 0), col < K)
    tl.store(Ids + row * K + col, token, col < K)


@triton.jit
def _merge_buckets(Packet, Out, TP: tl.constexpr, STRIDE: tl.constexpr):
    # The training buckets span one half vocabulary on 1, 2 or 4 ranks.
    # Merge both winners before reducing the global Top-20 shortlist.
    r, half = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 128)
    a = Packet + half * (TP // 2) * STRIDE + r * 640 + col
    dst = Out + r * 1280 + half * 128 + col
    x, xid = tl.load(a), tl.load(a + 128)
    mass = tl.load(a + 256)
    x2, xid2 = tl.load(a + 384), tl.load(a + 512)
    for rank in tl.static_range(1, TP // 2):
        b = a + rank * STRIDE
        y, yid = tl.load(b), tl.load(b + 128)
        left = x >= y
        peak = tl.where(left, x, y)
        shift = tl.where(peak == -float("inf"), 0.0, peak)
        mass = mass * tl.exp(x - shift) + tl.load(b + 256) * tl.exp(y - shift)
        # Ties always prefer the left rank's smaller global ID.
        x2 = tl.where(left, x2, x)
        xid2 = tl.where(left, xid2, xid)
        y2 = tl.where(left, y, tl.load(b + 384))
        yid2 = tl.where(left, yid, tl.load(b + 512))
        xid2 = tl.where(x2 >= y2, xid2, yid2)
        x2 = tl.maximum(x2, y2)
        x, xid = peak, tl.where(left, xid, yid)
    tl.store(dst, x)
    tl.store(dst + 256, xid)
    tl.store(dst + 512, mass)
    tl.store(dst + 768, x2)
    tl.store(dst + 1024, xid2)


@triton.jit
def _batch_tiles(
    Logits,
    Temperature,
    Out,
    Stats,
    START: tl.constexpr,
    BS: tl.constexpr,
    TS: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    NT: tl.constexpr,
):
    # The reduction addresses a dense [rows, WIDTH] matrix. Adjust the
    # row base to skip the anchor and the other six Preview positions.
    row = tl.program_id(1)
    request = row // N
    delta = request * BS + (row % N) * TS - row * WIDTH
    _reduce_topk(
        Logits + delta,
        Out,
        None,
        None,
        WIDTH,
        BLOCK,
        32,
        True,
        False,
        Temperature + request,
        Stats,
        START,
        NT,
    )


def _packet(logits, temperature, offset, native_rows, preview):
    batched = logits.ndim == 3
    n, width = logits.shape[-2:]
    batch = logits.shape[0] if batched else 1
    rows = batch * n
    count = batch * native_rows
    block = 512
    nt = triton.cdiv(width, block)
    # [native rows, 33] int64 keys/stats followed by optional correction
    # statistics [all preview rows, 5, 128] in float32.
    split = count * 33
    packet = logits.new_empty(split + (rows * 320 if preview else 0), dtype=torch.long)
    stats = logits.new_empty((count, nt, 2), dtype=torch.float32)
    data, first = logits, True
    if batched:
        data = packet.new_empty((count, nt * 32))
        _batch_tiles[(nt, count)](
            logits,
            temperature,
            data,
            stats,
            offset,
            logits.stride(0),
            logits.stride(1),
            native_rows,
            width,
            block,
            nt,
            num_warps=1,
        )
        first = False
    while True:
        tiles = triton.cdiv(data.size(-1), block)
        last = tiles == 1
        out = packet if last else packet.new_empty((count, tiles * 32))
        _reduce_topk[(tiles, count)](
            data,
            out,
            None,
            None,
            data.size(-1),
            block,
            32,
            first,
            last,
            temperature,
            stats,
            offset,
            nt,
            triton.next_power_of_2(nt),
            num_warps=1,
        )
        if last:
            break
        data, first = out, False

    if preview:
        _buckets[(16, rows)](
            logits,
            packet[split:].view(torch.float32),
            logits.stride(0) if batched else rows * width,
            logits.stride(-2),
            n,
            128,
            width,
            offset,
        )
    return packet


def _merge(packets, top_p, native_rows, preview, *, top_k=None):
    tp, stride = packets.shape
    batch = 1 if top_k is None else top_k.numel()
    count = batch * native_rows
    k = 32 if preview or top_k is not None else 20
    ids = packets.new_empty((batch, native_rows, k))
    weights = packets.new_empty(ids.shape, dtype=torch.float32)
    _global_filter[(count,)](
        packets, top_p, weights, ids, tp, stride, k, top_k, native_rows, num_warps=1
    )
    shortlist = None
    if preview:
        n = 15 if top_k is None else 7
        rows = batch * n
        merged = weights.new_empty((rows, 5, 256))
        _merge_buckets[(rows, 2)](
            packets[:, count * 33 :].view(torch.float32), merged, tp, stride * 2
        )
        words = ids.new_empty((batch, n, 20))
        logp = weights.new_empty(words.shape)
        _shortlist[(rows,)](merged, words, logp, num_warps=1)
        shortlist = words, logp
    return weights, ids, shortlist


def sharded_filter(logits, info, layout, *, preview: bool, adaptive: bool):
    """Filter a single shard after masking, excluding the known anchor."""
    tp = layout.process_group()
    rows, width = logits.shape
    if (
        tp.world_size not in (2, 4, 8)
        or width * tp.world_size != 157184
        or layout.vocab.start not in range(0, 157184, width)
        or not logits.is_contiguous()
        or (rows != 15 if preview else rows not in (4, 8, 16))
    ):
        raise ValueError("Unexpected LLaDA3 B16 vocabulary shard")
    native_rows = (8 if adaptive else 1) if preview else rows
    local = _packet(logits, info.temperatures, layout.vocab.start, native_rows, preview)
    packets = tp.all_gather(local, dim=0).view(tp.world_size, -1)
    return _merge(packets, info.top_ps, native_rows, preview)


def batched_sharded_filter(
    logits, info, layout, *, preview: bool, correction=True, temperature_scale=0.75
):
    """Filter batched B8 or single-request native B16 vocabulary shards.

    Preview excludes the anchor. A B8 correction head uses native d1 and the
    trained shortlist of seven raw rows. A plain draft uses all native rows
    without a shortlist. Verify always uses the target temperature.
    """
    tp = layout.process_group()
    batch, n, width = logits.shape
    b8 = n == (7 if preview else 8)
    b16 = not correction and batch == 1 and (n == 15 if preview else n in (4, 16))
    if (
        tp.world_size not in (2, 4, 8)
        or width * tp.world_size != 157184
        or layout.vocab.start not in range(0, 157184, width)
        or layout.vocab.vocab_size != 157184
        or not (b8 or b16)
        or logits.stride(-1) != 1
        or not 0 < batch * n <= 65535
        or info.facts.need_min_p
        or not 1 <= (info.facts.max_top_k or 0) <= 32
        or any(
            x.numel() != batch or not x.is_contiguous() or x.device != logits.device
            for x in (info.temperatures, info.top_ks, info.top_ps)
        )
    ):
        raise ValueError("Unexpected LLaDA3 sharded sampling inputs")
    shortlist = preview and correction
    native_rows = 1 if shortlist else n
    temperature = info.temperatures
    if preview and temperature_scale != 1:
        temperature = temperature * temperature_scale
    local = _packet(logits, temperature, layout.vocab.start, native_rows, shortlist)
    packets = tp.all_gather(local, dim=0).view(tp.world_size, -1)
    return _merge(packets, info.top_ps, native_rows, shortlist, top_k=info.top_ks)
