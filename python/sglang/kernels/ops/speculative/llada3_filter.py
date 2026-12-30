# SPDX-License-Identifier: Apache-2.0
"""Stable tiled Top-32 on LLaDA3 softmax probabilities."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["k"])
def _reduce_topk(
    X,
    Out,
    Weights,
    Ids,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    k,
    FIRST: tl.constexpr,
    LAST: tl.constexpr,
    Temp=None,
    Stats=None,
    START: tl.constexpr = 0,
    NUM_TILES: tl.constexpr = 0,
    TILE_PAD: tl.constexpr = 0,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < WIDTH
    x = tl.load(X + row * WIDTH + offsets, valid, other=0)
    if FIRST and Stats is not None:
        # Pack signed temperature-scaled logits in sortable order with
        # global IDs. Keep all tail mass for the global nucleus cutoff.
        t = tl.load(Temp)
        scaled = tl.div_rn(x.to(tl.float32), tl.where(t == 0, 1.0, t))
        scaled = tl.where(valid, scaled, -float("inf"))
        peak = tl.max(scaled, 0)
        shift = tl.where(peak == -float("inf"), 0.0, peak)
        slot = Stats + (row * NUM_TILES + tile) * 2
        tl.store(slot, peak)
        tl.store(slot + 1, tl.sum(tl.exp(scaled - shift), 0))
        bits = scaled.to(tl.int32, bitcast=True)
        bits = tl.where(scaled == 0.0, 0, bits)
        order = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        x = ((order.to(tl.int64) + 2147483648) << 24) | (
            0xFFFFFF - (START + offsets).to(tl.int64)
        )
    elif FIRST:
        # Match the reference signed int64 key even for NaN rows. A
        # probability tie is resolved by the smaller vocabulary ID.
        bits = x.to(tl.int32, bitcast=True)
        x = (bits.to(tl.int64) << 32) - offsets.to(tl.int64)
    keys = tl.topk(tl.where(valid, x, -9223372036854775808), 32)
    j = tl.arange(0, 32)
    if LAST and Stats is not None:
        i = tl.arange(0, TILE_PAD)
        slot = Stats + (row * NUM_TILES + i) * 2
        peaks = tl.load(slot, i < NUM_TILES, other=-float("inf"))
        mass = tl.load(slot + 1, i < NUM_TILES, other=0.0)
        mx = tl.max(peaks, 0)
        ref = tl.where(mx == -float("inf"), 0.0, mx)
        denom = tl.sum(mass * tl.exp(peaks - ref), 0)
        # Each rank contributes 32 keys and a packed (maximum, mass).
        packet = Out + row * 33
        tl.store(packet + j, keys)
        high = mx.to(tl.int32, bitcast=True).to(tl.int64) << 32
        low = denom.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        tl.store(packet + 32, high | low)
    elif LAST:
        ids = (-keys).to(tl.int32)
        bits = ((keys + ids.to(tl.int64)) >> 32).to(tl.int32)
        tl.store(Ids + row * k + j, ids, j < k)
        tl.store(Weights + row * k + j, bits.to(tl.float32, bitcast=True), j < k)
    else:
        tl.store(Out + (row * tl.cdiv(WIDTH, BLOCK) + tile) * 32 + j, keys)


def can_select_top32(x: torch.Tensor, k: int) -> bool:
    return (
        torch.version.cuda is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and x.is_contiguous()
        and 0 < k <= 32
        and x.shape[-1] >= 32768
        and 0 < x.numel() < 2**31
        and x.numel() // x.shape[-1] <= 65535
        and hasattr(tl, "topk")
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


def top32(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge disjoint tiles in decreasing (probability, -token_id) order.

    A token outside the best 32 of one tile cannot enter the global top
    32. Only the tile winners (including their original IDs) need storage.
    """
    block = 512
    width = x.shape[-1]
    shape = (*x.shape[:-1], k)
    weights = x.new_empty(shape)
    ids = x.new_empty(shape, dtype=torch.long)
    rows = x.numel() // width
    first = True
    while True:
        tiles = triton.cdiv(width, block)
        last = tiles == 1
        output = None if last else x.new_empty((rows, tiles, 32), dtype=torch.int64)
        _reduce_topk[(tiles, rows)](
            x, output, weights, ids, width, block, k, first, last, num_warps=1
        )
        if last:
            return weights, ids
        x, width, first = output, tiles * 32, False


@triton.jit
def _group_key(X, offsets, WIDTH: tl.constexpr):
    valid = offsets < WIDTH
    bits = tl.load(X + offsets, valid, other=0.0).to(tl.int32, bitcast=True)
    key = (bits.to(tl.int64) << 32) - offsets.to(tl.int64)
    return tl.where(valid, key, -9223372036854775808)


@triton.jit
def _group_peaks(X, Peaks, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    keys = _group_key(X + row * WIDTH, offsets, WIDTH)
    peaks = tl.max(tl.reshape(keys, (BLOCK // 32, 32)), axis=1)
    slot = row * tl.cdiv(WIDTH, BLOCK) + tile
    tl.store(Peaks + slot * 32 + tl.arange(0, 32), tl.topk(peaks, 32))


@triton.jit
def _select_groups(Peaks, Groups, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    peaks = tl.load(Peaks + row * N + j, j < N, other=-9223372036854775808)
    winner_ids = (-tl.topk(peaks, 32)).to(tl.int32)
    tl.store(Groups + row * 32 + tl.arange(0, 32), winner_ids // 32)


@triton.jit
def _rank_groups(X, Groups, Weights, Ids, WIDTH: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 32 * 32)
    offsets = tl.load(Groups + row * 32 + j // 32) * 32 + j % 32
    keys = tl.topk(_group_key(X + row * WIDTH, offsets, WIDTH), 32)
    ids = (-keys).to(tl.int32)
    bits = ((keys + ids.to(tl.int64)) >> 32).to(tl.int32)
    pos = tl.arange(0, 32)
    tl.store(Weights + row * K + pos, bits.to(tl.float32, bitcast=True), pos < K)
    tl.store(Ids + row * K + pos, ids, pos < K)


def grouped_top32(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the 32 best groups, then rerank every token in those groups.

    A group outside the top 32 by maximum (probability, -token_id) cannot
    contribute a winner. At least 32 distinct tokens already outrank its
    best member. Keeping every member of a winning group handles both
    ties and the case where all winners fall in the same group.
    """
    assert x.ndim == 3 and x.shape[0] == 1 and can_select_top32(x, k)
    _, rows, width = x.shape
    block = 8192
    tiles = triton.cdiv(width, block)
    peaks = x.new_empty((rows, tiles, 32), dtype=torch.int64)
    groups = x.new_empty((rows, 32), dtype=torch.int32)
    weights = x.new_empty((1, rows, k))
    ids = x.new_empty(weights.shape, dtype=torch.long)
    _group_peaks[(tiles, rows)](x, peaks, width, block, num_warps=4)
    _select_groups[(rows,)](
        peaks, groups, tiles * 32, triton.next_power_of_2(tiles * 32), num_warps=4
    )
    _rank_groups[(rows,)](x, groups, weights, ids, width, k, num_warps=4)
    return weights, ids


@triton.jit
def _normalize_nucleus(Weights, Cdf, TopK, TopP, Out, K: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 32)
    pos = row * K + j
    weights = tl.load(Weights + pos, j < K, other=0.0)
    cdf = tl.load(Cdf + pos, j < K, other=0.0)
    keep = (j < tl.load(TopK)) & (cdf - weights <= tl.load(TopP))
    kept = tl.where(keep, weights, 0.0)
    total = tl.sum(kept, axis=0)
    # Preserve subnormal probabilities. tl.div_rn can lower to div.rn.ftz.
    normalized = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[kept, total],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(Out + pos, normalized, j < K)


def normalize_nucleus(
    weights: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """Keep the native FP32 scans at their original 20- and 32-wide shapes."""
    assert weights.ndim == 3 and weights.shape[0] == 1 and weights.shape[-1] in (20, 32)
    assert weights.is_contiguous() and weights.dtype == torch.float32
    assert top_k.numel() == top_p.numel() == 1
    out = torch.empty_like(weights)
    _normalize_nucleus[(weights.shape[1],)](
        weights, weights.cumsum(-1), top_k, top_p, out, weights.shape[-1], num_warps=1
    )
    return out
