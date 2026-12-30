# SPDX-License-Identifier: Apache-2.0
"""BF16 LLaDA3 expert projections for W4/W8 verification and B16 graphs."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack_routes(Ids, Table, W: tl.constexpr, EXPERTS: tl.constexpr):
    # Flatten [W, 8] assignments. Each compact group contains at most one
    # assignment per token. Split repeated ids in a row by occurrence rank.
    P: tl.constexpr = W * 8
    j = tl.arange(0, P)
    expert = tl.load(Ids + j)
    # Reserve one non-overlapping sentinel for a dropped assignment.
    expert = tl.where((expert >= 0) & (expert < EXPERTS), expert, EXPERTS)
    row = tl.reshape(expert, (W, 8))
    k = tl.arange(0, 8)
    earlier = k[:, None] > k[None, :]
    equal = row[:, :, None] == row[:, None, :]
    rank = tl.sum((equal & earlier[None, :, :]).to(tl.int32), 2)
    key = expert + (EXPERTS + 1) * tl.reshape(rank, (P,))
    same = key[:, None] == key[None, :]
    first = tl.min(tl.where(same, j[None, :], P), 1) == j
    # Nibble t is zero for missing token t, otherwise top-k slot + 1.
    bits = (1 + j % 8).to(tl.uint32) << (4 * (j // 8))
    route = tl.sum(tl.where(same, bits[None, :], 0), 1, dtype=tl.uint32)
    pos = tl.cumsum(first.to(tl.int32), 0) - 1
    tl.store(Table + pos, expert, first)
    tl.store(Table + P + pos, route, first)
    tl.store(Table + 2 * P, tl.sum(first.to(tl.int32), 0))


@triton.jit
def _pack_b16(Ids, Table, EXPERTS: tl.constexpr):
    # One warp per assignment. The first row containing occurrence k of an
    # expert owns its projection. Other rows leave a negative sentinel for
    # the corresponding CTA to skip. Each word packs eight 4-bit slots.
    pair = tl.program_id(0)
    slots = tl.arange(0, 8)
    rows = tl.arange(0, 16)
    ids = tl.load(Ids + rows[:, None] * 8 + slots[None, :])
    ids = tl.where((ids >= 0) & (ids < EXPERTS), ids, EXPERTS)
    row_ids = tl.load(Ids + (pair // 8) * 8 + slots)
    row_ids = tl.where((row_ids >= 0) & (row_ids < EXPERTS), row_ids, EXPERTS)
    expert = tl.load(Ids + pair)
    expert = tl.where((expert >= 0) & (expert < EXPERTS), expert, EXPERTS)
    rank = tl.sum(((row_ids == expert) & (slots < pair % 8)).to(tl.int32), 0)
    matched = tl.sum(tl.where(ids == expert, 1 << slots[None, :], 0), 1)
    # Discard earlier occurrences, including duplicates in the same top-k.
    for i in tl.static_range(7):
        matched = tl.where(rank > i, matched & (matched - 1), matched)
    slot = libdevice.ffs(matched)
    first = tl.sum(((rows < pair // 8) & (slot > 0)).to(tl.int32), 0) == 0
    bits = slot.to(tl.uint32) << (4 * (rows % 8))
    lo = tl.sum(tl.where(rows < 8, bits, 0), 0, dtype=tl.uint32)
    hi = tl.sum(tl.where(rows >= 8, bits, 0), 0, dtype=tl.uint32)
    tl.store(Table + pair, tl.where(first, expert, -1))
    tl.store(Table + 128 + pair, lo)
    tl.store(Table + 256 + pair, hi)


@triton.jit
def _air_rank(Ids, Counts, Rank, Sorted, n, padded):
    # Split the histogram across eight independent counters per expert.
    # A route's returned atomic rank is local to its stripe.
    pid = tl.program_id(0)
    i = pid * 128 + tl.arange(0, 128)
    expert = tl.load(Ids + i, i < n, -1)
    expert = tl.where((expert >= 0) & (expert < 512), expert, -1)
    bin_id = (pid % 8) * 528 + expert + 1
    rank = tl.atomic_add(Counts + bin_id, 1, i < n, sem="relaxed")
    tl.store(Rank + i, rank, i < n)
    j = pid * 256 + tl.arange(0, 256)
    tl.store(Sorted + j, n, j < padded)


@triton.jit
def _air_offsets(Counts, Post, Experts, BLOCK: tl.constexpr):
    # Bin zero is reserved for filtered IDs (-1), as in sgl_kernel.
    # Each stripe is aligned to 16 ints. Count only real bins.
    bins = tl.arange(0, 1024)
    offset = tl.arange(0, 8)[:, None] * 528 + bins[None, :]
    counts = tl.load(Counts + offset, bins[None, :] < 513, 0)
    blocks = (tl.sum(counts, 0) + BLOCK - 1) // BLOCK
    tile = tl.cumsum(blocks, 0) - blocks
    tl.store(Post, tl.sum(blocks, 0) * BLOCK)
    starts = tl.cumsum(counts, 0) - counts + tile[None, :] * BLOCK
    tl.store(Counts + offset, starts, bins[None, :] < 513)
    for b in range(tl.max(blocks, 0)):
        tl.store(Experts + tile + b, bins - 1, b < blocks)


@triton.jit
def _air_scatter(Ids, Starts, Rank, Sorted, n):
    pid = tl.program_id(0)
    i = pid * 128 + tl.arange(0, 128)
    expert = tl.load(Ids + i, i < n, -1)
    expert = tl.where((expert >= 0) & (expert < 512), expert, -1)
    rank = tl.load(Rank + i, i < n, 0)
    start = tl.load(Starts + (pid % 8) * 528 + expert + 1)
    tl.store(Sorted + start + rank, i, i < n)


def _align_air_prefill(ids, tile):
    """Group Air's 8 routes per row into 64-row tiles for 512 experts."""
    n = ids.numel()
    # At most tile - 1 padding slots for each of 512 experts and the
    # filtered-ID bucket. Only whole tiles are read by _verify_projection.
    padded = n + 513 * (tile - 1)
    sorted_ids = ids.new_empty(padded)
    expert_ids = ids.new_empty(triton.cdiv(padded, tile))
    post = ids.new_empty(1)
    counts = ids.new_zeros((8, 528))
    rank = torch.empty_like(ids)
    programs = max(triton.cdiv(n, 128), triton.cdiv(padded, 256))
    _air_rank[(programs,)](ids, counts, rank, sorted_ids, n, padded)
    _air_offsets[(1,)](counts, post, expert_ids, tile, num_warps=8)
    _air_scatter[(triton.cdiv(n, 128),)](ids, counts, rank, sorted_ids, n)
    return sorted_ids, expert_ids, post


@triton.jit
def _verify_projection(
    X,
    B,
    Weight,
    Table,
    Y,
    W: tl.constexpr,
    GATE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    EXPERTS: tl.constexpr,
    LIMIT: tl.constexpr = None,
    ALIGNED: tl.constexpr = False,
):
    P: tl.constexpr = W * 8
    K: tl.constexpr = HIDDEN if GATE else INTERMEDIATE
    N: tl.constexpr = 2 * INTERMEDIATE if GATE else HIDDEN
    tl.static_assert(N % BN == 0 and K % BK == 0)
    pid = tl.program_id(0)
    group = pid // (N // BN)
    block = pid % (N // BN)
    if ALIGNED:
        order, expert_ids, valid_tokens, total = Table
        if group * W >= tl.load(valid_tokens):
            return
        expert = tl.load(expert_ids + group)
        valid = (expert >= 0) & (expert < EXPERTS)
        expert = tl.where(valid, expert, 0)
        pair = tl.load(order + group * W + tl.arange(0, W))
        slot = (pair >= 0) & (pair < total)
        pair = tl.where(slot, pair, 0)
        rows = pair // 8
    else:
        if W == 16:
            expert = tl.load(Table + group)
            if expert < 0:
                return
        else:
            if group >= tl.load(Table + 2 * P):
                return
            expert = tl.load(Table + group)
        valid = expert < EXPERTS
        expert = tl.where(valid, expert, 0)
        bits = tl.load(Table + P + group)
        rows = tl.arange(0, W)
        if W == 16:
            bits = tl.where(rows < 8, bits, tl.load(Table + 2 * P + group))
        slot = (bits >> (4 * (rows % 8))) & 15
        # The inactive lanes read an in-bounds row and never write it.
        pair = rows * 8 + ((slot - 1) & 7)
    cols = tl.arange(0, BN)
    if GATE:
        xrow = rows
        half: tl.constexpr = BN // 2
        c = block * half + cols % half + (cols // half) * INTERMEDIATE
    else:
        xrow = pair
        c = block * BN + cols

    # W8 uses the short N dimension of the MMA. W4 benefits from
    # contiguous input rows in the original orientation on SM90.
    if W == 8:
        acc = tl.zeros((BN, W), tl.float32)
    else:
        acc = tl.zeros((W, BN), tl.float32)
    kk = tl.arange(0, BK)
    for start in range(0, K, BK):
        b = tl.load(B + (expert * N + c[:, None]) * K + (start + kk[None, :]))
        x = tl.load(X + xrow[:, None] * K + (start + kk[None, :]))
        if W == 8:
            acc += tl.dot(b, tl.trans(x))
        else:
            acc += tl.dot(x, tl.trans(b))
    if W == 8:
        acc = tl.trans(acc)
    if GATE:
        # Round both projections before SiLU, as in the generic fused kernel.
        gate, up = tl.split(
            tl.permute(tl.reshape(acc.to(tl.bfloat16), (W, 2, half)), (0, 2, 1))
        )
        v = gate.to(tl.float32)
        u = up.to(tl.float32)
        if LIMIT is None:
            y = (v / (1.0 + tl.exp(-v))) * u
        else:
            # Match the target's compiled _swiglu_silu_clamp_mul: no
            # intermediate BF16 rounding between SiLU, clamp and multiply.
            activation = v / (1.0 + libdevice.exp(-v))
            activation = tl.minimum(activation, LIMIT, tl.PropagateNan.ALL)
            u = tl.maximum(u, -LIMIT, tl.PropagateNan.ALL)
            y = activation * tl.minimum(u, LIMIT, tl.PropagateNan.ALL)
        out = block * half + tl.arange(0, half)
        tl.store(
            Y + pair[:, None] * INTERMEDIATE + out[None, :],
            y.to(tl.bfloat16),
            slot[:, None] != 0,
        )
    else:
        weight = tl.load(Weight + pair)
        y = tl.where(valid, acc * weight[:, None], 0.0).to(tl.bfloat16)
        tl.store(Y + pair[:, None] * HIDDEN + c[None, :], y, slot[:, None] != 0)


def _batched_tiles(hidden, rows, *, preview, tokenwise):
    """Shared M for alignment and both GEMMs, then (N, K, warps, stages)."""
    if hidden == 2560:
        gate = (
            (64, 128, 2, 2)
            if preview and not tokenwise and rows <= 80
            else (32, 256, 2, 3)
        )
        down = (32, 64, 2, 3) if rows <= 8 else (128, 64, 4, 2)
        return 16, gate, down
    if tokenwise:
        return 16, (32 if rows <= 8 else 64, 128, 2, 2), (64, 64, 4, 3)
    if not preview:
        return 16, (128 if 32 < rows <= 96 else 64, 128, 4, 2), (64, 64, 4, 3)
    tile = 16 if rows <= 80 else 32
    down = (128, 64, 4, 2) if tile == 16 else (64, 64, 4, 3)
    return tile, (64, 128, 2, 2), down


def short_verify_experts(
    x,
    w1,
    w2,
    weights,
    ids,
    limit,
    *,
    preview=False,
    align=None,
    air_layout=None,
    tokenwise=False
):
    """Return [width, 8, hidden] in router order, or None for unsupported layouts."""
    width, hidden = x.shape
    batched = align is not None
    if not x.is_cuda or (not batched and width not in (4, 8, 16)):
        return None
    if width == 16 and hidden == 1536 and limit is not None:
        return None
    if tokenwise and (not batched or not 2 <= width <= 1024):
        return None
    tile = width
    up_k = 128
    up_warps = down_warps = 2
    up_stages = 4 if width == 4 else 3
    down_stages = 3 if width == 16 and not preview else 2
    prefill = batched and hidden == 2560 and width in (4096, 8192)
    if prefill:
        experts, intermediate = 512, 192
        tile = 64
        up_n, up_k, up_warps, up_stages = 128, 64, 4, 3
        down_n, down_k, down_warps, down_stages = 128, 64, 4, 3
    elif batched:
        if not tokenwise and width not in range(16, 257, 8):
            return None
        # The TP8 Air shard (96 columns) would need a partial K reduction.
        # The wrapper never exposes an incomplete tile to the projection.
        if hidden == 1536 and limit is None and w2.size(-1) in (128, 256, 512):
            experts = 128
        elif hidden == 2560 and limit in (None, 4.0) and w2.size(-1) in (192, 384, 768):
            experts = 512
        else:
            return None
        intermediate = w2.size(-1)
        tile, up, down = _batched_tiles(
            hidden, width, preview=preview, tokenwise=tokenwise
        )
        up_n, up_k, up_warps, up_stages = up
        down_n, down_k, down_warps, down_stages = down
    elif hidden == 1536:  # Tiny TP1
        experts, intermediate = 128, 512
        up_n, down_n, down_k = (32 if width == 4 else 64), 32, 128
        if width == 16 and preview:
            down_n, down_k = 32, 64
    elif hidden == 2560:  # Air TP4
        experts, intermediate = 512, 192
        up_n, down_n, down_k = 32, 64, 64
    else:
        return None
    if not (
        w1.shape == (experts, 2 * intermediate, hidden)
        and w2.shape == (experts, hidden, intermediate)
        and weights.shape == ids.shape == (width, 8)
        and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and ids.dtype == torch.int32
        and all(
            t.is_contiguous() and t.device == x.device
            for t in (x, w1, w2, weights, ids)
        )
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    ):
        return None
    pairs = width * 8
    groups = pairs
    aligned = batched or (air_layout is not None and width == 16)
    if air_layout is not None:
        from sglang.kernels.ops.moe.llada3_air_route import air_layout_size

        if tokenwise or prefill:
            return None
        capacity, groups = air_layout_size(width, batched=batched)
        if not (
            hidden == 2560
            and air_layout.shape == (capacity + groups + 1,)
            and air_layout.device == x.device
            and air_layout.dtype == torch.int32
            and air_layout.is_contiguous()
        ):
            return None
        if width == 16 or batched:
            # The Air router emits aligned 16-row tiles in expert order.
            table = (*air_layout.split((capacity, groups, 1)), pairs)
        else:
            table = air_layout
    elif batched:
        # The B8 batch may route more than 16 tokens to one expert.
        # Use the runner's aligned slots across requests, including padding.
        slots = _align_air_prefill(ids, tile) if prefill else align(ids, tile, experts)
        table = (*slots, pairs)
        groups = table[1].numel()
    elif width == 16:
        table = ids.new_empty(3 * pairs)
        _pack_b16[(pairs,)](ids, table, experts, num_warps=1)
    else:
        table = ids.new_empty(2 * pairs + 1)
        _pack_routes[(1,)](ids, table, width, experts, num_warps=4)
    # The packed Air B16 route uses different projection tiles for BR16
    # Draft and token-wise Verify. Keep the original tiles for unpacked IDs.
    if not batched and width == 16 and hidden == 2560:
        if air_layout is not None:
            up_k, up_stages = (256, 3) if preview else (128, 4)
            down_warps, down_stages = 4, 2
        elif not preview:
            up_k = 256
    out = x.new_empty((width, 8, hidden))
    mid = torch.empty((pairs, intermediate), device=x.device, dtype=x.dtype)
    _verify_projection[(groups * (2 * intermediate // up_n),)](
        x,
        w1,
        weights,
        table,
        mid,
        tile,
        True,
        up_n,
        up_k,
        hidden,
        intermediate,
        experts,
        limit,
        ALIGNED=aligned,
        num_warps=up_warps,
        num_stages=up_stages,
    )
    _verify_projection[(groups * (hidden // down_n),)](
        mid,
        w2,
        weights,
        table,
        out,
        tile,
        False,
        down_n,
        down_k,
        hidden,
        intermediate,
        experts,
        ALIGNED=aligned,
        num_warps=down_warps,
        num_stages=down_stages,
    )

    return out


@triton.jit
def _sum_shared(
    X, Shared, Output, BLOCK: tl.constexpr, H: tl.constexpr, FTZ: tl.constexpr
):
    # Match the SM90 Triton reduction order and its BF16 boundary before
    # adding the shared branch. A tree reduction changes cancellation.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = X + (idx % H + (idx // H) * (8 * H))
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for slot in tl.static_range(8):
        value = tl.load(p + slot * H).to(tl.float32)
        if FTZ:
            # Above 32 rows the native CUDA reduction flushes subnormals.
            acc = tl.inline_asm_elementwise(
                "add.rn.ftz.f32 $0, $1, $2;",
                constraints="=f,f,f",
                args=[acc, value],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            acc += value
    scaled = (acc * 2.5).to(tl.bfloat16)
    shared = tl.load(Shared + idx).to(tl.float32)
    tl.store(Output + idx, scaled.to(tl.float32) + shared)


def sum_shared(values, shared):
    """Fuse the SM90 routed reduction and shared addition after the stream join."""
    assert values.shape == (shared.shape[0], 8, shared.shape[1])
    assert values.dtype == shared.dtype == torch.bfloat16
    assert values.device == shared.device
    assert values.is_contiguous() and shared.is_contiguous()
    assert shared.numel() % 128 == 0
    output = torch.empty_like(shared)
    _sum_shared[(output.numel() // 128,)](
        values, shared, output, 128, output.shape[-1], output.shape[0] > 32, num_warps=1
    )
    return output
