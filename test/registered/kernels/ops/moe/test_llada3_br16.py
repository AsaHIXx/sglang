# SPDX-License-Identifier: Apache-2.0
"""Per-request preview routing, including isolated CUDA graph padding rows."""

import pytest
import torch

from sglang.kernels.ops.moe.llada3_br16 import llada3_br16
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(logits, bias, width=16):
    def clipped(scores, k):
        threshold = scores.topk(k).values[..., -1:]
        selected = scores >= threshold
        return selected & (selected.cumsum(-1) <= k)

    raw = logits.view(-1, width, bias.numel()).sigmoid()
    scores = raw + bias
    offset = torch.arange(bias.numel(), device=bias.device).float() * 3e-7
    allowed = clipped(scores.amax(dim=1) - offset, 16)
    masked = scores.masked_fill(~allowed[:, None], -10000.0)
    ids = clipped(masked - offset, 8).nonzero()[:, -1].reshape(-1, 8)
    values = raw.view_as(logits).gather(1, ids)
    weights = torch.where(
        values.amax(dim=1, keepdim=True) > 1e-30,
        values / values.sum(1, keepdim=True),
        0.125,
    )
    return weights, ids.int()


@pytest.mark.parametrize("experts,width", [(128, 8), (128, 16), (512, 8), (512, 16)])
def test_replay_isolates_padded_blocks(experts, width):
    gen = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn((32, experts), device="cuda", generator=gen)
    bias = torch.randn(experts, device="cuda", generator=gen) * 0.05
    llada3_br16(logits, bias, width=width)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = llada3_br16(logits, bias, width=width)

    def check():
        graph.replay()
        expected, indices = _reference(logits, bias, width)
        torch.testing.assert_close(ids, indices)
        torch.testing.assert_close(weights, expected)

    check()
    logits[:width].zero_()
    logits[width:].fill_(-1000)
    bias.zero_()
    check()
    # A small increase at the high end cannot overcome the expert ID offset.
    bias[-1] = 1e-5
    check()
    # Exercise the finite sentinel and cutoff ties with extreme biases.
    bias.fill_(-12000)
    check()
    bias.fill_(1e8)
    check()


@pytest.mark.parametrize("experts", [128, 512])
def test_nonfinite_scores_keep_expert_ids_in_bounds(experts):
    logits = torch.zeros((32, experts), device="cuda")
    bias = torch.zeros(experts, device="cuda")
    for value in (float("nan"), float("inf"), -float("inf")):
        logits[16:].fill_(value)
        weights, ids = llada3_br16(logits, bias)
        assert ((ids >= 0) & (ids < experts)).all()
        assert weights[:16].isfinite().all()
        assert weights[16:].isnan().all()

    logits.zero_()
    bias[-1] = float("nan")
    weights, ids = llada3_br16(logits, bias)
    assert ((ids >= 0) & (ids < experts)).all()
    assert weights.isnan().all()


def test_tiny_b16_single_block_matches_padded_replay():
    gen = torch.Generator(device="cuda").manual_seed(291)
    logits = torch.randn((32, 128), device="cuda", generator=gen)
    bias = torch.zeros(128, device="cuda")
    llada3_br16(logits[:16], bias)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = llada3_br16(logits[:16], bias)

    def check():
        graph.replay()
        expected, indices = llada3_br16(logits, bias)
        torch.testing.assert_close(ids, indices[:16])
        torch.testing.assert_close(
            weights, expected[:16], rtol=0, atol=0, equal_nan=True
        )

    check()
    logits[:16].zero_()
    check()
    # An invalid expert poisons the block weights but must not reset
    # unrelated expert IDs to a different shortlist in the split row path.
    logits[7, 2] = torch.inf
    check()
    logits[7, 2] = 0.0
    bias[3] = torch.nan
    check()


@pytest.mark.parametrize("experts", [128, 512])
def test_adjacent_b8_requests_do_not_share_expert_candidates(experts):
    logits = torch.full((16, experts), -5.0, device="cuda")
    bias = torch.zeros(experts, device="cuda")
    logits[:8, :16] = 3.0
    logits[8:, 16:32] = 2.0
    weights, ids = llada3_br16(logits, bias, width=8)
    torch.testing.assert_close((weights, ids), _reference(logits, bias, 8))
    assert (ids[:8] < 16).all()
    assert (ids[8:] >= 16).all()
    logits[9, 0] = torch.nan
    after, _ = llada3_br16(logits, bias, width=8)
    torch.testing.assert_close(after[:8], weights[:8])
    assert after[8:].isnan().all()


def test_air_row_groups_share_one_block_selection():
    # Locally attractive expert pairs differ by group. Every row must still
    # pick from its own *block's* shortlist, including across padded blocks.
    logits = torch.full((32, 512), -5.0, device="cuda")
    bias = torch.zeros(512, device="cuda")
    for row in range(32):
        logits[row, row * 16 : (row + 1) * 16] = 1.0 + (row % 16) / 8
    actual = llada3_br16(logits, bias)
    expected = _reference(logits, bias)
    torch.testing.assert_close(actual, expected)
    logits[6, 18] = torch.nan
    weights, ids = llada3_br16(logits, bias)
    assert weights[:16].isnan().all()
    torch.testing.assert_close(weights[16:], expected[0][16:])
    torch.testing.assert_close(ids[16:], expected[1][16:])


@pytest.mark.parametrize("shape", [(8, 128), (16, 256), (17, 512)])
def test_reject_other_layouts(shape):
    with pytest.raises(ValueError, match="BR16"):
        llada3_br16(
            torch.zeros(shape, device="cuda"), torch.zeros(shape[1], device="cuda")
        )
