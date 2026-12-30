# SPDX-License-Identifier: Apache-2.0
"""Check exact agreement at rejection, correction and graph replay boundaries."""

import pytest
import torch

from sglang.kernels.ops.speculative.llada3_rejection import (
    calibrated_draft,
    try_rejection,
)
from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE
from sglang.srt.speculative.llada3_sampling import (
    Distribution,
    rejection_accept,
    verify_proposal,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 B16 fused rejection requires SM90",
)
@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("k", [20, 32])
def test_llada3_rejection(width, k):
    pending = width == 4
    n = width if pending else width - 1

    def distribution(rows, ids):
        words = ids.expand(1, rows, -1).contiguous()
        return Distribution(
            torch.zeros_like(words, dtype=torch.float), words, VOCAB_SIZE
        )

    p = distribution(width, torch.arange(k, device="cuda"))
    q = distribution(15, torch.arange(31, -1, -1, device="cuda"))
    x = torch.zeros((1, 15), device="cuda", dtype=torch.long)
    # Match the graph's sliced draw buffer. Short Verify must ignore the tail.
    draws = torch.zeros((1, 31), device="cuda")[:, 15:]
    q.weights[:, n:] = torch.nan
    draws[:, n:-1] = torch.nan
    x[:, n:] = -1
    p.weights[:, :n, 0] = 1
    q.weights[:, :n, -1] = 1
    if pending:
        p.weights[:, -1, 0] = 0.25
        p.weights[:, -1, 3] = 0.75
    else:
        p.weights[:, -1, 1] = 0.4
        p.weights[:, -1, 3] = 0.6

    assert try_rejection(p, q, x, draws, not pending) is None
    assert try_rejection(p, q, x, draws[:, :-1], pending) is None
    assert try_rejection(p, q, x, draws, pending) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        count, bonus = verify_proposal(
            p.weights, None, q, x, draws, last_is_pending=pending, target=p
        )

    def check(expected_count, expected_word=None):
        graph.replay()
        ref_count, ref_bonus = rejection_accept(
            p, q, x[:, :n], draws[:, :n], draws[:, -1], last_is_pending=pending
        )
        assert count.item() == ref_count.item() == expected_count
        if expected_count >= 0:
            assert bonus.item() == ref_bonus.item() == expected_word

    # Full acceptance, including an exact inverse-CDF boundary and trailing zeros.
    for coin, word in ((0.0, 1), (0.4, 3), (1.0, 3)):
        draws[:, -1] = coin
        check(width - 1, 0 if pending else word)

    # Equality rejects. The mass on ID 1 cancels despite opposite support order.
    for step in (n - 1, 0):
        p.weights[:, step, 0] = 0.25
        p.weights[:, step, 1] = 0.5
        p.weights[:, step, 3] = 0.25
        q.weights[:, step, -2:] = 0.5
        draws[:, step] = 0.5
        draws[:, -1] = 0
        check(step, 3)

    # Even after an earlier rejection, every active row must still be valid.
    q.weights[:, n - 1, -1] = 0
    check(-1)
    q.weights[:, n - 1, -1] = 0.5
    p.weights[:, -1] = torch.nan
    check(-1)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 fused rejection requires SM90",
)
@pytest.mark.parametrize("bs", [1, 3, 8, 32])
def test_b8_rejection_replay(bs):
    # Mirror the B8 graph buffers. Q can have a different support order than
    # P, and the shared draw buffer skips seven proposal draws on every row.
    gen = torch.Generator(device="cuda").manual_seed(77)

    def dist(width):
        ids = torch.rand(bs, width, 32, device="cuda", generator=gen).argsort()
        weights = torch.randn(ids.shape, device="cuda", generator=gen).softmax(-1)
        return Distribution(weights, ids, VOCAB_SIZE)

    p, q = dist(8), dist(7)
    x = torch.zeros(bs, 8, dtype=torch.long, device="cuda")[:, 1:]
    draws = torch.rand(bs, 15, device="cuda", generator=gen)[:, 7:]
    x.copy_(q.ids[..., 0])
    assert try_rejection(p, q, x, draws, False) is not None
    assert try_rejection(p, q, x, draws, True) is None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        count, bonus = verify_proposal(
            p.weights, None, q, x, draws, last_is_pending=False, target=p
        )

    def check():
        graph.replay()
        expected = rejection_accept(p, q, x, draws[:, :7], draws[:, -1])
        torch.testing.assert_close(count, expected[0])
        valid = count >= 0
        torch.testing.assert_close(bonus[valid], expected[1][valid])

    check()
    # Include a full acceptance and every possible rejection position.
    draws[:, :7] = 0
    draws[:, -1] = 1
    check()
    for i in range(7):
        p.weights[:, i] = 0
        p.weights[:, i, 0] = 1
        p.ids[:, i, 0] = 33
        draws[:, -1] = 0
        check()
        p.ids[:, i, 0] = x[:, i]
    q.weights[0, 0] = 0
    check()


@pytest.mark.parametrize("n", [7, 15])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_b16_draft(n, device):
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.version.cuda is None
    ):
        pytest.skip("CUDA unavailable")
    p = torch.zeros((1, n, 32), device=device)
    # Noncontiguous support and trailing zeros exercise both draw endpoints.
    p[..., 1:6:2] = p.new_tensor([0.5, 0.3, 0.2])
    raw = Distribution(
        p, torch.arange(31, -1, -1, device=device).expand_as(p), VOCAB_SIZE
    )
    draws = torch.linspace(0, 1, n, device=device).unsqueeze(0)
    weights = p.new_full((1, 15, 32), -1)
    ids = raw.ids.new_full(weights.shape, -1)
    x = ids.new_full((1, 15), -1)

    def run():
        calibrated_draft(raw, draws, weights=weights, ids=ids, candidates=x)

    def check():
        powers = p.new_tensor([1.0, 1.8, 3.0, 3.0] + [4.0] * (n - 4))
        mass = p.pow(powers.view(1, n, 1))
        ref = Distribution(mass / mass.sum(-1, keepdim=True), raw.ids, raw.vocab)
        torch.testing.assert_close(weights[:, :n], ref.weights)
        torch.testing.assert_close(weights[:, 0], p[:, 0], atol=0, rtol=0)
        torch.testing.assert_close(ids[:, :n], raw.ids)
        torch.testing.assert_close(x[:, :n], ref.sample(draws))
        for out in (weights, ids, x):
            assert (out[:, n:] == -1).all()

    run()
    check()
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        p[..., 1:6:2] = p.new_tensor([0.8, 0.125, 0.075])
        draws.copy_(draws.flip(-1))
        graph.replay()
        check()
