# SPDX-License-Identifier: Apache-2.0
"""Air TP4 TVCE routing and prepacked expert projections on CUDA graphs."""

import pytest
import torch

from sglang.kernels.ops.moe.llada3_air_route import air_route, prepare_air_router
from sglang.kernels.ops.moe.llada3_verify import short_verify_experts
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Air TVCE routing requires SM90.",
)


def _reference(logits, bias, preview):
    n = logits.shape[0]
    scores = logits.sigmoid()
    ranked = scores + bias
    if preview:
        offset = torch.arange(512, device=logits.device) * 3e-7
        pool = (ranked.amax(0) - offset).argsort(descending=True, stable=True)[:16]
        allowed = torch.zeros_like(bias, dtype=torch.bool)
        allowed[pool] = True
        ranked = ranked.masked_fill(~allowed, -10000) - offset
    else:
        # Select four groups by the sum of the top two biased scores.
        groups = ranked.view(n, 8, 64).topk(2).values.sum(-1)
        order = groups.argsort(descending=True, stable=True).argsort()
        ranked = ranked.masked_fill((order >= 4).repeat_interleave(64, 1), -torch.inf)
    ids = ranked.argsort(descending=True, stable=True)[:, :8]
    if preview:
        ids = ids.sort().values
    else:
        # Strict winners precede cutoff ties, each in ascending ID order.
        selected = ranked.gather(1, ids)
        keys = ids + 512 * (selected == selected[:, -1:])
        ids = ids.gather(1, keys.argsort())
    raw = scores.gather(1, ids)
    return raw / raw.sum(1, keepdim=True), ids.int()


@pytest.mark.parametrize("n,preview", [(4, False), (8, False), (16, False), (16, True)])
def test_air_route_replay(n, preview):
    run = prepare_air_router()
    assert run is not None
    gen = torch.Generator(device="cuda").manual_seed(6125)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    x = rand(n, 2560)
    gate = rand(512, 2560).mul_(0.012)
    bias = torch.zeros(512, device="cuda")
    w1 = rand(512, 384, 2560).mul_(0.03)
    w2 = rand(512, 2560, 192).mul_(0.07)

    def project():
        weights, ids, layout = air_route(run, x, gate, bias, preview=preview)
        result = short_verify_experts(
            x, w1, w2, weights, ids, 4.0, preview=preview, air_layout=layout
        )
        return weights, ids, result

    project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids, actual = project()
    for ties in (True, False):
        if ties:
            x.zero_()
        else:
            x.normal_(generator=gen)
            bias.normal_(std=0.05, generator=gen)
        original = x.clone()
        graph.replay()
        # Inputs are shared with the concurrent shared expert branch.
        assert torch.equal(x, original)
        expected_weights, expected_ids = _reference(
            x.float() @ gate.float().T, bias, preview
        )
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(weights, expected_weights, rtol=5e-6, atol=1e-7)
        expected = short_verify_experts(x, w1, w2, weights, ids, 4.0, preview=preview)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert air_route(run, x[:3], gate, bias, preview=preview) is None
    assert air_route(run, x, gate.float(), bias, preview=preview) is None
    if n != 16:
        assert air_route(run, x, gate, bias, preview=True) is None
    if preview:
        # Match the regular BR16 invalid-block policy.
        x[0, 0] = torch.nan
        graph.replay()
        assert torch.isnan(weights).all()
        assert ((ids >= 0) & (ids < 512)).all()


@pytest.mark.parametrize("bs", [2, 11, 16, 17, 32])
@pytest.mark.parametrize("preview", [True, False])
def test_batched_route_replay(bs, preview):
    run = prepare_air_router()
    assert run is not None
    gen = torch.Generator(device="cuda").manual_seed(27)
    n = bs * 8
    x = torch.zeros(n, 2560, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(512, 2560, dtype=x.dtype, device=x.device, generator=gen).mul_(
        0.02
    )
    bias = torch.zeros(512, device=x.device)

    def route():
        return air_route(run, x, gate, bias, preview=preview, batched=True)

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids, layout = route()

    for ties in (True, False):
        if not ties:
            x.normal_(generator=gen)
            bias.normal_(std=0.05, generator=gen)
        graph.replay()
        ref = [
            _reference(block.float() @ gate.float().T, bias, preview)
            for block in x.split(8)
        ]
        expected_weights, expected_ids = [torch.cat(chunk) for chunk in zip(*ref)]
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(weights, expected_weights, rtol=5e-6, atol=1e-7)
        capacity = min(n * 8 * 16, n * 8 + 512 * 15)
        order, experts, post = layout.split((capacity, capacity // 16, 1))
        total = post.item()
        assert 0 < total <= capacity and total % 16 == 0
        order = order[:total]
        live = order < n * 8
        # Every route appears exactly once; a popular expert can fill many tiles.
        assert torch.equal(
            order[live].sort().values, torch.arange(n * 8, device=x.device)
        )
        torch.testing.assert_close(
            experts.repeat_interleave(16)[:total][live], ids.flatten()[order[live]]
        )
    if preview:
        x[0, 0] = torch.nan
        graph.replay()
        assert torch.isnan(weights[:8]).all()
        torch.testing.assert_close(
            weights[8:], expected_weights[8:], rtol=5e-6, atol=1e-7
        )
