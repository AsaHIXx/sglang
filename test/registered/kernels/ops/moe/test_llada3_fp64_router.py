# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 FP64 router equivalence on B8 batches and B16 adaptive widths."""

import pytest
import torch

from sglang.kernels.ops.moe.llada3_br16 import llada3_br16
from sglang.kernels.ops.moe.llada3_fp64_router import maybe_llada3_fp64_router
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 FP64 router requires SM90",
)


def _reference(x, weight):
    out = weight.new_empty((x.shape[0], weight.shape[0]))
    torch.addmm(out, x.double(), weight.T, beta=0, out=out)
    return out.float()


@pytest.mark.parametrize("rows", [4, *range(8, 65, 8), 88, 128, 256])
def test_router_replay(rows):
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(rows, 1536, device="cuda", generator=gen).bfloat16()
    # Tiny stores BF16 router weights and promotes them to FP64 during loading.
    weight = torch.randn(128, 1536, device="cuda", generator=gen).bfloat16().double()
    assert maybe_llada3_fp64_router(x, weight) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = maybe_llada3_fp64_router(x, weight)

    def check():
        graph.replay()
        expected = _reference(x, weight)
        assert torch.equal(actual, expected)
        assert torch.equal(actual.topk(8).indices, expected.topk(8).indices)
        if rows == 16:
            bias = torch.zeros(128, device=x.device)
            torch.testing.assert_close(
                llada3_br16(actual, bias),
                llada3_br16(expected, bias),
                rtol=0,
                atol=0,
            )
        if rows >= 8:
            bias = torch.zeros(128, device=x.device)
            torch.testing.assert_close(
                llada3_br16(actual, bias, width=8),
                llada3_br16(expected, bias, width=8),
                rtol=0,
                atol=0,
            )

    check()
    # FP32 accumulation can lose the middle term. The FP64 product sum
    # must preserve it, including a near tie at the expert cutoff.
    x.fill_(1)
    weight.zero_()
    weight[:, 0] = 2**30
    weight[:, 1] = 1
    weight[:, 2] = -(2**30)
    weight[:7, 3] = 1
    weight[8, 3] = 2**-20
    check()
    assert (actual[:, 7] == 1).all()
    assert (actual[:, 8] > actual[:, 7]).all()


def test_unsupported_layouts_fall_back():
    x = torch.zeros(16, 1536, dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros(128, 1536, dtype=torch.float64, device="cuda")
    assert maybe_llada3_fp64_router(x[:1], weight) is None
    assert maybe_llada3_fp64_router(x[:12], weight) is None
    assert maybe_llada3_fp64_router(x.repeat(17, 1), weight) is None
    assert maybe_llada3_fp64_router(x[::2], weight) is None
    assert maybe_llada3_fp64_router(x, weight[:64]) is None
    assert maybe_llada3_fp64_router(x, weight.float()) is None
    assert maybe_llada3_fp64_router(x.float(), weight) is None
