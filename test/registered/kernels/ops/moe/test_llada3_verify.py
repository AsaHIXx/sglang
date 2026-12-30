# SPDX-License-Identifier: Apache-2.0
"""Check LLaDA3 short verify projections against the current SGLang runner."""

import pytest
import torch

from sglang.kernels.ops.moe.llada3_verify import short_verify_experts, sum_shared
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=14, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="The short verify projection is specialized for SM90.",
)


@pytest.mark.parametrize(
    "width,hidden,inter,experts,limit,preview",
    [
        (width, h, i, e, limit, False)
        for width in (4, 8)
        for h, i, e, limit in [
            (1536, 512, 128, None),
            (2560, 192, 512, None),
            (2560, 192, 512, 4.0),
        ]
    ]
    + [(16, 1536, 512, 128, None, preview) for preview in (False, True)]
    + [
        (16, 2560, 192, 512, limit, preview)
        for preview in (False, True)
        for limit in (None, 4.0)
    ]
    + [(4096, 2560, 192, 512, None, False), (8192, 2560, 192, 512, 4.0, False)]
    + [(n, 1536, 256, 128, None, False) for n in (24, 32, 40, 48, 56, 64)],
)
def test_short_verify_replay(width, hidden, inter, experts, limit, preview):
    _check_graph(width, hidden, inter, experts, limit, preview, batched=width > 16)


@pytest.mark.parametrize(
    "hidden,inter,experts,limit",
    [
        (1536, 128, 128, None),
        (1536, 512, 128, None),
        (2560, 192, 512, 4.0),
        (2560, 384, 512, None),
        (2560, 768, 512, 4.0),
    ],
)
@pytest.mark.parametrize(
    "width,preview,tokenwise",
    [
        (4, False, True),
        (16, True, False),
        (88, True, False),
        (256, False, False),
        (1024, False, True),
    ],
)
def test_batched_replay(width, hidden, inter, experts, limit, preview, tokenwise):
    _check_graph(
        width, hidden, inter, experts, limit, preview, batched=True, tokenwise=tokenwise
    )


def _check_graph(
    width, hidden, inter, experts, limit, preview, *, batched, tokenwise=False
):
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs

    gen = torch.Generator(device="cuda").manual_seed(79)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    x = rand(width, hidden)
    w1 = rand(experts, 2 * inter, hidden).mul_(2 / hidden**0.5)
    w2 = rand(experts, hidden, inter).mul_(inter**-0.5)
    shared = rand(width, hidden)
    weights = torch.rand(width, 8, device="cuda", generator=gen)
    ids = torch.arange(width * 8, device="cuda", dtype=torch.int32).view(width, 8)
    ids.remainder_(experts)
    routed = StandardTopKOutput(weights, ids, None)
    config = MoeRunnerConfig(
        num_experts=experts,
        num_local_experts=experts,
        top_k=8,
        routed_scaling_factor=2.5,
        gemm1_clamp_limit=limit,
        inplace=True,
    )

    def run():
        return sum_shared(
            short_verify_experts(
                x,
                w1,
                w2,
                weights,
                ids,
                limit,
                preview=preview,
                align=moe_align_block_size if batched else None,
                tokenwise=tokenwise,
            ),
            shared,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()

    def check():
        graph.replay()
        expected = fused_experts(x.clone(), w1, w2, routed, config) + shared
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    with use_context(create_context(ServerArgs(model_path="dummy"), role="scheduler")):
        check()
        # Rebuild the compact table on replay. All eight slots can target
        # one expert, including the high nibble of the eighth token.
        ids.fill_(experts - 1)
        check()
        ids.random_(0, experts, generator=gen)
        check()
        if width in (4096, 8192):
            # Keep the invalid-ID bucket separate from real experts on replay.
            ids[:, ::2] = -1
            ids[:8, 1] = 0
            ids[-8:, 1] = experts - 1
            check()
        if inter == 256:
            # Eight independent drafts can reuse experts across BR16 sets.
            ids.copy_(
                torch.rand((width, 16), device="cuda", generator=gen)
                .topk(8, dim=-1)
                .indices
            )
            x.neg_()
            check()
        if width == 16:
            # Reuse a limited expert set and change the high nibble in both
            # route words. Repeated experts must not alias their outputs.
            ids.random_(0, 16, generator=gen)
            ids[:, -1] = 1
            ids[[7, 15], -2] = 1
            check()
            ids.copy_(
                torch.rand((16, 16), device="cuda", generator=gen)
                .topk(8, dim=-1)
                .indices
            )
            x.neg_()
            check()

    assert short_verify_experts(x, w1[:, :-2], w2, weights, ids, limit) is None
    assert short_verify_experts(x, w1, w2, weights, ids.long(), limit) is None
    assert short_verify_experts(x[:3], w1, w2, weights, ids, limit) is None
