# SPDX-License-Identifier: Apache-2.0
"""Replay Air's conditional TVCE draws against the split score and filter kernels."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.llada3_correction import (
    CorrectionContinuation,
    corrected_tokens,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=6, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="LLaDA3 correction kernels require CUDA SM80+",
)
@torch.no_grad()
def test_tvce_fused_draw_replay():
    gen = torch.Generator(device="cuda").manual_seed(123)
    scratch = CorrectionContinuation("cuda", learned=True, fuse_draw=True)
    features = scratch.features
    for t in features:
        if t.dtype == torch.long:
            t.random_(0, 157184, generator=gen)
        else:
            t.normal_(std=0.2, generator=gen)
    features.alpha.uniform_(0.25, 8, generator=gen)
    features.eta.uniform_(0, 2, generator=gen)
    state = torch.randn((1, 512), device="cuda", generator=gen)
    recurrent = torch.randn((1536, 512), device="cuda", generator=gen) * 0.04
    proj = (torch.randn((1024, 512), device="cuda", generator=gen) * 0.04).bfloat16()
    info = SimpleNamespace(
        temperatures=state.new_ones((1, 1)),
        top_ps=state.new_ones(1),
        top_ks=torch.full((1,), 20, device="cuda", dtype=torch.int32),
    )
    rank = features.ids.new_zeros(1)
    parent = rank.clone()
    draws = state.new_zeros((1, 15))

    def propose(width, continuation):
        q = state.new_zeros((1, 15, 32))
        support = rank.new_full(q.shape, -1)
        args = (info, draws, (1.0,) * 4, q, support)
        tokens = corrected_tokens(
            features, state, recurrent, proj, parent, rank.clone(), *args, continuation
        )
        if continuation is not None and width > 4:
            continuation.finish(width, recurrent, proj, *args, tokens)
        return tokens, q, support

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for width in (4, 8, 16):
            propose(width, scratch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = propose(width, scratch)
            # Change the initial parent each replay, including the fallback
            # rank 20 when the native first draw is outside the raw shortlist.
            for first, p in ((20, 0.95), (0, 1.0), (19, 0.8), (20, 0.9)):
                rank.fill_(first)
                if first == 20:
                    parent.fill_(157184)
                else:
                    parent.copy_(features.ids[:, 0, first])
                info.top_ps.fill_(p)
                draws.uniform_(generator=gen)
                graph.replay()
                reference = propose(width, None)
                n = max(4, width - 1)
                for got, want in zip(actual, reference, strict=True):
                    torch.testing.assert_close(got[:, :n], want[:, :n], atol=0, rtol=0)
                assert not actual[1][:, n:].count_nonzero()
    torch.cuda.current_stream().wait_stream(stream)
