"""LLaDA3 BD greedy confidence and masked rows on CUDA."""

import pytest
import torch
from sglang.kernels.ops.sampling.llada3_bd import greedy_sample
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="CUDA only"
)
@pytest.mark.parametrize("width", [4096, 157184])
def test_greedy_confidence(width):
    logits = torch.randn((32, width), device="cuda")
    logits[:, -32:] = -torch.inf
    logits[0, 2] = logits[0, 4090] = 10.0
    if width > 4096:
        logits[1, :4096] = -torch.inf
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        greedy_sample(logits)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, confidence = greedy_sample(logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.testing.assert_close(ids, logits.argmax(-1))
    torch.testing.assert_close(
        confidence, logits.softmax(-1).amax(-1), atol=1e-6, rtol=1e-5
    )
    logits[0, 1] = torch.nan
    logits[1, 2] = torch.inf
    logits[2] = -torch.inf
    graph.replay()
    assert not confidence[:3].isfinite().any()
