# SPDX-License-Identifier: Apache-2.0
"""Check tiled LLaDA3 selection against the original signed-key GPU path."""

from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative import llada3_filter
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE
from sglang.srt.speculative.llada3_sampling import filtered, preview_distributions
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=18, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 tiled Top-32 requires SM90",
)
@pytest.mark.parametrize("width,support", [(1, 32), (4, 20), (8, 20), (16, 20)])
def test_tiled_filter_graph(width, support):
    logits = torch.randn(2, width, VOCAB_SIZE, device="cuda").bfloat16().float()
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        device="cuda",
        temperatures=torch.tensor([[0.0], [0.9]], device="cuda"),
        top_ks=torch.tensor([1, 20], device="cuda"),
        top_ps=torch.tensor([1.0, 0.95], device="cuda"),
        facts=SamplingFacts.from_top_ks(1, 20, need_top_p=True, need_min_p=False),
    )
    assert llada3_filter.can_select_top32(logits, support)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        filtered(logits, info, support)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = filtered(logits, info, support)

    def check():
        graph.replay()
        with patch.object(llada3_filter, "can_select_top32", return_value=False):
            expected = filtered(logits, info, support)
        assert torch.equal(result.ids, expected.ids)
        assert torch.equal(
            result.weights.view(torch.int32), expected.weights.view(torch.int32)
        )

    check()
    # Exact top-p boundary, ties across tiles, and zero-mass padding.
    logits.fill_(-torch.inf)
    logits[..., : 32 * 1024 : 1024] = 0
    info.top_ps[1] = 0.5
    check()
    assert result.ids[1, 0, :20].tolist() == [1024 * i for i in range(20)]
    assert result.weights[1, 0].count_nonzero().item() == 17
    for value in (-torch.inf, torch.inf, torch.nan):
        logits.fill_(-torch.inf)
        logits[..., -1] = value
        check()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="LLaDA3 adaptive preview requires CUDA SM80+",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shared_preview_matches_separate_filters_on_replay(dtype):
    generator = torch.Generator(device="cuda").manual_seed(137)
    x = torch.randn((1, 8, VOCAB_SIZE), dtype=dtype, device="cuda", generator=generator)
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        temperatures=torch.ones((1, 1), device="cuda"),
        top_ks=torch.tensor([20], device="cuda", dtype=torch.int32),
        top_ps=torch.tensor([0.95], device="cuda"),
        facts=SamplingFacts.from_top_ks(20, 20, need_top_p=True, need_min_p=False),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        preview_distributions(x, info)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            raw, first = preview_distributions(x, info)
        for i, temp in enumerate((1.0, 0.65, 1.5, 0.1)):
            x.normal_(std=4.0, generator=generator)
            info.temperatures.fill_(temp)
            if i == 1:
                # Exact boundary plus equal probabilities across many tiles.
                x.fill_(-torch.inf)
                x[..., : 32 * 1024 : 1024] = 0
                info.top_ps.fill_(0.5)
            elif i == 2:
                # A single rounding difference here can change Q.
                probs = (x[0, 0].float() / temp).softmax(-1)
                info.top_ps.copy_(probs.topk(20).values.cumsum(0)[10:11])
            graph.replay()
            for result, reference in (
                (raw, filtered(x, info)),
                (first, filtered(x[:, :1], info, top_k=32)),
            ):
                assert torch.equal(result.ids, reference.ids)
                assert torch.equal(result.weights, reference.weights)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 grouped filtering requires SM90",
)
@pytest.mark.parametrize("width,k", [(4, 20), (8, 20), (16, 20), (8, 32)])
def test_grouped_filter_matches_reference_bits(width, k):
    if not hasattr(llada3_filter.tl, "topk"):
        pytest.skip("Grouped select requires Triton TopK")
    generator = torch.Generator(device="cuda").manual_seed(37)
    logits = torch.randn((1, width, VOCAB_SIZE), generator=generator, device="cuda")
    top_k = torch.tensor([20], dtype=torch.int32, device="cuda")
    top_p = torch.tensor([0.95], device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        probs = logits.softmax(-1)
        scores, ids = llada3_filter.grouped_top32(probs, k)
        return ids, llada3_filter.normalize_nucleus(scores, top_k, top_p)

    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, weights = run()
        for step in (0, 1, 2, 3, 4):
            if step == 1:
                # All winners share a group. Keep the last one at the boundary.
                logits.fill_(-torch.inf)
                logits[..., -32:] = 0
                top_p.fill_(0.5)
            elif step == 2:
                # Equal mass across tiles, with a tie spanning the final group.
                logits.fill_(-torch.inf)
                logits[..., 31::1024] = 0
            elif step == 3:
                # Subnormal weights must survive division by the retained mass.
                logits.fill_(-torch.inf)
                logits[..., 0] = 0
                logits[..., 1:20] = torch.arange(-102, -83, device="cuda")
                top_p.fill_(1)
            elif step == 4:
                logits.fill_(-torch.inf)
            graph.replay()
            ref, expected_ids = llada3_filter.top32(logits.softmax(-1), k)
            mask = (torch.arange(k, device="cuda") < top_k) & (
                ref.cumsum(-1) - ref <= top_p
            )
            ref = ref.masked_fill(~mask, 0)
            ref = ref / ref.sum(-1, keepdim=True)
            assert torch.equal(ids, expected_ids)
            assert torch.equal(weights.view(torch.int32), ref.view(torch.int32))
    torch.cuda.current_stream().wait_stream(stream)


def test_grouped_filter_rejects_invalid_layouts():
    top_k = torch.tensor([20])
    top_p = torch.tensor([0.95])
    with pytest.raises(AssertionError):
        llada3_filter.grouped_top32(torch.empty(2, 4, 32768), 20)
    for weights in (torch.empty(2, 4, 20), torch.empty(1, 4, 40)[..., ::2]):
        with pytest.raises(AssertionError):
            llada3_filter.normalize_nucleus(weights, top_k, top_p)
