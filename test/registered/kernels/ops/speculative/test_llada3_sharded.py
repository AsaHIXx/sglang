# SPDX-License-Identifier: Apache-2.0
"""Emulate TP2/4/8 with a stack of packets on one CUDA device."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.llada3_correction import candidates
from sglang.kernels.ops.speculative.llada3_sharded import (
    _merge,
    _packet,
    batched_sharded_filter,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.llada3_head_config import MASK, VALID_END, VOCAB_SIZE
from sglang.srt.speculative.llada3_sampling import filtered
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=22, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 sharded filtering requires SM90",
)
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("rows", [4, 8, 15, 16])
def test_llada3_shard_merge(tp, rows):
    preview = rows == 15
    native_rows = 8 if preview else rows
    k = 32 if preview else 20
    width = VOCAB_SIZE // tp
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        device="cuda",
        temperatures=torch.tensor([[0.75]], device="cuda"),
        top_ks=torch.tensor([20], device="cuda"),
        top_ps=torch.tensor([0.95], device="cuda"),
        facts=SamplingFacts.from_top_ks(20, 20, need_top_p=True, need_min_p=False),
    )
    logits = torch.randn(rows, VOCAB_SIZE, device="cuda", dtype=torch.bfloat16)
    logits[:, MASK] = -torch.inf
    logits[:, VALID_END["tiny" if tp == 2 else "air"] :] = -torch.inf
    shards = [x.contiguous() for x in logits.chunk(tp, dim=-1)]

    def run():
        packets = torch.stack(
            [
                _packet(x, info.temperatures, i * width, native_rows, preview)
                for i, x in enumerate(shards)
            ]
        )
        return _merge(packets, info.top_ps, native_rows, preview)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        weights, ids, shortlist = run()

    def check():
        for src, dst in zip(logits.chunk(tp, dim=-1), shards):
            dst.copy_(src)
        graph.replay()
        full = logits.unsqueeze(0)
        reference = filtered(full[:, :native_rows], info, top_k=k)
        # The shifted sums are reduced per rank before the global merge.
        torch.testing.assert_close(ids, reference.ids)
        torch.testing.assert_close(weights, reference.weights, atol=1e-6, rtol=1e-5)
        if preview:
            words, lp = candidates(full)
            torch.testing.assert_close(shortlist[0], words)
            torch.testing.assert_close(shortlist[1], lp, atol=3e-6, rtol=1e-5)

    check()
    # Equal scores on every rank, exact cumulative top-p boundary.
    info.temperatures.fill_(1.25)
    info.top_ps.fill_(0.5)
    logits.fill_(-torch.inf)
    for rank in range(tp):
        logits[:, rank * width : rank * width + 32 // tp] = 0
    check()
    assert weights[0, 0].count_nonzero().item() == 17
    # Both winners from one half can be on the same or different ranks.
    # Include negative logits and an empty shard of all -inf.
    logits.fill_(-torch.inf)
    for i, token in enumerate([0, 128, 256, 39296, 39424, 39552, 78592]):
        logits[:, token] = -float(i)
    logits[0, 39296] = -0.0
    logits[-1, 39424] = 0
    check()
    if tp == 8 and preview:
        # All eight tokens share a global bucket. The best two in each
        # half must survive even on an odd rank's partial final row.
        logits.fill_(-torch.inf)
        for rank in range(tp):
            logits[:, (rank + 1) * width - 1 - ((rank + 1) * width - 1) % 128] = rank
        check()
        assert shortlist[1].isfinite().sum().item() == rows * 4
    # A non-finite normalizer must remain detectable by rejection_accept.
    for value in (-torch.inf, torch.inf, torch.nan):
        for shard in shards:
            shard.fill_(-torch.inf)
        shards[-1][:, 0] = value
        graph.replay()
        assert not weights[..., 0].isfinite().any()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 sharded filtering requires SM90",
)
@pytest.mark.parametrize(
    "batch,steps,preview,correction,scale",
    [
        (4, 8, True, True, 0.75),
        (4, 8, True, True, 1.0),
        (4, 8, True, False, 0.75),
        (4, 8, False, False, 1.0),
        # Native B16 switches both Preview and Verify widths at BS1.
        (1, 16, True, False, 1.0),
        (1, 8, True, False, 1.0),
        (1, 4, False, False, 1.0),
        (1, 8, False, False, 1.0),
        (1, 16, False, False, 1.0),
    ],
)
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_batched_llada3_shard_replay(batch, steps, preview, correction, scale, tp):
    width = VOCAB_SIZE // tp
    native = 1 if correction else steps - int(preview)
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        temperatures=torch.tensor(
            [[0.0], [0.75], [1.0], [1.25]][-batch:], device="cuda"
        ),
        top_ks=torch.tensor([1, 2, 20, 32][-batch:], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([1.0, 0.9, 0.95, 0.5][-batch:], device="cuda"),
        facts=SamplingFacts.from_top_ks(1, 32, need_top_p=True, need_min_p=False),
    )
    logits = torch.randn(
        (batch, steps, VOCAB_SIZE), dtype=torch.bfloat16, device="cuda"
    )
    logits[..., MASK] = -torch.inf
    logits[..., VALID_END["tiny" if tp == 2 else "air"] :] = -torch.inf
    shards = [s.contiguous() for s in logits.chunk(tp, -1)]

    def rows(x):
        # Preview is a strided view which skips each pending token.
        return x[:, 1:] if preview else x

    def temperature():
        return info.temperatures * scale if preview else info.temperatures

    def gather(local, dim):
        expected_words = batch * (native * 33 + (7 * 320 if correction else 0))
        assert local.numel() == expected_words and dim == 0
        peers = [
            _packet(rows(s), temperature(), rank * width, native, correction)
            for rank, s in enumerate(shards[1:], start=1)
        ]
        return torch.cat([local, *peers], dim=0)

    layout = SimpleNamespace(
        vocab=SimpleNamespace(start=0, vocab_size=VOCAB_SIZE),
        process_group=lambda: SimpleNamespace(world_size=tp, all_gather=gather),
    )

    def run():
        return batched_sharded_filter(
            rows(shards[0]),
            info,
            layout,
            preview=preview,
            correction=correction,
            temperature_scale=scale,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            weights, ids, shortlist = run()
    torch.cuda.current_stream().wait_stream(stream)

    def check():
        for shard, src in zip(shards, logits.chunk(tp, -1)):
            shard.copy_(src)
        graph.replay()
        ref = filtered(
            rows(logits)[:, :native],
            replace(info, temperatures=temperature()),
            top_k=32,
        )
        torch.testing.assert_close(ids, ref.ids)
        torch.testing.assert_close(weights, ref.weights, atol=1e-6, rtol=1e-5)
        if correction:
            words, lp = candidates(rows(logits))
            torch.testing.assert_close(shortlist[0], words)
            torch.testing.assert_close(shortlist[1], lp, atol=3e-6, rtol=1e-5)
        else:
            assert shortlist is None

    check()
    # Change each request's parameters without recapture. Tied full-vocab
    # mass gives 17 retained tokens at the exact inclusive 0.5 boundary.
    info.temperatures.copy_(info.temperatures.flip(0))
    info.top_ks.copy_(info.top_ks.flip(0))
    info.top_ps.copy_(info.top_ps.flip(0))
    check()
    logits.fill_(-torch.inf)
    for rank in range(tp):
        logits[..., rank * width : rank * width + 32 // tp] = 0
    check()
    assert weights[:, 0].count_nonzero(-1).tolist() == [17, 20, 2, 1][:batch]
    # Invalid rows stay invalid and must not poison another request.
    shards[-1][0, :, 0] = torch.nan
    graph.replay()
    assert not weights[0].isfinite().any()
    assert weights[1:].isfinite().all()
