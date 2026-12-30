# SPDX-License-Identifier: Apache-2.0
"""GPU checks of LLaDA3's shortlist and conditional proposal on graph replay."""

import pytest
import torch

from sglang.kernels.ops.speculative.llada3_correction import candidates
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.llada3_correction import CorrectionHead, _candidates
from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="LLaDA3 correction kernels require CUDA SM80+",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_strided_shortlist(dtype):
    x = torch.full((2, 8, VOCAB_SIZE), -torch.inf, dtype=dtype, device="cuda")
    # Ignore the anchor and leave a gap between subsequent requests.
    x[:, 0] = 1000
    logits = x[:, 1:]
    logits[..., [0, 128, 256, VOCAB_SIZE // 2]] = 5
    logits[..., 1:90] = 4
    logits[1, 3, 611] = 30
    expected_ids, expected_lp = _candidates(logits)
    ids, lp = candidates(logits)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(lp, expected_lp, atol=2e-6, rtol=1e-5)
    logits[0, 1] = -torch.inf
    logits[1, 2, 7] = torch.nan
    ids, lp = candidates(logits)
    # An invalid row must be rejected by the verifier, with no invalid table read.
    assert ((ids >= 0) & (ids < VOCAB_SIZE)).all()
    assert not lp[0, 1].isfinite().any()
    assert not lp[1, 2].isfinite().any()


@pytest.mark.parametrize(
    "batch,n,learned", [(3, 7, False), (1, 15, False), (1, 15, True)]
)
@torch.no_grad()
def test_proposal_replay(batch, n, learned):
    # One active GRU channel makes all BF16 reductions deterministic, while
    # the next term still depends on the actual parent and the recurrent state.
    with torch.random.fork_rng(devices=[]):
        head = CorrectionHead(2, learned_power=learned)
    for p in head.parameters():
        p.zero_()
    head.gru.weight_ih_l0[1024, 0] = 1
    head.gru.weight_hh_l0[1024, 0] = 0.5
    head.key.weight[0, 0] = head.proj.weight[0, 0] = 1
    head.strength[0].weight[0, 3] = head.strength[2].weight[0, 0] = 1
    if learned:
        head.preview[0, 0] = 1
    head.cuda()
    table = torch.zeros((VOCAB_SIZE, 2), dtype=torch.bfloat16, device="cuda")
    table[[0, 4]] = -1
    table[[256, 5]] = 1

    def embed(ids):
        return table[ids]

    tensor = torch.full((batch, n + 1, VOCAB_SIZE), -torch.inf, device="cuda")
    logits = tensor[:, 1:]
    logits[:, 0, [0, 128, 256]] = 1
    logits[:, 1:, 4:6] = 0
    logits[:, 1:, 6] = -1.5
    hidden = torch.ones((batch, n, 2), device="cuda", dtype=torch.bfloat16)
    draws = torch.zeros((batch, 2 * n + 1), device="cuda")[:, :n]
    anchor = torch.full((batch,), 7, device="cuda", dtype=torch.long)
    ks = [20, 1, 32][:batch]
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        temperatures=torch.ones(batch, 1, device="cuda"),
        top_ks=torch.tensor(ks, dtype=torch.int32, device="cuda"),
        top_ps=torch.full((batch,), 0.9, device="cuda"),
        facts=SamplingFacts.from_top_ks(
            min(ks), max(ks), need_top_p=True, need_min_p=False
        ),
    )
    opts = dict(temperature_scale=0.75, position_powers=(1.0,) * 4) if n == 7 else {}

    def draft(fuse):
        return head.draft(
            logits, hidden, anchor, info, draws, embed, use_triton=fuse, **opts
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        draft(True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            tokens, q = draft(True)
        for u in (0.0, 0.99, 0.35):
            draws.fill_(u)
            hidden[:, :, 0].neg_()
            g.replay()
            expected, ref = draft(False)
            torch.testing.assert_close(tokens, expected)
            torch.testing.assert_close(q.sample(draws), tokens)
            torch.testing.assert_close(q.ids, ref.ids)
            torch.testing.assert_close(q.weights, ref.weights, rtol=1e-5, atol=2e-6)
            torch.testing.assert_close(q.weights.sum(-1), torch.ones_like(draws))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "hidden_size,learned", [(32, False), (32, True), (1536, False), (2560, True)]
)
@torch.no_grad()
def test_adaptive_proposal_replay(hidden_size, learned):
    from sglang.srt.speculative.llada3_cuda_graph_runner import LLaDA3SamplingTail

    generator = torch.Generator(device="cuda").manual_seed(72)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = CorrectionHead(hidden_size, learned_power=learned).cuda()

    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda")

    # Keep the full projection but avoid a vocabulary-sized embedding table.
    air = hidden_size == 2560
    if air:
        # The default zero parameters otherwise give a constant TVCE power.
        head.scale_weight.normal_(std=0.2, generator=generator)
        head.preview.normal_(std=0.25, generator=generator)
    table = randn(256, hidden_size).bfloat16()

    def embed(ids):
        return table[ids % 256]

    anchor = torch.tensor([123], device="cuda")
    logits = randn(1, 15, VOCAB_SIZE)
    hidden = randn(1, 15, hidden_size).bfloat16()
    tail = LLaDA3SamplingTail(head, embed, "cuda", adaptive=True)
    draws = tail.uniforms[:, :15]
    tokens = torch.empty((1, 16), dtype=torch.long, device="cuda")

    def preview(continuation):
        local, native, shortlist = logits, None, None
        if air:
            from sglang.srt.speculative.llada3_sampling import filtered

            # Reproduce the TP4 inputs after merging the sharded shortlist
            # without requiring a distributed process group.
            local = logits[..., : VOCAB_SIZE // 4]
            native = filtered(logits[:, :8], tail.info, top_k=32)
            shortlist = candidates(logits)
        return head.draft(
            local,
            hidden,
            anchor,
            tail.info,
            draws,
            tail.embedding,
            native=native,
            shortlist=shortlist,
            continuation=continuation,
        )

    def prefix():
        sampled, q = preview(tail.continuation)
        tail.candidates.copy_(sampled)
        tail.proposal.weights.copy_(q.weights)
        tail.proposal.ids.copy_(q.ids)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prefix()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            prefix()
        tail.capture_suffixes()
        # A narrow replay after W16 must not reuse any stale tail or rank.
        for width in (16, 4, 8, 4, 16, 8):
            tail.uniforms.uniform_(generator=generator)
            tail.info.top_ps.fill_(0.9 if width == 4 else 0.95)
            hidden.neg_()
            g.replay()
            tokens[:, 1:].copy_(tail.candidates)
            tail.finish(width, tokens)
            ref, q = preview(None)
            if air:
                features = tail.continuation.features
                eta, alpha = head._calibration(features.lp, hidden)
                assert torch.equal(features.eta, eta)
                assert torch.equal(features.alpha, alpha)
            n = 4 if width == 4 else width - 1
            assert torch.equal(tokens[:, 1 : n + 1], ref[:, :n])
            assert torch.equal(tail.proposal.ids[:, :n], q.ids[:, :n])
            assert torch.equal(tail.proposal.weights[:, :n], q.weights[:, :n])
            assert not torch.count_nonzero(tail.proposal.weights[:, n:])
    torch.cuda.current_stream().wait_stream(stream)


@torch.no_grad()
def test_tiny_preparation():
    from sglang.kernels.ops.speculative.llada3_correction import (
        CorrectionContinuation,
        gate_init,
        strength_features,
    )

    gen = torch.Generator(device="cuda").manual_seed(187)

    def randn(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    buffers = CorrectionContinuation("cuda", learned=False).features
    ids = torch.arange(15 * 20, device="cuda").view(1, 15, 20)
    inputs = randn(1, 262, 1536)
    gate = randn(1, 14, 1024).bfloat16()
    eta = randn(1, 14, 21)
    gate[0, 0, 0] = -88
    eta[0, 0, 0] = -88
    for parent in (0, 19, 20, 123):
        word = ids.new_tensor([parent])
        state, rank = gate_init(gate, eta, inputs, ids, word, buffers)
        _, z, n = inputs[:, 0].chunk(3, dim=-1)
        assert torch.equal(state, (1 - z.sigmoid()) * n.tanh())
        assert rank.item() == min(parent, 20)
        assert torch.equal(buffers.gate, 2 * gate.float().sigmoid())
        assert torch.equal(buffers.eta, 2 * eta.sigmoid())
    lp = randn(1, 15, 20) * 20
    lp[0, 0, 1] = -torch.inf
    lp[0, 3] = -torch.inf
    prior = torch.nn.functional.pad(lp[:, :-1].clamp(-10, 0), (0, 1), value=-10)
    gap = (lp[:, 1:, :1] - lp[:, 1:, 1:2]).clamp(0, 10)
    depth = torch.arange(2, 16, device="cuda", dtype=torch.float32).view(1, -1, 1)
    rank = torch.arange(21, device="cuda", dtype=torch.float32)
    expected = torch.stack(
        torch.broadcast_tensors(depth / 15, gap / 10, prior / 10, rank / 20), dim=-1
    )
    torch.testing.assert_close(
        strength_features(lp), expected, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize("bs", [2, 3, 7, 16, 17, 31, 32])
@torch.no_grad()
def test_air_batch_init_replay(bs):
    from sglang.kernels.ops.speculative.llada3_correction import (
        batch_init,
        strength_features,
    )

    gen = torch.Generator(device="cuda").manual_seed(496)
    gate = torch.zeros((bs, 14, 1024), dtype=torch.bfloat16, device="cuda")
    eta = torch.zeros((bs, 6, 21), device="cuda")
    inputs = torch.zeros((bs, 102, 1536), device="cuda")
    ids = torch.arange(bs * 7 * 20, device="cuda").view(bs, 7, 20)
    parent = ids[:, 0, 0].clone()
    lp = torch.zeros_like(ids, dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batch_init(gate, eta, inputs, ids, parent)
        strength_features(lp)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = batch_init(gate, eta, inputs, ids, parent)
            features = strength_features(lp)
        gate[:, :6].normal_(generator=gen)
        gate[:, 6:] = torch.nan
        inputs.normal_(generator=gen)
        eta.normal_(generator=gen)
        lp.normal_(generator=gen)
        # An absent d1 parent has rank 20, regardless of the adjacent request.
        parent[1::2] = -1
        graph.replay()
        _, z, n = inputs[:, 0].chunk(3, -1)
        expected = (
            2 * gate[:, :6].float().sigmoid(),
            2 * eta.sigmoid(),
            (1 - z.sigmoid()) * n.tanh(),
            (parent < 0).long() * 20,
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            features[..., 2][..., :20], lp[:, :-1].clamp(-10, 0) / 10
        )
        assert (features[..., 2][..., 20] == -1).all()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("tp,learned", [(2, False), (4, True), (8, True)])
@torch.no_grad()
def test_air_short_proposal_replay(tp, learned):
    from sglang.srt.speculative.llada3_correction import batched_draft_options
    from sglang.srt.speculative.llada3_sampling import filtered

    bs = 3
    gen = torch.Generator(device="cuda").manual_seed(461)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(147)
        head = CorrectionHead(2560, learned_power=learned).cuda()
    if learned:
        head.scale_weight.normal_(std=0.1, generator=gen)
        head.preview.normal_(std=0.2, generator=gen)
    table = torch.randn((256, 2560), device="cuda", generator=gen).bfloat16()
    hidden = torch.randn((bs, 7, 2560), device="cuda", generator=gen).bfloat16()
    logits = torch.randn((bs, 7, VOCAB_SIZE), device="cuda", generator=gen)
    anchor = torch.tensor([31, 42, 98], device="cuda")
    info = SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        temperatures=torch.tensor([[1.0], [0.0], [1.2]], device="cuda"),
        top_ks=torch.tensor([20, 1, 32], device="cuda"),
        top_ps=torch.tensor([1.0, 0.9, 0.95], device="cuda"),
        facts=SamplingFacts.from_top_ks(1, 32, need_top_p=True, need_min_p=False),
    )
    draws = torch.zeros(bs, 15, device="cuda")[:, :7]

    def run(sharded):
        return head.draft(
            logits[..., : VOCAB_SIZE // tp] if sharded else logits,
            hidden,
            anchor,
            info,
            draws,
            lambda ids: table[ids % 256],
            native=filtered(logits[:, :1], info, top_k=32) if sharded else None,
            shortlist=candidates(logits) if sharded else None,
            **batched_draft_options(8, head.width),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tokens, proposal = run(True)
        for _ in range(2):
            draws.uniform_(generator=gen)
            logits.normal_(generator=gen)
            hidden.neg_()
            graph.replay()
            expected, ref = run(False)
            torch.testing.assert_close(tokens, expected)
            torch.testing.assert_close(proposal.ids, ref.ids)
            torch.testing.assert_close(proposal.weights, ref.weights, atol=0, rtol=0)
            torch.testing.assert_close(proposal.sample(draws), tokens)
            assert (proposal.weights[1, :, 0] == 1).all()
    torch.cuda.current_stream().wait_stream(stream)
