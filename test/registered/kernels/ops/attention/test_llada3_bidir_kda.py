"""Numerical and cache-lifetime tests for LLaDA3's read-only KDA preview."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.llada3_bidir_kda import (
    bidir_conv4,
    llada3_bidir_kda_preview,
    try_fused_bidir_preview,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(q, k, v, a, b, prefix, log_rate, bias, lower):
    # Accumulate the delta rule in FP64 and use the transposed [key, value]
    # state to exercise asymmetric heads and the order of the two readouts.
    q, k = (
        x.double() * (x.double().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        for x in (q, k)
    )
    q = q * q.shape[-1] ** -0.5
    x = a.double().reshape_as(q) + bias.double().reshape(q.shape[-2:])
    rate = log_rate.double().exp().view(-1, 1)
    decay = (
        -rate * F.softplus(x) if lower is None else lower * (rate * x).sigmoid()
    ).exp()
    beta = b.double().reshape(q.shape[:-1]).sigmoid()

    def update(state, i):
        state = state * decay[:, i].unsqueeze(-1)
        delta = v[:, i].double() - torch.einsum("bhk,bhkv->bhv", k[:, i], state)
        return state + torch.einsum("bh,bhk,bhv->bhkv", beta[:, i], k[:, i], delta)

    left = prefix.transpose(-1, -2).double()
    right = torch.zeros_like(left)
    out = torch.empty_like(v, dtype=torch.float64)
    for i in range(q.shape[1]):
        left = update(left, i)
        out[:, i] = torch.einsum("bhk,bhkv->bhv", q[:, i], left)
    for i in reversed(range(q.shape[1])):
        out[:, i] += torch.einsum("bhk,bhkv->bhv", q[:, i], right)
        right = update(right, i)
    return out


@pytest.mark.parametrize(
    "width,heads,key_dim,value_dim,lower",
    [(1, 2, 23, 17, None), (16, 16, 128, 128, -5.0), (32, 8, 128, 128, -5.0)],
)
def test_preview_preserves_prefix_and_reads_strict_suffix(
    width, heads, key_dim, value_dim, lower
):
    batch = 2
    gen = torch.Generator(device="cuda").manual_seed(233)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", generator=gen, dtype=dtype)

    # Emulate a strided per-layer view of the unified pool, with row order
    # different from the slot order and unrelated data in the intervening slots.
    state = rand(4, 2, heads, value_dim, key_dim, dtype=torch.float32)[:, 1]
    before = state.clone()
    slots = torch.tensor([3, -1, 1, -1], device="cuda", dtype=torch.int32)[::2]
    packed = rand(batch, width, heads * (2 * key_dim + value_dim))
    q, k, v = (
        part.view(batch, width, heads, -1)
        for part in packed.split(
            [heads * key_dim, heads * key_dim, heads * value_dim], -1
        )
    )
    k[0, -1].zero_()
    # Raw beta accompanies the four-dimensional gate in KimiDeltaAttention.
    a = rand(1, batch * width, heads, key_dim)
    b = rand(1, batch * width, heads)
    log_rate = rand(heads, dtype=torch.float32)
    bias = rand(heads * key_dim, dtype=torch.float32)
    result = llada3_bidir_kda_preview(
        q, k, v, a, b, state, slots, log_rate, bias, lower
    )
    expected = _reference(q, k, v, a, b, state[slots], log_rate, bias, lower)
    assert result.dtype == v.dtype
    torch.testing.assert_close(result.double(), expected, atol=2e-5, rtol=0.004)
    assert torch.equal(state, before)


def test_preview_uses_live_slots_on_replay_and_excludes_padding():
    gen = torch.Generator(device="cuda").manual_seed(124)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=gen)

    bs, width, heads, dim = 2, 4, 2, 16
    channels = 3 * heads * dim
    physical = bs * width + 1
    x = rand(physical, channels + 5)[:, :channels]
    a = rand(1, physical, heads, dim)
    b = rand(1, physical, heads)
    history = rand(5, 2, 3, channels)[:, 1]
    state = rand(5, heads, dim, dim)
    before = history.clone(), state.clone()
    slots = torch.tensor([4, 2], device="cuda")
    left, right = rand(channels, 4), rand(channels, 3)
    layer = SimpleNamespace(
        layer_id=0,
        bias=None,
        conv_weights=left,
        llada3_params=SimpleNamespace(
            qkv_conv1d_right=SimpleNamespace(weight=right[:, None])
        ),
        q_dim=heads * dim,
        k_dim=heads * dim,
        v_dim=heads * dim,
        num_q_heads=heads,
        num_k_heads=heads,
        num_v_heads=heads,
        head_q_dim=dim,
        head_k_dim=dim,
        head_v_dim=dim,
        A_log=rand(heads),
        dt_bias=rand(heads, dim),
        lower_bound=-5.0,
    )
    backend = object.__new__(KDAAttnBackend)
    backend.forward_metadata = SimpleNamespace(mamba_cache_indices=slots)
    backend.state_layer_cache = lambda _: SimpleNamespace(
        conv=[history], temporal=state
    )
    fb = SimpleNamespace(
        batch_size=bs, extend_seq_lens_cpu=[width] * bs, is_llada3_preview=True
    )

    def run():
        return backend.forward_extend(layer, fb, x, a, b)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for ids in ([3, 1], [1, 1], [2, 4]):
        slots.copy_(torch.tensor(ids, device="cuda"))
        graph.replay()
        inputs = x[: bs * width].view(bs, width, channels)
        window = torch.cat((history[slots], inputs), dim=1)
        window = F.pad(window, (0, 0, 0, 3)).unfold(1, 7, 1)
        expected_conv = F.silu((window * torch.cat((left, right), -1)).sum(-1))
        conv = bidir_conv4(inputs, history, slots, left, right)
        torch.testing.assert_close(conv, expected_conv, atol=2e-6, rtol=1e-5)
        q, k, v = (t.view(bs, width, heads, dim) for t in conv.chunk(3, -1))
        expected = _reference(
            q,
            k,
            v,
            a[:, :-1],
            b[:, :-1],
            state[slots],
            layer.A_log,
            layer.dt_bias,
            -5.0,
        )
        torch.testing.assert_close(
            output[0, :-1].view_as(expected).double(), expected, atol=2e-6, rtol=1e-5
        )
        assert torch.count_nonzero(output[:, -1]) == 0
        assert torch.equal(history, before[0]) and torch.equal(state, before[1])
    fb.extend_seq_lens_cpu = [width - 1, width + 1]
    with pytest.raises(ValueError, match="uniform"):
        run()


def test_preview_mixed_precision_conv_and_invalid_padding_slot():
    # FP32 cache history, strided BF16 projection and a partial channel tile.
    gen = torch.Generator(device="cuda").manual_seed(271)
    channels = 143
    x = torch.randn(2, 4, channels + 1, generator=gen, device="cuda").bfloat16()[
        ..., :channels
    ]
    history = torch.randn(5, 3, channels, generator=gen, device="cuda")
    slots = torch.tensor([2, -1], dtype=torch.int32, device="cuda")
    left = torch.randn(channels, 4, generator=gen, device="cuda")
    right = torch.randn(channels, 3, generator=gen, device="cuda").bfloat16()
    out = bidir_conv4(x, history, slots, left, right)
    window = torch.cat((history[2], x[0].float()), dim=0)
    taps = F.pad(window, (0, 0, 0, 3)).unfold(0, 7, 1)
    expected = F.silu((taps.double() * torch.cat((left, right.float()), -1)).sum(-1))
    torch.testing.assert_close(out[0].double(), expected, atol=2e-5, rtol=0.004)
    assert torch.count_nonzero(out[1]) == 0


@pytest.mark.parametrize(
    "bs,width,heads,fuse_conv,gated",
    [
        (1, 16, 8, True, True),
        (1, 16, 16, True, True),
        (1, 16, 8, True, False),
        (1, 16, 16, True, False),
        (1, 16, 8, False, False),
        (1, 16, 16, False, False),
        (1, 8, 8, False, False),
        (3, 8, 8, False, False),
        (6, 8, 8, False, False),
        (8, 8, 8, False, False),
        (32, 8, 8, False, False),
        (3, 8, 4, True, True),
        (6, 8, 8, True, True),
        (2, 8, 16, True, True),
        (4, 8, 16, True, True),
        (32, 8, 16, True, True),
        (8, 8, 32, True, True),
        (1, 16, 32, True, True),
        (1, 16, 4, True, True),
    ],
)
def test_self_spec_preview_matches_general_scan_on_graph_replay(
    bs, width, heads, fuse_conv, gated
):
    if fuse_conv and (
        torch.version.cuda is None or torch.cuda.get_device_capability() != (9, 0)
    ):
        pytest.skip("LLaDA3 fused Preview convolution requires SM90")
    # The fused Bailing projection leaves both forget and beta strided.
    generator = torch.Generator(device="cuda").manual_seed(732)

    def rand(*shape):
        return torch.randn(shape, generator=generator, device="cuda")

    channels = heads * 128
    mixed = rand(bs * width, 5 * channels + heads).bfloat16()
    x, b, a, gate = mixed.split([3 * channels, heads, channels, channels], dim=-1)
    x = x.view(bs, width, -1)
    history = rand(3, 2, 3, 3 * channels).bfloat16()[:, 1]
    state = rand(3, 2, heads, 128, 128)[:, 1]
    before = history.clone(), state.clone()
    slots = torch.arange(bs, device="cuda", dtype=torch.int32)
    left, right = rand(3 * channels, 4), rand(3 * channels, 3).bfloat16()
    rate, bias = rand(heads), rand(channels)

    norm = None
    if gated:
        from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
        from sglang.kernels.ops.attention.llada3_bidir_kda import can_merge_gated

        norm = FusedRMSNormGated(
            128, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
        )
        norm.weight.requires_grad_(False).normal_(generator=generator)
        gate = gate.view(bs * width, heads, 128)
        assert can_merge_gated(norm, gate, batch_size=bs)
        assert not can_merge_gated(norm, gate[:8], batch_size=bs)

    def run(fast):
        if fast and fuse_conv:
            fused = try_fused_bidir_preview(
                x,
                history,
                slots,
                left,
                right,
                a,
                b,
                state,
                rate,
                bias,
                -5.0,
                output_gate=(gate, norm.weight, norm.eps) if gated else None,
            )
            assert fused is not None
            return fused
        packed = bidir_conv4(x, history, slots, left, right)
        q, k, v = (t.view(bs, width, heads, 128) for t in packed.chunk(3, -1))
        out = llada3_bidir_kda_preview(
            q, k, v, a, b, state, slots, rate, bias, -5.0, self_spec=fast
        )
        return norm(out, gate.view_as(out)) if norm is not None else out

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run(True)
        for slot in (1, 0, -1, 3, 2):
            # Reorder live prefixes, invalid slots, and duplicate read-only rows.
            slots.copy_((torch.arange(bs, device="cuda") + slot + 1) % 5 - 1)
            mixed.normal_(generator=generator)
            graph.replay()
            torch.testing.assert_close(actual, run(False), rtol=0, atol=0)
        assert torch.equal(history, before[0])
        assert torch.equal(state, before[1])
    torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
