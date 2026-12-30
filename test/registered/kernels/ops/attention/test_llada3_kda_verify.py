# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 KDA should preserve the dense native prefix commit contract."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.llada3_kda_verify import (
    try_llada3_kda_verify,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    scatter_mamba_states_after_mtp_verify,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3's narrow verify dispatch is specific to SM90",
)
@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("width", [4, 8, 16])
def test_llada3_verify_prefix_snapshots(width, heads):
    gen = torch.Generator(device="cuda").manual_seed(233 + width + heads)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", generator=gen, dtype=dtype)

    channels = 3 * heads * 128
    # Tiny and Air fuse QKV, beta and both full-rank gates in one projection.
    dims = [channels, heads, heads * 128, heads * 128]
    fused = rand(width, sum(dims))
    mixed, beta, forget, _ = fused.split(dims, -1)
    beta = beta.unsqueeze(0)
    weight = rand(channels, 4, dtype=torch.float32)
    alog = rand(1, 1, heads, 1, dtype=torch.float32)
    dt = rand(heads * 128, dtype=torch.float32)
    slots = torch.tensor([2], device="cuda", dtype=torch.int32)
    scratch = torch.tensor([1], device="cuda", dtype=torch.int64)
    cu = torch.tensor([0, width], device="cuda", dtype=torch.int32)
    # Live and scratch row indices differ. W4/W8 still use W16 scratch pitches.
    history = rand(4, 2, 3, channels)[:, 1]
    state = rand(4, 2, heads, 128, 128, dtype=torch.float32)[:, 1]
    ref_live = state.clone()
    windows = history.new_zeros(3, 16, 3, channels)
    checkpoints = state.new_zeros(3, 16, heads, 128, 128)
    ref_history = history.clone()
    ref_windows = windows.clone()
    ref_states = checkpoints.clone()

    def run(lower=-5.0):
        return try_llada3_kda_verify(
            mixed,
            weight,
            history,
            forget,
            beta,
            alog,
            dt,
            slots,
            state,
            scratch,
            windows,
            checkpoints,
            lower,
        )

    def reference():
        y = causal_conv1d_update(
            mixed.unsqueeze(0).transpose(1, 2),
            ref_history.transpose(-1, -2),
            weight,
            None,
            activation="silu",
            conv_state_indices=slots,
            intermediate_conv_window=ref_windows.transpose(-1, -2),
            intermediate_state_indices=scratch,
        )
        q, k, v = (
            x.view(1, width, heads, 128) for x in y.transpose(1, 2).chunk(3, dim=-1)
        )
        return fused_sigmoid_gating_delta_rule_update(
            A_log=alog,
            dt_bias=dt,
            q=q,
            k=k,
            v=v,
            a=forget,
            b=beta,
            initial_state_source=ref_live,
            initial_state_indices=slots,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=ref_states,
            intermediate_state_indices=scratch,
            cache_steps=width,
            lower_bound=-5.0,
        )

    assert run(lower=None) is None
    # Warm up with a padding row. The captured graph must reload each request's
    # live slot and scratch row on replay, including the padding sentinel.
    slots.fill_(-1)
    assert torch.count_nonzero(run()) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    pool = SimpleNamespace(
        conv=[history.unsqueeze(0)],
        temporal=state.unsqueeze(0),
        intermediate_conv_window=[windows.unsqueeze(0)],
        intermediate_ssm=checkpoints.unsqueeze(0),
    )
    # Reuse a committed prefix after a partial accept, switching scratch rows.
    for live, row, accepted in (
        (2, 1, width // 2),
        (1, 2, width),
        (2, 0, 1),
        (-1, 1, 0),
        (2, -1, 0),
    ):
        fused.normal_(generator=gen)
        slots.fill_(live)
        scratch.fill_(row)
        graph.replay()
        expected = reference() if min(live, row) >= 0 else torch.zeros_like(out)
        for actual, target in (
            (out, expected),
            (history, ref_history),
            (windows, ref_windows),
            (checkpoints, ref_states),
            (state, ref_live),
        ):
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
        if accepted:
            scatter_mamba_states_after_mtp_verify(
                pool,
                slots,
                torch.full_like(slots, accepted - 1),
                mamba_track_indices=torch.full_like(slots, 3),
                mamba_steps_to_track=torch.zeros_like(slots),
                src_indices_raw=scratch,
            )
            # The accepted state and a prefix-cache checkpoint are independent.
            for dst, step in ((live, accepted - 1), (3, 0)):
                ref_live[dst].copy_(ref_states[row, step])
                ref_history[dst].copy_(ref_windows[row, step])
            torch.testing.assert_close(history, ref_history, atol=0, rtol=0)
            torch.testing.assert_close(state, ref_live, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="The Air verify gate is specific to SM90",
)
@pytest.mark.parametrize(
    "width,heads,bs",
    [
        (4, 8, 1),
        (8, 8, 1),
        (16, 8, 1),
        (16, 16, 2),
        (16, 32, 2),
        (24, 4, 3),
        (256, 16, 32),
    ],
)
def test_air_verify_gate_graph_replay(width, heads, bs):
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.attention.llada3_bidir_kda import try_air_verify_gate

    gen = torch.Generator(device="cuda").manual_seed(321 + width)
    norm = FusedRMSNormGated(
        128, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    norm.weight.requires_grad_(False).normal_(generator=gen)
    x = norm.weight.new_empty(1, width, heads, 128).normal_(generator=gen)
    # The gate shares a strided projection with QKV, beta and the forget gate.
    fused = norm.weight.new_empty(width, heads * (5 * 128 + 1)).normal_(generator=gen)
    gate = fused[:, -128 * heads :].view(width, heads, 128)
    assert try_air_verify_gate(x, gate.float(), norm) is None
    assert try_air_verify_gate(x.expand(2, -1, -1, -1), gate, norm) is None
    assert try_air_verify_gate(x[:, :2], gate[:2], norm) is None
    assert try_air_verify_gate(x[:, :, :3], gate[:, :3], norm, batch_size=bs) is None

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert try_air_verify_gate(x, gate, norm, batch_size=bs) is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = try_air_verify_gate(x, gate, norm, batch_size=bs)
        for scale in (0.0, 1.0, 16.0):
            x.normal_(generator=gen).mul_(scale)
            fused.normal_(generator=gen)
            graph.replay()
            torch.testing.assert_close(actual, norm(x, gate), atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Air KDA projection targets SM90",
)
@pytest.mark.parametrize("width", [4, 8, 16])
def test_air_kda_projection_graph_replay(width):
    import triton

    from sglang.kernels.ops.gemm.llada3_kda import try_air_kda_linear

    gen = torch.Generator(device="cuda").manual_seed(610 + width)
    weight = torch.randn(
        (2560, 1024), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    x = weight.new_empty((width, 1024)).normal_(generator=gen)
    assert try_air_kda_linear(x[:2], weight) is None
    assert try_air_kda_linear(x.float(), weight) is None
    assert try_air_kda_linear(x, weight.t().contiguous().t()) is None
    if triton.__version__ != "3.9.0":
        assert try_air_kda_linear(x, weight) is None
        return

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert try_air_kda_linear(x, weight) is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = try_air_kda_linear(x, weight)
        for scale in (0.0, 1.0, 8.0):
            x.normal_(generator=gen).mul_(scale)
            weight.normal_(generator=gen)
            graph.replay()
            expected = torch.nn.functional.linear(x, weight)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)
