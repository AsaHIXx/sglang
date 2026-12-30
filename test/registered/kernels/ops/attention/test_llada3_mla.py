# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 MLA cache placement and projection rounding on SM90."""

import pytest
import torch

from sglang.kernels.ops.attention.llada3_mla import rope_store, try_expand_gate
from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LLaDA3 MLA runs on SM90",
)


def _rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


@pytest.mark.parametrize("neox", [False, True])
@pytest.mark.parametrize(
    "rows,heads,stride",
    [
        (4, 4, 1024),
        (8, 8, 1024),
        (16, 16, 1024),
        (24, 4, 832),
        (16, 16, 832),
        (256, 16, 576),
        (64, 32, 576),
    ],
)
def test_store_graph_replay(rows, heads, stride, neox):
    q = _rand(rows, heads, 192)
    key = _rand(rows, 1, stride)
    table = torch.randn(2048, 64, device="cuda")
    pos = torch.arange(rows, device="cuda")
    loc = pos.clone()
    cache = _rand(max(193, 2 * rows), 1, 576)

    def run():
        rope_store(
            q[..., 128:],
            key[..., 512:576],
            key[..., :512],
            table,
            pos,
            loc,
            cache,
            neox=neox,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        q.normal_()
        key.normal_()
        pos.random_(0, 2048)
        loc.copy_(torch.randperm(len(cache), device="cuda")[:rows])
        expected_q, expected_key, expected_cache = q.clone(), key.clone(), cache.clone()
        apply_rope_with_cos_sin_cache_inplace(
            expected_q[..., 128:], expected_key[..., 512:576], table, pos, is_neox=neox
        )
        expected_cache[loc] = expected_key[..., :576]
        graph.replay()
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("rows,heads", [(4, 4), (8, 8), (16, 16)])
def test_value_projection_gate(rows, heads):
    value = _rand(rows, heads, 512)
    weight = _rand(heads, 128, 512).transpose(1, 2)
    gate = _rand(rows, heads).sigmoid()
    ref = value.new_empty(rows, heads, 128)
    torch.bmm(value.transpose(0, 1), weight, out=ref.transpose(0, 1))
    actual = try_expand_gate(value, weight, gate)
    torch.testing.assert_close(actual, ref * gate[..., None], rtol=0, atol=0)
    assert try_expand_gate(value, weight.contiguous(), gate) is None
    assert try_expand_gate(value, weight, gate.float()) is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))


@pytest.mark.parametrize("prefix", [0, 4096])
def test_llada3_terminal_prefill_preserves_causal_suffix(prefix):
    from types import SimpleNamespace

    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    from sglang.srt.models.bailing_llada3 import try_terminal_prefill

    n, h, d = 4096, 8, 192
    total = n + prefix
    scale = d**-0.5
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        extend_seq_lens_cpu=[n],
        seq_lens_sum=total,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_logprob=False,
        return_hidden_states_before_norm=False,
        return_pooled_hidden_states=False,
        is_prefill_only=False,
        is_llada3_preview=False,
        is_llada3_cache_only=False,
        mamba_track_mask=None,
        contains_mm_inputs=lambda: False,
    )
    attn = SimpleNamespace(
        attn_mha=SimpleNamespace(scaling=scale),
        _apply_gated=lambda x, g: x * g,
        o_proj=lambda x: (x, None),
    )
    q, k, v = _rand(n, h, d), _rand(total, h, d), _rand(total, h, 128)
    gate = _rand(n, 1)
    before = k.clone(), v.clone()
    ref = flash_attn_varlen_func(
        q,
        k,
        v,
        torch.tensor([0, n], device="cuda", dtype=torch.int32),
        torch.tensor([0, total], device="cuda", dtype=torch.int32),
        max_seqlen_q=n,
        max_seqlen_k=total,
        softmax_scale=scale,
        causal=True,
    ).reshape(n, -1)
    got = try_terminal_prefill(attn, q, k, v, batch, gate)
    assert got.shape == ref.shape
    assert torch.equal(got[-256:], ref[-256:] * gate[-256:])
    assert torch.equal(k, before[0]) and torch.equal(v, before[1])
    for key, value in (
        ("capture_hidden_mode", CaptureHiddenMode.FULL),
        ("return_logprob", True),
        ("mamba_track_mask", torch.ones(1, device="cuda")),
        ("extend_seq_lens_cpu", [n - 1]),
        ("forward_mode", ForwardMode.TARGET_VERIFY),
        ("batch_size", 2),
        ("seq_lens_sum", total + 1),
    ):
        other = SimpleNamespace(**{**vars(batch), key: value})
        assert try_terminal_prefill(attn, q, k, v, other, gate) is None
