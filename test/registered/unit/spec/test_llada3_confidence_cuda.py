# SPDX-License-Identifier: Apache-2.0
"""Check Air TVCE preview statistics and width choices across CUDA replays."""

import unittest

import torch

from sglang.srt.speculative.llada3_air_tvce_width import AirTVCEWidth
from sglang.srt.speculative.llada3_verify_policy import raw_confidence
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=3, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires CUDA")
class TestLLaDA3Confidence(CustomTestCase):
    def test_air_width_replay(self):
        # As in sharded_filter, the native top-1 column has stride 32.
        weights = torch.full((1, 8, 32), float("nan"), device="cuda")
        top1 = weights[..., 0]
        logp = torch.full((1, 15, 20), float("nan"), device="cuda")
        out = torch.empty(4, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertIs(raw_confidence(top1, air_lp=logp, out=out), out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            raw_confidence(top1, air_lp=logp, out=out)

        for first, rest, top, second, width in (
            (0.16, 0.06, 0.06, 0.05, 4),
            (0.16, 0.06, 0.14, 0.12, 8),
            (1.00, 1.00, 1.00, 0.00, 16),
        ):
            with self.subTest(width=width):
                top1[:, :4].fill_(first)
                top1[:, 4:].fill_(rest)
                logp[0, 8:, :2] = torch.tensor([top, second], device="cuda").log()
                graph.replay()
                expected = raw_confidence(top1, air_lp=logp)
                torch.testing.assert_close(out, expected)
                self.assertEqual(AirTVCEWidth().choose(*out.tolist()), width)

    def test_strided_shortlist_fallback(self):
        top1 = torch.rand((1, 8), device="cuda")
        logp = torch.rand((1, 15, 40), device="cuda")[..., ::2].log_()
        out = torch.empty(4, device="cuda")
        expected = raw_confidence(top1, air_lp=logp)
        raw_confidence(top1, air_lp=logp, out=out)
        torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()
