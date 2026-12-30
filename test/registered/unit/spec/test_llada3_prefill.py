# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 uses native breakable graphs only on explicit short-prefill opt-in."""

import unittest

from sglang.srt.arg_groups.speculative_hook import _llada3_prefill_graph
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestLLaDA3Prefill(CustomTestCase):
    def resolve(
        self, *, single=True, explicit=True, backend=Backend.BREAKABLE, **kwargs
    ):
        graph = CudaGraphConfig(prefill=PhaseConfig(backend=backend, **kwargs))
        locked = {(Phase.PREFILL, name) for name in kwargs}
        if explicit:
            locked.add((Phase.PREFILL, "backend"))
        result = _llada3_prefill_graph(graph, locked, single_correction=single)
        self.assertEqual(result.decode, graph.decode)
        self.assertEqual(graph.prefill, PhaseConfig(backend=backend, **kwargs))
        return result.prefill

    def test_fallback(self):
        for options in (
            dict(explicit=False),
            dict(single=False),
            dict(backend=Backend.FULL),
            dict(backend=Backend.DISABLED),
        ):
            with self.subTest(options=options):
                self.assertEqual(self.resolve(**options).backend, Backend.DISABLED)

    def test_short_buckets_and_total_context_bound(self):
        prefill = self.resolve()
        self.assertEqual(prefill.backend, Backend.BREAKABLE)
        self.assertEqual(prefill.bs, [32, 64, 96, 128, 160, 192])
        self.assertEqual(prefill.max_bs, 192)
        self.assertEqual(prefill.max_seq_len, 192)

    def test_explicit_bounds(self):
        prefill = self.resolve(bs=[48, 80], max_seq_len=96)
        self.assertEqual(prefill.bs, [48, 80])
        self.assertEqual(prefill.max_bs, 80)
        self.assertEqual(prefill.max_seq_len, 96)
        self.assertEqual(self.resolve(max_bs=64).max_bs, 64)


if __name__ == "__main__":
    unittest.main()
