# SPDX-License-Identifier: Apache-2.0
"""CPU checks for sampled LLaDA3 correction-head verification windows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.llada3_verify_policy import (
    LLaDA3VerifyPolicy,
    raw_confidence,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLLaDA3VerifyPolicy(CustomTestCase):
    def test_confidence_uses_overlapping_prefixes(self):
        top1 = torch.tensor([[0.5] * 4 + [1.0] * 4])
        torch.testing.assert_close(raw_confidence(top1), torch.tensor([0.5, 0.75]))
        for shape in ((8,), (1, 7), (2, 8)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                raw_confidence(torch.zeros(shape))

    def test_air_tvce_global_tail_features(self):
        # Prefix confidence uses filtered P. Only the last seven raw rows
        # of the sharded shortlist should enter the other two statistics.
        top1 = torch.tensor([[0.5] * 4 + [1.0] * 4])
        lp = torch.full((1, 15, 20), float("nan"))
        lp[0, 8:, :2] = torch.tensor([0.50, 0.125]).log()
        torch.testing.assert_close(
            raw_confidence(top1, air_lp=lp), torch.tensor([0.5, 0.75, 0.5, 0.375])
        )
        for shape in ((1, 8, 20), (2, 15, 20), (1, 15, 32)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                raw_confidence(top1, air_lp=torch.zeros(shape))

    def test_air_tvce_width_requires_single_sharded_tp4_head(self):
        policy = LLaDA3VerifyPolicy()
        for model, tvce, batched, tp, block, sharded, enable in (
            ("air", True, False, 4, 16, True, True),
            ("air", True, False, 4, 16, False, False),
            ("air", False, False, 4, 16, True, False),
            ("air", True, True, 4, 16, True, True),
            ("air", True, True, 4, 8, True, False),
            ("air", True, False, 4, 8, True, False),
            ("air", True, False, 2, 16, True, False),
            ("tiny", True, False, 2, 16, True, False),
        ):
            head = SimpleNamespace(model=model, learned_power=tvce, batched=batched)
            policy.configure_head(
                head, tp_size=tp, block_size=block, sharded_vocab=sharded
            )
            self.assertIs(policy.air_tvce is not None, enable)

    def test_air_tvce_feedback_reset_and_fallback(self):
        policy = LLaDA3VerifyPolicy()
        head = SimpleNamespace(model="air", learned_power=True, batched=False)
        policy.configure_head(head, tp_size=4, block_size=16, sharded_vocab=True)
        table = policy.air_tvce
        self.assertEqual(policy.choose("a", 13, 0.15, 0.1, 0.01, 0.0), 4)
        policy.commit(4)
        self.assertEqual(table.reach, 0.38)
        self.assertEqual(policy.choose("a", 17, 1.0, 1.0, 1.0, 1.0), 16)
        policy.commit(8)
        self.assertAlmostEqual(table.reach, 0.38 + 0.24 * 0.62)
        self.assertEqual(policy.choose("a", 25, 0.15, 0.1, 0.01, 0.0), 8)
        policy.commit(3)
        self.assertAlmostEqual(table.reach, (0.38 + 0.24 * 0.62) * 0.76)
        self.assertEqual(policy.choose("b", 28, 0.15, 0.1, 0.12, 0.0), 8)
        self.assertEqual(table.reach, 0.38)
        policy.commit(2)
        self.assertEqual(policy.choose("b", 99, 0.15, 0.1, float("nan"), 0.0), 4)
        self.assertIsNone(table.width)
        self.assertEqual(table.reach, 0.38)
        policy.commit(1)
        self.assertEqual(table.reach, 0.38)
        # An eager Preview with only the native confidence pair must use
        # the original thresholds and must not affect the table history.
        self.assertEqual(policy.choose("b", 100, 0.15, 0.1), 4)
        policy.commit(2)
        self.assertEqual(table.reach, 0.38)

    def test_native_short_draft_has_a_hard_cap_and_periodic_probe(self):
        policy = LLaDA3VerifyPolicy(native=True)
        for step in range(12):
            width = 8 if policy.short_draft else 16
            self.assertEqual(policy.choose("a", step, 0.2, 0.1, draft_width=width), 4)
            self.assertEqual(policy.short_draft, 2 <= step < 11)
            policy.commit(1)
        self.assertEqual(policy.choose("a", 12, 1.0, 1.0, draft_width=8), 8)
        policy.commit(8)
        self.assertEqual(policy.choose("b", 20, 1.0, 1.0), 16)
        self.assertFalse(policy.short_draft)
        self.assertEqual(policy.rounds, 0)

    def test_fixed_priors_and_strict_thresholds(self):
        policy = LLaDA3VerifyPolicy()
        self.assertEqual(policy.choose("a", 11, 0.629, 1.0), 4)
        self.assertEqual(policy.choose("a", 11, 0.63, 0.789), 8)
        self.assertEqual(policy.choose("a", 11, 0.63, 0.79), 16)

    def test_early_rejection_raises_both_thresholds(self):
        policy = LLaDA3VerifyPolicy()
        self.assertEqual(policy.choose("a", 11, 0.64, 0.793), 16)
        policy.commit(3)
        self.assertEqual(policy.choose("a", 14, 0.64, 0.793), 4)
        self.assertEqual(policy.choose("a", 14, 0.66, 0.793), 8)

    def test_full_w4_does_not_count_as_early_rejection(self):
        policy = LLaDA3VerifyPolicy()
        self.assertEqual(policy.choose("a", 11, 0.62, 0.787), 4)
        policy.commit(4)
        self.assertEqual(policy.choose("a", 15, 0.62, 0.787), 16)

    def test_history_requires_same_request_and_contiguous_prefix(self):
        for request_id, prefix in (("b", 12), ("a", 11), ("a", 13)):
            with self.subTest(request_id=request_id, prefix=prefix):
                policy = LLaDA3VerifyPolicy()
                policy.choose("a", 11, 0.64, 0.8)
                policy.commit(1)
                self.assertEqual(policy.choose(request_id, prefix, 0.64, 0.8), 16)

    def test_reset_and_invalid_commits(self):
        policy = LLaDA3VerifyPolicy()
        policy.choose("a", 0, 0.9, 0.9)
        for length in (0, 17):
            with self.assertRaises(ValueError):
                policy.commit(length)
        policy.commit(16)
        policy.reset()
        with self.assertRaises(ValueError):
            policy.commit(1)


if __name__ == "__main__":
    unittest.main()
