"""CPU reference checks for LLaDA3's exact linear-chain sampler."""

import unittest

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.llada3_sampling import (
    Distribution,
    SeededDraws,
    filtered,
    rejection_accept,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _distribution(weights, vocab=None):
    probs, ids = torch.tensor(weights, dtype=torch.float32).sort(-1, descending=True)
    return Distribution(probs, ids, vocab or probs.shape[-1])


class TestLLaDA3Sampling(CustomTestCase):
    def test_seeded_draws_match_absolute_block_end(self):
        draws = SeededDraws("cpu", 16)
        state = torch.random.get_rng_state()
        # Golden 24-bit values for a length-5 prompt. Decode coordinates
        # use 5+16 even for a Verify that will only inspect four tokens.
        self.assertEqual(draws.draw(0, 5, prefill=True).item() * 2**24, 7589669)
        row = draws.draw(0, 5)
        self.assertEqual(row.shape, (1, 31))
        self.assertEqual(
            (row[0, [0, 1, 15, -1]] * 2**24).tolist(),
            [10727801, 1867825, 9906820, 9142600],
        )
        for seed, prefix in ((0, 5), (0, 36), (0, 37), (-1, 100), (0, 5)):
            for count in (1, 4, 8, 16):
                staged = draws.next_round(
                    seed, prefix, torch.tensor([count], dtype=torch.int32)
                )
                self.assertTrue(torch.equal(staged, draws.draw(seed, prefix + count)))
        self.assertEqual(draws.draw(-1, 100)[0, 0].item() * 2**24, 13896742)
        self.assertTrue(torch.equal(row, draws.draw(0, 5)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_joint_filter_and_mixed_greedy(self):
        # Renormalizing top-k before top-p would incorrectly drop token 1.
        logits = torch.tensor([[0.45, 0.30, 0.25], [0.4, 0.2, 0.4]]).log()[:, None]
        info = SamplingBatchInfo(
            vocab_size=3,
            device="cpu",
            temperatures=torch.tensor([[1.0], [0.0]]),
            top_ks=torch.tensor([2, 1]),
            top_ps=torch.tensor([0.50, 1.0]),
            facts=SamplingFacts.from_top_ks(1, 2, need_top_p=True, need_min_p=False),
        )
        result = filtered(logits, info)
        self.assertEqual(result.ids[1, 0, 0].item(), 0)
        torch.testing.assert_close(
            result.weights, torch.tensor([[[0.6, 0.4]], [[1.0, 0.0]]])
        )

    def test_unrestricted_temperature_and_mask(self):
        info = SamplingBatchInfo(
            vocab_size=3,
            device="cpu",
            temperatures=torch.tensor([[0.5]]),
            top_ks=torch.tensor([TOP_K_ALL]),
            top_ps=torch.tensor([1.0]),
            facts=SamplingFacts.from_top_ks(
                TOP_K_ALL, TOP_K_ALL, need_top_p=False, need_min_p=False
            ),
        )
        logits = torch.tensor([[[0.1, 0.3, -torch.inf]]])
        result = filtered(logits, info)
        torch.testing.assert_close(result.weights, (2 * logits).softmax(-1))
        self.assertEqual(result.ids.tolist(), [[[0, 1, 2]]])

    def test_never_narrow_the_requested_support(self):
        logits = torch.zeros(1, 2, 5)
        info = SamplingBatchInfo(
            vocab_size=5,
            device="cpu",
            temperatures=torch.ones(1, 1),
            top_ks=torch.tensor([3]),
            top_ps=torch.ones(1),
            facts=SamplingFacts.from_top_ks(3, 3, need_top_p=False, need_min_p=False),
        )
        with self.assertRaisesRegex(ValueError, "truncate"):
            filtered(logits, info, top_k=2)
        info.facts = SamplingFacts.from_top_ks(3, 3, need_top_p=False, need_min_p=True)
        with self.assertRaisesRegex(ValueError, "min_p"):
            filtered(logits, info)

    def test_first_rejection_and_bonus(self):
        # Candidate 0 passes at step 0 with probability 1/3. The three
        # requests reject at 0, reject at 1, and accept the full chain.
        p = _distribution([[[0.2, 0.3, 0.5], [0, 0, 1], [0, 1, 0]]] * 3)
        q = _distribution([[[0.6, 0.4, 0], [0.7, 0, 0.3], [1, 0, 0]]] * 3)
        lengths, bonus = rejection_accept(
            p,
            q,
            torch.tensor([[0, 0], [0, 0], [0, 2]]),
            torch.tensor([[0.5, 0.0], [0.1, 0.0], [0.1, 0.9]]),
            torch.tensor([0.5, 0.0, 0.9]),
        )
        self.assertEqual(lengths.tolist(), [0, 1, 2])
        self.assertEqual(bonus.tolist(), [2, 2, 1])

    def test_anchor_only_draws_from_target(self):
        p = _distribution([[[0.25, 0.75]]])
        q = Distribution(p.weights[:, :0], p.ids[:, :0], p.vocab)
        lengths, bonus = rejection_accept(
            p,
            q,
            torch.empty(1, 0, dtype=torch.long),
            torch.empty(1, 0),
            torch.tensor([0.8]),
        )
        self.assertEqual(lengths.tolist(), [0])
        self.assertEqual(bonus.tolist(), [0])

    def test_short_verify_publishes_fourth_candidate_or_positive_residual(self):
        # With no fifth P row, the fourth draw itself becomes the pending
        # token on full acceptance. On rejection use its aligned residual.
        q = _distribution([[[1.0, 0.0]] * 4] * 3)
        p = _distribution(
            [
                [[1.0, 0.0]] * 3 + [[0.25, 0.75]],
                [[1.0, 0.0]] * 3 + [[0.25, 0.75]],
                [[0.0, 1.0]] * 4,
            ]
        )
        coins = torch.tensor([[0.1] * 4, [0.1, 0.1, 0.1, 0.8], [0.5] * 4])
        accepted, bonus = rejection_accept(
            p,
            q,
            torch.zeros((3, 4), dtype=torch.long),
            coins,
            torch.full((3,), 0.9),
            last_is_pending=True,
        )
        self.assertEqual(accepted.tolist(), [3, 3, 0])
        self.assertEqual(bonus.tolist(), [0, 1, 1])

    def test_exact_output_marginal(self):
        # Q puts 1/2 each on tokens 1 and 3. Only 1 passes, half the time.
        # Conditional on rejection, the residual puts 2/3 on 0 and 1/3 on 2.
        # Enumerate equiprobable cells, avoiding stochastic test tolerances.
        coins = torch.cartesian_prod(
            torch.tensor([0.25, 0.75]),
            torch.tensor([0.25, 0.75]),
            torch.tensor([1 / 6, 1 / 2, 5 / 6]),
        )
        n = len(coins)
        for k in (3, 68):
            with self.subTest(target_support=k):
                p = _distribution(
                    [[[0.5, 0.25, 0.25] + [0.0] * (k - 3)] * 2] * n, vocab=68
                )
                q = Distribution(
                    torch.full((n, 1, 2), 0.5),
                    torch.tensor([1, 3]).expand(n, 1, 2),
                    vocab=68,
                )
                tokens = q.sample(coins[:, :1])
                accepted, bonus = rejection_accept(
                    p, q, tokens, coins[:, 1:2], coins[:, 2]
                )
                emitted = torch.where(accepted == 1, tokens[:, 0], bonus)
                self.assertEqual(
                    torch.bincount(emitted, minlength=4).tolist(), [6, 3, 3, 0]
                )

    def test_sparse_endpoints_and_invalid_rows(self):
        mass = torch.tensor([0.0, 0.4, 0.0, 0.6, 0.0]).expand(3, 1, -1)
        dist = Distribution(mass, torch.arange(5).expand_as(mass), vocab=5)
        ids = dist.sample(torch.tensor([[0.0], [0.4], [1.0]]))
        self.assertEqual(ids.flatten().tolist(), [1, 3, 3])

        p = _distribution([[[0, 1], [1, 0]]] * 2)
        q = _distribution([[[0, 1]]] * 2)
        p.weights[0, 0, 0] = torch.nan
        accepted, _ = rejection_accept(
            p, q, torch.tensor([[1], [0]]), torch.zeros(2, 1), torch.zeros(2)
        )
        self.assertEqual(accepted.tolist(), [-1, -1])


if __name__ == "__main__":
    unittest.main()
