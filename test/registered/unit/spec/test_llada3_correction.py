# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the conditional probabilities consumed by LLaDA3 Verify."""

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative import llada3_correction
from sglang.srt.speculative.llada3_correction import (
    CorrectionHead,
    _candidates,
    batched_draft_options,
    load_head,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _info(ks, top_p=1.0):
    return SamplingBatchInfo(
        vocab_size=1024,
        device="cpu",
        temperatures=torch.ones(len(ks), 1),
        top_ks=torch.tensor(ks),
        top_ps=torch.full((len(ks),), top_p),
        facts=SamplingFacts.from_top_ks(
            min(ks), max(ks), need_top_p=top_p < 1, need_min_p=False
        ),
    )


def _empty_head(learned=False):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        head = CorrectionHead(2, learned_power=learned)
        for p in head.parameters():
            p.zero_()
    return head


class TestLLaDA3Correction(unittest.TestCase):
    def test_sharded_inputs_preserve_global_support_and_first_draw(self):
        from sglang.srt.speculative.llada3_sampling import (
            filtered,
            preview_distributions,
        )

        head = _empty_head()
        logits = torch.zeros(1, 15, 1024)
        logits[..., 600:660] = torch.arange(60).float() / 30
        info = _info([20], 0.95)
        args = (
            torch.zeros(1, 15, 2),
            torch.tensor([0]),
            info,
            torch.linspace(0.01, 0.99, 15).view(1, -1),
            lambda ids: torch.zeros(*ids.shape, 2),
        )
        tokens, proposal = head.draft(logits, *args)
        _, first = preview_distributions(logits[:, :8], info)
        with patch.object(llada3_correction, "filtered", wraps=filtered) as filters:
            observed, shared = head.draft(logits, *args, native=first)
        # The GRU still filters its compact shortlist after the first token.
        for call in filters.call_args_list:
            self.assertEqual(call.args[0].shape[-1], 20)
        self.assertTrue(torch.equal(observed, tokens))
        self.assertTrue(torch.equal(shared.weights, proposal.weights))
        self.assertTrue(torch.equal(shared.ids, proposal.ids))
        with self.assertRaises(ValueError):
            head.draft(logits[..., :512], *args, native=first)

        native = filtered(logits[:, :8], info, top_k=32)
        shortlist = _candidates(logits)
        # This local shard contains none of the target words.
        with patch.object(llada3_correction, "_candidates", side_effect=AssertionError):
            observed, q = head.draft(
                logits[..., :512], *args, native=native, shortlist=shortlist
            )
        self.assertTrue((observed >= 600).all())
        self.assertEqual(q.vocab, proposal.vocab)
        torch.testing.assert_close(observed, tokens)
        torch.testing.assert_close(q.weights, proposal.weights)
        torch.testing.assert_close(q.ids, proposal.ids)

    def test_bucket_collisions_ties_and_global_normalizer(self):
        logits = torch.full((1, 7, 1024), -torch.inf)
        logits[..., [0, 128, 256, 512, 640]] = torch.tensor([5.0, 5.0, 4.0, 3.0, 3.0])
        original = logits.clone()
        ids, lp = _candidates(logits)
        # Global third (256) lost its bucket. It still contributes to log Z.
        self.assertEqual(ids[0, 0, :4].tolist(), [0, 128, 512, 640])
        self.assertEqual(lp.isfinite().sum().item(), 4 * 7)
        torch.testing.assert_close(lp[..., 0], 5 - logits.logsumexp(-1))
        torch.testing.assert_close(logits, original)

    def test_filtered_support_precedes_fixed_and_learned_powers(self):
        logits = torch.full((1, 15, 1024), -torch.inf)
        logits[..., :4] = torch.tensor([0.45, 0.30, 0.20, 0.05]).log()
        hidden = torch.zeros(1, 15, 2)
        hidden[:, 1, 0] = 1
        hidden[:, 2, 0] = -1
        draws = torch.linspace(0, 0.99, 15).view(1, 15)
        for learned in (False, True):
            head = _empty_head(learned)
            if learned:
                with torch.no_grad():
                    head.preview[0, 0] = 20
                powers = [1, 8, 0.25] + [1] * 12
            else:
                powers = [1, 1.8, 3, 3] + [4] * 11
            tokens, q = head.draft(
                logits,
                hidden,
                torch.tensor([7]),
                _info([20], 0.7),
                draws,
                lambda ids: torch.zeros(*ids.shape, 2),
            )
            # At p=.7 the first two tokens survive before the power is applied.
            expected = torch.tensor([0.6, 0.4]).pow(torch.tensor(powers)[:, None])
            expected /= expected.sum(-1, keepdim=True)
            torch.testing.assert_close(q.weights[0, :, :2], expected)
            self.assertFalse(q.weights[..., 2:].any())
            torch.testing.assert_close(q.sample(draws), tokens)

    def test_actual_parent_outside_shortlist_and_batched_temperature(self):
        head = _empty_head()
        with torch.no_grad():
            # One live GRU channel. Its output has the sign of the parent.
            head.gru.weight_ih_l0[1024, 0] = 1
            head.proj.weight[0, 0] = 1
            head.key.weight[0, 0] = 1
            head.strength[0].weight[0, 3] = 1
            head.strength[2].weight[0, 0] = 1
        table = torch.zeros(1024, 2, dtype=torch.bfloat16)
        table[[0, 4]] = -1
        table[[256, 5]] = 1
        embed = Mock(side_effect=lambda ids: table[ids])
        logits = torch.full((2, 7, 1024), -torch.inf)
        logits[:, 0, [0, 128, 256]] = torch.tensor([1.0, 0.5, 0.25])
        logits[:, 1:, 4:6] = 0
        draws = torch.zeros(2, 7)
        draws[1, 0] = 0.999
        info = _info([20, 32])
        tokens, q = head.draft(
            logits,
            torch.zeros(2, 7, 2),
            torch.tensor([7, 7]),
            info,
            draws,
            embed,
            position_powers=(1.0,) * 4,
            temperature_scale=0.75,
        )
        embed.assert_called_once()
        self.assertEqual(tokens[:, 0].tolist(), [0, 256])
        self.assertEqual(tokens[:, 1].tolist(), [4, 5])
        self.assertEqual(q.vocab, 1024)
        torch.testing.assert_close(info.temperatures, torch.ones(2, 1))
        first = (torch.tensor([1.0, 0.5, 0.25]) / 0.75).softmax(-1)
        torch.testing.assert_close(q.weights[:, 0, :3], first.expand(2, 3))
        # The second parent was third in its bucket. Its feature rank is 20.
        delta = torch.tensor(math.tanh(1) / 2).bfloat16().float()
        rank_feature = torch.tensor([0.0, 1.0])
        eta = 2 * torch.nn.functional.silu(rank_feature).sigmoid()
        expected = (2 * delta * eta / 0.75).sigmoid()
        torch.testing.assert_close(q.weights[:, 1, 0], expected)
        torch.testing.assert_close(q.sample(draws), tokens)

    def test_air_b8_preserves_temperature_and_calibrates_actual_q(self):
        # At p=0.7 exactly two candidates survive before GT-CE or TVCE.
        logits = torch.full((2, 7, 1024), -torch.inf)
        logits[..., :4] = torch.tensor([0.45, 0.30, 0.20, 0.05]).log()
        hidden = torch.zeros(2, 7, 2)
        hidden[0, 1, 0], hidden[0, 2, 0] = 1, -1
        draws = torch.linspace(0, 0.99, 14).view(2, 7)
        opts = batched_draft_options(8, 2560)
        self.assertEqual(batched_draft_options(8, 1536)["temperature_scale"], 0.75)
        for learned in (False, True):
            head = _empty_head(learned)
            if learned:
                with torch.no_grad():
                    head.preview[0, 0] = 20
                powers = [1, 8, 0.25] + [1] * 4
            else:
                powers = [1, 1.8, 3, 3, 4, 4, 4]
            tokens, q = head.draft(
                logits,
                hidden,
                torch.tensor([7, 7]),
                _info([20, 1], 0.7),
                draws,
                lambda ids: torch.zeros(*ids.shape, 2),
                **opts,
            )
            expected = torch.tensor([0.6, 0.4]).pow(torch.tensor(powers)[:, None])
            expected /= expected.sum(-1, keepdim=True)
            torch.testing.assert_close(q.weights[0, :, :2], expected)
            self.assertTrue(torch.all(q.weights[1, :, 0] == 1))
            self.assertFalse(q.weights[..., 2:].any())
            torch.testing.assert_close(q.sample(draws), tokens)

    def test_packed_air_rechecks_identity_before_loading(self):
        from safetensors.torch import save_file

        from sglang.srt.speculative.llada3_packed import PREFIX, tensor_digest

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(llada3_correction.WIDTHS, air=2),
        ):
            path = Path(tmp) / "mixed.safetensors"
            state = _empty_head(learned=True).state_dict()
            digest = tensor_digest(state)
            shard = {PREFIX + name: tensor for name, tensor in state.items()}
            shard["model.visual.weight"] = torch.zeros(1)
            save_file(shard, path)
            before = torch.random.get_rng_state()
            head = load_head("air", path, sha256=digest, learned_power=True)
            torch.testing.assert_close(torch.random.get_rng_state(), before)
            torch.testing.assert_close(head.state_dict(), state)
            self.assertFalse(head.training)
            shard[PREFIX + "scale_weight"][0] = 1
            save_file(shard, path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_head("air", path, sha256=digest, learned_power=True)

    def test_load_validates_digest_and_parameters_without_rng_changes(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(llada3_correction.WIDTHS, tiny=2),
        ):
            path = Path(tmp) / "head.pt"
            state = _empty_head(learned=True).state_dict()
            export = {
                "format": "tiny_joint_v1",
                "config": {"pool": 20, "mode": "post", "depth": False},
                "state_dict": state,
            }
            torch.save(export, path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_head("tiny", path, sha256="wrong", learned_power=True)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            before = torch.random.get_rng_state()
            head = load_head("tiny", path, sha256=digest, learned_power=True)
            torch.testing.assert_close(torch.random.get_rng_state(), before)
            self.assertFalse(head.training)
            torch.testing.assert_close(head.state_dict(), state)
            state["scale_weight"][0] = torch.nan
            torch.save(export, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "scale_weight"):
                load_head("tiny", path, sha256=digest, learned_power=True)
