# SPDX-License-Identifier: Apache-2.0
"""Check graph direction, width and fallback without a GPU."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative import llada3_cuda_graph_runner as llada3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLLaDA3Graph(CustomTestCase):
    def setUp(self):
        runner = llada3.LLaDA3DecodeCudaGraphRunner.__new__(
            llada3.LLaDA3DecodeCudaGraphRunner
        )
        runner.captured_req_width = 16
        runner.verify_only = False
        runner.capture_bs = [1]
        runner.model_runner = SimpleNamespace(capture_tail_hooks=[])
        runner.attention_graph_variants = None
        with patch.object(DecodeCudaGraphRunner, "capture"):
            runner.capture()
        self.runner = runner

    def test_staged_preview_inputs_are_reused_once(self):
        graph = self.runner
        graph.raw_num_token = 16
        graph._restage_skip = graph._batched_small_copy = False
        graph.num_prefilled_input_skips = 0
        batch = Mock(input_ids=torch.arange(16), positions=torch.arange(16) + 35)
        graph.buffers = Mock(
            input_ids=batch.input_ids.clone(), positions=batch.positions.clone()
        )
        with patch.object(graph, "load_batch") as load:
            graph.stage_preview(batch)
        load.assert_called_once_with(batch)
        batch.mark_forward_metadata_ready.assert_called_once()
        versions = graph.buffers.input_ids._version, graph.buffers.positions._version
        graph._copy_replay_inputs(batch)
        self.assertEqual(
            versions,
            (graph.buffers.input_ids._version, graph.buffers.positions._version),
        )
        # Verify can update the very same storage when it fills the suffix.
        batch.input_ids[5:] += 100
        graph._copy_replay_inputs(batch)
        torch.testing.assert_close(graph.buffers.input_ids, batch.input_ids)

    def test_inline_verify_reuses_only_unchanged_staged_inputs(self):
        """Standalone GRU edits and replacement tensors must reach the graph."""

        class Row:
            def mark_forward_metadata_ready(self):
                pass

            def needs_forward_metadata_init(self):
                return False

        graph = self.runner
        graph.raw_num_token = 16
        graph._restage_skip = graph._batched_small_copy = False
        graph.num_prefilled_input_skips = 0
        for inline in (True, False):
            graph.sampling_tail = SimpleNamespace(inline_verify=inline)
            batch = Row()
            batch.input_ids = torch.arange(16)
            batch.positions = torch.arange(16) + 35
            batch.is_llada3_preview = False
            graph.buffers = SimpleNamespace(
                input_ids=batch.input_ids.clone(), positions=batch.positions.clone()
            )
            with patch.object(DecodeCudaGraphRunner, "load_batch", lambda *args: None):
                if inline:
                    # The skip applies exactly once, even when another
                    # planner later edits these same tensors in place.
                    graph.stage_sampled(batch)
                    version = graph.buffers.input_ids._version
                    graph.load_batch(batch)
                    self.assertEqual(graph.buffers.input_ids._version, version)
                    batch.input_ids[1] += 37
                    graph._copy_replay_inputs(batch)
                    torch.testing.assert_close(graph.buffers.input_ids, batch.input_ids)
                graph.stage_sampled(batch)
                version = graph.buffers.input_ids._version
                batch.positions = batch.positions + 1
                if not inline:
                    batch.input_ids[5:] += 100
                graph.load_batch(batch)
                torch.testing.assert_close(graph.buffers.input_ids, batch.input_ids)
                torch.testing.assert_close(graph.buffers.positions, batch.positions)
                self.assertEqual(graph.buffers.input_ids._version == version, inline)
                # A fallback must release the unconsumed plan. A later row
                # of the same width can replace its IDs after planning.
                graph.stage_sampled(batch)
                graph.require_eager_verify(batch)
                self.assertFalse(graph.can_run_graph(batch))
                ids = weakref.ref(batch.input_ids)
                del batch
                self.assertIsNone(ids())
                other = Row()
                other.is_llada3_preview = False
                other.input_ids = torch.arange(16)
                other.positions = torch.arange(16) + 36
                graph.stage_sampled(other)
                other.input_ids = other.input_ids + 32
                self.assertTrue(graph.can_run_graph(other))
                graph.load_batch(other)
                torch.testing.assert_close(graph.buffers.input_ids, other.input_ids)

    def test_verify_staging_restages_corrected_tokens_and_expires(self):
        graph = self.runner
        batch = Mock()
        batch.needs_forward_metadata_init.return_value = False
        with (
            patch.object(DecodeCudaGraphRunner, "load_batch") as load,
            patch.object(graph, "_copy_replay_inputs") as copy,
        ):
            graph.stage_sampled(batch)
            self.assertTrue(graph.can_run_graph(batch))
            graph.load_batch(batch)
            copy.assert_called_once_with(batch)
            graph.load_batch(batch)
            self.assertEqual(load.call_count, 2)
            graph.stage_sampled(batch)
            graph.load_batch(Mock())
            graph.load_batch(batch)
            self.assertEqual(copy.call_count, 1)

    def test_unselected_width_releases_batch_and_recapture_drops_plan(self):
        class Row:
            def mark_forward_metadata_ready(self):
                pass

        runner = self.runner
        with patch.object(DecodeCudaGraphRunner, "load_batch", lambda *args: None):
            row = Row()
            pending = weakref.ref(row)
            runner.stage_sampled(row)
            del row
            self.assertIsNone(pending())
            row = Row()
            runner.stage_sampled(row)
            with patch.object(DecodeCudaGraphRunner, "capture"):
                runner.capture()
            self.assertIsNone(runner._staged_row)

    def test_adaptive_verify_without_overlap_keeps_unpacked_output(self):
        tail = llada3.LLaDA3SamplingTail(Mock(), Mock(), "cpu", adaptive=True)
        self.assertFalse(tail.pack_output)
        self.assertFalse(hasattr(tail, "output_rows"))

    def test_short_graph_isolates_width_dependent_inputs(self):
        runner = self.runner
        shared = runner._private_input_slots()
        runner.verify_only = True
        private = runner._private_input_slots()
        self.assertEqual(
            private - shared,
            {
                "input_ids",
                "positions",
                "seq_lens_cpu",
                "num_token_non_padded",
                "global_num_tokens_gpu",
                "global_num_tokens_for_logprob_gpu",
            },
        )

    def test_capture_and_replay_use_same_direction(self):
        variants = self.runner.attention_graph_variants
        self.assertEqual(len(set(variants.capture_labels)), 2)
        for label, preview in (
            ("llada3_preview", True),
            ("llada3_verify", False),
        ):
            with (
                self.subTest(label=label),
                patch.object(
                    llada3, "get_capture_attention_variant", return_value=label
                ),
                patch.object(
                    llada3,
                    "get_spec",
                    return_value=SimpleNamespace(llada3_correction_head="head.pt"),
                ),
                patch.object(
                    DecodeCudaGraphRunner,
                    "get_spec_info",
                    return_value=SimpleNamespace(),
                ),
            ):
                batch = SimpleNamespace(
                    spec_info=self.runner.get_spec_info(32),
                    is_llada3_preview=False,
                )
                with patch.object(
                    DecodeCudaGraphRunner,
                    "capture_prepare",
                    return_value=(batch, None, None),
                ):
                    self.runner.capture_prepare(2, 32)
                self.assertEqual(batch.is_llada3_preview, preview)
                self.assertIn(label, variants.capture_labels)
                self.assertEqual(variants.select(batch), label)
                self.assertEqual(batch.capture_hidden_mode.is_full(), preview)
                if preview:
                    self.assertEqual(batch.extend_seq_lens_cpu, [16, 16])

    def test_b16_correction_graph_is_single_row_and_sampled_only(self):
        runner = self.runner
        hook = Mock(spec=llada3.LLaDA3SamplingTail, block_size=16, inline_verify=False)
        runner.model_runner.capture_tail_hooks.append(hook)
        facts = SimpleNamespace(all_greedy=False)
        batch = SimpleNamespace(
            is_llada3_preview=True, sampling_info=SimpleNamespace(facts=facts)
        )
        with patch.object(DecodeCudaGraphRunner, "capture"):
            runner.capture()
            variants = runner.attention_graph_variants
            self.assertEqual(len(set(variants.capture_labels)), 4)
            self.assertEqual(variants.select(batch), "llada3_sample_preview")
            batch.is_llada3_preview = False
            self.assertEqual(variants.select(batch), "llada3_sample_verify")
            facts.all_greedy = True
            self.assertEqual(variants.select(batch), "llada3_verify")
            facts.all_greedy = False
            runner.capture_bs = [2]
            runner.capture()
            self.assertIsNone(runner.sampling_tail)
            self.assertEqual(
                runner.attention_graph_variants.select(batch), "llada3_verify"
            )
            runner.verify_only = True
            runner.capture()
            self.assertIsNone(runner.attention_graph_variants)
            runner.capture_bs = [1]
            runner.capture()
            self.assertIs(runner.sampling_tail, hook)
            self.assertEqual(
                runner.attention_graph_variants.capture_labels,
                ("llada3_sample_verify",),
            )

    @patch("sglang.srt.speculative.llada3_head_config.VOCAB_SIZE", 32)
    def test_air_recapture_without_shards_invalidates_tail_confidence(self):
        from sglang.srt.speculative.llada3_sampling import filtered

        head = Mock()
        tail = llada3.LLaDA3SamplingTail(
            head, Mock(), "cpu", adaptive=True, air_tvce=True
        )
        batch = SimpleNamespace(is_llada3_preview=True, input_ids=torch.arange(16))
        logits = torch.randn(15, 32)
        output = SimpleNamespace(
            next_token_logits=logits, hidden_states=torch.zeros(16, 2)
        )
        proposal = filtered(logits[None], tail.info, top_k=32)
        head.draft.return_value = (proposal.ids[..., 0], proposal)
        tail.confidence.fill_(0.95)
        with patch.object(
            llada3,
            "get_capture_attention_variant",
            return_value="llada3_sample_preview",
        ):
            tail(SimpleNamespace(captured_req_width=16), output, batch, 16)
        torch.testing.assert_close(tail.confidence[2:], torch.full((2,), -1.0))
        self.assertTrue(torch.all(tail.confidence[:2] > 0))

    @patch("sglang.srt.speculative.llada3_head_config.VOCAB_SIZE", 32)
    def test_tail_refreshes_draws_filters_and_proposal(self):
        from sglang.srt.speculative.llada3_sampling import (
            Distribution,
            filtered,
            verify_proposal,
        )

        head = Mock()
        tail = llada3.LLaDA3SamplingTail(
            head, Mock(), "cpu", adaptive=True, pack_output=True
        )
        batch = SimpleNamespace(is_llada3_preview=True, input_ids=torch.arange(16))
        output = SimpleNamespace(
            next_token_logits=torch.arange(512).view(16, 32).float() / 8,
            hidden_states=torch.arange(32).view(16, 2),
        )
        for temp, p in [(0.7, 0.85), (1.2, 0.99)]:
            info = SimpleNamespace(
                temperatures=torch.tensor([[temp]]), top_ps=torch.tensor([p])
            )
            draws = torch.linspace(0.01, 0.98, 31).view(1, -1) * p
            tail.prepare(info, draws)
            torch.testing.assert_close(tail.info.temperatures, info.temperatures)
            torch.testing.assert_close(tail.info.top_ps, info.top_ps)
            raw = filtered(output.next_token_logits[None, 1:], tail.info, top_k=32)
            q = Distribution(raw.weights.clone(), raw.ids.clone(), 32)
            tokens = q.sample(draws[:, :15])
            head.draft.return_value = (tokens, q)
            batch.is_llada3_preview = True
            with patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_preview",
            ):
                previous = tail.capture_id
                preview = SimpleNamespace(
                    next_token_logits=output.next_token_logits[1:],
                    hidden_states=output.hidden_states,
                )
                tail(SimpleNamespace(captured_req_width=16), preview, batch, 16)
                torch.testing.assert_close(
                    head.draft.call_args.args[0], output.next_token_logits[None, 1:]
                )
                self.assertIsNot(previous, tail.capture_id)
            torch.testing.assert_close(head.draft.call_args.args[4], draws[:, :15])
            # Verify must not alias a temporary in the shared capture pool.
            q.weights.zero_()
            torch.testing.assert_close(tail.proposal.weights, raw.weights)
            batch.is_llada3_preview = False
            for width in (4, 8, 16):
                verify = SimpleNamespace(
                    next_token_logits=output.next_token_logits[:width]
                )
                with patch.object(
                    llada3,
                    "get_capture_attention_variant",
                    return_value="llada3_sample_verify",
                ):
                    tail(
                        SimpleNamespace(captured_req_width=width), verify, batch, width
                    )
                expected = verify_proposal(
                    verify.next_token_logits[None],
                    tail.info,
                    raw,
                    tokens,
                    draws[:, 15:],
                    last_is_pending=width == 4,
                )
                torch.testing.assert_close((tail.accepted, tail.bonus), expected)
                accepted, bonus = expected
                n = int(accepted[0])
                self.assertEqual(tail.output_rows[0, 0].item(), n)
                torch.testing.assert_close(
                    tail.output_rows[0, 1 : n + 1], tokens[0, :n]
                )
                self.assertEqual(tail.output_rows[0, n + 1].item(), bonus[0].item())
        with patch.object(
            llada3,
            "get_capture_attention_variant",
            return_value="llada3_preview",
        ):
            tail(None, None, None, None)
        self.assertEqual(head.draft.call_count, 2)

    def test_b8_capture_reserves_largest_bucket_and_rejects_bad_shapes(self):
        runner = self.runner
        runner.captured_req_width = 8
        runner.capture_bs = [1, 2, 4]
        tail = llada3.LLaDA3SamplingTail(Mock(), Mock(), "cpu", False, block_size=8)
        runner.model_runner.capture_tail_hooks.append(tail)
        with patch.object(DecodeCudaGraphRunner, "capture"):
            runner.capture()
        self.assertIs(runner.sampling_tail, tail)
        self.assertEqual(tail.uniforms.shape, (4, 15))
        self.assertIn(
            "llada3_sample_preview", runner.attention_graph_variants.capture_labels
        )
        with patch.object(
            llada3,
            "get_capture_attention_variant",
            return_value="llada3_sample_verify",
        ):
            for width, count in ((16, 16), (8, 0), (8, 31), (8, 40)):
                runner.captured_req_width = width
                with (
                    self.subTest(width=width, count=count),
                    self.assertRaisesRegex(ValueError, "B8 sampling bucket"),
                ):
                    tail(runner, None, None, count)

    @patch("sglang.srt.speculative.llada3_head_config.VOCAB_SIZE", 32)
    def test_b8_padded_preview_and_verify_keep_only_live_rows(self):
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )
        from sglang.srt.speculative.llada3_sampling import Distribution, verify_proposal

        head = Mock()
        tail = llada3.LLaDA3SamplingTail(head, Mock(), "cpu", False, block_size=8)
        tail.reserve(4)
        runner = SimpleNamespace(captured_req_width=8)
        rng = torch.Generator().manual_seed(42)
        # A partially filled bucket, a full one, then a smaller graph.
        for rows, ks in ((4, [1, 2, 32]), (4, [32, 20, 1, 2]), (1, [2])):
            live = len(ks)
            info = SamplingBatchInfo(
                vocab_size=32,
                temperatures=torch.rand(live, 1, generator=rng) + 0.5,
                top_ps=torch.rand(live, generator=rng) * 0.3 + 0.7,
                top_ks=torch.tensor(ks, dtype=torch.int32),
                facts=SamplingFacts.from_top_ks(
                    min(ks), max(ks), need_top_p=True, need_min_p=False
                ),
            )
            draws = torch.rand(live, 15, generator=rng)
            tail.prepare(info, draws)
            live_q = tail.proposal
            self.assertEqual(live_q.weights.shape, (live, 7, 32))
            batch = SimpleNamespace(
                is_llada3_preview=True, input_ids=torch.arange(rows * 8)
            )
            logits = torch.randn(rows, 8, 32, generator=rng)
            out = SimpleNamespace(
                next_token_logits=logits.flatten(0, 1),
                hidden_states=torch.arange(rows * 16).view(-1, 2),
            )
            # Stand in for the correction head. Verify still performs real
            # rejection sampling against independent target distributions.
            weights = torch.randn(rows, 7, 32, generator=rng).softmax(-1)
            q = Distribution(weights, torch.arange(32).expand_as(weights), 32)
            candidates = q.sample(tail.uniforms[:rows, :7])
            head.draft.return_value = (candidates, q)
            with patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_preview",
            ):
                preview = SimpleNamespace(
                    next_token_logits=logits[:, 1:].flatten(0, 1),
                    hidden_states=out.hidden_states,
                )
                tail(runner, preview, batch, rows * 8)
            args, kwargs = head.draft.call_args
            torch.testing.assert_close(args[0], logits[:, 1:])
            torch.testing.assert_close(args[2], batch.input_ids[::8])
            self.assertEqual(args[3].top_ks.shape, (rows,))
            for name in ("temperatures", "top_ps", "top_ks"):
                torch.testing.assert_close(
                    getattr(args[3], name)[:live], getattr(info, name)
                )
            torch.testing.assert_close(args[4][:live], draws[:, :7])
            self.assertEqual(kwargs["temperature_scale"], 0.75)
            self.assertEqual(kwargs["position_powers"], (1.0,) * 4)
            self.assertIs(tail.proposal, live_q)
            torch.testing.assert_close(live_q.weights, q.weights[:live])
            torch.testing.assert_close(live_q.ids, q.ids[:live])
            expected = verify_proposal(
                logits[:live],
                info,
                live_q,
                candidates[:live],
                draws[:, 7:],
                last_is_pending=False,
            )
            batch.is_llada3_preview = False
            with patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_verify",
            ):
                tail(runner, out, batch, rows * 8)
            torch.testing.assert_close(
                (tail.accepted[:live], tail.bonus[:live]), expected
            )
            counts, bonus = expected
            emitted = torch.cat(
                (candidates[:live], torch.zeros_like(bonus[:, None])), dim=1
            )
            emitted.scatter_(1, counts[:, None], bonus[:, None])
            torch.testing.assert_close(tail.output_rows[:live, 0], counts)
            torch.testing.assert_close(tail.output_rows[:live, 1:], emitted)

    @patch("sglang.srt.speculative.llada3_head_config.VOCAB_SIZE", 32)
    def test_native_b8_uses_sharpened_proposals_and_unmodified_targets(self):
        """Preview Q is preserved for rejection across mixed rows and padding."""
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )
        from sglang.srt.speculative.llada3_sampling import filtered, verify_proposal

        tail = llada3.LLaDA3SamplingTail(None, None, "cpu", False, block_size=8)
        tail.reserve(4)
        runner = SimpleNamespace(captured_req_width=8)
        rng = torch.Generator().manual_seed(365)
        info = SamplingBatchInfo(
            vocab_size=32,
            temperatures=torch.tensor([[0.0], [0.8], [1.0]]),
            top_ps=torch.tensor([1.0, 0.85, 0.95]),
            top_ks=torch.tensor([1, 8, 32], dtype=torch.int32),
            facts=SamplingFacts.from_top_ks(1, 32, need_top_p=True, need_min_p=False),
        )
        draws = torch.rand(3, 15, generator=rng)
        tail.prepare(info, draws)
        preview = torch.randn(4, 7, 32, generator=rng)
        verify = torch.randn(4, 8, 32, generator=rng)
        for logits, label in ((preview, "preview"), (verify, "verify")):
            batch = SimpleNamespace(is_llada3_preview=label == "preview")
            out = SimpleNamespace(next_token_logits=logits.flatten(0, 1))
            with patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_" + label,
            ):
                tail(runner, out, batch, 32)

        expected = filtered(preview[:3] / 0.75, info, top_k=32)
        tokens = expected.sample(draws[:, :7])
        torch.testing.assert_close(tail.proposal.weights, expected.weights)
        torch.testing.assert_close(tail.proposal.ids, expected.ids)
        torch.testing.assert_close(tail.candidates[:3], tokens)
        counts, bonus = verify_proposal(
            verify[:3], info, expected, tokens, draws[:, 7:], last_is_pending=False
        )
        torch.testing.assert_close(tail.accepted[:3], counts)
        torch.testing.assert_close(tail.bonus[:3], bonus)

    @patch("sglang.srt.speculative.llada3_head_config.VOCAB_SIZE", 64)
    def test_native_short_preview_only_updates_the_live_proposal(self):
        from sglang.srt.speculative.llada3_sampling import filtered, verify_proposal

        tail = llada3.LLaDA3SamplingTail(None, None, "cpu", adaptive=True)
        runner = SimpleNamespace(captured_req_width=8, sampling_tail=tail)
        info = SimpleNamespace(
            temperatures=torch.tensor([[0.8]]),
            top_ks=torch.tensor([13]),
            top_ps=torch.tensor([0.95]),
        )
        rng = torch.Generator().manual_seed(123)
        draws = torch.rand(1, 31, generator=rng)
        tail.prepare(info, draws)
        tail.proposal.weights.fill_(torch.nan)
        tail.candidates.fill_(-1)
        self.assertEqual(tail.info.top_ks.item(), 13)
        preview = torch.randn(1, 7, 64, generator=rng)
        verify = torch.randn(1, 8, 64, generator=rng)
        for label, logits in (("preview", preview), ("verify", verify)):
            batch = SimpleNamespace(is_llada3_preview=label == "preview")
            out = SimpleNamespace(next_token_logits=logits[0])
            with patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_" + label,
            ):
                tail(runner, out, batch, 8)
        raw = filtered(preview, tail.info)
        powers = torch.tensor([1.0, 1.8, 3.0, 3.0, 4.0, 4.0, 4.0])
        q = raw.weights.pow(powers.view(1, 7, 1))
        q /= q.sum(-1, keepdim=True)
        torch.testing.assert_close(tail.proposal.weights[:, :7], q)
        self.assertTrue(tail.proposal.weights[:, 7:].isnan().all())
        self.assertTrue((tail.candidates[:, 7:] == -1).all())
        expected = verify_proposal(
            verify,
            tail.info,
            tail.proposal,
            tail.candidates,
            draws[:, 15:],
            last_is_pending=False,
        )
        self.assertGreaterEqual(tail.accepted.item(), 0)
        torch.testing.assert_close((tail.accepted, tail.bonus), expected)

    def test_b8_native_graph_never_truncates_wide_or_unrestricted_rows(self):
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.sampling.sampling_params import TOP_K_ALL

        variants = llada3._LLaDA3Variants(
            sampled=True, verify_only=False, short_proposals=True
        )
        for k in (32, 33, TOP_K_ALL):
            facts = SamplingFacts.from_top_ks(1, k, need_top_p=True, need_min_p=False)
            for preview in (True, False):
                batch = SimpleNamespace(
                    is_llada3_preview=preview,
                    sampling_info=SimpleNamespace(facts=facts),
                )
                phase = "preview" if preview else "verify"
                suffix = "sample_" + phase if k == 32 else phase
                self.assertEqual(variants.select(batch), "llada3_" + suffix)

    def test_sampled_verify_corrects_only_live_suffix(self):
        tail = llada3.LLaDA3SamplingTail(
            Mock(), Mock(), "cpu", adaptive=True, air_tvce=True, pack_output=True
        )
        tail.candidates.copy_(torch.arange(1, 16))
        self.runner.sampling_tail = tail
        with patch.object(tail, "_run_suffix") as run:
            for label, width in (
                ("llada3_sample_preview", 16),
                ("llada3_verify", 16),
                ("llada3_sample_verify", 4),
                ("llada3_sample_verify", 8),
                ("llada3_sample_verify", 16),
            ):
                batch = SimpleNamespace(input_ids=torch.full((16,), -1))
                self.runner.captured_req_width = width
                with patch.object(
                    llada3, "get_capture_attention_variant", return_value=label
                ):
                    tail.capture_verify_inputs(self.runner, batch)
                expected = torch.full((16,), -1)
                if label == "llada3_sample_verify" and width > 4:
                    run.assert_called_once_with(width)
                    expected[5:width] = torch.arange(5, width)
                else:
                    run.assert_not_called()
                torch.testing.assert_close(batch.input_ids, expected)
                run.reset_mock()

    def test_same_w8_verify_keeps_two_independent_proposals(self):
        """A B16 short verify must never consume or write a B8 proposal."""
        runner = self.runner
        runner.captured_req_width = 8
        single = llada3.LLaDA3SamplingTail(
            Mock(), Mock(), "cpu", adaptive=True, block_size=16
        )
        batch = llada3.LLaDA3SamplingTail(
            Mock(), Mock(), "cpu", adaptive=False, block_size=8
        )
        runner.model_runner.capture_tail_hooks.extend([single, batch])
        with (
            patch.object(DecodeCudaGraphRunner, "capture"),
            patch.object(
                llada3,
                "get_capture_attention_variant",
                return_value="llada3_sample_verify",
            ),
        ):
            for verify_only, active, inactive in (
                (True, single, batch),
                (False, batch, single),
            ):
                runner.verify_only = verify_only
                runner.capture()
                self.assertIs(runner.sampling_tail, active)
                inactive_id = inactive.capture_id
                inactive(runner, None, None, 8)
                with patch.object(inactive, "_run_suffix") as suffix:
                    inactive.capture_verify_inputs(runner, None)
                    suffix.assert_not_called()
                self.assertIs(inactive.capture_id, inactive_id)

    def test_eager_verify_overrides_preplanned_replay_for_one_row(self):
        graph = self.runner
        batch = Mock()
        batch.needs_forward_metadata_init.return_value = False
        with patch.object(graph, "load_batch"):
            graph.stage_sampled(batch)
        self.assertTrue(graph.can_run_graph(batch))
        graph.require_eager_verify(batch)
        self.assertFalse(graph.can_run_graph(batch))
        other = Mock()
        with patch.object(graph, "load_batch"):
            graph.stage_sampled(other)
        other.needs_forward_metadata_init.return_value = False
        self.assertTrue(graph.can_run_graph(other))

    def test_only_matching_target_layout_can_replay(self):
        b = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND,
            is_llada3_preview=True,
            ragged_verify_layout=None,
            spec_info=None,
        )
        with patch.object(
            DecodeCudaGraphRunner, "can_run_graph", return_value=True
        ) as native:
            self.assertFalse(self.runner.can_run_graph(b))
            b.forward_mode = ForwardMode.TARGET_VERIFY
            b.spec_info = SimpleNamespace(num_tokens_per_req=8)
            self.assertFalse(self.runner.can_run_graph(b))
            b.spec_info.num_tokens_per_req = 16
            self.runner.verify_only = True
            self.assertFalse(self.runner.can_run_graph(b))
            b.is_llada3_preview = False
            b.ragged_verify_layout = object()
            self.assertFalse(self.runner.can_run_graph(b))
            native.assert_not_called()
            b.ragged_verify_layout = None
            self.assertTrue(self.runner.can_run_graph(b))
            native.assert_called_once_with(b)


if __name__ == "__main__":
    unittest.main()
