# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the one-slot sampled LLaDA3 Preview relay."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative import llada3_draft_overlap as overlap
from sglang.srt.speculative.llada3_sampling import SeededDraws
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEarlyDraft(CustomTestCase):
    def setUp(self):
        self.req = SimpleNamespace(
            cache_request_handle=object(),
            kv=ReqKvInfo(req_pool_idx=4, kv_committed_len=92, kv_allocated_len=116),
            output_ids=[3],
            sampling_params=SimpleNamespace(
                max_new_tokens=10,
                ignore_eos=False,
                temperature=0.65,
                top_p=0.95,
                top_k=20,
                sampling_seed=None,
            ),
            get_stop_token_ids=lambda: frozenset((42, 99)),
            finished=lambda: False,
            to_finish=None,
            is_retracted=False,
            grammar=None,
        )
        self.relay = SimpleNamespace(
            bonus_tokens=SimpleNamespace(device=torch.device("cuda:0"))
        )
        self.batch = SimpleNamespace(
            reqs=[self.req],
            seq_lens_cpu=torch.tensor([100]),
            spec_info=self.relay,
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=False)),
        )
        self.ids = [3, 2, 5, 9, 4, 17, 29, 7]
        self.result = SimpleNamespace(
            next_draft_input=self.relay, output_ids=[self.ids]
        )
        self.worker = Mock(block_size=16)
        self.worker.model_runner.model_config.context_len = 116
        self.worker._plan_window.return_value = (object(), object())
        self.source = Mock()
        self.generator = self.source.clone_state.return_value
        self.generator.get_offset.side_effect = [20, 24]
        self.source.get_offset.return_value = 20
        self.serving = SimpleNamespace(weight_version=None)
        self.enterContext(
            patch.object(torch.cuda, "default_generators", (self.source,))
        )
        self.enterContext(
            patch.object(overlap, "get_serving", return_value=self.serving)
        )

    def launch(self):
        return overlap.EarlyDraft.launch(self.worker, self.batch, self.result)

    def test_host_tokens_do_not_hide_pending_device_outputs(self):
        """Early Preview can skip copying only the complete host result."""
        logits = LogitsProcessorOutput(next_token_logits=None)
        result = GenerationBatchResult(
            logits_output=logits,
            next_token_ids=torch.tensor([3, 7]),
            accept_lens=torch.tensor([2]),
        )
        self.assertTrue(result.has_host_only_spec_output())
        device_value = torch.empty(1, device="meta")
        for obj, name in (
            (result, "next_token_ids"),
            (result, "accept_lens"),
            (result, "block_accept_lens"),
            (result, "cap_lens"),
            (result, "dllm_block_done"),
            (result, "routed_experts_output"),
            (result, "indexer_topk_output"),
            (result, "kv_weight_version_record"),
            (result, "expert_distribution_metrics"),
            (result, "forward_auxiliary_output"),
            (logits, "sampling_mask_output"),
            (logits, "auxiliary_device_output"),
        ):
            with self.subTest(field=name), patch.object(obj, name, device_value):
                self.assertFalse(result.has_host_only_spec_output())

    def test_preview_queues_after_commit_before_host_wait(self):
        """A packed row is ready before the KV fence, a normal copy is not."""
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        class Event:
            def record(self):
                order.append("commit")

            def synchronize(self):
                order.append("wait")

        class Processor:
            resolve_output_ids = SchedulerBatchResultProcessor.resolve_output_ids

            def _rows_still_in_batch(self, batch):
                return [True]

        def launch():
            order.append("preview")
            self.assertEqual(result.output_ids, [[7, 9]])
            self.assertEqual(result.accept_lens_cpu, [2])
            self.assertEqual(result.grammar_rejected_rows, [False])

        batch = self.batch
        batch.forward_mode = ForwardMode.DECODE
        batch.spec_algorithm = SpeculativeAlgorithm.LLADA3
        batch.return_logprob = batch.has_grammar = False
        scheduler = SimpleNamespace(
            spec_algorithm=batch.spec_algorithm,
            device_module=SimpleNamespace(Event=Event),
            model_worker=SimpleNamespace(
                has_prepared_draft=True, launch_early_draft=launch
            ),
            batch_result_processor=Processor(),
        )
        with get_parallel().override(pp_size=1):
            for hidden in (False, True):
                order = []
                batch.return_hidden_states = hidden
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None),
                    next_token_ids=torch.tensor([7, 9, 42, 42]),
                    accept_lens=torch.tensor([2]),
                    speculative_num_draft_tokens=4,
                )
                Scheduler._copy_sync_spec_output(scheduler, batch, result)
                expected = (
                    ["commit", "wait", "preview"] if hidden else ["commit", "preview"]
                )
                self.assertEqual(order, expected)
                result.copy_done.synchronize()
                self.assertEqual(order, [*expected, "wait"])

    def test_stop_length_ownership_and_capacity_before_preview(self):
        req = self.req
        for target, name, value in (
            (req, "to_finish", object()),
            (req, "is_retracted", True),
            (req, "finished", lambda: True),
            (req, "grammar", object()),
            (req.kv, "req_pool_idx", None),
            (req.kv, "kv_committed_len", 93),
            (req.kv, "kv_allocated_len", 115),
            (req.sampling_params, "max_new_tokens", 9),
            (self.worker.model_runner.model_config, "context_len", 115),
            (self.result, "next_draft_input", object()),
            (self.result, "output_ids", [[]]),
        ):
            with self.subTest(name=name), patch.object(target, name, value):
                self.assertIsNone(self.launch())
        self.ids[3] = 99
        self.assertIsNone(self.launch())
        self.source.clone_state.assert_not_called()
        self.worker._plan_window.assert_not_called()
        req.sampling_params.ignore_eos = True
        self.assertIsNotNone(self.launch())

    def test_draft_waits_for_exact_handoff_before_advancing_rng(self):
        draft = self.launch()
        self.worker._preview.assert_called_once_with(
            self.batch,
            *self.worker._plan_window.return_value,
            early=True,
            generator=self.generator,
            prepared=None,
        )
        self.source.set_offset.assert_not_called()
        self.req.kv.commit_decode(len(self.ids))
        self.assertIs(
            draft.take(self.batch, self.worker.sampling_tail),
            self.worker._preview.return_value,
        )
        self.source.set_offset.assert_called_once_with(24)

    def test_prepare_bounds_and_exact_handoff(self):
        worker, batch = self.worker, self.batch
        worker.device, worker.mask_id = "cpu", 99
        batch.req_pool_indices = torch.tensor([4])
        batch.seq_lens_cpu = torch.tensor([92])
        end = torch.tensor([100])
        advance = torch.tensor([8], dtype=torch.int32)
        plan = worker.model_runner.runner_ids.plan_uniform_extend
        bonus = self.relay.bonus_tokens
        for target, name, value in (
            (self.req.kv, "req_pool_idx", None),
            (self.req.kv, "kv_committed_len", 93),
            (self.req.kv, "kv_allocated_len", 115),
            (worker.model_runner.model_config, "context_len", 115),
        ):
            with self.subTest(name=name), patch.object(target, name, value):
                self.assertIsNone(
                    overlap.PreparedDraft.plan(worker, batch, end, bonus, 8, advance)
                )
        # The actual count would fit but the largest possible count would not.
        self.assertIsNone(
            overlap.PreparedDraft.plan(worker, batch, end, bonus, 16, advance)
        )
        plan.assert_not_called()
        self.source.clone_state.assert_not_called()
        with patch.object(torch, "rand", return_value=torch.zeros(1, 31)) as draw:
            prepared = overlap.PreparedDraft.plan(worker, batch, end, bonus, 8, advance)
        draw.assert_called_once_with((1, 31), device="cpu", generator=self.generator)
        self.assertIs(plan.call_args.kwargs["anchor_src"], bonus)
        self.assertIs(plan.call_args.kwargs["seq_lens"], end)
        self.assertIsNone(plan.call_args.kwargs["seq_lens_cpu"])
        self.assertIs(plan.call_args.kwargs["anchor_out"], prepared.tokens)
        batch.seq_lens_cpu = end
        # A cancelled or stopped request must discard all work before launch.
        with patch.object(self.req, "to_finish", object()):
            self.assertIsNone(
                overlap.EarlyDraft.launch(worker, batch, self.result, prepared)
            )
        worker._preview.assert_not_called()
        draft = overlap.EarlyDraft.launch(worker, batch, self.result, prepared)
        worker._plan_window.assert_not_called()
        self.assertIs(prepared.window.seq_lens_cpu, end)
        worker._preview.assert_called_once_with(
            batch,
            prepared.window,
            prepared.positions,
            early=True,
            generator=self.generator,
            prepared=prepared,
        )
        self.source.set_offset.assert_not_called()
        self.req.kv.commit_decode(len(self.ids))
        self.assertIsNotNone(draft.take(batch, worker.sampling_tail))
        self.source.set_offset.assert_called_once_with(24)

    def test_seeded_preparation_matches_fallback_without_advancing_rng(self):
        worker, batch = self.worker, self.batch
        worker.device, worker.mask_id = "cpu", 99
        worker.seeded_draws = SeededDraws("cpu", 16)
        batch.req_pool_indices = torch.tensor([4])
        batch.seq_lens_cpu = torch.tensor([92])
        self.req.sampling_params.sampling_seed = 0
        end = torch.tensor([100])
        prepared = overlap.PreparedDraft.plan(
            worker, batch, end, self.relay.bonus_tokens, 8, torch.tensor([8])
        )
        self.assertIsNone(prepared.generator)
        torch.testing.assert_close(prepared.draws, worker.seeded_draws.draw(0, 100))
        batch.seq_lens_cpu = end
        with patch.object(self.req.sampling_params, "sampling_seed", 99):
            self.assertIsNone(
                overlap.EarlyDraft.launch(worker, batch, self.result, prepared)
            )
        draft = overlap.EarlyDraft.launch(worker, batch, self.result, prepared)
        self.assertTrue(worker._preview.call_args.kwargs["early"])
        self.assertIsNone(worker._preview.call_args.kwargs["generator"])
        # Also exercise the fallback with the exact length known after Verify.
        fallback = self.launch()
        self.assertTrue(worker._preview.call_args.kwargs["early"])
        self.assertIsNone(worker._preview.call_args.kwargs["generator"])
        self.req.kv.commit_decode(len(self.ids))
        with patch.object(self.req.sampling_params, "sampling_seed", 1):
            self.assertIsNone(draft.take(batch, worker.sampling_tail))
        self.assertIsNotNone(fallback.take(batch, worker.sampling_tail))
        self.source.clone_state.assert_not_called()
        self.source.set_offset.assert_not_called()

    def test_cancel_retraction_weight_or_sampling_change_discards_proposal(self):
        req = self.req
        draft = self.launch()
        req.kv.commit_decode(len(self.ids))
        for target, name, value in (
            (req, "cache_request_handle", object()),
            (req, "to_finish", object()),
            (req, "is_retracted", True),
            (req, "finished", lambda: True),
            (req.kv, "req_pool_idx", 5),
            (req.kv, "kv_committed_len", 99),
            (self.batch, "seq_lens_cpu", torch.tensor([99])),
            (self.relay, "bonus_tokens", object()),
            (req.sampling_params, "top_p", 0.90),
            (req.sampling_params, "temperature", 0.92),
            (self.serving, "weight_version", "next"),
            (self.batch.sampling_info.facts, "all_greedy", True),
        ):
            with self.subTest(name=name), patch.object(target, name, value):
                self.assertIsNone(draft.take(self.batch, self.worker.sampling_tail))
        self.source.set_offset.assert_not_called()

    def test_recapture_without_weight_version_discards_static_proposal(self):
        draft = self.launch()
        self.req.kv.commit_decode(len(self.ids))
        self.worker.sampling_tail.capture_id = object()
        self.assertIsNone(draft.take(self.batch, self.worker.sampling_tail))
        self.assertIsNone(draft.take(self.batch, None))
        self.source.set_offset.assert_not_called()

    def test_preview_graph_fallback_discards_draws(self):
        self.worker._preview.return_value = None
        self.assertIsNone(self.launch())
        self.source.set_offset.assert_not_called()

    def test_advancement_never_rewinds_the_current_generator(self):
        draft = self.launch()
        self.req.kv.commit_decode(len(self.ids))
        self.source.get_offset.return_value = 28
        draft.take(self.batch, self.worker.sampling_tail)
        self.source.set_offset.assert_called_once_with(32)


if __name__ == "__main__":
    unittest.main()
