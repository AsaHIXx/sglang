"""LLaDA3 checkpoints and response-only threshold decoding."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.llada3 import is_llada3
from sglang.srt.dllm.algorithm import get_algorithm_cls
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(**options):
    return BailingHybridConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        vocab_size=10,
        short_conv_kernel_size=4,
        **options,
    )


_CONTRACT = dict(
    block_size=4,
    mask_token_id=8,
    valid_vocab_size=9,
    preview_mixer="bidirectional",
    prediction_alignment="same_position",
)


class TestLLaDA3Config(unittest.TestCase):
    def test_release_and_pre_release_configs_without_training_flag(self):
        for key in ("llada3_config", "lladahybrid_config"):
            with self.subTest(key=key):
                cfg = _config(**{key: dict(_CONTRACT)})
                self.assertTrue(is_llada3(cfg))
                self.assertEqual(cfg.llada3_config, _CONTRACT)
                self.assertEqual(cfg.mask_token_id, 8)

    def test_legacy_config_needs_a_matching_training_flag(self):
        self.assertFalse(is_llada3(_config(other_config=_CONTRACT)))
        legacy = dict(archive_config=_CONTRACT, kda_archive_bidirectional_preview=True)
        self.assertTrue(is_llada3(_config(**legacy)))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            _config(
                **legacy, other_config=_CONTRACT, kda_other_bidirectional_preview=True
            )
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            _config(archive_config=_CONTRACT, kda_archive_bidirectional_preview=False)

    def test_export_metadata(self):
        self.assertFalse(is_llada3(_config()))
        contract = dict(_CONTRACT)
        del contract["preview_mixer"]
        cfg = _config(llada3_config=contract, kda_llada3_bidirectional_preview=True)
        self.assertTrue(is_llada3(cfg))
        self.assertEqual(cfg.mask_token_id, 8)
        self.assertNotIn("preview_mixer", contract)

        for overrides in (
            dict(mask_token_id=True),
            dict(valid_vocab_size=11),
            dict(prediction_alignment="next_token"),
            dict(block_size=0),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _config(llada3_config={**_CONTRACT, **overrides})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            _config(
                llada3_config=_CONTRACT,
                kda_llada3_bidirectional_preview=False,
            )
        with self.assertRaisesRegex(ValueError, "mask_token_id"):
            _config(llada3_config=_CONTRACT, mask_token_id=7)

    def test_preview_graph_resolution(self):
        import tempfile

        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )

        def resolve(yaml, tp, backend=Backend.FULL):
            graph = CudaGraphConfig(
                decode=PhaseConfig(backend=backend, bs=[1, 2, 4, 8]),
                prefill=PhaseConfig(backend=Backend.FULL),
            )
            with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
                f.write(yaml)
                f.flush()
                args = SimpleNamespace(
                    device="cuda",
                    tp_size=tp,
                    pp_size=1,
                    dp_size=1,
                    ep_size=1,
                    attn_cp_size=1,
                    dcp_size=1,
                    enable_two_batch_overlap=False,
                    speculative_algorithm=None,
                    dllm_algorithm_config=f.name,
                    cuda_graph_config=graph,
                )
                get_algorithm_cls("LLaDA3LowConfidence").configure_server_args(args)
            resolved = resolving_view(args).cuda_graph_config
            self.assertEqual(resolved.prefill.backend, Backend.DISABLED)
            self.assertEqual(resolved.decode.bs, [1, 2, 4, 8])
            self.assertEqual(graph.prefill.backend, Backend.FULL)
            return resolved.decode.backend

        enabled = "preview_cuda_graph: true"
        self.assertEqual(resolve("", 1), Backend.DISABLED)
        self.assertEqual(resolve("preview_cuda_graph: false", 4), Backend.DISABLED)
        self.assertEqual(resolve(enabled, 1), Backend.FULL)
        self.assertEqual(resolve(enabled + "\nema_prefix: true", 2), Backend.FULL)
        self.assertEqual(resolve(enabled, 2, Backend.DISABLED), Backend.DISABLED)
        self.assertEqual(resolve(enabled, 4), Backend.FULL)
        self.assertEqual(resolve(enabled + "\nema_prefix: true", 4), Backend.FULL)
        self.assertEqual(resolve(enabled, 4, Backend.DISABLED), Backend.DISABLED)
        self.assertEqual(resolve(enabled, 8), Backend.FULL)
        with self.assertRaisesRegex(ValueError, "TP1, TP2, TP4 or TP8"):
            resolve(enabled, 3)
        with self.assertRaisesRegex(ValueError, "confidence selection"):
            resolve(enabled + "\nposition_selection: soldiff-prior-top1", 1)
        with self.assertRaisesRegex(ValueError, "boolean"):
            resolve("preview_cuda_graph: 'false'", 1)

    def test_only_llada3_is_eligible_for_bd(self):
        args = SimpleNamespace(
            model_path="test",
            revision=None,
            dllm_algorithm="LLaDA3LowConfidence",
            dllm_algorithm_config=None,
            max_prefill_tokens=32,
            max_running_requests=2,
            dllm_fdfo=True,
        )
        with (
            patch("sglang.srt.dllm.config.resolving_view", return_value=args),
            patch("sglang.srt.dllm.config.ModelConfig.from_server_args") as model,
        ):
            model.return_value.hf_config = _config(llada3_config=_CONTRACT)
            config = DllmConfig.from_server_args(args)
            self.assertTrue(config.requires_separate_context_encoding)
            self.assertEqual((config.block_size, config.mask_id), (4, 8))
            model.return_value.hf_config = _config()
            with self.assertRaisesRegex(RuntimeError, "Unknown diffusion"):
                DllmConfig.from_server_args(args)


class TestLLaDA3LowConfidence(unittest.TestCase):
    def _algorithm(self, fdfo, **options):
        name = "LLaDA3LowConfidence"
        config = DllmConfig(
            name,
            options,
            block_size=4,
            mask_id=8,
            max_running_requests=2,
            first_done_first_out_mode=fdfo,
            requires_separate_context_encoding=True,
        )
        return get_algorithm_cls(name)(config)

    def test_causal_prefill_preserves_literal_mask(self):
        batch = SimpleNamespace(
            input_ids=torch.tensor([1, 8, 3]), forward_mode=ForwardMode.EXTEND
        )
        runner = Mock()
        _, ids, *_ = self._algorithm(True).run(runner, batch)
        self.assertEqual(ids, [])
        self.assertEqual(batch.input_ids.tolist(), [1, 8, 3])
        runner.forward.assert_called_once_with(batch, pp_proxy_tensors=None)

    def test_cache_only_clean_scoped_to_context_pass(self):
        from dataclasses import replace

        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.tensor([1, 8, 3]),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            seq_lens_sum=3,
            out_cache_loc=torch.arange(3),
        )
        flags = []

        def forward(fb, **kwargs):
            # EagerRunner reconstructs the batch using dataclasses.replace.
            flags.append(replace(fb).is_llada3_cache_only)
            return SimpleNamespace(logits_output=None, can_run_graph=False)

        runner = SimpleNamespace(forward=forward)
        algo = self._algorithm(True, cache_only_clean=True)
        self._algorithm(True).run(runner, batch)
        _, ids, *_ = algo.run(runner, batch)
        self.assertEqual(ids, [])
        self.assertFalse(batch.is_llada3_cache_only)
        self.assertEqual(batch.input_ids.tolist(), [1, 8, 3])
        algo.run(runner, replace(batch, return_logprob=True))
        algo.run(runner, replace(batch, capture_hidden_mode=CaptureHiddenMode.FULL))
        algo.run(runner, replace(batch, forward_mode=ForwardMode.DECODE))
        self.assertEqual(flags, [False, True, False, False, False])

        runner.forward = Mock(side_effect=RuntimeError("abort"))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            algo.run(runner, batch)
        self.assertFalse(batch.is_llada3_cache_only)

    def test_preview_capture_and_replay_require_the_same_canvas(self):
        from dataclasses import replace

        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

        algo = get_algorithm_cls("LLaDA3LowConfidence")
        batch = ForwardBatch(
            forward_mode=ForwardMode.DLLM_EXTEND,
            batch_size=2,
            input_ids=torch.zeros(64, dtype=torch.long),
            req_pool_indices=torch.tensor([2, 1]),
            seq_lens=torch.tensor([40, 61]),
            seq_lens_sum=101,
            out_cache_loc=torch.arange(64),
            mamba_track_mask=torch.ones(2, dtype=torch.bool),
            mamba_track_indices=torch.tensor([2, 5]),
        )
        self.assertFalse(algo.can_replay_preview(batch, 32))
        algo.prepare_preview_capture(batch, 32)
        self.assertTrue(batch.llada3_preview_single_split)
        self.assertTrue(algo.can_replay_preview(batch, 32))
        self.assertEqual(batch.extend_seq_lens_cpu, [32, 32])
        self.assertEqual(batch.extend_num_tokens, 64)
        self.assertIsNone(batch.mamba_track_mask)
        self.assertIsNone(batch.mamba_track_indices)
        for change in (
            dict(forward_mode=ForwardMode.EXTEND),
            dict(is_llada3_preview=False),
            dict(extend_seq_lens_cpu=[31, 33]),
            dict(input_ids=batch.input_ids[:32]),
            dict(input_embeds=torch.zeros(64, 2)),
            dict(mamba_track_indices=torch.tensor([0, 3])),
            dict(capture_hidden_mode=CaptureHiddenMode.FULL),
        ):
            with self.subTest(field=next(iter(change))):
                self.assertFalse(algo.can_replay_preview(replace(batch, **change), 32))

    def test_preview_graph_must_plan_after_deferred_state_init(self):
        from dataclasses import replace

        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        algo = self._algorithm(
            False,
            maximum_unroll=2,
            preview_cuda_graph=True,
            reuse_preview_metadata=True,
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.DLLM_EXTEND,
            batch_size=1,
            input_ids=torch.zeros(4, dtype=torch.long),
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([7]),
            seq_lens_sum=7,
            out_cache_loc=torch.arange(3, 7),
            extend_seq_lens_cpu=[4],
        )
        plans = []

        def forward(fb, **kwargs):
            self.assertTrue(fb.llada3_preview_single_split)
            graph = algo.can_replay_preview(fb, 4)
            plans.append((graph, fb.needs_forward_metadata_init()))
            if not graph:
                fb.mamba_clear_indices = None
                fb.mamba_cow_src_indices = None
                fb.mamba_cow_dst_indices = None
            return SimpleNamespace(
                logits_output=SimpleNamespace(full_logits=torch.zeros(4, 10)),
                can_run_graph=graph,
            )

        runner = SimpleNamespace(forward=forward)
        algo.run(runner, batch)
        self.assertEqual(plans, [(True, True), (True, False)])
        for pending in (
            dict(mamba_clear_indices=torch.tensor([1])),
            dict(
                mamba_cow_src_indices=torch.tensor([2]),
                mamba_cow_dst_indices=torch.tensor([1]),
            ),
        ):
            plans.clear()
            algo.run(runner, replace(batch, **pending))
            self.assertEqual(plans, [(False, True), (True, True)])

    def test_metadata_reuse_stays_within_one_sync_canvas(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        batch = ForwardBatch(
            forward_mode=ForwardMode.DLLM_EXTEND,
            batch_size=1,
            input_ids=torch.zeros(4, dtype=torch.long),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([7]),
            seq_lens_sum=7,
            out_cache_loc=torch.arange(3, 7),
        )
        plans = []

        def forward(fb, **kwargs):
            plans.append(fb.needs_forward_metadata_init())
            return SimpleNamespace(
                logits_output=SimpleNamespace(full_logits=torch.zeros(4, 10)),
                can_run_graph=False,
            )

        runner = SimpleNamespace(forward=forward)
        sync = self._algorithm(False, maximum_unroll=3, reuse_preview_metadata=True)
        for _ in range(2):
            sync.run(runner, batch)
            self.assertFalse(batch.forward_metadata_ready)
        self.assertEqual(plans, [True, False, False] * 2)

        plans.clear()
        self._algorithm(False, maximum_unroll=2).run(runner, batch)
        fdfo = self._algorithm(True, maximum_unroll=2, reuse_preview_metadata=True)
        _, _, _, state, _ = fdfo.run(runner, batch)
        fdfo.run(runner, batch, state)
        self.assertEqual(plans, [True] * 4)

    def test_preview_preserves_committed_ids_and_forces_progress(self):
        for fdfo in (False, True):
            batch = SimpleNamespace(
                input_ids=torch.zeros(8, dtype=torch.long),
                batch_size=2,
                forward_mode=ForwardMode.DLLM_EXTEND,
                mamba_track_indices=torch.tensor([1, 2]),
            )
            trace = []

            def forward(fb, **kwargs):
                self.assertTrue(fb.is_llada3_preview)
                self.assertFalse(fb.llada3_preview_single_split)
                self.assertIsNone(fb.mamba_track_indices)
                trace.append(fb.input_ids.tolist())
                logits = torch.zeros(8, 10)
                if len(trace) == 1:
                    logits[:4, 2] = 10
                    logits[5, 3] = 2
                else:
                    logits[:, 4] = 1
                return SimpleNamespace(
                    logits_output=SimpleNamespace(full_logits=logits),
                    can_run_graph=False,
                )

            runner = SimpleNamespace(forward=forward)
            algo = self._algorithm(fdfo, maximum_unroll=2)
            _, rows, lengths, states, graph = algo.run(runner, batch)
            if fdfo:
                self.assertEqual(lengths, [4, 0])
                self.assertEqual(states, [None, 1])
                self.assertEqual(rows, [[2] * 4, [8, 3, 8, 8]])
                batch.input_ids = torch.tensor(rows).flatten()
                _, rows, lengths, _, graph = algo.run(runner, batch, states)
                self.assertEqual(rows, [[4, 8, 8, 8], [4, 3, 4, 4]])
                self.assertEqual(lengths, [0, 4])
                self.assertEqual(trace[1], [8] * 4 + [8, 3, 8, 8])
            else:
                self.assertEqual(trace[1], [2] * 4 + [8, 3, 8, 8])
                self.assertEqual([list(row) for row in rows], [[2] * 4, [4, 3, 4, 4]])
                self.assertIsNone(lengths)
            self.assertEqual(trace[0], [8] * 8)
            self.assertFalse(graph)
            self.assertFalse(hasattr(batch, "is_llada3_preview"))
            self.assertEqual(batch.mamba_track_indices.tolist(), [1, 2])

    def test_reveal_near_threshold(self):
        algo = self._algorithm(True)
        batch = SimpleNamespace(input_ids=torch.full((4,), 8))
        logits = torch.tensor(
            [
                [8.0, 5.0, 2.125, -2.25],
                [0.0, 10.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        self.assertEqual(algo.step(batch, logits, [0]), [False])
        self.assertEqual(batch.input_ids.tolist(), [0, 1, 8, 8])

    def test_invalid_preview_cannot_commit(self):
        for rounds in (1, 2):
            algo = self._algorithm(True, maximum_unroll=rounds)
            batch = SimpleNamespace(input_ids=torch.full((4,), 8))
            with self.assertRaisesRegex(RuntimeError, "one logit row"):
                algo.step(batch, torch.zeros(2, 10), [0])
            for value in (torch.nan, torch.inf, -torch.inf):
                with self.subTest(value=value, rounds=rounds):
                    logits = torch.zeros(4, 10)
                    logits[2] = value
                    states = [0]
                    with self.assertRaisesRegex(RuntimeError, "invalid logits"):
                        algo.step(batch, logits, states)
                    self.assertEqual(states, [0])
                    self.assertEqual(batch.input_ids.tolist(), [8] * 4)

    def test_mixed_greedy_and_sampled(self):
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        info = SamplingBatchInfo(
            vocab_size=10,
            device="cpu",
            temperatures=torch.tensor([[0.0], [2.0]]),
            top_ks=torch.tensor([1, 2]),
            top_ps=torch.tensor([1.0, 0.9]),
            facts=SamplingFacts.from_top_ks(1, 2, need_top_p=True, need_min_p=False),
        )
        batch = SimpleNamespace(input_ids=torch.full((8,), 8), sampling_info=info)
        logits = torch.full((8, 10), -torch.inf)
        logits[:, 1] = 2
        logits[:, 2] = 1
        with patch("torch.rand", return_value=torch.full((2, 4), 0.8)):
            self.assertEqual(
                self._algorithm(True, maximum_unroll=1).step(batch, logits, [0, 0]),
                [True, True],
            )
        self.assertEqual(batch.input_ids.tolist(), [1] * 4 + [2] * 4)

    def test_sampled_preview_chunk_boundary_preserves_draws_and_tp_confidence(self):
        from sglang.srt.dllm.algorithm import llada3_low_confidence as bd
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        info = SamplingBatchInfo(
            vocab_size=10,
            device="cpu",
            temperatures=torch.tensor([[0.0], [2.0], [0.5]]),
            top_ks=torch.tensor([1, 2, 4]),
            top_ps=torch.tensor([1.0, 0.9, 0.8]),
            facts=SamplingFacts.from_top_ks(1, 4, need_top_p=True, need_min_p=False),
        )
        logits = torch.arange(120).float().view(3, 4, 10) % 7
        original = logits.clone()
        with patch(
            "sglang.srt.distributed.model_parallel_is_initialized", return_value=False
        ):
            torch.manual_seed(23)
            ref = bd._sample_preview(logits, info)
            state = torch.get_rng_state()
            torch.manual_seed(23)
            with patch.object(bd, "_PREVIEW_ELEMENTS", 80):
                actual = bd._sample_preview(logits, info)
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            for a, b in zip(actual, ref):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

        with (
            patch.object(bd, "_PREVIEW_ELEMENTS", 40),
            patch(
                "sglang.srt.distributed.model_parallel_is_initialized",
                return_value=True,
            ),
            patch("sglang.srt.distributed.get_tp_group") as group,
        ):
            group.return_value.broadcast.side_effect = lambda ids, src: ids.fill_(3)
            ids, confidence, valid = bd._sample_preview(logits, info)
        self.assertTrue((ids == 3).all() and valid.all())
        torch.testing.assert_close(confidence, original.softmax(-1)[..., 3].flatten())
        self.assertTrue(torch.equal(original, logits))

    def test_invalid_ema_batch_does_not_advance_any_row(self):
        config = DllmConfig(
            "LLaDA3LowConfidence", dict(ema_prefix=True), 32, 8, 2, True, True
        )
        algo = get_algorithm_cls(config.algorithm)(config)
        batch = SimpleNamespace(input_ids=torch.full((64,), 8), batch_size=2)
        states = algo.init_step_state(batch)
        logits = torch.zeros(64, 10)
        logits[:, 1] = 12
        logits[-1] = -torch.inf
        with self.assertRaisesRegex(RuntimeError, "invalid logits"):
            algo.step(batch, logits, states)
        self.assertEqual([s.version for s in states], [-1, -1])
        self.assertEqual(batch.input_ids.tolist(), [8] * 64)

    def test_ema_frontier_and_reorder(self):
        config = DllmConfig(
            "LLaDA3LowConfidence", dict(ema_prefix=True), 32, 8, 2, True, True
        )
        algo = get_algorithm_cls(config.algorithm)(config)
        batch = SimpleNamespace(input_ids=torch.full((64,), 8), batch_size=2)
        states = algo.init_step_state(batch)
        logits = torch.zeros(64, 10)
        logits[:2, 1] = 12
        logits[32, 2] = 12
        self.assertEqual(algo.step(batch, logits, states), [False, False])
        self.assertEqual([s.expected_frontier for s in states], [2, 1])
        batch.input_ids = batch.input_ids.view(2, 32).flip(0).flatten()
        states.reverse()
        algo.prepare_inputs(None, batch, states)
        logits.zero_()
        logits[:, 3] = 12
        self.assertEqual(algo.step(batch, logits, states), [True, True])
        self.assertEqual(batch.input_ids.tolist(), [2] + [3] * 31 + [1, 1] + [3] * 30)

    def test_invalid_prior_cannot_commit(self):
        algo = self._algorithm(True, position_selection="soldiff-prior-top1")
        batch = SimpleNamespace(input_ids=torch.full((4,), 8))
        logits = torch.zeros(4, 10)
        with self.assertRaisesRegex(ValueError, "one prior score"):
            algo.step(batch, logits, [0], prior=torch.zeros(3))
        with self.assertRaisesRegex(RuntimeError, "Invalid SolDiff"):
            algo.step(batch, logits, [0], prior=torch.full((4,), torch.nan))
        self.assertEqual(batch.input_ids.tolist(), [8] * 4)

    def test_soldiff_prior(self):
        for mode in ("top1", "ema", "prefix"):
            algo = self._algorithm(True, position_selection="soldiff-prior-" + mode)
            batch = SimpleNamespace(input_ids=torch.full((4,), 8), batch_size=1)
            state = [0]
            logits = torch.zeros(4, 10)
            logits[:, 1] = 1
            prior = torch.tensor([1.0, 2.0, 4.0, 3.0])
            out = SimpleNamespace(full_logits=logits, hidden_states=prior)
            runner = SimpleNamespace(model=SimpleNamespace(p_head=lambda x: x))
            self.assertEqual(algo._step_from_output(runner, batch, out, state), [False])
            self.assertEqual(batch.input_ids.tolist(), [8, 8, 1, 8])
            algo.prepare_inputs(None, batch, state)
            self.assertEqual(algo._step_from_output(runner, batch, out, state), [False])
            self.assertEqual(batch.input_ids.tolist(), [8, 8, 1, 1])
