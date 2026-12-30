"""Check the LLaDA3 block scheduler contract without loading a checkpoint."""

import argparse
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import llada3_worker
from sglang.srt.speculative.llada3_cuda_graph_runner import LLaDA3DecodeCudaGraphRunner
from sglang.srt.speculative.llada3_sampling import SeededDraws, validate_llada3_request
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLLaDA3Serving(CustomTestCase):
    def test_block_algorithm_has_no_draft_model(self):
        algo = SpeculativeAlgorithm.from_string("llada3")
        self.assertTrue(algo.uses_block_verify())
        self.assertFalse(algo.has_draft_model())
        self.assertFalse(algo.is_dflash_family())
        self.assertFalse(algo.supports_ragged_verify())

    def test_llada3_fast(self):
        hf = SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"],
            llada3_config=dict(
                preview_mixer="bidirectional",
                prediction_alignment="same_position",
                block_size=32,
            ),
            num_experts_per_tok=8,
            norm_topk_prob=True,
            moe_router_enable_expert_bias=True,
            score_function="sigmoid",
        )
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        def resolve(tp, slots, *flags, head=True):
            cli = parser.parse_args(
                [
                    "--model-path",
                    "backbone",
                    *(["--llada3-correction-head", "head.pt"] if head else []),
                    *flags,
                ]
            )
            args = ServerArgs.from_cli_args(cli)
            args.device, args.tp_size, args.max_running_requests = "cuda", tp, slots
            if args.llada3_fast:
                speculative_hook.handle_llada3_fast(args)
            parse_cuda_graph_config(args)
            hf.num_experts = 512 if tp in (4, 8) else 128
            with (
                patch.object(
                    speculative_hook,
                    "model_config_of",
                    return_value=SimpleNamespace(hf_config=hf),
                ),
                patch(
                    "sglang.srt.speculative.llada3_head_config.resolve_head",
                    return_value=SimpleNamespace(path="/head.pt", batched=slots > 1),
                ),
            ):
                speculative_hook._handle_llada3(args)
            return args

        fast = ("--llada3-fast", "self-spec")
        for tp, slots in ((1, 1), (2, 1), (4, 1), (2, 8)):
            with self.subTest(tp=tp, slots=slots):
                args = resolve(tp, slots, *fast)
                cfg = speculative_hook.resolving_view(args)
                self.assertEqual(cfg.speculative_algorithm, "LLADA3")
                self.assertEqual(
                    cfg.speculative_num_draft_tokens, 16 if slots == 1 else 8
                )
                self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.FULL)
                self.assertEqual(
                    cfg.cuda_graph_config.prefill.backend, Backend.DISABLED
                )
                self.assertEqual(cfg.llada3_adaptive_verify, slots == 1)
                self.assertEqual(cfg.llada3_overlap_draft, slots == 1)
                self.assertEqual(cfg.llada3_sharded_vocab, tp > 1)
                self.assertEqual(cfg.llada3_draft_expert_capacity, 16)
                self.assertFalse(cfg.llada3_air_fused_moe)
                self.assertIsNone(args.llada3_overlap_draft)

        # One-slot and multi-slot use the same maximum reservation on Air.
        # Explicit W8 or a disabled overlap must keep the fixed-width runner.
        for tp in (4, 8):
            for extra, auto in (
                ((), True),
                (("--no-llada3-overlap-draft",), False),
                (("--speculative-num-draft-tokens", "8"), False),
                (("--cuda-graph-backend-decode", "disabled"), False),
            ):
                with self.subTest(tp=tp, extra=extra):
                    cfg = speculative_hook.resolving_view(
                        resolve(tp, 32, *fast, *extra)
                    )
                    self.assertEqual(cfg.llada3_batch_decode, auto)
                    self.assertEqual(cfg.llada3_overlap_draft, auto)
                    self.assertEqual(cfg.llada3_adaptive_verify, auto)
                    self.assertEqual(
                        cfg.speculative_num_draft_tokens, 16 if auto else 8
                    )
                    self.assertEqual(cfg.llada3_sharded_vocab, "disabled" not in extra)

        hf.hidden_size, hf.moe_intermediate_size, hf.num_attention_heads = 1536, 512, 16
        hf.vocab_size = 157184
        for extra, dual in (
            ((), True),
            (("--no-llada3-adaptive-verify",), False),
            (("--speculative-num-draft-tokens", "8"), False),
        ):
            cfg = speculative_hook.resolving_view(
                resolve(2, 8, *fast, *extra, head=False)
            )
            self.assertEqual(cfg.llada3_batch_decode, dual)
            self.assertEqual(cfg.speculative_num_draft_tokens, 16 if dual else 8)
            self.assertEqual(cfg.llada3_adaptive_verify, dual)
            self.assertEqual(cfg.llada3_overlap_draft, dual)
            self.assertTrue(cfg.speculative_use_rejection_sampling)
            self.assertTrue(cfg.llada3_sharded_vocab)
        cfg = speculative_hook.resolving_view(
            resolve(
                2,
                8,
                *fast,
                "--no-llada3-sharded-vocab",
                "--no-llada3-overlap-draft",
                "--llada3-draft-expert-capacity",
                "0",
                head=False,
            )
        )
        self.assertFalse(cfg.llada3_sharded_vocab)
        self.assertFalse(cfg.llada3_overlap_draft)
        self.assertEqual(cfg.llada3_draft_expert_capacity, 0)
        # The persistent proposal buffers use the registered vocabulary.
        # Other models must keep the original uncalibrated path.
        hf.vocab_size = 159999
        cfg = speculative_hook.resolving_view(resolve(2, 8, *fast, head=False))
        self.assertFalse(cfg.llada3_batch_decode)
        self.assertEqual(cfg.speculative_num_draft_tokens, 16)
        self.assertIsNone(cfg.llada3_draft_expert_capacity)

        moe = "--llada3-air-fused-moe"
        draft = "--llada3-air-fused-draft"
        for flag in (moe, draft):
            cfg = resolve(4, 1, *fast, flag)
            self.assertEqual(cfg.llada3_air_fused_moe, flag == moe)
            self.assertEqual(cfg.llada3_air_fused_draft, flag == draft)
            with self.assertRaisesRegex(ValueError, "requires --llada3-fast"):
                resolve(4, 1, "--speculative-algorithm", "LLADA3", flag)
            with self.assertRaisesRegex(ValueError, "requires --llada3-correction"):
                resolve(4, 1, *fast, flag, head=False)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            resolve(4, 1, *fast, moe, draft)

        options = ConfigArgumentMerger(parser)._convert_config_to_args(
            {"llada3-overlap-draft": False, "llada3-adaptive-verify": True}
        )
        args = resolve(1, 1, *fast, *options)
        self.assertIs(args.llada3_overlap_draft, False)
        self.assertIs(args.llada3_adaptive_verify, True)
        args = resolve(1, 1, *fast, *options, "--llada3-overlap-draft")
        self.assertIs(args.llada3_overlap_draft, True)

        baseline = resolve(1, 1, "--speculative-algorithm", "LLADA3")
        self.assertIs(resolution_result(baseline, "llada3_adaptive_verify"), False)
        self.assertEqual(
            resolution_result(baseline, "cuda_graph_config").decode.backend,
            Backend.DISABLED,
        )
        args = resolve(
            2,
            1,
            *fast,
            "--no-llada3-adaptive-verify",
            "--no-llada3-overlap-draft",
            "--no-llada3-sharded-vocab",
            "--llada3-draft-expert-capacity",
            "0",
        )
        cfg = speculative_hook.resolving_view(args)
        self.assertFalse(cfg.llada3_adaptive_verify)
        self.assertFalse(cfg.llada3_overlap_draft)
        self.assertFalse(cfg.llada3_sharded_vocab)
        self.assertEqual(cfg.llada3_draft_expert_capacity, 0)
        cfg = speculative_hook.resolving_view(
            resolve(2, 1, *fast, "--cuda-graph-backend-decode", "disabled")
        )
        self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.DISABLED)
        self.assertFalse(cfg.llada3_overlap_draft)
        self.assertFalse(cfg.llada3_sharded_vocab)
        with self.assertRaisesRegex(ValueError, "requires native LLADA3"):
            resolve(1, 1, *fast, "--speculative-algorithm", "EAGLE")

    def test_resolve_llada3(self):
        cfg = SimpleNamespace(
            llada3_correction_head=None,
            model_path="backbone",
            load_format="safetensors",
            dtype="bfloat16",
            quantization=None,
            tp_size=1,
            device="cuda",
            dp_size=1,
            pp_size=1,
            ep_size=1,
            attn_cp_size=1,
            dcp_size=1,
            disaggregation_mode="null",
            enable_lora=False,
            dllm_algorithm=None,
            speculative_draft_model_path=None,
            speculative_draft_attention_backend=None,
            speculative_adaptive=False,
            speculative_num_steps=None,
            speculative_eagle_topk=None,
            linear_attn_verify_backend=None,
            enable_linear_replayssm=False,
            enable_linear_replayssm_spec=False,
            enable_deterministic_inference=False,
            attention_backend="fa3",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
            max_running_requests=None,
            speculative_num_draft_tokens=None,
            cuda_graph_config=default_cuda_graph_config(),
        )
        hf = SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"],
            llada3_config=dict(
                preview_mixer="bidirectional",
                prediction_alignment="same_position",
                block_size=32,
            ),
        )
        with (
            patch.object(speculative_hook, "resolving_view", return_value=cfg),
            patch.object(
                speculative_hook,
                "model_config_of",
                return_value=SimpleNamespace(hf_config=hf),
            ),
            patch.object(speculative_hook, "declare_resolution") as declare,
        ):
            speculative_hook._handle_llada3(cfg)
            resolved = declare.call_args.kwargs
            self.assertTrue(resolved["disable_overlap_schedule"])
            self.assertEqual(resolved["speculative_num_draft_tokens"], 16)
            self.assertEqual(
                resolved["cuda_graph_config"].decode.backend, Backend.DISABLED
            )
            for key, value in (
                ("speculative_num_draft_tokens", 64),
                ("enable_linear_replayssm_spec", True),
                ("linear_attn_verify_backend", "flashinfer"),
                ("speculative_draft_model_path", "other"),
                ("dllm_algorithm", "LLaDA3LowConfidence"),
                ("decode_attention_backend", "triton"),
            ):
                with (
                    self.subTest(key=key),
                    patch.object(cfg, key, value),
                    self.assertRaises(ValueError),
                ):
                    speculative_hook._handle_llada3(cfg)
            with patch.object(
                cfg,
                "_cuda_graph_config_locked",
                {(Phase.DECODE, "backend")},
                create=True,
            ):
                speculative_hook._handle_llada3(cfg)
                self.assertEqual(
                    declare.call_args.kwargs["cuda_graph_config"].decode.backend,
                    Backend.FULL,
                )
                self.assertEqual(
                    declare.call_args.kwargs["cuda_graph_config"].prefill.backend,
                    Backend.DISABLED,
                )
            cfg.llada3_correction_head = "head.pt"
            with patch(
                "sglang.srt.speculative.llada3_head_config.resolve_head"
            ) as lookup:
                lookup.return_value = SimpleNamespace(path="/head.pt", batched=False)
                with patch.object(cfg, "llada3_overlap_draft", True, create=True):
                    with self.assertRaisesRegex(ValueError, "backend-decode full"):
                        speculative_hook._handle_llada3(cfg)
                    with patch.object(
                        cfg,
                        "_cuda_graph_config_locked",
                        {(Phase.DECODE, "backend")},
                        create=True,
                    ):
                        speculative_hook._handle_llada3(cfg)
                        with patch.object(
                            cfg, "llada3_sharded_vocab", True, create=True
                        ):
                            with self.assertRaisesRegex(ValueError, "TP2 or TP4"):
                                speculative_hook._handle_llada3(cfg)
                            with patch.object(cfg, "tp_size", 4):
                                speculative_hook._handle_llada3(cfg)
                            lookup.return_value.batched = True
                            with self.assertRaisesRegex(ValueError, "single-request"):
                                speculative_hook._handle_llada3(cfg)
                for slots, expected in ((None, 16), (4, 8)):
                    cfg.max_running_requests = slots
                    lookup.return_value = SimpleNamespace(
                        path="/head.pt", batched=slots is not None
                    )
                    speculative_hook._handle_llada3(cfg)
                    preset = declare.call_args_list[-2].kwargs
                    self.assertEqual(preset["llada3_correction_head"], "/head.pt")
                    self.assertEqual(preset["max_running_requests"], slots or 1)
                    self.assertTrue(preset["speculative_use_rejection_sampling"])
                    self.assertEqual(
                        declare.call_args.kwargs["speculative_num_draft_tokens"],
                        expected,
                    )
                with (
                    patch.object(cfg, "llada3_adaptive_verify", True, create=True),
                    self.assertRaisesRegex(ValueError, "single running"),
                ):
                    speculative_hook._handle_llada3(cfg)
                with (
                    patch.object(cfg, "tp_size", 2),
                    patch.object(cfg, "llada3_sharded_vocab", True, create=True),
                ):
                    with self.assertRaisesRegex(ValueError, "backend-decode full"):
                        speculative_hook._handle_llada3(cfg)
                    with patch.object(
                        cfg,
                        "_cuda_graph_config_locked",
                        {(Phase.DECODE, "backend")},
                        create=True,
                    ):
                        speculative_hook._handle_llada3(cfg)
                        self.assertEqual(
                            declare.call_args.kwargs["speculative_num_draft_tokens"], 8
                        )
                cfg.speculative_num_draft_tokens = 16
                with self.assertRaisesRegex(ValueError, "8-token"):
                    speculative_hook._handle_llada3(cfg)
                cfg.load_format = "dummy"
                with self.assertRaisesRegex(ValueError, "BF16"):
                    speculative_hook._handle_llada3(cfg)
            hf.llada3_config = None
            with self.assertRaisesRegex(ValueError, "Bailing"):
                speculative_hook._handle_llada3(cfg)

    def test_correction_request_contract(self):
        req = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0.7, top_k=20),
            grammar=None,
            custom_logit_processor=None,
            return_logprob=False,
            return_hidden_states_mode=CaptureHiddenMode.NULL,
        )
        with patch("sglang.srt.runtime_context.get_spec") as spec:
            spec.return_value.llada3_batch_decode = False
            spec.return_value.llada3_correction_head = "head.pt"
            spec.return_value.speculative_use_rejection_sampling = True
            for width, allowed, rejected in (
                (16, (1, 20), (2, 19, 21, 32)),
                (8, (1, 2, 20, 32), (33, 10000)),
            ):
                spec.return_value.speculative_num_draft_tokens = width
                for k in allowed:
                    req.sampling_params.top_k = k
                    self.assertIsNone(validate_llada3_request(req))
                for k in rejected:
                    req.sampling_params.top_k = k
                    self.assertIn("top_k", validate_llada3_request(req))
                req.sampling_params.top_k = 20
                with patch.object(req.sampling_params, "sampling_seed", 0):
                    error = validate_llada3_request(req)
                    if width == 16:
                        self.assertIsNone(error)
                    else:
                        self.assertIn("sampling_seed", error)

            spec.return_value.speculative_num_draft_tokens = 16
            spec.return_value.llada3_batch_decode = True
            req.sampling_params.top_k = 32
            self.assertIsNone(validate_llada3_request(req))
            req.sampling_params.sampling_seed = 0
            self.assertIn("sampling_seed", validate_llada3_request(req))

    def test_sampled_requests_require_explicit_opt_in(self):
        req = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0.7, top_k=10),
            grammar=None,
            custom_logit_processor=None,
            return_logprob=False,
            return_hidden_states_mode=CaptureHiddenMode.NULL,
        )
        with patch("sglang.srt.runtime_context.get_spec") as spec:
            spec.return_value.llada3_correction_head = None
            spec.return_value.speculative_use_rejection_sampling = False
            self.assertIn("rejection", validate_llada3_request(req))
            spec.return_value.speculative_use_rejection_sampling = True
            self.assertIsNone(validate_llada3_request(req))
            for key, value in (
                ("sampling_seed", 7),
                ("min_p", 0.1),
                ("regex", "abc"),
                ("logit_bias", {1: 1}),
            ):
                with (
                    self.subTest(key=key),
                    patch.object(req.sampling_params, key, value),
                ):
                    self.assertIsNotNone(validate_llada3_request(req))


class TestLLaDA3Worker(CustomTestCase):
    def setUp(self):
        self.target = Mock(device="cpu")
        self.target.model_runner.decode_cuda_graph_runner.inline_commit = False
        self.target.model_runner.model_config.hf_config.mask_token_id = 9
        with patch.object(
            llada3_worker,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_num_draft_tokens=4,
                llada3_correction_head=None,
                llada3_adaptive_verify=False,
            ),
        ):
            self.worker = llada3_worker.LLaDA3Worker(None, 0, 0, self.target)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            is_extend_in_batch=False,
            is_prefill_only=False,
            batch_size=lambda: 2,
            seq_lens=torch.tensor([5, 9]),
            seq_lens_cpu=torch.tensor([5, 9]),
            req_pool_indices=torch.tensor([7, 1]),
            spec_algorithm=SpeculativeAlgorithm.LLADA3,
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
        )

    def test_live_refill_discards_uncommitted_draft_and_restores_width(self):
        """A refill shares committed state only. A failed B8 pass cannot leave the next singleton in B8."""
        from contextlib import contextmanager

        worker = self.worker
        runner = worker.model_runner
        original = runner.attn_backend, runner.decode_cuda_graph_runner
        worker.correction_head = Mock()
        worker.overlap_draft = True
        worker.policy = Mock()
        worker.batch_backend, worker.batch_graph = object(), object()
        worker.batched = Mock()
        worker._early_draft = early = Mock()
        batch = self.batch
        batch.forward_mode = ForwardMode.DECODE
        batch.sampling_info.facts = SamplingFacts.from_top_ks(
            2, 20, need_top_p=True, need_min_p=False
        )
        spec = SimpleNamespace(
            speculative_num_draft_tokens=16,
            llada3_adaptive_verify=True,
            llada3_overlap_draft=True,
        )

        @contextmanager
        def override(**kwargs):
            with patch.multiple(spec, **kwargs):
                yield

        spec.override = override

        def fail(current):
            self.assertIs(current, batch)
            self.assertIs(runner.attn_backend, worker.batch_backend)
            self.assertIs(runner.decode_cuda_graph_runner, worker.batch_graph)
            self.assertEqual(spec.speculative_num_draft_tokens, 8)
            self.assertFalse(spec.llada3_adaptive_verify)
            raise RuntimeError("B8 interrupted")

        worker.batched._decode.side_effect = fail
        with patch.object(llada3_worker, "get_spec", return_value=spec):
            with self.assertRaisesRegex(RuntimeError, "B8 interrupted"):
                worker.forward_batch_generation(batch)
        early.take.assert_not_called()
        worker.policy.reset.assert_called_once()
        self.assertIsNone(worker._early_draft)
        self.assertEqual(spec.speculative_num_draft_tokens, 16)
        self.assertTrue(spec.llada3_adaptive_verify)
        self.assertEqual(
            (runner.attn_backend, runner.decode_cuda_graph_runner), original
        )
        batch.batch_size = lambda: 1
        for k, overlap, b8 in (
            (20, True, False),
            (32, True, True),
            (20, False, True),
            (1, True, False),
        ):
            batch.sampling_info.facts = SamplingFacts.from_top_ks(
                k, k, need_top_p=True, need_min_p=False
            )
            self.assertEqual(
                llada3_worker._needs_b8(batch, correction=True, overlap=overlap),
                b8,
            )

        for k in (1, 20, 32, 33):
            batch.sampling_info.facts = SamplingFacts.from_top_ks(
                k, k, need_top_p=True, need_min_p=False
            )
            self.assertEqual(
                llada3_worker._needs_b8(batch, correction=False, overlap=True),
                k > 32,
            )

    def test_sampled_prefill_shares_final_ids_before_publishing(self):
        group = Mock(world_size=4, rank_in_group=1)
        source = torch.tensor([3, 5])
        group.broadcast.side_effect = lambda ids, src: ids.copy_(source)
        for size, greedy, prefill_only, sync, empty in (
            (4, False, False, False, False),
            (1, False, False, False, False),
            (4, True, False, False, False),
            (4, False, True, False, False),
            (4, False, False, True, False),
            (4, False, False, False, True),
        ):
            with (
                self.subTest(
                    size=size,
                    greedy=greedy,
                    prefill_only=prefill_only,
                    sync=sync,
                    empty=empty,
                ),
                patch.object(llada3_worker, "get_dp_tp_group", return_value=group),
                patch.object(llada3_worker.sampler, "SYNC_TOKEN_IDS_ACROSS_TP", sync),
            ):
                group.reset_mock()
                group.world_size = size
                self.batch.sampling_info.facts.all_greedy = greedy
                self.batch.is_prefill_only = prefill_only
                ids = (
                    torch.tensor([], dtype=torch.long)
                    if empty
                    else torch.tensor([3, 7])
                )
                self.target.forward_batch_generation.return_value = (
                    GenerationBatchResult(next_token_ids=ids)
                )
                result = self.worker.forward_batch_generation(self.batch)
                if size > 1 and not (greedy or prefill_only or sync or empty):
                    group.broadcast.assert_called_once_with(ids, src=0)
                    torch.testing.assert_close(result.next_token_ids, source)
                else:
                    group.broadcast.assert_not_called()
                self.assertIs(
                    result.next_draft_input.bonus_tokens, result.next_token_ids
                )

    def test_seeded_prefill_and_preview_share_position_keyed_draws(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 16
        worker.seeded_draws = SeededDraws("cpu", 16)
        worker.correction_head = Mock()
        batch.batch_size = lambda: 1
        batch.reqs = [SimpleNamespace(sampling_params=SamplingParams(sampling_seed=0))]
        batch.seq_lens_cpu = batch.seq_lens = torch.tensor([5])
        batch.req_pool_indices = torch.tensor([7])
        batch.sampling_info = SamplingBatchInfo(
            vocab_size=24,
            device="cpu",
            temperatures=torch.tensor([[0.5]]),
            top_ks=torch.tensor([20]),
            top_ps=torch.tensor([0.5]),
            facts=SamplingFacts.from_top_ks(20, 20, need_top_p=True, need_min_p=False),
        )
        # The unfiltered .452 draw would choose token 1. Applying the same
        # temperature and nucleus filter as Verify moves it to token 0.
        logits = torch.full((1, 24), -torch.inf)
        logits[0, :3] = torch.tensor([0.4, 0.35, 0.25]).log() * 0.5
        target = self.target.forward_batch_generation
        group = Mock(world_size=4, rank_in_group=0)
        shared = torch.tensor([-1])

        def broadcast(ids, src):
            self.assertEqual(src, 0)
            if group.rank_in_group == 0:
                shared.copy_(ids)
            else:
                ids.copy_(shared)

        group.broadcast.side_effect = broadcast
        state = torch.random.get_rng_state()
        with (
            patch.object(llada3_worker, "get_dp_tp_group", return_value=group),
            patch.object(llada3_worker.sampler, "SYNC_TOKEN_IDS_ACROSS_TP", True),
        ):
            for rank in (0, 1):
                group.rank_in_group = rank
                local = logits if rank == 0 else torch.full_like(logits, torch.nan)
                target.return_value = GenerationBatchResult(
                    logits_output=SimpleNamespace(next_token_logits=local)
                )
                prefill = worker.forward_batch_generation(batch)
                target.assert_called_with(batch, is_verify=True)
                self.assertEqual(prefill.next_token_ids.tolist(), [0])
                self.assertEqual(prefill.next_draft_input.bonus_tokens.tolist(), [0])
            self.assertEqual(group.broadcast.call_count, 2)
            batch.spec_info = prefill.next_draft_input
            self.target.model_runner.forward.return_value = SimpleNamespace(
                logits_output=SimpleNamespace(
                    full_logits=logits.expand(16, -1), hidden_states=torch.zeros(16, 8)
                )
            )
            worker.correction_head.draft.return_value = (
                torch.zeros(1, 15, dtype=torch.long),
                object(),
            )
            _, _, verify = worker._preview(batch, Mock(), torch.arange(16))
            proposal = worker.correction_head.draft.call_args.args[4]
            self.assertTrue(
                torch.equal(
                    torch.cat([proposal, verify], dim=1), worker.seeded_draws.draw(0, 5)
                )
            )
            self.assertEqual(group.broadcast.call_count, 2)
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            group.rank_in_group = 0
            with self.assertRaisesRegex(RuntimeError, "invalid logits"):
                worker.forward_batch_generation(batch)

    def test_correction_uses_post_norm_mask_rows_and_actual_conditional_q(self):
        batch = self.batch
        batch.spec_info = SimpleNamespace(bonus_tokens=torch.tensor([1, 2]))
        worker = self.worker
        worker.block_size = 8
        worker.correction_head = Mock()
        output = SimpleNamespace(
            full_logits=torch.randn(16, 10), hidden_states=torch.randn(16, 24)
        )
        forward = self.target.model_runner.forward
        forward.return_value = SimpleNamespace(logits_output=output)
        positions = torch.arange(16)
        greedy, q, _ = worker._preview(batch, Mock(), positions)
        worker.correction_head.draft.assert_not_called()
        self.assertIsNone(q)
        self.assertEqual(
            forward.call_args.args[0].capture_hidden_mode, CaptureHiddenMode.NULL
        )
        torch.testing.assert_close(
            greedy[:, 1:], output.full_logits.view(2, 8, -1)[:, 1:].argmax(-1)
        )
        batch.sampling_info.facts.all_greedy = False
        drawn, conditional = torch.full((2, 7), 3), object()
        worker.correction_head.draft.return_value = drawn, conditional
        with patch.object(llada3_worker, "get_dp_tp_group"):
            tokens, q, uniforms = worker._preview(batch, Mock(), positions)
        self.assertEqual(
            forward.call_args.args[0].capture_hidden_mode, CaptureHiddenMode.FULL
        )
        args, options = worker.correction_head.draft.call_args
        torch.testing.assert_close(args[0], output.full_logits.view(2, 8, -1)[:, 1:])
        torch.testing.assert_close(args[1], output.hidden_states.view(2, 8, -1)[:, 1:])
        torch.testing.assert_close(args[2], batch.spec_info.bonus_tokens)
        self.assertIs(args[3], batch.sampling_info)
        self.assertEqual(options["temperature_scale"], 0.75)
        self.assertEqual(options["position_powers"], (1.0,) * 4)
        self.assertIs(q, conditional)
        torch.testing.assert_close(tokens[:, 1:], drawn)
        self.assertEqual(uniforms.shape, (2, 8))

    def test_b8_preview_larger_than_capture_uses_live_eager_proposal(self):
        worker, batch = self.worker, self.batch
        batch.sampling_info.facts.all_greedy = False
        batch.spec_info = SimpleNamespace(bonus_tokens=torch.tensor([1, 2]))
        worker.block_size = 8
        worker.use_graphs = True
        worker.correction_head = Mock()
        proposed, q = torch.full((2, 7), 3), object()
        worker.correction_head.draft.return_value = proposed, q
        tail = Mock(uniforms=torch.zeros(1, 15))
        worker.model_runner.decode_cuda_graph_runner.sampling_tail = tail
        output = SimpleNamespace(
            next_token_logits=torch.randn(16, 10), hidden_states=torch.randn(16, 24)
        )
        worker.model_runner.forward.return_value = SimpleNamespace(
            logits_output=output, can_run_graph=False
        )
        with (
            patch.object(llada3_worker, "get_dp_tp_group"),
            patch.object(worker, "_target_batch", return_value=(None, Mock())),
        ):
            tokens, proposal, draws = worker._preview(batch, Mock(), torch.arange(16))
        tail.prepare.assert_not_called()
        worker.correction_head.draft.assert_called_once()
        self.assertIs(proposal, q)
        torch.testing.assert_close(tokens[:, 1:], proposed)
        self.assertEqual(draws.shape, (2, 8))

    def test_weight_refresh_drops_pending_and_launched_drafts(self):
        self.worker._retiring = (self.batch, Mock())
        self.worker._early_draft = Mock()
        self.worker.refresh_weight_copies()
        self.assertIsNone(self.worker._retiring)
        self.assertIsNone(self.worker._early_draft)

    def test_sampled_host_lengths_and_invalid_commit(self):
        worker, batch = self.worker, self.batch
        batch.seq_lens = torch.tensor([9])
        batch.seq_lens_cpu = batch.seq_lens.clone()
        tokens = torch.tensor([[1, 2, 3, 4]])
        output = SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=torch.zeros(4, 10)),
            can_run_cuda_graph=False,
        )
        with (
            patch.object(worker, "_verify", return_value=(batch, output)),
            patch.object(llada3_worker, "verify_proposal") as sample,
            patch.object(llada3_worker, "commit_mamba_states_after_verify") as commit,
        ):
            for n in (-1, 4, 0, 3):
                sample.return_value = torch.tensor([n]), torch.tensor([7])
                args = (batch, None, torch.arange(4), tokens, object(), None, 4)
                if n not in range(4):
                    with self.assertRaisesRegex(RuntimeError, "Invalid LLADA3"):
                        worker._verify_and_commit(*args)
                    commit.assert_not_called()
                    continue
                result, _ = worker._verify_and_commit(*args)
                self.assertEqual(result.new_seq_lens_cpu.tolist(), [10 + n])
                self.assertTrue(
                    torch.equal(result.new_seq_lens_cpu, result.new_seq_lens)
                )
                self.assertEqual(batch.seq_lens_cpu.tolist(), [9])

    def test_b8_packed_output_validates_only_live_rows_before_commit(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 8
        worker._batch_commit = True
        tail = Mock(
            accepted=torch.tensor([0, 7, -1, -1]),
            bonus=torch.tensor([90, 91, 92, 93]),
            output_rows=torch.tensor(
                [
                    [0, 90, 3, 4, 5, 6, 7, 8, 0],
                    [7, 2, 3, 4, 5, 6, 7, 8, 91],
                    [-1] * 9,
                    [-1] * 9,
                ]
            ),
            commit_rows=torch.arange(32).view(4, 8),
        )
        worker.sampling_tail = (
            worker.model_runner.decode_cuda_graph_runner.sampling_tail
        ) = tail
        output = SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=torch.zeros(16, 10)),
            can_run_cuda_graph=True,
        )
        tokens = torch.arange(1, 9).expand(2, 8)
        args = (batch, None, torch.arange(16), tokens, tail.proposal, None, 8)
        with (
            patch.object(worker, "_verify", return_value=(batch, output)),
            patch.object(llada3_worker, "commit_mamba_states_after_verify") as eager,
        ):
            for bad in (-1, 8):
                tail.output_rows[0, 0] = bad
                with self.assertRaisesRegex(RuntimeError, "Invalid LLADA3"):
                    worker._verify_and_commit(*args)
            tail.commit_verified.assert_not_called()
            tail.output_rows[0, 0] = 0
            result, pending = worker._verify_and_commit(*args)
            tail.commit_verified.assert_called_once()
            torch.testing.assert_close(
                tail.commit_verified.call_args.args[2], tail.commit_rows[:2]
            )
            eager.assert_not_called()
            worker._batch_commit = False
            worker._verify_and_commit(*args)
            eager.assert_called_once()
            self.assertEqual(eager.call_args.args[2].tolist(), [1, 8])
        tail.output_rows.zero_()
        tail.bonus.zero_()
        self.assertEqual(pending.tolist(), [90, 91])
        self.assertEqual(result.new_seq_lens.tolist(), [6, 17])
        self.assertEqual(result.new_seq_lens_cpu.tolist(), [6, 17])
        self.assertEqual(result.accept_lens.tolist(), [1, 8])
        self.assertEqual(result.next_token_ids.view(2, 8)[:, 0].tolist(), [90, 2])
        self.assertEqual(result.next_token_ids[-1].item(), 91)

    def test_inline_suffix_respects_preview_and_verify_graph_misses(self):
        worker = self.worker
        graph = worker.model_runner.decode_cuda_graph_runner
        tail = worker.sampling_tail = graph.sampling_tail = Mock(inline_verify=True)
        graph.inline_commit = True
        verify = Mock()
        verify.tree_cache.page_size = worker.model_runner.page_size = 1
        fb = Mock()
        tokens = torch.arange(8).view(1, 8)

        def run(proposal):
            worker._verify(
                self.batch, None, None, tokens, (verify, fb), proposal=proposal
            )

        graph.can_run_graph.return_value = True
        run(tail.proposal)
        tail.finish.assert_not_called()
        graph.require_eager_verify.assert_not_called()
        run(object())  # Eager Preview already finished the whole proposal.
        graph.require_eager_verify.assert_called_once_with(fb)
        tail.finish.assert_not_called()
        for can_replay, page in ((False, 1), (True, 2)):
            graph.reset_mock()
            graph.can_run_graph.return_value = can_replay
            verify.tree_cache.page_size = page
            run(tail.proposal)
            graph.require_eager_verify.assert_called_once_with(fb)
            tail.finish.assert_called_once_with(8, tokens)
            tail.reset_mock()

    def test_async_count_is_validated_before_state_commit(self):
        worker, batch = self.worker, self.batch
        batch.seq_lens = torch.tensor([31])
        batch.seq_lens_cpu = batch.seq_lens.clone()
        worker._host_ready = Mock()
        worker._output_cpu = torch.empty(1 + worker.block_size, dtype=torch.long)
        packed = torch.tensor([[0, 2, 3, 4, 9]])
        tail = Mock(accepted=packed[:, 0], bonus=torch.tensor([9]), output_rows=packed)
        worker.sampling_tail = tail
        worker.model_runner.decode_cuda_graph_runner.sampling_tail = tail
        result = SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=torch.zeros(4, 10)),
            can_run_cuda_graph=True,
        )
        tokens = torch.tensor([[1, 2, 3, 4]])
        args = batch, None, torch.arange(4), tokens, tail.proposal, None, 4
        with (
            patch.object(worker, "_verify", return_value=(batch, result)) as verify,
            patch.object(llada3_worker, "commit_mamba_states_after_verify") as eager,
            patch.object(llada3_worker.PreparedDraft, "plan") as plan,
            patch.object(llada3_worker, "get_dp_tp_group") as group,
        ):
            for n in (-1, 4):
                tail.accepted.fill_(n)
                with self.assertRaisesRegex(RuntimeError, "Invalid LLADA3"):
                    worker._verify_and_commit(*args)
                tail.commit_verified.assert_not_called()
            tail.accepted.fill_(3)
            # Keep alternate plans alive until the selected Verify is queued.
            plans = {4: (batch, object()), 8: (batch, object())}

            def submit(*args, **kwargs):
                self.assertIs(args[4], plans[4])
                self.assertIn(8, plans)
                return batch, result

            verify.side_effect = submit
            committed, _ = worker._verify_and_commit(*args, plans=plans)
            self.assertFalse(plans)
            group.return_value.broadcast.assert_called_with(
                plan.return_value.draws, src=0
            )
            self.assertEqual(committed.new_seq_lens_cpu.tolist(), [35])
            self.assertEqual(committed.next_token_ids.tolist(), [2, 3, 4, 9])
            self.assertEqual(committed.accept_lens.tolist(), [4])
            self.assertEqual(committed.accept_lens.dtype, torch.int32)
            # Next-round writes must not mutate the published relay.
            tail.bonus.fill_(41)
            self.assertEqual(committed.next_draft_input.bonus_tokens.tolist(), [9])
            self.assertEqual(committed.next_draft_input.new_seq_lens.tolist(), [35])
            worker._output_cpu.zero_()
            self.assertEqual(committed.next_token_ids.tolist(), [2, 3, 4, 9])
            self.assertEqual(worker._host_ready.synchronize.call_count, 3)
            tail.commit_verified.assert_called_once()
            eager.assert_not_called()

    def test_prepared_launch_once_before_width_feedback(self):
        worker = self.worker
        worker.policy = Mock(end=42)
        worker._retiring = (self.batch, Mock(), Mock())
        self.assertTrue(worker.has_prepared_draft)
        with patch.object(llada3_worker.EarlyDraft, "launch") as launch:
            worker.launch_early_draft()
            self.assertFalse(worker.has_prepared_draft)
            worker.policy.commit.assert_not_called()
            worker.on_verify_complete_cpu([3], batch_size=1)
            launch.assert_called_once()
            self.assertIs(worker._early_draft, launch.return_value)
            worker.policy.commit.assert_called_once_with(4)
            # If the full window did not fit, wait for the actual count.
            worker._retiring = (self.batch, Mock(), None)
            self.assertFalse(worker.has_prepared_draft)
            worker.on_verify_complete_cpu([0], batch_size=1)
            self.assertEqual(launch.call_count, 2)

    def test_next_pending_survives_sampling_graph_recapture(self):
        worker = self.worker
        tail = SimpleNamespace(
            accepted=torch.tensor([1, 2]),
            bonus=torch.tensor([7, 8]),
            proposal=object(),
        )
        worker.sampling_tail = tail
        worker.model_runner.decode_cuda_graph_runner.sampling_tail = tail
        graph_result = SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=torch.zeros(8, 10)),
            can_run_cuda_graph=True,
        )
        tokens = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
        with (
            patch.object(worker, "_verify", return_value=(self.batch, graph_result)),
            patch.object(llada3_worker, "commit_mamba_states_after_verify"),
        ):
            result, pending = worker._verify_and_commit(
                self.batch, None, torch.arange(8), tokens, tail.proposal, None, 4
            )
        tail.bonus.zero_()
        tail.accepted.zero_()
        self.assertEqual(pending.tolist(), [7, 8])
        self.assertEqual(result.accept_lens.tolist(), [2, 3])

    def test_short_graph_accounting_on_recapture_and_disable(self):
        worker = self.worker
        runner = worker.model_runner
        tail = worker.sampling_tail = Mock(suffix_graphs={})
        runner.decode_cuda_graph_runner = Mock(
            spec=LLaDA3DecodeCudaGraphRunner, sampling_tail=tail
        )
        worker.short_backends = {4: Mock(), 8: Mock()}
        with (
            patch.object(llada3_worker, "get_spec") as spec,
            patch.object(
                LLaDA3DecodeCudaGraphRunner, "__init__", return_value=None
            ) as capture,
            patch.object(
                llada3_worker,
                "get_available_gpu_memory",
                side_effect=[16, 13, 13, 11],
            ),
            patch.object(llada3_worker, "time") as timer,
        ):
            spec.return_value.override.return_value = nullcontext()
            timer.perf_counter.side_effect = [0, 5, 6, 9]
            for memory, seconds in ((3, 5), (2, 3)):
                worker.init_cuda_graphs()
                self.assertEqual(list(worker.short_graphs), [4, 8])
                self.assertEqual(worker.graph_memory_usage["target_verify"], memory)
                self.assertEqual(worker.graph_time_usage["target_verify"], seconds)
            tail.suffix_graphs[8] = Mock()
            runner.decode_cuda_graph_runner = None
            worker.init_cuda_graphs()
            self.assertFalse(tail.suffix_graphs)
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(tail.capture_suffixes.call_count, 2)
            self.assertFalse(worker.cuda_graph_runners())
            self.assertEqual(worker.graph_memory_usage["target_verify"], 0)
            self.assertEqual(worker.graph_time_usage["target_verify"], 0)

    def test_shutdown_releases_correction_graphs_after_runners(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.model_runner_components import cuda_graph_setup

        worker = self.worker
        worker.sampling_tail = Mock(
            suffix_graphs={8: Mock(), 16: Mock()},
            commit_graphs={4: Mock()},
            commit_snapshots={4: Mock()},
        )
        worker._early_draft = Mock()
        worker._retiring = (self.batch, Mock(), Mock())
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(cuda_graph_runners=lambda: []),
            draft_worker=worker,
        )
        pending = []

        def release(runners):
            pending.append(len(worker.sampling_tail.suffix_graphs))
            return 0

        with patch.object(cuda_graph_setup, "release_graph_runners", release):
            Scheduler.release_all_cuda_graphs(scheduler)
            Scheduler.release_all_cuda_graphs(scheduler)
        self.assertEqual(pending, [2, 0])
        self.assertFalse(worker.sampling_tail.commit_graphs)
        self.assertFalse(worker.sampling_tail.commit_snapshots)
        self.assertIsNone(worker._retiring)
        self.assertFalse(worker.sampling_tail.suffix_graphs)
        self.assertIsNone(worker._early_draft)

    def test_early_verify_plans_only_the_current_prefix(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 16
        worker.sampling_tail = SimpleNamespace(inline_verify=False)
        worker.policy = Mock()
        worker._host_ready = Mock()
        worker._confidence_cpu = torch.tensor([0.9, 0.7])
        worker.short_backends = {4: object(), 8: object()}
        graphs = {w: Mock(sampling_tail=worker.sampling_tail) for w in (4, 8, 16)}
        for graph in graphs.values():
            graph.stage_sampled.side_effect = (
                lambda fb, graph=graph: LLaDA3DecodeCudaGraphRunner.stage_sampled(
                    graph, fb
                )
            )
        worker.short_graphs = {w: graphs[w] for w in (4, 8)}
        worker.model_runner.decode_cuda_graph_runner = graphs[16]
        batch.reqs = [SimpleNamespace(rid="request")]
        batch.seq_lens_cpu = torch.tensor([123])
        window = Mock()
        tokens = torch.arange(16)[None]
        positions = torch.arange(123, 139)

        def prepare(info, verify, target, **kwargs):
            self.assertTrue(kwargs["defer_metadata_init"])
            width = info.draft_token_num
            self.assertIs(target.model_runner.decode_cuda_graph_runner, graphs[width])
            # W8 takes the normal model-runner preparation path.
            return Mock(ids=info.draft_token), width != 8

        with (
            patch.object(llada3_worker, "get_spec") as spec,
            patch.object(
                llada3_worker.DFlashVerifyInput,
                "prepare_for_verify",
                autospec=True,
                side_effect=prepare,
            ),
        ):
            spec.return_value.override.return_value = nullcontext()
            for width in (4, 8, 16, 4):
                worker.policy.choose.return_value = width
                plans = worker._plan_verify_widths(batch, window, positions, tokens)
                verify, fb = plans[worker.verify_width]
                self.assertEqual(verify.seq_lens_cpu.tolist(), [123 + width])
                self.assertEqual(batch.seq_lens_cpu.tolist(), [123])
                self.assertEqual(
                    fb.mark_forward_metadata_ready.call_count, int(width != 8)
                )
                # The GRU suffix finishes after the plans were made.
                tokens[0, width - 1] += 10
                self.assertTrue(torch.equal(fb.ids, tokens[0, :width]))
                self.assertIs(worker.model_runner.decode_cuda_graph_runner, graphs[16])
            self.assertEqual(worker._host_ready.synchronize.call_count, 4)
            self.assertEqual(worker.policy.choose.call_count, 4)
            self.assertEqual(graphs[4].load_batch.call_count, 4)
            self.assertEqual(graphs[16].load_batch.call_count, 4)
            graphs[8].load_batch.assert_not_called()
            self.target.forward_batch_generation.assert_not_called()

            # A recapture can leave a width without the shared sampling tail.
            graphs[4].sampling_tail = None
            plans = worker._plan_verify_widths(batch, window, positions, tokens)
            self.assertNotIn(worker.verify_width, plans)
            self.assertEqual(graphs[4].load_batch.call_count, 4)

    def test_preview_stages_full_graph_with_device_prefix(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 16
        worker.sampling_tail = Mock()
        graph = Mock(sampling_tail=worker.sampling_tail)
        worker.model_runner.decode_cuda_graph_runner = Mock(
            inline_commit=False
        )  # W4 Verify
        batch.seq_lens_cpu = torch.tensor([30])
        batch.seq_lens = batch.seq_lens_cpu.clone()
        verify = Mock()
        prepared = SimpleNamespace(
            window=SimpleNamespace(seq_lens=torch.tensor([32])),
            positions=torch.arange(32, 48),
            tokens=torch.arange(16)[None],
            draws=torch.zeros(1, 31),
            forward_batch=None,
            sampling_capture_id=None,
        )
        calls = []
        fb = Mock()

        def prepare(pending, *args):
            self.assertIsNot(pending, batch)
            self.assertIsNone(pending.seq_lens_cpu)
            self.assertIs(pending.seq_lens, prepared.window.seq_lens)
            return pending, fb

        def load(target):
            self.assertIs(target, fb)
            self.assertTrue(target.is_llada3_preview)
            self.assertEqual(target.extend_seq_lens_cpu, [16])
            self.assertEqual(target.max_seq_len_host, 30 + 4 + 16)
            calls.append("load")

        def save(*args):
            calls.append("save")
            return "saved"

        graph.stage_preview.side_effect = (
            lambda fb: LLaDA3DecodeCudaGraphRunner.stage_preview(graph, fb)
        )
        graph.stage_sampled.side_effect = (
            lambda fb: LLaDA3DecodeCudaGraphRunner.stage_sampled(graph, fb)
        )
        graph.load_batch.side_effect = load
        worker.sampling_tail.snapshot_commit_inputs.side_effect = save
        with (
            patch.object(llada3_worker, "get_spec") as spec,
            patch.object(worker, "_target_batch", side_effect=prepare),
            patch.object(llada3_worker, "get_dp_tp_group") as group,
        ):
            group.return_value.world_size = 1
            spec.return_value.override.return_value = nullcontext()
            graph.can_run_graph.return_value = False
            self.assertIsNone(worker._stage_preview(batch, verify, prepared, graph, 4))
            self.assertIsNone(prepared.forward_batch)
            self.assertEqual(calls, [])
            worker.sampling_tail.prepare.assert_not_called()
            graph.can_run_graph.return_value = True
            snapshot = worker._stage_preview(batch, verify, prepared, graph, 4)
            self.assertEqual(snapshot, "saved")
            self.assertEqual(calls, ["save", "load"])
            self.assertIs(prepared.forward_batch, fb)
            fb.mark_forward_metadata_ready.assert_called_once()
            worker.model_runner.decode_cuda_graph_runner.load_batch.assert_not_called()
            worker.model_runner.forward.assert_not_called()
            self.assertEqual(batch.seq_lens_cpu.tolist(), [30])
            worker.sampling_tail.prepare.assert_called_once_with(
                batch.sampling_info, prepared.draws
            )
            self.assertIs(prepared.sampling_capture_id, worker.sampling_tail.capture_id)
            worker.sampling_tail.prepare.reset_mock()
            group.return_value.world_size = 2
            prepared.sampling_capture_id = None
            worker._stage_preview(batch, verify, prepared, graph, 4)
            worker.sampling_tail.prepare.assert_called_once_with(
                batch.sampling_info, prepared.draws
            )
            self.assertIs(prepared.sampling_capture_id, worker.sampling_tail.capture_id)
            group.return_value.broadcast.assert_not_called()

    def test_staged_preview_replaces_host_upper_bound_after_acceptance(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 16
        worker.use_graphs = True
        worker.correction_head = Mock()
        batch.batch_size = lambda: 1
        batch.seq_lens_cpu = torch.tensor([32])
        batch.seq_lens = batch.seq_lens_cpu.clone()
        batch.sampling_info.facts.all_greedy = False
        fb = SimpleNamespace(spec_info=SimpleNamespace(), max_seq_len_host=50)
        prepared = SimpleNamespace(
            tokens=torch.zeros(1, 16, dtype=torch.long),
            draws=torch.zeros(1, 31),
            forward_batch=fb,
        )
        graph = worker.model_runner.decode_cuda_graph_runner
        prepared.sampling_capture_id = graph.sampling_tail.capture_id
        graph.sampling_tail.candidates = torch.ones(1, 15, dtype=torch.long)
        worker.model_runner.forward.return_value.can_run_graph = True
        with (
            patch.object(llada3_worker, "get_dp_tp_group") as group,
            patch.object(worker, "_target_batch") as rebuild,
        ):
            worker._preview(batch, None, None, prepared=prepared, early=True)
        rebuild.assert_not_called()
        group.return_value.broadcast.assert_not_called()
        worker.model_runner.forward.assert_called_once_with(fb)
        self.assertIs(fb.spec_info.live_seq_lens_cpu, batch.seq_lens_cpu)
        self.assertEqual(fb.seq_lens_cpu.tolist(), [48])
        self.assertEqual(fb.seq_lens_sum, 48)
        self.assertEqual(fb.max_seq_len_host, 48)
        graph.sampling_tail.prepare.assert_not_called()
        graph.sampling_tail.capture_id = object()
        with patch.object(llada3_worker, "get_dp_tp_group"):
            worker._preview(batch, None, None, prepared=prepared, early=True)
        graph.sampling_tail.prepare.assert_called_once_with(
            batch.sampling_info, prepared.draws
        )

    def test_short_verify_keeps_reservation_and_restores_runtime(self):
        worker, batch = self.worker, self.batch
        worker.block_size = 16
        worker.short_backends[4] = Mock()
        worker.short_graphs[4] = Mock()
        runner = worker.model_runner
        old = runner.attn_backend, runner.decode_cuda_graph_runner
        batch.batch_size = lambda: 1
        batch.seq_lens_cpu = torch.tensor([123])
        window = Mock()
        window.virtual_write_ids.return_value = torch.arange(4)
        with (
            patch.object(llada3_worker, "get_spec") as spec,
            patch.object(
                llada3_worker.DFlashVerifyInput,
                "prepare_for_verify",
                autospec=True,
                return_value=(Mock(), False),
            ) as prep,
        ):
            spec.return_value.override.return_value = nullcontext()
            with (
                self.assertRaisesRegex(RuntimeError, "forward failed"),
                worker._short_verify(4),
            ):
                self.assertIs(runner.attn_backend, worker.short_backends[4])
                self.assertIs(runner.decode_cuda_graph_runner, worker.short_graphs[4])
                verify, _ = worker._target_batch(
                    batch,
                    window,
                    torch.arange(123, 127),
                    torch.arange(4)[None],
                    CaptureHiddenMode.NULL,
                )
                self.assertEqual(verify.seq_lens_cpu.tolist(), [127])
                self.assertEqual(batch.seq_lens_cpu.tolist(), [123])
                self.assertEqual(prep.call_args.args[0].draft_token_num, 4)
                self.assertEqual(prep.call_args.args[0].iteration_cols, slice(0, 4))
                self.assertEqual(worker.block_size, 16)
                raise RuntimeError("forward failed")
            self.assertEqual(
                (runner.attn_backend, runner.decode_cuda_graph_runner), old
            )

    def test_pending_token_is_not_emitted_twice_and_state_follows_acceptance(self):
        def logits(ids):
            return torch.nn.functional.one_hot(torch.tensor(ids), 10).float()

        self.target.forward_batch_generation.return_value = GenerationBatchResult(
            next_token_ids=torch.tensor([1, 2])
        )
        prefill = self.worker.forward_batch_generation(self.batch)
        self.batch.forward_mode = ForwardMode.DECODE
        self.batch.spec_info = prefill.next_draft_input
        preview = []

        def run(fb):
            self.assertTrue(fb.is_llada3_preview)
            preview.append(fb.input_ids.clone().tolist())
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    full_logits=logits([8, 3, 4, 5, 8, 4, 5, 6])
                )
            )

        self.target.model_runner.forward.side_effect = run
        # Row zero rejects at the first proposal. Row one accepts all three.
        self.target.forward_batch_generation.return_value = GenerationBatchResult(
            logits_output=SimpleNamespace(
                next_token_logits=logits([7, 4, 5, 6, 4, 5, 6, 8])
            )
        )
        with (
            patch.object(
                llada3_worker,
                "assign_extend_cache_locs_func",
                return_value=torch.arange(8),
            ),
            patch.object(
                llada3_worker.DFlashVerifyInput,
                "prepare_for_verify",
                autospec=True,
                return_value=(Mock(), False),
            ) as verify,
            patch.object(llada3_worker, "commit_mamba_states_after_verify") as commit,
        ):
            result = self.worker.forward_batch_generation(self.batch)
            self.assertEqual(preview[0], [1, 9, 9, 9, 2, 9, 9, 9])
            info = verify.call_args.args[0]
            self.assertEqual(info.draft_token.tolist(), [1, 3, 4, 5, 2, 4, 5, 6])
            self.assertEqual(info.positions.tolist(), [5, 6, 7, 8, 9, 10, 11, 12])
            self.assertEqual(result.accept_lens.tolist(), [1, 4])
            self.assertEqual(result.new_seq_lens.tolist(), [6, 13])
            self.assertEqual(result.next_token_ids[0].item(), 7)
            self.assertEqual(result.next_token_ids[4:].tolist(), [4, 5, 6, 8])
            self.assertEqual(commit.call_args.args[2].tolist(), [1, 4])
            self.assertEqual(
                commit.call_args.args[3].tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]]
            )
            self.assertEqual(self.batch.seq_lens_cpu.tolist(), [5, 9])
            # A row reorder must carry both the new anchor and its prefix.
            relay = result.next_draft_input
            relay.filter_batch(torch.tensor([1, 0]))
            self.batch.spec_info = relay
            self.batch.seq_lens = relay.new_seq_lens
            self.batch.seq_lens_cpu = self.batch.seq_lens.cpu()
            self.batch.req_pool_indices = self.batch.req_pool_indices.flip(0)
            self.worker.forward_batch_generation(self.batch)
            self.assertEqual(preview[1], [8, 9, 9, 9, 7, 9, 9, 9])
            self.assertEqual(
                verify.call_args.args[0].positions.tolist(),
                [13, 14, 15, 16, 6, 7, 8, 9],
            )

    def test_sampled_draft_uses_its_actual_proposal_in_the_residual(self):
        # First candidate is token 3 with Q(3) = .75. P(3) = .25.
        # Rejecting the draw leaves all residual mass on token 7. The other
        # row is greedy in the same batch and accepts the whole chain.
        def certain(ids):
            return torch.nn.functional.one_hot(torch.tensor(ids), 10).float().log()

        self.batch.forward_mode = ForwardMode.DECODE
        self.batch.spec_info = SimpleNamespace(bonus_tokens=torch.tensor([1, 2]))
        self.batch.sampling_info = SamplingBatchInfo(
            vocab_size=10,
            device="cpu",
            temperatures=torch.tensor([[1.0], [0.0]]),
            top_ks=torch.tensor([2, 1]),
            top_ps=torch.ones(2),
            facts=SamplingFacts.from_top_ks(1, 2, need_top_p=False, need_min_p=False),
        )
        q = certain([8, 3, 4, 5, 8, 4, 5, 6])
        p = certain([3, 4, 5, 6, 4, 5, 6, 8])
        q[1, [3, 7]] = torch.tensor([0.75, 0.25]).log()
        p[0, [3, 7]] = torch.tensor([0.25, 0.75]).log()
        self.target.model_runner.forward.return_value = SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=q)
        )
        self.target.forward_batch_generation.return_value = GenerationBatchResult(
            logits_output=SimpleNamespace(next_token_logits=p)
        )
        with (
            patch.object(
                llada3_worker,
                "assign_extend_cache_locs_func",
                return_value=torch.arange(8),
            ),
            patch.object(
                llada3_worker.DFlashVerifyInput,
                "prepare_for_verify",
                autospec=True,
                return_value=(Mock(), False),
            ) as verify,
            patch.object(llada3_worker, "commit_mamba_states_after_verify") as commit,
            patch.object(llada3_worker, "get_dp_tp_group") as group,
            patch.object(
                torch,
                "rand",
                return_value=torch.tensor(
                    [[0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.9], [0.1] * 7]
                ),
            ),
        ):
            result = self.worker.forward_batch_generation(self.batch)
            group.return_value.broadcast.assert_called_once()
            self.assertEqual(
                verify.call_args.args[0].draft_token.tolist(), [1, 3, 4, 5, 2, 4, 5, 6]
            )
            self.assertEqual(commit.call_args.args[2].tolist(), [1, 4])
            self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), [7, 8])
            self.assertEqual(result.next_token_ids[0].item(), 7)
            p[0].fill_(-torch.inf)
            with self.assertRaisesRegex(RuntimeError, "Invalid LLADA3"):
                self.worker.forward_batch_generation(self.batch)
            commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
