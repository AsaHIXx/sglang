# SPDX-License-Identifier: Apache-2.0
"""LLaDA3 self-speculation on the synchronous Spec V2 block scheduler.

The pending token was already emitted. It is the first input of both passes,
but the first output is a draft token or its replacement. Only the causal
verify pass may advance the prefix state.
"""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from copy import copy

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.layers import sampler
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_exec, get_memory, get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.llada3_draft_overlap import EarlyDraft, PreparedDraft
from sglang.srt.speculative.llada3_sampling import (
    SeededDraws,
    filtered,
    short_draft_distribution,
    supports_compact_draft,
    verify_proposal,
)
from sglang.srt.speculative.llada3_verify_policy import (
    LLaDA3VerifyPolicy,
    raw_confidence,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_utils import block_accept_tokens
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify
from sglang.srt.utils.device import get_available_gpu_memory


def _batch_config():
    return get_spec().override(
        speculative_num_draft_tokens=8,
        llada3_adaptive_verify=False,
        llada3_overlap_draft=False,
    )


def _needs_b8(batch, *, correction, overlap):
    """Decide from logical rows on every rank, never from a padded bucket."""
    if batch.batch_size() != 1:
        return True
    facts = batch.sampling_info.facts
    if facts.all_greedy:
        return False
    if correction:
        return not overlap or facts.max_top_k != 20
    # B16 is only calibrated for compact sampling. Wider distributions
    # keep the B8 model pass and use the untruncated sampler outside the graph.
    return not supports_compact_draft(facts)


class LLaDA3Worker(BaseSpecWorker):
    def __init__(self, server_args, gpu_id, nccl_port, target_worker, *, _parent=None):
        super().__init__()
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = target_worker.device
        spec = get_spec()
        self.block_size = spec.speculative_num_draft_tokens
        self.use_graphs = False
        self.dynamic_batch = getattr(spec, "llada3_batch_decode", False)
        self.native_single = (
            self.dynamic_batch
            and self.block_size == 16
            and spec.llada3_correction_head is None
        )
        self.preview_width = self.block_size
        self.policy = (
            LLaDA3VerifyPolicy(native=self.native_single)
            if spec.llada3_adaptive_verify
            else None
        )
        self.verify_width = self.block_size
        self.short_backends = {}
        self.short_graphs = {}
        self.batched = self.batch_backend = self.batch_graph = None
        self.correction_head = None
        if _parent is not None:
            self.correction_head = _parent.correction_head
        elif spec.llada3_correction_head is not None:
            self.correction_head = self._load_head(server_args)
        self.seeded_draws = SeededDraws(self.device, self.block_size)
        self.sampling_tail = None
        self.overlap_draft = self._batch_commit = False
        if (
            (
                self.correction_head is not None
                or self.block_size == 8
                or self.native_single
            )
            and self.block_size in (8, 16)
            and check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        ):
            from sglang.srt.speculative.llada3_cuda_graph_runner import (
                LLaDA3SamplingTail,
            )

            static_slots = (
                not get_memory().enable_unified_memory
                and not get_memory().enable_hierarchical_cache
                and not get_exec().features.enable_memory_saver
            )
            self.overlap_draft = static_slots and spec.llada3_overlap_draft
            self._batch_commit = static_slots and self.block_size == 8
            self.sampling_tail = LLaDA3SamplingTail(
                self.correction_head,
                self._embed,
                self.device,
                self.policy is not None,
                block_size=self.block_size,
                pack_output=self.overlap_draft
                and self.policy is not None
                and not self.native_single,
                air_tvce=self.policy is not None and self.policy.air_tvce is not None,
            )
            if self.sampling_tail.inline_verify:
                self.model_runner.capture_head_hooks.append(
                    self.sampling_tail.capture_verify_inputs
                )
            self.model_runner.capture_tail_hooks.append(self.sampling_tail)
        self._retiring = self._early_draft = None
        self._host_ready = None
        if self.overlap_draft and self.policy is not None and not self.native_single:
            # Only the synchronous B16 sampling tail can consume an early
            # draft. The output and confidence copies never overlap each other.
            self._host_ready = torch.cuda.Event()
            self._confidence_cpu = torch.empty(
                self.sampling_tail.confidence.shape,
                dtype=torch.float32,
                pin_memory=True,
            )
            self._output_cpu = torch.empty(
                1 + self.block_size, dtype=torch.long, pin_memory=True
            )
        self.mask_id = self.model_runner.model_config.hf_config.mask_token_id
        self.offsets = torch.arange(self.block_size, device=self.device)

        if _parent is None and self.dynamic_batch:
            # One model and scheduler own all committed state. Only scratch,
            # sampling buffers and attention metadata belong to each width.
            with _batch_config():
                self.batched = LLaDA3Worker(
                    server_args, gpu_id, nccl_port, target_worker, _parent=self
                )

    def refresh_weight_copies(self):
        # A paused request can resume after an unversioned in-place update.
        # Its previous proposal was derived from the old target weights.
        self._retiring = self._early_draft = None
        if self.sampling_tail is not None:
            self.sampling_tail.commit_graphs.clear()

        if self.batched is not None:
            self.batched.refresh_weight_copies()

    def init_attention_backends(self):
        if self.policy is None and self.batched is None:
            return
        # Each width owns FA3 page-table and KDA query metadata. All three
        # operate on the same scheduler reservation and state pool.
        runner = self.model_runner
        workspace = runner.init_new_workspace
        try:
            if self.batched is not None:
                with _batch_config():
                    self.batch_backend = runner._get_attention_backend(
                        init_new_workspace=True
                    )
            for width in (4, 8) if self.policy is not None else ():
                with get_spec().override(speculative_num_draft_tokens=width):
                    self.short_backends[width] = runner._get_attention_backend(
                        init_new_workspace=True
                    )
        finally:
            runner.init_new_workspace = workspace

    @property
    def spec_v2_attn_backends(self):
        backends = (self.model_runner.attn_backend, *self.short_backends.values())
        return (
            backends if self.batch_backend is None else (*backends, self.batch_backend)
        )

    def init_cuda_graphs(self):
        from sglang.srt.speculative.llada3_cuda_graph_runner import (
            LLaDA3DecodeCudaGraphRunner,
        )

        runner = self.model_runner
        self.use_graphs = isinstance(
            runner.decode_cuda_graph_runner, LLaDA3DecodeCudaGraphRunner
        )
        self.short_graphs.clear()
        self.release_auxiliary_cuda_graphs()
        self._additional_graph_memory_usage.clear()
        self._additional_graph_time_usage.clear()
        self.batch_graph = None
        if self.batched is not None:
            self.batched.use_graphs = self.use_graphs
        if not self.use_graphs or (not self.short_backends and self.batched is None):
            return

        # The target runner accounts for the full-width graphs separately.
        before = get_available_gpu_memory(self.device, runner.gpu_id)
        start = time.perf_counter()
        if self.batched is not None:
            with _batch_config():
                self.batch_graph = LLaDA3DecodeCudaGraphRunner(
                    runner,
                    attn_backend=self.batch_backend,
                    speculative_num_draft_tokens=8,
                )
        for width, backend in self.short_backends.items():
            with get_spec().override(speculative_num_draft_tokens=width):
                self.short_graphs[width] = LLaDA3DecodeCudaGraphRunner(
                    runner,
                    attn_backend=backend,
                    speculative_num_draft_tokens=width,
                    verify_only=True,
                )
        tail = runner.decode_cuda_graph_runner.sampling_tail
        if tail is not None:
            tail.capture_suffixes()
        after = get_available_gpu_memory(self.device, runner.gpu_id)
        self._additional_graph_memory_usage["target_verify"] = before - after
        self._additional_graph_time_usage["target_verify"] = time.perf_counter() - start

    def release_auxiliary_cuda_graphs(self):
        """Drop the standalone correction graphs on shutdown and recapture."""
        self._retiring = self._early_draft = None
        if self.sampling_tail is not None:
            self.sampling_tail.suffix_graphs.clear()
            self.sampling_tail.commit_graphs.clear()
            self.sampling_tail.commit_snapshots.clear()

        if self.batched is not None:
            self.batched.release_auxiliary_cuda_graphs()

    def cuda_graph_runners(self):
        runners = list(self.short_graphs.values())
        if self.batch_graph is not None:
            runners.append(self.batch_graph)
        return runners

    @contextmanager
    def _short_verify(self, width):
        # The synchronous scheduler has only one forward in flight. Restore
        # the full-width runner even if verification or state commit fails.
        runner = self.model_runner
        backend, graph = runner.attn_backend, runner.decode_cuda_graph_runner
        with get_spec().override(speculative_num_draft_tokens=width):
            try:
                runner.attn_backend = self.short_backends[width]
                runner.decode_cuda_graph_runner = self.short_graphs.get(width, graph)
                yield
            finally:
                runner.attn_backend, runner.decode_cuda_graph_runner = backend, graph

    @torch.no_grad()
    def on_verify_complete_cpu(self, num_correct_drafts_per_req, batch_size=0):
        if self.policy is not None and self.policy.end is not None:
            self.policy.commit(num_correct_drafts_per_req[0] + 1)
        if batch_size == 1:
            self.launch_early_draft()
        else:
            self._retiring = None

    @property
    def has_prepared_draft(self) -> bool:
        return self._retiring is not None and self._retiring[2] is not None

    @torch.no_grad()
    def launch_early_draft(self) -> None:
        """Consume a pending launch at most once, even if the request stops."""
        retiring, self._retiring = self._retiring, None
        if retiring is not None:
            self._early_draft = EarlyDraft.launch(self, *retiring)

    def _load_head(self, server_args):
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.speculative.llada3_correction import load_head
        from sglang.srt.speculative.llada3_head_config import (
            resolve_head,
            validate_tables,
        )

        cfg = resolved_view(server_args)
        head = resolve_head(
            cfg.model_path,
            cfg.llada3_correction_head,
            self.model_runner.model_config.hf_config,
            cfg.tp_size,
            cfg.max_running_requests,
        )
        validate_tables(cfg.model_path, head)
        if self.policy is not None and check_cuda_graph_backend(
            Phase.DECODE, Backend.FULL
        ):
            # The policy only governs the single row runner, even for a
            # server configured with multiple slots.
            self.policy.configure_head(
                head,
                tp_size=cfg.tp_size,
                block_size=self.block_size,
                sharded_vocab=get_spec().llada3_sharded_vocab,
            )
        return load_head(
            head.model,
            head.path,
            sha256=head.sha256,
            device=self.device,
            learned_power=head.learned_power,
        )

    def _embed(self, ids):
        # VocabParallelEmbedding reduces only the selected rows across TP.
        embedding = self.model_runner.model.get_input_embeddings()
        return embedding(ids.flatten()).view(*ids.shape, -1)

    def _request_seed(self, batch):
        # Multi-slot configurations can switch to B8 and do not admit seeds.
        if (
            self.correction_head is not None
            and self.block_size == 16
            and self.batched is None
        ):
            return batch.reqs[0].sampling_params.sampling_seed
        return None

    def _preview(
        self, batch, window, positions, *, early=False, generator=None, prepared=None
    ):
        bs, width = batch.batch_size(), self.block_size
        if prepared is not None:
            tokens, draws = prepared.tokens, prepared.draws
        else:
            tokens = torch.full(
                (bs, width), self.mask_id, dtype=torch.int64, device=self.device
            )
            tokens[:, 0].copy_(batch.spec_info.bonus_tokens)
        prefix = batch.seq_lens
        host = batch.seq_lens_cpu
        self.verify_width = width
        greedy = batch.sampling_info.facts.all_greedy
        correct = self.correction_head is not None and not greedy
        capture = CaptureHiddenMode.FULL if correct else CaptureHiddenMode.NULL
        tail = None
        if self.use_graphs and not greedy:
            if correct:
                tail = self.model_runner.decode_cuda_graph_runner.sampling_tail
            elif width == 8 or self.native_single:
                if supports_compact_draft(batch.sampling_info.facts):
                    tail = self.model_runner.decode_cuda_graph_runner.sampling_tail
        if not greedy:
            # One shared draw buffer for proposal, accept/reject and correction.
            if prepared is None:
                seed = self._request_seed(batch)
                if seed is not None:
                    draws = self.seeded_draws.draw(seed, int(host[0]))
                else:
                    draws = torch.rand(
                        (bs, 2 * width - 1), device=self.device, generator=generator
                    )
                    get_dp_tp_group().broadcast(draws, src=0)
            if tail is not None and width == 8 and bs > len(tail.uniforms):
                # A larger batch is handled by the eager path.
                tail = None
            if tail is not None and (
                prepared is None or prepared.sampling_capture_id is not tail.capture_id
            ):
                tail.prepare(batch.sampling_info, draws)
        if self.use_graphs:
            self.preview_width = width
            if (
                self.native_single
                and tail is not None
                and self.policy.short_draft
                and self.policy.request_id == batch.reqs[0].rid
                and (early or self.policy.end == int(host[0]))
                and 8 in self.short_graphs
            ):
                # The short native graph records the first seven rows into
                # the B16 proposal. A W8 upper bound prevents a stale read.
                with self._short_verify(8):
                    _, fb = self._target_batch(
                        batch, window, positions[:8], tokens[:, :8], capture
                    )
                    fb.is_llada3_preview = True
                    fb.extend_seq_lens_cpu = [8]
                    if early:
                        fb.max_seq_len_host = int(host[0]) + 8
                    if self.model_runner.decode_cuda_graph_runner.can_run_graph(fb):
                        short = self.model_runner.forward(fb)
                        if short.can_run_graph:
                            self.preview_width = 8
                            tokens[:, 1:8].copy_(tail.candidates[:, :7])
                            if not early:
                                self._choose_verify_width(batch)
                            return tokens, tail.proposal, draws[:, width - 1 :]
            fb = prepared.forward_batch if prepared is not None else None
            if fb is None:
                _, fb = self._target_batch(batch, window, positions, tokens, capture)
                fb.is_llada3_preview = True
                fb.extend_seq_lens_cpu = [width] * bs
                if early:
                    # req.seqlen still excludes the just-verified outputs.
                    fb.max_seq_len_host = int(host[0]) + width
            else:
                # The device prefix was ready at plan time. Publish the
                # exact CPU mirrors only after validating the accept count.
                fb.spec_info.live_seq_lens_cpu = host
                fb.seq_lens_cpu = host + width
                fb.seq_lens_sum = int(host[0]) + width
                fb.max_seq_len_host = fb.seq_lens_sum
            result = self.model_runner.forward(fb)
            if tail is not None and result.can_run_graph:
                tokens[:, 1:].copy_(
                    tail.candidates[:bs] if width == 8 else tail.candidates
                )
                if not early:
                    self._choose_verify_width(batch)
                return tokens, tail.proposal, draws[:, width - 1 :]
            if early:
                return None
            output = result.logits_output
            logits = output.next_token_logits
        else:
            full = prefix + width
            fb = ForwardBatch(
                forward_mode=ForwardMode.DLLM_EXTEND,
                batch_size=bs,
                input_ids=tokens.flatten(),
                req_pool_indices=batch.req_pool_indices,
                seq_lens=full,
                seq_lens_cpu=host + width,
                orig_seq_lens=full,
                seq_lens_sum=int(host.sum()) + bs * width,
                out_cache_loc=None,
                positions=positions,
                extend_num_tokens=bs * width,
                extend_seq_lens=torch.full_like(prefix, width, dtype=torch.int32),
                extend_prefix_lens=prefix,
                extend_start_loc=torch.arange(bs, device=self.device, dtype=torch.int32)
                * width,
                extend_seq_lens_cpu=[width] * bs,
                extend_prefix_lens_cpu=host.tolist(),
                sampling_info=batch.sampling_info,
                spec_algorithm=batch.spec_algorithm,
                capture_hidden_mode=capture,
                is_llada3_preview=True,
            )
            window.bind(fb, self.model_runner.runner_ids)
            output = self.model_runner.forward(fb).logits_output
            logits = output.full_logits
        # Same-position predictions: the pending token is known, so column
        # zero never contributes to Q. The verifier predicts one position ahead.
        logits = logits.view(bs, width, -1)[:, 1:]
        if greedy:
            if self.policy is not None:
                self.policy.reset()
            scores, proposed = logits.max(-1)
            if not scores.isfinite().all():
                raise RuntimeError("LLADA3 preview produced invalid logits")
            tokens[:, 1:] = proposed
            return tokens, None, None
        draft_draws = draws[:, : width - 1]
        if correct:
            if self.policy is not None:
                # Raw proposal confidence is independent of the current draws.
                native = filtered(logits[:, :8], batch.sampling_info)
                confidence = raw_confidence(native.weights[:, :, 0])
            from sglang.srt.speculative.llada3_correction import (
                batched_draft_options,
            )

            options = batched_draft_options(width, self.correction_head.width)
            proposed, proposal = self.correction_head.draft(
                logits,
                output.hidden_states.view(bs, width, -1)[:, 1:],
                tokens[:, 0],
                batch.sampling_info,
                draft_draws,
                self._embed,
                **options,
            )
            if self.policy is not None:
                self.verify_width = self.policy.choose(
                    batch.reqs[0].rid, int(host[0]), *confidence.tolist()
                )
            tokens[:, 1:] = proposed
        else:
            if self.native_single:
                # No compact graph means no calibrated distribution to reuse.
                # Preserve arbitrary top-k and full-vocabulary requests.
                self.policy.reset()
            proposal = (
                short_draft_distribution(logits, batch.sampling_info)
                if width == 8 and supports_compact_draft(batch.sampling_info.facts)
                else filtered(logits, batch.sampling_info)
            )
            tokens[:, 1:] = proposal.sample(draft_draws)
        return tokens, proposal, draws[:, width - 1 :]

    def _choose_verify_width(self, batch, confidence=None):
        if self.policy is not None:
            if confidence is None:
                confidence = self.sampling_tail.confidence
            self.verify_width = self.policy.choose(
                batch.reqs[0].rid,
                int(batch.seq_lens_cpu[0]),
                *confidence.tolist(),
                draft_width=self.preview_width,
            )

    def _target_batch(
        self, batch, window, positions, tokens, capture, *, preplan=False
    ):
        # prepare_for_verify stages target-only metadata. Keep the scheduler's
        # committed lengths and draft relay intact until the result is published.
        verify = copy(batch)
        width = tokens.shape[1]
        cols = slice(0, width) if width < self.block_size else None
        verify.out_cache_loc = (
            window.virtual_write_ids(cols=cols) if cols else window.write_virtual
        )
        if batch.seq_lens_cpu is None:
            verify.seq_lens_cpu = verify.seq_lens_sum = None
        else:
            verify.seq_lens_cpu = batch.seq_lens_cpu + width
            verify.seq_lens_sum = int(verify.seq_lens_cpu.sum())
        info = DFlashVerifyInput(
            draft_token=tokens.flatten(),
            positions=positions,
            draft_token_num=width,
            iteration_cols=cols,
            capture_hidden_mode=capture,
            live_seq_lens_cpu=batch.seq_lens_cpu,
            iteration_ids=window,
        )
        fb, can_replay = info.prepare_for_verify(
            verify, self.target_worker, defer_metadata_init=True
        )
        if preplan and can_replay:
            self.model_runner.decode_cuda_graph_runner.stage_sampled(fb)
        return verify, fb

    def _plan_verify_widths(self, batch, window, positions, tokens):
        # EarlyDraft.take validated this one pending prefix. Prepare the
        # competing widths on the same stream while Preview is in flight.
        # Only the chosen batch will run a forward and commit state.
        plans = {}
        for width in (*self.short_graphs, self.block_size):
            scope = (
                self._short_verify(width) if width < self.block_size else nullcontext()
            )
            with scope:
                graph = self.model_runner.decode_cuda_graph_runner
                if graph.sampling_tail is not self.sampling_tail:
                    continue
                plans[width] = self._target_batch(
                    batch,
                    window,
                    positions[:width],
                    tokens[:, :width],
                    CaptureHiddenMode.NULL,
                    preplan=True,
                )
        self._host_ready.synchronize()
        self._choose_verify_width(batch, self._confidence_cpu)
        # Keep the other widths alive until Verify has been submitted.
        # Releasing their batch and tensor views here stalls the graph launch.
        return plans

    def _verify(self, batch, window, positions, tokens, plan=None, *, proposal=None):
        # No plan survives this iteration.
        verify, fb = plan or self._target_batch(
            batch, window, positions, tokens, CaptureHiddenMode.NULL
        )
        tail = self.sampling_tail
        if proposal is not None and tail is not None and tail.inline_verify:
            graph = self.model_runner.decode_cuda_graph_runner
            if proposal is not tail.proposal:
                if graph is not None and graph.sampling_tail is tail:
                    graph.require_eager_verify(fb)
            elif (
                graph is None
                or graph.sampling_tail is not tail
                or not graph.can_run_graph(fb)
                or (
                    graph.inline_commit
                    and verify.tree_cache.page_size != self.model_runner.page_size
                )
            ):
                if graph is not None:
                    graph.require_eager_verify(fb)
                tail.finish(tokens.shape[1], tokens)
        result = self.target_worker.forward_batch_generation(
            batch=None, forward_batch=fb, is_verify=True
        )
        return verify, result

    def _prefill(self, batch):
        if (
            batch.is_prefill_only
            or not batch.batch_size()
            or batch.sampling_info.facts.all_greedy
        ):
            return self.target_worker.forward_batch_generation(batch)

        seed = self._request_seed(batch)
        if seed is None:
            result = self.target_worker.forward_batch_generation(batch)
            ids = result.next_token_ids
            # Generic sync has already made every rank's IDs identical.
            if ids is None or not ids.numel() or sampler.SYNC_TOKEN_IDS_ACROSS_TP:
                return result
            group = get_dp_tp_group()
        else:
            # Skip the generic sampler. The first token must use the same
            # request filters and position-keyed RNG as the causal verifier.
            result = self.target_worker.forward_batch_generation(batch, is_verify=True)
            output = result.logits_output
            logits = output.next_token_logits
            if getattr(output, "next_token_logits_layout", None) is not None:
                logits = output.materialize_logits()
            group = get_dp_tp_group()
            if group.rank_in_group == 0:
                initial = filtered(logits[:, None], batch.sampling_info)
                draws = self.seeded_draws.draw(
                    seed, int(batch.seq_lens_cpu[0]), prefill=True
                )
                ids = initial.sample(draws).flatten()
                # Broadcast failures too, rather than stranding non-source ranks.
                ids.masked_fill_(~initial.weights[:, 0, 0].isfinite(), -1)
            else:
                ids = logits.new_empty((1,), dtype=torch.long)
            result.next_token_ids = ids

        # A shared draw can pick different IDs across FP32 CDFs. Synchronize
        # before either the scheduler or the next Draft can consume the token.
        if group.world_size > 1:
            group.broadcast(ids, src=0)
        if seed is not None and ids.item() < 0:
            raise RuntimeError("LLADA3 prefill produced invalid logits")
        return result

    @torch.no_grad()
    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
        # A different forward can overwrite the statically captured proposal.
        early, self._early_draft = self._early_draft, None
        self._retiring = None
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if self.policy is not None:
                self.policy.reset()
            result = self._prefill(batch)
            result.new_seq_lens = batch.seq_lens
            bonus = result.next_token_ids
        elif batch.forward_mode.is_idle():
            bonus = torch.empty(0, dtype=torch.int64, device=self.device)
            result = GenerationBatchResult(
                next_token_ids=bonus,
                accept_lens=bonus.int(),
                new_seq_lens=bonus,
                speculative_num_draft_tokens=self.block_size,
            )
        elif self.batched is not None and _needs_b8(
            batch,
            correction=self.correction_head is not None,
            overlap=self.overlap_draft,
        ):
            # A private B16 preview was never committed. Dropping it must
            # neither advance its RNG nor overwrite the shared pending token.
            if self.policy is not None:
                self.policy.reset()
            with self._batched_decode():
                result, bonus = self.batched._decode(batch)
        else:
            result, bonus = self._decode(batch, early)
        if result.next_draft_input is None:
            result.next_draft_input = make_draft_input_v2(
                bonus_tokens=bonus, new_seq_lens=result.new_seq_lens
            )
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result

    @contextmanager
    def _batched_decode(self):
        runner = self.model_runner
        backend, graph = runner.attn_backend, runner.decode_cuda_graph_runner
        with _batch_config():
            try:
                runner.attn_backend = self.batch_backend
                runner.decode_cuda_graph_runner = self.batch_graph
                yield
            finally:
                runner.attn_backend, runner.decode_cuda_graph_runner = backend, graph

    def _plan_window(self, batch):
        bs, width = batch.batch_size(), self.block_size
        prefix = batch.seq_lens
        # The native block scheduler reserved these slots. Preview's temporary
        # MLA writes are overwritten by Verify before any tokens are committed.
        slots = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix,
            end_offset=prefix + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        window = self.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix,
            seq_lens_cpu=batch.seq_lens_cpu,
            write_virtual=slots,
            read_extent=width,
        )
        positions = (prefix[:, None] + self.offsets).flatten()
        return window, positions

    def _decode(self, batch, early=None):
        preview = early.take(batch, self.sampling_tail) if early is not None else None
        preplan = (
            preview is not None
            and self._host_ready is not None
            and bool(self.short_graphs)
        )
        if preplan:
            self._confidence_cpu.copy_(self.sampling_tail.confidence, non_blocking=True)
            self._host_ready.record()
            positions = torch.empty_like(preview[0])
            window = self.model_runner.runner_ids.plan_uniform_extend(
                req_pool_indices=batch.req_pool_indices,
                seq_lens=batch.seq_lens,
                seq_lens_cpu=batch.seq_lens_cpu,
                width=self.block_size,
                positions_out=positions,
            )
            positions = positions.flatten()
        else:
            window, positions = self._plan_window(batch)
        plans = None
        if preview is None:
            preview = self._preview(batch, window, positions)
        elif preplan:
            plans = self._plan_verify_widths(batch, window, positions, preview[0])
        else:
            self._choose_verify_width(batch)
        tokens, proposal, draws = preview
        width = self.verify_width
        if (
            self.sampling_tail is not None
            and proposal is self.sampling_tail.proposal
            and not self.sampling_tail.inline_verify
        ):
            self.sampling_tail.finish(width, tokens)
        preview_graph = (
            self.model_runner.decode_cuda_graph_runner
            if self._host_ready is not None
            else None
        )
        scope = self._short_verify(width) if width < self.block_size else nullcontext()
        with scope:
            return self._verify_and_commit(
                batch,
                window,
                positions,
                tokens,
                proposal,
                draws,
                width,
                plans,
                preview_graph=preview_graph,
            )

    def _stage_preview(self, batch, verify, prepared, graph, width):
        """Stage a BS1 Preview without running it or advancing request state."""
        if (
            prepared is None
            or graph is None
            or graph.sampling_tail is not self.sampling_tail
        ):
            return None
        # A short Verify temporarily changes the active width. Plan against
        # the original B16 graph with the live device prefix and no CPU mirror.
        pending = copy(batch)
        pending.seq_lens = prepared.window.seq_lens
        pending.seq_lens_cpu = None
        with get_spec().override(speculative_num_draft_tokens=self.block_size):
            _, fb = self._target_batch(
                pending,
                prepared.window,
                prepared.positions,
                prepared.tokens,
                CaptureHiddenMode.FULL,
            )
            fb.is_llada3_preview = True
            fb.extend_seq_lens_cpu = [self.block_size]
            fb.max_seq_len_host = int(batch.seq_lens_cpu[0]) + width + self.block_size
            if not graph.can_run_graph(fb):
                return None
            snapshot = None
            if not self.model_runner.decode_cuda_graph_runner.inline_commit:
                snapshot = self.sampling_tail.snapshot_commit_inputs(
                    self.model_runner, verify, width
                )
            graph.stage_preview(fb)
            self.sampling_tail.prepare(batch.sampling_info, prepared.draws)
            prepared.sampling_capture_id = self.sampling_tail.capture_id
            prepared.forward_batch = fb
            return snapshot

    def _verify_and_commit(
        self,
        batch,
        window,
        positions,
        tokens,
        proposal,
        draws,
        width,
        plans=None,
        *,
        preview_graph=None,
    ):
        bs = tokens.shape[0]
        plan = plans.get(width) if plans is not None else None
        if plan is None and width < self.block_size:
            positions = positions.view(bs, -1)[:, :width].flatten()
        verify, result = self._verify(
            batch,
            window,
            positions,
            tokens if width == self.block_size else tokens[:, :width],
            plan,
            proposal=proposal,
        )
        if plans is not None:
            # Release unselected widths while the chosen Verify is in flight.
            plans.clear()
        output = result.logits_output
        logits = output.next_token_logits.view(bs, width, -1)
        overlap = False
        batch_tail = None
        if proposal is None:
            scores, predictions = logits.max(-1)
            if not scores.isfinite().all():
                raise RuntimeError("LLADA3 verify produced invalid logits")
            accepted, bonus = compute_dflash_correct_drafts_and_bonus(
                candidates=tokens, target_predict=predictions
            )
        elif (
            self.sampling_tail is not None
            and proposal is self.sampling_tail.proposal
            and result.can_run_cuda_graph
            and self.model_runner.decode_cuda_graph_runner.sampling_tail
            is self.sampling_tail
        ):
            overlap = self._host_ready is not None and bs == 1
            accepted, bonus = self.sampling_tail.accepted, self.sampling_tail.bonus
            if self.block_size == 8:
                batch_tail = self.sampling_tail
                accepted, bonus = accepted[:bs], bonus[:bs]
            elif overlap:
                # The packed row is complete at graph exit. Its host fence
                # need not wait for the private device copy of the bonus.
                self._output_cpu.copy_(
                    self.sampling_tail.output_rows[0], non_blocking=True
                )
                self._host_ready.record()
            # The next batch can outlive a recapture of the static buffer.
            bonus = bonus.clone()
        else:
            if getattr(output, "next_token_logits_layout", None) is not None:
                logits = output.materialize_logits().view(bs, width, -1)
            accepted, bonus = verify_proposal(
                logits,
                batch.sampling_info,
                proposal,
                tokens[:, 1:],
                draws,
                last_is_pending=width == 4 and self.policy is not None,
            )
        host_lens = prepared = None
        if batch_tail is not None:
            # The synchronous scheduler needs both lengths and token IDs.
            # One transfer owns both and validates every row before commit.
            host = batch_tail.output_rows[:bs].to(device="cpu", copy=True)
            counts = host[:, 0]
            if ((counts < 0) | (counts >= width)).any():
                raise RuntimeError("Invalid LLADA3 sampling distribution")
            emitted = host[:, 1:]
            lengths = accepted.to(torch.int32) + 1
            host_lengths = counts.to(torch.int32) + 1
            host_lens = batch.seq_lens_cpu + host_lengths
        elif overlap:
            # The graph packed the raw count and emitted tokens together.
            # Retain the rejection sentinel for validation, but never let it
            # index the next request-to-token window.
            lengths = accepted.clamp(0, width - 1).to(torch.int32) + 1
        elif proposal is not None:
            # The synchronous scheduler needs the next CPU lengths anyway.
            # Read the single count once for both validation and advancement,
            # before an invalid (-1) count can index the commit buffers.
            if bs == 1:
                count = accepted.item()
                if not 0 <= count < width:
                    raise RuntimeError("Invalid LLADA3 sampling distribution")
                host_lens = batch.seq_lens_cpu + (count + 1)
            elif (accepted < 0).any():
                raise RuntimeError("Invalid LLADA3 sampling distribution")
        if batch_tail is None and not overlap:
            emitted, lengths = block_accept_tokens(tokens, accepted, bonus)
        # Commit pending + accepted. The bonus stays pending for the next
        # iteration. Unused slots stay owned by the scheduler's reservation.
        new_seq_lens = batch.seq_lens + lengths.to(batch.seq_lens.dtype)
        relay = None
        if overlap:
            # We may stage the next inputs while the copy runs, but cannot
            # run Preview until validation. An inline commit masks bad
            # counts on the device before touching either state slot.
            prepared = PreparedDraft.plan(
                self, batch, new_seq_lens, bonus, width, lengths
            )
            if prepared is not None and prepared.generator is not None:
                # All TP ranks reserve the same window. Broadcast the private
                # draws before any graph-specific eligibility or stop checks.
                # Only EarlyDraft.take advances the default generator.
                get_dp_tp_group().broadcast(prepared.draws, src=0)
            snapshot = self._stage_preview(
                batch, verify, prepared, preview_graph, width
            )
            # Queue the relay's dtype conversions on the same stream while
            # Verify runs. Publish it only after validating the packed count.
            relay = make_draft_input_v2(bonus_tokens=bonus, new_seq_lens=new_seq_lens)
            self._host_ready.synchronize()
            count = self._output_cpu[0].item()
            if not 0 <= count < width:
                raise RuntimeError("Invalid LLADA3 sampling distribution")
            host_lens = batch.seq_lens_cpu + (count + 1)
            # Results can outlive the next use of the pinned staging area.
            emitted = self._output_cpu[1:].clone()
            lengths = torch.tensor([count + 1], dtype=torch.int32, device="cpu")
            if not self.model_runner.decode_cuda_graph_runner.inline_commit:
                self.sampling_tail.commit_verified(
                    self.target_worker,
                    verify,
                    self.offsets[:width].view(1, width),
                    snapshot=snapshot,
                )
        elif batch_tail is not None and self._batch_commit:
            batch_tail.commit_verified(
                self.target_worker, verify, batch_tail.commit_rows[:bs]
            )
        else:
            rows = torch.arange(bs * width, dtype=torch.int32, device=self.device).view(
                bs, width
            )
            commit_mamba_states_after_verify(
                self.target_worker, verify, lengths, rows, width
            )
        result = GenerationBatchResult(
            logits_output=output,
            next_token_ids=emitted.flatten(),
            next_draft_input=relay,
            accept_lens=host_lengths if batch_tail is not None else lengths,
            new_seq_lens=new_seq_lens,
            new_seq_lens_cpu=host_lens,
            speculative_num_draft_tokens=self.block_size,
            num_proposed_drafts_per_req=width - 1 if self.dynamic_batch else None,
            can_run_cuda_graph=result.can_run_cuda_graph,
        )
        if (
            self.overlap_draft
            and (not self.native_single or proposal is self.sampling_tail.proposal)
            and result.can_run_cuda_graph
            and not batch.sampling_info.facts.all_greedy
            and self.model_runner.decode_cuda_graph_runner.sampling_tail is not None
        ):
            self._retiring = batch, result, prepared
        return result, bonus
