# SPDX-License-Identifier: Apache-2.0
"""Capture LLaDA3's two attention directions on native block-verify buffers."""

from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple
from weakref import ref

import torch

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.speculative.llada3_sampling import supports_compact_draft


class _LLaDA3Variants:
    def __init__(
        self,
        sampled: bool,
        verify_only: bool,
        *,
        short_proposals=False,
        short_preview=False,
    ):
        self.short_proposals = short_proposals
        self.sampled = sampled
        if verify_only:
            self.capture_labels = ("llada3_sample_verify",)
            if short_preview:
                self.capture_labels += ("llada3_sample_preview",)
        else:
            self.capture_labels = ("llada3_preview", "llada3_verify")
            if sampled:
                self.capture_labels += (
                    "llada3_sample_preview",
                    "llada3_sample_verify",
                )

    def select(self, batch):
        if (
            self.sampled
            and not batch.sampling_info.facts.all_greedy
            and (
                not self.short_proposals
                or supports_compact_draft(batch.sampling_info.facts)
            )
        ):
            return (
                "llada3_sample_preview"
                if batch.is_llada3_preview
                else "llada3_sample_verify"
            )
        return "llada3_preview" if batch.is_llada3_preview else "llada3_verify"


class _CommitInputs(NamedTuple):
    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    slots: ForwardStateSlots


class LLaDA3SamplingTail:
    """B16 single-request and B8 batched correction on native target graphs.

    Preview and Verify may share a graph memory pool. Only the static buffers
    allocated before capture may carry results from one replay to the next.
    """

    def __init__(
        self,
        head,
        embedding,
        device,
        adaptive,
        *,
        block_size=16,
        pack_output=False,
        air_tvce=False,
    ):
        self.head = head
        self.embedding = embedding
        self.adaptive = adaptive
        self.block_size = block_size
        self.pack_output = block_size == 8 or pack_output
        self.air_tvce = air_tvce
        self.capture_id = object()
        self._allocate(1, device)
        self.continuation = None
        self.suffix_graphs = {}
        self.commit_graphs = {}
        self.commit_snapshots = {}
        if (
            adaptive
            and head is not None
            and torch.device(device).type == "cuda"
            and torch.version.hip is None
            and torch.cuda.get_device_capability(device)[0] >= 8
        ):
            from sglang.kernels.ops.speculative.llada3_correction import (
                CorrectionContinuation,
            )

            self.continuation = CorrectionContinuation(
                device, learned=head.scale_weight is not None, fuse_draw=air_tvce
            )

        # The packed result owns the corrected IDs. Other callers still
        # consume the original token tensor and need the standalone suffix.
        self.inline_verify = air_tvce and pack_output and self.continuation is not None

    def _allocate(self, rows, device):
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )
        from sglang.srt.speculative.llada3_head_config import VOCAB_SIZE
        from sglang.srt.speculative.llada3_sampling import Distribution

        # A batch may mix greedy rows and different Top-K/Top-P requests.
        # Reserve the largest support, then read each row's filters at replay.
        lo, hi = (1, 32) if self.block_size == 8 or self.head is None else (20, 20)
        self.info = SamplingBatchInfo(
            vocab_size=VOCAB_SIZE,
            temperatures=torch.ones((rows, 1), device=device, dtype=torch.float32),
            top_ps=torch.ones(rows, device=device, dtype=torch.float32),
            top_ks=torch.full((rows,), 20, device=device, dtype=torch.int32),
            facts=SamplingFacts.from_top_ks(lo, hi, need_top_p=True, need_min_p=False),
        )
        n = self.block_size - 1
        self.uniforms = torch.zeros(
            (rows, 2 * n + 1), device=device, dtype=torch.float32
        )
        self.candidates = torch.zeros((rows, n), device=device, dtype=torch.long)
        self.confidence = torch.zeros(
            4 if self.air_tvce else 2, device=device, dtype=torch.float32
        )
        weights = torch.zeros((rows, n, 32), device=device, dtype=torch.float32)
        ids = torch.zeros((rows, n, 32), device=device, dtype=torch.long)
        # Retain a view for every possible live batch, including sizes that
        # replay a larger bucket. The eager Verify fallback sees only live Q.
        self._proposals = {
            bs: Distribution(weights[:bs], ids[:bs], VOCAB_SIZE)
            for bs in range(1, rows + 1)
        }
        self.proposal = self._proposals[rows]
        self.accepted = torch.zeros(rows, device=device, dtype=torch.long)
        self.bonus = torch.zeros_like(self.accepted)
        if self.pack_output:
            self.output_rows = torch.empty(
                (rows, self.block_size + 1), device=device, dtype=torch.long
            )
        if self.block_size == 8:
            self.commit_rows = torch.arange(
                rows * 8, device=device, dtype=torch.int32
            ).view(rows, 8)

    def reserve(self, rows):
        if rows > self.uniforms.shape[0]:
            self._allocate(rows, self.uniforms.device)

    def _run_suffix(self, width):
        from sglang.srt.speculative.llada3_correction import POSITION_POWERS

        self.continuation.finish(
            width,
            self.head.gru.weight_hh_l0,
            self.head.proj.weight.bfloat16(),
            self.info,
            self.uniforms[:, :15],
            POSITION_POWERS,
            self.proposal.weights,
            self.proposal.ids,
            self.candidates,
        )

    def capture_verify_inputs(self, runner, batch):
        # Both the causal model and the P/Q test must see the same d5..dN.
        # d4 stays pending on W4. Never advance a suffix in Preview or greedy.
        if (
            getattr(runner, "sampling_tail", self) is not self
            or get_capture_attention_variant() != "llada3_sample_verify"
        ):
            return
        width = runner.captured_req_width
        if width > 4:
            self._run_suffix(width)
            batch.input_ids[5:width].copy_(self.candidates[0, 4 : width - 1])

    @torch.no_grad()
    def capture_suffixes(self):
        """Standalone GRU suffix for variants without packed Verify output."""
        if self.continuation is None or self.inline_verify:
            return
        stream = torch.cuda.Stream(device=self.candidates.device)
        current = torch.cuda.current_stream(self.candidates.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for width in (8, 16):
                self._run_suffix(width)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self._run_suffix(width)
                self.suffix_graphs[width] = graph
        current.wait_stream(stream)

    def finish(self, width, tokens):
        if self.continuation is not None and width > 4:
            if self.inline_verify:
                # Eager Verify after a captured Preview (e.g. graph miss).
                self._run_suffix(width)
            else:
                self.suffix_graphs[width].replay()
            tokens[:, 5:width].copy_(self.candidates[:, 4 : width - 1])

    def snapshot_commit_inputs(self, model, verify, width) -> _CommitInputs:
        """Preserve the verified row before Preview refills shared graph inputs.

        Copy the prefix and resolved state slots on the Verify stream. The
        checkpoint crossing must use the old prefix, even for a W16 Verify
        whose attention backend is also the next Preview's backend.
        """
        buffers = model.decode_cuda_graph_runner.buffers
        slots = model.attn_backend.forward_state_slots(1, verify.mamba_track_indices)
        sources = (buffers.seq_lens[:1], buffers.req_pool_indices[:1], *slots)
        layout = tuple(
            None if x is None else (x.dtype, x.device, x.shape) for x in sources
        )
        previous, snapshot = self.commit_snapshots.get(width, (None, None))
        if layout != previous:
            self.commit_graphs.pop(width, None)
            lens, reqs, *saved_slots = (
                None if x is None else torch.empty_like(x) for x in sources
            )
            snapshot = _CommitInputs(lens, reqs, ForwardStateSlots(*saved_slots))
            self.commit_snapshots[width] = layout, snapshot
        snapshot.seq_lens.copy_(sources[0])
        snapshot.req_pool_indices.copy_(sources[1])
        for dst, src in zip(snapshot.slots, slots):
            if dst is not None:
                dst.copy_(src)
        return snapshot

    def commit_verified(
        self, target_worker, verify, rows, *, snapshot: _CommitInputs | None = None
    ):
        """Advance only the checked prefix, on the stream of its Verify.

        During capture a Verify has no real request's checkpoint slots. Warm
        up once on a live, validated row, then capture just the state update.
        If we staged the next Preview, use the snapshot taken before it
        overwrote the replay buffers. Otherwise the live inputs are intact.
        """
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        model = target_worker.model_runner
        bs, width = rows.shape
        if snapshot is None:
            buffers = model.decode_cuda_graph_runner.buffers
            slots = model.attn_backend.forward_state_slots(
                bs, verify.mamba_track_indices
            )
        else:
            buffers, slots = snapshot, snapshot.slots
        # B8 can replay a padded bucket. Commit only the live prefix of
        # the original Verify slots, never the padding rows.
        key = width if bs == 1 else (width, bs)
        # Values may change on every replay. Changing
        # any storage or tracking mode requires another warm-up and capture.
        signature = (
            self.capture_id,
            rows.data_ptr(),
            verify.tree_cache.page_size,
            buffers.seq_lens.data_ptr(),
            buffers.req_pool_indices.data_ptr(),
            *(None if v is None else v.data_ptr() for v in slots),
        )
        previous, graph = self.commit_graphs.get(key, (None, None))
        if signature == previous and graph is not None:
            graph.replay()
            return

        # Only stable views may survive this invocation. In particular, never
        # capture a tensor owned by the current ScheduleBatch.
        view = SimpleNamespace(
            forward_mode=verify.forward_mode,
            seq_lens=buffers.seq_lens[:bs],
            req_pool_indices=buffers.req_pool_indices[:bs],
            mamba_track_indices=slots.track,
            tree_cache=verify.tree_cache,
        )

        def commit():
            lengths = self.accepted[:bs].to(torch.int32) + 1
            commit_mamba_states_after_verify(
                target_worker, view, lengths, rows, width, state_slots=slots
            )

        if signature != previous:
            commit()
            self.commit_graphs[key] = signature, None
            return

        # Record only on a non-default stream. torch.cuda.graph() would
        # synchronize the device and empty the allocator during serving.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(torch.cuda.Stream(device=self.accepted.device)):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                commit()
            finally:
                graph.capture_end()
        graph.replay()
        self.commit_graphs[key] = signature, graph

    def prepare(self, info, draws):
        if self.block_size == 8:
            bs = len(draws)
            self.proposal = self._proposals[bs]
            self.uniforms[:bs].copy_(draws)
            self.info.temperatures[:bs].copy_(info.temperatures.view(bs, 1))
            self.info.top_ps[:bs].copy_(info.top_ps.view(bs))
            self.info.top_ks[:bs].copy_(info.top_ks.view(bs))
        else:
            self.uniforms.copy_(draws)
            self.info.temperatures.copy_(info.temperatures.view(1, 1))
            self.info.top_ps.copy_(info.top_ps.view(1))
            if self.head is None:
                self.info.top_ks.copy_(info.top_ks.view(1))

    def __call__(self, runner, out, batch, num_tokens):
        # Hooked into model_runner.capture_tail_hooks. This runs at capture
        # time, including warmups. Greedy graphs do not touch sampler state.
        from sglang.srt.speculative.llada3_correction import batched_draft_options
        from sglang.srt.speculative.llada3_head_config import WIDTHS
        from sglang.srt.speculative.llada3_sampling import (
            Distribution,
            filtered,
            preview_distributions,
            short_draft_distribution,
            verify_proposal,
        )
        from sglang.srt.speculative.llada3_verify_policy import raw_confidence

        # All runners register hooks on the same target. In particular a
        # sampled W8 Verify for B16 must not advance the separate B8 tail.
        if getattr(runner, "sampling_tail", self) is not self:
            return
        label = get_capture_attention_variant()
        if label not in ("llada3_sample_preview", "llada3_sample_verify"):
            return
        width = runner.captured_req_width
        bs = num_tokens // width
        if self.block_size == 8:
            if width != 8 or num_tokens % width or not 1 <= bs <= len(self.uniforms):
                raise ValueError("Invalid LLaDA3 B8 sampling bucket")
        elif num_tokens != width:
            raise ValueError("LLaDA3 B16 correction graph requires exactly one row")

        # Capture warmups overwrite the same proposal buffers as replay.
        # The target runner can recapture independently of LLaDA3Worker.
        self.capture_id = object()
        self.commit_graphs.clear()
        # Sampled Preview omits each anchor at the LM head. Accept an
        # unpruned projection too, such as a full-width fallback.
        logits = out.next_token_logits.unflatten(0, (bs, -1))
        if batch.is_llada3_preview and logits.shape[1] == width:
            logits = logits[:, 1:]
        if self.block_size == 8:
            info = replace(
                self.info,
                temperatures=self.info.temperatures[:bs],
                top_ks=self.info.top_ks[:bs],
                top_ps=self.info.top_ps[:bs],
            )
        else:
            info = self.info
        proposal = self._proposals[bs]
        candidates = self.candidates[:bs]
        uniforms = self.uniforms[:bs]
        n = self.block_size - 1
        native = shortlist = None
        options = batched_draft_options(
            self.block_size, self.head.width if self.head is not None else None
        )
        layout = getattr(out, "next_token_logits_layout", None)
        if layout is not None and layout.kind == "vocab":
            preview = batch.is_llada3_preview
            if self.block_size == 8 or self.head is None:
                from sglang.kernels.ops.speculative.llada3_sharded import (
                    batched_sharded_filter,
                )

                weights, ids, shortlist = batched_sharded_filter(
                    logits,
                    info,
                    layout,
                    preview=preview,
                    correction=self.head is not None,
                    temperature_scale=options.get("temperature_scale", 1.0),
                )
            else:
                from sglang.kernels.ops.speculative.llada3_sharded import sharded_filter

                weights, ids, shortlist = sharded_filter(
                    logits[0],
                    info,
                    layout,
                    preview=preview,
                    adaptive=self.adaptive,
                )
            native = Distribution(weights, ids, layout.vocab.vocab_size)

        if batch.is_llada3_preview:
            if self.head is None and self.adaptive:
                from sglang.kernels.ops.speculative.llada3_rejection import (
                    calibrated_draft,
                )

                raw = native if native is not None else filtered(logits, info)
                # Select on the native, unsharpened probabilities only.
                top = raw.weights[:, :8, 0]
                torch.stack((top[:, :4].mean(), top.mean()), out=self.confidence)
                calibrated_draft(
                    raw,
                    uniforms,
                    weights=proposal.weights,
                    ids=proposal.ids,
                    candidates=candidates,
                )
                return
            if self.adaptive:
                if native is not None:
                    raw = native
                elif (
                    self.continuation is not None and self.head.width == WIDTHS["tiny"]
                ):
                    raw, native = preview_distributions(logits[:, :8], self.info)
                else:
                    raw = filtered(logits[:, :8], self.info)
                top1 = raw.weights[:, :, 0]
                if self.air_tvce and shortlist is None:
                    # Keep the captured buffer layout fixed on a full-vocab fallback.
                    self.confidence[:2].copy_(raw_confidence(top1))
                    self.confidence[2:].fill_(-1)
                else:
                    lp = shortlist[1] if self.air_tvce else None
                    raw_confidence(top1, air_lp=lp, out=self.confidence)
            if self.head is None:
                # Native B8 needs only Q and no full hidden-state capture.
                q = (
                    native
                    if native is not None
                    else short_draft_distribution(logits, info)
                )
                proposed = q.sample(uniforms[:, :n])
            else:
                proposed, q = self.head.draft(
                    logits,
                    out.hidden_states.view(bs, width, -1)[:, 1:],
                    batch.input_ids.view(bs, width)[:, 0],
                    info,
                    uniforms[:, :n],
                    self.embedding,
                    native=native,
                    shortlist=shortlist,
                    continuation=self.continuation,
                    **options,
                )
            candidates.copy_(proposed)
            proposal.weights.copy_(q.weights)
            proposal.ids.copy_(q.ids)
        else:
            accepted, bonus = verify_proposal(
                logits,
                info,
                proposal,
                candidates,
                uniforms[:, n:],
                last_is_pending=width == 4,
                target=native,
                grouped=self.block_size == 16,
            )
            self.accepted[:bs].copy_(accepted)
            self.bonus[:bs].copy_(bonus)
            if self.pack_output:
                # Keep invalid counts for host validation, but never let
                # them index a scatter or a checkpoint.
                output = self.output_rows[:bs]
                output[:, 0].copy_(accepted)
                output[:, 1:-1].copy_(candidates)
                output[:, -1].zero_()
                output.scatter_(
                    1, (accepted.clamp(0, width - 1) + 1)[:, None], bonus[:, None]
                )

                if self.inline_verify and runner.inline_commit:
                    runner.commit_sampled_prefix(batch, accepted)


def _preview_variant():
    return get_capture_attention_variant() in (
        "llada3_preview",
        "llada3_sample_preview",
    )


class LLaDA3DecodeCudaGraphRunner(DecodeCudaGraphRunner):
    """Both passes write the same reserved KV slots and use prefix lengths.

    The preview variant reads the committed KDA prefix without advancing it.
    The causal variant populates per-step scratch for the acceptance commit.
    """

    def __init__(self, model_runner, *, verify_only=False, **kwargs):
        self.verify_only = verify_only
        spec = get_spec()
        if spec.llada3_batch_decode and (
            verify_only or spec.speculative_num_draft_tokens == 16
        ):
            # Only B8 handles multiple rows. Limit the B16 runner and both
            # of its short Verify variants before allocating graph buffers.
            from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase

            graph = get_exec().graph
            single = with_phase(graph.cuda_graph_config, Phase.DECODE, bs=[1], max_bs=1)
            with graph.override(cuda_graph_config=single):
                super().__init__(model_runner, **kwargs)
        else:
            super().__init__(model_runner, **kwargs)

    def _private_input_slots(self) -> frozenset:
        slots = super()._private_input_slots()
        if not self.verify_only:
            return slots
        # BS1 Verify widths may be prepared together. Protect the tokens
        # and positions even when two padded buckets have the same capacity.
        # The committed prefix and request/state rows remain shared.
        return slots | {
            "input_ids",
            "positions",
            "seq_lens_cpu",
            "num_token_non_padded",
            "global_num_tokens_gpu",
            "global_num_tokens_for_logprob_gpu",
        }

    def capture(self):
        self._staged_row = self._inline_inputs = self._prefilled_inputs = None
        if self.attention_graph_variants is not None and not isinstance(
            self.attention_graph_variants, _LLaDA3Variants
        ):
            raise ValueError("LLADA3 requires a single FA3 attention configuration")
        # B16 uses a single row even in its W4/W8 Verify variants. Only
        # a batched correction head can handle multiple/padded rows.
        self.sampling_tail = next(
            (
                hook
                for hook in self.model_runner.capture_tail_hooks
                if isinstance(hook, LLaDA3SamplingTail)
                and hook.block_size
                == (16 if self.verify_only else self.captured_req_width)
                and (self.capture_bs == [1] or hook.block_size == 8)
            ),
            None,
        )
        if self.sampling_tail is not None and self.sampling_tail.block_size == 8:
            self.sampling_tail.reserve(max(self.capture_bs))
        sampled = self.sampling_tail is not None
        native = sampled and getattr(self.sampling_tail, "head", False) is None
        self.short_preview = (
            native and self.verify_only and self.captured_req_width == 8
        )
        self.attention_graph_variants = (
            _LLaDA3Variants(
                sampled,
                self.verify_only,
                short_proposals=native,
                short_preview=self.short_preview,
            )
            if sampled or not self.verify_only
            else None
        )
        self._eager_verify = None
        self.inline_commit = (
            sampled
            and self.sampling_tail.inline_verify
            and self._supports_inline_commit()
        )
        if self.inline_commit:
            # Warmups, including recapture with live requests, cannot write
            # to the persistent state pool. Only arm the completed graphs.
            self._commit_live = torch.zeros(1, device=self.device, dtype=torch.bool)
        super().capture()
        if self.inline_commit:
            self._commit_live.fill_(True)

    def _supports_inline_commit(self):
        # Only the direct per-step KDA scatter masks negative step indices.
        # Keep ReplaySSM and request-unit mappings on their normal commit path.
        linear = getattr(self.attn_backend, "linear_attn_backend", None)
        if linear is None or linear.accept_count is not None:
            return False
        pool = linear.state_pool
        return (
            not pool.replayssm_is_kda
            and not pool.replayssm_spec_fold
            and pool.replayssm_cache_base is None
            and not pool.verify_scratch_by_request_unit
        )

    def commit_sampled_prefix(self, batch, accepted):
        """Publish pending + accepted at the end of sampled Air Verify."""
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_commit_track_indices,
        )
        from sglang.srt.runtime_context import mamba_track_grid

        width = self.captured_req_width
        valid = self._commit_live & (accepted >= 0) & (accepted < width)
        # No accept-index lookup for a linear chain. Zero length gives -1
        # for both destinations, so invalid draws leave both slots intact.
        lengths = torch.where(valid, accepted + 1, 0)
        track = batch.mamba_track_indices
        last, checkpoint = fused_commit_track_indices(
            None,
            lengths,
            batch.seq_lens if track is not None else None,
            width,
            mamba_track_grid(self.model_runner.page_size) if track is not None else 0,
        )
        self.attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last,
            mamba_track_indices=track,
            mamba_steps_to_track=checkpoint,
            model=self.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
        )

    def get_spec_info(self, num_tokens, ragged_verify_layout=None):
        info = super().get_spec_info(num_tokens, ragged_verify_layout)
        info.capture_hidden_mode = (
            CaptureHiddenMode.FULL
            if _preview_variant() and get_spec().llada3_correction_head is not None
            else CaptureHiddenMode.NULL
        )
        return info

    def capture_prepare(self, size, num_tokens=None):
        batch, backend, proxy = super().capture_prepare(size, num_tokens=num_tokens)
        batch.capture_hidden_mode = batch.spec_info.capture_hidden_mode
        if (
            self.inline_commit
            and get_capture_attention_variant() == "llada3_sample_verify"
            and self._verify_checkpoint_ids is not None
        ):
            # Resolve tracking in the same static metadata used on replay.
            batch.mamba_track_indices = self._verify_checkpoint_ids[:size]
        if _preview_variant():
            batch.is_llada3_preview = True
            batch.extend_seq_lens_cpu = [self.captured_req_width] * size
            if (
                get_capture_attention_variant() == "llada3_sample_preview"
                and batch.next_token_logits_buffer is not None
            ):
                # Borrow exactly the projected rows of the shared backing.
                rows = size * (self.captured_req_width - 1)
                batch.next_token_logits_buffer = batch.next_token_logits_buffer[:rows]
        return batch, backend, proxy

    _staged_row = None
    _inline_inputs = None
    short_preview = False

    def stage_sampled(self, batch):
        self.load_batch(batch)
        batch.mark_forward_metadata_ready()
        # Only this exact single-row batch can consume the staged graph key.
        # Unselected widths must not keep an old request alive.
        self._staged_row = ref(batch)
        if (
            self.sampling_tail is not None
            and self.sampling_tail.inline_verify
            and not batch.is_llada3_preview
        ):
            # The graph writes its own GRU suffix. No external finish() can
            # mutate these tokens between planning and replay. Do not pin
            # the input storage of widths that the policy never selects.
            self._inline_inputs = ref(batch.input_ids), ref(batch.positions)

    def load_batch(self, forward_batch, pp_proxy_tensors=None):
        staged, self._staged_row = self._staged_row, None
        inputs, self._inline_inputs = self._inline_inputs, None
        if (
            staged is not None
            and staged() is forward_batch
            and not forward_batch.needs_forward_metadata_init()
            and pp_proxy_tensors is None
        ):
            # Keep the normal refresh for standalone suffixes and for any
            # tensor replaced after staging. The base runner compares identity.
            if inputs is not None:
                self._prefilled_inputs = inputs[0](), inputs[1]()
            # For an unchanged Preview or inline Verify, both graph inputs
            # are already resident. Avoid constructing and inspecting CUDA
            # tensor views just to discover that neither copy is necessary.
            prefilled = self._prefilled_inputs
            if (
                prefilled is not None
                and forward_batch.input_ids is prefilled[0]
                and forward_batch.positions is prefilled[1]
                and not self._restage_skip
            ):
                self._prefilled_inputs = None
                self._note_prefilled_input_skip()
                return
            self._copy_replay_inputs(forward_batch)
            return
        super().load_batch(forward_batch, pp_proxy_tensors)

    def stage_preview(self, batch):
        # The Preview mask and anchor are immutable for every head.
        self.stage_sampled(batch)
        self._prefilled_inputs = batch.input_ids, batch.positions

    def require_eager_verify(self, batch):
        # An eager Preview has no captured GRU state for this particular row.
        self._eager_verify = ref(batch)

    def can_run_graph(self, batch):
        if self._eager_verify is not None and self._eager_verify() is batch:
            return False
        if (
            self.inline_commit
            and not batch.is_llada3_preview
            and not batch.sampling_info.facts.all_greedy
            and (self._verify_checkpoint_ids is None)
            != (batch.mamba_track_indices is None)
        ):
            return False
        if (
            self._staged_row is not None
            and self._staged_row() is batch
            and not batch.needs_forward_metadata_init()
        ):
            return True
        # In particular a DLLM_EXTEND fallback carries final lengths, not the
        # committed prefix lengths used to build the paged attention metadata.
        return (
            not (
                self.verify_only and batch.is_llada3_preview and not self.short_preview
            )
            and batch.forward_mode.is_target_verify()
            and batch.ragged_verify_layout is None
            and batch.spec_info is not None
            and batch.spec_info.num_tokens_per_req == self.captured_req_width
            and super().can_run_graph(batch)
        )
