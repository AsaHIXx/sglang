# SPDX-License-Identifier: Apache-2.0
"""Launch one sampled B16 Preview during the synchronous CPU result callback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.runtime_context import get_serving


if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _sampling_key(req):
    params = req.sampling_params
    return params.temperature, params.top_k, params.top_p, params.sampling_seed


def _private_generator(seed, bonus):
    if seed is not None:
        return None, 0
    generator = torch.cuda.default_generators[bonus.device.index].clone_state()
    return generator, generator.get_offset()


def _can_launch(batch, result, *, context_len, width):
    """The scheduler installed the next relay but hasn't committed CPU KV yet."""
    if len(batch.reqs) != 1 or not result.output_ids or not result.output_ids[0]:
        return False
    req = batch.reqs[0]
    ids = result.output_ids[0]
    end = int(batch.seq_lens_cpu[0])
    params = req.sampling_params
    return (
        batch.spec_info is result.next_draft_input
        and not req.finished()
        and not req.is_retracted
        and not req.to_finish
        and req.grammar is None
        and req.kv.holds_kv
        and req.kv.kv_committed_len + len(ids) == end
        # Spec V2 reserves two windows. Never allocate, edit the request
        # table or write beyond the request's existing private suffix.
        and end + width <= min(context_len, req.kv.kv_allocated_len)
        and len(req.output_ids) + len(ids) < params.max_new_tokens
        and (params.ignore_eos or req.get_stop_token_ids().isdisjoint(ids))
    )


@dataclass
class PreparedDraft:
    """Private inputs for a possible Preview, before CPU acceptance is known."""

    window: IterationIds
    positions: torch.Tensor
    tokens: torch.Tensor
    draws: torch.Tensor
    generator: torch.Generator | None
    offset: int
    seed: int | None
    forward_batch: ForwardBatch | None = None
    sampling_capture_id: object | None = None

    @classmethod
    def plan(cls, worker, batch, end, bonus, verify_width, advance):
        req = batch.reqs[0]
        prefix = int(batch.seq_lens_cpu[0])
        width = worker.block_size
        # Before the count arrives, even a full acceptance must fit. Near
        # the boundary launch() can still plan from the actual end instead.
        if (
            not req.kv.holds_kv
            or req.kv.kv_committed_len != prefix
            or prefix + verify_width + width
            > min(worker.model_runner.model_config.context_len, req.kv.kv_allocated_len)
        ):
            return None
        tokens = torch.full(
            (1, width), worker.mask_id, dtype=torch.int64, device=worker.device
        )
        positions = torch.empty_like(tokens)
        window = worker.model_runner.runner_ids.plan_uniform_extend(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=end,
            seq_lens_cpu=None,
            width=width,
            positions_out=positions,
            anchor_src=bonus,
            anchor_out=tokens,
        )
        seed = req.sampling_params.sampling_seed
        generator, offset = _private_generator(seed, bonus)
        if seed is None:
            draws = torch.rand(
                (1, 2 * width - 1), device=worker.device, generator=generator
            )
        else:
            draws = worker.seeded_draws.next_round(seed, prefix, advance)
        return cls(window, positions.flatten(), tokens, draws, generator, offset, seed)


@dataclass
class EarlyDraft:
    """A single-use proposal in the captured sampling tail's static buffers."""

    request_handle: object
    row: int
    end: int
    bonus: torch.Tensor
    sampling: tuple
    version: str | None
    capture_id: object
    preview: tuple
    rng_advance: int

    @classmethod
    def launch(cls, worker, batch, result, prepared: PreparedDraft | None = None):
        if not _can_launch(
            batch,
            result,
            context_len=worker.model_runner.model_config.context_len,
            width=worker.block_size,
        ):
            return None
        req = batch.reqs[0]
        bonus = batch.spec_info.bonus_tokens
        # Speculating must not consume another request's randomness if a stop
        # string, cancellation or retraction prevents the next decode.
        if prepared is None:
            generator, offset = _private_generator(
                req.sampling_params.sampling_seed, bonus
            )
            window, positions = worker._plan_window(batch)
        else:
            if prepared.seed != req.sampling_params.sampling_seed:
                return None
            generator, offset = prepared.generator, prepared.offset
            window, positions = prepared.window, prepared.positions
            window.seq_lens_cpu = batch.seq_lens_cpu
        preview = worker._preview(
            batch, window, positions, early=True, generator=generator, prepared=prepared
        )
        if preview is None:
            return None
        return cls(
            req.cache_request_handle,
            req.kv.req_pool_idx,
            int(batch.seq_lens_cpu[0]),
            bonus,
            _sampling_key(req),
            get_serving().weight_version,
            worker.sampling_tail.capture_id,
            preview,
            generator.get_offset() - offset if generator is not None else 0,
        )

    def take(self, batch, tail):
        if len(batch.reqs) != 1 or batch.sampling_info.facts.all_greedy:
            return None
        req = batch.reqs[0]
        if (
            tail is None
            or tail.capture_id is not self.capture_id
            or req.cache_request_handle is not self.request_handle
            or req.kv.req_pool_idx != self.row
            or req.kv.kv_committed_len != self.end
            or int(batch.seq_lens_cpu[0]) != self.end
            or batch.spec_info.bonus_tokens is not self.bonus
            or _sampling_key(req) != self.sampling
            or get_serving().weight_version != self.version
            or req.finished()
            or req.is_retracted
            or req.grammar is not None
            or req.to_finish
        ):
            return None
        # No other request can run between matching BS1 decodes. Advance by
        # the actual Philox consumption, without rewinding an unrelated draw.
        if self.rng_advance:
            source = torch.cuda.default_generators[self.bonus.device.index]
            source.set_offset(source.get_offset() + self.rng_advance)
        return self.preview
