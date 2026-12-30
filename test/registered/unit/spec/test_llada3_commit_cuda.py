# SPDX-License-Identifier: Apache-2.0
"""Exercise the same-stream LLaDA3 state commit with real CUDA graph replays."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.llada3_cuda_graph_runner import (
    LLaDA3SamplingTail,
    LLaDA3DecodeCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=6, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires CUDA")
class TestLLaDA3Commit(CustomTestCase):
    def test_inline_commit_masks_warmup_and_invalid_counts(self):
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_mamba_state_scatter_with_mask,
        )

        runner = LLaDA3DecodeCudaGraphRunner.__new__(LLaDA3DecodeCudaGraphRunner)
        runner.model_runner = Mock(page_size=1)
        runner._commit_live = torch.zeros(1, device="cuda", dtype=torch.bool)
        runner.attn_backend = Mock()
        state = torch.full((1, 3, 16), -1.0, device="cuda")
        steps = (
            torch.arange(16.0, device="cuda")
            .view(1, 1, 16, 1)
            .expand(1, 1, 16, 16)
            .contiguous()
        )
        batch = SimpleNamespace(
            seq_lens=torch.tensor([30], device="cuda"),
            req_pool_indices=torch.tensor([1], device="cuda"),
            mamba_track_indices=torch.tensor([2], device="cuda"),
        )
        accepted = torch.tensor([3], device="cuda")

        def scatter(
            *,
            req_pool_indices,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            **kwargs,
        ):
            fused_mamba_state_scatter_with_mask(
                state, steps, req_pool_indices, last_correct_step_indices
            )
            if mamba_track_indices is not None:
                fused_mamba_state_scatter_with_mask(
                    state, steps, mamba_track_indices, mamba_steps_to_track
                )

        runner.attn_backend.update_mamba_state_after_mtp_verify.side_effect = scatter
        with patch("sglang.srt.runtime_context.mamba_track_grid", return_value=32):
            for width in (4, 8, 16):
                runner.captured_req_width = width
                runner._commit_live.zero_()
                state.fill_(-1)
                runner.commit_sampled_prefix(batch, accepted)
                self.assertTrue(state.eq(-1).all().item())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    runner.commit_sampled_prefix(batch, accepted)
                runner._commit_live.fill_(True)
                for count in (-1, width, 0, 1, width - 1):
                    state.fill_(-1)
                    accepted.fill_(count)
                    graph.replay()
                    valid = 0 <= count < width
                    expected = [
                        -1,
                        count if valid else -1,
                        1 if valid and count >= 1 else -1,
                    ]
                    self.assertEqual(state[0, :, 0].tolist(), expected)

    def test_live_slots_and_checkpoint_crossing(self):
        self._exercise_commit(stage=False)

    def test_preloaded_preview_cannot_redirect_commit(self):
        self._exercise_commit(stage=True)

    def test_b8_commit_uses_live_rows_and_checkpoint_slots(self):
        tail = LLaDA3SamplingTail(Mock(), Mock(), "cuda", False, block_size=8)
        tail.reserve(4)

        def rows():
            return torch.arange(4, device="cuda", dtype=torch.int32)

        buffers = SimpleNamespace(seq_lens=rows(), req_pool_indices=rows())
        slots = ForwardStateSlots(rows(), rows())
        verify = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            tree_cache=SimpleNamespace(page_size=1),
            mamba_track_indices=rows(),
        )
        target = Mock()
        model = target.model_runner
        model.decode_cuda_graph_runner.buffers = buffers
        model.token_to_kv_pool.layer_router.part_view.return_value = None
        backend = model.attn_backend
        backend.forward_state_slots.side_effect = lambda bs, _: ForwardStateSlots(
            slots.working[:bs], slots.track[:bs]
        )
        recorded = torch.full((4, 5), -99, device="cuda", dtype=torch.int32)

        def record(
            *,
            state_slots,
            req_pool_indices,
            last_correct_step_indices,
            mamba_steps_to_track,
            **kwargs,
        ):
            recorded[: len(req_pool_indices)].copy_(
                torch.stack(
                    (
                        state_slots.working,
                        state_slots.track,
                        req_pool_indices,
                        last_correct_step_indices,
                        mamba_steps_to_track,
                    ),
                    dim=1,
                )
            )

        backend.update_mamba_state_after_mtp_verify = record
        with (
            patch.object(spec_utils, "built_megakernel", return_value=None),
            patch.object(spec_utils, "mambaish_config", return_value=object()),
            patch.object(spec_utils, "verify_scratch_source_rows", return_value=None),
            patch.object(spec_utils, "mamba_track_grid", return_value=32),
        ):
            for i, bs in enumerate((3, 4, 1, 3, 4, 1, 3, 4, 1)):
                # Change row ownership and whether each prefix crosses a checkpoint.
                recorded.fill_(-99)
                slots.working.add_(1)
                slots.track.add_(2)
                buffers.req_pool_indices.add_(3)
                buffers.seq_lens.copy_(rows() + 27 + i % 4)
                tail.accepted.copy_((rows() + i) % 8)
                tail.commit_verified(target, verify, tail.commit_rows[:bs])
                for j, row in enumerate(recorded.tolist()):
                    if j >= bs:
                        self.assertEqual(row, [-99] * 5)
                        continue
                    n = (j + i) % 8
                    cross = 31 - (j + 27 + i % 4)
                    self.assertEqual(
                        row,
                        [
                            j + i + 1,
                            j + (i + 1) * 2,
                            j + (i + 1) * 3,
                            n,
                            cross if 0 <= cross <= n else -1,
                        ],
                    )
            self.assertEqual(len(tail.commit_graphs), 3)
            self.assertTrue(all(g is not None for _, g in tail.commit_graphs.values()))

    def _exercise_commit(self, stage):
        def row(value):
            return torch.tensor([value], device="cuda", dtype=torch.int32)

        tail = LLaDA3SamplingTail.__new__(LLaDA3SamplingTail)
        tail.accepted = row(0).long()
        tail.capture_id = object()
        tail.commit_graphs = {}
        tail.commit_snapshots = {}
        buffers = SimpleNamespace(seq_lens=row(0), req_pool_indices=row(0))
        slots = ForwardStateSlots(row(1), row(2), row(3) if stage else None)
        verify = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            tree_cache=SimpleNamespace(page_size=1),
            mamba_track_indices=row(9),
        )
        backend = Mock()
        backend.forward_state_slots.return_value = slots
        target = Mock()
        model = target.model_runner
        model.attn_backend = backend
        model.decode_cuda_graph_runner.buffers = buffers
        model.token_to_kv_pool.layer_router.part_view.return_value = None
        recorded = torch.empty(5, dtype=torch.int32, device="cuda")

        def record(
            *,
            state_slots,
            req_pool_indices,
            last_correct_step_indices,
            mamba_steps_to_track,
            **kwargs,
        ):
            recorded.copy_(
                torch.cat(
                    [
                        state_slots.working,
                        state_slots.track,
                        req_pool_indices,
                        last_correct_step_indices,
                        mamba_steps_to_track,
                    ]
                )
            )

        backend.update_mamba_state_after_mtp_verify = record
        rows = torch.arange(16, device="cuda")[None]
        with (
            patch.object(spec_utils, "built_megakernel", return_value=None),
            patch.object(spec_utils, "mambaish_config", return_value=object()),
            patch.object(spec_utils, "verify_scratch_source_rows", return_value=None),
            patch.object(spec_utils, "mamba_track_grid", return_value=32),
        ):
            for w in (4, 8, 16):
                # Warm, capture, then reuse the same addresses for a new row.
                for i, n in enumerate((0, 1, w - 1, 0)):
                    tail.accepted.fill_(n)
                    slots.working.fill_(i + 1)
                    slots.track.fill_(i + 2)
                    buffers.req_pool_indices.fill_(i + 3)
                    buffers.seq_lens.fill_(30)
                    snapshot = None
                    if stage:
                        snapshot = tail.snapshot_commit_inputs(model, verify, w)
                        # Simulate load_batch installing the new prefix and
                        # overwriting every borrowed slot before commit.
                        slots.working.fill_(81)
                        slots.track.fill_(82)
                        slots.request_units.fill_(84)
                        self.assertEqual(snapshot.slots.request_units.item(), 3)
                        slots.request_units.fill_(3)
                        buffers.req_pool_indices.fill_(83)
                        buffers.seq_lens.fill_(32)
                    tail.commit_verified(target, verify, rows[:, :w], snapshot=snapshot)
                    self.assertEqual(
                        recorded.tolist(), [i + 1, i + 2, i + 3, n, 1 if n else -1]
                    )
                self.assertIsNotNone(tail.commit_graphs[w][1])

            if stage:
                # At a context boundary the next window might not fit.
                # Return to direct commits, then stage another request.
                for staged, prefix, expected in ((False, 31, 0), (True, 32, -1)):
                    slots.working.fill_(prefix + 1)
                    slots.track.fill_(prefix + 2)
                    buffers.req_pool_indices.fill_(prefix + 3)
                    buffers.seq_lens.fill_(prefix)
                    snapshot = None
                    if staged:
                        snapshot = tail.snapshot_commit_inputs(model, verify, 16)
                        slots.track.zero_()
                        buffers.seq_lens.fill_(31)
                    tail.commit_verified(target, verify, rows, snapshot=snapshot)
                    self.assertEqual(
                        recorded.tolist(),
                        [prefix + 1, prefix + 2, prefix + 3, 0, expected],
                    )
                    self.assertIsNone(tail.commit_graphs[16][1])

                # Losing a checkpoint buffer invalidates the captured path.
                backend.forward_state_slots.return_value = ForwardStateSlots(
                    row(12), None
                )
                verify.mamba_track_indices = None
                changed = tail.snapshot_commit_inputs(model, verify, 16)
                self.assertIsNone(changed.slots.track)
                self.assertNotIn(16, tail.commit_graphs)
                return

            # Replacing the slot storage invalidates the old graph even
            # when the request, model and window width are unchanged.
            backend.forward_state_slots.return_value = ForwardStateSlots(row(8), row(7))
            tail.commit_verified(target, verify, rows)
            self.assertEqual(recorded.tolist(), [8, 7, 6, 0, -1])
            self.assertIsNone(tail.commit_graphs[16][1])


if __name__ == "__main__":
    unittest.main()
