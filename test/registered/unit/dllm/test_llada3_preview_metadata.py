# SPDX-License-Identifier: Apache-2.0
"""CPU checks for fixed-width LLaDA3 BD graph metadata."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _preview(rows, lengths):
    return SimpleNamespace(
        batch_size=len(rows),
        forward_mode=ForwardMode.DLLM_EXTEND,
        is_llada3_preview=True,
        req_pool_indices=torch.tensor(rows),
        seq_lens=torch.tensor(lengths, dtype=torch.int32),
        seq_lens_cpu=None,
        num_padding=0,
        positions=torch.arange(32 * len(rows)),
        spec_info=None,
        encoder_lens=None,
        iteration_ids=object(),
        ragged_verify_layout=None,
    )


class TestLLaDA3PreviewMetadata(CustomTestCase):
    def test_kda_refreshes_only_physical_slots(self):
        kda = KDAAttnBackend.__new__(KDAAttnBackend)
        kda._fused_state_indices_ok = False
        kda.req_to_token_pool = SimpleNamespace(get_mamba_indices=lambda ids: ids + 1)
        physical = torch.tensor([0, 1, 7, 5, 2], dtype=torch.int32)
        kda._state_ids = SimpleNamespace(ids=lambda slots: physical[slots])
        kda.state_indices_list = [torch.empty(n, dtype=torch.int32) for n in (1, 2)]
        kda.cached_cuda_graph_verify_query_start_loc = torch.arange(3) * 32
        kda.init_forward_metadata_out_graph(_preview([1, 2], [32, 32]), in_capture=True)
        captured = kda.forward_metadata
        self.assertEqual(captured.mamba_cache_indices.tolist(), [7, 5])
        self.assertEqual(captured.query_start_loc.tolist(), [0, 32, 64])
        kda.init_forward_metadata_out_graph(_preview([3], [64]), in_capture=True)
        physical[2] = 4
        batch = _preview([3, 1], [128, 60])
        batch.mamba_track_indices = torch.tensor([1, 2])
        kda.init_forward_metadata_out_graph(batch)
        self.assertEqual(captured.mamba_cache_indices.tolist(), [2, 4])
        self.assertIsNone(kda.forward_metadata.mamba_track_indices)
        self.assertIsNone(kda.forward_metadata.replayssm_write_pos)

    def test_fa3_other_modes_keep_existing_metadata_path(self):
        fa = FlashAttentionBackend.__new__(FlashAttentionBackend)
        fa.use_sliding_window_kv_pool = False
        fa.needs_cpu_seq_lens = False
        fa.fa_impl_ver = 3
        batch = _preview([1], [64])
        with patch.object(fa, "_apply_cuda_graph_metadata") as apply:
            batch.is_llada3_preview = False
            fa.init_forward_metadata_out_graph(batch)
            self.assertEqual(
                apply.call_args.kwargs["forward_mode"], ForwardMode.DLLM_EXTEND
            )
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.is_llada3_preview = True
            fa.init_forward_metadata_out_graph(batch)
            self.assertEqual(
                apply.call_args.kwargs["forward_mode"], ForwardMode.TARGET_VERIFY
            )

    def test_fa3_fixed_q_and_live_page_inputs(self):
        fa = FlashAttentionBackend.__new__(FlashAttentionBackend)
        fa.use_sliding_window_kv_pool = False
        fa.max_kv_len = 256
        fa.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(2, dtype=torch.int32),
            "cu_seqlens_q": torch.arange(3, dtype=torch.int32),
            "cu_seqlens_k": torch.zeros(3, dtype=torch.int32),
            "page_table": torch.zeros(2, 256, dtype=torch.int32),
        }
        with patch.object(fa, "_set_decode_page_metadata") as fill:
            fa.init_forward_metadata_out_graph(_preview([1, 2], [32, 32]), True)
            captured = fa.forward_metadata
            fa.init_forward_metadata_out_graph(_preview([3], [32]), True)
            batch = _preview([3, 1], [128, 60])
            fa.init_forward_metadata_out_graph(batch)
            fill.assert_called_with(
                batch.iteration_ids,
                captured,
                batch.req_pool_indices,
                batch.seq_lens,
                seq_len_delta=0,
            )
        self.assertIs(fa.forward_metadata, captured)
        self.assertEqual(captured.max_seq_len_q, 32)
        self.assertEqual(captured.cu_seqlens_q.tolist(), [0, 32, 64])
        self.assertEqual(
            fa.decode_cuda_graph_metadata["cu_seqlens_q"].tolist(), [0, 1, 2]
        )
        self.assertIsNone(fa.forward_metadata_spec_decode_expand)


if __name__ == "__main__":
    unittest.main()
