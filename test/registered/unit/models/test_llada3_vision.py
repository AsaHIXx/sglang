# SPDX-License-Identifier: Apache-2.0
import argparse
import asyncio
import base64
import io
import json
import tempfile
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors.torch import save_file

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import validate_declarations
from sglang.srt.configs.llada3_vl import INDEX, configure_llada3_vl
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM, DsV3MLA
from sglang.srt.models.llada3_image import (
    END,
    IMAGE,
    START,
    LLaDA3Image,
    apply_image_rope,
)
from sglang.srt.multimodal.llada3_vision import LLaDA3Vision, _load_weights, _read_image
from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.runtime_context import get_context, uses_multimodal_ipc
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _uri(fmt="PNG", size=(32, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format=fmt)
    return (
        f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
    )


class TestLLaDA3VLCheckpoint(CustomTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            llada3_fast="self-spec",
            load_format="auto",
            decrypted_config_file=None,
            model_path=str(self.root),
            disable_llada3_vision=False,
            llada3_vision_path=None,
            served_model_name=None,
            tokenizer_path=None,
            llada3_correction_head=None,
            disable_llada3_correction_head=False,
        )

    def _pack(self):
        cfg = {
            "model_type": "llada3_moe_vl",
            "architectures": ["LLaDA3MoeVLModelLM"],
            "text_config": {
                "model_type": "llada3_moe",
                "architectures": ["LLaDA3MoeModelLM"],
            },
            "soldiff_config": {
                "format": "llada3-soldiff-sglang-v1",
                "prior": {"architecture": "OrderPrior"},
            },
            "correction_head_config": {"variant": "TVCE", "tensor_sha256": "a" * 64},
        }
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "preprocessor_config.json").write_text("{}")
        names = ["lm_head.weight", "model.norm.weight"] + [
            f"p_head.{name}.weight" for name in ("norm", "gate_up", "score")
        ]
        weights = dict.fromkeys(names, "text.safetensors")
        save_file({k: torch.ones(1) for k in names}, self.root / "text.safetensors")
        weights["model.visual.weight"] = "vision.safetensors"
        weights["linear_proj.weight"] = "vision.safetensors"
        weights["correction_head.preview"] = "head.safetensors"
        save_file(
            {"correction_head.preview": torch.ones(1)}, self.root / "head.safetensors"
        )
        (self.root / INDEX).write_text(json.dumps({"weight_map": weights}))
        save_file(
            {"model.visual.weight": torch.ones(1), "linear_proj.weight": torch.ones(1)},
            self.root / "vision.safetensors",
        )

    def test_packed_language_shards(self):
        self._pack()
        configure_llada3_vl(self.args)
        self.assertEqual(self.args.model_path, str(self.root))
        cfg = resolving_view(self.args)
        self.assertEqual(cfg.llada3_vision_path, str(self.root))
        self.assertTrue(cfg.llada3_packed_vl)
        with get_context().override_server_args(model_path="dummy", device="cpu"):
            loader = DefaultModelLoader(LoadConfig())
            _, files, use_safetensors = loader._prepare_weights(
                str(self.root), None, True, None, INDEX
            )
            source = DefaultModelLoader.Source(
                str(self.root),
                None,
                prefix="",
                fall_back_to_pt=False,
                safetensors_shards=cfg._llada3_checkpoint.whole,
            )
            files = loader._select_safetensors_files(source, files)
        self.assertTrue(use_safetensors)
        self.assertEqual(files, [str(self.root / "text.safetensors")])

    def test_text_only_packed_checkpoint(self):
        self._pack()
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for mode in ("ar", "bd", "self-spec"):
            with self.subTest(mode=mode):
                args = parser.parse_args(
                    [
                        "--model-path",
                        str(self.root),
                        "--llada3-fast",
                        mode,
                        "--disable-llada3-vision",
                        "--max-running-requests",
                        "32",
                    ]
                )
                raw = ServerArgs.from_cli_args(args)
                configure_llada3_vl(raw)
                validate_declarations(raw, raw._resolved_overrides)
                cfg = resolving_view(raw)
                self.assertIsNone(cfg.llada3_vision_path)
                self.assertEqual(cfg.max_running_requests, 32)
                self.assertTrue(cfg.llada3_packed_vl)

    def test_text_only_invalid_options(self):
        self.args.disable_llada3_vision = True
        self.args.llada3_fast = None
        with self.assertRaisesRegex(ValueError, "require --llada3-fast"):
            configure_llada3_vl(self.args)
        self.args.llada3_fast = "self-spec"
        self.args.llada3_vision_path = "/path/to/vision"
        with self.assertRaisesRegex(ValueError, "conflicts with --llada3-vision-path"):
            configure_llada3_vl(self.args)

    def test_packed_overrides(self):
        self._pack()
        self.args.served_model_name = "air"
        self.args.tokenizer_path = "custom-tokenizer"
        self.args.llada3_vision_path = "/path/to/vision"
        configure_llada3_vl(self.args)
        self.assertEqual(self.args.llada3_vision_path, "/path/to/vision")
        self.assertEqual(self.args.served_model_name, "air")
        self.assertEqual(self.args.tokenizer_path, "custom-tokenizer")

    def test_text_or_split_checkpoint_unchanged(self):
        for vision in (None, "/path/to/vision"):
            self.args.llada3_vision_path = vision
            original = vars(self.args).copy()
            configure_llada3_vl(self.args)
            self.assertEqual(vars(self.args), original)

    def test_invalid_packed_index(self):
        self._pack()
        index = self.root / "model.safetensors.index.json"
        original = index.read_bytes()
        for key, shard in (
            ("lm_head.weight", "vision.safetensors"),
            ("linear_proj.weight", "../vision.safetensors"),
            ("model.visual.weight", "text.safetensors"),
            ("linear_proj.weight", "missing.safetensors"),
        ):
            with self.subTest(key=key, shard=shard):
                data = json.loads(original)
                data["weight_map"][key] = shard
                index.write_text(json.dumps(data))
                for disabled in (False, True):
                    self.args.disable_llada3_vision = disabled
                    with self.assertRaises(ValueError):
                        configure_llada3_vl(self.args)
                self.assertEqual(self.args.model_path, str(self.root))
                self.assertIsNone(self.args.llada3_vision_path)


class TestLLaDA3Vision(CustomTestCase):
    def test_text_only_chat_rejects_media_before_template(self):
        args = SimpleNamespace(
            disable_llada3_vision=True,
            model_config=SimpleNamespace(is_multimodal=False),
        )
        chat = SimpleNamespace(tokenizer_manager=args)
        text = {"type": "text", "text": "Hello"}
        image = {"type": "image_url", "image_url": {"url": _uri()}}

        def validate(content):
            req = ChatCompletionRequest(
                model="air", messages=[{"role": "user", "content": content}]
            )
            return OpenAIServingChat._validate_media_content(chat, req)

        self.assertIsNone(validate("Hello"))
        self.assertIsNone(validate([text]))
        self.assertIn("--disable-llada3-vision", validate([text, image]))

    def test_text_only_generate_rejects_batched_media(self):
        manager = SimpleNamespace(
            disable_llada3_vision=True,
            auto_create_handle_loop=Mock(),
        )
        obj = GenerateReqInput(text=["a", "b"], image_data=[None, [_uri()]])
        with self.assertRaisesRegex(ValueError, "--disable-llada3-vision"):
            asyncio.run(anext(TokenizerManager.generate_request(manager, obj)))

    def test_only_local_still_images(self):
        for fmt in ("PNG", "JPEG"):
            self.assertEqual(_read_image(_uri(fmt)).size, (32, 64))
        for uri in (
            "file:///etc/hosts",
            "https://example.org/a.jpg",
            "data:image/png;base64,!",
            _uri(size=(12, 64)),
            _uri().replace("png", "jpeg"),
        ):
            with self.subTest(uri=uri[:22]), self.assertRaises(ValueError):
                _read_image(uri)

    def test_load_only_vision_and_projector(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            weights = {
                "model.visual.weight": "v.safetensors",
                "linear_proj.weight": "p.safetensors",
                "model.language_model.weight": "absent.safetensors",
            }
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weights})
            )
            a, b = (torch.nn.Linear(2, 3, bias=False) for _ in range(2))
            for i, key in enumerate(list(weights)[:2]):
                save_file(
                    {key: torch.full((3, 2), i + 1, dtype=torch.bfloat16)},
                    root / weights[key],
                )
            _load_weights(root, a, b)
            self.assertEqual(a.weight.sum(), 6)
            self.assertEqual(b.weight.sum(), 12)
            with self.assertRaises(RuntimeError):
                _load_weights(root, a, torch.nn.Linear(2, 3))

    @staticmethod
    def _server_args():
        return SimpleNamespace(
            llada3_fast="self-spec",
            llada3_vision_path="/path/to/vision",
            base_gpu_id=2,
            device="cuda",
            tp_size=4,
            pp_size=1,
            dp_size=1,
            ep_size=1,
            nnodes=1,
            max_running_requests=1,
            tokenizer_worker_num=1,
            allow_auto_truncate=False,
            disaggregation_mode="null",
            skip_tokenizer_init=False,
            chat_template=None,
        )

    @patch.object(LLaDA3Vision, "__init__", return_value=None)
    def test_vision_stays_on_base_gpu_across_tp_sizes(self, init):
        args = self._server_args()
        hf = SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"],
            hidden_size=2560,
            qk_rope_head_dim=64,
            rope_parameters={"rope_theta": 6000000, "partial_rotary_factor": 1},
            llada3_mla_rope_semantics={
                "projection_layout": "pair_interleaved",
                "runtime_layout": "half_split",
            },
        )
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.return_value = [START, IMAGE, END]
        for mode in ("ar", "bd", "self-spec"):
            for tp in (1, 2, 4, 8):
                with self.subTest(mode=mode, tp=tp):
                    args.llada3_fast = mode
                    args.tp_size = tp
                    init.reset_mock()
                    LLaDA3Vision.from_server_args(args, hf, tokenizer)
                    init.assert_called_once_with(args.llada3_vision_path, "cuda:2")

    def test_reject_incompatible_service(self):
        args = self._server_args()
        for option in (
            {"max_running_requests": 2},
            {"allow_auto_truncate": True},
            {"prefill_attention_backend": "cutedsl_mla"},
            {"enable_flexkv": True},
            {"radix_cache_backend": "flexkv"},
            {"tp_size": 3},
            {"tp_size": 16},
            {"pp_size": 2},
            {"dp_size": 2},
            {"ep_size": 2},
            {"nnodes": 2},
            {"tokenizer_worker_num": 2},
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                LLaDA3Vision.from_server_args(
                    SimpleNamespace(**(vars(args) | option)), None, None
                )

    def test_only_user_image_content(self):
        options = SimpleNamespace(n=1, tools=None)
        text = {"role": "user", "content": [{"type": "text", "text": "hello"}]}
        self.assertEqual(LLaDA3Vision.content_format(text, options, "string"), "string")
        for role, kind in (
            ("assistant", "image_url"),
            ("user", "video_url"),
            ("user", "audio_url"),
        ):
            with self.subTest(role=role, kind=kind), self.assertRaises(ValueError):
                LLaDA3Vision.content_format(
                    {"role": role, "content": [{"type": kind}]}, options, "string"
                )

    def test_validate_template(self):
        for ids in (
            [IMAGE],
            [END, IMAGE, START],
            [START, IMAGE, IMAGE, END],
            [START, IMAGE, END, 156909],
        ):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                LLaDA3Image.find_placeholder(ids)

    def test_image_chunk_and_decode_phase(self):
        # 2x3 grid after a prefix of two tokens. The reference stream counts
        # one image as one temporal step. It then sees text and a decode token.
        states = torch.arange(24).view(6, 4)
        image = LLaDA3Image(2, 2, 3, states).to_device("cpu")
        positions = torch.arange(9)
        expected = torch.cat((torch.zeros(2, 4), states, torch.zeros(1, 4)))
        actual = torch.cat(
            [image.inject(p, torch.zeros(len(p), 4)) for p in positions.split(3)]
        )
        torch.testing.assert_close(actual, expected)
        t, y, x = image.coordinates(positions)
        self.assertEqual(t.tolist(), [5, 6, 7, 7, 7, 7, 7, 7, 8])
        self.assertEqual(y.tolist(), [5, 6, 7, 7, 7, 8, 8, 8, 8])
        self.assertEqual(x.tolist(), [5, 6, 6, 7, 8, 6, 7, 8, 8])
        # Compare relative angles to a scalar decode query. Build expected
        # H/W/T distances independently of the runtime's common phase shift.
        ref = torch.tensor(
            [
                [4, 4, 4],
                [3, 3, 3],
                [2, 3, 2],
                [2, 2, 2],
                [2, 1, 2],
                [1, 3, 2],
                [1, 2, 2],
                [1, 1, 2],
                [1, 1, 1],
            ]
        )
        inv = 6000000.0 ** (-torch.arange(32).float() / 32)
        angle = ref[:, [0, 1] * 12 + [2] * 8] * inv
        keys = torch.cat((torch.ones(9, 32), torch.zeros(9, 32)), dim=-1)
        a, b = apply_image_rope(keys, image.rotary(positions), neox=True).chunk(
            2, dim=-1
        )
        torch.testing.assert_close(
            a * (9 * inv).cos() + b * (9 * inv).sin(), angle.cos()
        )
        torch.testing.assert_close(
            a * (9 * inv).sin() - b * (9 * inv).cos(), angle.sin()
        )

    def test_pair_interleaved_rotary(self):
        image = LLaDA3Image(2, 2, 3, torch.ones(6, 2560)).to_device("cpu")
        x = torch.randn(9, 3, 64)
        rotary = image.rotary(torch.arange(9))
        pairs = x.view(9, 3, 32, 2)
        expected = apply_image_rope(
            pairs.transpose(-1, -2).flatten(2), rotary, neox=True
        )
        got = apply_image_rope(x, rotary, neox=False)
        torch.testing.assert_close(
            got, expected.view(9, 3, 2, 32).transpose(-1, -2).flatten(2)
        )

    def test_bailing_image_prefill_uses_projected_features_and_mla_rotary(self):
        ids = torch.tensor([1, START, IMAGE, IMAGE, END, 2])
        positions = torch.arange(len(ids))
        features = torch.randn(2, 2560, dtype=torch.bfloat16)
        image = LLaDA3Image(2, 1, 2, features).to_device("cpu")
        batch = SimpleNamespace(llada3_image=image)
        embeddings = torch.randn(6, 2560, dtype=torch.bfloat16)
        model = Mock()
        model.word_embeddings.return_value = embeddings
        net = SimpleNamespace(model=model, pp_group=SimpleNamespace(is_last_rank=False))
        BailingMoeV3ForCausalLM.forward(net, ids, positions, batch)
        expected = embeddings.clone()
        expected[2:4] = features
        torch.testing.assert_close(model.call_args.kwargs["input_embeds"], expected)
        torch.testing.assert_close(batch.llada3_image_rotary, image.rotary(positions))

        # Both the initial MHA chunk and a continuation using absorbed MLA
        # must rotate the positional parts, leaving the latent KV untouched.
        attn = object.__new__(DsV3MLA)
        torch.nn.Module.__init__(attn)
        attn.rotary_emb = SimpleNamespace(is_neox_style=False)
        q, k = torch.randn(6, 4, 128), torch.randn(6, 1, 128)
        q_pe, k_pe = torch.randn(6, 4, 64), torch.randn(6, 1, 64)
        expected = tuple(
            apply_image_rope(x, image.rotary(positions), neox=False)
            for x in (q_pe, k_pe)
        )
        torch.testing.assert_close(
            attn.apply_mha_rope(positions, q_pe, k_pe, batch), expected
        )
        result = attn.prepare_mla_qkv(positions, q, q_pe, k, k_pe, batch)
        torch.testing.assert_close(result, (q, expected[0], k, expected[1]))

    def test_text_only_does_not_enable_media_ipc(self):
        with get_context().override_server_args(
            model_path="dummy",
            device="cpu",
            llada3_fast="ar",
            disable_llada3_vision=True,
        ):
            self.assertFalse(uses_multimodal_ipc())

    def test_chat_to_scheduler(self):
        vision = object.__new__(LLaDA3Vision)
        vision.lock = asyncio.Lock()
        rows = torch.randn(6, 2560, dtype=torch.bfloat16)
        vision.encode = Mock(return_value=(2, 3, rows))
        msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _uri()}},
                {"type": "text", "text": "Color?"},
            ],
        }
        req = ChatCompletionRequest(model="air", messages=[msg])
        images = []
        formatted = process_content_for_template_format(
            msg, vision.content_format(msg, req, "string"), images, [], [], []
        )
        self.assertEqual(formatted["content"][0], {"type": "image"})
        ids = [1, START, IMAGE, END, 2]
        obj = GenerateReqInput(input_ids=ids, image_data=images, sampling_params={})
        manager = SimpleNamespace(
            llada3_vision=vision,
            mm_processor=None,
            model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[])),
            _validate_one_request=Mock(),
            _truncate_embedding_input=lambda obj, ids, *args: (ids, None, None),
            _create_tokenized_object=lambda obj,
            text,
            ids,
            *args: TokenizedGenerateReqInput(
                input_text=text,
                input_ids=array("q", ids),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(),
                return_logprob=False,
                logprob_start_len=0,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            ),
        )
        with get_context().override_server_args(
            model_path="dummy",
            device="cpu",
            llada3_fast="ar",
            llada3_vision_path="/vision",
        ):
            self.assertTrue(uses_multimodal_ipc())
            first = asyncio.run(TokenizerManager._tokenize_one_request(manager, obj))
            # HTTP warmup posts the rendered prompt with a single raw data URL.
            warmup = GenerateReqInput(
                input_ids=ids,
                image_data=[images[0].url],
                sampling_params={"temperature": 0},
            )
            second = asyncio.run(
                TokenizerManager._tokenize_one_request(manager, warmup)
            )
            self.assertEqual(first.input_ids, second.input_ids)
            self.assertEqual(first.llada3_image, second.llada3_image)
            self.assertNotEqual(first.extra_key, second.extra_key)
            warmup.image_data *= 2
            with self.assertRaisesRegex(ValueError, "single user image"):
                asyncio.run(vision.prepare(warmup, ids))
            first.wrap_pickle_fields()
            received = msgpack_decode(msgpack_encode(first))
            received.unwrap_pickle_fields()
        self.assertEqual(list(received.input_ids), [1, START] + [IMAGE] * 6 + [END, 2])
        image = LLaDA3Image.from_packet(received.llada3_image)
        self.assertEqual(image.offset, 2)
        torch.testing.assert_close(image.features, rows)
        with self.assertRaises(ValueError):
            LLaDA3Image.from_packet((2, 2, 3, bytearray(12)))


if __name__ == "__main__":
    unittest.main()
