# Serve LLaDA3 Air

On Linux with four CUDA GPUs that support FA3, use the local LLaDA3.0-Air-Preview directory. It includes the language model, vision weights, trained SolDiff prior and TVCE correction head.

```bash
MODEL=/path/to/LLaDA3.0-Air-Preview
python -m sglang.launch_server --model-path "$MODEL" --served-model-name llada3
```

Use `"model": "llada3"` in chat requests. The launcher reads the following identifiers from the unified `config.json` and maps the text model to SGLang's native implementation. It does not require `--trust-remote-code`.

| Field | Value |
| --- | --- |
| `model_type` | `llada3_moe_vl` |
| `architectures` | `["LLaDA3MoeVLModelLM"]` |
| `text_config.model_type` | `llada3_moe` |
| `text_config.architectures` | `["LLaDA3MoeModelLM"]` |
| `text_config.llada3_mla_rope_semantics` | `pair_interleaved` projection layout and `half_split` runtime layout |
| `soldiff_config.format` | `llada3-soldiff-sglang-v1` |

The decoding settings live in `text_config.llada3_config`. The `ling3` reasoning and tool parsers match the chat template. The serving preset requires the unified export. The offline packer below accepts a registered split export as input.

For this export the launcher selects self-speculation, TP4, one running request, vision and the bundled head. The single-request TP4 preset uses a 16-token draft window, adaptive verification, sharded vocabulary and draft overlap on supported hardware. Sample with a positive temperature and `top_k=20` to use the head. Greedy decoding bypasses it. AR and BD use the same language weights without loading the head.

| Goal | Extra launch arguments |
| --- | --- |
| Serve text only with eight slots | `--disable-llada3-vision --max-running-requests 8` |
| Fuse MoE only for sampled Air drafts on supported GPUs | `--llada3-air-fused-draft` |
| Test self-speculation without correction | `--disable-llada3-correction-head` |
| Use a different registered head | `--llada3-correction-head /path/to/head.pt` |
| Run AR or BD | `--llada3-fast ar` or `--llada3-fast bd` |
| Disable the TPF metric | `--no-enable-dllm-tpf` |

## How the launcher selects a mode

Omit `--llada3-fast` for the unified Air default. Passing the flag alone means `--llada3-fast auto`. It follows `--speculative-algorithm LLADA3` for self-speculation, `--dllm-algorithm LLaDA3LowConfidence` for BD, and chooses AR in the absence of either algorithm. An explicit algorithm bypasses the unified launch defaults, so specify the intended TP and concurrency when using that form. Other checkpoints retain their usual launch settings.

## Single-request settings

The unified preset uses FA3, Ling3 reasoning parsing, TPF reporting, a context length of 73,728, a token budget of context length plus 4,096, a prefill chunk size of 8,192, 48 Mamba cache slots and a maximum decode graph batch size of one. TP4 defaults to a static memory fraction of 0.65. For TP greater than one the launcher requests automatic FlashInfer all-reduce fusion selection. Use `--enforce-disable-flashinfer-allreduce-fusion` to opt out. Explicit CLI and YAML values take precedence. With multiple slots the launcher applies only the mode and TP defaults.

When enabled, OpenAI chat and completion responses report `usage.tpf` as generated tokens divided by decode forwards. Self-speculation counts one draft and one verification per round. BD counts denoising steps and causal passes over generated tokens. Prompt encoding adds no forwards. Streaming clients can request a final total with `stream_options.include_usage`. The field is omitted when there are no decode forwards.

Vision requires a single running request. Disable vision for text batching. Keep the weight index with the shards. Disk updates reload the language weights and trained SolDiff prior. Keep the original directory readable for rollback and use a new directory with the same weight map. Restart the server to change the weight map, vision weights or correction head.

## Pack an Air VL checkpoint on CPU

Use an original registered Air Merged VL export that contains its `hybrid/` metadata and trained SolDiff prior, plus the matching s491520 TVCE `head.pt`. Skip this step for an export that already contains a correction head.

Set `MERGED_VL`, `HEAD_PT` and `MODEL` to the source directory, head file and a **new** destination directory. Its parent must exist. The BF16 release needs about 233 GiB of free space. Run from the repository root in a matching SGLang environment.

```bash
PYTHONPATH="$PWD/python:${PYTHONPATH:-}" python examples/llada3/pack_air_vl.py \
  --source "$MERGED_VL" --head "$HEAD_PT" --output "$MODEL"
```

The packer targets the native SGLang loader. It removes the old model `auto_map` from the converted config. For a standalone Transformers release, supply matching LLaDA3 model code and mappings.

The packer checks the source proofs and head, then verifies each tensor after writing. It publishes the output directory only after all workers succeed. The default is two workers and a 10 GiB target per shard. Use `--workers 1` for lower memory use or `--max-shard-size` to set a target in bytes. A tensor larger than the target occupies its own shard.

The root `model.safetensors.index.json` maps every tensor to a shard. Language, vision, prior and correction tensors can share a shard.

### Publishing a unified Air checkpoint

For v3, distribute the HF config, tokenizer, processor, weight index and shards.
Serving does not read `provenance/`. The packer verifies the original training
records offline and leaves only an optional `provenance/repack.json` receipt.
Review the other HF assets, including any custom Python code, before publication.

The `correction_head_config` object in `config.json` describes the pairing.
For a new Air TVCE export, set `variant` to `TVCE`, `tensor_sha256` to the
digest returned by `tensor_digest` on the unprefixed head state, and
`tables_sha256` to a map with exactly two keys, `model.word_embeddings.weight`
and `lm_head.weight`. Each value is the lowercase SHA-256 of the corresponding
full contiguous BF16 tensor bytes before TP partitioning. Changing shard names
or packing order does not change these digests.

Existing v3 releases without `tables_sha256` use the known TVCE tensor digest to
select the original table checksums. A conflicting declaration is rejected.
The registered external `.pt` override still works for those releases. New heads
with no registry entry must be embedded. These checks detect weight mismatches
against the supplied config. Use a trusted checkpoint source.
The offline packer and registered text-only checkpoints still require their original proof files.
