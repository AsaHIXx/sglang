# LLaDA3 Air 自投机解码使用指南

本文以 **Air TP4、单并发（BS1）** 为例，使用 FA3、BF16 权重和校正头（Correction Head）进行 Self-spec 拒绝采样。

请使用支持 LLaDA3 的 SGLang 环境，确保单机上有 4 张可见且支持 FA3 的 GPU。将示例路径替换为实际路径，按模型的打包方式选择一条启动命令。

## 1. 启动服务

### 方式一 · Air 模型和外置校正头

将 `MODEL` 指向模型目录，`HEAD_PT` 指向与该模型配套的 `head.pt`。启动时服务会校验模型导出信息和校正头权重摘要。

```bash
MODEL=/path/to/air/hf
HEAD_PT=/path/to/air/head.pt

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name llada3 \
  --tp-size 4 \
  --attention-backend fa3 \
  --max-running-requests 1 \
  --llada3-fast self-spec \
  --llada3-correction-head "$HEAD_PT" \
  --enable-dllm-tpf \
  --host 127.0.0.1 \
  --port 30000
```

### 方式二 · 内置校正头的 Air VL 模型

如果 Air VL 模型目录已包含校正头，直接指定模型目录即可。启动器会自动选择 TP4、BS1、Self-spec、FA3 和内置校正头，并开启 TPF 统计。

```bash
MODEL=/path/to/LLaDA3.0-Air-Preview

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name llada3 \
  --host 127.0.0.1 \
  --port 30000
```

仅做文本推理时，可在启动命令中追加 `--disable-llada3-vision`。服务会跳过视觉编码器和投影层的加载，保留校正头，并拒绝图片输入。

## 2. 发送采样请求

服务就绪后，在另一个终端运行以下示例。**BS1 使用校正头采样时，设置 `temperature > 0` 和 `top_k=20`**。`temperature=0` 或 `top_k=1` 会使用贪心解码，跳过校正头。示例中的温度和 `top_p` 可按任务调整。

```bash
curl -sS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "llada3",
    "messages": [
      {"role": "user", "content": "小明有 12 个苹果，送出 5 个，又买了 3 个。现在有几个苹果？请写出计算过程。"}
    ],
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
    "max_completion_tokens": 512,
    "stream": false
  }'
```

- 在 `choices[0].message.content` 查看回答。使用 OpenAI Python SDK 时，通过 `extra_body={"top_k": 20}` 传入 `top_k`。
- 在 `usage.tpf` 查看每次解码前向平均生成的 token 数。计算方式为 `completion_tokens / 解码前向次数`。每轮 Self-spec 计一次 Draft 和一次 Verify，提示词 Prefill 不计入分母。没有解码前向时，响应省略该字段。
- 流式请求可设置 `"stream": true` 和 `"stream_options": {"include_usage": true}`，在末尾的用量统计中查看 TPF。

## 3. 默认策略与可选配置

BS1 加载校正头后，`--llada3-fast self-spec` 自动启用拒绝采样和完整的 Decode CUDA Graph。Draft 窗口固定为 16 个位置，其中 1 个是待提交的 token，另外 15 个是候选位置。Verify 根据置信度和近期接受情况选择 4、8 或 16 个位置。

| 功能 | 默认行为 | 可追加的启动参数 |
|---|---|---|
| Draft 专家路由 | 每个 Draft 块最多选择 16 个专家 | `--llada3-draft-expert-capacity 0` 关闭限制 |
| 自适应 Verify | 开启 | `--no-llada3-adaptive-verify` 固定使用完整窗口 |
| 提前 Draft | 开启 | `--no-llada3-overlap-draft` 关闭 |
| 词表分片采样 | TP4 默认开启 | `--no-llada3-sharded-vocab` 关闭 |
| Air Draft MoE 融合 | 默认关闭 | 符合条件的 SM90、Air TP4、TVCE 模型可加 `--llada3-air-fused-draft` |
| TPF 统计 | 外置校正头示例显式开启，内置校正头的 Air VL 单并发预设自动开启 | `--enable-dllm-tpf` 开启，`--no-enable-dllm-tpf` 关闭 |

固定指数校正头使用内置的 `[1.0, 1.8, 3.0, 4.0]`。TVCE 校正头使用训练得到的指数。两者均由模型和校正头自动选择，无需指定采样策略文件。

## 4. 可选的 Server YAML

如需复用一套启动参数，可将以下内容保存为 `llada3_air_self_spec.yaml`。使用与命令行参数对应的扁平字段。命令行显式参数优先于 YAML，未指定的选项沿用服务预设。

```yaml
llada3-fast: self-spec
attention-backend: fa3
max-running-requests: 1
llada3-draft-expert-capacity: 16
llada3-adaptive-verify: true
llada3-overlap-draft: true
llada3-sharded-vocab: true
enable-dllm-tpf: true
```

使用外置校正头时，可用以下命令加载 YAML。

```bash
MODEL=/path/to/air/hf
HEAD_PT=/path/to/air/head.pt

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name llada3 \
  --tp-size 4 \
  --llada3-correction-head "$HEAD_PT" \
  --config llada3_air_self_spec.yaml \
  --host 127.0.0.1 \
  --port 30000
```

例如，单次运行想关闭自适应 Verify，可在命令末尾追加 `--no-llada3-adaptive-verify`。请求的 `temperature`、`top_k` 和 `top_p` 仍在客户端设置。
