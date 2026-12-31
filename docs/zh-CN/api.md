[English](../api.md) · [简体中文](api.md)

# HTTP API

一切都跑在一个端口上（默认 `http://localhost:11234`）：OpenAI、Anthropic 和 Ollama 协议，外加原生的媒体生成端点。

## POST /v1/chat/completions

```bash
curl http://localhost:11234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a haiku about programming."}],
    "max_tokens": 256,
    "stream": true
  }'
```

支持 `messages`、`max_tokens`、`temperature`、`top_p`、`top_k`、`stream`、`stream_options`、`tools`、`response_format`、`repetition_penalty`、`presence_penalty`、`logprobs` / `top_logprobs`、`reasoning_effort` / `enable_thinking` / `reasoning_budget_tokens`，以及按请求覆盖的 `kv_quant` 与 `kv_attn_mode`。对于支持视觉的模型，messages 里可以带 `image_url` 内容块（base64 或 URL）。响应里的 usage 始终带 `prompt_tokens_details.cached_tokens`；如果模型陷入循环导致回复被截断，会在 `finish_reason` 旁边报告 `finish_details: {"type": "repetition_loop"}`。

## POST /v1/messages（Anthropic）

```bash
curl http://localhost:11234/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "mlx-serve",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Write a haiku about programming."}]
  }'
```

兼容 Claude Code（`ANTHROPIC_BASE_URL=http://localhost:11234 claude`）和 Anthropic SDK。支持流式、工具调用和扩展思考。

## POST /v1/responses（OpenAI Responses API）

```bash
curl http://localhost:11234/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-serve",
    "input": "Write a haiku about programming.",
    "stream": true
  }'
```

通过 `previous_response_id` 做有状态串联，完整的流式 SSE 带每个事件的 `sequence_number`，符合 schema 的信封会回显 `tools` / `tool_choice` / `text` / `reasoning` / `usage`。`POST /v1/responses/compact` 返回一段不透明的 base64 历史 blob，它可以在不做任何 LLM 调用的情况下以 `compaction` 输入项的形态回传。同一端点也接受 `Upgrade: websocket` 握手 —— 每个文本帧就是一条 `response.create` JSON 消息，每个 SSE 事件则变成一条出站文本帧。

## Splash 与 MLX

在 M3 及更新机型且 macOS 26.4+ 上，受支持系列（Qwen4-35B、Qwen3.8-27B、Qwen3.6-35B、Qwen3.5-122B、Muse-Glimmer 1.5、NemoChonk Nano）的模型，如果磁盘上有它的 DFlash2 草稿模型，就运行在 Splash 上。Splash 会用指明功能名称的 400 拒绝以下请求：JSON 模式与 JSON schema（`response_format`、Ollama `format`）、强制 `tool_choice`、`logprobs`、视频与音频输入，以及嵌入。要使用这些功能，请让模型运行在 MLX 上：在应用的模型设置中选择 `MLX (GPU)`（`model-settings.json` 中的 `"engine": "mlx"`），或用 `--no-splash` 启动服务器。

模型自己的两项设置可以用 Splash 的速度换取精度，在该模型下次加载时生效。`"kv_quant": "off"` 让 KV 缓存保持 BF16，内存是默认 INT8 的两倍（`"4"` 为 4 位，仅限 Qwen4-35B 与 Muse-Glimmer 1.5）。该模型在 `/v1/models` 中的行用 `meta.kv_quant` 给出实际格式。`"int8_prefill": false` 请求 Splash 使用 BF16 激活值。在 Muse-Glimmer 1.5 上，神经网络引擎（ANE）负责的那部分前馈网络运算仍使用 INT8。启动参数 `--kv-quant` 对 Splash 无效。

Muse-Glimmer 1.5 或 NemoChonk Nano 的 `.gguf` 同样运行在 Splash 上（用 `--drafter` 指定草稿模型，或磁盘上已有），前提是文件标明的上下文为该模型原生的 1,048,576 个 Token；其他值会被 Splash 拒绝。在自动模式下，Splash 拒绝或未能打开文件时，会回退到 llama.cpp。如果模型设置明确指定 Splash，则会报告该失败。模型设置优先于启动参数的默认值。使用 `--mlx-gguf` 时，受支持的文件可以运行在 MLX 上。`--engine llama` 或 `"engine": "llama"` 让文件留在 llama.cpp 上，`--no-splash` 让它不使用 Splash。llama.cpp 会接受 `response_format`，但不会强制执行：如需 JSON 模式或 schema，请让文件运行在 MLX 上。llama.cpp 的 KV 格式由 `--llama-kv-quant` 决定，而不是模型的 `kv_quant`；`meta.kv_quant` 报告的也是前者。其他系列的 GGUF 使用 llama.cpp，除非模型设置为 `"engine": "splash"`。

NemoChonk Nano 的 GGUF 在同一文件夹或上一级文件夹中有视觉投影文件（`mmproj-*.gguf`）时可以接收图像；没有对应的启动参数。模型和投影文件都必须是单个 GGUF 文件，不能是分片。如果有两个投影文件都适用，又无法确认它们是同一个（`general.name` 相同，或同一文件的两个名称），日志会列出两者，模型只提供文本。没有投影文件或使用 `--no-vision` 时，同样只提供文本。该模型在 `/v1/models` 中的行在首次加载前就会标明是否支持图像。MLX 无法加载这些 GGUF，因此使用 `--mlx-gguf` 时，请在模型设置中指定 `"engine": "splash"`。

- **回退到 llama.cpp 也无法运行 NemoChonk 的 GGUF**：内置的 llama.cpp 不支持该架构。没有草稿模型，或 Mac 不支持 Splash 时，加载会报错。
- **关闭思考等同于 `low`**：该 GGUF 的聊天模板只接受 `low`、`high` 和 `max` 三种强度。关闭思考或使用 `reasoning_effort: "none"` 时，服务器会请求 `low`，因此回复仍可能有简短的思考。
- **数字从右起每三位一组切分**，与模型训练时一致（12345 切分为 12 和 345）。NemoChonk 的 safetensors 模型包在 MLX 和 Splash 上同样如此。早期版本从左起分组（123 和 45），因此四位及以上的数字对应的 Token 可能与以前不同，此前保存的提示词缓存从第一个这样的数字起不再复用。

没有草稿模型时，受支持的 safetensors 模型包运行在 MLX 上（GGUF 按上文的回退规则处理）。如果加上草稿后 Splash 装得进这台 Mac 的内存（加载前检查会计入整个模型包和草稿，因此 Qwen4-35B oQ4e 需要 64 GB 的 Mac），那么对 Qwen4-35B、Qwen3.8-27B、Qwen3.6-35B 和 Muse-Glimmer 1.5，加载时日志会给出 `mlx-serve pull` 命令和草稿模型的许可证，该模型在 `/v1/models` 中的行带有 `splash_draft`（`repo`、`license`、`bytes`），应用会提示下载。不会擅自下载任何东西。草稿模型采用 Apache 2.0；Muse-Glimmer 的还受 Meta 的 Muse Glimmer 使用政策约束。NemoChonk Nano 的草稿模型（`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`）采用 Mistral 自己的许可证，不会提示下载，需自行拉取。MLX 无法加载这个草稿模型，因此要在 MLX 上运行该模型，还要去掉指向它的 `--drafter`；如果同时使用 `--no-splash` 和该 `--drafter`，加载会以 `DflashTargetLayerOutOfRange` 中止。

## Ollama API

`/api/chat`、`/api/generate`、`/api/tags`、`/api/show`、`/api/ps`、`/api/embed`、`/api/pull` 遵循 Ollama 协议（NDJSON 流式、参数为对象的工具调用、`thinking`、`format` JSON schema、`name:latest` 形式的模型名），所以整个 Ollama 客户端生态都能原样对接 mlx-serve —— 把 Raycast、Obsidian、Enchanted、Open WebUI、`ollama-python`/`js` 原本指向 `http://localhost:11434` 的地方改成 `http://localhost:11234` 即可。

## 其它端点

- `GET /` —— 内置 Web 控制台：聊天演练场、Monitor、图像与音频工具、API 参考
- `GET /health` —— 健康检查
- `GET /v1/models` —— 列出已加载的模型，含能力与引擎信息
- `POST /v1/completions` —— 文本补全；`prompt` 可以是字符串或 token id（`[1, 2, 3]`，lm-eval 就这样发送），每个请求一个 prompt。`echo: true` 会在补全前返回 prompt，带 `logprobs` 时还返回每个 prompt token 的 logprob（第一个为 `null`）；不能与 `stream` 同用
- `POST /v1/embeddings` —— 文本嵌入（BERT、EmbeddingGemma，以及 Qwen3-Embedding 这类末位 Token 池化模型；池化方式跟随检查点的 sentence-transformers 元数据，`dimensions` 会截断并重新归一化；EmbeddingGemma 2 需要把任务前缀写在文本里，查询用 `task: search result | query: …`，文档用 `title: none | text: …`）。EmbeddingGemma 2 还能嵌入图片和视频：用 `messages`（一个提示得到一个向量，与 vLLM 的对话式嵌入相同）代替 `input`，其中可含 `{"type": "text"}`、`{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}` 和 `{"type": "video_url", "video_url": {"frames": ["data:image/jpeg;base64,…", …]}}`。各部分按顺序拼接（system 消息在前，与模型自带模板一致），图片保持宽高比并缩放到 280 个软 token，视频帧为 140 个（取自 `processor_config.json`），更长的视频最多保留 32 帧，整个提示必须落在 8192 个 token 的窗口内。不会抓取远程 URL，音频会被明确拒绝。
- `POST /v1/images/generations`、`POST /v1/images/edits` —— 图像生成与按指令编辑；edits 端点采用 OpenAI SDK 的 multipart 形态（`client.images.edit`），包括用重复的 `image[]` 传多张参考图。在 `/v1/images/generations` 上传 `"stream": true` 时选传 `"preview": true`，可为每个去噪 `progress` 事件附上一张 Latent2RGB JPEG（`preview_max_side` 默认 256，`0` 为潜空间原尺寸；支持 MiniMax-H3-Image、FLUX.2、MOSS-Image、Krea、Qwen-Image、Ming-Image，不支持 Mage-Flow）
- `POST /v1/audio/speech` —— Qwen3-TTS（`ref_audio` 克隆音色，再加 `ref_text` 则连同语气一起克隆）或 Kokoro（`voice` 从 54 种音色中挑选或混合），输出 WAV
- `POST /v1/audio/transcriptions` —— 用 Qwen3-ASR（mlx-community 的 `Qwen3-ASR-0.6B`/`1.7B`）把语音转成文字，采用 OpenAI SDK 的 multipart 表单：WAV 格式的 `file`（任意采样率和声道数，最长 20 分钟），可选 `language`（ISO 代码或语言名；省略时由模型识别）、`prompt`（人名等上下文）、`temperature`，`response_format` 为 `json`、`text`、`verbose_json`、`srt` 或 `vtt`，以及 `timestamp_granularities[]`（`word` 会加上 `words`）。时间由 Qwen3-ForcedAligner（`mlx-community/Qwen3-ForcedAligner-0.6B-8bit`，以 `alignment` 能力列出，请求需要时间时才加载）给出：`verbose_json` 的分段止于句末和停顿，每个词带 `start`/`end`，`srt`/`vtt` 就是这些分段；超过 180 秒的音频在最安静处切开，逐段识别并对齐，与官方工具一致。支持中文、粤语、英语、德语、西班牙语、法语、意大利语、葡萄牙语、俄语、韩语和日语；其他语言或磁盘上没有对齐模型时，整段音频为一个分段（没有对齐模型时 `srt`/`vtt` 返回指明原因的 400）。不支持 `stream`；其他音频格式会返回指明原因的 400
- `POST /v1/audio/music-generations` —— 文生音乐，输出 WAV：ACE-Step（48 kHz 立体声，快）MiniMax Music 3（必须提供 `lyrics`，44.1 kHz，歌曲最长六分钟）或 YuE2（必须提供 `lyrics`，48 kHz，先写可编辑的 ABC 乐谱：`cot` 与 `abc`）
- `POST /v1/video/generations` —— LTX-Video 2.3 / 2.5 或 MiniMax-H3；base64 的 `rgb8` 帧加 `pcm_s16le` 音频，封装由你自己完成。LTX 2.5 传 `"decoder": "diffusion"` 可使用更锐利的 diffusion 解码器；较长的 H3 片段通过 `chain_windows` 串联。在 `"stream": true` 时选传 `"preview": true`，会给每个去噪 `progress` 事件附上一张 Latent2RGB JPEG（`preview_frames`、`preview_max_side`）
- `POST /v1/3d/generations` —— Hunyuan3D-2.1，base64 的 GLB
- `POST /v1/load-model`、`POST /v1/unload-model` —— 加载已发现的模型（也可按绝对路径加载），立即释放一个模型；`"default": true` 会让刚加载的模型成为对外服务的默认模型，无需重启，卸载时传 `"if_idle": true` 会在模型忙碌或加载中时返回 409 `model_busy` 而不强行卸载
- `POST /v1/models/rescan` —— 收取服务器运行期间下载的模型（应用每次下载完成后都会调用它）
- `POST /tokenize`、`POST /detokenize`、`GET /props` —— 分词器往返与 llama.cpp 风格的服务器属性
- `GET /metrics`、`GET /metrics.json` —— Prometheus + JSON（需要 `--metrics`）
- `GET /v1/responses/{id}`、`DELETE /v1/responses/{id}` —— 获取 / 删除已存储的响应

每个媒体端点都接受 `"stream": true`，以获得以 base64 `complete` 载荷收尾的 SSE 进度。图像和视频流还接受 `"preview": true`，在每个去噪步骤给出一张廉价的 JPEG（默认关闭；cached-velocity 的 H3 视频步骤不带预览，Mage-Flow 图像模型没有 Latent2RGB 映射表）。媒体 LoRA 在各处都只用一套文法：`lora_paths` + `lora_scales`，最多 8 个，依次叠加。这些路径是服务器磁盘上的文件，所以只有服务器本机上的客户端可以发送；来自其他客户端（局域网共享、`--api-key`）的请求一旦带上它们就返回 403。

### Qwen3-TTS 音色克隆

在 `POST /v1/audio/speech` 上，Qwen3-TTS 的 Base 模型从 `ref_audio`（base64 编码的 24 kHz 单声道 16 位 WAV）克隆音色。只传音频时只决定音色；再传 `ref_text`（该音频的准确转录文本），模型会接着这段录音往下说，语速和情绪也会延续：

- `language` 指定朗读语言：取值为检查点 `talker_config.codec_language_id` 中的名称（不区分大小写，如 `english`、`portuguese`、`spanish`）。省略或传 `auto` 时，与以前一样由模型根据文本推断语言。其他取值（包括方言键）返回 HTTP 400。当文本可能被误认为相近语言时（例如巴西葡萄牙语被读成西班牙语发音），请指定该字段。
- `ref_text` 要求 `ref_audio` 不超过 30 秒，且模型带有语音分词器的编码器（mlx-community 的 Base 模型都带）；否则返回 HTTP 400。请逐字写出音频内容。省略或传空字符串时只克隆音色。
- 若要在多段参考音频之间无延迟切换，先对每一段各发送一次 `"warm_only": true`（如使用 `ref_text` 也一并发送）。此时不会合成语音，返回 `{"warmed":true,"cache":"miss"}`，若该音频已就绪则为 `"hit"`。之后每句话都带上相同的 `ref_audio` 和 `ref_text`。服务器保留最近使用的 8 段音频，直到模型卸载。
- 非空的 `ref_audio` 必须是可解码的 WAV，且模型必须具有说话人编码器。无效的 base64/WAV 或缺少编码器时，会在合成开始或发送 SSE 响应头之前返回 HTTP 400。省略 `ref_audio`（或传空字符串）可使用默认音色。
- 若要检查参考音频而不生成语音，可向同一端点发送 `"warm_only": true` 和 `ref_audio`。参考音频缺失或无法解码、或模型没有说话人编码器时，会返回 HTTP 400，而不是静默回退。这只检查参考音频的处理，不验证发音或口音质量。
