[English](api.md) · [简体中文](zh-CN/api.md)

# HTTP API

Everything lives on one port (`http://localhost:11234` by default): OpenAI, Anthropic and Ollama wire protocols, plus native media generation endpoints.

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

Supports `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stream`, `stream_options`, `tools`, `response_format`, `repetition_penalty`, `presence_penalty`, `logprobs` / `top_logprobs`, `reasoning_effort` / `enable_thinking` / `reasoning_budget_tokens`, plus per-request `kv_quant` (`"off"`/`0`, `"4"`, `"8"` affine gs=64, or `"sym8gs16"` / `"sym8"` / `"sym_i8"` symmetric INT8 gs=16), `kv_attn_mode` and `suppress_cjk` overrides. Messages can include `image_url` content blocks (base64 or URL) for vision-capable models. Usage always carries `prompt_tokens_details.cached_tokens`, and `completion_tokens_details.reasoning_tokens` when the reply reasoned (streamed on the `stream_options.include_usage` chunk). A reply cut short because the model went in circles reports `finish_details: {"type": "repetition_loop"}` beside `finish_reason`.

`"suppress_cjk": true` keeps every token that writes CJK (Han, kana, Hangul, CJK punctuation, fullwidth forms) out of sampling, drafts included, on `/v1/messages`, `/v1/responses` and `/v1/completions` too. A non-boolean is a 400, `null` leaves it off, and a model whose engine samples elsewhere (GGUF, Neural Engine) refuses it by name.

### Directional ablation

With `--ablation-profiles <dir>` and `--ablation-key-file <path>`, `/v1/chat/completions` and `/v1/completions` take
`"ablation": {"profile": "<name>", "strength": 0.0-30.0}` (strength defaults to 1) with the key in the
`X-Ablation-Key` header. For that request only, the model removes the profile's direction from everything it writes to
its residual stream (Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction"), and the
response carries `X-Ablation: profile=<name>; strength=<s>; hash=<hex>`, the only confirmation that it ran ablated.
A missing or wrong key is a 401. Every other problem is a named 400: an unknown, refused or mismatched profile, a bad
strength or field, a model whose plugin lacks `Caps.ablation`, or the field sent to `/v1/messages`, `/v1/responses`,
the Ollama routes or a proxied `<id>@<provider>` / `<id>@<peer>` model. Other endpoints ignore it. The key is
compared with surrounding whitespace trimmed; browsers may send `X-Ablation-Key` and read `X-Ablation` cross-origin.

A request's ablation always runs `isolated`: it restores and commits nothing beside the unablated requests. Sharing is
the server operator's call: `prefix_cache` is a model setting (below), because a request that shares
would commit KV computed under the ablation for later requests to restore. A request naming `prefix_cache` gets the
unknown-field 400. With `shared`, entries match by token prefix, tools flag, quant config and media, not by
conversation: another conversation that opens with the same prefix can restore them. The SSD tier keeps them, so a
restart does not clear them.

A model's entry in `~/.mlx-serve/model-settings.json` may carry the same object, `"ablation": {"profile", "strength",
"prefix_cache"}`, read per request: every request to that model that names no `ablation` runs under it, on every
text surface (`/v1/messages`, `/v1/responses` and the Ollama routes included), with no key (the server's own file).
Its `prefix_cache` is `"isolated"` (the default) or `"shared"`: a shared run uses the cache entries of unablated
requests, in the KV prompt cache and in DeepSeek-V4.1's own cache, inside its adapter, `+glp` and cache group. An
ablated turn in the middle of a long session then reuses its conversation instead of re-prefilling it, and a later
request may restore state computed under the ablation. Strength 0 keeps the profile but runs standard. A setting the
server cannot run (no `--ablation-profiles`, an unknown or mismatched profile, a model without `Caps.ablation`) fails
each request on that model that names no `ablation` with a 503 naming why.

A profile is a directory: `manifest.json` (`"format": "mlx-serve-ablation"`, `"version": 1`, `hidden_size`,
`base_config_sha256`: sha256 of the base pack's exact `config.json` bytes) and `direction.safetensors` (one tensor
`direction`, `[hidden]`, F32/F16/BF16, normalized at load). Version 2 adds an optional `"sites"` list (`embed`, `attn`,
`ffn`, `engram`: the writes it ablates) and `"layers": N`: `direction` is then `[N, hidden]` (row 0 the embedding, row
`l + 1` layer `l`, each used as given so its norm scales that layer) beside an optional `read` `[N, hidden]` (unit rows;
default the write rows normalized), so a write loses `strength (y . q) r`; a version 1 manifest naming either is
refused. Make the key with
`openssl rand -hex 32 > key && chmod 600 key` and serve only over TLS or loopback: the header is a bearer secret.

### GLP control vector

`--glp <file>` arms a GLP control vector (the
[GLP spec](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md)): a GGUF v3 file of per-layer unit
directions, `direction.N` for layer `N`, applied in project mode. A request whose `model` is `<id>+glp` (or
`<alias>+glp`; `GET /v1/models` lists the row) runs as `h <- h - alpha (h . d) d` at each steered layer; the plain id
stays the stock model, so any client switches by model name. A `+glp` request for a model with no vector is a 400.
Steered requests decode alone; DeepSeek-V4.1 keeps a prefix cache of their own, `qwen4_exp` reuses none for them.
`--glp-alpha` overrides the file's `glp.alpha_default`; `0` is the stock model, bit for bit. Served on `qwen4_exp`
packs (Qwen3.8-Flash-Next, Qwen4, Qwen4-MoE) at `residual_stream_post_layer`, a direction `hc_count x hidden_size`
wide (the concatenated hyper-connection streams), and on DeepSeek-V4.1 at `hc_fold_pre_engram` (GLP v3), a direction
`hidden_size` wide; it needs `--model`. `GET /props` reports what is armed: `"glp": {"name", "layers", "first_layer", "last_layer", "alpha"}`.

A model can keep a vector in `~/.mlx-serve/model-settings.json`, keyed by its pack path:
`"glp": {"path": "/vectors/qwen.gguf", "alpha": 1.0}` (`alpha` optional, the file's own by default). The app's Model
Settings dialog edits it. A load without `--glp` arms it, a change applies on the next load (`"enabled": false`
withdraws the `+glp` row), and `--glp` wins for that launch.

A file the reader cannot apply as written (another mode, hook point, spec version or rank, a non-unit or corrupt
direction, a content hash that does not match) stops the launch by name; a vector of another width or past the
model's depth, a model whose plugin takes no vector, and every engine beside MLX are refused at the load. A model is
never steered another way or served unsteered.

### Request priority

`X-MLX-Priority: high` on a request to any of the chat, completion, messages, responses, speech or Ollama routes lets
it start between the chunks of a long prompt another request is reading with up to 8192 prompt tokens the cache does not
hold, instead of 1024, so a short call does not wait for the whole long prompt. Any client on this machine (loopback,
as for LoRA paths) may claim it; from another machine the header is ignored. Such a request starts only once the long
prompt has read for as long as the priority requests it already hosted plus this one cost (about one chunk per 1024
tokens): the long prompt keeps at least half its speed, and a shorter one never hosts it. A small request arriving
meanwhile waits for it, up to about eight chunks. `--prefill-decode-share 0` turns it off with the rest of the
chunk-boundary admission; any other value of the header is a normal request.

### Prefill progress (`return_progress`)

A streaming `/v1/chat/completions` request may set `"return_progress": true`. While the prompt forwards, the response interleaves `prompt_progress` frames — `chat.completion.chunk` objects with an EMPTY `choices` array and a top-level `prompt_progress` object, the shape llama.cpp and vLLM report and pi-prefill renders a bar from:

```json
{"id":"chatcmpl-…","object":"chat.completion.chunk","created":…,"model":"…","system_fingerprint":"mlx-serve","choices":[],"prompt_progress":{"total":27300,"cache":11715,"processed":17859,"time_ms":3400}}
```

- `total` / `cache` / `processed` are ABSOLUTE: `processed` counts the restored prefix plus everything forwarded, so `processed - cache` is the work done.
- `time_ms` is prompt-PROCESSING time, stamped when this request's prefill starts — queue wait and tokenization are excluded, llama.cpp-style.
- Cadence: the engine publishes once per prefill chunk (a batched multi-slot prefill moves a whole slot's row at once); the connection thread renders at most one frame a second. A mostly-cached prompt forwards little and its frames are brief.
- Opt-in and streaming-only: without the flag the prefill path executes no extra instruction and no frame ever appears. Non-streaming requests, `/v1/completions`, `/v1/messages` and `/v1/responses` ignore the field.
- Reporting engines: frames come from the MLX engine's prefill loop. Models served through the ds4 or llama.cpp GGUF engines, and proxied providers, ignore `return_progress` — no frames arrive; treat that silence as "not reported", not "stuck".

Guard: `tests/test_return_progress.sh`.

## POST /v1/messages (Anthropic)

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

Compatible with Claude Code (`ANTHROPIC_BASE_URL=http://localhost:11234 claude`) and Anthropic SDKs. Supports streaming, tool calling, and extended thinking. Usage always carries `output_tokens_details.thinking_tokens` (0 without thinking; streamed on `message_delta`).

### Streaming long tool inputs

With `"stream": true`, set `"eager_input_streaming": true` on a tool to receive
`input_json_delta` events while the model writes a long string such as `Write.content`.
For clients that cannot change tool definitions, start the server with
`MLX_SERVE_EAGER_TOOL_INPUT=1`. An explicit `false` on a tool overrides that default.

This applies to the first long string declared in the schema and detected within
the first 4 KiB of a leading Qwen XML tool call. Other inputs and later calls
retain the default single delta. Concatenate `partial_json` in block order.
Wait for a successful message before executing a tool. If the final parser cannot
confirm the name and the streamed prefix, the server sends an SSE `error` and
ends the stream. Discard the partial input and retry with the option disabled.

## POST /v1/responses (OpenAI Responses API)

```bash
curl http://localhost:11234/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-serve",
    "input": "Write a haiku about programming.",
    "stream": true
  }'
```

Stateful chains via `previous_response_id`, full streaming SSE with per-event `sequence_number`, schema-conformant envelope with `tools` / `tool_choice` / `text` / `reasoning` / `usage` echo. `POST /v1/responses/compact` returns an opaque base64 history blob that round-trips back as a `compaction` input item without any LLM call. Same endpoint also accepts an `Upgrade: websocket` handshake — each text frame is a `response.create` JSON message, and each SSE event becomes one outbound text frame.

## Splash and MLX

On M3 and later with macOS 26.4+, a model of a supported family (Qwen4-35B, Qwen3.8-27B, Qwen3.6-35B, Qwen3.5-122B, Muse-Glimmer 1.5, NemoChonk Nano) with its DFlash2 draft on disk runs on Splash. Splash refuses these with a 400 that names the feature: JSON mode and JSON schemas (`response_format`, Ollama `format`), a forced `tool_choice`, `logprobs`, video and audio input, and embeddings. To use them, run the model on MLX: pick `MLX (GPU)` in the app's Model Settings (`"engine": "mlx"` in `model-settings.json`), or start the server with `--no-splash`.

Two of a model's own settings trade Splash's speed for precision, applied at its next load. `"kv_quant": "off"` keeps its KV cache in BF16, twice the memory of the default INT8 (`"4"` is 4-bit, on Qwen4-35B and Muse-Glimmer 1.5 only). The model's `/v1/models` row reports what is held in `meta.kv_quant`. `"int8_prefill": false` requests BF16 activations from Splash. On Muse-Glimmer 1.5, the Neural Engine still uses INT8 for its share of the feed-forward network. The launch's `--kv-quant` does not reach Splash.

Without the draft the model runs on MLX. When Splash would fit this Mac's memory with it (the load preflight counts the whole pack and the draft, so Qwen4-35B oQ4e needs a 64 GB Mac), then for Qwen4-35B, Qwen3.8-27B, Qwen3.6-35B and Muse-Glimmer 1.5 the load logs the `mlx-serve pull` command and the draft's license, the model's `/v1/models` row carries `splash_draft` (`repo`, `license`, `bytes`), and the app offers the download. Nothing is downloaded unasked. The drafts are Apache 2.0; Muse-Glimmer's also falls under Meta's Muse Glimmer Usage Policy. NemoChonk Nano's (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`) has Mistral's own license and is not offered: pull it yourself. MLX cannot load that draft, so to run the model on MLX also leave out a `--drafter` that names it; with both `--no-splash` and that `--drafter` the load stops with `DflashTargetLayerOutOfRange`.

## Ollama API

`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/embed`, `/api/pull` speak the Ollama wire (NDJSON streaming, tool calls with object arguments, `thinking`, `format` JSON schemas, `name:latest` model names), so the whole Ollama client ecosystem works against mlx-serve unchanged — point Raycast, Obsidian, Enchanted, Open WebUI, `ollama-python`/`js` at `http://localhost:11234` where they had `http://localhost:11434`.

## Other endpoints

- `GET /` — built-in web console (MLX Serve Studio): chat, image/audio/video generation, Library, Monitoring, API reference
- `GET /health` — health check: 200 `{"status":"ok"}` once the model serves at full speed; 503 `loading` while it loads and `warming` while its start-up work (first-load warm requests, a native drafter's round timing, a background table warm) still runs
- `GET /v1/models` — list loaded and unloaded models with capabilities + engine info; a chat row also carries OpenRouter's `supported_parameters`, derived from its capabilities (`tools`, `tool_choice`, `response_format`, `structured_outputs`, the core sampling fields, and `reasoning_effort` when known). Thinking rows with a recognized effort vocabulary carry `reasoning_efforts`, the distinct levels their template renders (including numerically identical aliases such as Inkling2's `xhigh` and `max`, which collapse to `max`), and `reasoning_default`, the effective level for a bare chat request, including configured overrides, or `none` when thinking is off. Unloaded rows report levels when their template can be read from disk without loading weights and omit the default when it cannot be resolved yet. Advertised values can be sent as `reasoning_effort`.
- `POST /v1/completions` — text completions; `prompt` is a string or token ids (`[1, 2, 3]`, as lm-eval sends them), one prompt per request. `echo: true` returns the prompt ahead of the completion and, with `logprobs`, every prompt token's logprob (the first is `null`); it is refused with `stream`
- `POST /v1/embeddings` — text embeddings (BERT, EmbeddingGemma, and last-token pooling models like Qwen3-Embedding; pooling follows the checkpoint's sentence-transformers metadata, `dimensions` truncates and renormalizes; EmbeddingGemma 2 wants its task prefix in the text, `task: search result | query: …` for a query and `title: none | text: …` for a document). EmbeddingGemma 2 also embeds images and video: send `messages` (one prompt, one embedding, like vLLM's chat embeddings) instead of `input`, with `{"type": "text"}`, `{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}` and `{"type": "video_url", "video_url": {"frames": ["data:image/jpeg;base64,…", …]}}` parts. The parts are concatenated in order (system turns first, as the model's own template does), images keep their aspect ratio and are sized to 280 soft tokens and video frames to 140 (`processor_config.json`), at most 32 frames of a longer clip are kept, and the whole prompt must fit the 8192-token window. Remote URLs are not fetched and audio is refused by name.
- `POST /v1/decisions` — typed decisions (d1, Clef): `{"model", "state": <string|object>, "questions": {id: {"type": "choice"|"score"|"noul", "instructions", "criteria"}}}` returns `answers` (`choice`+`confidence`+`probabilities`, `score`+`confidence`+`legend`+`probabilities`, or `noul`). An object state is serialized like Python's `json.dumps`. Limits: 64 questions (`MLX_SERVE_LAYA_MAX_QUESTIONS`), 32768 input tokens (`MLX_SERVE_LAYA_MAX_INPUT_TOKENS`), 4 MB body. A d1-2B pack also takes up to 16 `images` (base64 or data URLs); `audio` and `video` are a 400, as are images on D1-3B; `choice` criteria is an object or a list of labels, up to 255 options. d1-2B and d1-Omni-2B also take `"multiple": true` on a choice (answers `choices` and each option's P(yes) in `probabilities`) and `{"type": "number", "range": [low, high], "step"?, "unit"?}` (answers `number`, the median, and `interval`, the central 80%); `text`, `date`, `box` and a `number` without a `range` are a 400. A Clef pack also takes up to 16 `images` (base64 or data URLs).
  - Clef’s `max_length` budgets the entire input, including the prompt, images and schema. The default and maximum are 16,384 tokens, reduced by any lower server or backbone limit. Values outside the integer range from 1 to that maximum return HTTP 400. By default Clef cuts the end of the state to fit and reports the number of dropped tokens in `usage.truncated_tokens` only when it cuts. Set `"truncate": false` to get HTTP 400 instead. If the fixed content alone exceeds the budget, Clef always returns HTTP 400.
- `POST /v1/images/generations`, `POST /v1/images/edits` — image generation and instruction edits; the edits endpoint speaks the OpenAI SDK's multipart shape (`client.images.edit`), including repeated `image[]` for multi-reference. Opt-in `"preview": true` on `/v1/images/generations` with `"stream": true` attaches a Latent2RGB JPEG (`preview_max_side`, default 256, `0` = latent native) to each denoise `progress` event (MiniMax-H3-Image, FLUX.2, MOSS-Image, Krea, Qwen-Image, Ming-Image; not Mage-Flow)
- `POST /v1/audio/speech` — Qwen3-TTS (Base: `ref_audio` clones a voice, with `ref_text` its delivery too; CustomVoice: `voice` names a built-in speaker, `instructions` style it; VoiceDesign: `instructions` describe the voice; `seed`), Kokoro (`voice` picks or blends one of 54), [Fish Audio Drama 3](#fish-audio-drama-3) (multi-speaker, streaming and cloning), [Phonon](#phonon-speech) (streaming PCM), [Supertonic](#supertonic-speech) or Ming-3.0-tts (below), WAV by default; on Qwen3-TTS and Kokoro `response_format: "pcm"` answers the same samples with no header (`audio/pcm`, not with `stream`), and an LFM3 speech model streams like [Phonon](#phonon-speech)
- [Live microphone and interruption events](#live-conversation) via WebSocket at `/v1/audio/conversation`
- `POST /v1/audio/transcriptions` — speech to text with Qwen3-ASR (mlx-community's `Qwen3-ASR-0.6B`/`1.7B` packs), the OpenAI SDK's multipart form (`client.audio.transcriptions.create`): a WAV `file` (any rate and channel count; one past 20 minutes is transcribed in pieces cut where it is quietest), optional `language` (ISO code or name; omitted, the model detects it), `prompt` (context such as names to spell), `temperature`, `response_format` `json`, `text`, `verbose_json`, `srt`, `vtt` or `diarized_json`, and `timestamp_granularities[]` (`word` adds `words`). Times come from Qwen3-ForcedAligner (`mlx-community/Qwen3-ForcedAligner-0.6B-8bit`, listed with the `alignment` capability and loaded when a request asks for times): `verbose_json` segments end at sentences and pauses, every word carries `start`/`end`, `srt`/`vtt` are those segments, and a clip past 180 s is cut where it is quietest and each piece transcribed and timed, as the official toolkit does. It times Chinese, Cantonese, English, German, Spanish, French, Italian, Portuguese, Russian, Korean and Japanese; another language, or no aligner on disk, gives one segment over the clip (`srt`/`vtt` without an aligner are a named 400). `diarized_json` is OpenAI's speaker-labelled shape (`segments` with `speaker` "A", "B", … in the order they first speak) from Nemotron 3 Diarization (`mlx-community/Nemotron-3-Diarization-8bit`, up to eight speakers, listed with the `diarization` capability), run once over the whole clip; a segment also closes where the speaker changes. Without the diarizer on disk it is a named 400; `known_speaker_names[]` is too. With Nemotron 3.5 Transcribe loaded none of this needs a companion: it times every word with its own CTC head (NVIDIA's banded aligner; a pack converted without the head, like mlx-audio's, answers `verbose_json` untimed and `srt`/`vtt` with a named 400), `diarized_json` asks it for the card's speaker-tagged transcript and names each word's speaker from its own speaker model, and it drafts with its MTP head. No `stream`; other audio formats are named 400s
  - With `timestamp_granularities[]=word`, `diarized_json` includes a top-level `words` array only for models that score words (currently Nemotron 3.5 Transcribe with a CTC head). Qwen3-ASR omits this array.
  - In both `verbose_json` and `diarized_json`, Nemotron's `words` array includes entries such as `{"word":"spoken","start":0.480,"end":0.880,"confidence":0.995}`. Each score measures acoustic support for the written word on a scale from 0 to 1, rounded to three decimals. It is the geometric mean of the aligned label probabilities over nonblank frames. An unaligned word scores zero. Use low scores to flag words for review. The scores are uncalibrated.
- `POST /v1/audio/music-generations` — text-to-music, WAV out: ACE-Step (48 kHz stereo, fast) MiniMax Music 3 (`lyrics` required, 44.1 kHz, songs up to six minutes) or YuE2 (`lyrics` required, 48 kHz, plans an editable ABC score: `cot` and `abc`), or ACE-Music-V1-Flash by [ACE Music](https://acemusic.ai) (48 kHz stereo, up to 10 minutes; the model plans tempo, key and length unless you give them)
- `POST /v1/video/generations` — LTX-Video 2.3 / 2.5 or MiniMax-H3; base64 `rgb8` frames plus `pcm_s16le` audio, mux on your side. LTX 2.5 takes `"decoder": "diffusion"` for its sharper diffusion decoder; long H3 clips chain via `chain_windows`. Opt-in `"preview": true` on `"stream": true` attaches a Latent2RGB JPEG to each denoise `progress` event (`preview_frames`, `preview_max_side`)
- `POST /v1/3d/generations` — Hunyuan3D-2.1, TRELLIS.2, Pixal3D, Idol and FLiTo (image to 3D Gaussian splat `KHR_gaussian_splatting` / disc mesh or vertex-colored SDF mesh), base64 GLB
- `POST /v1/load-model`, `POST /v1/unload-model` — load a discovered model (or one by absolute path), free one now; `"default": true` makes the loaded model the serving default without a restart, and `"if_idle": true` on unload returns 409 `model_busy` instead of waiting on or evicting a busy or loading model; unloading the last model that transcribes also unloads the idle forced aligner and diarizer
- `POST /v1/models/rescan` — pick up downloads and drop inactive discovered models whose paths have disappeared (the app calls it after every download)
- `POST /tokenize`, `POST /detokenize`, `GET /props` — tokenizer round-trip and llama.cpp-style server props
- `GET /metrics`, `GET /metrics.json` — Prometheus + JSON (needs `--metrics`)
- `POST /v1/audio/motion` — speech to facial and head motion ([below](#live-motion))
- `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` — fetch / delete stored responses
- `POST /v1/cache/export`, `POST /v1/cache/import`, `GET /v1/cache/rdma/info`, `POST /v1/cache/rdma/{offer,accept,pull,quiesce}`, `DELETE /v1/cache/rdma/offer/{id}` — opt-in peer KV-cache transfer ([below](#kv-cache-transfer))

Every media endpoint takes `"stream": true` for SSE progress ending in a base64 `complete` payload. Image and video streams also accept `"preview": true` for a cheap JPEG on each denoise step (off by default; cached-velocity H3 video steps stay preview-less, and Mage-Flow image packs carry no Latent2RGB table). Media LoRAs use one grammar everywhere: `lora_paths` + `lora_scales`, up to 8, stacked. The paths are files on the server's disk, so only a client on the server's own machine may send them; from anyone else (LAN sharing, `--api-key`) a request carrying them is a 403.

### Qwen3-TTS voice cloning

On `POST /v1/audio/speech`, a Qwen3-TTS Base pack clones from `ref_audio` (a base64-encoded 24 kHz mono 16-bit WAV). On its own the clip sets the voice. With `ref_text`, the clip's exact transcript, the model continues the recording, so its pace and mood carry over too:

- `language` pins the spoken language: a name from the checkpoint's `talker_config.codec_language_id` (any case: `english`, `portuguese`, `spanish`, …). Omit it or send `auto` to let the model infer the language from the text, as before. Any other value, a dialect key included, returns HTTP 400. Pin it when the text could pass for a close language (Brazilian Portuguese read with Spanish phonetics).
- With `ref_text`, `ref_audio` is at most 30 seconds; without it, the voice is taken from the clip's first 30 seconds. `input`, `ref_text` and `instructions` are at most 4096 characters each.
- `ref_text` needs a pack that ships the speech tokenizer's encoder (mlx-community's Base packs do); anything else returns HTTP 400. Write what the clip says word for word. Leave it out, or send an empty string, to clone the voice alone.
- To switch between clips without a delay, send each one once with `"warm_only": true` (and its `ref_text`, if you use one). Nothing is spoken; the answer is `{"warmed":true,"cache":"miss"}`, or `"hit"` when the clip was ready already. Then send the same `ref_audio` and `ref_text` with every sentence. The server keeps the last 8 clips it used until the model unloads.
- A non-empty `ref_audio` must be a decodable WAV and the model must have a speaker encoder. Invalid base64/WAV or a missing encoder returns HTTP 400 before synthesis or SSE headers. Omit `ref_audio` (or send an empty string) to use the plain voice.
- `voice` (or `speaker`) and `instructions` are honoured or refused, never dropped. A CustomVoice pack needs `voice`, one of its `talker_config.spk_id` names (the 400 lists them); its 1.7B size also takes `instructions` as a speaking style. A VoiceDesign pack needs `instructions`, a description of the voice. A Base pack takes neither (`voice` may be absent or `default`).
- To check a reference without generating speech, send `"warm_only": true` with `ref_audio` to the same endpoint. Missing or undecodable reference audio and a missing speaker encoder return HTTP 400 instead of silently falling back. This checks reference handling, not pronunciation or accent quality.

On Metal the Base 1.7B affine 8-bit pack can generate up to eight WAV
requests together when memory permits. Each request keeps its own seed,
reference clip, progress and cancellation. A new request can use a free
slot during another answer. With `stream: true`, progress counts generated
80 ms frames and the complete event carries the WAV. PCM requests and
warm-ups follow their usual paths.

A spoken chat reply from LFM3 reuses the prefix cache, seeded or not. A
restored prefix rounds differently from one read whole, so start the server
with `--prefix-cache-entries 0` when a `seed` must repeat a take byte for byte.

### Live conversation

Connect a WebSocket to `/v1/audio/conversation?model=mlx-community/Qwen3-ASR-0.6B-8bit&language=en`. Use the registered speech recognition model's ID. Omit `language` for automatic language detection.

1. Wait for `{"type":"ready","sample_rate":16000,"frame_samples":320,...}`. Send one 20 ms binary message at a time, including silence during playback. Use signed little-endian PCM16 at 16 kHz. Send either 320 microphone samples (640 bytes) or 320 interleaved microphone and playback-reference pairs (1280 bytes). Enable device echo cancellation too. The reference helps suppress a delayed copy of the speaker signal up to 240 ms.
2. `speech.started` carries a new `turn` number and `interrupt` flag. Cancel any outstanding reply, including queued playback. Replace the draft for that turn on each `transcript.partial`. Recognition runs in a worker that re-decodes a growing speech segment. The server can skip intermediate drafts under load.
3. After 440 ms of quiet, 24 seconds of audio or a client `{"type":"commit"}`, the server emits `speech.stopped`. A short noise burst marked `discarded:true` gets no transcript. Otherwise expect `transcript.final`. Both transcript events contain `turn`, `text` and `language`. A newer onset can arrive before an older final. Keep the earlier text for context and answer the latest turn.
4. Send `{"type":"response.start","turn":1}` with that turn's number before starting chat or playback. Stream the reply with `POST /v1/chat/completions` and [Phonon speech](#phonon-speech). During a reply the microphone stays live and 120 ms of speech triggers an interruption. Send `{"type":"response.stop","turn":1}` when playback finishes or is cancelled. Stale controls are ignored.
5. Handle `type:"error"` or an API `error` object and release the microphone when closing the socket. Malformed audio or controls close the socket with code 1002. A full queue of committed turns closes it with 1013.

The WebSocket handles input, speech detection and transcription. The client owns the conversation history, response requests, cancellation and playback. The file transcription API is unchanged.

Add `&motion_model=<id>` for the listener's motion from a [motion model](#live-motion): the playback reference is the face's own voice, the microphone its partner's. Outside a reply the server sends binary messages about every 200 ms: u32 `0x4D4F0000 | flags` (flag bit 0: these frames start a new timeline), u32 frame count `K`, then `K × D` f32, all little-endian (`D` as [below](#live-motion)). The timeline restarts after `speech.started` and `response.stop`. A failure sends `{"type":"error","source":"motion",...}` and the conversation goes on; a motion model that cannot load turns motion off until the next connection. Recognition, chat, speech and motion are four models: start the server with `--max-resident-models 4` or more, or one is unloaded and loaded again each turn.

### Live motion

The Stella model itself is not published; this is the serving code only.

`POST /v1/audio/motion?model=<id>` on a `stella_gnm_motion` pack: the body is raw little-endian f32 mono PCM of the face's own voice; the response is raw f32 `[frames][D]` at the pack's rate, 15 or 30 Hz, with `X-Motion-Start` (first frame's index), `X-Motion-Frames` and `X-Motion-Fps` headers. A frame is the head rotation vector (3), gaze (2) and 121 expression values in the pack's `exp_indices` order, then what the pack's `config.json` declares: head translation x, y, z (`has_translation`) and 20 body values (`has_body`). So `D` is 126, 129 with translation, 149 with both.

| Query | Meaning |
|---|---|
| `sample_rate` | `16000` (default) or `24000` |
| `session` | Use a unique ID of up to 64 bytes per timeline. Each pack holds up to 16 unfinished timelines. At capacity a new timeline gets HTTP 503 (`server_busy`) unless the oldest has been idle for at least 30 seconds. Send `final=1` to release a slot immediately. Omit for a whole clip. |
| `reset=1` | Start the session over |
| `final=1` | Emit every frame the audio covers. Otherwise a session holds back the pack's `lookahead` (2 frames at 15 fps, 4 at 30) until it has heard past them |
| `cfg`, `steps` | Guidance 0 to 10 (default 2) and sampler steps 1 to 32 (default 6) |
| `temperature` | How lively the face is, 0 to 10 (default the model's own) |
| `affect` | Six comma-separated values |

### Fish Audio Drama 3

`POST /v1/audio/speech` accepts mlx-audio `fish_drama3` packs such as [4-bit](https://huggingface.co/mlx-community/fish-audio-drama-3-4bit),
[bf16](https://huggingface.co/mlx-community/fish-audio-drama-3-bf16) and [zealerx 4-bit](https://huggingface.co/zealerx/drama-3-mlx-4bit).
Keep the model shards, `config.json`, `tokenizer.json` and `codec.safetensors` together. Convert the original
`fish_omni` FP8 export with mlx-audio's `fish_drama3.convert` first. Review the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
before use, especially for hosted services. Use voices you have permission to reproduce.

```sh
curl http://localhost:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/fish-audio-drama-3-4bit","input":"<|speaker:0|> Ready? <|speaker:1|> [laughs] Almost.","seed":3}' \
  -o dialogue.wav
```

- `input` (or `text`) accepts speaker tags from `<|speaker:0|>` to `<|speaker:15|>` and inline cues such as `[whispers]`.
  Untagged text uses speaker 0. Leave `voice` at `default` and `speed` at 1.
- For one voice, send `ref_audio` (base64 WAV) and `ref_text` (its transcript) together. For several, send
  `"references":[{"audio":"<base64 WAV>","text":"<|speaker:0|> Good morning."},{"audio":"<base64 WAV>","text":"<|speaker:1|> Hello."}]`
  instead. Each clip can be up to 30 s, with 16 clips and 120 s total. A transcript can be up to 4096 bytes.
- WAV is mono 44.1 kHz. `response_format:"pcm"` returns raw little-endian 24 kHz mono PCM16. With `stream:true`, PCM is chunked
  and WAV uses SSE with 24 kHz PCM16 `audio` events followed by a `complete` event containing the 44.1 kHz WAV.
- `seed` defaults to 0, `temperature` to 1 (0–2), `top_p` to 0.9 (above 0 through 1) and `top_k` to 4097 (1–4097).
  `max_frames` caps each chunk at 1–1024 frames, default 1024. A frame lasts 2048 samples. Long scripts split automatically
  and carry the first and most recent completed chunks as history. Limits are 50,000 input bytes, 256 chunks and 16,384
  prompt rows per chunk including references and history. Before streaming, the server checks every chunk
  and reserves up to `max_frames` rows for each possible history turn. Reduce `max_frames` or shorten the
  references or script if this check returns HTTP 400.

### Phonon speech

`POST /v1/audio/speech` accepts a local Phonon safetensors pack. The app offers [Phonon 31M English](https://huggingface.co/gradium/phonon-31m-en). Keep `config.json`, `model.safetensors`, `tokenizer.json` and the checkpoint's `default-voice.safetensors` together. Models with a voice table use the names from their configuration instead of a voice file. Exclude GGUF alternatives when downloading.

```json
{"model":"phonon-31m-en","input":"Hello, how are you today?","stream":true,"response_format":"pcm"}
```

- Streamed PCM uses HTTP chunked transfer with signed little-endian 16-bit mono samples at 24 kHz. Queue samples as they arrive. The decoder emits 1,920 samples (80 ms) per frame. Network reads can split or combine frames.
- Phonon runs on the CPU. Each request speaks on its own thread, so requests do not wait for each other or for the GPU, and a chat keeps nearly all of its speed. Each speaker takes about 25 MB. End-to-end call capacity also depends on transcription, chat, motion and playback buffering.
- With `stream: true` and the default WAV format, SSE `audio` events contain base64 PCM in `data`, `format: "pcm16"` and `sample_rate: 24000`. The final `complete` event carries the entire WAV for compatibility. Play either the frames or the final file once.
- Without streaming, choose WAV (default) or PCM. Omit `voice` to use the checkpoint’s default speaker.
- In **Audio & Music → Voice**, select a local Phonon model to see its built-in voices or compatible speakers from [Gradium’s voice catalog](https://huggingface.co/gradium/phonon-voices). The app downloads each selected embedding on first use and saves it under `voices/<voice_id>.safetensors` in the model directory.
- The standalone API reads local files. For example, once Zoey’s embedding is installed, pass `"voice":"NbpkqMVS3CJeq2j8"` for either streamed or buffered speech. For a model with a built-in speaker table, use a `voice_name` value from its configuration. Phonon does not clone reference audio.
- `language` checks the checkpoint's language list. Provide text in the desired language, spelling out numbers and abbreviations for predictable pronunciation. `temperature` defaults to 0.3. Set it to 0 for deterministic comparisons without sampling noise. The random generator differs from Gradium's. Phonon takes no `instructions`, and `speed` only as 1.
- Run `python tests/test_phonon_tts.py <pack-directory>` with NumPy and Gradium's `ptts` installed to compare the warm local server with the CPU FP32 reference and check the audio transports.

### Supertonic speech

`POST /v1/audio/speech` on a Supertonic 3 pack. There is no published MLX pack: convert the official weights with `tests/convert_supertonic_weights.py` (its docstring has the commands) into your model directory. The weights carry the BigScience Open RAIL-M license.

- `voice` is `F1`-`F5` or `M1`-`M5` (default `F1`), `language` an ISO code (default `en`), `speed` 0.5 to 2 (default 1.05), `seed` reproducible. `ref_audio` and `instructions` are a 400.
- A buffered WAV is 44.1 kHz mono. `response_format: "pcm"` and streamed audio are 24 kHz mono PCM16; a streamed request is sent a phrase at a time.

### Ming-3.0-tts speech

`POST /v1/audio/speech` on a Ming-3.0-tts-0.5B pack answers a 44.1 kHz mono WAV. The server loads the bf16 pack (`inclusionAI/Ming-3.0-tts-0.5b`, `mlx-community/Ming-3.0-tts-0.5B-bf16`) and the affine quantized packs (`mlx-community/Ming-3.0-tts-0.5B-8bit`, `jorgepb96/Ming-3.0-tts-0.5B-4bit`). `input` takes up to 50,000 characters: long text is split by paragraph, sentence and clause, and joined with pauses.

- `voice`: a built-in voice (`US_Emma`, `UK_George`, `UK_Charlotte`, or a Chinese name). `instruction`: a description of a designed voice.
- `ref_audio` (base64 WAV, at most 20 s) clones a voice; `ref_text` is its transcript and improves the clone. French, German, Spanish, Japanese and Korean `input` needs `ref_text` to clone in that language's path.
- `language`: `fr`, `de`, `es`, `ja`, `ko`, `zh`, `en` or `auto`. Absent, these languages are detected from `input`. French numbers, dates and typography are spelled out first.
- `task` with `controls` selects the reference's other tasks: `BASIC` (`speed`, `pitch`, `volume`), `EMOTION` (`emotion`), `DIALECT` (`dialect`), `IP`, `FREEFORM`, `VOICE_DESIGN` (`style`), `MULTILINGUAL`. A field a task does not take is a named 400.
- `seed` (default 0) repeats a take while no chat runs on the server: with chat alongside, the same seed gives a different take. `pause_scale` (0 to 4) scales the pauses between fragments. Anything else is a named 400.

### Qwen-Image transparent PNG output

`POST /v1/images/generations` accepts `"transparent": true` for Qwen-Image-2.1.
It preserves the VAE's native fourth (alpha) channel in the returned PNG, including
SSE `complete` responses. Omitted or `false` keeps the existing RGB output; other
image backends return HTTP 400 when `transparent` is true.

Use the [official RGBA prompt convention](https://github.com/QwenLM/Qwen-Image-2.1#transparent-image-generation-rgba), for example:
`This is an RGBA image with transparency. A red apple. The image has alpha channel and the background is transparent.`
The option preserves generated alpha; it does not rewrite the prompt. It also applies
to `"mode":"edit"`, so an instruction such as "remove the background" returns the
edited image with its alpha channel.

## KV-cache transfer

Opt-in peer transfer moves a committed prefix-cache snapshot between `mlx-serve` instances without re-prefilling. Disabled by default: `/v1/cache/export`, `/v1/cache/import` and `/v1/cache/rdma/*` return `404`. `GET /props` advertises live support under `"cache_transfer": {"enabled": bool, "http": bool, "rdma": bool}`.

MLX text models with a prefix cache transfer (Llama, Qwen 3, Qwen 3.5 dense and MoE...): a text entry goes as per-layer K/V plus, on a hybrid, its SSM state at that length; a session export sends the session's newest RAM entry. `deepseek_v41` sends its module state (`AuxHooks.export_arrays` / `import_arrays`), with session tips on the SSD too. A model served by llama.cpp, one whose pack turns prefix reuse off (`deepseek_v4`), or one whose state holds more than K/V and SSM (`qwen4_exp`) answers `422 unsupported_model`.

- **Auth:** `--cache-transfer` admits loopback peers only (`403` from remote IPs; honors `--api-key-strict`). `--cache-transfer-key-file <path>` requires `Authorization: Bearer <key>` from any IP (including loopback), validated in constant time against a `0600` file (>= 32 bytes, owned by the server user, distinct from `--api-key`; `401` on mismatch). A peer on another machine also needs the server started with `--host 0.0.0.0`.
- **Session tagging:** passing `X-Session-Key: <id>` on chat requests tags the committed prefix-cache entry (and SSD session index) for bodyless session export; untrusted remote peers cannot tag sessions.
- **Cache groups:** `X-Cache-Group: <id>` partitions the prefix cache for that request — entries committed under one group never restore into another (they miss, they are not evicted), and requests sharing a group share hits. An RL trainer pins it to a policy epoch + rollout group so a hot weight reload's rollouts keep their hits across reloads while stale-group entries can never be restored. `0` (absent) is the shared namespace.

### HTTP transport

1. **Export (`POST /v1/cache/export`):** returns `200 application/octet-stream` carrying a length-checked binary wire envelope (64-bit Wyhash checksum, background weight `pack_identity`, model layout, settings, and quant config) plus response headers `X-Cache-Tokens` (tokens in the exported entry) and `X-Cache-Import-Peak` (planned destination peak bytes). The request body is an optional JSON object, or empty:
   - `{"messages": [...], "tools"?: [...], ...}` (the chat fields) exports the longest matching RAM prefix of that prompt.
   - `{"session_key": "<id>"}`, or no `messages` and an `X-Session-Key` header, exports that session's latest tip (including a 2-member boundary + decode-tail bundle when present, or restored from `--prefix-cache-disk`). A request that names neither `messages` nor a session is `400`.
   - `"model"` (or `?model=<id>`) picks the model; `"deadline_ms"` bounds export time (`408` if exceeded). `session_key` falls back to `X-Session-Key` and `deadline_ms` to `X-Cache-Deadline-Ms` when the body omits it; the body wins when both are present.
   - `POST /v1/chat/completions` ignores `X-Cache-Export`: it always generates.
2. **Import (`POST /v1/cache/import`):** accepts the `application/octet-stream` body (optional `?model=<id>` query parameter, optional `X-Cache-Deadline-Ms`, optional `X-Cache-Import-Peak` checked before allocating the request body). Transfer bodies are capped at 4 GiB (`413 cache_transfer_too_large`) and bounded by a 4 GiB in-flight byte budget (`503 cache_import_busy` / `cache_import_peak_no_memory`).

| Status | `error.reason` | Meaning |
|---|---|---|
| `400` | `bad_envelope`, `unknown_version`, `truncated_body`, `bad_dtype`, `bad_shape`, `bad_offsets`, `bad_checksum`, `bad_quant_config`, `cache_import_peak_invalid` | Corrupt wire payload or malformed header |
| `404` | `session_not_found` | No matching RAM or SSD entry to export |
| `408` | — | `deadline_ms` or `X-Cache-Deadline-Ms` expired before export/import completed |
| `409` | `transfer_unsupported`, `identity_pending`, `stale`, `commit_declined` | Pack weight hash failed (unreadable model path, or `MLX_SERVE_KERNEL_DIR` set), the hash is still running, or the destination already holds a newer/identical entry |
| `413` | `cache_transfer_too_large` | Snapshot exceeds the 4 GiB transfer limit |
| `422` | `unsupported_model` | The model cannot transfer (another engine serves it, or its pack turns prefix reuse off) |
| `422` | `layout_key`, `pack_identity`, `settings`, `quant_config`, `import_plan`, `import_arrays`, `describe_mismatch` | Incompatible model weights, layout, settings, or KV quantization |
| `503` | `cache_import_busy`, `cache_import_peak_no_memory`, `cache_export_no_memory`, `cache_import_no_memory` | Transfer byte budget full or insufficient GPU/RAM headroom |

### macOS Thunderbolt 5 RDMA transport

On macOS 26.2+ with Thunderbolt 5 RDMA (`rdma_ctl enable`), `mlx-serve` loads `librdma.dylib` lazily via `dlopen` (zero link-time dependency; `cache_transfer.rdma` stays `false` when unavailable). Transfer uses two-sided `IBV_QPT_UC` SEND/RECV over a pre-registered 4 MiB staging ring per directional QP (credit-paced 512 KiB x 4 window), carrying the exact same wire envelope verified by Wyhash on import. `mlx-serve` makes no outbound connections; an external coordinator mediates the control plane:

- `GET /v1/cache/rdma/info` — returns `available`, `protocol` (`"uc_ring_v1"`), `distributed_active`, `server_version`, and available `devices` (e.g. `["rdma_en2"]`).
- `POST /v1/cache/rdma/offer` — body `{"session_key", "peer_id", "rdma_dev", "model"?, "expires_ms"?}`; exports and pins the session snapshot, returning `transfer_id`, `server_version`, `byte_len`, `import_peak`, `token_count`, `qp_mode` (`"accept"` or `"persistent"`), and local `gid`/`qpn`/`psn`.
- `POST /v1/cache/rdma/accept` — body `{"peer_id", "rdma_dev", "peer_gid"?, "peer_qpn"?, "peer_psn"?, "peer_lid"?, "transfer_id"?, "reset"?}`; transitions the directional UC QP `INIT -> RTR -> RTS` (pass `reset: true` without peer info on source to recreate an INIT sender QP; pass `transfer_id` on source to arm that pinned offer).
- `POST /v1/cache/rdma/pull` — body `{"transfer_id", "peer_id", "rdma_dev", "model"?, "deadline_ms"?, "offer"}`; checks `offer.server_version` (`409 version_mismatch`), `import_peak` headroom (`400 import_no_room`), QP identity (`409 qp_reset`), and single-use `transfer_id` (`409 duplicate`) before pulling over TB5 and committing into the hot prefix cache.
- `DELETE /v1/cache/rdma/offer/{id}?clean=1|0` — `clean=1` unpins and frees immediately; `clean=0` stops the responder and quarantines the buffer until `expires_ms` (reclaimed by a 1 s background sweep).
- `POST /v1/cache/rdma/quiesce` — drains active offers and tears down all RDMA QPs and device handles cleanly.

`offer`, `accept`, and `pull` return `503 rdma_distributed_active` while a `--dist` JACCL cluster is active (`info`, `DELETE`, and `quiesce` remain available).
