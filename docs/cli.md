[English](cli.md) · [简体中文](zh-CN/cli.md)

# CLI & server flags

## Ollama-style commands

```bash
mlx-serve run gemma4        # downloads Gemma 4 E4B (4-bit), serves it, chats right in your terminal
mlx-serve pull qwen3.6:27b  # just download (resumable, straight from Hugging Face)
mlx-serve list              # what's on disk
mlx-serve serve             # serve everything you've pulled — models load on demand by name
mlx-serve launch claude     # configure + launch a coding agent CLI against the local server
mlx-serve plugin new toy    # start a plugin from the plugin kit (--media, --quant, --engine; also: check, fixture, install)
```

Downloads come from Hugging Face. Behind a mirror, `HF_ENDPOINT=https://hf-mirror.com` (any hub URL) moves `pull`,
`run` and the server's own downloads to it; `HF_TOKEN`, for gated repos, is sent to that hub.

Outside plugins (dylibs built with the plugin kit, [plugins.md](plugins.md)) load from `~/.mlx-serve/plugins/` when
`~/.mlx-serve/plugins.json` says `"enabled": true`; `--no-plugins` turns them off for one run.

`launch` supports claude, pi, omp, opencode, codex, hermes, aider, fx, grok, and zcode. It reads the running server's model list and real context window, writes the agent's config into a dedicated `~/.mlx-serve/<agent>/` folder (never your real agent config), and starts the agent; codex keeps its settings as `-c` overrides over your own Codex home and gets one written file, `~/.mlx-serve/codex/model-instructions.md`, a current tool-contract prompt for local models (`MLX_SERVE_CODEX_MODEL_INSTRUCTIONS=off` drops the override). If the server is down it starts the MLX Core app first. `--model <id>` picks a model, `--api-key <key>` (or `MLX_SERVE_API_KEY`) is the server's `--api-key`, sent on the model list and written into the agent's config, `--print` shows the launch script instead of running, and anything after `--` goes to the agent (`mlx-serve launch codex -- resume`). Full per-agent detail in [integrations.md](integrations.md).

Short names, `org/repo` HuggingFace ids, and `name:tag` all work. Models land in a shared `~/.mlx-serve/models` store the MLX-Serve app uses too.

## Preparing a pack for each tensor rank

`mlx-serve dist-cut <model_dir> (--in-place | --out <dir>) --rank R --size N [--stages]` cuts a pack for one
tensor rank, one safetensors file at a time. Use `--out <dir>` to write the rank's pack to a new
or empty directory outside the source and leave the source untouched. The parent must exist.
`--in-place` rewrites the pack's files. **Run it on a copy.** Rerun the same command to resume.
A cut copy pairs with a whole copy of the same pack, so you can cut one Mac at a time.
Use each Mac's own rank (starting at 0) and the same size and stage setting across Macs.
`--stages` cuts the DSpark stages and requires them to split at load. Engram tables and
vocabulary heads stay whole. A cut copy loads only as its own rank on the built-in `--dist tensor` split.

## Driving the server directly

What you want for scripts, launchd, or a headless Mac:

```bash
# one model, pinned for the life of the process
mlx-serve --model ~/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit --serve --port 11234

# a whole folder, every model loaded on demand by name
# (this is exactly what `mlx-serve serve` and the app do)
mlx-serve --serve --model-dir ~/.mlx-serve/models

# GGUF takes the same flags; the server detects it and routes to the embedded llama.cpp
mlx-serve --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --serve
```

`mlx-serve --help` lists every flag. Defaults are `--host 127.0.0.1 --port 11234`: the server answers this machine only, and `--host 0.0.0.0` lets other devices and containers connect.

## One-shot, without a server

```bash
mlx-serve --model /path/to/model --prompt "What is 2+2?"
```

## CLI options

A size flag (`N{KB,MB,GB}`) counts in powers of 1024: a bare `N` is GB, `NB` is bytes.

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | none (serve: every model in `~/.mlx-serve/models`) | Path to the model directory or a `.gguf` file |
| `--api-key-file PATH` | none | Read the key from a file instead of argv or the environment (root/system daemons): the file must be a regular file owned by the server's user, mode 0600, non-empty and at most 4095 bytes after trimming; a bad file stops the launch. Give one of `--api-key`, `--api-key-env`, `--api-key-file` |
| `--lora SPEC` | off | Apply a LoRA adapter to the model: a directory holding `adapter_config.json` beside `adapter_model.safetensors` (Hugging Face PEFT) or `adapters.safetensors` (mlx-lm), or the safetensors file itself. A trailing `:SCALE` overrides the adapter's own scale (PEFT `lora_alpha / r`, mlx-lm `lora_parameters.scale`). Served on Inkling 2 (`thinkingmachines/Inkling-2-Mini`), dense `qwen3_5` packs (affine, `mxfp4`/`nvfp4`/`mxfp8`, bf16, Prism), resident Ling 3.0 (`bailing_hybrid`) packs, and `gemma4` packs (dense and 26B-A4B shared MLP/PLE), where routed experts and the router are not targets; any other pack is refused by name before a weight is read. Inkling 2 folds a dense bf16 target at load (no decode cost; a quantized target must come through `--lora-module`); `qwen3_5`, `bailing_hybrid`, and `gemma4` serve it unfused, so a 2-bit pack keeps a delta smaller than its step, and an adapted model makes no row-exact claim (speculative decoding stays greedy-correct, not byte-equal to serial decode). A module no projection of the pack takes fails the load |
| `--lora-module ALIAS=SPEC` | off (repeatable) | Serve an adapter as its own model named `ALIAS` beside the base — one resident base model, each alias its own request-time adapter (vLLM-style). Request `"model": "ALIAS"`; aliases appear in `/v1/models`. Same `SPEC[:SCALE]` shape as `--lora`. An adapter's requests reuse only that adapter's KV prefix cache entries, and skip speculative decoding |
| `--glp FILE` | off | Steer the model with a GLP control vector ([spec](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md)): a GGUF v3 file of per-layer unit directions, `direction.N` for layer `N`, project mode, so a request naming `<model>+glp` runs `h <- h - alpha (h . d) d` at each steered layer (the plain name stays stock) ([api.md](api.md#glp-control-vector)). Served on `qwen4_exp` packs (Qwen3.8-Flash-Next, Qwen4, Qwen4-MoE) at `residual_stream_post_layer` and on DeepSeek-V4.1 at `hc_fold_pre_engram`; needs `--model`. A file the reader cannot apply as written (mode, hook, rank, version, a non-unit or corrupt direction) stops the launch; a vector of another width or past the model's depth, a model whose plugin takes no vector, and every engine beside MLX are refused at the load, each by name: never served unsteered. A vector keeps its own SSD cache namespace |
| `--glp-alpha X` | the file's `glp.alpha_default` | Strength of `--glp`: 1.0 removes the component exactly, 0 is the stock model bit for bit. Needs `--glp` |
| `--serve` | on unless `--prompt` | Start the HTTP server (implied; kept for older scripts) |
| `--host ADDR` | `127.0.0.1` | Bind address: an IPv4 address or `localhost`. The default answers this machine only; `0.0.0.0` answers every interface (add `--api-key` on a network you do not trust) |
| `--port N` | `11234` | Port for the HTTP server |
| `--prompt TEXT` | none | Run one prompt offline and exit (no server) |
| `--max-tokens N` | `100` | Maximum tokens to generate |
| `--temp F` | `0.0` | Sampling temperature (0 = greedy). Serve mode: the default for requests that omit `temperature` (otherwise the model's `generation_config.json`, then 1.0) |
| `--thinking-temp F` | none | Serve-mode sampling temperature inside thinking blocks (`--temp` / `temperature` applies to the answer; `[0, 2]`) |
| `--ctx-size N` | auto | Context window size, prompt + reply (auto = the largest the model serves under the GPU ceiling, `--gpu-ceiling-gib` / `--memory-preset` included, less the OS reserve). Above a model's limit it is clamped with a warning naming both numbers; a per-model `ctx_size` above it refuses that load. `/v1/models` shows each model's served context, and a longer prompt is a 400 before any prefill |
| `--embedding-max-length N` | auto | Per-input token ceiling for `/v1/embeddings` (auto = the model's declared window; over-limit inputs get a 400, never silent truncation) |
| `--timeout N` | `300` | Stall timeout — seconds *without a new token* (a request that keeps producing never times out); `0` = none |
| `--reasoning-budget N` | `-1` | Thinking token budget (`-1` = unlimited, `0` = no thinking) |
| `--no-vision` | off | Disable vision encoder even if model supports it |
| `--pld` / `--no-pld` | on | Prompt Lookup Decoding (model-agnostic spec-decode) |
| `--pld-draft-len N` | `5` | Max draft tokens per PLD step |
| `--pld-key-len N` | `3` | N-gram match key length for PLD |
| `--drafter DIR` | none | Speculative-decoding drafter checkpoint: a Gemma 4 assistant or a DFlash draft companion. Models that ship a `drafter/` subdir (Muse-Glimmer builds) load theirs automatically |
| `--no-drafter` | off | Never load a drafter, including one shipped inside the checkpoint |
| `--no-batched-decode` | off | Decode one request at a time per model, each on the serial single-slot path: greedy output is deterministic however many clients arrive together (throughput trades away) |
| `--draft-block-size N` | auto | Drafts per round for the drafter (auto-sized to what this Mac's verify path can use) |
| `--no-mtp` / `--mtp` | on when a head is loaded (Metal, CUDA) | Disable the native MTP head; `--mtp` turns it on where it is off by default (Vulkan). Dense and MoE alike |
| `--mtp-min-depth N` | `1` | Minimum MTP draft depth (1..8); lifts the automatic cap if needed |
| `--mtp-max-depth N` | auto | Maximum MTP draft depth (1..8); every planner choice stays within the bounds. Equal min/max pins the depth. `--mtp-depth` is the old spelling of this flag. Native head count and remaining tokens can shorten a round. |
| `--mtp-greedy-tail` | off | Sampled requests draft only the first MTP token by sampling, later ones by argmax; pairs with `--mtp-typical`. A model's `mtp_greedy_tail` in `model-settings.json` outranks it |
| `--mtp-history-window N` | full; `8192` past 128K on QSA models (Qwen4) | Prompts past 16K tokens only build MTP head history for the last N tokens; `0` forces full history (windowing costs acceptance on stock Qwen heads) |
| `--mtp-head-kv-quant` | off | Quantize the Qwen4 MTP head's own KV cache with `--kv-quant` (default keeps dense bf16 KV) |
| `--dspark` | off | DeepSeek V4's own block-parallel draft stages (~11 GB on top of the model). DeepSeek-V4.1 runs the stages its pack ships unless `--no-mtp` |
| `--no-splash` | Splash on | Keep MLX models on MLX. By default, on M3+ with macOS 26.4+, a supported model with its DFlash2 draft on disk runs on [Splash](api.md#splash-and-mlx) |
| `--ane` | off | Serve dense qwen3_5, Qwen3, and muse_glimmer MLX packs on the Neural Engine instead of the GPU, contexts up to 64K (a model's `"ane"` in `model-settings.json` wins); the first load on a Mac compiles its programs (minutes, then cached) |
| `--ane-slots N` | `1` | Requests each Neural Engine model runs at once (1..4); slots share the weights, each adds its own KV and state |
| `--w8a8` / `--no-w8a8` | on with an M5-class GPU and 64 GiB RAM, else off | Image, video, music and 3D models (Krea, Qwen-Image, MageFlow, FLUX.2 klein, LTX, MiniMax-H3, ACE-Step, Music 3, Hunyuan3D) run their transformer linears and, at head_dim 128, attention as rotated int8 x int8 on the Neural Accelerators: faster, slightly lossy, and the int8 copy replaces the packed weights (a 4-bit pack holds more memory, a bf16 pack half). `--w8a8` opts in on a smaller Mac, `--no-w8a8` keeps the packed weights |
| `--prefill-chunk N` | `8192` | Max tokens forwarded per prefill chunk (auto-capped further per model); lower it to cut prefill peak memory |
| `--no-decode-attn-quant` | on | Disable the decode-only requant of dense bf16 attention weights (the "Fast decode for bf16-attention models" toggle) |
| `--ple-gpu` / `--no-ple-gpu` | auto | Qwen3.8-Flash-Next and Qwen4 packs with an n-gram table. Auto uses GPU gather when the table fits alongside working memory and up to 256K context. GPU prioritizes the table subject to device and memory limits. Host reads mapped rows on demand. DeepSeek V4.1 Engram is independent. |
| `--qwen4-w8a8` / `--qwen4-w8a8=experts` | off | Lossy int8 × int8 prefill on M5-class GPUs for affine Qwen4-35B-A3B. Single-sequence chunks of at least 256 tokens use rotated int8 attention, GDN and shared expert projections (+1.31 GiB). `=experts` also accelerates routed experts at 2,048 tokens (+31.43 GiB total). Decode keeps the original weights, but the changed prompt state can change answers. Each mode has its own disk cache. A model’s `qwen4_w8a8` in `model-settings.json` (`off`, `linears`, `experts`) overrides the launch flag. `int8_prefill: false` still disables both. `/v1/models` reports the loaded mode in `meta.qwen4_w8a8`. |
| `--kv-quant {off,4,8,sym8gs16}` | off | KV-cache quantization (MLX path): `4`/`8` = affine (gs=64), `sym8gs16` (aliases `sym8`, `sym_i8`) = symmetric INT8 (gs=16, fp16 scales, 9/16 of dense bf16) |
| `--kv-offload-ssd` | off | Exact BF16 SSD KV-offload for Qwen4 QSA models: spills cold uncompressed BF16 KV blocks past the 4,096-token resident tail (`~20 KiB/tok`, `~2 GiB` per 100K tokens on 35B; `~4 KiB/tok` on 0.8B) to an unlinked `F_NOCACHE` file under `TMPDIR` (or `/tmp`), paired with a RAM-scaled decode host cache (`128–1024 MiB`). Keeps unified memory flat across long contexts on memory-constrained Macs; trades lower decode throughput and extra SSD reads relative to resident KV. Enforces a 2 GiB free-space floor (spilling aborts the request with an error if free space drops below `2 GiB + spill_bytes`). Cached prefix-cache entries retain their unlinked spill files on disk until evicted, `--prefix-cache-entries 0`, or server exit. Solo MTP decode runs as speculative verify and defers spilling until the next prefill or plain decode step (pass `--no-mtp` to spill during long solo decodes). Incompatible with `--kv-quant` |
| `--ablation-profiles DIR` / `--ablation-key-file PATH` | off | Per-request directional ablation ([api.md](api.md#directional-ablation)): both or neither. The key file must be owned by the server's user, mode 0600, at least 32 bytes; a bad file or profiles directory stops the launch, a bad profile is refused by name |
| `--kv-attn-mode {auto,dense,fused}` | auto | Decode read path for quantized KV: `fused` reads the packed cache in place, `auto` engages it from 8K prompt tokens (only when `--kv-quant` is on; per-request `kv_attn_mode` overrides) |
| `--int8-qk` | off | Lossy, NAX GPUs (M5-class and later) only: the causal head-dim-256 prefill attention of dense Qwen 3.5/3.6/3.8 models multiplies int8 Q and K (K with its per-head mean removed), P and V stay half. Flat at 8k tokens, +3% at 32k, +7% at 64k, +14% at 128k on an M5 Ultra (256 GB). Details in [performance.md](performance.md#int8-qk-prefill-attention-nax-gpus) |
| `--lm-head-mxfp8` / `--no-lm-head-mxfp8` | on for quantized Flash Next packs on integrated CUDA | Lossy: a dense bf16 `lm_head` is quantized to MXFP8 (group 32) at load, byte-identical to vLLM's `VLLM_MXFP8_LM_HEAD=1`, and the bf16 copy freed; the head reads half the bytes per token (Flash Next FP4 on a DGX Spark: ~8% faster decode, +0.06% perplexity). On by default only where it was measured: Flash Next (`qwen4_exp`) on an integrated NVIDIA GPU (DGX Spark), when the pack is quantized but its head is dense; other models, bf16 packs, discrete GPUs and Macs opt in. A model's `lm_head_mxfp8` in `model-settings.json` wins; a quantized or tied head is declined by name (`[lm-head]`) when asked for |
| `--llama-kv-quant {off,q8,q4}` | off | KV-cache quantization for GGUF (llama.cpp path) |
| `--llama-cache-entries N` | `4` | llama.cpp sequences per model: requests decoded together in one batch, each keeping its prompt KV warm; each holds a full `--ctx-size` of KV from load |
| `--llama-mtp-drafts N` | `2` | Draft tokens per MTP round for a GGUF with an MTP head (its own, or an `mtp-*.gguf` beside it); drafts only while one request decodes; `0` = off |
| `--llama-ubatch N` | libllama's 512 | llama.cpp prefill batch in tokens; 1024-2048 prefill faster, mostly on MoE, for more scratch memory |
| `--tokenize-cache-entries N` | `4` | Chat-template + tokenize cache size |
| `--max-concurrent N` | `1` | Sizes the request queue (N + 32 wait before a new one blocks) and caps how many decoders a long prefill admits a newcomer beside; concurrent requests batch-decode either way. On [Splash](api.md#splash-and-mlx), when given: how many requests run at once (1 to 64), the others waiting for one to finish |
| `--prefill-decode-share S` | `0.25` | Wall-time fraction (0..0.9) decoding streams keep during another request's prefill; the prefill runs 1024-token chunks meanwhile and admits small newcomers at its chunk boundaries (`X-MLX-Priority: high` requests from this machine up to 8192 uncached tokens). `0` = the old schedule. |
| `--prefix-cache-entries N` | `32` | Shared-prefix KV cache entry cap (`0` disables prefix reuse) |
| `--prefix-cache-mem N{KB,MB,GB}` | `2 GB`, or one session at the working context on hybrid (Qwen3.5+, GLM-5.3-Flash, Nemotron-H, LFM2, Ling), sliding-ring (Laguna, gpt-oss, Gemma 4) and qwen4_exp models when larger | Shared-prefix KV cache memory cap. A model's `prefix_cache_mem` in `model-settings.json` outranks it and applies to a loaded model without a restart |
| `--prefix-cache-disk N{MB,GB}` | off | SSD tier: prefixes survive restarts (11K-token restart TTFT 5.9 s → 0.7 s). One server per model uses it: a second one runs without it. Models no server holds share one more N between them, oldest removed first |
| `--prefix-cache-valkey ENDPOINT` | off | Remote Valkey/Redis tier (`host[:port]` or `valkey://[[user]:pass@]host[:port][?ttl=s]`): shares committed prefix snapshots across hosts over RESP2 (`MLX_SERVE_VALKEY_PASSWORD` keeps passwords out of `argv`). Trusted networks only: anyone who can write to that Valkey decides the K/V tensors the model computes with (Wyhash checks for corruption, not forgery), and plain TCP sends the password, token IDs, and conversation K/V cache in the clear (`rediss://` TLS is rejected rather than downgraded). An entry over 512 MiB needs the server's `proto-max-bulk-len` raised, else it stays local |
| `--prefix-cache-valkey-namespace PREFIX` | `mlx-serve` | Key namespace prefix in Valkey (`<PREFIX>:kv:v1:...`) to isolate servers or clusters sharing one Valkey instance |
| `--cache-transfer` | off | Opt-in peer KV-cache export/import over HTTP and macOS Thunderbolt 5 RDMA ([api.md](api.md#kv-cache-transfer)) for loopback peers only; respects `--api-key-strict` |
| `--cache-transfer-key-file PATH` | off | Opt-in peer KV-cache transfer from any IP via `Authorization: Bearer <key>` ([api.md](api.md#kv-cache-transfer)). Same file rules as `--ablation-key-file` (owner, mode 0600, at least 32 bytes), must differ from `--api-key`, never loopback-exempt. Another machine also needs `--host 0.0.0.0` |
| `--shutdown-persist-secs N` | `45` | On SIGTERM, finish writing the SSD-tier slices not yet on disk for at most N seconds, then exit; 0 disables. Under launchd, set `ExitTimeOut` above it |
| `--metrics` | off | Prometheus `/metrics` + live dashboard panel on `/` |
| `--strict-model-ids` | off | A `model` this server does not serve is a 404 `model_not_found` (Anthropic `not_found_error` on `/v1/messages`, Ollama `{"error"}` on `/api/`) instead of the default model's answer; an omitted `model`, `"mlx-serve"` and Model Settings aliases still mean the default |
| `--api-key KEY` | none | Require a key for non-localhost requests (localhost stays open, except through a reverse proxy that sends `X-Forwarded-For` or a similar header); it does not open the port, `--host` does |
| `--allow-origins <origin,...\|*>` | local pages | Web pages that may call the server from a browser, besides pages on this machine and pages the server serves under an IP address or local name, e.g. `https://chat.example.com,app://obsidian.md`. `null` allows `file://` pages, `*` any page. Other clients are unaffected |
| `--lan-share <all\|id,...>` | off | Share the listed models (or all) with your local network over Bonjour — only inference is exposed, model management stays host-local. Binds `0.0.0.0` unless `--host` says otherwise |
| `--lan-discover` | off | Discover models other Macs share: they appear in `/v1/models` as `model@peer` and requests proxy to that Mac |
| `--lan-name NAME` | hostname | The Bonjour name other Macs see |
| `--dist pipeline\|tensor` | off | Serve `--dist-model` across this Mac and a second one over Thunderbolt 5 RDMA: `pipeline` gives each Mac a run of layers (Qwen3.8-Flash-Next, DeepSeek-V4.1), `tensor` gives each half of every MoE expert (Flash Next; DeepSeek-V4.1 its attention heads too); with a MiniMax-H3 pack each video step's rows are split instead, when that is faster. The other Mac runs `mlx-serve worker --coordinator IP:PORT --device rdma_enX` and finds the same model in its own library. On macOS the worker needs Local Network access (Privacy & Security): a worker started from an ssh shell can run for hours before macOS re-checks the connection and drops it, so start it from launchd or the app |
| `--dist-model PATH` | `--model` | The model the two Macs serve together |
| `--dist-coordinator IP:PORT` | none | This Mac's address the worker dials |
| `--dist-device rdma_enX` | none | The RDMA port facing the worker (`ibv_devinfo`); `rdma_en3+rdma_en4` uses two cables to it (messages from 512 KB up are split across them). Port k on each Mac is one end of cable k, every Mac names the same number of cables (the worker's `--device` too), and each port needs an IPv4 address on a subnet of its own. This is not checked across Macs: a different count or cable order on the other Mac hangs the first message of 512 KB or more |
| `--dist-split N` | by free memory | Pipeline: layers kept on this Mac, on a full-attention boundary |
| `--model-dir PATH` | none | Discover and serve every model in a folder (LRU resident set). Repeatable — folders merge first-wins |
| `--gpu-ceiling-gib N` | the machine's | Plan every memory bill (load, context, a streamed expert bank) as if the GPU's working set were N GiB, 4 to 4096: serve as a smaller Mac would. Never above this Mac's own Metal working set: a larger value plans with the Mac's, with one warning naming both numbers. It wins over `MLX_SERVE_GPU_CEILING_MB` |
| `--memory-preset m5-96\|m5-128\|m5-256` | none | `--gpu-ceiling-gib` for a named Mac, its RAM less 16 GiB: `m5-96` = 80, `m5-128` = 112, `m5-256` = 240. Give it or `--gpu-ceiling-gib`, not both. It sets the ceiling only, never the model: any model runs under any preset |
| `--max-resident-mem N{MB,GB}` | auto | Summed memory cap across loaded models; decides whether a model may load at all (auto = the GPU working-set limit, `0` disables) |
| `--max-resident-models N` | `3` | How many models stay loaded at once (LRU-evicted; a model with `keep_resident` in `model-settings.json` is never picked) |
| `--idle-evict-secs N` | off | Unload models nobody is using after this many idle seconds (never a `keep_resident` model) |
| `--no-warmup-eager` | off | Skip the eager warmup at boot and the warm-up a build owes a model the first time it loads it (the first prompts then compile its Metal kernels) |
| `--warmup-full` | off | Compile a model's Metal kernels before it reports ready: the first time a build loads a model it serves itself a ladder of prompt sizes first (seconds to a minute, that one load only). **Strongly recommended when benchmarking.** Without it the model is ready at once, a short warm-up runs when the server is idle, and the first long prompts still compile |
| `--skip-mem-preflight` | off | Skip the free-RAM pre-flight on load (the cap above is checked first, and still applies). Either way, a load that would not fit in free RAM first unloads idle models when that makes it fit |
| `--no-tool-autocorrect` | off | Turn off schema-driven repair of model-emitted tool arguments |
| `--log-level` | `info` | Log level (error, warn, info, debug). Request and reply text is logged at debug only; `MLX_SERVE_DIAG=log-trace` adds stream chunks and polling routes |
| `--log-file PATH` | `~/.mlx-serve/logs/mlx-serve-<port>.log` | Where the server log goes (`off` disables) |

### DeepSeek-V4.1 EXL3 pack per memory preset

Recommendations, not requirements: any pack runs under any preset. Each is the highest-bpw branch of
`OpensourceWTF/DeepSeek-V4.1-Flash-1017-streaming-repack-exl3` that serves a 1,048,576-token context
(`--ctx-size 1048576`) under the preset's ceiling at a usable decode speed. Without `--ctx-size` the streamed bank
serves the context it was sized for (262,144 tokens when the ceiling holds it).

| Preset | Recommended pack | Why |
|---|---|---|
| `m5-256` | 2.68bpw | Serves 1M (220 GB peak) and decodes 84 tok/s. 2.81bpw also fits (228 GB) at the same speed |
| `m5-128` | 2.25bpw | Serves 1M (156 / 212 slot rows, prompt / decode; 99.6 GB peak) and decodes 43.88 tok/s. 1.68bpw decodes 45.70 at more than twice the KLD; no pack reaches 50 tok/s here |
| `m5-96` | 1.68bpw | Serves 1M (61 GB peak) at 53 tok/s. 2.25bpw also fits but decodes 31 tok/s |

Decode is the standard 16K cell, greedy, the mean of three prompts. The `m5-128` numbers are the M5 Max 128 GB's own;
`m5-96` and `m5-256` were measured on an M5 Ultra under the preset's ceiling.
