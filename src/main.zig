const depth_bounds = @import("engines/mlx/spec/mtp_depth_bounds.zig");
const std = @import("std");
const mlx_engine = @import("host/engines/mlx.zig");
const KVQuantConfig = @import("sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const LoadParams = @import("host/gpu_thread/params.zig").LoadParams;
const err_name = @import("sdk/util/err_name.zig");
pub const env = @import("env.zig");
const crt = @import("sdk/util/crt.zig");
const build_options = @import("build_options");
pub const mlx = @import("mlx/ffi.zig");
const mtp_acceptance = @import("sdk/spec/mtp_acceptance.zig");
pub const io_util = @import("sdk/util/io_util.zig");
const mlx_gguf = @import("sdk/quant/gguf/claim.zig");
const model_mod = @import("sdk/config/model.zig");
const tokenizer_mod = @import("sdk/tokenizer/tokenizer.zig");
comptime {
    // The plugins' host surface: plugin_host.zig's list, every name re-exported here.
    @import("plugin_host_check.zig").reexports(@This());
}
const model_discovery = @import("host/registry/discovery.zig");
const gguf_meta = @import("sdk/quant/gguf/engine_pick.zig");
const model_registry_mod = @import("host/registry/registry.zig");
const drafter_mod = @import("plugins/gemma4/assistant_drafter.zig");
const mtp_mod = @import("sdk/spec/mtp/mtp.zig");
const chat_mod = @import("host/chat/chat.zig");
const server_mod = @import("host/http/server.zig");
const memory_ceiling = @import("host/registry/memory_ceiling.zig");
const ablation_api = @import("host/api/ablation.zig");
const launchSsmCheckpointStride = @import("engines/mlx/admission/hot_cache_plan.zig").launchSsmCheckpointStride;
const profilePrefixCacheMem = @import("engines/mlx/admission/hot_cache_plan.zig").profilePrefixCacheMem;
const ane_lm = @import("engines/ane/lm.zig");
const status = @import("host/status.zig");
const model_settings_mod = @import("host/registry/model_settings.zig");
const engines_served = @import("host/engines/served.zig");
const engines_prompt = @import("host/engines/prompt.zig");
const abi_engine = @import("abi/engine.zig");
const cpu_state_mod = @import("host/registry/cpu_state.zig");
const llama_load = @import("engines/llama/load.zig");
const llama_policy = @import("engines/llama/policy.zig");
const gen_mod = @import("host/media_jobs/gen.zig");
const cli_mod = @import("host/cli/cli.zig");
const keyfile = @import("host/keyfile.zig");
const lora_stack = @import("sdk/weights/lora.zig");
const glp_stack = @import("sdk/weights/glp.zig");

// codesign names an executable after its embedded Info.plist; without one it makes up a new name for
// every build, and the Neural Engine keeps compiled programs per signing name: each app update
// recompiled every model on it.
const info_plist = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n" ++
    "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n" ++
    "<plist version=\"1.0\"><dict><key>CFBundleIdentifier</key><string>com.dalcu.mlx-core.mlx-serve</string>" ++
    "<key>CFBundleName</key><string>mlx-serve</string></dict></plist>\n").*;
comptime {
    if (@import("builtin").os.tag == .macos) @export(&info_plist, .{ .name = "mlx_serve_info_plist", .section = "__TEXT,__info_plist" });
}
const launch_mod = @import("host/launch/launch.zig");
pub const log = @import("sdk/util/log.zig");
const metrics_mod = @import("host/metrics/metrics.zig");
const version_mod = @import("version.zig");
const ane_mod = @import("sdk/ane/offload.zig");
const ple_gpu = @import("plugins/qwen4_exp/ple_gpu.zig");

pub const VERSION: []const u8 = build_options.version;
const display_version = @import("cli_version").value;

// ggml runtime version (llama.cpp), linked into the macOS exe. Referenced only
// by the `--version` report, which runs before any engine init.
extern "c" fn ggml_version() [*:0]const u8;
extern "c" fn ggml_commit() [*:0]const u8;

// The embedded llama.cpp engine links on macOS, Linux and Windows builds (llama_engine);
// elsewhere the stub engine replaces it, so the libllama symbols above are
// not referenced and `--version` reports these placeholders instead.
fn ggmlEngineVersion() []const u8 {
    if (comptime !build_options.llama_engine) return "unavailable (no embedded llama.cpp)";
    return std.mem.span(ggml_version());
}
fn ggmlEngineCommit() []const u8 {
    if (comptime !build_options.llama_engine) return "";
    return std.mem.span(ggml_commit());
}

// GGUF file-format version — the compiled `GGUF_VERSION` in
// lib/llama/include/gguf.h. Keep in sync if a llama.cpp bump changes it.
const GGUF_FORMAT_VERSION = "3";

const DEFAULT_MODEL_DIR = ""; // pass --model <path> to specify

// --mlx-gguf: opt-in, experimental. Lets src/sdk/quant/gguf claim the GGUFs it
// supports; off, every .gguf goes to llama.cpp.
var mlx_gguf_enabled: bool = false;
// `--ane-prefill`: opt-in ANE prefill-MLP offload (qwen3_5-family dense MLP,
// lossy int8/fp16). File-level so the headless serve path
// reads the same flag (the runHeadlessServe flag-eater class).
var ane_prefill: bool = false;
// `--ane-slots`: requests each model on the Neural Engine runs at once (`--ane` is `server_mod.launch().ane`).
var ane_slots: u32 = 1;
// Pre-fault weights and pre-compile kernels at load: on by default, `--no-warmup-eager` opts out (minimal-footprint
// deployments). `--warmup-full`: a build's first load of a model serves its whole warm plan before it reports ready.
// File-level for the same reason.
var warmup_eager: bool = true;
var warmup_full: bool = false;
// `--no-batched-decode`: one request decodes at a time per model. File-level
// for the same reason (`withLaunchFlags` hands it to every load).
var no_batched_decode: bool = false;
// `--ane-image/--ane-video/--ane-audio` + `--ane-split`: the media DiTs' MLP
// offload, published as ONE value (`ane.media_offload`) after the parse.
var ane_media: ane_mod.MediaOffload = .{};
// Serve-mode default for requests that omit max_tokens (0 = flag not given).
var serve_default_max_tokens: u32 = 0;

/// `mlx-serve run` REPL thread: chats against the in-process server over
/// its own Ollama /api/chat endpoint, then brings the server down cleanly
/// (SIGTERM → the serve loop's shutdown path) when the user exits.
fn replThreadMain(allocator: std.mem.Allocator, io: std.Io, port: u16) void {
    cli_mod.runRepl(allocator, io, port) catch |err| {
        log.warn("chat REPL exited: {s}\n", .{@errorName(err)});
    };
    if (comptime @import("builtin").os.tag == .windows) std.process.exit(0);
    std.posix.raise(std.posix.SIG.TERM) catch {};
}

fn printUsage(io: std.Io) void {
    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    stdout_w.interface.writeAll(
        \\mlx-serve — MLX inference server for Apple Silicon
        \\
        \\Usage: mlx-serve <command> [options]
        \\       mlx-serve [options]
        \\
        \\Commands:
        \\  run <model>         Download if needed, serve it, and chat right here
        \\                      (short name like "gemma4", "qwen3.6:27b", or any
        \\                      HuggingFace "org/repo")
        \\  pull <model>        Download a model into ~/.mlx-serve/models
        \\  list                Show downloaded models
        \\  serve               Start the server over ~/.mlx-serve/models
        \\                      (every pulled model loads on demand by name)
        \\  worker              Lend this Mac to another Mac's --dist host:
        \\                      --coordinator <ip:port> --device <rdma_enX>
        \\                      [--rank k --size n] (default 1 of 2; past a pair
        \\                      --device lists the port facing each rank, own `-`).
        \\                      Ports joined by + are cables to one Mac: port k
        \\                      on each Mac is one end of cable k, and every Mac
        \\                      names the same number (not checked across Macs)
        \\                      [--model-dir <dir>]... (default ~/.mlx-serve/models)
        \\  dist-probe          Measure the RDMA link: --rank R [--size N]
        \\                      --coordinator <ip:port> --device <rdma_enX>
        \\                      [--ring] [--soak N | --soak-secs S] [--chain]
        \\  dist-cut <model_dir> (--in-place | --out <dir>) --rank R --size N [--stages]
        \\                      --in-place rewrites a copy of the pack.
        \\                      --out writes one rank's pack to a new or empty
        \\                      directory outside the source. --stages cuts DSpark too.
        \\  launch <agent>      Configure + launch a coding agent CLI against the
        \\                      local server (claude, pi, omp, opencode, codex,
        \\                      hermes, aider, zcode); starts the MLX-Serve app if the
        \\                      server is down. `mlx-serve launch <agent> -h` for
        \\                      options
        \\  plugin new|check|fixture|install
        \\                      Outside plugins (dylibs built with the plugin kit):
        \\                      `mlx-serve plugin` for usage
        \\
        \\Options:
        \\  --model <dir>       Path to MLX model directory
        \\  --lora <spec>       Apply a LoRA adapter (PEFT or mlx-lm) to the model: a
        \\                      directory with adapter_config.json, or a safetensors
        \\                      file; optional trailing :<scale> overrides its scale
        \\  --lora-module <a>=<spec>[:<scale>]
        \\                      Serve an adapter as its own model named <alias>
        \\                      beside the base (one resident base, repeatable;
        \\                      request model "<alias>")
        \\  --glp <file>        Arm a GLP control vector (a GGUF of per-layer
        \\                      directions, project mode, applied at each layer's
        \\                      output) for requests to "<model>+glp"; needs --model
        \\  --glp-alpha <x>     Override the vector's glp.alpha_default (needs --glp)
        \\  --serve             Start HTTP server mode (the default unless --prompt)
        \\  --host <ip>         IPv4 bind address or localhost (default: 127.0.0.1,
        \\                      this machine only; 0.0.0.0 lets other devices on the
        \\                      network connect. --lan-share opens it without --host)
        \\  --port <n>          Bind port (default: 11234)
        \\  --ctx-size <n>      Maximum context length (default: model max)
        \\  --config-overrides <json>   JSON object deep-merged into EVERY
        \\                      model's config.json this process loads or
        \\                      discovers (alias: --hf-overrides). Generic keys
        \\                      like max_position_embeddings hit everything.
        \\                      HF attention_factor replaces the computed YaRN
        \\                      mscale; vLLM attn_factor multiplies it.
        \\                      e.g. '{"text_config":{"rope_parameters":{"rope_type":
        \\                      "yarn","factor":4.0,"original_max_position_embeddings":
        \\                      262144},"max_position_embeddings":1048576}}'
        \\                      A model's "config_overrides" in model-settings.json
        \\                      is the per-model form of this flag; this flag wins a
        \\                      key both name.
        \\  --embedding-max-length <n>  Per-input token ceiling for /v1/embeddings
        \\                      (default auto = the model's declared window; over-limit
        \\                      inputs get a 400 naming index/count/limit, never truncation)
        \\  --prompt <text>     Run one prompt offline and exit (no server)
        \\  --stream            Stream tokens as they are generated (with --prompt)
        \\  --max-tokens <n>    Max tokens to generate (default: 100); in --serve
        \\                      mode, the default for requests that omit the field
        \\  --temp <f>          Temperature. Offline: sampling temp (default 0.0).
        \\                      Serve: default for requests that omit `temperature`
        \\                      (otherwise the model's generation_config.json, then 1.0)
        \\  --thinking-temp <f> Serve-mode default thinking_temperature inside
        \\                      thinking blocks (`--temp` / `temperature` applies
        \\                      to the answer)
        \\  --top-p <f>         Serve-mode default top_p for requests that omit it
        \\                      (otherwise generation_config.json, then 1.0 = off)
        \\  --top-k <n>         Serve-mode default top_k for requests that omit it
        \\                      (otherwise generation_config.json, then 0 = off)
        \\  --timeout <n>       Stall timeout in seconds: abort a request after n seconds
        \\                      WITHOUT producing a token (default: 300, 0=none). A request
        \\                      that keeps generating never times out, however long it runs.
        \\  --reasoning-budget <n>  Max thinking tokens per request (default: unlimited)
        \\  --no-vision         Disable vision encoder (saves memory)
        \\  --no-prevent-sleep  Allow Mac idle sleep during inference and model
        \\                      loads. Display sleep is always allowed.
        \\  --os-reserve-gib <n>  Free RAM left out of every memory plan so macOS keeps
        \\                        room (default: an eighth of RAM, 2 to 8 GB). 0 turns
        \\                        it off: more context and concurrency, but a small Mac
        \\                        under heavy load can freeze or restart.
        \\  --skip-mem-preflight  Bypass the model-load free-RAM pre-flight that
        \\                        refuses a load whose weights + warmup headroom
        \\                        look too big for current free memory. The check
        \\                        is conservative (macOS reclaims file cache as
        \\                        MLX allocates); use this if a load you know fits
        \\                        is being refused. A genuine over-commit can
        \\                        hard-crash the server.
        \\  --no-warmup-eager   Skip the eager warmup at boot and a build's
        \\                        first warm-up of a model (the first prompts
        \\                        then compile its Metal kernels).
        \\  --warmup-full       Compile a model's Metal kernels BEFORE it reports
        \\                        ready: the first time a build loads a model it
        \\                        serves itself a ladder of prompt sizes first
        \\                        (seconds to a minute, that one load only).
        \\                        Strongly recommended when benchmarking: without
        \\                        it a short warm-up runs once the server is idle
        \\                        and the first long prompts still compile.
        \\  --pld               Enable Prompt Lookup Decoding (default: ON).
        \\                        Model-agnostic speculative decoding via n-gram
        \\                        matches in the prompt + generated tokens. Big
        \\                        wins on echo-heavy workloads (code editing, RAG,
        \\                        agentic loops). Adaptive prompt-time gate
        \\                        auto-disables it on novel content. Pass
        \\                        --no-pld to force-disable.
        \\  --no-pld            Force-disable Prompt Lookup Decoding.
        \\  --no-batched-decode Decode one request at a time per model, each on
        \\                        the serial single-slot path: greedy output is
        \\                        deterministic however many clients arrive
        \\                        together (throughput trades away).
        \\  --max-concurrent <n>  Sizes the request queue (n + 32 wait before a new
        \\                        one blocks) and caps how many decoders a long
        \\                        prefill admits a newcomer beside (default: 1).
        \\                        Concurrent requests batch-decode either way.
        \\                        On Splash: how many run at once (1-64), when
        \\                        given; the others wait for one to finish.
        \\  --pld-draft-len <n> Max draft tokens per PLD step (default: 5).
        \\  --pld-key-len <n>   N-gram match key length for PLD (default: 3).
        \\  --drafter <dir>     Path to an assistant drafter checkpoint —
        \\                        either a Gemma 4 cross-attention drafter or
        \\                        a DFlash block-drafter (auto-detected from
        \\                        its config: block_size + mask_token_id +
        \\                        target_layer_ids). Loaded at startup, bound
        \\                        to the target model, default draft source
        \\                        for new requests (priority: MTP > dflash >
        \\                        drafter > PLD > regular).
        \\  --draft-block-size <n>  Tokens per drafter round. Gemma default is
        \\                        auto-detected per target (E2B=2, E4B=4,
        \\                        26B-A4B=4, 31B=8); DFlash uses its config's
        \\                        block_size (an explicit value only clamps
        \\                        it DOWN). Pass to override.
        \\  --no-plugins        Load no outside plugin (~/.mlx-serve/plugins/) even when
        \\                        plugins.json has "enabled": true.
        \\  --no-drafter        Never load a speculative-decoding drafter, including
        \\                      one shipped inside the checkpoint (drafter/ subdir)
        \\  --no-mtp            Disable the Qwen native MTP head (auto-loaded
        \\                        when the model dir ships mtp/weights.safetensors;
        \\                        priority: MTP > drafter > PLD).
        \\  --no-splash         Disable the Splash Metal 4 + DFlash2 engine on M3+
        \\                        macOS 26.4+ and serve those models on MLX instead
        \\                        (a model's `engine` setting still wins).
        \\  --ple-gpu           Qwen3.8-Flash-Next and Qwen4 with n-gram PLE: prefer
        \\                        GPU gather when the table fits the working set.
        \\                        Auto (default) also reserves room in RAM for
        \\                        context up to 256k tokens and working headroom.
        \\  --no-ple-gpu        Read n-gram PLE rows on the host instead of
        \\                        keeping the whole table resident on the GPU.
        \\  --ane-prefill       Offload a share of each prefill chunk's dense
        \\                        MLP rows to the Neural Engine (qwen3_5-family
        \\                        only; int8/fp16, lossy; needs >= 96 GB RAM).
        \\                        The share is measured per silicon.
        \\  --int8-qk           Run the hd-256 prefill attention of dense Qwen
        \\                        models with int8 Q/K (NAX GPUs, lossy, wins
        \\                        from ~32k tokens).
        \\  --lm-head-mxfp8 / --no-lm-head-mxfp8
        \\                      Quantize a dense bf16 lm_head to MXFP8 at load, vLLM's
        \\                        VLLM_MXFP8_LM_HEAD bytes (lossy; half the head's bytes
        \\                        per token). On by default for quantized Flash Next
        \\                        packs on an integrated NVIDIA GPU (DGX Spark).
        \\                        A model's "lm_head_mxfp8" setting wins.
        \\  --ane               Serve dense qwen3_5, Qwen3, and muse_glimmer MLX packs on the Neural Engine
        \\                        instead of the GPU (a model's "ane" setting in
        \\                        model-settings.json wins). The first load on a
        \\                        Mac builds and compiles its ANE programs (cached).
        \\  --ane-slots <n>     Requests each Neural Engine model runs at once, 1..4
        \\                        (default: 1). Slots share the weights; each adds
        \\                        its own KV and state (2 slots: ~1.75x the
        \\                        decode throughput on an M5 Ultra).
        \\  --ane-image         Run a share of each image DiT block's MLP on the
        \\  --ane-video           Neural Engine beside the GPU (Krea / MiniMax-H3 /
        \\  --ane-audio           ACE-Step; int8/fp16, lossy; off by default). The
        \\                        share is calibrated once per Mac and model on
        \\                        the first request (~1 s) and reused; the server
        \\                        declines by name where the copy does not fit.
        \\  --w8a8 / --no-w8a8  Run image, video, music and 3D DiT linears as rotated
        \\                        per-row int8 x int8 on the Neural Accelerators
        \\                        (lossy, faster; 4-bit packs hold more memory, bf16
        \\                        packs half). On by default only on an M5-class
        \\                        GPU with 64 GiB of RAM; --w8a8 opts in below that.
        \\                        On CUDA (sm_100+) the music DiT linears run MXFP8
        \\                        on the FP8 tensor cores by default (lossy).
        \\  --qwen4-w8a8        Opt in to lossy int8 x int8 Qwen4-35B prefill on
        \\                       M5-class GPUs. Adds 1.31 GiB for projection copies.
        \\  --qwen4-w8a8=experts  Also convert routed experts (31.43 GiB total extra).
        \\  --ane-split <f>     Force the media offload's ANE share (0..1) instead
        \\                        of calibrating it per model.
        \\  --mtp               Draft with a loaded MTP head, dense or MoE. The default
        \\                        on Metal and CUDA; Vulkan needs it (--no-mtp turns it off).
        \\  --mtp-head-kv-quant Quantize the qwen4 MTP head's own KV with
        \\                        --kv-quant (default OFF: the head keeps
        \\                        dense bf16 KV).
        \\  --dspark            Enable DeepSeek-V4 DSpark draft stages (OFF by
        \\                        default: the stages cost ~11 GB resident; the
        \\                        memory fit-gate still applies at load).
        \\                        DeepSeek-V4.1 runs the stages its pack ships
        \\                        unless --no-mtp.
        \\  --decode-attn-quant / --no-decode-attn-quant
        \\                      Serve decode from quantized side copies of
        \\                      DENSE (bf16/f16) attention projection weights:
        \\                      INT8 group-32 for most layers, NVFP4 for the
        \\                      last 20% (late layers amplify quantization
        \\                      error far less). Cuts their per-token weight
        \\                      read by half or more on models that ship dense
        \\                      attention (e.g. Laguna, ~-25% decode overall).
        \\                      LOSSY: a real requantization, applied to
        \\                      decode/verify steps only; prefill keeps the
        \\                      dense weights. Default ON; --no-… restores
        \\                      exact dense decode. The last fifth of the
        \\                      layers reads 4-bit, the rest INT8.
        \\  --mtp-min-depth <n> Fewest tokens an MTP round drafts, 1..8
        \\                        (default 1). Every depth the planner picks
        \\                        stays inside --mtp-min-depth..--mtp-max-depth;
        \\                        equal values pin one depth.
        \\  --mtp-max-depth <n> Most tokens an MTP round drafts, 1..8 (default:
        \\                        adaptive — the EV controller plans depth
        \\                        per round up to 8 on eligible M5 NAX targets,
        \\                        otherwise 6, lower on silicon with a measured
        \\                        verify-width cliff). A --mtp-min-depth above that default
        \\                        lifts it. --mtp-depth is the old spelling.
        \\                        Each machine finds its own range.
        \\  --mtp-typical <d>  Opt-in lossy typical MTP acceptance (d > 0).
        \\                        Use 0.2 for the Qwen3.8 matched comparison.
        \\  --mtp-tokenv3 <a>  Opt-in lossy TokenV3 cascade (0 <= a <= 1).
        \\                        Alias: --mtp-cascade. Use 0.95 for the
        \\                        Qwen3.8 matched comparison. Exclusive with
        \\                        --mtp-typical; exact is the default.
        \\  --mtp-greedy-tail   Sampled requests draft only the first MTP token
        \\                        from the draft sampler, every later one by
        \\                        argmax. Pays with --mtp-typical; under exact
        \\                        acceptance an argmax draft is accepted with
        \\                        its target probability. Greedy requests are
        \\                        unchanged. A model's "mtp_greedy_tail" in
        \\                        model-settings.json outranks it. Default off.
        \\  --max-mtp-ctx <n>   Keep MTP speculative decoding OFF past <n>
        \\                        context tokens (default: 0 = no ceiling).
        \\                        A verify row is BYTES, so on a long-context
        \\                        trunk a round can cost more than the serial
        \\                        steps it replaces. A request whose prompt is
        \\                        past <n> decodes serially, and one that
        \\                        GENERATES past it switches mid-flight. The
        \\                        bound is inclusive (<n> itself still drafts)
        \\                        and it outranks `enable_mtp:true` in the
        \\                        request body. MTP only — PLD, the drafter
        \\                        and DFlash/DSpark are unaffected.
        \\  --mtp-history-window <n>
        \\                      MTP prefill-history window: prompts forwarding
        \\                        more than 16384 tokens only build head history
        \\                        for the last <n> (default: 0 = full history, or
        \\                        8192 past 128K on QSA models; pass 0 to force full).
        \\  --kv-quant <mode>   KV-cache quantization scheme:
        \\                        off (default), 4, 8     — affine group quant (gs=64).
        \\                        sym8gs16 (sym8, sym_i8) — symmetric INT8 (gs=16, fp16 scales), Metal only.
        \\                          Per-request override via the `kv_quant`
        \\                          body field.
        \\  --ablation-profiles <dir> --ablation-key-file <path>
        \\                      Per-request directional ablation (docs/api.md);
        \\                        the key file is 0600, at least 32 bytes.
        \\  --cache-transfer    Enable HTTP KV-cache transfer (`POST /v1/cache/export`
        \\                        and `POST /v1/cache/import`) for loopback peers.
        \\  --cache-transfer-key-file <path>
        \\                      Enable HTTP KV-cache transfer from any peer with
        \\                        `Authorization: Bearer <key>` (0600 file, at least
        \\                        32 bytes, distinct from `--api-key`).
        \\  --kv-attn-mode {{auto|dense|fused}}
        \\                      Decode read path for quantized KV. `dense`
        \\                        dequantizes K/V before SDPA; `fused` reads
        \\                        the packed cache in place at decode width
        \\                        (spec verify + prefill always read dense);
        \\                        `auto` (default) picks fused from 8K prompt
        \\                        tokens. Only effective when --kv-quant is on;
        \\                        per-request `kv_attn_mode` field overrides.
        \\  --prefill-chunk <n> Max tokens forwarded per prefill chunk
        \\                        (default: 8192). Auto-capped further per model
        \\                        so one layer's attention scores stay within
        \\                        budget; this flag is the ceiling, not a floor.
        \\                        Lower it if a long prompt spikes memory.
        \\  --prefill-decode-share <s>
        \\                      Target fraction of wall time (0..0.9) the
        \\                        decoding streams keep while another request
        \\                        prefills; also narrows that prefill's chunks.
        \\                        Default 0.25; 0 = the old schedule.
        \\  --prefix-cache-entries <n>
        \\                      Hot prefix cache LRU capacity in entries
        \\                        (default: 32). 0 disables all prefix reuse.
        \\  --no-prefix-cache-ram
        \\                      Disable idle RAM retention; an enabled SSD tier
        \\                        still persists and restores reusable prefixes
        \\                        (not for a model whose plugin owns its cache,
        \\                        e.g. DeepSeek-V4.1: it keeps no history then).
        \\  --prefix-cache-mem <n>{{KB,MB,GB}}
        \\                      Hot prefix cache KV-bytes budget (default: 2GB,
        \\                        or one session at the working context on
        \\                        hybrid and sliding-ring models when that is
        \\                        larger).
        \\                      Evicts LRU entries until the budget fits.
        \\                      Pass 0/off to disable the byte budget. A number
        \\                        without a unit is GB.
        \\                      A model's "prefix_cache_mem" in
        \\                        model-settings.json wins, also while it runs.
        \\  --prefix-cache-disk <n>{{KB,MB,GB}}
        \\                      SSD tier for the prefix cache (default: off).
        \\                      Seen prefixes persist under ~/.mlx-serve/kv-cache
        \\                        and are restored across restarts and RAM
        \\                        evictions instead of recomputed. Can use many
        \\                        GB of disk, so it's opt-in; e.g. 10GB. 0/off
        \\                        disables. A number without a unit is GB.
        \\  --prefix-cache-valkey <endpoint>
        \\                      Remote Valkey/Redis prefix-cache tier (default: off;
        \\                        host[:port] or valkey://[user:pass@]host[:port][?ttl=s],
        \\                        or MLX_SERVE_VALKEY_PASSWORD; 0/off disables).
        \\  --prefix-cache-valkey-namespace <prefix>
        \\                      Key prefix for --prefix-cache-valkey (default: mlx-serve).
        \\  --recall             Draft from a persistent record of the token ids
        \\                        the server has read and written, so repeated
        \\                        text (a re-sent prompt, a regenerated reply,
        \\                        re-copied code) verifies in one round.
        \\                        THE RECORD STORES EVERY PROMPT AND REPLY, as
        \\                        token ids that the model's tokenizer turns
        \\                        back into their exact text; treat the record
        \\                        directory as you would those conversations.
        \\                        With an API key active the record serves
        \\                        loopback requests only by default (a hit
        \\                        decodes measurably faster, which would let
        \\                        any other client probe what was said);
        \\                        --recall-shared opts keyed and LAN clients
        \\                        into it. Replies are byte-identical with it
        \\                        on, off or read-only. All --recall-* flags
        \\                        imply --recall.
        \\  --recall-dir <dir>   Where the records live (default:
        \\                        ~/.cache/mlx-serve/recall).
        \\  --recall-gib <n>    Record disk per tokenizer in GiB (default
        \\                        0.0625 = 64 MiB); the oldest ids go first.
        \\  --recall-shared     Keyed and LAN clients share the record too
        \\                        (single-user deployments); without it they
        \\                        never read or write the record.
        \\  --recall-read-only  Draft from the record and add nothing (also the
        \\                        behavior when another server holds the record).
        \\  --shutdown-persist-secs <n>
        \\                      On SIGTERM, finish writing the SSD-tier slices not
        \\                        yet on disk, for at most <n> seconds, then exit
        \\                        (default: 45; 0 disables). A launchd job needs
        \\                        ExitTimeOut above it, or the flush is killed.
        \\  --ssm-checkpoint-stride <n>
        \\                      Hybrid SSM architectures only (e.g. Qwen3.5/3.6
        \\                        GDN): capture an SSM/conv state checkpoint every
        \\                        <n> tokens during chunked prefill, so a later
        \\                        request sharing a prefix can restore mid-prompt
        \\                        instead of re-prefilling (default: 256). 0
        \\                        disables capture — hybrid models then bypass the
        \\                        hot prefix cache entirely. On MoE targets the
        \\                        effective stride is raised to the prefill chunk,
        \\                        because each checkpoint forces a chunk boundary
        \\                        and every extra chunk re-streams the expert
        \\                        weights; see --prefill-chunk.
        \\  --ssm-checkpoint-max <n>
        \\                      Cap on SSM checkpoints retained per cache entry
        \\                        (default: 16). The first stride-aligned position
        \\                        is always kept; beyond the cap the oldest are
        \\                        dropped. 0 = unlimited, bounded only by the
        \\                        prefix cache's byte budget.
        \\  --wired-margin-gib <n>
        \\                      How far under iogpu.wired_limit_mb a plan may
        \\                        reach (default: 8, integers 2..32).
        \\  --gpu-ceiling-gib <n>
        \\                      Plan every memory bill (load, context, a
        \\                        streamed expert bank) as if the GPU's
        \\                        working set were <n> GiB (integers 4..4096;
        \\                        default: the machine's). Never above this
        \\                        Mac's own Metal working set: above it, the
        \\                        server warns and plans with the Mac's. Wins
        \\                        over MLX_SERVE_GPU_CEILING_MB.
        \\  --memory-preset <name>
        \\                      --gpu-ceiling-gib for a named Mac: its RAM
        \\                        less 16 GiB:
    ++ " " ++ memory_ceiling.memory_preset_list ++ ".\n" ++
        \\                        Give it or --gpu-ceiling-gib, not both. A preset
        \\                        sets the ceiling only: any model runs under
        \\                        any preset (what does not fit streams from
        \\                        the SSD or is refused at load, named).
        \\
    ++
        \\  --tokenize-cache-entries <n>
        \\                      Per-model LRU cache of chat-template render +
        \\                        tokenize results (default: 4). Skips re-
        \\                        rendering identical messages on warm reuse; a
        \\                        chat that grew tokenizes only its new part.
        \\                        0 disables.
        \\  --llama-cache-entries <n>
        \\                      For GGUF models served via llama.cpp, the
        \\                        sequences per model (default: 4, 1..64):
        \\                        requests decoded together in one batch,
        \\                        each keeping its own prompt KV warm. Each
        \\                        holds a full --ctx-size of KV from load.
        \\  --llama-mtp-drafts <n>
        \\                      Draft tokens per MTP round for a GGUF with an
        \\                        MTP head, its own or an mtp-*.gguf beside it
        \\                        (default: 2, 0 = off, max 8). Drafts only
        \\                        while one request is decoding.
        \\  --llama-ubatch <n>
        \\                      llama.cpp prefill batch in tokens (default:
        \\                        libllama's 512). 1024-2048 prefill faster,
        \\                        mostly on MoE models, for more scratch memory.
        \\  --llama-kv-quant {{off|q8|q4}}
        \\                      KV-cache quantization for GGUF models on
        \\                        llama.cpp (default: off).
        \\  --engine {{auto|llama}}
        \\                      Engine selector for `.gguf` inputs ONLY.
        \\                        Safetensors models always run on the native
        \\                        MLX engine and ignore this flag. For
        \\                        GGUF: `auto` (default) serves it on llama.cpp,
        \\                        or on MLX under --mlx-gguf; `llama` forces
        \\                        llama.cpp. A model's own `engine` setting
        \\                        (Model Settings) outranks this flag.
        \\  --mlx-gguf          EXPERIMENTAL: serve supported .gguf files on MLX
        \\                        itself (src/sdk/quant/gguf) instead of
        \\                        llama.cpp. Files it cannot serve fall back to
        \\                        llama.cpp. --engine llama still wins.
        \\  --model-dir <dir>   Directory of MLX models to discover at startup.
        \\                        Discovered siblings appear in /v1/models and
        \\                        can be loaded on-demand via /v1/load-model
        \\                        (or by sending a request with model=<id>).
        \\                        REPEATABLE (up to 8) — pass it once per folder
        \\                        your models live in. Scanned in order; the
        \\                        first folder wins a repeated model id, and a
        \\                        folder that can't be opened is skipped.
        \\  --max-resident-models <n>
        \\                      Maximum loaded models in memory (default: 3).
        \\                        ensureLoaded evicts LRU before exceeding.
        \\  --max-resident-mem <n>{{KB,MB,GB}}|auto
        \\                      Summed resident-bytes cap across all loaded
        \\                        models. Default 'auto' = the GPU working-set
        \\                        limit. Pass 0 to disable. A number without a
        \\                        unit is GB.
        \\  --idle-evict-secs <n>
        \\                      Evict .ready entries with refcount==0 if
        \\                        idle for this many seconds. Default: off.
        \\  --metrics           Enable Prometheus metrics at GET /metrics and a
        \\                        live metrics panel on the index page (opt-in;
        \\                        zero cost when off). Also GET /metrics.json.
        \\  --strict-model-ids  Answer a model id this server does not serve with
        \\                        404 model_not_found instead of the default
        \\                        model. An omitted model, "mlx-serve" and
        \\                        aliases still mean the default. Default: off.
        \\  --no-tool-autocorrect
        \\                      Disable tool-call ARGUMENT auto-correct — the
        \\                        coercion of parsed args to the tool schema's
        \\                        declared types (e.g. Python `False` -> JSON
        \\                        `false`). Args then pass through as the model
        \\                        emitted them (still valid JSON). Default: on.
        \\  --api-key <token>   Require this key on every request (OpenAI/
        \\                        Anthropic/Ollama APIs + index page + metrics).
        \\                        Accepts Authorization: Bearer, x-api-key, HTTP
        \\                        Basic (key = password), or ?api_key=. /health
        \\                        stays open. Loopback needs no key, unless a
        \\                        forwarding header (X-Forwarded-For, ...) shows
        \\                        a proxy. Unset = no auth (default).
        \\  --api-key-strict    Require the key from loopback too (localhost is
        \\                        exempt by default). For embedders that want
        \\                        "only the key holder drives inference" on a
        \\                        shared machine. No effect without a key.
        \\  --api-key-env <VAR> Read the key from environment variable VAR
        \\                        instead of argv (the process table is
        \\                        world-readable). Unset/empty VAR = no auth.
        \\  --api-key-file <path>
        \\                      Read the key from a file: for root/system
        \\                        daemons the secret then lives in neither
        \\                        argv nor the environment. The file must be
        \\                        a regular file the server's user owns, mode
        \\                        0600, non-empty and at most 4095 bytes
        \\                        after trimming whitespace; a bad file stops
        \\                        the launch. Give one of --api-key,
        \\                        --api-key-env, --api-key-file.
        \\  --allow-origins <origin,...|*>
        \\                      Let web pages from these origins call the server
        \\                      (e.g. https://chat.example.com,app://obsidian.md).
        \\                      A browser is otherwise answered only for pages on
        \\                      this machine and pages the server serves under an
        \\                      IP address or a local name. "*" answers any page.
        \\                      Clients that are not browsers are unaffected.
        \\  --lan-share <all|id,...>
        \\                      Share models with the local network: advertise
        \\                        this server over Bonjour and let LAN clients
        \\                        run inference on the listed models (or all).
        \\                        Everything else stays host-local. Off by
        \\                        default. Prompts sent to shared models are
        \\                        visible to this machine.
        \\  --lan-discover      Discover models other mlx-serve hosts share on
        \\                        the LAN: they appear in /v1/models as
        \\                        <id>@<peer> and requests naming one are
        \\                        proxied to that host. Off by default.
        \\  --lan-name <name>   Bonjour instance name for --lan-share
        \\                        (default: this Mac's hostname).
        \\  --dist <pipeline|tensor>  Serve --dist-model across this Mac and a
        \\                        worker over Thunderbolt RDMA: pipeline splits the
        \\                        layers, tensor splits every MoE expert (Qwen3.8-
        \\                        Flash-Next, DeepSeek-V4.1). An H3
        \\                        pack splits each video step's rows instead. The
        \\                        worker runs `mlx-serve worker`.
        \\  --dist-model <dir>  The model the two Macs serve (default: --model)
        \\  --dist-coordinator <ip:port>  This Mac's address the worker dials
        \\  --dist-device <rdma_enX>  The RDMA port facing the worker (`ibv_devinfo`);
        \\                        `rdma_en3+rdma_en4` uses two cables to it: port k
        \\                        on each Mac is one end of cable k, and the worker
        \\                        names the same number (not checked across Macs)
        \\  --dist-split <n>    Pipeline: layers kept here (default: by free memory)
        \\  --dist-size <n>     Macs in the group, this one included (default 2).
        \\                        Past 2: --dist pipeline or DeepSeek-V4.1 --dist tensor;
        \\                        --dist-device lists the port facing each rank
        \\                        in rank order, this Mac's own `-` (rank 0), and
        \\                        each worker runs `worker --rank k --size n`
        \\  --dist-join-timeout <s>  How long after startup a missing worker reads as
        \\                        the group forming before the log names its rank
        \\                        (default 0 for a pair, 600 past it; the load
        \\                        fails with 503 at once either way)
        \\  --log-level <lvl>   Log level: error, warn, info, debug (default: info)
        \\  --log-file <path>   Persist the server log ("off" disables).
        \\                      Default: ~/.mlx-serve/logs/mlx-serve-<port>.log
        \\  --version           Print version and exit
        \\  --help              Show this help
        \\
    ) catch {};
    stdout_w.interface.flush() catch {};
}

/// A CLI adapter path is absolute like `--model` has to be: a relative spec resolves against the
/// process's cwd ONCE, at launch — the server cwd a client can never see never names an adapter.
fn loraAbs(io: std.Io, allocator: std.mem.Allocator, path: []const u8) []const u8 {
    if (std.fs.path.isAbsolute(path)) return path;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = std.Io.Dir.cwd().realPathFile(io, path, &buf) catch |e| loraRefuse(e, path);
    return allocator.dupe(u8, buf[0..n]) catch @panic("out of memory");
}

/// The launch's adapter-path check: a spec counts as found only when it RESOLVES to a readable
/// weights file — a PEFT directory layout included (`validatePath` alone refuses directories).
fn loraAdmit(io: std.Io, allocator: std.mem.Allocator, spec: []const u8) !void {
    const weights = lora_stack.resolveAdapterWeights(io, allocator, spec) catch |e| return e;
    allocator.free(weights);
}

/// An alias that names a real model id can never select its adapter — the registry id wins at
/// resolve time — so a colliding alias refuses the launch instead of letting the flag lie.
fn loraRefuseShadow(alias: []const u8) noreturn {
    log.err("--lora-module alias '{s}' shadows a model id; rename the alias\n", .{alias});
    std.process.exit(1);
}

fn loraRefuse(e: anyerror, path: []const u8) noreturn {
    log.err("adapter not found ({s}): '{s}'\n", .{ @errorName(e), path });
    std.process.exit(1);
}

pub fn main(init: std.process.Init) !void {
    crt.exportHomeDefault();
    env.init();
    // Referenced, or the linker strips the unreferenced section.
    if (@import("builtin").os.tag == .macos) std.mem.doNotOptimizeAway(&info_plist);
    // The server owns every `Shared`'s storage; `-Dunits` objects and outside plugins bind to it.
    @import("shared_all.zig").keep();
    const allocator = init.gpa;
    const io = init.io;

    // Bound MLX's reclaimable buffer pool before anything can allocate. ONCE,
    // above every subcommand branch — a per-serve-path call is how
    // `runHeadlessServe` (the mode the app always launches) silently ate the
    // --pld* flags. See server.mlxCacheLimitBytes for why MLX's own default
    // (~121 GB on a 128 GB Mac) is no defense.
    server_mod.applyMlxCacheLimit();
    server_mod.applyGpuCeilingEnv();
    mlx.exportCudaHome();
    mlx.exportPtxCacheDir(@import("mlx_stamp").bytes);
    // v0.33 routes a large affine qmm to an int8 MMA path; pin to fp until the contract proves it.
    server_mod.applyMlxInt8Pin();

    // The process's Host table, before any subcommand runs plugin code; building it latches MLX failures (mlx-c's
    // default handler exits the process).
    _ = @import("host/plugin_host_impl.zig").processHost();

    // Materialize CLI args from the iterator API into a flat slice
    var args_iter = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args_iter.deinit();
    var args_list: std.ArrayList([]const u8) = .empty;
    defer {
        for (args_list.items) |a| allocator.free(a);
        args_list.deinit(allocator);
    }
    while (args_iter.next()) |arg| {
        try args_list.append(allocator, try allocator.dupe(u8, arg));
    }
    const args = args_list.items;

    if (args.len == 1) {
        printUsage(io);
        return;
    }

    // ── Subcommands (Ollama-grade CLI): `mlx-serve run|pull|list|serve` ──
    // `pull` and `list` finish here; `run` and `serve` fall through into the
    // normal flag parse (skipping the consumed positionals) and serve path.
    var arg_start: usize = 1;
    var run_model_dir: ?[]u8 = null;
    defer if (run_model_dir) |d| allocator.free(d);
    var use_default_models_root = false;
    var repl_after_serve = false;
    if (args.len >= 2 and args[1].len > 0 and args[1][0] != '-') {
        const cmd = args[1];
        if (std.mem.eql(u8, cmd, "pull")) {
            if (args.len < 3) {
                log.err("usage: mlx-serve pull <model>\n", .{});
                std.process.exit(1);
            }
            try cli_mod.cmdPull(allocator, io, args[2]);
            return;
        } else if (std.mem.eql(u8, cmd, "list")) {
            // `mlx-serve list | head`: the reader hanging up on stdout is not an error.
            cli_mod.cmdList(allocator, io) catch |e| if (e != error.WriteFailed) return e;
            return;
        } else if (std.mem.eql(u8, cmd, "run")) {
            if (args.len < 3) {
                log.err("usage: mlx-serve run <model> [options]\n", .{});
                std.process.exit(1);
            }
            run_model_dir = try cli_mod.ensureModelAvailable(allocator, io, args[2]);
            // `run` is the chat UX — refuse non-chat models up front with
            // the serve alternative instead of booting a server whose chat
            // surface can only 400 (pre-guard it SIGSEGV'd: the media stub
            // tokenizer yields 0 tokens and prefill derefs a null
            // transformer — see server.zig textGenRejectReason).
            if (model_discovery.classifyModelPath(io, allocator, run_model_dir.?)) |kind| {
                if (kind != .chat) {
                    log.err("'{s}' is {s} — `mlx-serve run` starts a chat REPL, which it can't serve.\n", .{ args[2], kind.describe() });
                    if (kind.genEndpoint()) |ep| {
                        log.err("serve it for API/app use instead:\n", .{});
                        log.err("  mlx-serve --model \"{s}\" --serve\n", .{run_model_dir.?});
                        log.err("  then POST {s}\n", .{ep});
                    }
                    std.process.exit(1);
                }
            }
            arg_start = 3;
            use_default_models_root = true;
            repl_after_serve = std.Io.File.stdin().isTty(io) catch false;
        } else if (std.mem.eql(u8, cmd, "serve")) {
            arg_start = 2;
            use_default_models_root = true;
        } else if (std.mem.eql(u8, cmd, "worker")) {
            @import("host/plugins/loader.zig").loadAtStartup(io, allocator, &@import("plugins/registry.zig").entries, false, @import("mlx_stamp").bytes);
            if (mlx_engine.api().cluster_worker(io, allocator, args[2..]) != null) std.process.exit(1);
            return;
        } else if (std.mem.eql(u8, cmd, "dist-probe")) {
            if (mlx_engine.api().cluster_probe(io, args[2..]) != null) std.process.exit(1);
            return;
        } else if (std.mem.eql(u8, cmd, "dist-cut")) {
            @import("sdk/weights/dist_cut.zig").run(io, allocator, args[2..]) catch |err| {
                if (err == error.Usage)
                    log.err("usage: mlx-serve dist-cut <model_dir> (--in-place | --out <dir>) --rank R --size N [--stages] (N >= 2, 0 <= R < N)\n" ++
                        "--in-place rewrites the given directory. --out requires a new or empty directory outside the source.\n", .{})
                else
                    log.err("dist-cut failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
            return;
        } else if (std.mem.eql(u8, cmd, "plugin")) {
            // `plugin check` hands a media plugin the host table, whose model claimant asks the built-ins.
            @import("host/plugins/loader.zig").process.get().builtins = &@import("plugins/registry.zig").entries;
            @import("host/plugins/cli.zig").cmdPlugin(allocator, io, args[2..]) catch std.process.exit(1);
            return;
        } else if (std.mem.eql(u8, cmd, "launch")) {
            if (args.len < 3) {
                log.err("usage: mlx-serve launch <agent> — supported: {s}\n", .{launch_mod.AgentKind.names});
                std.process.exit(1);
            }
            try launch_mod.cmdLaunch(allocator, io, args[2..]);
            return;
        } else {
            log.err("unknown command '{s}' (expected run, pull, list, launch, serve, plugin, worker, dist-probe, or dist-cut)\n", .{cmd});
            std.process.exit(1);
        }
    }

    var model_dir: []const u8 = DEFAULT_MODEL_DIR;
    var models_root: ?[]const u8 = null; // --model-dir for plan 05 discovery
    // The launch's PEFT adapters (`--lora`, `--lora-module`), applied to the model the launch
    // resolves; read by every load through `sdk/weights/lora.zig`.
    var lora_single: ?lora_stack.LaunchSingle = null;
    var lora_modules: [lora_stack.MAX_LORAS]lora_stack.LaunchModule = undefined;
    var lora_module_n: usize = 0;
    // The launch's GLP control vector (`--glp`), steering the model the launch resolves; read by that model's load.
    var glp_path: ?[]const u8 = null;
    var glp_alpha: ?f32 = null;
    var model_explicit = false;
    // Additional `--model-dir` folders, scanned after the first. Fixed-size:
    // a handful of library folders is the shape this serves, and a bound the
    // parser enforces beats an allocation the arg loop has to unwind.
    var extra_roots: [7][]const u8 = undefined;
    var extra_roots_n: usize = 0;
    var port: u16 = 11234;
    var host_arg: ?[]const u8 = null;
    // `--log-file <path|off>`. null = default (`~/.mlx-serve/logs/mlx-serve-<port>.log`).
    var log_file_arg: ?[]const u8 = null;
    var serve_mode = false;
    var no_plugins = false; // --no-plugins: outside plugins stay unloaded whatever plugins.json says
    var stream_mode = false;
    // The engine's own launch settings, applied once after parsing (`mlx_engine.Flags`).
    var engine_flags: mlx_engine.Flags = .{};
    // Recall flags parse into the engine's launch flags (applied once at
    // configure, alongside every other engine-wide setting).
    var recall_gib: f64 = 0;
    var prompt: ?[]const u8 = null;
    var max_tokens: u32 = 100;
    var temperature: f32 = 0.0;
    // Serve-mode sampling defaults for requests that omit the field
    // (request > flag > model generation_config.json > hardcoded). `--temp`
    // doubles as the offline --prompt sampling temp, so track whether it was
    // explicitly given — only then does it become the serve default.
    var temp_explicit = false;
    var thinking_temp_flag: ?f32 = null;
    var top_p_flag: ?f32 = null;
    var top_k_flag: ?u32 = null;
    var ctx_size: u32 = 0; // 0 = use model default
    // `--dist pipeline`: this server is rank 0 of a multi-Mac group (see distributed.zig).
    var dist_mode: ?@import("engines/mlx/cluster/distributed.zig").Mode = null;
    var dist_coordinator: ?[]const u8 = null;
    var dist_device: ?[]const u8 = null;
    var dist_split: ?u32 = null;
    var dist_model: ?[]const u8 = null;
    var dist_size: u32 = 2;
    var dist_join_timeout: ?u32 = null;
    var timeout: u32 = 300; // seconds, 0 = no timeout
    var reasoning_budget: i32 = -1; // -1 = unlimited
    var no_vision = false;
    var enable_pld = true; // Prompt Lookup Decoding (on by default; --no-pld to disable)
    var pld_draft_len: u32 = 5;
    var pld_key_len: u32 = 3;
    var drafter_dir: ?[]const u8 = null; // Path to Gemma 4 assistant drafter checkpoint
    var no_drafter = false; // --no-drafter: never load one, merged-in ones included
    var draft_block_size: u32 = drafter_mod.DEFAULT_BLOCK_SIZE;
    var draft_block_size_explicit: bool = false; // user passed --draft-block-size?
    var enable_mtp = true; // Qwen native MTP head (auto when sidecar present; --no-mtp to disable)
    var mtp_forced = false;
    var mtp_head_kv_quant = false;
    var mtp_typical_raw: ?[]const u8 = null;
    var mtp_tokenv3_raw: ?[]const u8 = null;
    var kv_quant_config: KVQuantConfig = KVQuantConfig.dense;
    // Phase 2 (Plan ricky): fused attention reads K/V triples directly via
    // mlx_quantized_matmul instead of dequantizing through DenseKVView.
    // Off by default — only the `.affine` cache scheme has a fused path.
    var kv_attn_mode: server_mod.KvAttnMode = .auto;
    var ablation_profiles: ?[]const u8 = null;
    var ablation_key_file: ?[]const u8 = null;
    var api_key_file: ?[]const u8 = null;
    var api_key_given = false;
    var api_key_env_given = false;
    var cache_transfer_loopback = false;
    var cache_transfer_key_file: ?[]const u8 = null;
    // Plan 05 Phase D: multi-model caps. Defaults aim for "comfortable on
    // 32–64 GB systems running Gemma 4 E4B-class models". Override via the
    // CLI flags below; the Swift app exposes them under Advanced settings.
    var max_resident_models: u32 = 3;
    var max_resident_mem: u64 = 0; // 0 = auto (the GPU working-set limit)
    var max_resident_mem_explicit: bool = false;
    var idle_evict_secs: ?u32 = null;
    var metrics_enabled = false;
    @import("sdk/blocks/dit/w8a8.zig").w8a8State().enabled = @import("sdk/blocks/dit/w8a8.zig").defaultOn(@import("mlx/device.zig").naxAvailable(), ane_mod.totalMemBytes());
    @import("sdk/blocks/dit/w8a8.zig").w8a8State().cuda_fp8 = true;
    // GGUF engine override: null → auto (--mlx-gguf may claim the file); `--engine llama` forces llama.cpp.
    var engine_override: ?gguf_meta.Engine = null;
    var log_level_explicit = false;
    var decode_share_flag: ?[]const u8 = null;
    var gpu_ceiling_gib: ?u64 = null;
    var memory_preset: ?u64 = null;
    var i: usize = arg_start;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--version")) {
            // Report app + every embedded engine version WITHOUT booting the
            // server (the macOS app spawns this and parses it — src/version.zig,
            // Swift EngineVersions). MLX + ggml self-report at runtime; mlx-c and
            // the llama.cpp tag have no runtime API and ride build options.
            var mlx_ver = mlx.mlx_string_new();
            defer _ = mlx.mlx_string_free(mlx_ver);
            _ = mlx.mlx_version(&mlx_ver);
            var splash_buf: [128]u8 = undefined;
            const info = version_mod.Info{
                // The build mode rides the app line: the bench scripts refuse a Debug binary by it.
                .app = display_version ++ " (" ++ @tagName(@import("builtin").mode) ++ ")",
                .mlx = std.mem.span(mlx.mlx_string_data(mlx_ver)),
                .mlx_c = build_options.mlx_c_version,
                .nax = @import("mlx/device.zig").naxStatus(),
                .ggml = ggmlEngineVersion(),
                .ggml_commit = ggmlEngineCommit(),
                .llama_tag = build_options.llama_tag,
                .gguf_format = GGUF_FORMAT_VERSION,
                .splash = @import("engines/splash/families.zig").versionStatus(io, allocator, &splash_buf),
            };
            var ver_buf: [512]u8 = undefined;
            var ver_w = std.Io.File.stdout().writerStreaming(io, &ver_buf);
            version_mod.writeReport(&ver_w.interface, info) catch {};
            ver_w.interface.flush() catch {};
            return;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            printUsage(io);
            return;
        } else if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
            model_explicit = true;
        } else if (std.mem.eql(u8, args[i], "--lora") and i + 1 < args.len) {
            i += 1;
            const spec = lora_stack.parseSpec(args[i]) catch |e| {
                log.err("--lora takes <adapter dir or safetensors>[:<scale>] ({s}): '{s}'\n", .{ @errorName(e), args[i] });
                std.process.exit(1);
            };
            lora_single = .{ .path = spec.path, .scale = spec.scale };
        } else if (std.mem.eql(u8, args[i], "--lora-module") and i + 1 < args.len) {
            i += 1;
            const eq = std.mem.indexOfScalar(u8, args[i], '=') orelse {
                log.err("--lora-module takes <alias>=<adapter dir or safetensors>[:<scale>], got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            const spec = lora_stack.parseSpec(args[i][eq + 1 ..]) catch |e| {
                log.err("--lora-module takes <alias>=<adapter dir or safetensors>[:<scale>] ({s}): '{s}'\n", .{ @errorName(e), args[i] });
                std.process.exit(1);
            };
            if (lora_module_n == lora_stack.MAX_LORAS) {
                log.err("--lora-module is given at most {d} times\n", .{lora_stack.MAX_LORAS});
                std.process.exit(1);
            }
            lora_modules[lora_module_n] = .{ .alias = args[i][0..eq], .path = spec.path, .scale = spec.scale, .id = lora_stack.aliasId(args[i][0..eq]) };
            lora_module_n += 1;
        } else if (std.mem.eql(u8, args[i], "--glp") and i + 1 < args.len) {
            i += 1;
            glp_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--glp-alpha") and i + 1 < args.len) {
            i += 1;
            glp_alpha = std.fmt.parseFloat(f32, args[i]) catch {
                log.err("--glp-alpha takes a number, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            if (!std.math.isFinite(glp_alpha.?)) {
                log.err("--glp-alpha takes a finite number, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--host") and i + 1 < args.len) {
            i += 1;
            host_arg = args[i];
            if (server_mod.parseIp4(args[i]) == null) {
                log.err("--host takes an IPv4 address or localhost, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--serve")) {
            serve_mode = true;
        } else if (std.mem.eql(u8, args[i], "--stream")) {
            stream_mode = true;
        } else if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
            serve_default_max_tokens = max_tokens;
        } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
            temp_explicit = true;
        } else if (std.mem.eql(u8, args[i], "--thinking-temp") and i + 1 < args.len) {
            i += 1;
            const v = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(v) or v < 0.0 or v > 2.0) return error.InvalidThinkingTemperature;
            thinking_temp_flag = v;
        } else if (std.mem.eql(u8, args[i], "--top-p") and i + 1 < args.len) {
            i += 1;
            top_p_flag = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k_flag = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--dist") and i + 1 < args.len) {
            i += 1;
            dist_mode = @import("engines/mlx/cluster/distributed.zig").Mode.parse(args[i]) orelse {
                log.err("--dist takes pipeline or tensor, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--dist-coordinator") and i + 1 < args.len) {
            i += 1;
            dist_coordinator = args[i];
        } else if (std.mem.eql(u8, args[i], "--dist-device") and i + 1 < args.len) {
            i += 1;
            dist_device = args[i];
        } else if (std.mem.eql(u8, args[i], "--dist-model") and i + 1 < args.len) {
            i += 1;
            dist_model = args[i];
        } else if (std.mem.eql(u8, args[i], "--dist-split") and i + 1 < args.len) {
            i += 1;
            dist_split = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--dist-size") and i + 1 < args.len) {
            i += 1;
            dist_size = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--dist-join-timeout") and i + 1 < args.len) {
            i += 1;
            dist_join_timeout = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx-size") and i + 1 < args.len) {
            i += 1;
            ctx_size = try std.fmt.parseInt(u32, args[i], 10);
        } else if ((std.mem.eql(u8, args[i], "--config-overrides") or
            std.mem.eql(u8, args[i], "--hf-overrides")) and i + 1 < args.len)
        {
            // vLLM's `--hf-overrides` analogue. Applied the moment the flag is
            // seen, so no config.json is ever parsed without it — the loaded
            // model, the registry stubs and `/v1/models` all agree on the
            // resulting document. Validated here so a typo names the flag
            // instead of surfacing as a model-load parse error.
            i += 1;
            if (!configOverridesJsonValid(args[i])) {
                log.err("--config-overrides: expected a JSON object; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
            model_mod.setConfigOverrides(args[i]);
            log.info("[args] config-overrides: {s}\n", .{args[i]});
        } else if (std.mem.eql(u8, args[i], "--embedding-max-length") and i + 1 < args.len) {
            i += 1;
            // Module global (like --max-concurrent): every serve path reads it,
            // so a hand-rolled ServerConfig can't eat it (the runHeadlessServe
            // class). "auto" = 0 = bound only by the model's declared window.
            server_mod.embedding_max_length = if (std.mem.eql(u8, args[i], "auto"))
                0
            else
                try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--timeout") and i + 1 < args.len) {
            i += 1;
            timeout = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--no-vision")) {
            no_vision = true;
            // Module global so on-demand /v1/load-model cold loads honor the
            // flag too (they used to hardcode vision from config.has_vision).
            engine_flags.no_vision = true;
        } else if (std.mem.eql(u8, args[i], "--no-prevent-sleep")) {
            engine_flags.prevent_sleep = false;
        } else if (std.mem.eql(u8, args[i], "--skip-mem-preflight")) {
            engine_flags.skip_mem_preflight = true;
        } else if (std.mem.eql(u8, args[i], "--no-safety")) {
            // Retired image content filter; accepted as a no-op.
        } else if (std.mem.eql(u8, args[i], "--pld")) {
            enable_pld = true;
        } else if (std.mem.eql(u8, args[i], "--no-tool-autocorrect")) {
            server_mod.g_tool_autocorrect = false;
        } else if (std.mem.eql(u8, args[i], "--no-pld")) {
            enable_pld = false;
        } else if (std.mem.eql(u8, args[i], "--no-batched-decode")) {
            no_batched_decode = true;
        } else if (std.mem.eql(u8, args[i], "--pld-draft-len") and i + 1 < args.len) {
            i += 1;
            pld_draft_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--pld-key-len") and i + 1 < args.len) {
            i += 1;
            pld_key_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--drafter") and i + 1 < args.len) {
            i += 1;
            drafter_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--draft-block-size") and i + 1 < args.len) {
            i += 1;
            draft_block_size = try std.fmt.parseInt(u32, args[i], 10);
            draft_block_size_explicit = true;
        } else if (std.mem.eql(u8, args[i], "--metrics")) {
            metrics_enabled = true;
        } else if (std.mem.eql(u8, args[i], "--strict-model-ids")) {
            server_mod.g_strict_model_ids = true;
        } else if (std.mem.eql(u8, args[i], "--api-key") and i + 1 < args.len) {
            i += 1;
            api_key_given = true;
            // Borrowed from argv (lives for the process). Empty ⇒ leave open.
            if (args[i].len > 0) server_mod.g_api_key = args[i];
        } else if (std.mem.eql(u8, args[i], "--api-key-strict")) {
            server_mod.g_api_key_strict = true;
        } else if (std.mem.eql(u8, args[i], "--allow-origins") and i + 1 < args.len) {
            i += 1;
            // Borrowed from argv, like --api-key.
            server_mod.g_allow_origins = args[i];
        } else if (std.mem.eql(u8, args[i], "--api-key-env") and i + 1 < args.len) {
            i += 1;
            api_key_env_given = true;
            // The key read from a named environment variable instead of argv:
            // the process table is world-readable, argv with it. Same
            // borrow-for-the-process lifetime as --api-key; empty/unset
            // leaves the server open, exactly like an empty --api-key.
            // byName needs a null-terminated name; args[i] is a plain
            // slice, so print a `:0` copy (process-lifetime, like the argv
            // borrow --api-key uses).
            const name = std.fmt.allocPrintSentinel(allocator, "{s}", .{args[i]}, 0) catch null;
            if (name) |name_z| {
                if (env.byName(name_z.ptr)) |value| {
                    const key = std.mem.span(value);
                    if (key.len > 0) server_mod.g_api_key = key;
                }
            }
        } else if (std.mem.eql(u8, args[i], "--api-key-file") and i + 1 < args.len) {
            i += 1;
            api_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--lan-share") and i + 1 < args.len) {
            i += 1;
            // Borrowed from argv, like --api-key. serve() starts the LAN
            // subsystem (src/host/lan/lan.zig) once the listener is bound.
            if (args[i].len > 0) server_mod.g_lan_share_spec = args[i];
        } else if (std.mem.eql(u8, args[i], "--lan-name") and i + 1 < args.len) {
            i += 1;
            if (args[i].len > 0) server_mod.g_lan_name = args[i];
        } else if (std.mem.eql(u8, args[i], "--lan-discover")) {
            server_mod.g_lan_discover = true;
        } else if (std.mem.eql(u8, args[i], "--no-drafter")) {
            no_drafter = true;
        } else if (std.mem.eql(u8, args[i], "--no-plugins")) {
            no_plugins = true;
        } else if (std.mem.eql(u8, args[i], "--no-mtp")) {
            enable_mtp = false;
        } else if (std.mem.eql(u8, args[i], "--no-splash")) {
            server_mod.launch().splash = false;
        } else if (std.mem.eql(u8, args[i], "--mtp")) {
            // The default now; still accepted so existing launch lines work,
            // and the way to opt in on CUDA.
            mtp_forced = true;
        } else if (std.mem.eql(u8, args[i], "--mtp-head-kv-quant")) {
            mtp_head_kv_quant = true;
        } else if (std.mem.eql(u8, args[i], "--ple-gpu")) {
            engine_flags.ple_gpu = .on;
        } else if (std.mem.eql(u8, args[i], "--no-ple-gpu")) {
            engine_flags.ple_gpu = .off;
        } else if (std.mem.eql(u8, args[i], "--ane-prefill")) {
            // ANE prefill-MLP offload (perf-plan-aug-17 P5): opt-in, lossy
            // by design (int8 fp16 datapath). Eligibility + machine gates
            // are named [ane] log lines at load.
            ane_prefill = true;
        } else if (std.mem.eql(u8, args[i], "--ane")) {
            server_mod.launch().ane = true;
        } else if (std.mem.eql(u8, args[i], "--ane-slots") and i + 1 < args.len) {
            i += 1;
            ane_slots = ane_lm.parseSlots(args[i]) catch {
                log.err("--ane-slots: expected an integer 1..{d}, got '{s}'\n", .{ ane_lm.max_slots, args[i] });
                std.process.exit(1);
            };
        } else if (@import("sdk/blocks/dit/w8a8.zig").Qwen4Mode.parse(args[i])) |mode| {
            @import("sdk/blocks/dit/w8a8.zig").w8a8State().qwen4 = mode;
        } else if (std.mem.eql(u8, args[i], "--w8a8")) {
            @import("sdk/blocks/dit/w8a8.zig").w8a8State().enabled = true;
        } else if (std.mem.eql(u8, args[i], "--no-w8a8")) {
            @import("sdk/blocks/dit/w8a8.zig").w8a8State().enabled = false;
            @import("sdk/blocks/dit/w8a8.zig").w8a8State().cuda_fp8 = false;
        } else if (std.mem.eql(u8, args[i], "--int8-qk")) {
            @import("sdk/blocks/attention/nax_attention.zig").naxCli().int8_qk_cli = true;
        } else if (std.mem.eql(u8, args[i], "--lm-head-mxfp8")) {
            @import("engines/mlx/transformer.zig").cli().lm_head_mxfp8_cli = true;
        } else if (std.mem.eql(u8, args[i], "--no-lm-head-mxfp8")) {
            @import("engines/mlx/transformer.zig").cli().lm_head_mxfp8_cli = false;
        } else if (std.mem.eql(u8, args[i], "--ane-image")) {
            ane_media.image = true;
        } else if (std.mem.eql(u8, args[i], "--ane-video")) {
            ane_media.video = true;
        } else if (std.mem.eql(u8, args[i], "--ane-audio")) {
            ane_media.audio = true;
        } else if (std.mem.eql(u8, args[i], "--ane-split") and i + 1 < args.len) {
            i += 1;
            const v = std.fmt.parseFloat(f32, args[i]) catch 0;
            if (!(v > 0) or v > 1) {
                log.err("--ane-split must be in (0, 1], got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
            ane_media.share = v;
        } else if (std.mem.eql(u8, args[i], "--dspark")) {
            // DSpark (DeepSeek-V4 draft stages) is OPT-IN: the stages cost
            // ~11 GB resident, so the default leaves them lazy and serves
            // serial. deepseek_v4.initModel reads the env at model load.
            env.set(.MLX_SERVE_DSV4_DSPARK, "1");
        } else if (std.mem.eql(u8, args[i], "--decode-attn-quant")) {
            @import("sdk/blocks/attention/decode_attn_quant.zig").cli().decode_attn_quant_flag = true;
        } else if (std.mem.eql(u8, args[i], "--no-decode-attn-quant")) {
            @import("sdk/blocks/attention/decode_attn_quant.zig").cli().decode_attn_quant_flag = false;
        } else if (std.mem.eql(u8, args[i], "--mtp-min-depth") or std.mem.eql(u8, args[i], "--mtp-max-depth") or std.mem.eql(u8, args[i], "--mtp-depth")) {
            const is_min = std.mem.eql(u8, args[i], "--mtp-min-depth");
            const deprecated = std.mem.eql(u8, args[i], "--mtp-depth");
            if (deprecated) log.warn("{s}\n", .{depth_bounds.deprecated_flag_message});
            i += 1;
            const text: []const u8 = if (i < args.len) args[i] else "";
            const n = (if (deprecated) depth_bounds.parseClamped(text, mtp_mod.MAX_DEPTH) else depth_bounds.parseDepth(text, mtp_mod.MAX_DEPTH)) catch {
                log.err("{s}: expected an integer in 1..{d}; got '{s}'\n", .{ args[i - 1], mtp_mod.MAX_DEPTH, text });
                std.process.exit(1);
            };
            if (is_min) engine_flags.mtp_depth_min = n else engine_flags.mtp_depth_max = n;
        } else if (std.mem.eql(u8, args[i], "--mtp-typical") and i + 1 < args.len) {
            i += 1;
            mtp_typical_raw = args[i];
        } else if ((std.mem.eql(u8, args[i], "--mtp-tokenv3") or std.mem.eql(u8, args[i], "--mtp-cascade")) and i + 1 < args.len) {
            i += 1;
            mtp_tokenv3_raw = args[i];
        } else if (std.mem.eql(u8, args[i], "--mtp-greedy-tail")) {
            engine_flags.mtp_greedy_tail = true;
        } else if (std.mem.eql(u8, args[i], "--max-mtp-ctx") and i + 1 < args.len) {
            i += 1;
            engine_flags.max_mtp_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--mtp-history-window") and i + 1 < args.len) {
            i += 1;
            // 0 = full history; otherwise the last-N-token window applied
            // above mtp.HISTORY_WINDOW_THRESHOLD (set-once module override,
            // same contract as --prefill-chunk).
            engine_flags.mtp_history_window = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--reasoning-budget") and i + 1 < args.len) {
            i += 1;
            reasoning_budget = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--log-level") and i + 1 < args.len) {
            i += 1;
            if (log.Level.fromString(args[i])) |level| {
                log.setLevel(level);
                log_level_explicit = true;
            }
        } else if (std.mem.eql(u8, args[i], "--log-file") and i + 1 < args.len) {
            i += 1;
            log_file_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--warmup-eager")) {
            warmup_eager = true;
        } else if (std.mem.eql(u8, args[i], "--no-warmup-eager")) {
            warmup_eager = false;
        } else if (std.mem.eql(u8, args[i], "--warmup-full")) {
            warmup_full = true;
        } else if (std.mem.eql(u8, args[i], "--prefill-chunk") and i + 1 < args.len) {
            i += 1;
            // `explicit` disables the machine-sized pin, so only a real width
            // earns it — a typo'd value keeps the defaults (flag-absent
            // behavior), never a silent 8192 that also switches sizing off.
            if (std.fmt.parseInt(usize, args[i], 10)) |v| {
                if (v > 0) engine_flags.prefill_chunk = v;
            } else |_| {}
        } else if (std.mem.eql(u8, args[i], "--prefill-trace")) {
            engine_flags.prefill_trace = true;
        } else if (std.mem.eql(u8, args[i], "--no-prefix-cache-ram")) {
            server_mod.launch().prefix_cache_ram_enabled = false;
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-entries") and i + 1 < args.len) {
            i += 1;
            server_mod.launch().prefix_cache_capacity = std.fmt.parseInt(u32, args[i], 10) catch 1;
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-mem") and i + 1 < args.len) {
            // Wave 1.B — KV-bytes budget for the hot prefix cache. Accepts
            // `<n>{KB,MB,GB}` (a bare number is GB), or `0`/`off` to disable
            // the byte budget entirely (count cap from --prefix-cache-entries
            // still applies).
            i += 1;
            server_mod.launch().prefix_cache_mem_bytes = cli_mod.parseSizeArg(args[i]) catch {
                log.err("--prefix-cache-mem: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            server_mod.launch().prefix_cache_mem_explicit = true;
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-disk") and i + 1 < args.len) {
            // SSD tier for the hot prefix cache: previously-seen prefixes are
            // persisted as chunked safetensors and restored across restarts
            // and RAM evictions instead of recomputed. Byte budget with the
            // same size grammar as --prefix-cache-mem; `0`/`off` disables.
            i += 1;
            server_mod.launch().prefix_cache_disk_bytes = cli_mod.parseSizeArg(args[i]) catch {
                log.err("--prefix-cache-disk: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-valkey") and i + 1 < args.len) {
            i += 1;
            const parsed = @import("sdk/util/valkey_url.zig").parse(args[i]) catch |err| {
                log.err("--prefix-cache-valkey: invalid endpoint ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            server_mod.launch().prefix_cache_valkey = if (parsed != null) args[i] else "";
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-valkey-namespace") and i + 1 < args.len) {
            i += 1;
            server_mod.launch().prefix_cache_valkey_namespace = @import("sdk/util/valkey_url.zig").validateNamespace(args[i]) catch {
                log.err("--prefix-cache-valkey-namespace: invalid namespace '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--recall")) {
            engine_flags.recall = true;
        } else if (std.mem.eql(u8, args[i], "--recall-shared")) {
            engine_flags.recall_shared = true;
            engine_flags.recall = true;
        } else if (std.mem.eql(u8, args[i], "--recall-read-only")) {
            engine_flags.recall_read_only = true;
            engine_flags.recall = true;
        } else if (std.mem.eql(u8, args[i], "--recall-dir") and i + 1 < args.len) {
            i += 1;
            engine_flags.recall_dir = args[i];
            engine_flags.recall = true;
        } else if (std.mem.eql(u8, args[i], "--recall-gib") and i + 1 < args.len) {
            i += 1;
            recall_gib = std.fmt.parseFloat(f64, args[i]) catch {
                log.err("--recall-gib: expected a number of GiB, e.g. 0.5 or 2; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            if (!std.math.isFinite(recall_gib) or recall_gib <= 0) {
                log.err("--recall-gib: expected a positive number of GiB; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
            engine_flags.recall = true;
        } else if (std.mem.eql(u8, args[i], "--shutdown-persist-secs") and i + 1 < args.len) {
            i += 1;
            server_mod.shutdown_persist_secs = std.fmt.parseInt(u32, args[i], 10) catch {
                log.err("--shutdown-persist-secs: expected whole seconds (0 = off); got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--tokenize-cache-entries") and i + 1 < args.len) {
            // Iteration 2 (perf-plan Phase 4 #3): caps the per-LoadedModel
            // chat-template tokenize cache. 0 = off (every request re-
            // renders+re-tokenizes, mirrors pre-Iteration-2 behavior).
            i += 1;
            server_mod.tokenize_cache_entries = std.fmt.parseInt(u32, args[i], 10) catch 4;
        } else if (std.mem.eql(u8, args[i], "--llama-cache-entries") and i + 1 < args.len) {
            i += 1;
            server_mod.llama_settings.seqs = parseLlamaInt(args[i], "--llama-cache-entries", 1, llama_load.max_seqs);
        } else if (std.mem.eql(u8, args[i], "--llama-mtp-drafts") and i + 1 < args.len) {
            i += 1;
            server_mod.llama_settings.mtp_drafts = parseLlamaInt(args[i], "--llama-mtp-drafts", 0, llama_policy.max_drafts);
        } else if (std.mem.eql(u8, args[i], "--llama-ubatch") and i + 1 < args.len) {
            i += 1;
            server_mod.llama_settings.ubatch = parseLlamaInt(args[i], "--llama-ubatch", 0, 8192);

        } else if (std.mem.eql(u8, args[i], "--ssm-checkpoint-stride") and i + 1 < args.len) {
            // Phase 1 (perf-plan): per-position SSM/conv state snapshots during
            // chunked prefill enable multi-turn warm reuse on hybrid SSM
            // architectures. 0 disables (legacy behavior: hybrid bypasses the
            // hot prefix cache); default 128.
            i += 1;
            server_mod.launch().ssm_checkpoint_stride = std.fmt.parseInt(u32, args[i], 10) catch 128;
        } else if (std.mem.eql(u8, args[i], "--ssm-checkpoint-max") and i + 1 < args.len) {
            i += 1;
            server_mod.launch().ssm_checkpoint_max = std.fmt.parseInt(u32, args[i], 10) catch 16;
        } else if (std.mem.eql(u8, args[i], "--os-reserve-gib") and i + 1 < args.len) {
            i += 1;
            @import("sdk/util/system.zig").osReserveOverride().* = status.parseOsReserveGib(args[i]) catch {
                log.err("--os-reserve-gib: expected an integer 0..64, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--gpu-ceiling-gib") and i + 1 < args.len) {
            i += 1;
            gpu_ceiling_gib = memory_ceiling.parseGpuCeilingGib(args[i]) catch {
                log.err("--gpu-ceiling-gib: expected an integer {d}..{d}, got '{s}'\n", .{ memory_ceiling.min_ceiling_gib, memory_ceiling.max_ceiling_gib, args[i] });
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--memory-preset") and i + 1 < args.len) {
            i += 1;
            memory_preset = memory_ceiling.parseMemoryPreset(args[i]) catch {
                log.err("--memory-preset: expected one of {s}, got '{s}'\n", .{ memory_ceiling.memory_preset_list, args[i] });
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--wired-margin-gib") and i + 1 < args.len) {
            i += 1;
            server_mod.serverState().wired_limit_margin_bytes = server_mod.parseWiredMarginGib(args[i]) catch {
                log.err("--wired-margin-gib: expected an integer 2..32, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--llama-kv-quant") and i + 1 < args.len) {
            // Accepts `off`/`f16` (default; F16), `q8`/`8`/`Q8_0` (~2×
            // compression, near-lossless), `q4`/`4`/`Q4_0` (~4× compression,
            // some quality impact). Auto-enables flash-attn in the shim
            // because llama's plain SDPA needs F16/F32 KV.
            i += 1;
            if (llama_load.LlamaKvQuant.fromString(args[i])) |q| {
                server_mod.llama_settings.kv_quant = q;
            } else {
                log.err("--llama-kv-quant: expected off|q8|q4 (or 8/4), got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--prefill-decode-share") and i + 1 < args.len) {
            i += 1;
            decode_share_flag = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-concurrent") and i + 1 < args.len) {
            i += 1;
            server_mod.max_concurrent = std.fmt.parseInt(u32, args[i], 10) catch 1;
            server_mod.launch().max_concurrent = server_mod.max_concurrent;
        } else if (std.mem.eql(u8, args[i], "--model-dir") and i + 1 < args.len) {
            // REPEATABLE. A user's library can live in more than one place (the
            // app's download folder, an external drive, an LM Studio tree), and
            // with one root the others are invisible to /v1/models even though
            // the picker lists them. Extras past the cap are refused loudly —
            // silently dropping a folder the user asked us to scan is the
            // silent-flag-eater class.
            i += 1;
            if (models_root == null) {
                models_root = args[i];
            } else if (extra_roots_n < extra_roots.len) {
                extra_roots[extra_roots_n] = args[i];
                extra_roots_n += 1;
            } else {
                log.err("--model-dir: at most {d} folders (got one more: {s})\n", .{ extra_roots.len + 1, args[i] });
                std.process.exit(1);
            }
            const l = server_mod.launch();
            if (l.model_roots_len < l.model_roots_buf.len) {
                l.model_roots_buf[l.model_roots_len] = args[i];
                l.model_roots_len += 1;
            }
        } else if (std.mem.eql(u8, args[i], "--max-resident-models") and i + 1 < args.len) {
            // Plan 05 Phase D: cap on .ready entries in the registry.
            // ensureLoaded evicts LRU before loading when this would be exceeded.
            i += 1;
            max_resident_models = std.fmt.parseInt(u32, args[i], 10) catch 3;
            if (max_resident_models == 0) max_resident_models = 1;
        } else if (std.mem.eql(u8, args[i], "--max-resident-mem") and i + 1 < args.len) {
            // Plan 05 Phase D: cap on summed resident bytes. Accepts the
            // same suffixes as --prefix-cache-mem. Special string "auto"
            // (or default 0) → the GPU working-set limit.
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) {
                max_resident_mem = 0;
            } else {
                max_resident_mem = cli_mod.parseSizeArg(args[i]) catch {
                    log.err("--max-resident-mem: expected '<n>{{MB,GB,KB}}' or 'auto'; got '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
                max_resident_mem_explicit = true;
            }
        } else if (std.mem.eql(u8, args[i], "--idle-evict-secs") and i + 1 < args.len) {
            // Idle eviction window. When set, `server.idleEvictLoop` unloads
            // .ready entries (refcount==0) whose last_used_ms is older than
            // this. Default off — eviction is on-demand only.
            i += 1;
            const n = std.fmt.parseInt(u32, args[i], 10) catch 0;
            idle_evict_secs = if (n > 0) n else null;
        } else if (std.mem.eql(u8, args[i], "--kv-quant") and i + 1 < args.len) {
            i += 1;
            if (KVQuantConfig.fromString(args[i])) |cfg| {
                kv_quant_config = cfg.servable("--kv-quant") orelse std.process.exit(1);
            } else {
                log.err("--kv-quant: expected one of {{off, 4, 8, sym8gs16}}; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--engine") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) {
                engine_override = null;
            } else if (std.mem.eql(u8, args[i], "llama")) {
                engine_override = .llama;
            } else {
                log.err("--engine: expected one of {{auto, llama}}; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--mlx-gguf")) {
            mlx_gguf_enabled = true;
        } else if (std.mem.eql(u8, args[i], "--ablation-profiles") and i + 1 < args.len) {
            i += 1;
            ablation_profiles = args[i];
        } else if (std.mem.eql(u8, args[i], "--ablation-key-file") and i + 1 < args.len) {
            i += 1;
            ablation_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--cache-transfer")) {
            cache_transfer_loopback = true;
        } else if (std.mem.eql(u8, args[i], "--cache-transfer-key-file") and i + 1 < args.len) {
            i += 1;
            cache_transfer_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--kv-attn-mode") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "dense")) {
                kv_attn_mode = .dense;
            } else if (std.mem.eql(u8, args[i], "fused")) {
                kv_attn_mode = .fused;
            } else if (std.mem.eql(u8, args[i], "auto")) {
                kv_attn_mode = .auto;
            } else {
                log.err("--kv-attn-mode: expected 'dense', 'fused' or 'auto'; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
        } else {
            // Nothing above consumed it. This loop used to end here with no
            // else at all, so an unrecognized argument was dropped in SILENCE
            // — `--model=<path>` (the '='-joined form none of the arms match)
            // booted a clean-looking headless server that then auto-picked
            // some other model. A launcher that ignores what it was asked for
            // is worse than one that refuses to start.
            const reason = cli_mod.classifyUnparsedArg(args[i], i + 1 == args.len);
            log.err("unrecognized argument '{s}' — {s}\n", .{ args[i], reason.hint() });
            std.process.exit(1);
        }
    }
    if (memory_ceiling.ceilingFlag(gpu_ceiling_gib, memory_preset) catch {
        log.err("--gpu-ceiling-gib and --memory-preset both set the GPU ceiling: give one\n", .{});
        std.process.exit(1);
    }) |c| memory_ceiling.forceGpuCeiling(c.bytes, c.flag);

    // The key has one source: a launch line naming two of the three silently
    // picks whichever arm runs last, which is not what was asked for.
    {
        var sources: usize = 0;
        if (api_key_given) sources += 1;
        if (api_key_env_given) sources += 1;
        if (api_key_file != null) sources += 1;
        if (sources > 1) {
            log.err("--api-key, --api-key-env and --api-key-file all set the API key: give one\n", .{});
            std.process.exit(1);
        }
    }
    const host = server_mod.bindHost(host_arg, server_mod.g_lan_share_spec != null);

    // Fail closed: an explicitly requested key file that cannot be loaded
    // stops the launch, it never falls back to an open server. The error
    // names the path and the reason, never the key itself.
    if (api_key_file) |path| {
        if (path.len == 0) {
            log.err("--api-key-file refused: the path is empty\n", .{});
            std.process.exit(1);
        }
        const key = keyfile.readTrimmedKey(allocator, path) catch |e| {
            log.err("--api-key-file {s} refused: {s}\n", .{ path, keyfile.reason(e) });
            std.process.exit(1);
        };
        if (key.len == 0) {
            log.err("--api-key-file {s} refused: the file is empty (or only whitespace)\n", .{path});
            std.process.exit(1);
        }
        // Allocated for the process, like the argv borrow --api-key uses.
        server_mod.g_api_key = key;
    }
    if (!server_mod.mtpAllowedByDefault(mtp_forced, mlx.metalKernelsAvailable(), mlx.cudaAvailable())) enable_mtp = false;

    // One value for the three media seams (they run under gen.zig with no
    // server config in reach); the env stays the benching override.
    ane_mod.aneState().media_offload = ane_media;

    engine_flags.prefill_decode_share = mlx_engine.resolveDecodeShare(decode_share_flag) catch {
        log.err("--prefill-decode-share: expected a number >= 0 (above 0.9 clamps to 0.9), got '{s}'\n", .{decode_share_flag.?});
        std.process.exit(1);
    };

    engine_flags.mtp_head_kv_quant = mtp_head_kv_quant;
    engine_flags.mtp_acceptance = mtp_acceptance.parse(mtp_typical_raw, mtp_tokenv3_raw) catch |err| {
        log.err("MTP acceptance settings: {s} (--mtp-typical needs d > 0; --mtp-tokenv3 needs 0 <= a <= 1; choose one)\n", .{@errorName(err)});
        std.process.exit(1);
    };

    depth_bounds.validate(.{ .min = engine_flags.mtp_depth_min, .max = engine_flags.mtp_depth_max }) catch {
        log.err("--mtp-min-depth {d} is above --mtp-max-depth {d}\n", .{ engine_flags.mtp_depth_min, engine_flags.mtp_depth_max });
        std.process.exit(1);
    };
    engine_flags.recall_gib = recall_gib;
    engine_flags.recall_io = io;
    mlx_engine.api().configure(&engine_flags);

    // Subcommand plumbing: `run <model>` supplies the model dir + serve
    // mode; `run`/`serve` default the discovery root to ~/.mlx-serve/models
    // so every pulled model is loadable by name (Ollama-style).
    var default_models_root_storage: ?[]u8 = null;
    defer if (default_models_root_storage) |r| allocator.free(r);
    if (run_model_dir) |d| {
        model_dir = d;
        serve_mode = true;
    }
    // The MLX plugin seam (FsPackDir) is absolute-only while the embedded GGUF
    // engines take a relative path: resolve --model once so every engine serves
    // the one name and a refusal names the absolute path it looked for.
    // std.c.getcwd has no Windows import library, so Windows keeps the name as
    // given (its behavior is unchanged).
    var model_dir_abs: ?[]u8 = null;
    defer if (model_dir_abs) |p| allocator.free(p);
    if (model_dir.len > 0 and !std.fs.path.isAbsolute(model_dir) and
        @import("builtin").os.tag != .windows)
    {
        var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
        const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
        const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
        model_dir_abs = try cli_mod.absolutizeModelPath(allocator, cwd, model_dir);
        model_dir = model_dir_abs.?;
    }
    // An adapter needs a model to adapt: the launch keys on the resolved `--model` dir (a `run <model>`
    // subcommand's dir included), read by every load of that model.
    if (lora_single != null or lora_module_n > 0) {
        if (!model_explicit and run_model_dir == null) {
            log.err("--lora / --lora-module need --model <dir> to adapt\n", .{});
            std.process.exit(1);
        }
        // Paths are checked here, not while parsing: an adapter under no --model is the louder
        // refusal, and a bad path is on our side of the load — an exit-1 launch refusal, never a
        // load failure after the model is billed. A spec is absolute before it resolves (a PEFT
        // dir to its weights file): validatePath alone refuses the directory layout.
        if (lora_single) |*l| l.path = loraAbs(io, allocator, l.path);
        for (lora_modules[0..lora_module_n]) |*m| m.path = loraAbs(io, allocator, m.path);
        const primary_id = dirBasename(model_dir);
        for (lora_modules[0..lora_module_n]) |m| {
            if (lora_stack.aliasShadows(m.alias, primary_id, &.{})) loraRefuseShadow(m.alias);
        }
        if (lora_single) |l| loraAdmit(io, allocator, l.path) catch |e| loraRefuse(e, l.path);
        for (lora_modules[0..lora_module_n]) |m| loraAdmit(io, allocator, m.path) catch |e| loraRefuse(e, m.path);
        lora_stack.setLaunch(model_dir, lora_single, lora_modules[0..lora_module_n]);
    }
    // A GLP vector steers one model: the launch keys on the resolved `--model` dir too, read by that model's load.
    if (glp_alpha != null and glp_path == null) {
        log.err("--glp-alpha needs --glp <file>\n", .{});
        std.process.exit(1);
    }
    if (glp_path) |path| {
        if (!model_explicit and run_model_dir == null) {
            log.err("--glp needs --model <dir> to steer\n", .{});
            std.process.exit(1);
        }
        var why: [512]u8 = undefined;
        const v = allocator.create(glp_stack.Vector) catch std.process.exit(1);
        v.* = glp_stack.read(allocator, io, path, &why) catch {
            log.err("[glp] {s} refused: {s}\n", .{ path, std.mem.sliceTo(&why, 0) });
            std.process.exit(1);
        };
        const alpha = glp_alpha orelse v.alpha_default;
        glp_stack.setLaunch(model_dir, .{ .vector = v, .alpha = alpha });
        log.info("[glp] {s}: {d} layers {d}..{d}, width {d}, alpha {d}\n", .{ v.name, v.layers.len, v.layers[0], v.layers[v.layers.len - 1], v.width, alpha });
    }
    if (use_default_models_root) serve_mode = true;
    // Offline mode is one --prompt; without one, serving is the default (--serve stays accepted).
    if (prompt == null) serve_mode = true;
    // An unspecified `--model-dir` falls back to the shared models root that
    // `pull`/`list`/the app already agree on. Gated so `--model <path> --serve`
    // still serves exactly the one model it named (cli.shouldDefaultModelsRoot).
    if (models_root == null and cli_mod.shouldDefaultModelsRoot(.{
        .subcommand = use_default_models_root,
        .serve_mode = serve_mode,
        .has_explicit_model = model_dir.len > 0,
    })) {
        const home = std.mem.span(env.get(.HOME) orelse "/tmp");
        default_models_root_storage = try cli_mod.modelsRootPath(allocator, home);
        models_root = default_models_root_storage;
    }

    // `mlx-serve run` on a TTY quiets logs to warn (unless --log-level was
    // given) BEFORE the models-root scan below — discovery's per-directory
    // `[discovery] skip …` info lines would otherwise spam the chat REPL.
    if (repl_after_serve and !log_level_explicit) log.setLevel(.warn);

    // Persist the server log. The macOS app only keeps stderr in a 64 KB
    // in-memory ring, so a server that crashed or was restarted takes its
    // history with it — exactly when you need it (see the pi
    // session post-mortem). Serving paths only; `pull`/`list` stay quiet.
    //
    // NOTE: opened AFTER `--log-level` is parsed (so the level gates what
    // reaches disk) and BEFORE model discovery/loading (so weight-load and
    // auto-context lines land in the file).
    if (serve_mode or repl_after_serve) {
        var log_path_buf: [1024]u8 = undefined;
        const chosen: ?[]const u8 = if (log_file_arg) |a|
            (if (std.mem.eql(u8, a, "off") or std.mem.eql(u8, a, "none")) null else a)
        else if (env.get(.HOME)) |h|
            log.defaultLogPath(&log_path_buf, std.mem.span(h), port) catch null
        else
            null;
        if (chosen) |p| {
            if (log.openFile(p, log.default_max_bytes)) |_| {
                log.info("Logging to {s} (rotates at {d} MB)\n", .{ p, log.default_max_bytes / (1024 * 1024) });
            } else |e| {
                log.warn("could not open log file {s}: {s} (stderr only)\n", .{ p, @errorName(e) });
            }
        }
    }
    defer log.closeFile();

    // Outside plugins, before discovery reads any pack: once, on the main thread, when plugins.json switches them on.
    if (serve_mode) @import("host/plugins/loader.zig").loadAtStartup(io, allocator, &@import("plugins/registry.zig").entries, no_plugins, @import("mlx_stamp").bytes);

    // Plan 05 Phase 1: model discovery. When --model-dir is passed, scan
    // the directory for subdirectories containing config.json. The
    // discovered list is published via /v1/models. v1: routing still goes
    // to a single loaded model — if --model isn't set, pick the first
    // discovered. v2 (plan 05 phases 2-5) adds on-demand load and LRU.
    var discovery_storage: ?model_discovery.DiscoveryResult = null;
    defer if (discovery_storage) |*d| d.deinit();
    if (models_root) |root| {
        // Every `--model-dir`, first-wins on a repeated id (see
        // `discoverModelsMany` for why de-dup is not optional here).
        var roots_buf: [8][]const u8 = undefined;
        roots_buf[0] = root;
        for (extra_roots[0..extra_roots_n], 0..) |r, n| roots_buf[n + 1] = r;
        const roots = roots_buf[0 .. 1 + extra_roots_n];
        discovery_storage = model_discovery.discoverModelsMany(io, allocator, roots) catch |err| blk: {
            log.warn("--model-dir scan failed: {s}\n", .{@errorName(err)});
            break :blk null;
        };
        if (discovery_storage) |*d| {
            if (roots.len == 1) {
                log.info("Discovered {d} model(s) under {s}:\n", .{ d.models.len, root });
            } else {
                log.info("Discovered {d} model(s) under {d} folders:\n", .{ d.models.len, roots.len });
                for (roots) |r| log.info("  (scanning {s})\n", .{r});
            }
            for (d.models) |m| {
                if (m.bytes_on_disk) |b| {
                    log.info("  - {s} ({d:.1} GB)\n", .{ m.id, @as(f64, @floatFromInt(b)) / 1_073_741_824.0 });
                } else {
                    log.info("  - {s}\n", .{m.id});
                }
            }
            // No auto-select: when `--model` is omitted but `--model-dir` is
            // present, the server starts HEADLESS (no primary model). All
            // discovered models are registered as stubs and load on demand via
            // `/v1/load-model` — chat OR media. The headless branch in the
            // serve block below handles this.
        }
    }
    if (discovery_storage) |*d| for (lora_modules[0..lora_module_n]) |m| {
        for (d.models) |dm| {
            if (lora_stack.aliasShadows(m.alias, dm.id, &.{})) loraRefuseShadow(m.alias);
        }
    };
    // In serve mode, check if the port is already in use before loading the model
    // (model loading takes seconds — fail fast instead of wasting time)
    if (serve_mode) {
        if (portInUse(io, port)) {
            log.err("Port {d} is already in use — another mlx-serve instance may be running.\n", .{port});
            log.err("Stop it first (pkill -f mlx-serve) or use a different port (--port {d}).\n", .{port + 1});
            std.process.exit(1);
        }
        // Above every serve dispatch (GGUF/headless/media return early below).
        if (host_arg == null and server_mod.g_lan_share_spec == null)
            log.info("Serving this machine only; add --host 0.0.0.0 to let other devices and containers connect.\n", .{});
    }

    // `mlx-serve run` on a TTY: chat REPL on a side thread. It polls
    // /health until the model is up, then drives the server's own /api/chat
    // (Ollama NDJSON) endpoint. (Logs were already quieted to warn above,
    // before discovery, so streamed tokens aren't interleaved with [info]
    // lines.)
    if (repl_after_serve and serve_mode) {
        const t = std.Thread.spawn(.{}, replThreadMain, .{ allocator, io, port }) catch |err| blk: {
            log.warn("could not start chat REPL: {s}\n", .{@errorName(err)});
            break :blk null;
        };
        if (t) |thread| thread.detach();
    }

    // Observability: allocate the metrics core once (when --metrics is on) and
    // publish it via the server-global `g_metrics`. Declared here — above every
    // serve-dispatch path (GGUF/llama, headless, media, and the primary MLX
    // path) — so `server_mod.serve()` spawns the gauge sampler + routes /metrics
    // regardless of engine, and each LoadParams builder reads it back into the
    // scheduler's per-request sink via `.metrics = server_mod.g_metrics`. The
    // instance lives on this stack frame for the whole process lifetime; the
    // defer clears the global so an early serve() failure can't leave it
    // dangling. Off (the default) → null: a single per-request branch, no cost.
    var metrics_instance: ?metrics_mod.Metrics = if (metrics_enabled) metrics_mod.Metrics.init() else null;
    if (metrics_instance) |*m| {
        m.process_start_time_seconds.set(@intCast(@max(0, io_util.nowSecs(io))));
        server_mod.g_metrics = m;
    }
    defer server_mod.g_metrics = null;
    server_mod.g_cache_transfer = @import("host/http/auth.zig").launchCacheTransfer(allocator, cache_transfer_loopback, cache_transfer_key_file, server_mod.g_api_key) catch std.process.exit(1);
    defer server_mod.g_cache_transfer = .disabled;

    // ── GGUF early-branch: route to an embedded engine ──
    //
    // A `.gguf` that `--mlx-gguf` does not claim goes to the embedded llama.cpp
    // engine (`lib/llama_shim/` + `src/engines/llama/bridge.zig`). Any path ending in `.gguf` (or a directory
    // containing one) bypasses the MLX safetensors path entirely. Both offline
    // (`--prompt`) and serve (`--serve`) modes are wired; serve constructs a stub
    // LoadedModel whose request handlers route through the engine.
    // Metal has a kernel for every ggml type; CUDA has the ported decoders and declines the rest by name.
    if (mlx_gguf_enabled and !mlx_gguf.kernels.backendHasKernels())
        log.warn("[gguf] --mlx-gguf needs Metal or CUDA kernels; GGUFs go to llama.cpp on this backend\n", .{});
    mlx_gguf.claimState().enabled = mlx_gguf_enabled and engine_override == null and mlx_gguf.kernels.backendHasKernels();
    // The model's engine setting outranks `--engine`, as every per-model setting outranks its flag.
    const gguf_setting = model_settings_mod.ggufEngineFor(allocator, io, model_dir);
    const mlx_gguf_path = if (gguf_setting == null) mlx_gguf.servablePath(io, allocator, model_dir) else null;
    defer if (mlx_gguf_path) |p| allocator.free(p);
    if (mlx_gguf_path != null) log.info("[gguf] engine: mlx (src/sdk/quant/gguf)\n", .{});
    // Every text-gen serve path takes the PLD defaults from this ONE value —
    // see `server.PldDefaults`. Built after arg parsing so it can't capture a
    // pre-flag default, and passed whole so a path can't honor `--pld` while
    // dropping the two lengths next to it (which is precisely what headless
    // mode did).
    const cli_pld = server_mod.PldDefaults.fromCli(enable_pld, pld_draft_len, pld_key_len);
    const spec_flags: SpecLoadFlags = .{
        .no_drafter = no_drafter,
        .mtp_enabled = enable_mtp,
        .mtp_depth = engine_flags.mtp_depth_max,
        .draft_block_size = draft_block_size,
        .draft_block_size_explicit = draft_block_size_explicit,
    };

    if (mlx_gguf_path == null and isGgufPath(io, model_dir)) {
        const chosen: gguf_meta.Engine = gguf_setting orelse engine_override orelse .llama;
        // Refused here, where `--model` still names what the launch keyed on: llama.cpp opens the file inside it.
        const unapplied: ?[]const u8 = if (lora_single != null or lora_module_n > 0) "LoRA adapter" else if (glp_path != null) "GLP vector" else null;
        if (unapplied) |what| {
            log.err("{s}: {s} applies no {s}; serve it on MLX (--mlx-gguf) or drop the flag\n", .{ model_dir, engines_served.displayName(engines_served.fromGguf(chosen)), what });
            std.process.exit(1);
        }
        if (serve_mode) {
            const discovery_for_registry = discovery_storage;
            discovery_storage = null; // ownership moves to the registry
            try runGgufServe(io, allocator, model_dir, chosen, discovery_for_registry, host, port, ctx_size, timeout, reasoning_budget, if (temp_explicit) temperature else null, thinking_temp_flag, top_p_flag, top_k_flag, max_resident_models, max_resident_mem, max_resident_mem_explicit, idle_evict_secs, kv_quant_config, cli_pld, spec_flags);
            return;
        }
        // Offline mode only runs with --prompt.
        try runGgufOffline(io, allocator, model_dir, chosen, prompt.?, max_tokens, temperature);
        return;
    }

    // Print MLX version
    var ver = mlx.mlx_string_new();
    defer _ = mlx.mlx_string_free(ver);
    try mlx.check(mlx.mlx_version(&ver));
    log.info("mlx-serve {s} (MLX {s})\n", .{ display_version, mlx.mlx_string_data(ver) });
    if (comptime build_options.m3_ultra) log.info("Build profile: m3-ultra (llama.cpp/ANE excluded, NAX disabled)\n", .{});

    // Echo the resolved arguments — makes drafter/target mismatches obvious
    // from the log without having to scroll through the whole launch line in
    // the parent's process listing.
    log.info("[args] model: {s}\n", .{model_dir});
    if (drafter_dir) |dir| {
        log.info("[args] drafter: {s} (block_size={d}{s})\n", .{
            dir,
            draft_block_size,
            if (draft_block_size_explicit) "" else ", auto",
        });
    } else {
        log.info("[args] drafter: <none>\n", .{});
    }
    if (serve_mode) {
        log.info("[args] serve: {s}:{d}, ctx-size={d}, pld={s}, no-vision={}, prevent-sleep={}\n", .{
            host,
            port,
            ctx_size,
            if (enable_pld) "on" else "off",
            no_vision,
            engine_flags.prevent_sleep,
        });
    }
    switch (kv_quant_config.scheme) {
        .off => log.info("[args] kv-quant: off\n", .{}),
        .affine => log.info("[args] kv-quant: affine {d}-bit (group={d})\n", .{ kv_quant_config.bits, kv_quant_config.group_size }),
        .sym_i8 => log.info("[args] kv-quant: sym_i8 {d}-bit (group={d})\n", .{ kv_quant_config.bits, kv_quant_config.group_size }),
    }
    log.info("[args] kv-attn-mode: {s}\n", .{@tagName(kv_attn_mode)});
    server_mod.g_ablation = ablation_api.launch(allocator, io, ablation_profiles, ablation_key_file) catch std.process.exit(1);

    // Set GPU as default
    var metal_avail: bool = false;
    try mlx.check(mlx.mlx_metal_is_available(&metal_avail));
    log.info("Metal GPU: {}\n", .{metal_avail});

    if (metal_avail) {
        const gpu_dev = mlx.mlx_device_new_type(.gpu, 0);
        defer _ = mlx.mlx_device_free(gpu_dev);
        try mlx.check(mlx.mlx_set_default_device(gpu_dev));
        const dev = @import("mlx/device.zig").device();
        if (dev.isM3Ultra()) {
            log.info("Device profile: {s} (gen {d}, dies {d}, {d} GPU cores, {d} GiB RAM, nax={})\n", .{
                if (dev.isM3Ultra512()) "m3-ultra-512" else "m3-ultra",
                dev.gen,
                dev.dies,
                dev.gpu_cores,
                dev.ram_bytes >> 30,
                dev.nax,
            });
            if (dev.isM3Ultra512()) {
                const before = server_mod.launch().prefix_cache_mem_bytes;
                const after = profilePrefixCacheMem(true, before, server_mod.launch().prefix_cache_mem_explicit);
                if (after != before) {
                    server_mod.launch().prefix_cache_mem_bytes = after;
                    log.info("[hot-cache] m3-ultra-512 profile: prefix cache budget {d} -> {d} MB (--prefix-cache-mem overrides)\n", .{ before >> 20, after >> 20 });
                }
            }
        }
    }

    // Seed MLX RNG with current wall-clock time for non-deterministic sampling
    _ = mlx.mlx_random_seed(@intCast(std.Io.Timestamp.now(io, .real).toMilliseconds()));

    if (dist_mode) |mode| {
        const coordinator = dist_coordinator orelse {
            log.err("--dist needs --dist-coordinator IP:PORT (this Mac's address the worker connects to)\n", .{});
            std.process.exit(1);
        };
        const device = dist_device orelse {
            log.err("--dist needs --dist-device rdma_enX (the RDMA port facing the worker; see `ibv_devinfo`)\n", .{});
            std.process.exit(1);
        };
        const group_model = dist_model orelse if (model_dir.len > 0) model_dir else {
            log.err("--dist needs --dist-model DIR (or --model): the model the two Macs serve together\n", .{});
            std.process.exit(1);
        };
        log.info("[dist] cluster host at {s}: the worker can join any time\n", .{coordinator});
        try err_name.check(mlx_engine.api().cluster_connect(io, allocator, coordinator, device, @backingInt(mode), group_model, dist_split, dist_size, dist_join_timeout));
    }

    if (serve_mode) {
        // Headless boot: `--model-dir` given, no `--model`. Start with no
        // primary model; everything (chat + media) loads on demand through the
        // registry. The app uses this so a single server hosts chat + image +
        // audio + video, coexisting under one memory budget.
        if (model_dir.len == 0) {
            const discovery_for_registry = discovery_storage;
            discovery_storage = null; // ownership moves to the registry
            try runHeadlessServe(io, allocator, discovery_for_registry, dist_model orelse "", drafter_dir orelse "", host, port, ctx_size, timeout, reasoning_budget, thinking_temp_flag, max_resident_models, max_resident_mem, max_resident_mem_explicit, idle_evict_secs, kv_quant_config, cli_pld, spec_flags);
            return;
        }

        // Native media generation (image FLUX / audio Qwen3-TTS / video LTX):
        // these bypass the MLX transformer but are now hosted by the ONE main
        // server via the registry (modality engine on the LoadedModel). Peek
        // model_type from config.json BEFORE the transformer-shaped parseConfig
        // and route the primary model through the media serve path.
        if (gen_mod.detectModality(io, allocator, model_dir)) |modality| {
            const discovery_for_registry = discovery_storage;
            discovery_storage = null; // ownership moves to the registry
            try runGenServe(io, allocator, model_dir, modality, discovery_for_registry, host, port, ctx_size, timeout, reasoning_budget, max_resident_models, max_resident_mem, max_resident_mem_explicit, idle_evict_secs, kv_quant_config, cli_pld, spec_flags);
            return;
        }
    }

    // Parse config — heap allocate so the LoadedModel can take ownership
    // (Plan 05). Free path in serve_mode = registry.deinit; offline mode =
    // explicit defer on `config_storage`.
    const config_storage = try allocator.create(model_mod.ModelConfig);
    var config_owned_by_registry = false;
    // defer-only, NOT errdefer + defer: a plain `defer` already runs on the
    // error-return path, so pairing it with an errdefer that has the same body
    // frees the resource twice on error (double-free / SIGSEGV). The runtime
    // `owned_by_registry` guard makes the single defer correct on every exit.
    // `create` hands back UNINITIALIZED memory and the defer below READS a
    // field, so the struct gets a valid value before that defer can ever run:
    // a `parseConfig` failure would otherwise free a garbage pointer.
    config_storage.* = std.mem.zeroes(model_mod.ModelConfig);
    defer if (!config_owned_by_registry) {
        config_storage.deinit(allocator);
        allocator.destroy(config_storage);
    };
    const external_engine = @import("host/plugins/loader.zig").engineServes(model_dir);
    config_storage.* = if (external_engine) try model_mod.parseConfigLegacy(io, allocator, model_dir) else try model_mod.parseConfig(io, allocator, model_dir);
    config_storage.applyMachineProfile(@import("mlx/device.zig").device().isM3Ultra512());
    const config = config_storage;
    if (external_engine) {
        // Legacy defaults can differ from the geometry the engine reads from the pack.
        log.info("Model: {s} (external engine)\n", .{dirBasename(model_dir)});
    } else log.info("Model: {s} ({d} layers, {d}-dim, head_dim={d}, {d}h/{d}kv, {d}-bit {s} quant)\n", .{
        config.model_type,
        config.num_hidden_layers,
        config.hidden_size,
        config.head_dim,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.quant_bits,
        @tagName(config.quant_mode),
    });

    // Load tokenizer — heap-allocated, ownership transfers to registry on serve_mode.
    log.info("Loading tokenizer...\n", .{});
    const tok = try allocator.create(tokenizer_mod.Tokenizer);
    var tok_owned_by_registry = false;
    tok.* = tokenizer_mod.loadTokenizerAny(io, allocator, model_dir) catch |err| {
        // Raw memory only — nothing initialized to deinit. The cleanup defer
        // below must NOT be registered yet: deinit on the undefined pointee
        // was a live SIGSEGV on a partially-downloaded model dir (the
        // preloadCpuState errdefer-after-init pattern applies here too).
        allocator.destroy(tok);
        log.err("failed to load tokenizer from {s}: {s} (incomplete download? `mlx-serve pull` the model again to resume, or delete the dir)\n", .{ model_dir, @errorName(err) });
        return err;
    };
    // defer-only (see config note above): errdefer + defer with the same body
    // double-frees on the error-return path.
    defer if (!tok_owned_by_registry) {
        tok.deinit();
        allocator.destroy(tok);
    };

    // Load chat config — heap-allocated, ownership transfers to registry on serve_mode.
    const chat_config = try allocator.create(chat_mod.ChatConfig);
    var chat_config_owned_by_registry = false;
    chat_config.* = chat_mod.loadChatConfig(io, allocator, model_dir) catch |err| {
        // Raw memory only — see the tokenizer catch above.
        allocator.destroy(chat_config);
        return err;
    };
    // defer-only (see config note above): errdefer + defer with the same body
    // double-frees on the error-return path — this is the one that crashed in
    // the #45 GPU-OOM pre-flight refusal (ChatConfig.deinit ran twice).
    defer if (!chat_config_owned_by_registry) {
        chat_config.deinit();
        allocator.destroy(chat_config);
    };

    var keep_resident = false;
    {
        var settings = model_settings_mod.overrideFor(allocator, io, model_dir);
        defer settings.deinit(allocator);
        keep_resident = settings.keep_resident orelse false;
        @import("host/registry/model_settings_apply.zig").applyModelSettings(config, chat_config, &settings, enable_mtp);
    }
    config.applyTokenizer(tok, chat_config.eos_token);
    if (config.radio_vision) chat_config.video_placeholder = "<img>";
    chat_config.media_ids = config.mediaPlaceholderIds();

    const load_vision = config.has_vision and !no_vision;

    if (serve_mode) {
        // ── Plan 05: build the ModelRegistry, register a stub for the
        //    loaded model, and pass everything to serve(). The registry
        //    takes ownership of `discovery_storage` (if any) and, once
        //    the inference thread completes loading, ownership of
        //    config/tok/chat_config too.
        const model_id = blk: {
            var p = model_dir;
            while (p.len > 0 and p[p.len - 1] == '/') p = p[0 .. p.len - 1];
            if (p.len == 0) break :blk config.model_type;
            if (std.mem.lastIndexOfScalar(u8, p, '/')) |slash_idx| break :blk p[slash_idx + 1 ..];
            break :blk p;
        };

        const discovery_for_registry = discovery_storage;
        discovery_storage = null; // ownership moves to the registry

        // Without an explicit cap the registry gate is Metal's working-set limit. 0 disables it.
        const effective_max_resident_mem = autoResidentMemBytes(max_resident_mem_explicit, max_resident_mem);
        if (effective_max_resident_mem > 0) {
            log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{
                max_resident_models,
                @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0,
            });
        } else {
            log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{max_resident_models});
        }

        const registry = try model_registry_mod.ModelRegistry.init(
            allocator,
            io,
            discovery_for_registry,
            max_resident_models,
            effective_max_resident_mem,
            idle_evict_secs,
        );
        defer registry.deinit();

        const entry = try registry.entryForDir(model_id, model_dir, external_engine);
        try registry.setDefault(entry.id);
        entry.launch_mlx_gguf = mlx_gguf_path != null;
        entry.keep_resident = keep_resident; // before serve: no other thread reads the entry yet

        // Ownership-transfer defer: registry takes ownership of
        // config/tok/chat_config IF the inference-thread load installed
        // them on `entry` (entry.config != null). Declared AFTER
        // registry.deinit so it fires BEFORE it on scope exit — by the
        // time registry.deinit walks the entry we've already decided who
        // owns the heap pointers, so the early defers can no-op.
        defer if (entry.config != null) {
            config_owned_by_registry = true;
            tok_owned_by_registry = true;
            chat_config_owned_by_registry = true;
        };

        const params = withLaunchFlags(.{
            .registry = registry,
            .entry = entry,
            .config = config,
            .tok = tok,
            .chat_config = chat_config,
            .model_dir = model_dir,
            .ctx_size = ctx_size,
            .drafter_dir = drafter_dir orelse "",
            .load_vision = load_vision,
            .warmup_eager = warmup_eager,
            .llama = server_mod.llama_settings,
        }, spec_flags, kv_quant_config);
        try server_mod.serve(io, allocator, params, config, host, port, .{
            .max_context_size = ctx_size,
            .request_timeout_sec = timeout,
            .default_reasoning_budget = reasoning_budget,
            .default_max_tokens = serve_default_max_tokens,
            .default_temperature = if (temp_explicit) temperature else null,
            .default_thinking_temperature = thinking_temp_flag,
            .default_top_p = top_p_flag,
            .default_top_k = top_k_flag,
            .default_enable_pld = cli_pld.enable,
            .default_pld_draft_len = cli_pld.draft_len,
            .default_pld_key_len = cli_pld.key_len,
            .kv_attn_mode = kv_attn_mode,
        });
    } else {
        // Offline single-prompt mode: mlx ops run on this thread, no scheduler.
        try err_name.check(mlx_engine.api().run_offline(&.{
            .io = io,
            .allocator = allocator,
            .config = config,
            .tok = tok,
            .chat_config = chat_config,
            .model_dir = model_dir,
            .load_vision = load_vision,
            .kv_quant = kv_quant_config,
            .enable_mtp = enable_mtp,
            .prompt = prompt.?,
            .temperature = temperature,
            .max_tokens = max_tokens,
            .stream = stream_mode,
        }));
    }
}

/// Check if a port is already in use by trying to connect to it.
fn portInUse(io: std.Io, port: u16) bool {
    const addr: std.Io.net.IpAddress = .{ .ip4 = std.Io.net.Ip4Address.loopback(port) };
    const stream = addr.connect(io, .{ .mode = .stream }) catch return false;
    stream.close(io);
    return true;
}

// GGUF path helpers (`isGgufModelPath` / `resolveGgufFile` /
// `logResolveGgufError`) live in `model_discovery.zig` — shared with
// discovery and the scheduler's cold-load path, and hermetically tested
// there (main.zig is the executable root and not in the test pool).
const isGgufPath = model_discovery.isGgufModelPath;
const resolveGgufFile = model_discovery.resolveGgufFile;
const logResolveGgufError = model_discovery.logResolveGgufError;

/// Registry resident-memory cap: the user's explicit value, or Metal's working-set limit.
/// 0 = query failed → unlimited (the count cap still applies).
fn autoResidentMemBytes(explicit: bool, val: u64) u64 {
    return model_registry_mod.ModelRegistry.residentMemCap(explicit, val, memory_ceiling.deviceWorkingSet());
}

fn dirBasename(path: []const u8) []const u8 {
    var p = path;
    while (p.len > 0 and p[p.len - 1] == '/') p = p[0 .. p.len - 1];
    if (p.len == 0) return p;
    if (std.mem.lastIndexOfScalar(u8, p, '/')) |i| return p[i + 1 ..];
    return p;
}

/// Native media-generation serve mode (image / audio / video) with the media
/// model as the PRIMARY (default) model. Builds a modality stub
/// (config/tok/chat_config) and hands it to `Scheduler.init`; the gen load arm
/// dispatches off the stub config's media `model_type` and opens the modality
/// engine on the inference thread. Coexists with on-demand chat/media loads via
/// the registry (`discovery`). Mirrors `runGgufServe`.
fn runGenServe(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    modality: gen_mod.Modality,
    discovery: ?model_discovery.DiscoveryResult,
    host: []const u8,
    port: u16,
    ctx_size: u32,
    timeout: u32,
    reasoning_budget: i32,
    max_resident_models: u32,
    max_resident_mem: u64,
    max_resident_mem_explicit: bool,
    idle_evict_secs: ?u32,
    kv_quant_config: KVQuantConfig,
    pld: server_mod.PldDefaults,
    spec: SpecLoadFlags,
) !void {
    log.info("mlx-serve {s} (native {s} engine)\n", .{ display_version, @tagName(modality) });
    log.info("[args] model: {s}\n", .{model_dir});
    log.info("[args] serve: {s}:{d}\n", .{ host, port });

    var stub = try gen_mod.buildStubCpuState(allocator, modality);
    var config_owned_by_registry = false;
    errdefer if (!config_owned_by_registry) gen_mod.freeStubCpuState(allocator, &stub);

    const model_id = dirBasename(model_dir);

    const effective_max_resident_mem = autoResidentMemBytes(max_resident_mem_explicit, max_resident_mem);
    if (effective_max_resident_mem > 0) {
        log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{ max_resident_models, @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0 });
    } else {
        log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{max_resident_models});
    }

    const registry = try model_registry_mod.ModelRegistry.init(allocator, io, discovery, max_resident_models, effective_max_resident_mem, idle_evict_secs);
    defer registry.deinit();

    const entry = if (registry.peek(model_id)) |e|
        e
    else if (registry.peekByPath(model_dir)) |e|
        e
    else blk: {
        // The boot stub's arch hint should be the pack's real model_type
        // (`/v1/models` reports it); the modality marker is only the
        // no-config fallback.
        const real = gen_mod.peekModelType(io, allocator, model_dir);
        defer if (real) |mt| allocator.free(mt);
        break :blk try registry.registerStubWithArch(model_id, model_dir, null, real orelse modality.modelType());
    };
    try registry.setDefault(entry.id);

    // Registry takes ownership of the stub if the inference thread installed it.
    defer if (entry.config != null) {
        config_owned_by_registry = true;
    };

    const params = withLaunchFlags(.{
        .registry = registry,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = model_dir,
        .ctx_size = ctx_size,
        .load_vision = false,
        .warmup_eager = false,
    }, spec, kv_quant_config);

    try server_mod.serve(io, allocator, params, stub.config, host, port, .{
        .max_context_size = ctx_size,
        .request_timeout_sec = timeout,
        .default_reasoning_budget = reasoning_budget,
        .default_max_tokens = serve_default_max_tokens,
        .default_temperature = null,
        .default_top_p = null,
        .default_top_k = null,
        .default_enable_pld = pld.enable,
        .default_pld_draft_len = pld.draft_len,
        .default_pld_key_len = pld.key_len,
        .kv_attn_mode = .auto,
    });
}

/// Launch flags that shape every on-demand load, taken as one value (`withLaunchFlags`) so no boot's LoadParams can
/// leave one at a struct default.
const SpecLoadFlags = struct {
    no_drafter: bool,
    mtp_enabled: bool,
    mtp_depth: u32,
    draft_block_size: u32,
    draft_block_size_explicit: bool,
};

/// `base` with the launch flags every boot hands its loads: the boot model's and every model loaded beside it on
/// demand. One place, so no boot can serve its siblings without one.
fn withLaunchFlags(base: LoadParams, spec: SpecLoadFlags, kv: KVQuantConfig) LoadParams {
    var p = base;
    const l = server_mod.launch();
    p.no_drafter = spec.no_drafter;
    p.mtp_enabled = spec.mtp_enabled;
    p.mtp_depth = spec.mtp_depth;
    p.draft_block_size = spec.draft_block_size;
    p.draft_block_size_explicit = spec.draft_block_size_explicit;
    p.kv_quant_config = kv;
    p.mtp_head_kv_quant = mlx_engine.settings().mtp_head_kv_quant;
    p.prefix_cache_capacity = l.prefix_cache_capacity;
    p.prefix_cache_ram_enabled = l.prefix_cache_ram_enabled;
    p.prefix_cache_mem_bytes = l.prefix_cache_mem_bytes;
    p.prefix_cache_clamp = true;
    p.prefix_cache_disk_bytes = l.prefix_cache_disk_bytes;
    p.prefix_cache_valkey = l.prefix_cache_valkey;
    p.prefix_cache_valkey_namespace = l.prefix_cache_valkey_namespace;
    p.ssm_checkpoint_stride = launchSsmCheckpointStride();
    p.ssm_checkpoint_max = l.ssm_checkpoint_max;
    p.tokenize_cache_entries = server_mod.tokenize_cache_entries;
    p.launch_warmup_eager = warmup_eager;
    p.warmup_full = warmup_full;
    p.no_batched_decode = no_batched_decode;
    p.cache_transfer = server_mod.g_cache_transfer.enabled();
    p.ane_prefill = ane_prefill;
    p.ane = server_mod.launch().ane;
    p.splash = server_mod.launch().splash;
    p.ane_slots = ane_slots;
    p.ane_resolvers = true;
    p.metrics = server_mod.g_metrics;
    return p;
}

/// Headless serve mode: start with NO primary model. The registry holds all
/// discovery stubs; chat AND media models load on demand via `/v1/load-model`
/// (or a request targeting a discovered id), coexisting under one memory
/// budget. The scheduler's borrowed-view fields are seeded from a throwaway
/// stub that's never installed on an entry (`no_initial_load`).
fn runHeadlessServe(
    io: std.Io,
    allocator: std.mem.Allocator,
    discovery: ?model_discovery.DiscoveryResult,
    dist_model: []const u8,
    drafter_dir: []const u8,
    host: []const u8,
    port: u16,
    ctx_size: u32,
    timeout: u32,
    reasoning_budget: i32,
    default_thinking_temperature: ?f32,
    max_resident_models: u32,
    max_resident_mem: u64,
    max_resident_mem_explicit: bool,
    idle_evict_secs: ?u32,
    kv_quant_config: KVQuantConfig,
    pld: server_mod.PldDefaults,
    spec: SpecLoadFlags,
) !void {
    log.info("mlx-serve {s} (headless — models load on demand)\n", .{display_version});
    log.info("[args] serve: {s}:{d}\n", .{ host, port });

    var stub = try gen_mod.buildStubCpuState(allocator, .image);
    defer gen_mod.freeStubCpuState(allocator, &stub);

    const effective_max_resident_mem = autoResidentMemBytes(max_resident_mem_explicit, max_resident_mem);
    if (effective_max_resident_mem > 0) {
        log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{ max_resident_models, @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0 });
    } else {
        log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{max_resident_models});
    }

    const registry = try model_registry_mod.ModelRegistry.init(allocator, io, discovery, max_resident_models, effective_max_resident_mem, idle_evict_secs);
    defer registry.deinit();

    // Carrier entry for LoadParams (required field), never loaded here
    // (`no_initial_load`). Prefer a discovered stub (so it's listed in
    // /v1/models); else a throwaway placeholder — headless is valid with empty
    // discovery because the app loads media/chat models by ABSOLUTE PATH via
    // /v1/load-model (registerByPath), regardless of what --model-dir scans.
    // No default is set, so a request that omits `model` gets a clean 503
    // until a model is loaded.
    var placeholder = model_registry_mod.LoadedModel{
        .allocator = allocator,
        .id = "",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const carrier: *model_registry_mod.LoadedModel = blk: {
        var it = registry.entries.valueIterator();
        if (it.next()) |e| break :blk e.*;
        log.info("Headless: no models under --model-dir; load by path via /v1/load-model.\n", .{});
        break :blk &placeholder;
    };

    const params = withLaunchFlags(.{
        .registry = registry,
        .entry = carrier,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = dist_model,
        .ctx_size = ctx_size,
        .drafter_dir = drafter_dir,
        .no_initial_load = true,
        .load_vision = false,
        .warmup_eager = false,
    }, spec, kv_quant_config);

    try server_mod.serve(io, allocator, params, stub.config, host, port, .{
        .max_context_size = ctx_size,
        .request_timeout_sec = timeout,
        .default_reasoning_budget = reasoning_budget,
        .default_max_tokens = serve_default_max_tokens,
        .default_temperature = null,
        .default_thinking_temperature = default_thinking_temperature,
        .default_top_p = null,
        .default_top_k = null,
        // Honor the whole --pld/--pld-draft-len/--pld-key-len trio in headless
        // mode. All three were hardcoded here, so none of them reached a
        // headless request — only an explicit per-request "enable_pld": true
        // did — while MLX Core's own UI describes Auto as "follow the server's
        // --pld setting". Headless is the mode the app ALWAYS launches, and it
        // always passes all three flags. Taking them as one `PldDefaults`
        // is what keeps the next edit from honoring one and dropping two.
        .default_enable_pld = pld.enable,
        .default_pld_draft_len = pld.draft_len,
        .default_pld_key_len = pld.key_len,
        .kv_attn_mode = .auto,
    });
}

/// A `--llama-*` integer in [lo, hi]; anything else exits naming the flag.
fn parseLlamaInt(raw: []const u8, flag: []const u8, lo: u32, hi: u32) u32 {
    const v = std.fmt.parseInt(u32, raw, 10) catch hi + 1;
    if (v < lo or v > hi) {
        log.err("{s}: expected an integer {d}..{d}, got '{s}'\n", .{ flag, lo, hi, raw });
        std.process.exit(1);
    }
    return v;
}

/// GGUF serve mode on llama.cpp: a stub entry (the engine owns the real tokenizer and template) handed to
/// `Scheduler.init`, whose startup load opens the engine (`engines/mlx/runtime/engine_load.zig`).
fn runGgufServe(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    engine: gguf_meta.Engine,
    discovery: ?model_discovery.DiscoveryResult,
    host: []const u8,
    port: u16,
    ctx_size: u32,
    timeout: u32,
    reasoning_budget: i32,
    default_temperature: ?f32,
    default_thinking_temperature: ?f32,
    default_top_p: ?f32,
    default_top_k: ?u32,
    max_resident_models: u32,
    max_resident_mem: u64,
    max_resident_mem_explicit: bool,
    idle_evict_secs: ?u32,
    kv_quant_config: KVQuantConfig,
    pld: server_mod.PldDefaults,
    spec: SpecLoadFlags,
) !void {
    var settings = model_settings_mod.overrideFor(allocator, io, model_dir);
    defer settings.deinit(allocator);
    const gguf_path = resolveGgufFile(io, allocator, model_dir) catch |err| {
        logResolveGgufError(model_dir, err);
        return err;
    };
    defer allocator.free(gguf_path);
    const model_ctx = settings.ctx_size orelse ctx_size;

    log.info("mlx-serve {s} (llama.cpp engine, GGUF backend)\n", .{display_version});
    log.info("[args] model: {s}\n", .{gguf_path});
    log.info("[args] serve: {s}:{d}, ctx-size={d}\n", .{ host, port, model_ctx });

    var stub = try cpu_state_mod.buildGgufStubCpuState(allocator, engine, model_ctx);
    var stub_owned_by_registry = false;
    errdefer if (!stub_owned_by_registry) cpu_state_mod.freeCpuState(allocator, &stub);
    stub.config.ctx_override = settings.ctx_size orelse 0;

    const model_id = blk: {
        const name = dirBasename(gguf_path);
        break :blk if (std.mem.endsWith(u8, name, ".gguf")) name[0 .. name.len - 5] else name;
    };

    // Discovered siblings load beside the GGUF, so they share the gate every other boot uses.
    const effective_max_resident_mem = autoResidentMemBytes(max_resident_mem_explicit, max_resident_mem);
    if (effective_max_resident_mem > 0) {
        log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{
            max_resident_models,
            @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0,
        });
    } else {
        log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{max_resident_models});
    }

    const registry = try model_registry_mod.ModelRegistry.init(allocator, io, discovery, max_resident_models, effective_max_resident_mem, idle_evict_secs);
    defer registry.deinit();

    // The GGUF's size: /v1/models, /props and the eviction gate read it.
    const gguf_bytes: ?u64 = if (std.Io.Dir.cwd().statFile(io, gguf_path, .{})) |st| st.size else |_| null;
    const entry = try registry.entryForFile(model_id, gguf_path, gguf_bytes);
    try registry.setDefault(entry.id);
    entry.keep_resident = settings.keep_resident orelse false; // before serve: no other thread reads the entry yet

    // Once the inference thread hands the stub to the entry, the entry's deinit owns it.
    defer if (entry.config != null) {
        stub_owned_by_registry = true;
    };

    const params = withLaunchFlags(.{
        .registry = registry,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = gguf_path,
        .ctx_size = ctx_size,
        .drafter_dir = "",
        .load_vision = false,
        .warmup_eager = false,
        .llama = server_mod.llama_settings,
        .gguf = .{ .path = gguf_path, .engine = engine },
    }, spec, kv_quant_config);

    try server_mod.serve(io, allocator, params, stub.config, host, port, .{
        // Process-wide, so siblings read it too; with none set llama.cpp opens at its own default.
        .max_context_size = ctx_size,
        .request_timeout_sec = timeout,
        .default_reasoning_budget = reasoning_budget,
        .default_max_tokens = serve_default_max_tokens,
        .default_temperature = default_temperature,
        .default_thinking_temperature = default_thinking_temperature,
        .default_top_p = default_top_p,
        .default_top_k = default_top_k,
        .default_enable_pld = pld.enable,
        .default_pld_draft_len = pld.draft_len,
        .default_pld_key_len = pld.key_len,
        .kv_attn_mode = .auto,
    });
}

/// Offline single-prompt generation on llama.cpp: the engine's table opened directly (no scheduler), the
/// prompt rendered as the server renders it, the decoded tokens streamed to stdout.
fn runGgufOffline(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    engine: gguf_meta.Engine,
    prompt: []const u8,
    max_tokens: u32,
    temp: f32,
) !void {
    const gguf_path = resolveGgufFile(io, allocator, model_dir) catch |err| {
        logResolveGgufError(model_dir, err);
        return err;
    };
    defer allocator.free(gguf_path);
    const kind = engines_served.fromGguf(engine);
    log.info("[{s}] model: {s}\n", .{ @tagName(kind), gguf_path });

    const settings = try std.json.Stringify.valueAlloc(allocator, llama_load.Settings{ .seqs = 1, .mtp_drafts = 0 }, .{});
    defer allocator.free(settings);
    var progress: @import("host/registry/load_progress.zig").Progress = .{};
    var gauges: engines_served.Gauges = .{};
    const s = try engines_served.Served.open(allocator, kind, .{
        .model_dir = gguf_path,
        .settings_json = settings,
    }, &progress, &gauges, null);
    defer s.close();

    var cc: chat_mod.ChatConfig = .{ .chat_template = @constCast(s.chatTemplate() orelse ""), .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = allocator };
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = prompt }};
    const ids = try engines_prompt.encodeChat(allocator, s, &cc, &messages, null, null, false, null, false);
    defer allocator.free(ids);
    log.info("[{s}] prompt: {d} tokens\n", .{ @tagName(kind), ids.len });

    const Out = struct {
        s: *const engines_served.Served,
        w: *std.Io.Writer,
        generated: u32 = 0,
        done: std.atomic.Value(bool) = .init(false),
        fn event(ctx: *anyopaque, _: u64, ev: *const abi_engine.Event) callconv(.c) abi_engine.Action {
            const o: *@This() = @ptrCast(@alignCast(ctx));
            for (abi_engine.items(u32, ev.tokens)) |t| {
                o.w.writeAll(abi_engine.items(u8, o.s.table.token_bytes.?(o.s.handle, t))) catch {};
                o.generated += 1;
            }
            o.w.flush() catch {};
            if (ev.kind == .finished) o.done.store(true, .release);
            return .go;
        }
    };
    var stdout_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    try stdout.interface.writeAll("\n");
    var out: Out = .{ .s = s, .w = &stdout.interface };
    const v = s.table.submit(s.handle, 1, &.{
        .prompt = abi_engine.span(u32, ids),
        .max_tokens = max_tokens,
        .sampling = .{ .temperature = temp },
        .eos = s.info.eos,
    }, .{ .ctx = &out, .event = Out.event });
    if (v.code != .ok) {
        log.err("[{s}] request refused: {s}\n", .{ @tagName(kind), abi_engine.items(u8, v.why) });
        return error.EngineRefused;
    }
    while (!out.done.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    try stdout.interface.writeAll("\n");
    try stdout.interface.flush();
    log.info("[{s}] generated {d} tokens (max={d})\n", .{ @tagName(kind), out.generated, max_tokens });
}

/// `--config-overrides` takes a JSON OBJECT (every field it names is merged into
/// config.json). Parsed here purely to fail the launch on a typo; the merge
/// itself happens per-config in `model.parseConfigFromJson`.
fn configOverridesJsonValid(raw: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), raw, .{}) catch return false;
    return v == .object;
}

// Tests for the GGUF path helpers (`isMmprojGgufBasename`,
// `isGgufModelPath`, `resolveGgufFile`) live with the implementations in
// `src/host/registry/discovery.zig` (where they get picked up by `zig build test`);
// main.zig itself is the executable root and is not in the test pool.
