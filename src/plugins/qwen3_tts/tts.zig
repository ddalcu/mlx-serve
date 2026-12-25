//! Native Qwen3-TTS text-to-speech (talker + code predictor + codec decoder),
//! ported from `mlx_audio` (pure-MLX Python) to mlx-c FFI. No Python.
//!
//! Pipeline (see docs/native-mediagen/01-audio-tts.md):
//!   text ids → talker (Qwen3) ──code0──┐
//!                                       ├─ per-frame: 16 codebook tokens
//!            code predictor (Qwen3 mini)┘
//!   codes [T,16] → codec decoder (RVQ + conv/transformer/snake) → 24 kHz waveform
//!
//! The talker is a standard Qwen3 transformer (RMSNorm, QK-norm, GQA, SwiGLU,
//! plain RoPE — the config's interleaved-MRoPE collapses to plain RoPE in the
//! base TTS path because all 3 position axes share the same `arange` positions).
//!
//! Talker + code-predictor linears go through `TtsLinear` (the krea.zig
//! MixedLinear pattern): dense bf16 (pre-transposed weights + `mlx_matmul`)
//! OR affine-quantized (`mlx_quantized_matmul`, bits/group_size inferred from
//! tensor geometry) — so both the bf16 and the mlx-community `-8bit`
//! checkpoints load transparently. The codec decoder and speaker encoder stay
//! dense (mlx-community doesn't quantize them). The talker forward uses full
//! re-forward in the uncached path —
//! sequences are short (~30 prefix + ≤~1000 frames) and full re-forward is
//! mathematically identical to the cached path under causal attention, which
//! keeps the first correctness milestone simple. KV-cache optimization is a
//! follow-up.

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const model_mod = @import("../../sdk/weights/load.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const array_mod = @import("../../mlx/array.zig");
const fused_activations = @import("../../sdk/blocks/mlp/fused_activations.zig");
const residual_norm = @import("../../sdk/blocks/norms/residual_norm.zig");
const qk_norm_rope = @import("../../sdk/blocks/rope/qk_norm_rope.zig");
const wav_mod = @import("../../sdk/media/wav.zig");
const sse = @import("../../sdk/media/progress.zig");
const max_lanes = @import("../../abi/media.zig").max_speakers;
const ops = @import("../../mlx/ops.zig");
const gelu_block = @import("../../sdk/blocks/mlp/gelu.zig");
const snake_block = @import("../../sdk/blocks/vae/snake.zig");
const oobleck = @import("../../sdk/blocks/vae/oobleck.zig");
const fused_rows = @import("../../sdk/blocks/linear/fused_rows.zig");
const encoder = @import("encoder.zig");

const Weights = model_mod.Weights;

// ── Config ──

pub const TtsConfig = struct {
    // Talker (Qwen3).
    t_hidden: u32 = 2048,
    t_inter: u32 = 6144,
    t_layers: u32 = 28,
    t_heads: u32 = 16,
    t_kv: u32 = 8,
    t_head_dim: u32 = 128,
    t_rms_eps: f32 = 1e-6,
    t_rope_theta: f32 = 1_000_000.0,
    codec_vocab: u32 = 3072, // talker codec_embedding / codec_head vocab
    text_vocab: u32 = 151936,

    // Code predictor (Qwen3 mini).
    cp_hidden: u32 = 1024,
    cp_inter: u32 = 3072,
    cp_layers: u32 = 5,
    cp_heads: u32 = 16,
    cp_kv: u32 = 8,
    cp_head_dim: u32 = 128,
    cp_rms_eps: f32 = 1e-6,
    cp_rope_theta: f32 = 10000.0,
    num_code_groups: u32 = 16,

    // Special token ids.
    tts_bos: i32 = 151672,
    tts_eos: i32 = 151673,
    tts_pad: i32 = 151671,
    im_start: i32 = 151644,
    im_end: i32 = 151645,
    assistant_tok: i32 = 77091,
    newline_tok: i32 = 198,
    codec_bos: i32 = 2149,
    codec_eos: i32 = 2150,
    codec_pad: i32 = 2148,
    codec_think: i32 = 2154,
    codec_nothink: i32 = 2155,
    codec_think_bos: i32 = 2156,
    codec_think_eos: i32 = 2157,

    sample_rate: u32 = 24000,
    codec_upsample: u32 = 1920, // samples per frame
    rep_penalty: f32 = 1.05, // codebook-0 repetition penalty
    temperature: f32 = 0.9, // 0 → greedy (deterministic); >0 → categorical sampling
    top_k: u32 = 50,

    /// `tts_model_type`: what sets the voice (a reference clip, a built-in speaker, a description).
    kind: Kind = .base,
    /// `tts_model_size` `0b6`: its CustomVoice was not trained with instructions (the reference drops them).
    small: bool = false,

    /// `talker_config.codec_language_id` less its dialects: the reference's supported languages.
    languages: [max_languages]Language = undefined,
    n_languages: u8 = 0,
    /// `talker_config.spk_id`: a CustomVoice checkpoint's built-in voices.
    speakers: [max_speakers]Speaker = undefined,
    n_speakers: u8 = 0,

    pub const Kind = enum { base, custom_voice, voice_design };
    pub const max_speakers = 32;
    pub const Speaker = struct {
        name: [24]u8 = undefined,
        len: u8 = 0,
        /// Its row in the talker's codec table.
        id: i32,
        /// `spk_is_dialect`: the codec language this voice speaks under `auto` or Chinese.
        dialect: ?i32 = null,
    };

    pub const max_languages = 32;
    pub const Language = struct {
        name: [24]u8 = undefined,
        len: u8 = 0,
        id: i32,
    };

    /// The codec id of a named language (any case); null for `auto` and for names the checkpoint does not declare.
    pub fn languageId(self: *const TtsConfig, name: []const u8) ?i32 {
        for (self.languages[0..self.n_languages]) |*l| {
            if (std.ascii.eqlIgnoreCase(l.name[0..l.len], name)) return l.id;
        }
        return null;
    }

    /// A built-in voice by name (any case).
    pub fn speaker(self: *const TtsConfig, name: []const u8) ?*const Speaker {
        for (self.speakers[0..self.n_speakers]) |*sp| {
            if (std.ascii.eqlIgnoreCase(sp.name[0..sp.len], name)) return sp;
        }
        return null;
    }

    /// The language a request speaks in: a dialect voice keeps its dialect unless another language is named.
    pub fn spokenLanguage(self: *const TtsConfig, voice: ?*const Speaker, language: ?i32) ?i32 {
        const dialect = (voice orelse return language).dialect orelse return language;
        return if (language == null or language == self.languageId("chinese")) dialect else language;
    }

    /// Whether `instructions` condition this checkpoint: a VoiceDesign description, a 1.7B CustomVoice style.
    pub fn takesInstruct(self: *const TtsConfig) bool {
        return self.kind == .voice_design or (self.kind == .custom_voice and !self.small);
    }

    /// The codec prefill before the speaker and [pad, bos]: the reference's auto prefix, or its language prefix.
    pub fn codecPrefill(self: *const TtsConfig, language: ?i32, buf: *[4]i32) []const i32 {
        if (language) |id| {
            buf.* = .{ self.codec_think, self.codec_think_bos, id, self.codec_think_eos };
            return buf[0..4];
        }
        buf[0..3].* = .{ self.codec_nothink, self.codec_think_bos, self.codec_think_eos };
        return buf[0..3];
    }
};

/// Parse the talker dims + ids from `config.json`. Falls back to the struct
/// defaults (1.7B) for any omitted field so a minimal config still loads.
pub fn parseConfig(allocator: std.mem.Allocator, json_text: []const u8) !TtsConfig {
    var cfg = TtsConfig{};
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_text, .{}) catch return cfg;
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return cfg;
    const obj = root.object;

    if (obj.get("talker_config")) |tc_v| {
        if (tc_v == .object) {
            const tc = tc_v.object;
            setU32(&cfg.t_hidden, tc, "hidden_size");
            setU32(&cfg.t_inter, tc, "intermediate_size");
            setU32(&cfg.t_layers, tc, "num_hidden_layers");
            setU32(&cfg.t_heads, tc, "num_attention_heads");
            setU32(&cfg.t_kv, tc, "num_key_value_heads");
            setU32(&cfg.t_head_dim, tc, "head_dim");
            setF32(&cfg.t_rms_eps, tc, "rms_norm_eps");
            setF32(&cfg.t_rope_theta, tc, "rope_theta");
            setU32(&cfg.codec_vocab, tc, "vocab_size");
            setU32(&cfg.text_vocab, tc, "text_vocab_size");
            setI32(&cfg.codec_bos, tc, "codec_bos_id");
            setI32(&cfg.codec_eos, tc, "codec_eos_token_id");
            setI32(&cfg.codec_pad, tc, "codec_pad_id");
            setI32(&cfg.codec_think, tc, "codec_think_id");
            setI32(&cfg.codec_nothink, tc, "codec_nothink_id");
            setI32(&cfg.codec_think_bos, tc, "codec_think_bos_id");
            setI32(&cfg.codec_think_eos, tc, "codec_think_eos_id");
            if (tc.get("codec_language_id")) |lv| if (lv == .object) {
                var it = lv.object.iterator();
                while (it.next()) |kv| {
                    const name = kv.key_ptr.*;
                    const id = switch (kv.value_ptr.*) {
                        .integer => |i| i,
                        else => continue,
                    };
                    if (std.mem.indexOf(u8, name, "dialect") != null) continue;
                    if (id < 0 or id >= cfg.codec_vocab or name.len > 24 or cfg.n_languages == TtsConfig.max_languages) continue;
                    var l: TtsConfig.Language = .{ .len = @intCast(name.len), .id = @intCast(id) };
                    @memcpy(l.name[0..name.len], name);
                    cfg.languages[cfg.n_languages] = l;
                    cfg.n_languages += 1;
                }
            };
            if (tc.get("spk_id")) |sv| if (sv == .object) {
                var it = sv.object.iterator();
                while (it.next()) |kv| {
                    const name = kv.key_ptr.*;
                    const id = switch (kv.value_ptr.*) {
                        .integer => |i| i,
                        else => continue,
                    };
                    if (id < 0 or id >= cfg.codec_vocab or name.len > 24 or cfg.n_speakers == TtsConfig.max_speakers) continue;
                    var sp: TtsConfig.Speaker = .{ .len = @intCast(name.len), .id = @intCast(id) };
                    @memcpy(sp.name[0..name.len], name);
                    sp.dialect = dialect: {
                        const dialects = tc.get("spk_is_dialect") orelse break :dialect null;
                        const languages = tc.get("codec_language_id") orelse break :dialect null;
                        if (dialects != .object or languages != .object) break :dialect null;
                        const d = dialects.object.get(name) orelse break :dialect null;
                        if (d != .string) break :dialect null;
                        const lang = languages.object.get(d.string) orelse break :dialect null;
                        break :dialect if (lang == .integer and lang.integer >= 0 and lang.integer < cfg.codec_vocab) @intCast(lang.integer) else null;
                    };
                    cfg.speakers[cfg.n_speakers] = sp;
                    cfg.n_speakers += 1;
                }
            };

            if (tc.get("code_predictor_config")) |cp_v| {
                if (cp_v == .object) {
                    const cp = cp_v.object;
                    setU32(&cfg.cp_hidden, cp, "hidden_size");
                    setU32(&cfg.cp_inter, cp, "intermediate_size");
                    setU32(&cfg.cp_layers, cp, "num_hidden_layers");
                    setU32(&cfg.cp_heads, cp, "num_attention_heads");
                    setU32(&cfg.cp_kv, cp, "num_key_value_heads");
                    setU32(&cfg.cp_head_dim, cp, "head_dim");
                    setF32(&cfg.cp_rms_eps, cp, "rms_norm_eps");
                    setF32(&cfg.cp_rope_theta, cp, "rope_theta");
                    setU32(&cfg.num_code_groups, cp, "num_code_groups");
                }
            }
        }
    }
    setI32(&cfg.tts_bos, obj, "tts_bos_token_id");
    setI32(&cfg.tts_eos, obj, "tts_eos_token_id");
    setI32(&cfg.tts_pad, obj, "tts_pad_token_id");
    setI32(&cfg.im_start, obj, "im_start_token_id");
    setI32(&cfg.im_end, obj, "im_end_token_id");
    setI32(&cfg.assistant_tok, obj, "assistant_token_id");
    if (obj.get("tts_model_type")) |v| if (v == .string) {
        cfg.kind = std.meta.stringToEnum(TtsConfig.Kind, v.string) orelse .base;
    };
    if (obj.get("tts_model_size")) |v| cfg.small = v == .string and std.mem.eql(u8, v.string, "0b6");
    return cfg;
}

fn setU32(dst: *u32, obj: std.json.ObjectMap, key: []const u8) void {
    if (obj.get(key)) |v| if (v == .integer) {
        dst.* = @intCast(v.integer);
    };
}
fn setI32(dst: *i32, obj: std.json.ObjectMap, key: []const u8) void {
    if (obj.get(key)) |v| if (v == .integer) {
        dst.* = @intCast(v.integer);
    };
}
fn setF32(dst: *f32, obj: std.json.ObjectMap, key: []const u8) void {
    if (obj.get(key)) |v| switch (v) {
        .float => dst.* = @floatCast(v.float),
        .integer => dst.* = @floatFromInt(v.integer),
        else => {},
    };
}

// ── Low-level mlx helpers ──

const S = mlx.mlx_stream;

inline fn matmul(x: mlx.mlx_array, w_t: mlx.mlx_array, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&out, x, w_t, s));
    return out;
}

inline fn rms(x: mlx.mlx_array, w: mlx.mlx_array, eps: f32, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return out;
}

inline fn addA(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, a, b, s));
    return out;
}

inline fn mulA(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&out, a, b, s));
    return out;
}

inline fn subA(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_subtract(&out, a, b, s));
    return out;
}

/// silu(x) = x * sigmoid(x). mlx-c has no silu; compose it.
inline fn silu(x: mlx.mlx_array, s: S) !mlx.mlx_array {
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, s));
    return mulA(x, sig, s);
}

/// SwiGLU: silu(gate) * up. Tries the shared fused kernel first (bit-exact —
/// its sigmoid is a full 16-bit table; declines f32 and odd shapes), keeping
/// the 3-dispatch chain as the fallback.
inline fn swiglu(gate: mlx.mlx_array, up: mlx.mlx_array, s: S) !mlx.mlx_array {
    if (try fused_activations.fusedSwiGLU(s, gate, up)) |fused| return fused;
    return swigluPlain(gate, up, s);
}

/// The composed chain only — the form the compiled predictor chain traces
/// (custom `metal_kernel` ops stay OUT of an mlx_compile trace; compile's own
/// elementwise fusion replaces them there).
inline fn swigluPlain(gate: mlx.mlx_array, up: mlx.mlx_array, s: S) !mlx.mlx_array {
    const sg = try silu(gate, s);
    defer _ = mlx.mlx_array_free(sg);
    return mulA(sg, up, s);
}

inline fn reshape(x: mlx.mlx_array, shape: []const c_int, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, x, shape.ptr, shape.len, s));
    return out;
}

inline fn transpose(x: mlx.mlx_array, axes: []const c_int, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, x, axes.ptr, axes.len, s));
    return out;
}

/// Concatenate a slice of arrays along `axis`.
fn concat(arrs: []const mlx.mlx_array, axis: c_int, s: S) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

/// Slice `x` [B, L, H] along axis 1 → [B, stop-start, H].
fn sliceSeq(x: mlx.mlx_array, start: c_int, stop: c_int, hidden: c_int, s: S) !mlx.mlx_array {
    const st = [_]c_int{ 0, start, 0 };
    const sp = [_]c_int{ mlx.getShape(x)[0], stop, hidden };
    const stride = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, x, &st, 3, &sp, 3, &stride, 3, s));
    return out;
}

/// Slice `x` [B, 1, N] along its last axis → [B, 1, stop-start] (a view).
fn sliceLast(x: mlx.mlx_array, start: c_int, stop: c_int, s: S) !mlx.mlx_array {
    const st = [_]c_int{ 0, 0, start };
    const sp = [_]c_int{ mlx.getShape(x)[0], 1, stop };
    const stride = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, x, &st, 3, &sp, 3, &stride, 3, s));
    return out;
}

/// Embedding lookup: table [vocab, H], ids (int32 slice) → [1, N, H]. The
/// output width is the table's NATIVE width, read from its shape — NOT the
/// `hidden` argument. The gather (`take_axis`) is always native-width, so a
/// caller passing a mismatched `hidden` (e.g. the talker `t_hidden`=1024 when
/// the embedding table is 2048-wide, as on the Qwen3-TTS 0.6B-Base checkpoint
/// whose `text_projection` then maps 2048→1024) used to crash the reshape.
/// `hidden` is now advisory only.
fn embed(table: mlx.mlx_array, ids: []const i32, hidden: u32, s: S) !mlx.mlx_array {
    _ = hidden;
    const id_shape = [_]c_int{@intCast(ids.len)};
    const id_arr = mlx.mlx_array_new_data(ids.ptr, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(id_arr);
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, table, id_arr, 0, s));
    const tsh = mlx.getShape(table);
    const H: c_int = if (tsh.len > 0) tsh[tsh.len - 1] else 0;
    const out_shape = [_]c_int{ 1, @intCast(ids.len), H };
    return reshape(taken, &out_shape, s);
}

/// `embed` for a GPU-resident `[B]` i32 id (a lazily sampled token): the same
/// `take_axis` + native-width reshape, so a cached row is bit-identical to the
/// host-id path.
fn embedIdArr(table: mlx.mlx_array, id_arr: mlx.mlx_array, s: S) !mlx.mlx_array {
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, table, id_arr, 0, s));
    const tsh = mlx.getShape(table);
    const H: c_int = if (tsh.len > 0) tsh[tsh.len - 1] else 0;
    const out_shape = [_]c_int{ -1, 1, H };
    return reshape(taken, &out_shape, s);
}

// ── GPU-chained code predictor (default ON) ──
// The host predictor loop pays 15 CPU↔GPU round-trips per frame (one per
// sampled codebook); measured at 19 ms/frame on the 1.7B-8bit against ~3 ms
// of actual compute. The chain keeps every sample on the GPU (sampling is
// already pure mlx ops keyed by a host counter, so laziness changes NOTHING
// about the draw) and reads all 16 codes back in ONE sync at frame end.
var gpu_predict_override: ?bool = null; // tests only
var gpu_predict_engaged: bool = false;
fn gpuPredictEnabled() bool {
    return gpu_predict_override orelse true;
}

// Compiled predictor chain: the
// frame loop is CPU-bound in mlx per-node eval overhead, so the 15-step chain
// is traced ONCE by mlx_compile (fixed signature: hidden, code0, 15 keys) and
// replayed per frame. NOT bit-identical to the lazy chain — compile's
// elementwise fusion changes intermediate rounding (the documented silu-geglu
// class) — so its guards are BANDS.
var cp_compile_override: ?bool = null; // tests only
fn cpCompileEnabled() bool {
    return cp_compile_override orelse true;
}

// KV-cached predictor steps. Take precedence over the compiled full-re-forward
// chain — fewer nodes beats replayed nodes in a per-node CPU-bound loop.
var cp_cache_override: ?bool = null; // tests only
var pipeline_override: ?bool = null; // tests only
var cp_cache_engaged: bool = false;
fn cpCacheEnabled() bool {
    return cp_cache_override orelse true;
}

/// Dispatch a built subgraph without waiting (encode/execute overlap: the GPU
/// runs step k while the CPU encodes step k+1). Timing-only — PRNG keys bind
/// at graph BUILD, so output is byte-identical with or without the kicks.
fn asyncKick(arr: mlx.mlx_array) void {
    const one = [_]mlx.mlx_array{arr};
    const vec = mlx.mlx_vector_array_new_data(&one, 1);
    defer _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_async_eval(vec);
}

/// Predictor-chain async-eval stride: kick the GPU every N sampled codebooks
/// (0 = never, build the whole frame then eval once). The frame graph is
/// ~1800 tiny serial kernels, so with a single eval per frame the CPU encode
/// serializes with GPU execution; measured stride sweep picked 1.
const TTS_ASYNC_STRIDE: u32 = 1;

/// Linear with bias: matmul(x, w_t) + bias.
fn linearBias(x: mlx.mlx_array, w_t: mlx.mlx_array, bias: mlx.mlx_array, s: S) !mlx.mlx_array {
    const mm = try matmul(x, w_t, s);
    defer _ = mlx.mlx_array_free(mm);
    return addA(mm, bias, s);
}

// ── Weight ownership helpers ──

fn ownWeight(w: *const Weights, key: []const u8) !mlx.mlx_array {
    const arr = w.get(key) orelse {
        log.err("[tts] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingTtsWeight;
    };
    var owned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&owned, arr));
    return owned;
}

fn ownOpt(w: *const Weights, key: []const u8) ?mlx.mlx_array {
    const a = w.get(key) orelse return null;
    var o = mlx.mlx_array_new();
    mlx.check(mlx.mlx_array_set(&o, a)) catch return null;
    return o;
}

/// Own + transpose a 2-D `[out, in]` weight to `[in, out]` for `matmul(x, w_t)`.
fn ownT(w: *const Weights, key: []const u8, s: S) !mlx.mlx_array {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const perm = [_]c_int{ 1, 0 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, raw, &perm, 2, s));
    return out;
}

fn ownTfmt(w: *const Weights, s: S, alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const key = try std.fmt.allocPrint(alloc, fmt, args);
    defer alloc.free(key);
    return ownT(w, key, s);
}
fn ownWfmt(w: *const Weights, alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const key = try std.fmt.allocPrint(alloc, fmt, args);
    defer alloc.free(key);
    return ownWeight(w, key);
}

// ── Mixed dense/quantized linear (the krea.zig MixedLinear pattern) ──

/// Solve (bits, group_size) from packed-quantized tensor geometry (the
/// flux.zig convention): `w` packs `in` logical columns into u32s
/// (w_cols = in·bits/32) and scales have s_cols = in/gs, so
/// w_cols·32/s_cols = bits·gs. The product alone is ambiguous ((8,64) vs
/// (4,128)…), so group sizes are tried in convention order: mlx-community
/// conversions use 64 (the mlx default); 32 and 128 are fallbacks.
const QuantGeometry = struct { bits: u32, group_size: u32 };

fn inferQuantGeometry(w_cols: usize, s_cols: usize) QuantGeometry {
    const fallback: QuantGeometry = .{ .bits = 8, .group_size = 64 };
    if (s_cols == 0 or (w_cols * 32) % s_cols != 0) return fallback;
    const product = w_cols * 32 / s_cols; // bits · group_size
    const valid_bits = [_]u32{ 2, 3, 4, 5, 6, 8 };
    for ([_]u32{ 64, 32, 128 }) |gs| {
        if (product % gs != 0) continue;
        const bits: u32 = @intCast(product / gs);
        for (valid_bits) |vb| {
            if (bits == vb) return .{ .bits = bits, .group_size = gs };
        }
    }
    return fallback;
}

/// bf16 OR affine-quantized linear. If `<prefix>.scales` exists the module is
/// quantized: own the packed weight + scales + biases, infer (bits, group_size)
/// from geometry. Otherwise the dense branch is byte-identical to the original
/// bf16 path (pre-transposed weight + `mlx_matmul`, no extra casts). An
/// additive `<prefix>.bias` rides along in both branches (the 8-bit repos keep
/// `.bias` on text_projection/small_to_mtp even where `.biases` are the quant
/// zero-points).
const TtsLinear = struct {
    quantized: bool,
    w: mlx.mlx_array, // quantized: packed u32 [out, in*bits/32]; dense: pre-transposed [in, out]
    scales: mlx.mlx_array = .{ .ctx = null },
    biases: mlx.mlx_array = .{ .ctx = null },
    add_bias: ?mlx.mlx_array = null,
    bits: u32 = 0,
    group_size: u32 = 0,

    fn load(w: *const Weights, alloc: std.mem.Allocator, prefix: []const u8, s: S) !TtsLinear {
        const wk = try std.fmt.allocPrint(alloc, "{s}.weight", .{prefix});
        defer alloc.free(wk);
        const sk = try std.fmt.allocPrint(alloc, "{s}.scales", .{prefix});
        defer alloc.free(sk);
        const bk = try std.fmt.allocPrint(alloc, "{s}.biases", .{prefix});
        defer alloc.free(bk);
        const ak = try std.fmt.allocPrint(alloc, "{s}.bias", .{prefix});
        defer alloc.free(ak);

        if (ownOpt(w, sk)) |scales| {
            const weight = try ownWeight(w, wk);
            const biases = try ownWeight(w, bk);
            const wsh = mlx.getShape(weight);
            const ssh = mlx.getShape(scales);
            const geo = inferQuantGeometry(@intCast(wsh[wsh.len - 1]), @intCast(ssh[ssh.len - 1]));
            return .{
                .quantized = true,
                .w = weight,
                .scales = scales,
                .biases = biases,
                .add_bias = ownOpt(w, ak),
                .bits = geo.bits,
                .group_size = geo.group_size,
            };
        }
        return .{ .quantized = false, .w = try ownT(w, wk, s), .add_bias = ownOpt(w, ak) };
    }

    fn deinit(self: *TtsLinear) void {
        _ = mlx.mlx_array_free(self.w);
        if (self.quantized) {
            _ = mlx.mlx_array_free(self.scales);
            _ = mlx.mlx_array_free(self.biases);
        }
        if (self.add_bias) |b| _ = mlx.mlx_array_free(b);
    }

    // A weight batch axis keeps Metal on the same reduction as each
    // independent row. Flattening B into L switches to qmv_wide and changes
    // seeded codec tokens. Build the views once for the predictor.
    fn batchAxis(self: *TtsLinear, s: S) !void {
        if (!self.quantized) return;
        for ([_]*mlx.mlx_array{ &self.w, &self.scales, &self.biases }) |a| {
            var view = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_expand_dims(&view, a.*, 0, s));
            _ = mlx.mlx_array_free(a.*);
            a.* = view;
        }
    }

    fn forward(self: *const TtsLinear, x: mlx.mlx_array, s: S) !mlx.mlx_array {
        var o = mlx.mlx_array_new();
        if (self.quantized) {
            try mlx.check(mlx.mlx_quantized_matmul(&o, x, self.w, self.scales, self.biases, true, mlx.mlx_optional_int.some(@intCast(self.group_size)), mlx.mlx_optional_int.some(@intCast(self.bits)), "affine", s));
        } else {
            try mlx.check(mlx.mlx_matmul(&o, x, self.w, s));
        }
        if (self.add_bias) |b| {
            const r = try addA(o, b, s);
            _ = mlx.mlx_array_free(o);
            o = r;
        }
        return o;
    }
};

fn loadLinearFmt(w: *const Weights, alloc: std.mem.Allocator, s: S, comptime fmt: []const u8, args: anytype) !TtsLinear {
    const prefix = try std.fmt.allocPrint(alloc, fmt, args);
    defer alloc.free(prefix);
    return TtsLinear.load(w, alloc, prefix, s);
}

// ── Qwen3 layer (shared by talker + code predictor) ──

const QwenLayer = struct {
    input_norm: mlx.mlx_array,
    post_norm: mlx.mlx_array,
    q: TtsLinear,
    k: TtsLinear,
    v: TtsLinear,
    o: TtsLinear,
    q_norm: mlx.mlx_array,
    k_norm: mlx.mlx_array,
    gate: TtsLinear,
    up: TtsLinear,
    down: TtsLinear,
    /// `q|k|v` and `gate|up` joined along their output rows (the parts above are views of them): one matmul each at
    /// decode, where every row is the same dot product whatever the output width. Null off the GPU or unquantized.
    qkv: ?TtsLinear = null,
    gu: ?TtsLinear = null,

    fn deinit(self: *QwenLayer) void {
        inline for (.{ self.input_norm, self.post_norm, self.q_norm, self.k_norm }) |a| {
            _ = mlx.mlx_array_free(a);
        }
        inline for (.{ &self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down }) |l| {
            l.deinit();
        }
        if (self.qkv) |*l| l.deinit();
        if (self.gu) |*l| l.deinit();
    }

    fn fuseRows(self: *QwenLayer, s: S) !void {
        if (!mlx.streamIsGpu(s)) return;
        self.qkv = try fuseLinears(&.{ &self.q, &self.k, &self.v }, s);
        self.gu = try fuseLinears(&.{ &self.gate, &self.up }, s);
    }
};

/// Join quantized linears of one geometry along their output rows; each part becomes a row view of the joined
/// buffer (so nothing is resident twice). Null, nothing changed, when they cannot share one matmul.
fn fuseLinears(parts: []const *TtsLinear, s: S) !?TtsLinear {
    for (parts) |p| {
        if (!p.quantized or p.add_bias != null or p.bits != parts[0].bits or p.group_size != parts[0].group_size) return null;
    }
    var old: [3][3]mlx.mlx_array = undefined;
    var ptrs: [3][3]*mlx.mlx_array = undefined;
    for (parts, 0..) |p, i| {
        old[i] = .{ p.w, p.scales, p.biases };
        ptrs[i] = .{ &p.w, &p.scales, &p.biases };
    }
    const fused = (try fused_rows.fuseRowGroup(ptrs[0..parts.len], s)) orelse return null;
    for (old[0..parts.len]) |o| for (o) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return .{ .quantized = true, .w = fused.w, .scales = fused.s, .biases = fused.b, .bits = parts[0].bits, .group_size = parts[0].group_size };
}

const QwenDims = struct {
    hidden: u32,
    heads: u32,
    kv: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    /// 0-dim f32 scalar of `eps`, model-owned (null ⇒ the fused residual+norm
    /// path declines and the composed pair runs).
    eps_arr: mlx.mlx_array = .{ .ctx = null },
    /// True inside an mlx_compile trace: use only stock mlx ops (no custom
    /// metal kernels — compile's own fusion covers those chains).
    plain_kernels: bool = false,
};

/// Residual add + post-norm: ONE node when the fused kernel takes it
/// (bit-identical), the composed pair otherwise. Caller frees both fields.
fn addRmsNorm(x: mlx.mlx_array, o: mlx.mlx_array, norm_w: mlx.mlx_array, d: QwenDims, s: S) !residual_norm.AddNormResult {
    if (!d.plain_kernels and d.eps_arr.ctx != null) {
        if (try residual_norm.fusedAddRmsNorm(s, x, o, norm_w, d.eps_arr)) |r| return r;
    }
    const sum = try addA(x, o, s);
    errdefer _ = mlx.mlx_array_free(sum);
    const normed = try rms(sum, norm_w, d.eps, s);
    return .{ .sum = sum, .normed = normed };
}

/// One Qwen3 decoder layer (full re-forward, causal, offset 0). `x` is
/// `[1, L, hidden]`; returns `[1, L, hidden]`. Caller frees both.
fn qwenLayerForward(x: mlx.mlx_array, layer: *const QwenLayer, d: QwenDims, s: S) !mlx.mlx_array {
    const L: c_int = mlx.getShape(x)[1];
    const heads: c_int = @intCast(d.heads);
    const kv: c_int = @intCast(d.kv);
    const hd: c_int = @intCast(d.head_dim);
    const hidden: c_int = @intCast(d.hidden);

    // Attention.
    const xn = try rms(x, layer.input_norm, d.eps, s);
    defer _ = mlx.mlx_array_free(xn);

    const q = try layer.q.forward(xn, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try layer.k.forward(xn, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try layer.v.forward(xn, s);
    defer _ = mlx.mlx_array_free(v);

    // reshape per head, QK-norm over head_dim, transpose to [1,H,L,D].
    const q4 = try reshape(q, &[_]c_int{ 1, L, heads, hd }, s);
    defer _ = mlx.mlx_array_free(q4);
    const qn = try rms(q4, layer.q_norm, d.eps, s);
    defer _ = mlx.mlx_array_free(qn);
    const qt = try transpose(qn, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(qt);

    const k4 = try reshape(k, &[_]c_int{ 1, L, kv, hd }, s);
    defer _ = mlx.mlx_array_free(k4);
    const kn = try rms(k4, layer.k_norm, d.eps, s);
    defer _ = mlx.mlx_array_free(kn);
    const kt = try transpose(kn, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(kt);

    const v4 = try reshape(v, &[_]c_int{ 1, L, kv, hd }, s);
    defer _ = mlx.mlx_array_free(v4);
    const vt = try transpose(v4, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(vt);

    // RoPE (plain, traditional=false).
    const base = mlx.mlx_optional_float.some(d.theta);
    var qr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qr);
    try mlx.check(mlx.mlx_fast_rope(&qr, qt, hd, false, base, 1.0, 0, .{ .ctx = null }, s));
    var kr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kr);
    try mlx.check(mlx.mlx_fast_rope(&kr, kt, hd, false, base, 1.0, 0, .{ .ctx = null }, s));

    // Causal SDPA (GQA handled by mlx when heads > kv).
    const scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.head_dim)));
    var attn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn);
    const null_arr = mlx.mlx_array{ .ctx = null };
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, qr, kr, vt, scale, "causal", null_arr, null_arr, false, s));

    const at = try transpose(attn, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(at);
    const af = try reshape(at, &[_]c_int{ 1, L, heads * hd }, s);
    defer _ = mlx.mlx_array_free(af);
    const o = try layer.o.forward(af, s);
    defer _ = mlx.mlx_array_free(o);
    const hr = try addRmsNorm(x, o, layer.post_norm, d, s);
    const h1 = hr.sum;
    defer _ = mlx.mlx_array_free(h1);

    // MLP (SwiGLU).
    const hn = hr.normed;
    defer _ = mlx.mlx_array_free(hn);
    const g = try layer.gate.forward(hn, s);
    defer _ = mlx.mlx_array_free(g);
    const u = try layer.up.forward(hn, s);
    defer _ = mlx.mlx_array_free(u);
    const act = if (d.plain_kernels) try swigluPlain(g, u, s) else try swiglu(g, u, s);
    defer _ = mlx.mlx_array_free(act);
    const down = try layer.down.forward(act, s);
    defer _ = mlx.mlx_array_free(down);
    _ = hidden;
    return addA(h1, down, s);
}

/// Run a Qwen3 stack: `x [1,L,H]` → `final_norm(stack(x)) [1,L,H]`.
fn qwenStackForward(x_in: mlx.mlx_array, layers: []const QwenLayer, final_norm: mlx.mlx_array, d: QwenDims, s: S) !mlx.mlx_array {
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, x_in));
    for (layers) |*layer| {
        const nx = try qwenLayerForward(x, layer, d, s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    defer _ = mlx.mlx_array_free(x);
    return rms(x, final_norm, d.eps, s);
}

// ── KV-cached forward (matches Python's incremental path bit-for-bit) ──

// MLX promotes a bf16 weight for every use with f32 activations. Keep that
// exact cast for this utterance and always use the original for bf16 rows.
fn weightFor(slot: *mlx.mlx_array, weight: mlx.mlx_array, x: mlx.mlx_array, s: S) !mlx.mlx_array {
    if (ops.dtype(x) != .float32 or ops.dtype(weight) != .bfloat16) return weight;
    if (slot.ctx == null) slot.* = try castTo(weight, .float32, s);
    return slot.*;
}

const AffineCache = struct {
    scales: mlx.mlx_array = .{ .ctx = null },
    biases: mlx.mlx_array = .{ .ctx = null },

    fn deinit(self: *AffineCache) void {
        if (self.scales.ctx != null) _ = mlx.mlx_array_free(self.scales);
        if (self.biases.ctx != null) _ = mlx.mlx_array_free(self.biases);
    }

    fn forward(self: *AffineCache, lin: *const TtsLinear, x: mlx.mlx_array, s: S) !mlx.mlx_array {
        if (!lin.quantized or ops.dtype(x) != .float32) return lin.forward(x, s);
        var wide = lin.*;
        wide.scales = try weightFor(&self.scales, lin.scales, x, s);
        wide.biases = try weightFor(&self.biases, lin.biases, x, s);
        return wide.forward(x, s);
    }
};

/// Per-layer K/V cache. K/V are `[1, kv_heads, T, head_dim]` (post-RoPE for K).
const LayerCache = struct {
    k: ?mlx.mlx_array = null,
    v: ?mlx.mlx_array = null,

    qkv: AffineCache = .{},
    o: AffineCache = .{},
    gu: AffineCache = .{},
    down: AffineCache = .{},
    q_norm: mlx.mlx_array = .{},
    k_norm: mlx.mlx_array = .{},
    post_norm: mlx.mlx_array = .{},
    next_norm: mlx.mlx_array = .{},

    fn reset(self: *LayerCache) void {
        if (self.k) |k| _ = mlx.mlx_array_free(k);
        if (self.v) |v| _ = mlx.mlx_array_free(v);
        self.k = null;
        self.v = null;
    }
};

/// A KV cache for a full Qwen3 stack.
const StackCache = struct {
    layers: []LayerCache,
    offset: u32 = 0,
    // Each frame restarts the predictor at the same two-token prefix.
    // The mask and the 14 one-position RoPE probes are input-independent.
    pair_mask: mlx.mlx_array = .{},
    angles: [16]mlx.mlx_array = @splat(.{}),

    fn init(allocator: std.mem.Allocator, n: usize) !StackCache {
        const ls = try allocator.alloc(LayerCache, n);
        for (ls) |*l| l.* = .{};
        return .{ .layers = ls, .offset = 0 };
    }
    fn deinit(self: *StackCache, allocator: std.mem.Allocator) void {
        if (self.pair_mask.ctx != null) _ = mlx.mlx_array_free(self.pair_mask);
        for (self.angles) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.layers) |*l| {
            l.reset();
            l.qkv.deinit();
            l.o.deinit();
            l.gu.deinit();
            l.down.deinit();
            inline for (.{ l.q_norm, l.k_norm, l.post_norm, l.next_norm }) |w| {
                if (w.ctx != null) _ = mlx.mlx_array_free(w);
            }
        }
        allocator.free(self.layers);
    }
};

/// One Qwen3 layer with a KV cache. `offset` is the cache length BEFORE this
/// input (= RoPE position of input[0]). Prefill (offset==0, L>1) uses a causal
/// mask; an incremental step (L==1) uses no mask (the single query attends all
/// cached keys, which are all causally valid). This mirrors the mlx_audio path.
/// Per-frame context for the fused QK-norm+RoPE decode path: the exact cos|sin
/// row at this frame's offset + the eps scalar, shared by every layer.
const FusedQkCtx = struct { angles: mlx.mlx_array, eps_arr: mlx.mlx_array };

const CacheRow = struct {
    cache: *StackCache,
    fused: ?FusedQkCtx = null,
    owns_angles: bool = false,
};

fn cachedAttention(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, layer: *const QwenLayer, d: QwenDims, row: CacheRow, depth: usize, mask: ?mlx.mlx_array, s: S) !mlx.mlx_array {
    const lc = &row.cache.layers[depth];
    const offset = row.cache.offset;
    const fused_qk = row.fused;
    const B = mlx.getShape(q)[0];
    const L = mlx.getShape(q)[1];
    const heads: c_int = @intCast(d.heads);
    const kv: c_int = @intCast(d.kv);
    const hd: c_int = @intCast(d.head_dim);
    const v4 = try reshape(v, &[_]c_int{ B, L, kv, hd }, s);
    defer _ = mlx.mlx_array_free(v4);
    const vt = try transpose(v4, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(vt);

    // q/k: per-head RMSNorm + RoPE + transpose — ONE fused dispatch at decode
    // (L==1, hd 128, bit-identical to the chain below, kernel shared with the
    // laguna path), composed chain otherwise or when the kernel declines.
    var qr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qr);
    var kr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kr);
    var fused_done = false;
    if (fused_qk) |fq| {
        if (try qk_norm_rope.fusedQkNormRope(s, q, k, layer.q_norm, layer.k_norm, fq.angles, null, fq.eps_arr, heads, kv, hd)) |pair| {
            _ = mlx.mlx_array_free(qr);
            _ = mlx.mlx_array_free(kr);
            qr = pair[0];
            kr = pair[1];
            fused_done = true;
        }
    }
    if (!fused_done) {
        const q4 = try reshape(q, &[_]c_int{ B, L, heads, hd }, s);
        defer _ = mlx.mlx_array_free(q4);
        const qn = try rms(q4, try weightFor(&lc.q_norm, layer.q_norm, q4, s), d.eps, s);
        defer _ = mlx.mlx_array_free(qn);
        const qt = try transpose(qn, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(qt);

        const k4 = try reshape(k, &[_]c_int{ B, L, kv, hd }, s);
        defer _ = mlx.mlx_array_free(k4);
        const kn = try rms(k4, try weightFor(&lc.k_norm, layer.k_norm, k4, s), d.eps, s);
        defer _ = mlx.mlx_array_free(kn);
        const kt = try transpose(kn, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(kt);

        const base = mlx.mlx_optional_float.some(d.theta);
        try mlx.check(mlx.mlx_fast_rope(&qr, qt, hd, false, base, 1.0, @intCast(offset), .{ .ctx = null }, s));
        try mlx.check(mlx.mlx_fast_rope(&kr, kt, hd, false, base, 1.0, @intCast(offset), .{ .ctx = null }, s));
    }

    // Append to cache → full_k/full_v.
    var full_k = mlx.mlx_array_new();
    var full_v = mlx.mlx_array_new();
    if (lc.k) |prev_k| {
        full_k = try concat(&[_]mlx.mlx_array{ prev_k, kr }, 2, s);
        full_v = try concat(&[_]mlx.mlx_array{ lc.v.?, vt }, 2, s);
        _ = mlx.mlx_array_free(prev_k);
        _ = mlx.mlx_array_free(lc.v.?);
    } else {
        try mlx.check(mlx.mlx_array_set(&full_k, kr));
        try mlx.check(mlx.mlx_array_set(&full_v, vt));
    }
    lc.k = full_k;
    lc.v = full_v;

    const scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.head_dim)));
    var attn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn);
    const null_arr = mlx.mlx_array{ .ctx = null };
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, qr, full_k, full_v, scale, if (mask != null) "array" else "", mask orelse null_arr, null_arr, false, s));

    // One position: [1,H,1,D] is already [1,1,H*D].
    const at = if (L == 1) attn else try transpose(attn, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer if (L != 1) {
        _ = mlx.mlx_array_free(at);
    };
    return reshape(at, &[_]c_int{ B, L, heads * hd }, s);
}

/// The layer's output and the NEXT layer's input norm of it (`next_norm` = the following layer's input norm, or the
/// stack's final one); one fused dispatch where the kernel takes it.
const LayerOut = struct { x: mlx.mlx_array, normed: mlx.mlx_array };

/// `xn` = `rms(x, input_norm)` when the previous layer already made it. Caller frees both outputs.
fn qwenLayerCached(x: mlx.mlx_array, xn_in: ?mlx.mlx_array, next_norm: mlx.mlx_array, layer: *const QwenLayer, d: QwenDims, rows: []const CacheRow, depth: usize, mask: ?mlx.mlx_array, s: S) !LayerOut {
    const lc = &rows[0].cache.layers[depth];
    const B = mlx.getShape(x)[0];
    const L: c_int = mlx.getShape(x)[1];
    const heads: c_int = @intCast(d.heads);
    const kv: c_int = @intCast(d.kv);
    const hd: c_int = @intCast(d.head_dim);

    var xn_own: ?mlx.mlx_array = null;
    defer if (xn_own) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const xn = xn_in orelse blk: {
        xn_own = try rms(x, layer.input_norm, d.eps, s);
        break :blk xn_own.?;
    };

    var graph = ops.Graph.init(std.heap.c_allocator, s);
    defer graph.deinit();
    const af = if (L == 1 and layer.qkv != null) blk: {
        const y = try graph.adopt(try lc.qkv.forward(&layer.qkv.?, xn, s));
        const qd = heads * hd;
        const kd = kv * hd;
        // The predictor shares one position across the whole batch.
        // Talkers have different prefix lengths. Only attention needs
        // individual rows; do not pad or reorder anyone's history.
        var parts: [max_lanes]mlx.mlx_array = undefined;
        for (rows, 0..) |row, i| {
            const lo: c_int = @intCast(i);
            const hi = if (rows.len == 1) B else lo + 1;
            const q = try graph.slice(y, &.{ lo, 0, 0 }, &.{ hi, 1, qd });
            const k = try graph.slice(y, &.{ lo, 0, qd }, &.{ hi, 1, qd + kd });
            const v = try graph.slice(y, &.{ lo, 0, qd + kd }, &.{ hi, 1, qd + 2 * kd });
            parts[i] = try graph.adopt(try cachedAttention(q, k, v, layer, d, row, depth, mask, s));
        }
        break :blk if (rows.len == 1) parts[0] else try graph.concat(parts[0..rows.len], 0);
    } else blk: {
        const q = try graph.adopt(try layer.q.forward(xn, s));
        const k = try graph.adopt(try layer.k.forward(xn, s));
        const v = try graph.adopt(try layer.v.forward(xn, s));
        break :blk try graph.adopt(try cachedAttention(q, k, v, layer, d, rows[0], depth, mask, s));
    };
    const o = try lc.o.forward(&layer.o, af, s);
    defer _ = mlx.mlx_array_free(o);
    const hr = try addRmsNorm(x, o, try weightFor(&lc.post_norm, layer.post_norm, o, s), d, s);
    const h1 = hr.sum;
    defer _ = mlx.mlx_array_free(h1);

    const hnn = hr.normed;
    defer _ = mlx.mlx_array_free(hnn);
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    if (L == 1 and layer.gu != null) {
        const both = try lc.gu.forward(&layer.gu.?, hnn, s);
        defer _ = mlx.mlx_array_free(both);
        if (try fused_activations.swigluJoined(s, both)) |y| {
            _ = mlx.mlx_array_free(act);
            act = y;
        } else {
            const f: c_int = @divExact(mlx.getShape(both)[2], 2);
            const g = try sliceLast(both, 0, f, s);
            defer _ = mlx.mlx_array_free(g);
            const u = try sliceLast(both, f, 2 * f, s);
            defer _ = mlx.mlx_array_free(u);
            _ = mlx.mlx_array_free(act);
            act = try swiglu(g, u, s);
        }
    } else {
        const g = try layer.gate.forward(hnn, s);
        defer _ = mlx.mlx_array_free(g);
        const u = try layer.up.forward(hnn, s);
        defer _ = mlx.mlx_array_free(u);
        _ = mlx.mlx_array_free(act);
        act = try swiglu(g, u, s);
    }
    const down = try lc.down.forward(&layer.down, act, s);
    defer _ = mlx.mlx_array_free(down);
    const r = try addRmsNorm(h1, down, try weightFor(&lc.next_norm, next_norm, down, s), d, s);
    return .{ .x = r.sum, .normed = r.normed };
}

/// Cached Qwen3 stack forward. Advances `cache.offset` by the input length.
/// At decode (L==1, hd 128) the exact cos|sin row for this offset is probed
/// ONCE and every layer takes the fused QK-norm+RoPE dispatch.
fn qwenStackCached(x_in: mlx.mlx_array, layers: []const QwenLayer, final_norm: mlx.mlx_array, d: QwenDims, cache: *StackCache, s: S) !mlx.mlx_array {
    return qwenStacks(x_in, layers, final_norm, d, &.{cache}, s);
}

fn qwenStacks(x_in: mlx.mlx_array, layers: []const QwenLayer, final_norm: mlx.mlx_array, d: QwenDims, caches: []const *StackCache, s: S) !mlx.mlx_array {
    const cache = caches[0];
    const L: u32 = @intCast(mlx.getShape(x_in)[1]);
    // The same additive bf16 mask serves every layer of this prefill.
    const mask = if (cache.offset != 0 or L <= 1) null else if (L == 2) blk: {
        if (cache.pair_mask.ctx == null) cache.pair_mask = try buildAdditiveCausalMask(2, s);
        break :blk cache.pair_mask;
    } else try buildAdditiveCausalMask(@intCast(L), s);
    defer if (L != 2) {
        if (mask) |m| _ = mlx.mlx_array_free(m);
    };
    var buf: [max_lanes]CacheRow = undefined;
    const rows = buf[0..caches.len];
    for (rows, caches) |*row, c| row.* = .{ .cache = c };
    defer for (rows) |row| {
        if (row.fused) |fq| {
            if (row.owns_angles) _ = mlx.mlx_array_free(fq.angles);
        }
    };
    if (L == 1 and (rows.len > 1 or mlx.getShape(x_in)[0] == 1) and d.head_dim == 128 and qk_norm_rope.qkNormRopeFusedWanted()) {
        for (rows) |*row| {
            const c = row.cache;
            const pos = c.offset;
            const angles = if (pos < c.angles.len and c.angles[pos].ctx != null) c.angles[pos] else blk: {
                const angle = try qk_norm_rope.ropeAngleRow(s, 128, mlx.mlx_optional_float.some(d.theta), .{ .ctx = null }, @intCast(pos), std.heap.c_allocator);
                if (pos < c.angles.len) c.angles[pos] = angle;
                break :blk angle;
            };
            // eps must stay a zero-dimensional Metal scalar.
            row.owns_angles = pos >= c.angles.len;
            row.fused = .{ .angles = angles, .eps_arr = d.eps_arr };
        }
    }
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, x_in));
    var xn: ?mlx.mlx_array = null;
    for (layers, 0..) |*layer, i| {
        const next_norm = if (i + 1 < layers.len) layers[i + 1].input_norm else final_norm;
        const r = try qwenLayerCached(x, xn, next_norm, layer, d, rows, i, mask, s);
        _ = mlx.mlx_array_free(x);
        if (xn) |n| _ = mlx.mlx_array_free(n);
        x = r.x;
        xn = r.normed;
    }
    _ = mlx.mlx_array_free(x);
    for (caches) |c| c.offset += L;
    return xn.?;
}

// ── Model ──

pub const TtsModel = struct {
    cfg: TtsConfig,
    allocator: std.mem.Allocator,
    s: S,

    // Talker.
    text_embedding: mlx.mlx_array, // [text_vocab, t_hidden]
    codec_embedding: mlx.mlx_array, // [codec_vocab, t_hidden]
    text_proj_fc1: TtsLinear,
    text_proj_fc2: TtsLinear,
    talker_layers: []QwenLayer,
    talker_norm: mlx.mlx_array,
    codec_head: TtsLinear, // [codec_vocab, t_hidden]

    // Code predictor.
    cp_layers: []QwenLayer,
    cp_norm: mlx.mlx_array,
    cp_codec_embedding: []mlx.mlx_array, // [num_code_groups-1] each [codec_vocab, t_hidden]
    cp_lm_head: []TtsLinear, // [num_code_groups-1] each [codec_vocab, cp_hidden]
    cp_small_to_mtp: ?TtsLinear, // [cp_hidden, t_hidden] when present

    // ECAPA-TDNN speaker encoder (zero-shot voice cloning). Present on the
    // `-Base` checkpoints (which ship `speaker_encoder.*`); null otherwise.
    speaker: ?SpeakerEncoder = null,

    // 0-dim f32 eps scalars for the fused residual+norm kernel (a [1] array
    // binds `constant float*` and the kernel fails to COMPILE — the metal_kernel
    // signature class).
    t_eps_arr: mlx.mlx_array = .{ .ctx = null },
    cp_eps_arr: mlx.mlx_array = .{ .ctx = null },

    // Compiled predictor chain (lazy; rebuilt when temp/top_k change since the
    // trace bakes them in).
    cp_chain_compiled: ?mlx.mlx_closure = null,
    cp_chain_temp: f32 = 0,
    cp_chain_topk: u32 = 0,
    cp_chain_failed: bool = false,

    pub fn deinit(self: *TtsModel) void {
        const a = self.allocator;
        if (self.cp_chain_compiled) |c| _ = mlx.mlx_closure_free(c);
        if (self.t_eps_arr.ctx != null) _ = mlx.mlx_array_free(self.t_eps_arr);
        if (self.cp_eps_arr.ctx != null) _ = mlx.mlx_array_free(self.cp_eps_arr);
        if (self.speaker) |*sp| sp.deinit();
        _ = mlx.mlx_array_free(self.text_embedding);
        _ = mlx.mlx_array_free(self.codec_embedding);
        self.text_proj_fc1.deinit();
        self.text_proj_fc2.deinit();
        for (self.talker_layers) |*l| l.deinit();
        a.free(self.talker_layers);
        _ = mlx.mlx_array_free(self.talker_norm);
        self.codec_head.deinit();
        for (self.cp_layers) |*l| l.deinit();
        a.free(self.cp_layers);
        _ = mlx.mlx_array_free(self.cp_norm);
        for (self.cp_codec_embedding) |e| _ = mlx.mlx_array_free(e);
        a.free(self.cp_codec_embedding);
        for (self.cp_lm_head) |*l| l.deinit();
        a.free(self.cp_lm_head);
        if (self.cp_small_to_mtp) |*l| l.deinit();
    }

    /// text_projection(text_embedding(ids)) → [1, N, t_hidden].
    fn projectText(self: *const TtsModel, ids: []const i32) !mlx.mlx_array {
        const e = try embed(self.text_embedding, ids, self.cfg.t_hidden, self.s);
        defer _ = mlx.mlx_array_free(e);
        const fc1 = try self.text_proj_fc1.forward(e, self.s);
        defer _ = mlx.mlx_array_free(fc1);
        const act = try silu(fc1, self.s);
        defer _ = mlx.mlx_array_free(act);
        return self.text_proj_fc2.forward(act, self.s);
    }

    fn talkerDims(self: *const TtsModel) QwenDims {
        return .{ .hidden = self.cfg.t_hidden, .heads = self.cfg.t_heads, .kv = self.cfg.t_kv, .head_dim = self.cfg.t_head_dim, .eps = self.cfg.t_rms_eps, .theta = self.cfg.t_rope_theta, .eps_arr = self.t_eps_arr };
    }
    fn cpDims(self: *const TtsModel) QwenDims {
        return .{ .hidden = self.cfg.cp_hidden, .heads = self.cfg.cp_heads, .kv = self.cfg.cp_kv, .head_dim = self.cfg.cp_head_dim, .eps = self.cfg.cp_rms_eps, .theta = self.cfg.cp_rope_theta, .eps_arr = self.cp_eps_arr };
    }

    /// What conditions one generation besides its text.
    pub const Cond = struct {
        /// A cloned voice: the reference clip's ECAPA embedding `[1, t_hidden]`.
        speaker_embed: ?mlx.mlx_array = null,
        /// A built-in voice: its row in the codec table (`TtsConfig.Speaker.id`).
        speaker_id: ?i32 = null,
        /// A `codec_language_id` value; null = auto.
        language: ?i32 = null,
        /// The instruct turn's token ids (`Synthesizer.buildInstructIds`).
        instruct_ids: ?[]const i32 = null,
        /// The clip itself, beside its embedding: the talker continues it (Base).
        clip: ?Clip = null,
        seed: u64 = 0,
    };

    /// A reference clip as the talker reads it: its codes `[T, 16]` and its transcript's token ids.
    pub const Clip = struct { codes: mlx.mlx_array, text_ids: []const i32 };

    /// The talker's first input and the text it still has to read.
    const Prefill = struct {
        seq: mlx.mlx_array,
        /// Text fed one position a frame after the prefix, `[1, n, H]` (n = 0 when the prefix holds all of it).
        trailing: mlx.mlx_array,
        tts_pad: mlx.mlx_array,
    };

    /// The reference's input layout: `[instruct] role, codec prefix (+ voice) under tts_pad/tts_bos, text`. A Base
    /// checkpoint streams its text (first token in the prefix, the rest a position a frame; behind a clip,
    /// `clipPrompt`); VoiceDesign and CustomVoice read all of it in the prefix, as the reference runs them.
    fn prefill(self: *const TtsModel, input_ids: []const i32, cond: Cond) !Prefill {
        const s = self.s;
        const cfg = &self.cfg;
        const H = cfg.t_hidden;
        const hc: c_int = @intCast(H);

        const text_embed = try self.projectText(input_ids);
        defer _ = mlx.mlx_array_free(text_embed);
        const n_ids: c_int = @intCast(input_ids.len);

        const tts_ids = [_]i32{ cfg.tts_bos, cfg.tts_eos, cfg.tts_pad };
        const tts_embeds = try self.projectText(&tts_ids);
        defer _ = mlx.mlx_array_free(tts_embeds);
        const tts_bos = try sliceSeq(tts_embeds, 0, 1, hc, s);
        defer _ = mlx.mlx_array_free(tts_bos);
        const tts_eos = try sliceSeq(tts_embeds, 1, 2, hc, s);
        defer _ = mlx.mlx_array_free(tts_eos);
        const tts_pad = try sliceSeq(tts_embeds, 2, 3, hc, s);
        errdefer _ = mlx.mlx_array_free(tts_pad);

        var prefill_buf: [4]i32 = undefined;
        const codec_pre = try embed(self.codec_embedding, cfg.codecPrefill(cond.language, &prefill_buf), H, s);
        defer _ = mlx.mlx_array_free(codec_pre);
        const suffix = [_]i32{ cfg.codec_pad, cfg.codec_bos };
        const codec_suf = try embed(self.codec_embedding, &suffix, H, s);
        defer _ = mlx.mlx_array_free(codec_suf);
        // The voice is ONE position between the think prefix and [pad, bos]: a clone's embedding or a built-in
        // speaker's codec row. The rest is `codec_len`-relative.
        const voice: ?mlx.mlx_array = if (cond.speaker_embed) |spk|
            try reshape(spk, &[_]c_int{ 1, 1, hc }, s)
        else if (cond.speaker_id) |id|
            try embed(self.codec_embedding, &[_]i32{id}, H, s)
        else
            null;
        defer if (voice) |v| {
            _ = mlx.mlx_array_free(v);
        };
        const codec_embed = if (voice) |v|
            try concat(&[_]mlx.mlx_array{ codec_pre, v, codec_suf }, 1, s)
        else
            try concat(&[_]mlx.mlx_array{ codec_pre, codec_suf }, 1, s);
        defer _ = mlx.mlx_array_free(codec_embed);
        const codec_len: c_int = mlx.getShape(codec_embed)[1];

        // role_embed = text_embed[:, :3, :]
        const role = try sliceSeq(text_embed, 0, 3, hc, s);
        defer _ = mlx.mlx_array_free(role);

        // combined = concat([tts_pad x (codec_len-2), tts_bos]) + codec_embed[:, :-1, :]
        const pad_count: c_int = codec_len - 2;
        var pad_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pad_b);
        try mlx.check(mlx.mlx_broadcast_to(&pad_b, tts_pad, &[_]c_int{ 1, pad_count, hc }, 3, s));
        const combined_a = try concat(&[_]mlx.mlx_array{ pad_b, tts_bos }, 1, s);
        defer _ = mlx.mlx_array_free(combined_a);
        const codec_head_slice = try sliceSeq(codec_embed, 0, codec_len - 1, hc, s);
        defer _ = mlx.mlx_array_free(codec_head_slice);
        const combined = try addA(combined_a, codec_head_slice, s);
        defer _ = mlx.mlx_array_free(combined);
        const codec_bos = try sliceSeq(codec_embed, codec_len - 1, codec_len, hc, s);
        defer _ = mlx.mlx_array_free(codec_bos);

        const instruct: ?mlx.mlx_array = if (cond.instruct_ids) |ids| try self.projectText(ids) else null;
        defer if (instruct) |i| {
            _ = mlx.mlx_array_free(i);
        };
        var parts: [5]mlx.mlx_array = undefined;
        var n: usize = 0;
        if (instruct) |i| {
            parts[n] = i;
            n += 1;
        }
        parts[n..][0..2].* = .{ role, combined };
        n += 2;

        if (cond.clip) |clip| {
            const text = try sliceSeq(text_embed, 3, n_ids - 5, hc, s);
            defer _ = mlx.mlx_array_free(text);
            const p = try self.clipPrompt(clip, text, tts_eos, tts_pad, codec_bos);
            defer _ = mlx.mlx_array_free(p.seq);
            errdefer _ = mlx.mlx_array_free(p.trailing);
            parts[n] = p.seq;
            return .{ .seq = try concat(parts[0 .. n + 1], 1, s), .trailing = p.trailing, .tts_pad = tts_pad };
        }
        if (cfg.kind == .base) {
            // first_text = text_embed[:, 3:4, :] + codec_bos; trailing = concat([text_embed[:, 4:-5, :], tts_eos])
            const text3 = try sliceSeq(text_embed, 3, 4, hc, s);
            defer _ = mlx.mlx_array_free(text3);
            const first_text = try addA(text3, codec_bos, s);
            defer _ = mlx.mlx_array_free(first_text);
            parts[n] = first_text;
            const seq = try concat(parts[0 .. n + 1], 1, s);
            errdefer _ = mlx.mlx_array_free(seq);
            const text_mid = try sliceSeq(text_embed, 4, n_ids - 5, hc, s);
            defer _ = mlx.mlx_array_free(text_mid);
            return .{ .seq = seq, .trailing = try concat(&[_]mlx.mlx_array{ text_mid, tts_eos }, 1, s), .tts_pad = tts_pad };
        }
        // concat([text_embed[:, 3:-5, :], tts_eos]) + codec_pad, then tts_pad + codec_bos
        const text_mid = try sliceSeq(text_embed, 3, n_ids - 5, hc, s);
        defer _ = mlx.mlx_array_free(text_mid);
        const text_all = try concat(&[_]mlx.mlx_array{ text_mid, tts_eos }, 1, s);
        defer _ = mlx.mlx_array_free(text_all);
        const codec_pad = try sliceSeq(codec_embed, codec_len - 2, codec_len - 1, hc, s);
        defer _ = mlx.mlx_array_free(codec_pad);
        const text_on_pad = try addA(text_all, codec_pad, s);
        defer _ = mlx.mlx_array_free(text_on_pad);
        const last = try addA(tts_pad, codec_bos, s);
        defer _ = mlx.mlx_array_free(last);
        parts[n..][0..2].* = .{ text_on_pad, last };
        const seq = try concat(parts[0 .. n + 2], 1, s);
        errdefer _ = mlx.mlx_array_free(seq);
        return .{ .seq = seq, .trailing = try sliceSeq(text_embed, 0, 0, hc, s), .tts_pad = tts_pad };
    }

    /// The reference's `generate_icl_prompt`, streaming: the clip's transcript, the text and tts_eos, a position each
    /// over codec_bos and the clip's frames. Text past the last frame trails; frames past the last word read tts_pad.
    fn clipPrompt(self: *const TtsModel, clip: Clip, text: mlx.mlx_array, tts_eos: mlx.mlx_array, tts_pad: mlx.mlx_array, codec_bos: mlx.mlx_array) !struct { seq: mlx.mlx_array, trailing: mlx.mlx_array } {
        var g = ops.Graph.init(self.allocator, self.s);
        defer g.deinit();
        const words = try g.concat(&.{ try g.adopt(try self.projectText(clip.text_ids)), text, tts_eos }, 1);
        const frames = ops.shape(clip.codes)[0];
        // The 16 codes of a frame are one position: the sum of their embeddings, in f32 as torch sums bf16.
        var sum = try g.zeros(&.{ 1, 1 }, .float32);
        for (0..self.cfg.num_code_groups) |q| {
            const table = if (q == 0) self.codec_embedding else self.cp_codec_embedding[q - 1];
            const ids = try g.reshape(try g.sliceAxis(clip.codes, 1, @intCast(q), @intCast(q + 1)), &.{frames});
            sum = try g.add(sum, try g.take(table, ids, 0));
        }
        const heard = try g.expandDims(try g.astype(sum, ops.dtype(self.codec_embedding)), 0);
        const codec = try g.concat(&.{ codec_bos, heard }, 1);
        const n_words = ops.shape(words)[1];
        const n_codec = frames + 1;
        const read = @min(n_words, n_codec);
        var over = try g.sliceAxis(words, 1, 0, read);
        if (n_codec > read) over = try g.concat(&.{ over, try g.broadcast(tts_pad, &.{ 1, n_codec - read, ops.shape(words)[2] }) }, 1);
        return .{ .seq = g.escape(try g.add(over, codec)), .trailing = g.escape(try g.sliceAxis(words, 1, read, n_words)) };
    }

    /// Generate the `[T, 16]` codebook matrix from text token ids under `cond`. Caller owns the returned slice.
    pub fn generateCodes(self: *TtsModel, input_ids: []const i32, max_frames: u32, progress: ?sse.Progress, cond: Cond) ![][16]u32 {
        const s = self.s;
        const cfg = self.cfg;
        const hc: c_int = @intCast(cfg.t_hidden);

        const pf = try self.prefill(input_ids, cond);
        const tts_pad = pf.tts_pad;
        defer _ = mlx.mlx_array_free(tts_pad);
        const trailing = pf.trailing;
        defer _ = mlx.mlx_array_free(trailing);
        const trailing_len: u32 = @intCast(mlx.getShape(trailing)[1]);
        // The current talker input: the full prefix on frame 0, then one new position per frame.
        var input = pf.seq;

        // Suppress mask for codebook-0: [codec_vocab-1024, codec_vocab) except eos → -inf.
        const suppress_mask = try self.buildSuppressMask();
        defer _ = mlx.mlx_array_free(suppress_mask);

        var codes_list = std.ArrayList([16]u32).empty;
        errdefer codes_list.deinit(self.allocator);
        var code0_hist = std.ArrayList(i32).empty; // unique code0s for repetition penalty
        defer code0_hist.deinit(self.allocator);
        var rng: u64 = cond.seed;

        const t_dims = self.talkerDims();
        var talker_cache = try StackCache.init(self.allocator, self.talker_layers.len);
        defer talker_cache.deinit(self.allocator);
        var predictor_cache = try StackCache.init(self.allocator, self.cp_layers.len);
        defer predictor_cache.deinit(self.allocator);

        var trailing_idx: u32 = 0;
        var frame: u32 = 0;
        // Pipelined: frame f+1's talker starts before frame f's codes are read, so the GPU never waits on the
        // host; the repetition penalty's history then lives on the GPU too.
        const pipelined = gpuPredictEnabled() and (pipeline_override orelse true);
        var seen: ?mlx.mlx_array = null;
        defer if (seen) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (pipelined and cfg.rep_penalty != 1.0) {
            const z = try self.allocator.alloc(f32, cfg.codec_vocab);
            defer self.allocator.free(z);
            @memset(z, 0);
            seen = mlx.mlx_array_new_data(z.ptr, &[_]c_int{ 1, 1, @intCast(cfg.codec_vocab) }, 3, .float32);
        }
        var pending: ?mlx.mlx_array = null;
        defer if (pending) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const io_prof = std.Io.Threaded.global_single_threaded.io();
        const gpu_chain = gpuPredictEnabled();
        var talker_ns: u64 = 0; // host path: talker+code0 sync | gpu path: whole-frame graph build
        var predict_ns: u64 = 0; // host path: 15-sync predictor | gpu path: the ONE eval+readback
        var tail_ns: u64 = 0; // next-input build (host path only; the gpu path builds it pre-sync)
        while (frame < max_frames) : (frame += 1) {
            // Audio length is model-determined (until EOS), so total is unknown:
            // emit step=frame with total=0 (indeterminate) every few frames.
            if (progress) |p| if (frame % 8 == 0) {
                p.emit("Generating audio", frame, 0);
                if (p.boundary()) {
                    _ = mlx.mlx_array_free(input);
                    return error.Cancelled;
                }
            };
            var pt0 = std.Io.Timestamp.now(io_prof, .boot);
            const hidden = try qwenStackCached(input, self.talker_layers, self.talker_norm, t_dims, &talker_cache, s);
            _ = mlx.mlx_array_free(input);
            input = .{ .ctx = null }; // mark freed; reassigned below on the non-break path
            defer _ = mlx.mlx_array_free(hidden);
            const L: c_int = mlx.getShape(hidden)[1];
            const last_hidden = try sliceSeq(hidden, L - 1, L, hc, s); // [1,1,H]
            defer _ = mlx.mlx_array_free(last_hidden);

            const logits0 = try self.codec_head.forward(last_hidden, s); // [1,1,codec_vocab]
            defer _ = mlx.mlx_array_free(logits0);

            if (gpu_chain) {
                // Build the WHOLE frame — code0 sample, 15-step predictor,
                // next talker input — as one lazy graph, then sync once.
                // On the EOS frame the predictor work is discarded (a few ms,
                // once per request); rng advances for the discarded draws, but
                // no kept output ever consumed those keys, so the emitted
                // codes stay byte-identical to the host loop's (lazy chain;
                // the COMPILED chain is the banded exception).
                var code_arrs: [16]mlx.mlx_array = @splat(.{ .ctx = null });
                defer for (&code_arrs) |*a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
                };
                code_arrs[0] = try self.sampleCode0Lazy(logits0, suppress_mask, code0_hist.items, seen, &rng, frame == 0);
                if (seen) |old_seen| {
                    const id3 = try reshape(code_arrs[0], &[_]c_int{ 1, 1, 1 }, s);
                    defer _ = mlx.mlx_array_free(id3);
                    const one = mlx.mlx_array_new_float(1);
                    defer _ = mlx.mlx_array_free(one);
                    var next_seen = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_put_along_axis(&next_seen, old_seen, id3, one, 2, s));
                    _ = mlx.mlx_array_free(old_seen);
                    seen = next_seen;
                }
                // Start the talker executing while the predictor chain encodes.
                asyncKick(code_arrs[0]);

                // The new talker is already running. Read the previous frame
                // here so EOS skips the entire next 15-step predictor.
                if (pending) |pc| {
                    pending = null;
                    defer _ = mlx.mlx_array_free(pc);
                    talker_ns += @intCast(pt0.untilNow(io_prof, .boot).nanoseconds);
                    const pt1 = std.Io.Timestamp.now(io_prof, .boot);
                    const frame_codes = try readIds(pc, 16);
                    predict_ns += @intCast(pt1.untilNow(io_prof, .boot).nanoseconds);
                    if (frame_codes[0] == @as(u32, @intCast(cfg.codec_eos))) break;
                    try codes_list.append(self.allocator, frame_codes);
                    pt0 = std.Io.Timestamp.now(io_prof, .boot);
                }

                // Predictor: KV-cached steps first (fewest nodes), then the
                // compiled full-re-forward chain, then the lazy full
                // re-forward (the bit-exact kill-switch path).
                var codes16: mlx.mlx_array = .{ .ctx = null };
                var codec_sum: mlx.mlx_array = .{ .ctx = null };
                if (cpCacheEnabled()) {
                    codec_sum = try self.predictCodesCachedLazy(last_hidden, &code_arrs, &.{&rng}, &predictor_cache);
                    errdefer _ = mlx.mlx_array_free(codec_sum);
                    codes16 = try concat(&code_arrs, 0, s);
                    if (!cp_cache_engaged) {
                        cp_cache_engaged = true;
                        log.info("[tts] KV-cached predictor steps engaged\n", .{});
                    }
                } else if (self.ensureCpChain()) |closure| compiled: {
                    var inputs: [17]mlx.mlx_array = undefined;
                    inputs[0] = last_hidden;
                    inputs[1] = code_arrs[0];
                    var n_in: usize = 2;
                    var keys: [15]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer for (&keys) |*k| {
                        if (k.ctx != null) _ = mlx.mlx_array_free(k.*);
                    };
                    if (cfg.temperature > 0) {
                        for (0..15) |i| {
                            keys[i] = mlx.mlx_array_new();
                            if (mlx.mlx_random_key(&keys[i], rng) != 0) break :compiled;
                            rng +%= 1;
                            inputs[2 + i] = keys[i];
                        }
                        n_in = 17;
                    }
                    const in_vec = mlx.mlx_vector_array_new_data(&inputs, n_in);
                    defer _ = mlx.mlx_vector_array_free(in_vec);
                    var out_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(out_vec);
                    if (mlx.mlx_closure_apply(&out_vec, closure, in_vec) != 0) break :compiled;
                    if (mlx.mlx_vector_array_size(out_vec) != 2) break :compiled;
                    var c16 = mlx.mlx_array_new();
                    if (mlx.mlx_vector_array_get(&c16, out_vec, 0) != 0) {
                        _ = mlx.mlx_array_free(c16);
                        break :compiled;
                    }
                    var cs = mlx.mlx_array_new();
                    if (mlx.mlx_vector_array_get(&cs, out_vec, 1) != 0) {
                        _ = mlx.mlx_array_free(c16);
                        _ = mlx.mlx_array_free(cs);
                        break :compiled;
                    }
                    codes16 = c16;
                    codec_sum = cs;
                }
                if (codes16.ctx == null) {
                    try self.predictCodesLazy(last_hidden, &code_arrs, &rng);
                    codes16 = try concat(&code_arrs, 0, s);
                    codec_sum = self.sumCodecEmbedsLazy(&code_arrs) catch |e| {
                        _ = mlx.mlx_array_free(codes16);
                        return e;
                    };
                } else asyncKick(codes16);
                defer _ = mlx.mlx_array_free(codes16);
                defer _ = mlx.mlx_array_free(codec_sum);

                const next_text = if (trailing_idx < trailing_len) blk: {
                    const t = try sliceSeq(trailing, @intCast(trailing_idx), @intCast(trailing_idx + 1), hc, s);
                    break :blk t;
                } else blk: {
                    var t = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&t, tts_pad));
                    break :blk t;
                };
                defer _ = mlx.mlx_array_free(next_text);
                const next_input = try addA(next_text, codec_sum, s); // [1,1,H]

                if (pipelined) {
                    const both = [_]mlx.mlx_array{ codes16, next_input };
                    const vec = mlx.mlx_vector_array_new_data(&both, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    _ = mlx.mlx_async_eval(vec);
                    talker_ns += @intCast(pt0.untilNow(io_prof, .boot).nanoseconds);
                    if (trailing_idx < trailing_len) trailing_idx += 1;
                    pending = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&pending.?, codes16));
                    input = next_input;
                    continue;
                }

                talker_ns += @intCast(pt0.untilNow(io_prof, .boot).nanoseconds);
                const pt1 = std.Io.Timestamp.now(io_prof, .boot);
                const frame_codes = readIds(codes16, 16) catch |e| {
                    _ = mlx.mlx_array_free(next_input);
                    return e;
                };
                predict_ns += @intCast(pt1.untilNow(io_prof, .boot).nanoseconds);

                if (!gpu_predict_engaged) {
                    gpu_predict_engaged = true;
                    log.info("[tts] GPU-chained code predictor engaged (1 sync/frame)\n", .{});
                }
                if (env.get(.TTS_TRACE) != null and frame < 60) std.debug.print("{d} ", .{frame_codes[0]});
                if (frame_codes[0] == @as(u32, @intCast(cfg.codec_eos))) {
                    _ = mlx.mlx_array_free(next_input);
                    break;
                }
                const c0i: i32 = @intCast(frame_codes[0]);
                if (std.mem.indexOfScalar(i32, code0_hist.items, c0i) == null) {
                    try code0_hist.append(self.allocator, c0i);
                }
                try codes_list.append(self.allocator, frame_codes);
                if (trailing_idx < trailing_len) trailing_idx += 1;
                input = next_input;
                continue;
            }

            const code0 = try self.sampleCode0(logits0, suppress_mask, code0_hist.items, &rng, frame == 0);
            talker_ns += @intCast(pt0.untilNow(io_prof, .boot).nanoseconds);

            if (env.get(.TTS_TRACE) != null and frame < 60) std.debug.print("{d} ", .{code0});
            if (code0 == @as(u32, @intCast(cfg.codec_eos))) break;

            // Track unique code0 for the next step's repetition penalty.
            const c0i: i32 = @intCast(code0);
            if (std.mem.indexOfScalar(i32, code0_hist.items, c0i) == null) {
                try code0_hist.append(self.allocator, c0i);
            }

            // Code predictor: codebooks 1..15.
            const pt1 = std.Io.Timestamp.now(io_prof, .boot);
            var frame_codes: [16]u32 = undefined;
            frame_codes[0] = code0;
            try self.predictCodes(last_hidden, &frame_codes, &rng);
            predict_ns += @intCast(pt1.untilNow(io_prof, .boot).nanoseconds);

            try codes_list.append(self.allocator, frame_codes);

            // Build next position embedding: text_embed_next + Σ codec embeds.
            const pt2 = std.Io.Timestamp.now(io_prof, .boot);
            const next_text = if (trailing_idx < trailing_len) blk: {
                const t = try sliceSeq(trailing, @intCast(trailing_idx), @intCast(trailing_idx + 1), hc, s);
                trailing_idx += 1;
                break :blk t;
            } else blk: {
                var t = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&t, tts_pad));
                break :blk t;
            };
            defer _ = mlx.mlx_array_free(next_text);

            const codec_sum = try self.sumCodecEmbeds(&frame_codes);
            defer _ = mlx.mlx_array_free(codec_sum);
            input = try addA(next_text, codec_sum, s); // [1,1,H]
            _ = mlx.mlx_array_eval(input);
            tail_ns += @intCast(pt2.untilNow(io_prof, .boot).nanoseconds);
        }
        if (input.ctx != null) _ = mlx.mlx_array_free(input);
        if (pending) |pc| {
            // The last frame built: its codes are the final read (the loop ended on max_frames, not on EOS).
            const frame_codes = try readIds(pc, 16);
            _ = mlx.mlx_array_free(pc);
            pending = null;
            if (frame_codes[0] != @as(u32, @intCast(cfg.codec_eos))) try codes_list.append(self.allocator, frame_codes);
        }
        if (gpu_chain) {
            log.debug("[tts] frame-loop split (gpu-chain): build {d:.0} ms, sync {d:.0} ms over {d} frames\n", .{ @as(f64, @floatFromInt(talker_ns)) / 1e6, @as(f64, @floatFromInt(predict_ns)) / 1e6, codes_list.items.len });
        } else {
            log.debug("[tts] frame-loop split: talker+code0 {d:.0} ms, predictor {d:.0} ms, tail {d:.0} ms over {d} frames\n", .{ @as(f64, @floatFromInt(talker_ns)) / 1e6, @as(f64, @floatFromInt(predict_ns)) / 1e6, @as(f64, @floatFromInt(tail_ns)) / 1e6, codes_list.items.len });
        }

        return codes_list.toOwnedSlice(self.allocator);
    }

    // Talkers project their one-position inputs together. Each owns its
    // attention history, text position, sampling state and queued frame.
    pub const VoiceLane = struct {
        pf: Prefill,
        clip: ?mlx.mlx_array,
        cache: StackCache,
        rng: u64,
        seen: ?mlx.mlx_array,
        frames: std.ArrayList([16]u32) = .empty,
        pending: ?mlx.mlx_array = null,
        done: bool = false,

        fn init(m: *TtsModel, ids: []const i32, cond: Cond) !VoiceLane {
            var g = ops.Graph.init(m.allocator, m.s);
            defer g.deinit();
            const seen = if (m.cfg.rep_penalty != 1) try g.zeros(&.{ 1, 1, @intCast(m.cfg.codec_vocab) }, .float32) else null;
            var cache = try StackCache.init(m.allocator, m.talker_layers.len);
            errdefer cache.deinit(m.allocator);
            const clip = if (cond.clip) |c| try g.keep(c.codes) else null;
            return .{
                .cache = cache,
                .pf = try m.prefill(ids, cond),
                .rng = cond.seed,
                .seen = if (seen) |a| g.escape(a) else null,
                .clip = if (clip) |c| g.escape(c) else null,
            };
        }

        pub fn deinit(l: *VoiceLane, a: std.mem.Allocator) void {
            l.frames.deinit(a);
            l.cache.deinit(a);
            _ = mlx.mlx_array_free(l.pf.seq);
            _ = mlx.mlx_array_free(l.pf.trailing);
            _ = mlx.mlx_array_free(l.pf.tts_pad);
            if (l.clip) |v| _ = mlx.mlx_array_free(v);
            if (l.seen) |v| _ = mlx.mlx_array_free(v);
            if (l.pending) |v| _ = mlx.mlx_array_free(v);
        }

        pub fn accept(l: *VoiceLane, m: *TtsModel) !void {
            const pending = l.pending orelse return;
            const codes = try readIds(pending, 16);
            _ = mlx.mlx_array_free(pending);
            l.pending = null;
            if (codes[0] == m.cfg.codec_eos) {
                l.done = true;
                return;
            }
            try l.frames.append(m.allocator, codes);
        }

        fn firstCode(l: *VoiceLane, m: *TtsModel, g: *ops.Graph, mask: mlx.mlx_array, last: mlx.mlx_array) !mlx.mlx_array {
            const s = m.s;
            const logits = try g.adopt(try m.codec_head.forward(last, s));
            const code = try g.adopt(try m.sampleCode0Lazy(logits, mask, &.{}, l.seen, &l.rng, l.pending == null and l.frames.items.len == 0));
            asyncKick(code);
            if (l.seen) |old| {
                const id = try g.reshape(code, &.{ 1, 1, 1 });
                const one = try g.scalar(1, .float32);
                var seen = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_put_along_axis(&seen, old, id, one, 2, s));
                _ = mlx.mlx_array_free(old);
                l.seen = seen;
            }
            return code;
        }
    };

    pub fn canGroup(self: *const TtsModel) bool {
        // The exact comparison covers the 1.7B Base affine 8-bit pack.
        const cfg = self.cfg;
        if (cfg.kind != .base or cfg.t_hidden != 2048 or cfg.cp_hidden != 1024 or cfg.num_code_groups != 16 or
            !mlx.streamIsGpu(self.s) or !gpuPredictEnabled() or !cpCacheEnabled() or !(pipeline_override orelse true)) return false;
        for ([_][]QwenLayer{ self.talker_layers, self.cp_layers }) |layers| for (layers) |*layer| {
            if (layer.qkv == null or layer.qkv.?.bits != 8 or layer.gu == null or layer.gu.?.bits != 8 or
                layer.o.bits != 8 or layer.down.bits != 8) return false;
        };
        for (self.cp_lm_head) |*head| if (head.bits != 8) return false;
        return self.cp_small_to_mtp != null and self.cp_small_to_mtp.?.bits == 8;
    }

    pub const VoiceBatch = struct {
        cache: StackCache,
        mask: mlx.mlx_array,

        pub fn init(m: *TtsModel) !VoiceBatch {
            const mask = try m.buildSuppressMask();
            errdefer _ = mlx.mlx_array_free(mask);
            return .{ .mask = mask, .cache = try StackCache.init(m.allocator, m.cp_layers.len) };
        }

        pub fn deinit(b: *VoiceBatch, a: std.mem.Allocator) void {
            b.cache.deinit(a);
            _ = mlx.mlx_array_free(b.mask);
        }

        pub fn step(b: *VoiceBatch, self: *TtsModel, lanes: []const *VoiceLane) !bool {
            var g = ops.Graph.init(self.allocator, self.s);
            defer g.deinit();
            var hidden: [max_lanes]mlx.mlx_array = undefined;
            var initial: [max_lanes]mlx.mlx_array = undefined;
            var keys: [max_lanes]*u64 = undefined;
            var active: [max_lanes]*VoiceLane = undefined;
            // Prefill has a variable number of positions. Once a voice
            // is decoding it contributes exactly one row per frame.
            var inputs: [max_lanes]mlx.mlx_array = undefined;
            var caches: [max_lanes]*StackCache = undefined;
            var count: usize = 0;
            for (lanes) |l| {
                if (l.done or l.cache.offset == 0) continue;
                inputs[count] = l.pf.seq;
                caches[count] = &l.cache;
                count += 1;
            }
            const decoded = if (count == 0) null else blk: {
                const x = if (count == 1) inputs[0] else try g.concat(inputs[0..count], 0);
                break :blk try g.adopt(try qwenStacks(x, self.talker_layers, self.talker_norm, self.talkerDims(), caches[0..count], self.s));
            };
            var index: c_int = 0;
            var n: usize = 0;
            for (lanes) |l| {
                if (l.done) continue;
                const last = if (l.cache.offset == 0) blk: {
                    const h = try g.adopt(try qwenStackCached(l.pf.seq, self.talker_layers, self.talker_norm, self.talkerDims(), &l.cache, self.s));
                    const len = mlx.getShape(h)[1];
                    break :blk try g.sliceAxis(h, 1, len - 1, len);
                } else blk: {
                    defer index += 1;
                    break :blk if (count == 1) decoded.? else try g.sliceAxis(decoded.?, 0, index, index + 1);
                };
                const first = try l.firstCode(self, &g, b.mask, last);
                try l.accept(self);
                if (l.done) continue;
                hidden[n] = last;
                initial[n] = first;
                keys[n] = &l.rng;
                active[n] = l;
                n += 1;
            }
            if (n == 0) return false;
            var codes: [16]mlx.mlx_array = @splat(.{});
            defer for (codes[1..]) |code| {
                if (code.ctx != null) _ = mlx.mlx_array_free(code);
            };
            codes[0] = if (n == 1) initial[0] else try g.concat(initial[0..n], 0);
            const last = if (n == 1) hidden[0] else try g.concat(hidden[0..n], 0);
            const sum = try g.adopt(try self.predictCodesCachedLazy(last, &codes, keys[0..n], &b.cache));
            const flat = try g.concat(&codes, 0);
            const by_voice = if (n == 1) flat else try g.contiguous(try g.transpose(try g.reshape(flat, &.{ 16, @intCast(n) }), &.{ 1, 0 }));
            var pending: [2 * max_lanes]mlx.mlx_array = undefined;
            for (active[0..n], 0..) |l, i| {
                const t: c_int = @intCast(l.frames.items.len);
                const text = if (t < mlx.getShape(l.pf.trailing)[1]) try g.sliceAxis(l.pf.trailing, 1, t, t + 1) else l.pf.tts_pad;
                const row: c_int = @intCast(i);
                const emb = if (n == 1) sum else try g.sliceAxis(sum, 0, row, row + 1);
                const input = try g.add(text, emb);
                const ids = if (n == 1) flat else try g.sliceAxis(by_voice, 0, row, row + 1);
                _ = mlx.mlx_array_free(l.pf.seq);
                l.pf.seq = g.escape(input);
                l.pending = g.escape(ids);
                pending[2 * i] = input;
                pending[2 * i + 1] = ids;
            }
            const vec = mlx.mlx_vector_array_new_data(&pending, n * 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_async_eval(vec));
            return true;
        }
    };

    fn buildSuppressMask(self: *const TtsModel) !mlx.mlx_array {
        const vocab = self.cfg.codec_vocab;
        const buf = try self.allocator.alloc(f32, vocab);
        defer self.allocator.free(buf);
        @memset(buf, 0);
        const lo = vocab - 1024;
        var i: u32 = lo;
        while (i < vocab) : (i += 1) {
            if (i != @as(u32, @intCast(self.cfg.codec_eos))) buf[i] = -std.math.inf(f32);
        }
        const shape = [_]c_int{ 1, 1, @intCast(vocab) };
        return mlx.mlx_array_new_data(buf.ptr, &shape, 3, .float32);
    }

    /// suppress → repetition-penalty → sample (greedy or temp+top_k), lazily —
    /// returns the `[1]` i32 code0 array unevaluated. Matches `_sample_token`'s
    /// order for codebook-0.
    fn sampleCode0Lazy(self: *const TtsModel, logits: mlx.mlx_array, suppress_mask: mlx.mlx_array, hist: []const i32, seen: ?mlx.mlx_array, rng: *u64, first: bool) !mlx.mlx_array {
        const s = self.s;
        var masked = try addA(logits, suppress_mask, s); // [1,1,V]
        defer _ = mlx.mlx_array_free(masked);

        if (seen) |sn| {
            // `seen` is 1 where a code0 already came out: the same penalty on those rows only.
            const zero = mlx.mlx_array_new_float(0);
            defer _ = mlx.mlx_array_free(zero);
            const pen = mlx.mlx_array_new_float(self.cfg.rep_penalty);
            defer _ = mlx.mlx_array_free(pen);
            var is_neg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(is_neg);
            try mlx.check(mlx.mlx_less(&is_neg, masked, zero, s));
            var mul = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mul);
            try mlx.check(mlx.mlx_multiply(&mul, masked, pen, s));
            var div = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(div);
            try mlx.check(mlx.mlx_divide(&div, masked, pen, s));
            var penalized = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(penalized);
            try mlx.check(mlx.mlx_where(&penalized, is_neg, mul, div, s));
            var hit = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hit);
            try mlx.check(mlx.mlx_greater(&hit, sn, zero, s));
            var updated = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_where(&updated, hit, penalized, masked, s));
            _ = mlx.mlx_array_free(masked);
            masked = updated;
        } else if (hist.len > 0 and self.cfg.rep_penalty != 1.0) {
            const n: c_int = @intCast(hist.len);
            const id_shape = [_]c_int{n};
            const ids = mlx.mlx_array_new_data(hist.ptr, &id_shape, 1, .int32);
            defer _ = mlx.mlx_array_free(ids);
            var sel = mlx.mlx_array_new(); // [1,1,N]
            defer _ = mlx.mlx_array_free(sel);
            try mlx.check(mlx.mlx_take_axis(&sel, masked, ids, 2, s));
            const zero = mlx.mlx_array_new_float(0);
            defer _ = mlx.mlx_array_free(zero);
            const pen = mlx.mlx_array_new_float(self.cfg.rep_penalty);
            defer _ = mlx.mlx_array_free(pen);
            var is_neg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(is_neg);
            try mlx.check(mlx.mlx_less(&is_neg, sel, zero, s));
            var mul = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mul);
            try mlx.check(mlx.mlx_multiply(&mul, sel, pen, s));
            var div = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(div);
            try mlx.check(mlx.mlx_divide(&div, sel, pen, s));
            var penalized = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(penalized);
            try mlx.check(mlx.mlx_where(&penalized, is_neg, mul, div, s));
            const ids3 = try reshape(ids, &[_]c_int{ 1, 1, n }, s);
            defer _ = mlx.mlx_array_free(ids3);
            var updated = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_put_along_axis(&updated, masked, ids3, penalized, 2, s));
            _ = mlx.mlx_array_free(masked);
            masked = updated;
        }
        const token = try sampleTokenLazy(masked, self.cfg.temperature, self.cfg.top_k, rng, s);
        if (!first) return token;
        defer _ = mlx.mlx_array_free(token);
        // Only an immediate stop would produce a header-only WAV. Substitute
        // the most likely acoustic code in that case, without another RNG
        // draw or host sync. All nonempty sequences keep their original draw.
        var g = ops.Graph.init(self.allocator, s);
        defer g.deinit();
        const eos = try g.scalar(@floatFromInt(self.cfg.codec_eos), .int32);
        const acoustic = try g.sliceAxis(masked, 2, 0, @intCast(self.cfg.codec_vocab - 1024));
        const best = try g.adopt(try argmaxLastLazy(acoustic, s));
        return g.escape(try g.where(try g.equal(token, eos), best, token));
    }

    /// Eager code0 sample (host predictor path): build lazily, read back.
    fn sampleCode0(self: *const TtsModel, logits: mlx.mlx_array, suppress_mask: mlx.mlx_array, hist: []const i32, rng: *u64, first: bool) !u32 {
        const lazy = try self.sampleCode0Lazy(logits, suppress_mask, hist, null, rng, first);
        defer _ = mlx.mlx_array_free(lazy);
        return readTokenId(lazy);
    }

    /// Project a `[1,N,t_hidden]` input to the code-predictor hidden space via
    /// `small_to_mtp_projection` (present when t_hidden != cp_hidden).
    fn projectMtp(self: *const TtsModel, x: mlx.mlx_array) !mlx.mlx_array {
        if (self.cp_small_to_mtp) |*l| {
            return l.forward(x, self.s);
        }
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&c, x));
        return c;
    }

    /// Greedy code predictor inner loop. codes[0] (=code0) must be set by the
    /// caller; writes codes[1..15]. Uses full re-forward of the (≤16-position)
    /// predictor sequence each step — cheap, and bit-exact vs the reference
    /// (caching the predictor changes the reduction order and flips near-ties).
    fn predictCodes(self: *const TtsModel, talker_hidden_last: mlx.mlx_array, codes: *[16]u32, rng: *u64) !void {
        const s = self.s;
        const cfg = self.cfg;
        const d = self.cpDims();
        const cph: c_int = @intCast(cfg.cp_hidden);
        const n_steps = cfg.num_code_groups - 1; // 15

        // Accumulated 2048-dim input items: pos0 = talker hidden; pos1 = codec
        // embedding of code0; posK+1 = cp_codec_embedding[K-1](codeK).
        var seq_items = std.ArrayList(mlx.mlx_array).empty;
        defer {
            for (seq_items.items) |it| _ = mlx.mlx_array_free(it);
            seq_items.deinit(self.allocator);
        }
        {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&h, talker_hidden_last));
            try seq_items.append(self.allocator, h);
            const ids0 = [_]i32{@intCast(codes[0])};
            try seq_items.append(self.allocator, try embed(self.codec_embedding, &ids0, cfg.t_hidden, s));
        }

        var step: u32 = 0;
        while (step < n_steps) : (step += 1) {
            const seq2048 = try concat(seq_items.items, 1, s);
            defer _ = mlx.mlx_array_free(seq2048);
            const cp_in = try self.projectMtp(seq2048);
            defer _ = mlx.mlx_array_free(cp_in);

            const hidden = try qwenStackForward(cp_in, self.cp_layers, self.cp_norm, d, s);
            defer _ = mlx.mlx_array_free(hidden);
            const L: c_int = mlx.getShape(hidden)[1];
            const last = try sliceSeq(hidden, L - 1, L, cph, s);
            defer _ = mlx.mlx_array_free(last);
            const logits = try self.cp_lm_head[step].forward(last, s);
            defer _ = mlx.mlx_array_free(logits);
            const code = try sampleToken(logits, cfg.temperature, cfg.top_k, rng, s);
            codes[step + 1] = code;

            if (step + 1 < n_steps) {
                const ids = [_]i32{@intCast(code)};
                try seq_items.append(self.allocator, try embed(self.cp_codec_embedding[step], &ids, cfg.t_hidden, s));
            }
        }
    }

    /// GPU-chained code predictor: identical per-step ops to `predictCodes`
    /// (same full re-forward, same sampling keys, same embedding takes), but
    /// every sampled code stays a lazy `[1]` i32 array feeding the next step —
    /// zero host syncs. Fills `code_arrs[1..16]` (owned by the caller);
    /// `code_arrs[0]` must already hold code0.
    fn predictCodesLazy(self: *const TtsModel, talker_hidden_last: mlx.mlx_array, code_arrs: *[16]mlx.mlx_array, rng: *u64) !void {
        const s = self.s;
        const cfg = self.cfg;
        const d = self.cpDims();
        const cph: c_int = @intCast(cfg.cp_hidden);
        const n_steps = cfg.num_code_groups - 1; // 15

        var seq_items = std.ArrayList(mlx.mlx_array).empty;
        defer {
            for (seq_items.items) |it| _ = mlx.mlx_array_free(it);
            seq_items.deinit(self.allocator);
        }
        {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&h, talker_hidden_last));
            try seq_items.append(self.allocator, h);
            try seq_items.append(self.allocator, try embedIdArr(self.codec_embedding, code_arrs[0], s));
        }

        var step: u32 = 0;
        while (step < n_steps) : (step += 1) {
            const seq2048 = try concat(seq_items.items, 1, s);
            defer _ = mlx.mlx_array_free(seq2048);
            const cp_in = try self.projectMtp(seq2048);
            defer _ = mlx.mlx_array_free(cp_in);

            const hidden = try qwenStackForward(cp_in, self.cp_layers, self.cp_norm, d, s);
            defer _ = mlx.mlx_array_free(hidden);
            const L: c_int = mlx.getShape(hidden)[1];
            const last = try sliceSeq(hidden, L - 1, L, cph, s);
            defer _ = mlx.mlx_array_free(last);
            const logits = try self.cp_lm_head[step].forward(last, s);
            defer _ = mlx.mlx_array_free(logits);
            code_arrs[step + 1] = try sampleTokenLazy(logits, cfg.temperature, cfg.top_k, rng, s);
            const stride = TTS_ASYNC_STRIDE;
            if (stride > 0 and (step + 1) % stride == 0) asyncKick(code_arrs[step + 1]);

            if (step + 1 < n_steps) {
                try seq_items.append(self.allocator, try embedIdArr(self.cp_codec_embedding[step], code_arrs[step + 1], s));
            }
        }
    }

    /// KV-cached predictor chain: step 0 prefills [talker_hidden, code0-embed]
    /// (2 positions), every later step feeds ONE new position through the cp
    /// stack — L==1, where the fused QK-norm+RoPE and residual+norm kernels
    /// engage and per-step node count drops ~30%. Positions, causal scope and
    /// rope offsets match the full re-forward exactly; kernel/reduction order
    /// differ (the banded class).
    /// Accumulate the next talker input in code order using the predictor's
    /// own embedding rows. Only the final code needs a separate lookup.
    fn predictCodesCachedLazy(self: *const TtsModel, talker_hidden_last: mlx.mlx_array, code_arrs: *[16]mlx.mlx_array, rng: []const *u64, cache: *StackCache) !mlx.mlx_array {
        const s = self.s;
        const cfg = self.cfg;
        const d = self.cpDims();
        const cph: c_int = @intCast(cfg.cp_hidden);
        const n_steps = cfg.num_code_groups - 1; // 15
        // Every predictor frame starts a new sequence. Keep only data-independent tensors.
        cache.offset = 0;
        for (cache.layers) |*l| l.reset();

        var sum = try embedIdArr(self.codec_embedding, code_arrs[0], s);
        defer _ = mlx.mlx_array_free(sum);
        {
            const seq = try concat(&.{ talker_hidden_last, sum }, 1, s);
            defer _ = mlx.mlx_array_free(seq);
            const cp_in = try self.projectMtp(seq);
            defer _ = mlx.mlx_array_free(cp_in);
            const hid = try qwenStackCached(cp_in, self.cp_layers, self.cp_norm, d, cache, s);
            defer _ = mlx.mlx_array_free(hid);
            const L: c_int = mlx.getShape(hid)[1];
            const last = try sliceSeq(hid, L - 1, L, cph, s);
            defer _ = mlx.mlx_array_free(last);
            const logits = try self.cp_lm_head[0].forward(last, s);
            defer _ = mlx.mlx_array_free(logits);
            code_arrs[1] = try self.samplePredictor(logits, rng);
            asyncKick(code_arrs[1]);
        }
        var step: u32 = 1;
        while (step < n_steps) : (step += 1) {
            const e = try embedIdArr(self.cp_codec_embedding[step - 1], code_arrs[step], s);
            defer _ = mlx.mlx_array_free(e);
            const next = try addA(sum, e, s);
            _ = mlx.mlx_array_free(sum);
            sum = next;
            const cp_in = try self.projectMtp(e);
            defer _ = mlx.mlx_array_free(cp_in);
            const hid = try qwenStackCached(cp_in, self.cp_layers, self.cp_norm, d, cache, s);
            defer _ = mlx.mlx_array_free(hid);
            const logits = try self.cp_lm_head[step].forward(hid, s); // [1,1,V] — hid is the one new position
            defer _ = mlx.mlx_array_free(logits);
            code_arrs[step + 1] = try self.samplePredictor(logits, rng);
            const stride = TTS_ASYNC_STRIDE;
            if (stride > 0 and (step + 1) % stride == 0) asyncKick(code_arrs[step + 1]);
        }
        const last = try embedIdArr(self.cp_codec_embedding[n_steps - 1], code_arrs[n_steps], s);
        defer _ = mlx.mlx_array_free(last);
        return addA(sum, last, s);
    }

    fn samplePredictor(self: *const TtsModel, logits: mlx.mlx_array, rng: []const *u64) !mlx.mlx_array {
        const cfg = self.cfg;
        if (rng.len == 1) return sampleTokenLazy(logits, cfg.temperature, cfg.top_k, rng[0], self.s);
        var g = ops.Graph.init(self.allocator, self.s);
        defer g.deinit();
        var rows: [max_lanes]mlx.mlx_array = undefined;
        for (rng, 0..) |seed, i| {
            const row = try g.sliceAxis(logits, 0, @intCast(i), @intCast(i + 1));
            rows[i] = try g.adopt(try sampleTokenLazy(row, cfg.temperature, cfg.top_k, seed, self.s));
        }
        return g.escape(try g.concat(rows[0..rng.len], 0));
    }

    const CpChainOut = struct { codes16: mlx.mlx_array, codec_sum: mlx.mlx_array };

    /// The WHOLE 15-step predictor chain + Σ codec embeds, stock ops only —
    /// the body the compiled closure traces ONCE and replays every frame.
    /// `keys` carries one sampling key per step (empty ⇒ greedy argmax).
    /// Borrows `hidden`/`code0`/`keys`; caller frees both outputs.
    fn cpChainBody(self: *const TtsModel, hidden: mlx.mlx_array, code0: mlx.mlx_array, keys: []const mlx.mlx_array) !CpChainOut {
        const s = self.s;
        const cfg = self.cfg;
        var d = self.cpDims();
        d.plain_kernels = true; // custom metal kernels stay OUT of the trace
        const cph: c_int = @intCast(cfg.cp_hidden);
        const n_steps = cfg.num_code_groups - 1; // 15

        var code_arrs: [16]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&code_arrs) |*a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        };
        {
            var c0 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&c0, code0));
            code_arrs[0] = c0;
        }

        var seq_items = std.ArrayList(mlx.mlx_array).empty;
        defer {
            for (seq_items.items) |it| _ = mlx.mlx_array_free(it);
            seq_items.deinit(self.allocator);
        }
        {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&h, hidden));
            try seq_items.append(self.allocator, h);
            try seq_items.append(self.allocator, try embedIdArr(self.codec_embedding, code_arrs[0], s));
        }
        var step: u32 = 0;
        while (step < n_steps) : (step += 1) {
            const seq2048 = try concat(seq_items.items, 1, s);
            defer _ = mlx.mlx_array_free(seq2048);
            const cp_in = try self.projectMtp(seq2048);
            defer _ = mlx.mlx_array_free(cp_in);
            const sh = try qwenStackForward(cp_in, self.cp_layers, self.cp_norm, d, s);
            defer _ = mlx.mlx_array_free(sh);
            const L: c_int = mlx.getShape(sh)[1];
            const last = try sliceSeq(sh, L - 1, L, cph, s);
            defer _ = mlx.mlx_array_free(last);
            const logits = try self.cp_lm_head[step].forward(last, s);
            defer _ = mlx.mlx_array_free(logits);
            code_arrs[step + 1] = if (keys.len > step)
                try sampleTokenWithKeyLazy(logits, cfg.temperature, cfg.top_k, keys[step], s)
            else
                try argmaxLastLazy(logits, s);
            if (step + 1 < n_steps) {
                try seq_items.append(self.allocator, try embedIdArr(self.cp_codec_embedding[step], code_arrs[step + 1], s));
            }
        }
        const codes16 = try concat(&code_arrs, 0, s);
        errdefer _ = mlx.mlx_array_free(codes16);
        const codec_sum = try self.sumCodecEmbedsLazy(&code_arrs);
        return .{ .codes16 = codes16, .codec_sum = codec_sum };
    }

    fn cpChainClosureCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
        const self: *TtsModel = @ptrCast(@alignCast(payload.?));
        const n_in = mlx.mlx_vector_array_size(input);
        if (n_in < 2 or n_in > 17) return -1;
        var arrs: [17]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&arrs) |*a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        };
        for (0..n_in) |i| {
            arrs[i] = mlx.mlx_array_new();
            if (mlx.mlx_vector_array_get(&arrs[i], input, i) != 0) return -1;
        }
        const out = self.cpChainBody(arrs[0], arrs[1], arrs[2..n_in]) catch return -1;
        const out_arr = [_]mlx.mlx_array{ out.codes16, out.codec_sum };
        res.* = mlx.mlx_vector_array_new_data(&out_arr, 2);
        _ = mlx.mlx_array_free(out.codes16);
        _ = mlx.mlx_array_free(out.codec_sum);
        return 0;
    }

    /// The compiled predictor chain, built lazily on first use and rebuilt if
    /// the sampling config changed (temp/top_k are baked into the trace).
    /// Null ⇒ lazy-chain fallback (kill switch, compile failure).
    fn ensureCpChain(self: *TtsModel) ?mlx.mlx_closure {
        if (!cpCompileEnabled()) return null;
        if (self.cp_chain_failed) return null;
        if (self.cp_chain_compiled) |c| {
            if (self.cp_chain_temp == self.cfg.temperature and self.cp_chain_topk == self.cfg.top_k) return c;
            _ = mlx.mlx_closure_free(c);
            self.cp_chain_compiled = null;
        }
        const raw = mlx.mlx_closure_new_func_payload(&cpChainClosureCallback, @ptrCast(self), null);
        var compiled = mlx.mlx_closure{ .ctx = null };
        const rc = mlx.mlx_compile(&compiled, raw, false);
        _ = mlx.mlx_closure_free(raw);
        if (rc != 0 or compiled.ctx == null) {
            self.cp_chain_failed = true;
            log.warn("[tts] predictor-chain compile failed — lazy chain fallback\n", .{});
            return null;
        }
        self.cp_chain_compiled = compiled;
        self.cp_chain_temp = self.cfg.temperature;
        self.cp_chain_topk = self.cfg.top_k;
        log.info("[tts] compiled predictor chain engaged (temp={d:.2} top_k={d})\n", .{ self.cfg.temperature, self.cfg.top_k });
        return compiled;
    }

    /// `sumCodecEmbeds` over lazy id arrays — same takes, same add order.
    fn sumCodecEmbedsLazy(self: *const TtsModel, code_arrs: *const [16]mlx.mlx_array) !mlx.mlx_array {
        const s = self.s;
        var acc = try embedIdArr(self.codec_embedding, code_arrs[0], s);
        var i: u32 = 0;
        while (i < self.cfg.num_code_groups - 1) : (i += 1) {
            const e = try embedIdArr(self.cp_codec_embedding[i], code_arrs[i + 1], s);
            defer _ = mlx.mlx_array_free(e);
            const na = try addA(acc, e, s);
            _ = mlx.mlx_array_free(acc);
            acc = na;
        }
        return acc;
    }

    /// Σ over the 16 codebooks of their codec embeddings → [1,1,t_hidden].
    /// code0 via talker codec_embedding; codes1..15 via cp_codec_embedding[i].
    fn sumCodecEmbeds(self: *const TtsModel, codes: *const [16]u32) !mlx.mlx_array {
        const s = self.s;
        const ids0 = [_]i32{@intCast(codes[0])};
        var acc = try embed(self.codec_embedding, &ids0, self.cfg.t_hidden, s);
        var i: u32 = 0;
        while (i < self.cfg.num_code_groups - 1) : (i += 1) {
            const ids = [_]i32{@intCast(codes[i + 1])};
            const e = try embed(self.cp_codec_embedding[i], &ids, self.cfg.t_hidden, s);
            defer _ = mlx.mlx_array_free(e);
            const na = try addA(acc, e, s);
            _ = mlx.mlx_array_free(acc);
            acc = na;
        }
        return acc;
    }
};

/// Additive causal mask `[L, L]` (bf16): 0 on/below the diagonal, -inf above.
/// Mirrors `nn.MultiHeadAttention.create_additive_causal_mask(L).astype(bf16)`.
fn buildAdditiveCausalMask(L: c_int, s: S) !mlx.mlx_array {
    const n: usize = @intCast(L);
    var gpa = std.heap.c_allocator;
    const buf = try gpa.alloc(f32, n * n);
    defer gpa.free(buf);
    const neg_inf = -std.math.inf(f32);
    for (0..n) |i| {
        for (0..n) |j| {
            buf[i * n + j] = if (j <= i) 0.0 else neg_inf;
        }
    }
    const shape = [_]c_int{ L, L };
    const f32_mask = mlx.mlx_array_new_data(buf.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(f32_mask);
    var bf16_mask = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&bf16_mask, f32_mask, .bfloat16, s));
    return bf16_mask;
}

/// Lazy token sample from `logits` [1,1,V]: temp≤0 → greedy argmax; else
/// temperature + top-k + categorical. Returns an UNEVALUATED `[1]` i32 array
/// (caller frees) so a sampled token can feed the next graph step with no
/// host sync. `rng` is a counter advanced at BUILD time, so the key sequence
/// is identical whether the array is read back now or later. Matches the
/// mlx_audio sampling order.
fn sampleTokenLazy(logits: mlx.mlx_array, temp: f32, top_k: u32, rng: *u64, s: S) !mlx.mlx_array {
    if (temp <= 0) return argmaxLastLazy(logits, s);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rng.*));
    rng.* +%= 1;
    return sampleTokenWithKeyLazy(logits, temp, top_k, key, s);
}

/// The sampling op chain with an EXPLICIT key array — the form the compiled
/// predictor chain traces (keys are closure INPUTS there). `sampleTokenLazy`
/// is this plus key-from-counter, so the two can never drift.
fn sampleTokenWithKeyLazy(logits: mlx.mlx_array, temp: f32, top_k: u32, key: mlx.mlx_array, s: S) !mlx.mlx_array {
    if (temp <= 0) return argmaxLastLazy(logits, s);

    const tinv = mlx.mlx_array_new_float(1.0 / temp);
    defer _ = mlx.mlx_array_free(tinv);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, logits, tinv, s));

    var filtered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(filtered);
    const V: u32 = @intCast(mlx.getShape(logits)[2]);
    if (top_k > 0 and top_k < V) {
        var topk_vals = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(topk_vals);
        try mlx.check(mlx.mlx_topk(&topk_vals, scaled, @intCast(top_k), s));
        var cutoff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cutoff);
        try mlx.check(mlx.mlx_min_axis(&cutoff, topk_vals, -1, true, s));
        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);
        try mlx.check(mlx.mlx_greater_equal(&mask, scaled, cutoff, s));
        const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        try mlx.check(mlx.mlx_where(&filtered, mask, scaled, neg_inf, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&filtered, scaled));
    }

    var sampled = mlx.mlx_array_new(); // [1,1]
    defer _ = mlx.mlx_array_free(sampled);
    try mlx.check(mlx.mlx_random_categorical(&sampled, filtered, 2, key, s));
    var as_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_i);
    try mlx.check(mlx.mlx_astype(&as_i, sampled, .int32, s));
    return reshape(as_i, &[_]c_int{1}, s);
}

/// Lazy argmax over the last axis of a [1,1,V] array → `[1]` i32 (caller frees).
fn argmaxLastLazy(x: mlx.mlx_array, s: S) !mlx.mlx_array {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, x, 2, false, s)); // [1,1]
    var am_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am_i);
    try mlx.check(mlx.mlx_astype(&am_i, am, .int32, s));
    return reshape(am_i, &[_]c_int{1}, s);
}

/// Read a `[1]` i32 token array back to the host (the one sync).
fn readTokenId(arr: mlx.mlx_array) !u32 {
    return (try readIds(arr, 1))[0];
}

/// Evaluate a token array (i32 from argmax) and copy its first `n` ids out.
fn readIds(arr: mlx.mlx_array, comptime n: usize) ![n]u32 {
    try mlx.check(mlx.mlx_array_eval(arr));
    var out: [n]u32 = undefined;
    if (mlx.mlx_array_dtype(arr) == .uint32) {
        const data = mlx.mlx_array_data_uint32(arr) orelse return error.NoData;
        for (&out, 0..) |*c, i| c.* = data[i];
    } else {
        const data = mlx.mlx_array_data_int32(arr) orelse return error.NoData;
        for (&out, 0..) |*c, i| c.* = @intCast(data[i]);
    }
    return out;
}

/// Eager sample: build lazily, read back immediately.
fn sampleToken(logits: mlx.mlx_array, temp: f32, top_k: u32, rng: *u64, s: S) !u32 {
    const lazy = try sampleTokenLazy(logits, temp, top_k, rng, s);
    defer _ = mlx.mlx_array_free(lazy);
    return readTokenId(lazy);
}

// ── Loading ──

pub fn loadModel(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !TtsModel {
    // Config.
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    const cfg = blk: {
        const f = std.Io.Dir.openFileAbsolute(io, cfg_path, .{}) catch break :blk TtsConfig{};
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var rs = f.reader(io, &rb);
        const txt = rs.interface.allocRemaining(allocator, .limited(8 * 1024 * 1024)) catch break :blk TtsConfig{};
        defer allocator.free(txt);
        break :blk try parseConfig(allocator, txt);
    };

    var w = try model_mod.loadWeights(io, allocator, model_dir);
    defer w.deinit();

    var m: TtsModel = undefined;
    m.cfg = cfg;
    m.allocator = allocator;
    m.s = s;
    m.t_eps_arr = mlx.mlx_array_new_float(cfg.t_rms_eps);
    m.cp_eps_arr = mlx.mlx_array_new_float(cfg.cp_rms_eps);
    m.cp_chain_compiled = null;
    m.cp_chain_temp = 0;
    m.cp_chain_topk = 0;
    m.cp_chain_failed = false;

    m.text_embedding = try ownWeight(&w, "talker.model.text_embedding.weight");
    m.codec_embedding = try ownWeight(&w, "talker.model.codec_embedding.weight");
    m.text_proj_fc1 = try TtsLinear.load(&w, allocator, "talker.text_projection.linear_fc1", s);
    m.text_proj_fc2 = try TtsLinear.load(&w, allocator, "talker.text_projection.linear_fc2", s);
    m.talker_norm = try ownWeight(&w, "talker.model.norm.weight");
    m.codec_head = try TtsLinear.load(&w, allocator, "talker.codec_head", s);

    m.talker_layers = try allocator.alloc(QwenLayer, cfg.t_layers);
    for (m.talker_layers, 0..) |*layer, i| {
        layer.* = try loadQwenLayer(&w, allocator, s, "talker.model.layers.{d}.{s}", i);
    }

    // Code predictor.
    m.cp_norm = try ownWeight(&w, "talker.code_predictor.model.norm.weight");
    m.cp_layers = try allocator.alloc(QwenLayer, cfg.cp_layers);
    for (m.cp_layers, 0..) |*layer, i| {
        layer.* = try loadQwenLayer(&w, allocator, s, "talker.code_predictor.model.layers.{d}.{s}", i);
    }
    const n_cp_emb = cfg.num_code_groups - 1;
    m.cp_codec_embedding = try allocator.alloc(mlx.mlx_array, n_cp_emb);
    m.cp_lm_head = try allocator.alloc(TtsLinear, n_cp_emb);
    for (0..n_cp_emb) |i| {
        m.cp_codec_embedding[i] = try ownWfmt(&w, allocator, "talker.code_predictor.model.codec_embedding.{d}.weight", .{i});
        m.cp_lm_head[i] = try loadLinearFmt(&w, allocator, s, "talker.code_predictor.lm_head.{d}", .{i});
    }
    // small_to_mtp_projection present only when talker_hidden != cp_hidden.
    if (cfg.t_hidden != cfg.cp_hidden) {
        m.cp_small_to_mtp = try TtsLinear.load(&w, allocator, "talker.code_predictor.small_to_mtp_projection", s);
    } else {
        m.cp_small_to_mtp = null;
    }

    if (m.canGroup()) {
        for (m.talker_layers) |*layer| {
            inline for (.{ &layer.qkv.?, &layer.o, &layer.gu.?, &layer.down }) |l| try l.batchAxis(s);
        }
        for (m.cp_layers) |*layer| {
            // The two-token prefix uses the separate projections.
            inline for (.{ &layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up, &layer.down, &layer.qkv.?, &layer.gu.? }) |l| {
                try l.batchAxis(s);
            }
        }
        for (m.cp_lm_head) |*head| try head.batchAxis(s);
        try m.cp_small_to_mtp.?.batchAxis(s);
    }

    // Speaker encoder for zero-shot voice cloning — present on `-Base`
    // checkpoints. Absent → cloning unavailable (plain TTS still works).
    if (w.get("speaker_encoder.fc.weight") != null) {
        m.speaker = SpeakerEncoder.load(allocator, &w, s) catch |err| blk: {
            log.warn("[tts] speaker encoder load failed ({s}) — voice cloning disabled\n", .{@errorName(err)});
            break :blk null;
        };
    } else {
        m.speaker = null;
    }

    return m;
}

fn loadQwenLayer(w: *const Weights, allocator: std.mem.Allocator, s: S, comptime prefix: []const u8, idx: usize) !QwenLayer {
    var layer = QwenLayer{
        .input_norm = try ownWfmt(w, allocator, prefix, .{ idx, "input_layernorm.weight" }),
        .post_norm = try ownWfmt(w, allocator, prefix, .{ idx, "post_attention_layernorm.weight" }),
        .q = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "self_attn.q_proj" }),
        .k = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "self_attn.k_proj" }),
        .v = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "self_attn.v_proj" }),
        .o = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "self_attn.o_proj" }),
        .q_norm = try ownWfmt(w, allocator, prefix, .{ idx, "self_attn.q_norm.weight" }),
        .k_norm = try ownWfmt(w, allocator, prefix, .{ idx, "self_attn.k_norm.weight" }),
        .gate = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "mlp.gate_proj" }),
        .up = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "mlp.up_proj" }),
        .down = try loadLinearFmt(w, allocator, s, prefix, .{ idx, "mlp.down_proj" }),
    };
    try layer.fuseRows(s);
    return layer;
}

// ════════════════════════════════════════════════════════════════════════
// Speaker encoder (ECAPA-TDNN) + mel-spectrogram — zero-shot VOICE CLONING.
// Port of mlx_audio's `Qwen3TTSSpeakerEncoder` + `mel_spectrogram`. The
// reference audio → mel [1,T,128] → ECAPA-TDNN → speaker embedding [1, enc_dim].
// The embedding is inserted as one extra position in the talker's codec prefix
// (see `_prepare_generation_inputs` in the reference). Conv weights in the
// mlx-community checkpoint are already MLX layout `[out, k, in]` (unlike the
// codec, which is stored PyTorch-layout) — load directly, no transpose.
// ════════════════════════════════════════════════════════════════════════

const SPK_N_FFT: usize = 1024;
const SPK_HOP: usize = 256;
const SPK_N_MELS: usize = 128;
const SPK_N_FREQS: usize = SPK_N_FFT / 2 + 1; // 513
const SPK_F_MAX: f64 = 12000.0;
const SPK_SR: f64 = 24000.0;
// enc_channels [512,512,512,512,1536]; kernels [5,3,3,3,1]; dilations [1,2,3,4,1].
const SPK_RES2NET_SCALE: usize = 8;

/// Slaney hz→mel.
fn hzToMelSlaney(freq: f64) f64 {
    const f_sp = 200.0 / 3.0;
    const min_log_hz = 1000.0;
    const min_log_mel = min_log_hz / f_sp;
    const logstep = std.math.log(f64, std.math.e, 6.4) / 27.0;
    if (freq >= min_log_hz) return min_log_mel + std.math.log(f64, std.math.e, freq / min_log_hz) / logstep;
    return freq / f_sp;
}
/// Slaney mel→hz.
fn melToHzSlaney(mel: f64) f64 {
    const f_sp = 200.0 / 3.0;
    const min_log_hz = 1000.0;
    const min_log_mel = min_log_hz / f_sp;
    const logstep = std.math.log(f64, std.math.e, 6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * @exp(logstep * (mel - min_log_mel));
    return f_sp * mel;
}

/// Build the slaney mel filterbank `[n_mels, n_freqs]` on the CPU, matching
/// `mlx_audio.dsp.mel_filters(norm="slaney", mel_scale="slaney")`. Returns an
/// owned mlx array (caller frees).
fn buildMelFilterbank(allocator: std.mem.Allocator) !mlx.mlx_array {
    const n_freqs = SPK_N_FREQS;
    const n_mels = SPK_N_MELS;
    // all_freqs = linspace(0, sr/2, n_freqs)
    var all_freqs: [SPK_N_FREQS]f64 = undefined;
    const nyq = SPK_SR / 2.0;
    for (0..n_freqs) |i| all_freqs[i] = nyq * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_freqs - 1));
    // mel points: linspace(hz_to_mel(0), hz_to_mel(f_max), n_mels+2) → mel_to_hz
    const m_min = hzToMelSlaney(0.0);
    const m_max = hzToMelSlaney(SPK_F_MAX);
    var f_pts: [SPK_N_MELS + 2]f64 = undefined;
    for (0..n_mels + 2) |i| {
        const m = m_min + (m_max - m_min) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        f_pts[i] = melToHzSlaney(m);
    }
    // triangular filters [n_mels, n_freqs], slaney area-norm.
    const fb = try allocator.alloc(f32, n_mels * n_freqs);
    defer allocator.free(fb);
    for (0..n_mels) |m| {
        const lo = f_pts[m];
        const ctr = f_pts[m + 1];
        const hi = f_pts[m + 2];
        const enorm = 2.0 / (hi - lo); // slaney norm
        for (0..n_freqs) |f| {
            const fr = all_freqs[f];
            const down = (fr - lo) / (ctr - lo); // up-slope toward center
            const up = (hi - fr) / (hi - ctr); // down-slope after center
            var v = @min(down, up);
            if (v < 0) v = 0;
            fb[m * n_freqs + f] = @floatCast(v * enorm);
        }
    }
    const shape = [_]c_int{ @intCast(n_mels), @intCast(n_freqs) };
    return mlx.mlx_array_new_data(fb.ptr, &shape, 2, .float32);
}

/// Symmetric Hann window `[n]` (periodic=False; denom=n-1). Owned mlx array.
fn buildHann(allocator: std.mem.Allocator, n: usize) !mlx.mlx_array {
    const w = try allocator.alloc(f32, n);
    defer allocator.free(w);
    const denom: f64 = @floatFromInt(n - 1);
    for (0..n) |i| {
        const x = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / denom;
        w[i] = @floatCast(0.5 * (1.0 - @cos(x)));
    }
    const shape = [_]c_int{@intCast(n)};
    return mlx.mlx_array_new_data(w.ptr, &shape, 1, .float32);
}

/// Reflect-pad a 1-D f32 slice by `pad` on each side (mirror, no boundary
/// repeat) — matches the manual reflect pad in `mel_spectrogram`. Caller frees.
fn reflectPadF32(allocator: std.mem.Allocator, x: []const f32, pad: usize) ![]f32 {
    const out = try allocator.alloc(f32, x.len + 2 * pad);
    for (0..pad) |i| out[i] = x[pad - i]; // [x[pad], x[pad-1], ..., x[1]]
    @memcpy(out[pad .. pad + x.len], x);
    for (0..pad) |i| out[pad + x.len + i] = x[x.len - 2 - i]; // [x[T-2], ..., x[T-1-pad]]
    return out;
}

/// mel-spectrogram of `samples` (24 kHz mono) → `[1, frames, 128]` (log-mel).
/// `mel_basis` is `[128, 513]`, `hann` is `[1024]`.
fn melSpectrogram(allocator: std.mem.Allocator, samples: []const f32, mel_basis: mlx.mlx_array, hann: mlx.mlx_array, s: S) !mlx.mlx_array {
    const pad = (SPK_N_FFT - SPK_HOP) / 2; // 384
    const padded = try reflectPadF32(allocator, samples, pad);
    defer allocator.free(padded);
    if (padded.len < SPK_N_FFT) return error.RefAudioTooShort;
    const frames = 1 + (padded.len - SPK_N_FFT) / SPK_HOP;

    // Build the [frames, n_fft] framed matrix on CPU (as_strided equivalent).
    const fbuf = try allocator.alloc(f32, frames * SPK_N_FFT);
    defer allocator.free(fbuf);
    for (0..frames) |i| {
        const base = i * SPK_HOP;
        @memcpy(fbuf[i * SPK_N_FFT .. (i + 1) * SPK_N_FFT], padded[base .. base + SPK_N_FFT]);
    }
    const fshape = [_]c_int{ @intCast(frames), @intCast(SPK_N_FFT) };
    const fr = mlx.mlx_array_new_data(fbuf.ptr, &fshape, 2, .float32);
    defer _ = mlx.mlx_array_free(fr);

    // frames * hann (broadcast over the n_fft axis).
    const wf = try mulA(fr, hann, s);
    defer _ = mlx.mlx_array_free(wf);
    // rfft along axis 1 → [frames, 513] complex.
    var spec = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(spec);
    try mlx.check(mlx.mlx_fft_rfft(&spec, wf, @intCast(SPK_N_FFT), 1, mlx.MLX_FFT_NORM_BACKWARD, s));
    // magnitude = |spec|; spec_mag = sqrt(mag^2 + 1e-9).
    var mag = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mag);
    try mlx.check(mlx.mlx_abs(&mag, spec, s));
    var mag2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mag2);
    try mlx.check(mlx.mlx_square(&mag2, mag, s));
    const eps_a = mlx.mlx_array_new_float(1e-9);
    defer _ = mlx.mlx_array_free(eps_a);
    const mag2e = try addA(mag2, eps_a, s);
    defer _ = mlx.mlx_array_free(mag2e);
    var spec_mag = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(spec_mag);
    try mlx.check(mlx.mlx_sqrt(&spec_mag, mag2e, s));
    // mel = spec_mag @ mel_basis.T  → [frames, 128]
    const basis_t = try transpose(mel_basis, &[_]c_int{ 1, 0 }, s);
    defer _ = mlx.mlx_array_free(basis_t);
    const mel = try matmul(spec_mag, basis_t, s);
    defer _ = mlx.mlx_array_free(mel);
    // log(clip(mel, 1e-5)) = log(maximum(mel, 1e-5))
    const floor_a = mlx.mlx_array_new_float(1e-5);
    defer _ = mlx.mlx_array_free(floor_a);
    var clipped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clipped);
    try mlx.check(mlx.mlx_maximum(&clipped, mel, floor_a, s));
    var logmel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logmel);
    try mlx.check(mlx.mlx_log(&logmel, clipped, s));
    // → [1, frames, 128]
    return reshape(logmel, &[_]c_int{ 1, @intCast(frames), @intCast(SPK_N_MELS) }, s);
}

// ── ECAPA-TDNN building blocks (NCL = [batch, channels, time]) ──

/// Reflect-pad an mlx array along the time axis (axis 1 in NLC) by `pad`,
/// matching `reflect_pad_1d`. Built via a gather (take_axis) over reflected
/// indices so it works on any intermediate activation.
fn reflectPadNLC(allocator: std.mem.Allocator, x_nlc: mlx.mlx_array, pad: usize, s: S) !mlx.mlx_array {
    if (pad == 0) {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&o, x_nlc));
        return o;
    }
    const sh = mlx.getShape(x_nlc); // [B, T, C]
    const t: usize = @intCast(sh[1]);
    const total = t + 2 * pad;
    const idx = try allocator.alloc(i32, total);
    defer allocator.free(idx);
    for (0..pad) |i| idx[i] = @intCast(pad - i); // T,T-1..1 → reflected left
    for (0..t) |i| idx[pad + i] = @intCast(i);
    for (0..pad) |i| idx[pad + t + i] = @intCast(t - 2 - i);
    const ishape = [_]c_int{@intCast(total)};
    const iarr = mlx.mlx_array_new_data(idx.ptr, &ishape, 1, .int32);
    defer _ = mlx.mlx_array_free(iarr);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_take_axis(&out, x_nlc, iarr, 1, s));
    return out;
}

const SpkMap = std.StringHashMap(mlx.mlx_array);

fn spkGet(map: *const SpkMap, key: []const u8) !mlx.mlx_array {
    return map.get(key) orelse {
        log.err("[tts-spk] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingSpkWeight;
    };
}

/// One TDNN conv over an NCL input: NCL→NLC, reflect-pad `(k-1)*d/2`, conv1d,
/// +bias, optional ReLU, NLC→NCL. `prefix` resolves `{prefix}.weight/.bias`.
fn spkTdnnConv(map: *const SpkMap, allocator: std.mem.Allocator, x_ncl: mlx.mlx_array, prefix: []const u8, kernel: usize, dilation: usize, do_relu: bool, s: S) !mlx.mlx_array {
    var wk: [128]u8 = undefined;
    const w = try spkGet(map, try std.fmt.bufPrint(&wk, "{s}.weight", .{prefix}));
    const b = try spkGet(map, try std.fmt.bufPrint(&wk, "{s}.bias", .{prefix}));
    const pad = (kernel - 1) * dilation / 2;
    // NCL → NLC
    const nlc = try transpose(x_ncl, &[_]c_int{ 0, 2, 1 }, s);
    defer _ = mlx.mlx_array_free(nlc);
    const padded = try reflectPadNLC(allocator, nlc, pad, s);
    defer _ = mlx.mlx_array_free(padded);
    var conv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv);
    try mlx.check(mlx.mlx_conv1d(&conv, padded, w, 1, 0, @intCast(dilation), 1, s));
    const biased = try addA(conv, b, s); // bias broadcasts over the channel (last) axis
    defer _ = mlx.mlx_array_free(biased);
    var act = biased;
    var act_owned = false;
    if (do_relu) {
        const zero = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(zero);
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_maximum(&r, biased, zero, s));
        act = r;
        act_owned = true;
    }
    defer if (act_owned) {
        _ = mlx.mlx_array_free(act);
    };
    // NLC → NCL
    return transpose(act, &[_]c_int{ 0, 2, 1 }, s);
}

/// 1×1 conv over NLC (no reflect pad). `x_nlc` is already NLC.
fn spkConv1x1NLC(map: *const SpkMap, x_nlc: mlx.mlx_array, prefix: []const u8, s: S) !mlx.mlx_array {
    var wk: [128]u8 = undefined;
    const w = try spkGet(map, try std.fmt.bufPrint(&wk, "{s}.weight", .{prefix}));
    const b = try spkGet(map, try std.fmt.bufPrint(&wk, "{s}.bias", .{prefix}));
    var conv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv);
    try mlx.check(mlx.mlx_conv1d(&conv, x_nlc, w, 1, 0, 1, 1, s));
    return addA(conv, b, s);
}

/// Res2Net block: split into `scale` chunks, hierarchical TDNN (k3, dilation d).
fn spkRes2Net(map: *const SpkMap, allocator: std.mem.Allocator, x_ncl: mlx.mlx_array, prefix: []const u8, dilation: usize, s: S) !mlx.mlx_array {
    var chunks = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunks);
    try mlx.check(mlx.mlx_split(&chunks, x_ncl, @intCast(SPK_RES2NET_SCALE), 1, s)); // split channels
    var outs = std.ArrayList(mlx.mlx_array).empty;
    defer {
        for (outs.items) |o| _ = mlx.mlx_array_free(o);
        outs.deinit(allocator);
    }
    var prev: ?mlx.mlx_array = null;
    for (0..SPK_RES2NET_SCALE) |i| {
        var chunk = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&chunk, chunks, i));
        defer _ = mlx.mlx_array_free(chunk);
        var part: mlx.mlx_array = undefined;
        if (i == 0) {
            part = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&part, chunk));
        } else {
            var inp = chunk;
            var inp_owned = false;
            if (i >= 2) {
                inp = try addA(chunk, prev.?, s);
                inp_owned = true;
            }
            defer if (inp_owned) {
                _ = mlx.mlx_array_free(inp);
            };
            var bk: [128]u8 = undefined;
            const bp = try std.fmt.bufPrint(&bk, "{s}.blocks.{d}.conv", .{ prefix, i - 1 });
            part = try spkTdnnConv(map, allocator, inp, bp, 3, dilation, true, s);
        }
        try outs.append(allocator, part);
        prev = part;
    }
    const vec = mlx.mlx_vector_array_new_data(outs.items.ptr, outs.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s)); // concat channels
    return cat;
}

/// Squeeze-Excitation: global avg-pool → conv1(relu) → conv2(sigmoid) → scale.
fn spkSE(map: *const SpkMap, x_ncl: mlx.mlx_array, prefix: []const u8, s: S) !mlx.mlx_array {
    // mean over time (axis 2) → [B, C, 1]
    var xmean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xmean);
    try mlx.check(mlx.mlx_mean_axis(&xmean, x_ncl, 2, true, s));
    // → NLC [B, 1, C]
    const se_nlc = try transpose(xmean, &[_]c_int{ 0, 2, 1 }, s);
    defer _ = mlx.mlx_array_free(se_nlc);
    var c1k: [128]u8 = undefined;
    const c1 = try spkConv1x1NLC(map, se_nlc, try std.fmt.bufPrint(&c1k, "{s}.conv1", .{prefix}), s);
    defer _ = mlx.mlx_array_free(c1);
    const zero = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(zero);
    var c1r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c1r);
    try mlx.check(mlx.mlx_maximum(&c1r, c1, zero, s));
    var c2k: [128]u8 = undefined;
    const c2 = try spkConv1x1NLC(map, c1r, try std.fmt.bufPrint(&c2k, "{s}.conv2", .{prefix}), s);
    defer _ = mlx.mlx_array_free(c2);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, c2, s));
    // back to NCL [B, C, 1]
    const se_ncl = try transpose(sig, &[_]c_int{ 0, 2, 1 }, s);
    defer _ = mlx.mlx_array_free(se_ncl);
    return mulA(x_ncl, se_ncl, s); // broadcast over time
}

/// SE-Res2Net block: tdnn1 → res2net → tdnn2 → se + residual.
fn spkSeRes2Net(map: *const SpkMap, allocator: std.mem.Allocator, x_ncl: mlx.mlx_array, prefix: []const u8, dilation: usize, s: S) !mlx.mlx_array {
    var k: [128]u8 = undefined;
    const a1 = try spkTdnnConv(map, allocator, x_ncl, try std.fmt.bufPrint(&k, "{s}.tdnn1.conv", .{prefix}), 1, 1, true, s);
    defer _ = mlx.mlx_array_free(a1);
    var rk: [128]u8 = undefined;
    const a2 = try spkRes2Net(map, allocator, a1, try std.fmt.bufPrint(&rk, "{s}.res2net_block", .{prefix}), dilation, s);
    defer _ = mlx.mlx_array_free(a2);
    const a3 = try spkTdnnConv(map, allocator, a2, try std.fmt.bufPrint(&k, "{s}.tdnn2.conv", .{prefix}), 1, 1, true, s);
    defer _ = mlx.mlx_array_free(a3);
    var sk: [128]u8 = undefined;
    const a4 = try spkSE(map, a3, try std.fmt.bufPrint(&sk, "{s}.se_block", .{prefix}), s);
    defer _ = mlx.mlx_array_free(a4);
    return addA(a4, x_ncl, s); // residual
}

/// Attentive statistics pooling → [B, 2C, 1].
fn spkASP(map: *const SpkMap, allocator: std.mem.Allocator, x_ncl: mlx.mlx_array, s: S) !mlx.mlx_array {
    const eps = mlx.mlx_array_new_float(1e-12);
    defer _ = mlx.mlx_array_free(eps);
    // mean/std over time (axis 2)
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, x_ncl, 2, true, s));
    const dev = try subA(x_ncl, mean, s);
    defer _ = mlx.mlx_array_free(dev);
    var dev2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dev2);
    try mlx.check(mlx.mlx_square(&dev2, dev, s));
    var varr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(varr);
    try mlx.check(mlx.mlx_mean_axis(&varr, dev2, 2, true, s));
    const vare = try addA(varr, eps, s);
    defer _ = mlx.mlx_array_free(vare);
    var std_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(std_a);
    try mlx.check(mlx.mlx_sqrt(&std_a, vare, s));
    // broadcast mean/std to time length, concat [x, mean, std] along channels.
    const sh = mlx.getShape(x_ncl); // [B, C, T]
    const tlen = sh[2];
    const mean_b = try broadcastTime(mean, tlen, s);
    defer _ = mlx.mlx_array_free(mean_b);
    const std_b = try broadcastTime(std_a, tlen, s);
    defer _ = mlx.mlx_array_free(std_b);
    var triple = [_]mlx.mlx_array{ x_ncl, mean_b, std_b };
    const tvec = mlx.mlx_vector_array_new_data(&triple, 3);
    defer _ = mlx.mlx_vector_array_free(tvec);
    var att = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(att);
    try mlx.check(mlx.mlx_concatenate_axis(&att, tvec, 1, s)); // [B, 3C, T]
    // tdnn(3C→128, k1) [TimeDelayNetBlock → conv + ReLU] → tanh → conv(128→C, k1) → softmax(time)
    const a_tdnn = try spkTdnnConv(map, allocator, att, "asp.tdnn.conv", 1, 1, true, s);
    defer _ = mlx.mlx_array_free(a_tdnn);
    var a_tanh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_tanh);
    try mlx.check(mlx.mlx_tanh(&a_tanh, a_tdnn, s));
    // conv expects NLC
    const a_nlc = try transpose(a_tanh, &[_]c_int{ 0, 2, 1 }, s);
    defer _ = mlx.mlx_array_free(a_nlc);
    const a_conv = try spkConv1x1NLC(map, a_nlc, "asp.conv", s);
    defer _ = mlx.mlx_array_free(a_conv);
    const a_back = try transpose(a_conv, &[_]c_int{ 0, 2, 1 }, s); // [B, C, T]
    defer _ = mlx.mlx_array_free(a_back);
    var attw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attw);
    try mlx.check(mlx.mlx_softmax_axis(&attw, a_back, 2, true, s)); // softmax over time
    // weighted mean = Σ attw*x ; weighted var = Σ attw*(x-mean)^2
    const wx = try mulA(attw, x_ncl, s);
    defer _ = mlx.mlx_array_free(wx);
    var wmean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wmean);
    try mlx.check(mlx.mlx_sum_axis(&wmean, wx, 2, true, s));
    const dev_w = try subA(x_ncl, wmean, s);
    defer _ = mlx.mlx_array_free(dev_w);
    var dev_w2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dev_w2);
    try mlx.check(mlx.mlx_square(&dev_w2, dev_w, s));
    const wv = try mulA(attw, dev_w2, s);
    defer _ = mlx.mlx_array_free(wv);
    var wvar = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wvar);
    try mlx.check(mlx.mlx_sum_axis(&wvar, wv, 2, true, s));
    // std = sqrt(clip(var, eps, inf))
    var wvar_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wvar_c);
    try mlx.check(mlx.mlx_maximum(&wvar_c, wvar, eps, s));
    var wstd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wstd);
    try mlx.check(mlx.mlx_sqrt(&wstd, wvar_c, s));
    var pair = [_]mlx.mlx_array{ wmean, wstd };
    const pvec = mlx.mlx_vector_array_new_data(&pair, 2);
    defer _ = mlx.mlx_vector_array_free(pvec);
    var pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&pooled, pvec, 1, s)); // [B, 2C, 1]
    return pooled;
}

/// Broadcast `[B, C, 1]` to `[B, C, T]`.
fn broadcastTime(x: mlx.mlx_array, t: c_int, s: S) !mlx.mlx_array {
    const sh = mlx.getShape(x); // [B, C, 1]
    const target = [_]c_int{ sh[0], sh[1], t };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_broadcast_to(&out, x, &target, 3, s));
    return out;
}

pub const SpeakerEncoder = struct {
    allocator: std.mem.Allocator,
    s: S,
    map: SpkMap,
    mel_basis: mlx.mlx_array,
    hann: mlx.mlx_array,
    /// Output embedding dim = the talker hidden size (1024 on 0.6B, 2048 on
    /// 1.7B) so the embedding inserts cleanly into the codec stream. Read from
    /// the `fc` weight at load rather than hardcoded.
    enc_dim: usize,
    /// Full ECAPA forwards run (observability + the cache tests' proof that a
    /// hit never re-runs the encoder).
    embed_calls: u64 = 0,
    // dilations for the 3 SE-Res2Net blocks (enc_dilations[1..3]).
    const se_dilations = [_]usize{ 2, 3, 4 };

    /// Load `speaker_encoder.*` weights (already MLX conv layout — no
    /// transpose) into an owned map + precompute the mel filterbank + window.
    pub fn load(allocator: std.mem.Allocator, w: *const Weights, s: S) !SpeakerEncoder {
        var map = SpkMap.init(allocator);
        errdefer freeSpkMap(&map);
        const prefix = "speaker_encoder.";
        var it = w.map.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            const stripped = key[prefix.len..];
            var owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&owned, entry.value_ptr.*));
            const dup = try allocator.dupe(u8, stripped);
            try map.put(dup, owned);
        }
        const fcw = map.get("fc.weight") orelse return error.MissingSpkWeight;
        const enc_dim: usize = @intCast(mlx.getShape(fcw)[0]);
        const mel_basis = try buildMelFilterbank(allocator);
        errdefer _ = mlx.mlx_array_free(mel_basis);
        const hann = try buildHann(allocator, SPK_N_FFT);
        log.info("[tts] speaker encoder (ECAPA-TDNN) loaded ({d} tensors, enc_dim={d}) — voice cloning ready\n", .{ map.count(), enc_dim });
        return .{ .allocator = allocator, .s = s, .map = map, .mel_basis = mel_basis, .hann = hann, .enc_dim = enc_dim };
    }

    pub fn deinit(self: *SpeakerEncoder) void {
        freeSpkMap(&self.map);
        _ = mlx.mlx_array_free(self.mel_basis);
        _ = mlx.mlx_array_free(self.hann);
    }

    /// Reference audio (24 kHz mono f32) → speaker embedding `[1, enc_dim]`.
    pub fn embed(self: *SpeakerEncoder, samples: []const f32) !mlx.mlx_array {
        self.embed_calls += 1;
        const s = self.s;
        const map = &self.map;
        const a = self.allocator;
        const mel = try melSpectrogram(a, samples, self.mel_basis, self.hann, s); // [1, T, 128]
        defer _ = mlx.mlx_array_free(mel);
        // NLT? mel is [1, T, mel] → transpose to NCL [1, mel, T].
        var x = try transpose(mel, &[_]c_int{ 0, 2, 1 }, s);
        // Block 0: initial TDNN(128→512, k5, d1).
        {
            const b0 = try spkTdnnConv(map, a, x, "blocks.0.conv", 5, 1, true, s);
            _ = mlx.mlx_array_free(x);
            x = b0;
        }
        // Blocks 1..3: SE-Res2Net; collect their outputs for MFA.
        var mfa_inputs = std.ArrayList(mlx.mlx_array).empty;
        defer {
            for (mfa_inputs.items) |o| _ = mlx.mlx_array_free(o);
            mfa_inputs.deinit(a);
        }
        for (0..3) |i| {
            var pk: [64]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&pk, "blocks.{d}", .{i + 1});
            const out = try spkSeRes2Net(map, a, x, prefix, se_dilations[i], s);
            _ = mlx.mlx_array_free(x);
            x = out;
            var keep = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&keep, x));
            try mfa_inputs.append(a, keep);
        }
        _ = mlx.mlx_array_free(x);
        // MFA: concat the 3 SE-Res2Net outputs (3×512=1536) → TDNN(1536→1536, k1).
        const mvec = mlx.mlx_vector_array_new_data(mfa_inputs.items.ptr, mfa_inputs.items.len);
        defer _ = mlx.mlx_vector_array_free(mvec);
        var mcat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&mcat, mvec, 1, s));
        const mfa = try spkTdnnConv(map, a, mcat, "mfa.conv", 1, 1, true, s);
        _ = mlx.mlx_array_free(mcat);
        defer _ = mlx.mlx_array_free(mfa);
        // ASP → [1, 3072, 1].
        const pooled = try spkASP(map, a, mfa, s);
        defer _ = mlx.mlx_array_free(pooled);
        // fc: conv(3072→1024, k1) over NLC → [1, 1, 1024] → [1, 1024].
        const pooled_nlc = try transpose(pooled, &[_]c_int{ 0, 2, 1 }, s);
        defer _ = mlx.mlx_array_free(pooled_nlc);
        const fc = try spkConv1x1NLC(map, pooled_nlc, "fc", s); // [1, 1, enc_dim]
        defer _ = mlx.mlx_array_free(fc);
        return reshape(fc, &[_]c_int{ 1, @intCast(self.enc_dim) }, s);
    }
};

fn freeSpkMap(map: *SpkMap) void {
    var it = map.iterator();
    while (it.next()) |entry| {
        map.allocator.free(entry.key_ptr.*);
        _ = mlx.mlx_array_free(entry.value_ptr.*);
    }
    map.deinit();
}

// ── Speaker-embedding cache (voice-clone path) ──
// The embedding is a pure function of the clip samples (same clip ⇒ same
// embedding ⇒ bit-identical wav), and voice mode re-sends the SAME clip once
// per sentence — so the ECAPA forward (~10 ms/sentence warm on the 1.7B-8bit)
// re-ran for nothing. Content-keyed (Wyhash over the sample bytes): a
// re-recorded clip is a different key, so invalidation is free. Entries are
// materialized+evaled copies OWNED by the cache; `get` returns a +1-ref handle
// the caller frees like any freshly-embedded array, so `synthesize`'s existing
// defer stays correct on hit, miss, and cache-off paths alike. Touched only on
// the inference thread (synthesize runs via the gen queue) — no locking.
// A transcript clone also reads the clip's codes (`encoder.encode`), a pure function of the samples too: they join
// the clip's entry, whatever transcript comes with it.
const SpkEmbCache = struct {
    const CAP = 8;
    const Entry = struct { hash: u64, emb: mlx.mlx_array, codes: ?mlx.mlx_array = null, last_use: u64 };
    entries: [CAP]?Entry = @splat(null),
    tick: u64 = 0,

    /// +1-ref handle (caller frees) or null. Bumps recency on hit.
    fn get(self: *SpkEmbCache, hash: u64) ?mlx.mlx_array {
        for (&self.entries) |*slot| {
            if (slot.*) |*e| {
                if (e.hash != hash) continue;
                self.tick += 1;
                e.last_use = self.tick;
                var out = mlx.mlx_array_new();
                mlx.check(mlx.mlx_array_set(&out, e.emb)) catch {
                    _ = mlx.mlx_array_free(out);
                    return null;
                };
                return out;
            }
        }
        return null;
    }

    /// Takes ownership of `emb`. Duplicate key keeps the existing entry and
    /// frees the incoming array (same content by construction). When full,
    /// evicts the least-recently-used entry.
    fn put(self: *SpkEmbCache, hash: u64, emb: mlx.mlx_array) void {
        self.tick += 1;
        for (&self.entries) |*slot| {
            if (slot.*) |*e| {
                if (e.hash == hash) {
                    _ = mlx.mlx_array_free(emb);
                    e.last_use = self.tick;
                    return;
                }
            }
        }
        var victim: usize = 0;
        var victim_lu: u64 = std.math.maxInt(u64);
        for (self.entries, 0..) |slot, i| {
            const e = slot orelse {
                victim = i;
                victim_lu = 0;
                break;
            };
            if (e.last_use < victim_lu) {
                victim = i;
                victim_lu = e.last_use;
            }
        }
        if (self.entries[victim]) |e| free(e);
        self.entries[victim] = .{ .hash = hash, .emb = emb, .last_use = self.tick };
    }

    /// The codes slot of a cached clip; borrowed, until the clip is evicted.
    fn codesOf(self: *SpkEmbCache, hash: u64) ?*?mlx.mlx_array {
        for (&self.entries) |*slot| if (slot.*) |*e| if (e.hash == hash) return &e.codes;
        return null;
    }

    fn free(e: Entry) void {
        _ = mlx.mlx_array_free(e.emb);
        if (e.codes) |c| _ = mlx.mlx_array_free(c);
    }

    fn deinit(self: *SpkEmbCache) void {
        for (&self.entries) |*slot| {
            if (slot.*) |e| free(e);
            slot.* = null;
        }
    }
};

/// The clip-cache key of `ref`.
fn clipHash(ref: []const f32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ref));
}

/// The cached clone path: hash the clip samples, serve a prior embedding on a
/// hit, otherwise embed + materialize + eval + insert. Always returns an OWNED
/// handle the caller frees (on hit that is a +1 ref of the cache's array,
/// never the cache's own handle).
fn resolveSpeakerEmbedding(enc: *SpeakerEncoder, cache: *SpkEmbCache, ref: []const f32) !mlx.mlx_array {
    const io_t = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io_t, .boot);
    const hash = clipHash(ref);
    if (cache.get(hash)) |hit| {
        const ns: u64 = @intCast(t0.untilNow(io_t, .boot).nanoseconds);
        log.info("[tts] speaker embedding: cache hit ({d:.2} ms)\n", .{@as(f64, @floatFromInt(ns)) / 1e6});
        return hit;
    }
    const raw = try enc.embed(ref);
    defer _ = mlx.mlx_array_free(raw);
    // Cache a materialized owned buffer, never a view of per-request tensors
    // (the slice-born-view class), and eval it so the cached array holds its
    // result — not the whole lazy ECAPA graph — and hits truly skip compute.
    const owned = try array_mod.materializedOwnedCopy(enc.s, raw);
    errdefer _ = mlx.mlx_array_free(owned);
    try mlx.check(mlx.mlx_array_eval(owned));
    cache.put(hash, owned); // ownership → cache
    const ns: u64 = @intCast(t0.untilNow(io_t, .boot).nanoseconds);
    log.info("[tts] speaker embedding: computed in {d:.1} ms (cached for reuse)\n", .{@as(f64, @floatFromInt(ns)) / 1e6});
    return cache.get(hash) orelse error.SpkCacheMiss;
}

// ════════════════════════════════════════════════════════════════════════
// Synthesizer: text → 24 kHz waveform. Bundles the talker model, codec
// decoder, and BPE tokenizer for a one-call native TTS API (no Python).
// ════════════════════════════════════════════════════════════════════════

pub const Synthesizer = struct {
    model: TtsModel,
    codec: CodecDecoder,
    tokenizer: tokenizer_mod.Tokenizer,
    allocator: std.mem.Allocator,
    /// Voice-clone speaker embeddings, keyed by clip content. Lives on the
    /// loaded model (not a global) so unload frees the arrays with it.
    spk_cache: SpkEmbCache = .{},
    /// Where `clipCodes` finds the speech tokenizer's encoder; owned.
    model_dir: []const u8,

    pub fn load(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !Synthesizer {
        var model = try loadModel(io, allocator, s, model_dir);
        errdefer model.deinit();
        var codec = try loadCodecDecoder(io, allocator, s, model_dir);
        errdefer codec.deinit();
        const dir = try allocator.dupe(u8, model_dir);
        errdefer allocator.free(dir);
        const tok = try tokenizer_mod.loadTokenizerAny(io, allocator, model_dir);
        return .{ .model = model, .codec = codec, .tokenizer = tok, .allocator = allocator, .model_dir = dir };
    }

    pub fn deinit(self: *Synthesizer) void {
        self.spk_cache.deinit();
        self.allocator.free(self.model_dir);
        self.model.deinit();
        self.codec.deinit();
        self.tokenizer.deinit();
    }

    /// Build the talker input ids for `text` by wrapping the BPE-encoded plain
    /// text in the Qwen3-TTS chat template:
    ///   <|im_start|>assistant\n {text} <|im_end|>\n<|im_start|>assistant\n
    /// Constructed from fixed special-token ids + BPE body, so it works even
    /// when the checkpoint ships no `tokenizer.json` (added-tokens map).
    pub fn buildInputIds(self: *const Synthesizer, text: []const u8) ![]i32 {
        const body = try self.tokenizer.encode(self.allocator, text);
        defer self.allocator.free(body);
        const cfg = self.model.cfg;
        const pre = [_]i32{ cfg.im_start, cfg.assistant_tok, cfg.newline_tok };
        const post = [_]i32{ cfg.im_end, cfg.newline_tok, cfg.im_start, cfg.assistant_tok, cfg.newline_tok };
        var ids = try self.allocator.alloc(i32, pre.len + body.len + post.len);
        @memcpy(ids[0..pre.len], &pre);
        for (body, 0..) |b, i| ids[pre.len + i] = @intCast(b);
        @memcpy(ids[pre.len + body.len ..], &post);
        return ids;
    }

    /// The reference's instruct turn, `<|im_start|>user\n{instruct}<|im_end|>\n`, as ids (owned).
    pub fn buildInstructIds(self: *const Synthesizer, instruct: []const u8) ![]i32 {
        const turn = try std.fmt.allocPrint(self.allocator, "user\n{s}", .{instruct});
        defer self.allocator.free(turn);
        const body = try self.tokenizer.encode(self.allocator, turn);
        defer self.allocator.free(body);
        const cfg = self.model.cfg;
        var ids = try self.allocator.alloc(i32, body.len + 3);
        ids[0] = cfg.im_start;
        for (body, 1..) |b, i| ids[i] = @intCast(b);
        ids[body.len + 1 ..][0..2].* = .{ cfg.im_end, cfg.newline_tok };
        return ids;
    }

    /// True when this checkpoint can do zero-shot voice cloning (ships a
    /// speaker encoder). The `-Base` models do; others fall back to plain TTS.
    pub fn supportsCloning(self: *const Synthesizer) bool {
        return self.model.speaker != null;
    }

    /// Pre-warm the clone cache for `ref` WITHOUT synthesizing
    /// (docs/qwentts-cache.md "pre-warm" — the only lever for the FIRST
    /// sentence: the app fires this when voice mode starts / a clone-voiced
    /// agent is selected, so sentence 1 skips the cold ECAPA forward).
    /// `transcribed`: warm the clip's codes too, for requests that send its transcript.
    /// Returns true when all of it was already cached. Errors when the checkpoint cannot
    /// clone (the caller turns that into a named 400, never a silent no-op).
    pub fn warmSpeaker(self: *Synthesizer, ref: []const f32, transcribed: bool) !bool {
        const sp = if (self.model.speaker) |*s_| s_ else return error.NoSpeakerEncoder;
        const cached = if (self.spk_cache.codesOf(clipHash(ref))) |codes| !transcribed or codes.* != null else false;
        const emb = try resolveSpeakerEmbedding(sp, &self.spk_cache, ref);
        _ = mlx.mlx_array_free(emb);
        if (transcribed) _ = try self.clipCodes(ref);
        return cached;
    }

    /// The codes `[T, 16]` of a clip whose embedding is already in the cache; the cache keeps them.
    fn clipCodes(self: *Synthesizer, ref: []const f32) !mlx.mlx_array {
        const slot = self.spk_cache.codesOf(clipHash(ref)) orelse return error.SpkCacheMiss;
        if (slot.*) |codes| {
            log.info("[tts] reference codes: cache hit\n", .{});
            return codes;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        const codes = try encoder.encode(io, self.allocator, self.model.s, self.model_dir, ref);
        slot.* = codes;
        const ns: u64 = @intCast(t0.untilNow(io, .boot).nanoseconds);
        log.info("[tts] reference codes: {d} frames encoded in {d:.1} ms (cached for reuse)\n", .{ mlx.getShape(codes)[0], @as(f64, @floatFromInt(ns)) / 1e6 });
        return codes;
    }

    /// What a request asks of the voice; the plugin has checked each field against the checkpoint's kind.
    pub const Request = struct {
        /// 24 kHz mono samples to clone (a checkpoint with a speaker encoder).
        ref_audio: ?[]const f32 = null,
        /// What `ref_audio` says: the talker then continues the clip, delivery and all, not just its voice.
        ref_text: ?[]const u8 = null,
        /// A built-in voice (CustomVoice).
        speaker: ?*const TtsConfig.Speaker = null,
        /// A voice description (VoiceDesign) or a style (1.7B CustomVoice).
        instruct: ?[]const u8 = null,
        /// A `TtsConfig.languageId`; null = auto.
        language: ?i32 = null,
        seed: u64 = 0,
    };

    const Prepared = struct {
        ids: []const i32,
        cond: TtsModel.Cond,

        fn deinit(p: Prepared, a: std.mem.Allocator) void {
            a.free(p.ids);
            if (p.cond.instruct_ids) |i| a.free(i);
            if (p.cond.speaker_embed) |e| _ = mlx.mlx_array_free(e);
            if (p.cond.clip) |c| a.free(c.text_ids);
        }
    };

    /// Clip codes are borrowed from the speaker cache until the next
    /// request. A concurrent lane takes its own handle before then.
    fn prepare(self: *Synthesizer, text: []const u8, progress: ?sse.Progress, req: Request) !Prepared {
        const ids = try self.buildInputIds(text);
        errdefer self.allocator.free(ids);
        const instruct_ids: ?[]i32 = if (req.instruct) |i| try self.buildInstructIds(i) else null;
        errdefer if (instruct_ids) |i| self.allocator.free(i);
        var spk_emb: ?mlx.mlx_array = null;
        errdefer {
            if (spk_emb) |e| _ = mlx.mlx_array_free(e);
        }
        if (req.ref_audio) |ref| {
            if (self.model.speaker) |*sp| {
                if (progress) |p| p.emit("Encoding reference voice", 0, 0);
                spk_emb = try resolveSpeakerEmbedding(sp, &self.spk_cache, ref);
            }
        }
        var clip: ?TtsModel.Clip = null;
        if (req.ref_text) |said| {
            const codes = try self.clipCodes(req.ref_audio orelse return error.NoReferenceClip);
            clip = .{ .codes = codes, .text_ids = @ptrCast(try self.tokenizer.encode(self.allocator, said)) };
        }
        return .{ .ids = ids, .cond = .{
            .speaker_embed = spk_emb,
            .speaker_id = if (req.speaker) |sp| sp.id else null,
            .language = self.model.cfg.spokenLanguage(req.speaker, req.language),
            .instruct_ids = instruct_ids,
            .clip = clip,
            .seed = req.seed,
        } };
    }

    pub fn startVoice(self: *Synthesizer, text: []const u8, progress: sse.Progress, req: Request) !TtsModel.VoiceLane {
        const p = try self.prepare(text, progress, req);
        defer p.deinit(self.allocator);
        return TtsModel.VoiceLane.init(&self.model, p.ids, p.cond);
    }

    fn decodeVoice(self: *Synthesizer, codes: []const [16]u32, clip: ?mlx.mlx_array) ![]f32 {
        if (codes.len == 0) return self.allocator.alloc(f32, 0);
        const heard: []const [16]u32 = if (clip) |c| @ptrCast(mlx.mlx_array_data_uint32(c).?[0..mlx.mlx_array_size(c)]) else &.{};
        return self.codec.decodeAfter(heard, codes);
    }

    pub fn finishVoice(self: *Synthesizer, l: *const TtsModel.VoiceLane) ![]u8 {
        const samples = try self.decodeVoice(l.frames.items, l.clip);
        defer self.allocator.free(samples);
        return wav_mod.encodePcm16Mono(self.allocator, samples, self.model.cfg.sample_rate);
    }

    /// text → waveform samples (f32, owned). `max_frames` caps generation.
    pub fn synthesize(self: *Synthesizer, text: []const u8, max_frames: u32, progress: ?sse.Progress, req: Request) ![]f32 {
        const p = try self.prepare(text, progress, req);
        defer p.deinit(self.allocator);
        const io_t = std.Io.Threaded.global_single_threaded.io();
        const t1 = std.Io.Timestamp.now(io_t, .boot);
        const codes = try self.model.generateCodes(p.ids, max_frames, progress, p.cond);
        const gen_ns: u64 = @intCast(t1.untilNow(io_t, .boot).nanoseconds);
        defer self.allocator.free(codes);
        if (codes.len == 0) return self.allocator.alloc(f32, 0);
        if (progress) |sink| sink.emit("Decoding audio", 0, 0);
        const t2 = std.Io.Timestamp.now(io_t, .boot);
        const wav = try self.decodeVoice(codes, if (p.cond.clip) |c| c.codes else null);
        const dec_ns: u64 = @intCast(t2.untilNow(io_t, .boot).nanoseconds);
        log.info("[tts] generate {d:.1} ms ({d} frames), codec decode {d:.1} ms\n", .{ @as(f64, @floatFromInt(gen_ns)) / 1e6, codes.len, @as(f64, @floatFromInt(dec_ns)) / 1e6 });
        return wav;
    }

    /// text → 16-bit PCM mono WAV bytes (owned).
    pub fn synthesizeWav(self: *Synthesizer, text: []const u8, max_frames: u32, progress: ?sse.Progress, req: Request) ![]u8 {
        const samples = try self.synthesize(text, max_frames, progress, req);
        defer self.allocator.free(samples);
        return wav_mod.encodePcm16Mono(self.allocator, samples, self.model.cfg.sample_rate);
    }
};

// ════════════════════════════════════════════════════════════════════════
// Codec decoder (speech_tokenizer): codes [B,16,T] → 24 kHz waveform.
// Ported from Qwen3TTSSpeechTokenizerDecoder. NLC ([B, time, channels])
// throughout. All conv weights are transposed (0,2,1) at load to MLX layout.
// ════════════════════════════════════════════════════════════════════════

/// Fixed codec decoder geometry (speech_tokenizer/config.json decoder_config).
pub const CodecConfig = struct {
    codebook_dim: u32 = 512,
    latent_dim: u32 = 1024,
    decoder_dim: u32 = 1536,
    hidden: u32 = 512, // pre_transformer hidden
    layers: u32 = 8,
    heads: u32 = 16,
    kv: u32 = 16, // no GQA in the decoder transformer
    head_dim: u32 = 64,
    inter: u32 = 1024,
    rms_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    codebook_size: u32 = 2048,
    num_quant: u32 = 16,
    num_sem: u32 = 1,
    rvq_codebook_dim: u32 = 256, // codebook_dim // 2
    layer_scale: f32 = 0.01,
    upsample_rates: [4]u32 = .{ 8, 5, 4, 3 },
    upsampling_ratios: [2]u32 = .{ 2, 2 },
};

/// `speech_tokenizer/config.json`'s `decoder_config`; an omitted field keeps the published geometry.
pub fn parseCodecConfig(allocator: std.mem.Allocator, json_text: []const u8) !CodecConfig {
    var cfg = CodecConfig{};
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_text, .{}) catch return error.BadCodecConfig;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadCodecConfig;
    const dv = parsed.value.object.get("decoder_config") orelse return cfg;
    if (dv != .object) return error.BadCodecConfig;
    const o = dv.object;
    setU32(&cfg.codebook_dim, o, "codebook_dim");
    setU32(&cfg.latent_dim, o, "latent_dim");
    setU32(&cfg.decoder_dim, o, "decoder_dim");
    setU32(&cfg.hidden, o, "hidden_size");
    setU32(&cfg.layers, o, "num_hidden_layers");
    setU32(&cfg.heads, o, "num_attention_heads");
    setU32(&cfg.kv, o, "num_key_value_heads");
    setU32(&cfg.head_dim, o, "head_dim");
    setU32(&cfg.inter, o, "intermediate_size");
    setF32(&cfg.rms_eps, o, "rms_norm_eps");
    setF32(&cfg.rope_theta, o, "rope_theta");
    setU32(&cfg.num_quant, o, "num_quantizers");
    setU32(&cfg.num_sem, o, "num_semantic_quantizers");
    cfg.rvq_codebook_dim = cfg.codebook_dim / 2;
    if (o.get("upsample_rates")) |v| {
        if (v != .array or v.array.items.len != cfg.upsample_rates.len) return error.BadCodecConfig;
        for (v.array.items, &cfg.upsample_rates) |it, *dst| {
            if (it != .integer or it.integer < 1 or it.integer > 64) return error.BadCodecConfig;
            dst.* = @intCast(it.integer);
        }
    }
    if (cfg.num_quant != 16 or cfg.num_sem != 1 or cfg.decoder_dim >> 4 == 0 or cfg.heads == 0 or cfg.kv == 0) return error.BadCodecConfig;
    return cfg;
}

/// Exact GELU (`nn.gelu`): sdk's `geluErf`.
fn gelu(x: mlx.mlx_array, s: S) !mlx.mlx_array {
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    return g.escape(try gelu_block.geluErf(&g, x));
}

/// SnakeBeta with log-stored alpha/beta, channels last: sdk's `snakeBetaLog`.
fn snakeBeta(x: mlx.mlx_array, alpha: mlx.mlx_array, beta: mlx.mlx_array, s: S) !mlx.mlx_array {
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    return g.escape(try snake_block.snakeBetaLog(&g, x, alpha, beta));
}

/// `snakeBeta(x + bias)`: the fused kernel on a GPU stream, the graph chain elsewhere.
fn snakeBias(x: mlx.mlx_array, bias: ?mlx.mlx_array, alpha: mlx.mlx_array, beta: mlx.mlx_array, s: S) !mlx.mlx_array {
    if (try oobleck.snakeBetaLog(x, alpha, beta, bias, s)) |y| return y;
    const xb = if (bias) |b| try addA(x, b, s) else x;
    defer if (bias != null) {
        _ = mlx.mlx_array_free(xb);
    };
    return try castLike(try snakeBeta(xb, alpha, beta, s), x, s);
}

const SnakeRes = struct { sum: mlx.mlx_array, y: mlx.mlx_array };

/// `sum = res + (x + bias)` and `y = snakeBeta(sum)`: one kernel on a GPU stream.
fn snakeResidual(res: mlx.mlx_array, x: mlx.mlx_array, bias: mlx.mlx_array, alpha: mlx.mlx_array, beta: mlx.mlx_array, s: S) !SnakeRes {
    if (try oobleck.snakeResBetaLog(res, x, bias, alpha, beta, s)) |r| return .{ .sum = r.sum, .y = r.y };
    const xb = try addA(x, bias, s);
    defer _ = mlx.mlx_array_free(xb);
    const sum = try addA(res, xb, s);
    errdefer _ = mlx.mlx_array_free(sum);
    return .{ .sum = sum, .y = try castLike(try snakeBeta(sum, alpha, beta, s), sum, s) };
}

/// A new reference to `x` in `dt`.
fn castTo(x: mlx.mlx_array, dt: mlx.mlx_dtype, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    if (mlx.mlx_array_dtype(x) == dt) try mlx.check(mlx.mlx_array_set(&out, x)) else try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    return out;
}

/// `a` in `like`'s dtype (consumes `a` when it casts).
fn castLike(a: mlx.mlx_array, like: mlx.mlx_array, s: S) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(like);
    if (mlx.mlx_array_dtype(a) == dt) return a;
    defer _ = mlx.mlx_array_free(a);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, a, dt, s));
    return out;
}

/// Causal ConvTranspose1d (kernel `2·rate`, stride `rate`, the last `rate` samples trimmed) as one matmul against the
/// repacked weight `[Cin, 2·rate·Cout]` and the overlap-add of its two halves: `out[n·rate + j] = P[n, j] + P[n-1, rate + j]`.
fn convTUp(x: mlx.mlx_array, w_poly: mlx.mlx_array, bias: mlx.mlx_array, rate: u32, s: S) !mlx.mlx_array {
    const L = mlx.getShape(x)[1];
    const half = @divExact(mlx.getShape(w_poly)[1], 2);
    const cout = @divExact(half, @as(c_int, @intCast(rate)));
    const poly = try matmul(x, w_poly, s); // [1, L, 2·half]
    defer _ = mlx.mlx_array_free(poly);
    const bias_row = try tileRow(bias, rate, s);
    defer _ = mlx.mlx_array_free(bias_row);
    const a = try sliceCols(poly, 0, 0, L, half, s);
    defer _ = mlx.mlx_array_free(a);
    const ab = try addA(a, bias_row, s);
    defer _ = mlx.mlx_array_free(ab);
    var rows = mlx.mlx_array_new(); // [1, L, half]
    if (L > 1) {
        const head = try sliceCols(ab, 0, 0, 1, half, s);
        defer _ = mlx.mlx_array_free(head);
        const tail_a = try sliceCols(ab, 0, 1, L, half, s);
        defer _ = mlx.mlx_array_free(tail_a);
        const tail_b = try sliceCols(poly, half, 0, L - 1, half, s);
        defer _ = mlx.mlx_array_free(tail_b);
        const tail = try addA(tail_a, tail_b, s);
        defer _ = mlx.mlx_array_free(tail);
        _ = mlx.mlx_array_free(rows);
        rows = try concat(&.{ head, tail }, 1, s);
    } else try mlx.check(mlx.mlx_array_set(&rows, ab));
    defer _ = mlx.mlx_array_free(rows);
    return reshape(rows, &[_]c_int{ 1, L * @as(c_int, @intCast(rate)), cout }, s);
}

/// `x[:, r0:r1, c0:c0+width]` of a `[1, L, W]` array.
fn sliceCols(x: mlx.mlx_array, c0: c_int, r0: c_int, r1: c_int, width: c_int, s: S) !mlx.mlx_array {
    const st = [_]c_int{ 0, r0, c0 };
    const sp = [_]c_int{ 1, r1, c0 + width };
    const stride = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, x, &st, 3, &sp, 3, &stride, 3, s));
    return out;
}

/// `bias` `[C]` repeated `times` along the row: `[times·C]`.
fn tileRow(bias: mlx.mlx_array, times: u32, s: S) !mlx.mlx_array {
    const reps = [_]c_int{@intCast(times)};
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_tile(&out, bias, &reps, 1, s));
    return out;
}

/// Causal Conv1d on NLC input: left-pad by `(k-1)*dil+1-stride`, then conv,
/// then add bias. Weight is MLX layout [out, k, in].
fn causalConv1d(x: mlx.mlx_array, w: mlx.mlx_array, bias: ?mlx.mlx_array, k: u32, stride: u32, dilation: u32, groups: u32, s: S) !mlx.mlx_array {
    const pad: i64 = @as(i64, (k - 1)) * @as(i64, dilation) + 1 - @as(i64, stride);
    var padded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(padded);
    if (pad > 0) {
        const axes = [_]c_int{ 0, 1, 2 };
        const lo = [_]c_int{ 0, @intCast(pad), 0 };
        const hi = [_]c_int{ 0, 0, 0 };
        const zero = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(zero);
        try mlx.check(mlx.mlx_pad(&padded, x, &axes, 3, &lo, 3, &hi, 3, zero, "constant", s));
    } else {
        try mlx.check(mlx.mlx_array_set(&padded, x));
    }
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_conv1d(&out, padded, w, @intCast(stride), 0, @intCast(dilation), @intCast(groups), s));
    if (bias) |b| {
        const wb = try addA(out, b, s);
        _ = mlx.mlx_array_free(out);
        return wb;
    }
    return out;
}

/// Causal ConvTranspose1d on NLC: conv_transpose then trim `k-stride` from the
/// right. Weight in the sanitized layout (transposed (0,2,1) at load).
fn causalConvT1d(x: mlx.mlx_array, w: mlx.mlx_array, bias: ?mlx.mlx_array, k: u32, stride: u32, hidden: c_int, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_conv_transpose1d(&out, x, w, @intCast(stride), 0, 1, 0, 1, s));
    var biased = mlx.mlx_array_new();
    if (bias) |b| {
        try mlx.check(mlx.mlx_add(&biased, out, b, s));
        _ = mlx.mlx_array_free(out);
    } else {
        try mlx.check(mlx.mlx_array_set(&biased, out));
        _ = mlx.mlx_array_free(out);
    }
    const trim: i64 = @as(i64, k) - @as(i64, stride);
    if (trim > 0) {
        const T: c_int = mlx.getShape(biased)[1];
        const r = try sliceSeq(biased, 0, T - @as(c_int, @intCast(trim)), hidden, s);
        _ = mlx.mlx_array_free(biased);
        return r;
    }
    return biased;
}

/// Full LayerNorm over last dim (ConvNeXt norm), eps 1e-6.
fn layerNormFull(x: mlx.mlx_array, w: mlx.mlx_array, b: mlx.mlx_array, eps: f32, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_layer_norm(&out, x, w, b, eps, s));
    return out;
}

/// Own a 3-D conv weight, transposing PyTorch [out,in,k] → MLX [out,k,in].
fn ownConvW(w: *const Weights, key: []const u8, s: S) !mlx.mlx_array {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const perm = [_]c_int{ 0, 2, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, raw, &perm, 3, s));
    return out;
}
fn ownConvWfmt(w: *const Weights, s: S, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const key = try std.fmt.allocPrint(a, fmt, args);
    defer a.free(key);
    return ownConvW(w, key, s);
}

/// Own a transposed-conv weight: PyTorch ConvTranspose1d [in,out,k] → MLX
/// [out,k,in] via perm (1,2,0). (Regular convs use (0,2,1); the two differ.)
fn ownConvTW(w: *const Weights, key: []const u8, s: S) !mlx.mlx_array {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const perm = [_]c_int{ 1, 2, 0 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, raw, &perm, 3, s));
    return out;
}
/// `a` cast to `dt` and evaluated, so the f32 original can go; consumes `a`.
fn ownDt(a: mlx.mlx_array, dt: mlx.mlx_dtype, s: S) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(a) == dt) return a;
    defer _ = mlx.mlx_array_free(a);
    const out = try castTo(a, dt, s);
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// A k=1 conv weight `[Cout, Cin, 1]` as the matmul weight `[Cin, Cout]`.
fn ownPointwiseT(w: *const Weights, s: S, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const key = try std.fmt.allocPrint(a, fmt, args);
    defer a.free(key);
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const sh = mlx.getShape(raw);
    const flat = try reshape(raw, &[_]c_int{ sh[0], sh[1] }, s);
    defer _ = mlx.mlx_array_free(flat);
    return transpose(flat, &[_]c_int{ 1, 0 }, s);
}

/// A ConvTranspose1d weight repacked for `convTUp`: `[Cin, 2·rate·Cout]`.
fn ownPolyW(w: *const Weights, s: S, a: std.mem.Allocator, dt: mlx.mlx_dtype, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const t = try ownConvTWfmt(w, s, a, fmt, args);
    defer _ = mlx.mlx_array_free(t);
    return ownDt(try oobleck.repackConvT1Weight(t, s), dt, s);
}

fn ownConvTWfmt(w: *const Weights, s: S, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !mlx.mlx_array {
    const key = try std.fmt.allocPrint(a, fmt, args);
    defer a.free(key);
    return ownConvTW(w, key, s);
}

const CodecTfLayer = struct {
    input_ln: mlx.mlx_array,
    post_ln: mlx.mlx_array,
    q_t: mlx.mlx_array,
    k_t: mlx.mlx_array,
    v_t: mlx.mlx_array,
    o_t: mlx.mlx_array,
    attn_scale: mlx.mlx_array,
    mlp_scale: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    up_t: mlx.mlx_array,
    down_t: mlx.mlx_array,
    fn deinit(self: *CodecTfLayer) void {
        inline for (.{ self.input_ln, self.post_ln, self.q_t, self.k_t, self.v_t, self.o_t, self.attn_scale, self.mlp_scale, self.gate_t, self.up_t, self.down_t }) |x| _ = mlx.mlx_array_free(x);
    }
};

const ConvNeXt = struct {
    dwconv_w: mlx.mlx_array,
    dwconv_b: mlx.mlx_array,
    ln_w: mlx.mlx_array,
    ln_b: mlx.mlx_array,
    pw1_t: mlx.mlx_array,
    pw1_b: mlx.mlx_array,
    pw2_t: mlx.mlx_array,
    pw2_b: mlx.mlx_array,
    gamma: mlx.mlx_array,
    fn deinit(self: *ConvNeXt) void {
        inline for (.{ self.dwconv_w, self.dwconv_b, self.ln_w, self.ln_b, self.pw1_t, self.pw1_b, self.pw2_t, self.pw2_b, self.gamma }) |x| _ = mlx.mlx_array_free(x);
    }
};

const ResUnit = struct {
    // c1_w: conv [Cout, 7, Cin]; c2_w: the k=1 conv as a matmul weight [Cin, Cout]; both and the biases in `CodecDecoder.dt`.
    a1: mlx.mlx_array,
    b1: mlx.mlx_array,
    c1_w: mlx.mlx_array,
    c1_b: mlx.mlx_array,
    a2: mlx.mlx_array,
    b2: mlx.mlx_array,
    c2_w: mlx.mlx_array,
    c2_b: mlx.mlx_array,
    dilation: u32,
    fn deinit(self: *ResUnit) void {
        inline for (.{ self.a1, self.b1, self.c1_w, self.c1_b, self.a2, self.b2, self.c2_w, self.c2_b }) |x| _ = mlx.mlx_array_free(x);
    }
};

const DecBlock = struct {
    snake_a: mlx.mlx_array,
    snake_b: mlx.mlx_array,
    up_w: mlx.mlx_array, // polyphase `[Cin, 2·rate·Cout]` (`convTUp`)
    up_b: mlx.mlx_array,
    units: [3]ResUnit,
    in_dim: u32,
    out_dim: u32,
    rate: u32,
    fn deinit(self: *DecBlock) void {
        _ = mlx.mlx_array_free(self.snake_a);
        _ = mlx.mlx_array_free(self.snake_b);
        _ = mlx.mlx_array_free(self.up_w);
        _ = mlx.mlx_array_free(self.up_b);
        for (&self.units) |*u| u.deinit();
    }
};

/// Tests only: the dtype of the decoder's block convs (null = f16 on a GPU stream, f32 elsewhere).
var codec_dt_override: ?mlx.mlx_dtype = null;

pub const CodecDecoder = struct {
    cfg: CodecConfig,
    allocator: std.mem.Allocator,
    s: S,
    /// The upsampling blocks' convs and activations; the Snake math stays f32 inside its kernels.
    dt: mlx.mlx_dtype,
    /// The pack also ships the encoder a transcript clone needs (`encoder.zig`).
    has_encoder: bool,

    rvq_first_cb: mlx.mlx_array, // [2048, 256]
    rvq_first_oproj: mlx.mlx_array, // conv [512,1,256]
    rvq_rest_cb: []mlx.mlx_array, // 15 × [2048,256]
    rvq_rest_oproj: mlx.mlx_array,

    pre_conv_w: mlx.mlx_array,
    pre_conv_b: mlx.mlx_array,

    pt_in_t: mlx.mlx_array,
    pt_in_b: mlx.mlx_array,
    pt_out_t: mlx.mlx_array,
    pt_out_b: mlx.mlx_array,
    pt_norm: mlx.mlx_array,
    pt_layers: []CodecTfLayer,

    up_conv_w: [2]mlx.mlx_array,
    up_conv_b: [2]mlx.mlx_array,
    up_cnext: [2]ConvNeXt,

    dec_init_w: mlx.mlx_array,
    dec_init_b: mlx.mlx_array,
    dec_blocks: [4]DecBlock,
    out_snake_a: mlx.mlx_array,
    out_snake_b: mlx.mlx_array,
    out_conv_w: mlx.mlx_array,
    out_conv_b: mlx.mlx_array,

    pub fn deinit(self: *CodecDecoder) void {
        const a = self.allocator;
        _ = mlx.mlx_array_free(self.rvq_first_cb);
        _ = mlx.mlx_array_free(self.rvq_first_oproj);
        for (self.rvq_rest_cb) |c| _ = mlx.mlx_array_free(c);
        a.free(self.rvq_rest_cb);
        _ = mlx.mlx_array_free(self.rvq_rest_oproj);
        _ = mlx.mlx_array_free(self.pre_conv_w);
        _ = mlx.mlx_array_free(self.pre_conv_b);
        _ = mlx.mlx_array_free(self.pt_in_t);
        _ = mlx.mlx_array_free(self.pt_in_b);
        _ = mlx.mlx_array_free(self.pt_out_t);
        _ = mlx.mlx_array_free(self.pt_out_b);
        _ = mlx.mlx_array_free(self.pt_norm);
        for (self.pt_layers) |*l| l.deinit();
        a.free(self.pt_layers);
        for (0..2) |i| {
            _ = mlx.mlx_array_free(self.up_conv_w[i]);
            _ = mlx.mlx_array_free(self.up_conv_b[i]);
            self.up_cnext[i].deinit();
        }
        _ = mlx.mlx_array_free(self.dec_init_w);
        _ = mlx.mlx_array_free(self.dec_init_b);
        for (&self.dec_blocks) |*b| b.deinit();
        _ = mlx.mlx_array_free(self.out_snake_a);
        _ = mlx.mlx_array_free(self.out_snake_b);
        _ = mlx.mlx_array_free(self.out_conv_w);
        _ = mlx.mlx_array_free(self.out_conv_b);
    }

    /// The frames the decoder's transformer looks back over.
    const context_frames = 72;

    /// `decode(codes)` as it sounds right after `heard`: the end of it is decoded too and cut off.
    pub fn decodeAfter(self: *CodecDecoder, heard: []const [16]u32, codes: []const [16]u32) ![]f32 {
        const context = heard[heard.len - @min(heard.len, context_frames) ..];
        if (context.len == 0) return self.decode(codes);
        const all = try std.mem.concat(self.allocator, [16]u32, &.{ context, codes });
        defer self.allocator.free(all);
        const wav = try self.decode(all);
        defer self.allocator.free(wav);
        return self.allocator.dupe(f32, wav[wav.len / all.len * context.len ..]);
    }

    /// Decode codes [T][16] → waveform samples (f32, owned).
    pub fn decode(self: *CodecDecoder, codes: []const [16]u32) ![]f32 {
        const s = self.s;
        const T: u32 = @intCast(codes.len);

        // ── Dequantize (NLC, [1, T, 512]) ──
        // Sum the semantic codebook (q0) and the 15 acoustic codebooks (q1..15),
        // each via its own 256-d codebook embed, then per-group 1×1 conv to 512.
        const first_sum = try self.codebookSum(self.rvq_first_cb, codes, 0, 1, T); // [1,T,256]
        defer _ = mlx.mlx_array_free(first_sum);
        const first = try causalConv1d(first_sum, self.rvq_first_oproj, null, 1, 1, 1, 1, s); // [1,T,512]
        defer _ = mlx.mlx_array_free(first);

        const rest_sum = try self.codebookSumMulti(self.rvq_rest_cb, codes, 1, T); // [1,T,256]
        defer _ = mlx.mlx_array_free(rest_sum);
        const rest = try causalConv1d(rest_sum, self.rvq_rest_oproj, null, 1, 1, 1, 1, s);
        defer _ = mlx.mlx_array_free(rest);

        var hidden = try addA(first, rest, s); // [1,T,512]

        // ── pre_conv (512→1024, k3) ──
        {
            const nx = try causalConv1d(hidden, self.pre_conv_w, self.pre_conv_b, 3, 1, 1, 1, s);
            _ = mlx.mlx_array_free(hidden);
            hidden = nx;
        }

        // ── pre_transformer ──
        {
            const nx = try self.preTransformer(hidden);
            _ = mlx.mlx_array_free(hidden);
            hidden = nx;
        }

        // ── upsample blocks (×2, ratio 2 each) ──
        for (0..2) |i| {
            const lat: c_int = @intCast(self.cfg.latent_dim);
            const ct = try causalConvT1d(hidden, self.up_conv_w[i], self.up_conv_b[i], 2, 2, lat, s);
            _ = mlx.mlx_array_free(hidden);
            hidden = try self.convNext(ct, &self.up_cnext[i]);
            _ = mlx.mlx_array_free(ct);
        }

        // ── decoder: init conv → 4 blocks → out snake → out conv ──
        {
            const nx = try causalConv1d(hidden, self.dec_init_w, self.dec_init_b, 7, 1, 1, 1, s);
            _ = mlx.mlx_array_free(hidden);
            hidden = nx;
        }
        {
            const nx = try self.decoderBlocks(hidden);
            _ = mlx.mlx_array_free(hidden);
            hidden = nx;
        }
        // Clip to [-1,1] and read out f32 samples.
        const lo = mlx.mlx_array_new_float(-1.0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(hi);
        var clipped_lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(clipped_lo);
        try mlx.check(mlx.mlx_maximum(&clipped_lo, hidden, lo, s));
        var clipped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(clipped);
        try mlx.check(mlx.mlx_minimum(&clipped, clipped_lo, hi, s));
        _ = mlx.mlx_array_free(hidden);

        var f32arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32arr);
        try mlx.check(mlx.mlx_astype(&f32arr, clipped, .float32, s));
        _ = mlx.mlx_array_eval(f32arr);

        const n: usize = @intCast(mlx.mlx_array_size(f32arr));
        const data = mlx.mlx_array_data_float32(f32arr) orelse return error.NoData;
        const out = try self.allocator.alloc(f32, n);
        @memcpy(out, data[0..n]);
        return out;
    }

    /// Sum a single codebook's embedding over codebook index `start` (NLC [1,T,256]).
    fn codebookSum(self: *CodecDecoder, cb: mlx.mlx_array, codes: []const [16]u32, start: u32, count: u32, T: u32) !mlx.mlx_array {
        const s = self.s;
        const ids = try self.allocator.alloc(i32, T);
        defer self.allocator.free(ids);
        var acc: ?mlx.mlx_array = null;
        var q: u32 = start;
        while (q < start + count) : (q += 1) {
            for (codes, 0..) |fr, t| ids[t] = @intCast(fr[q]);
            const e = try embed(cb, ids, self.cfg.rvq_codebook_dim, s); // [1,T,256]
            if (acc) |a| {
                const na = try addA(a, e, s);
                _ = mlx.mlx_array_free(a);
                _ = mlx.mlx_array_free(e);
                acc = na;
            } else acc = e;
        }
        return acc.?;
    }

    /// Sum 15 acoustic codebooks (each its own embed table) starting at index 1.
    fn codebookSumMulti(self: *CodecDecoder, cbs: []const mlx.mlx_array, codes: []const [16]u32, start: u32, T: u32) !mlx.mlx_array {
        const s = self.s;
        const ids = try self.allocator.alloc(i32, T);
        defer self.allocator.free(ids);
        var acc: ?mlx.mlx_array = null;
        for (cbs, 0..) |cb, j| {
            const q: u32 = start + @as(u32, @intCast(j));
            for (codes, 0..) |fr, t| ids[t] = @intCast(fr[q]);
            const e = try embed(cb, ids, self.cfg.rvq_codebook_dim, s);
            if (acc) |a| {
                const na = try addA(a, e, s);
                _ = mlx.mlx_array_free(a);
                _ = mlx.mlx_array_free(e);
                acc = na;
            } else acc = e;
        }
        return acc.?;
    }

    fn preTransformer(self: *CodecDecoder, x_in: mlx.mlx_array) !mlx.mlx_array {
        const s = self.s;
        const c = self.cfg;
        // input_proj 1024→512
        var x = try linearBias(x_in, self.pt_in_t, self.pt_in_b, s);
        const d = QwenDims{ .hidden = c.hidden, .heads = c.heads, .kv = c.kv, .head_dim = c.head_dim, .eps = c.rms_eps, .theta = c.rope_theta };
        for (self.pt_layers) |*layer| {
            const nx = try self.codecTfLayer(x, layer, d);
            _ = mlx.mlx_array_free(x);
            x = nx;
        }
        const normed = try rms(x, self.pt_norm, c.rms_eps, s);
        _ = mlx.mlx_array_free(x);
        defer _ = mlx.mlx_array_free(normed);
        // output_proj 512→1024
        return linearBias(normed, self.pt_out_t, self.pt_out_b, s);
    }

    fn codecTfLayer(self: *CodecDecoder, x: mlx.mlx_array, layer: *const CodecTfLayer, d: QwenDims) !mlx.mlx_array {
        const s = self.s;
        const L: c_int = mlx.getShape(x)[1];
        const heads: c_int = @intCast(d.heads);
        const kv: c_int = @intCast(d.kv);
        const hd: c_int = @intCast(d.head_dim);

        const xn = try rms(x, layer.input_ln, d.eps, s);
        defer _ = mlx.mlx_array_free(xn);
        const q = try matmul(xn, layer.q_t, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try matmul(xn, layer.k_t, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try matmul(xn, layer.v_t, s);
        defer _ = mlx.mlx_array_free(v);
        const q4 = try reshape(q, &[_]c_int{ 1, L, heads, hd }, s);
        defer _ = mlx.mlx_array_free(q4);
        const qt = try transpose(q4, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(qt);
        const k4 = try reshape(k, &[_]c_int{ 1, L, kv, hd }, s);
        defer _ = mlx.mlx_array_free(k4);
        const kt = try transpose(k4, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(kt);
        const v4 = try reshape(v, &[_]c_int{ 1, L, kv, hd }, s);
        defer _ = mlx.mlx_array_free(v4);
        const vt = try transpose(v4, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(vt);
        const base = mlx.mlx_optional_float.some(d.theta);
        var qr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qr);
        try mlx.check(mlx.mlx_fast_rope(&qr, qt, hd, false, base, 1.0, 0, .{ .ctx = null }, s));
        var kr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kr);
        try mlx.check(mlx.mlx_fast_rope(&kr, kt, hd, false, base, 1.0, 0, .{ .ctx = null }, s));
        const scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d.head_dim)));
        var attn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn);
        const null_arr = mlx.mlx_array{ .ctx = null };
        const mode: [*:0]const u8 = if (L > 1) "causal" else "";
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, qr, kr, vt, scale, mode, null_arr, null_arr, false, s));
        const at = try transpose(attn, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(at);
        const af = try reshape(at, &[_]c_int{ 1, L, heads * hd }, s);
        defer _ = mlx.mlx_array_free(af);
        const o = try matmul(af, layer.o_t, s);
        defer _ = mlx.mlx_array_free(o);
        const o_scaled = try mulA(o, layer.attn_scale, s); // LayerScale
        defer _ = mlx.mlx_array_free(o_scaled);
        const h1 = try addA(x, o_scaled, s);
        defer _ = mlx.mlx_array_free(h1);
        // MLP
        const hn = try rms(h1, layer.post_ln, d.eps, s);
        defer _ = mlx.mlx_array_free(hn);
        const g = try matmul(hn, layer.gate_t, s);
        defer _ = mlx.mlx_array_free(g);
        const u = try matmul(hn, layer.up_t, s);
        defer _ = mlx.mlx_array_free(u);
        const act = try swiglu(g, u, s);
        defer _ = mlx.mlx_array_free(act);
        const down = try matmul(act, layer.down_t, s);
        defer _ = mlx.mlx_array_free(down);
        const down_scaled = try mulA(down, layer.mlp_scale, s);
        defer _ = mlx.mlx_array_free(down_scaled);
        return addA(h1, down_scaled, s);
    }

    fn convNext(self: *CodecDecoder, x: mlx.mlx_array, cn: *const ConvNeXt) !mlx.mlx_array {
        const s = self.s;
        const dim = self.cfg.latent_dim;
        // depthwise conv k7 groups=dim
        const dw = try causalConv1d(x, cn.dwconv_w, cn.dwconv_b, 7, 1, 1, dim, s);
        defer _ = mlx.mlx_array_free(dw);
        const ln = try layerNormFull(dw, cn.ln_w, cn.ln_b, 1e-6, s);
        defer _ = mlx.mlx_array_free(ln);
        const pw1 = try linearBias(ln, cn.pw1_t, cn.pw1_b, s);
        defer _ = mlx.mlx_array_free(pw1);
        const gact = try gelu(pw1, s);
        defer _ = mlx.mlx_array_free(gact);
        const pw2 = try linearBias(gact, cn.pw2_t, cn.pw2_b, s);
        defer _ = mlx.mlx_array_free(pw2);
        const scaled = try mulA(pw2, cn.gamma, s);
        defer _ = mlx.mlx_array_free(scaled);
        return addA(x, scaled, s);
    }

    /// The four upsampling blocks, the output Snake and the output conv on `[1, L, C0]` (f32 in, `[1, samples, 1]` out).
    /// A residual unit ends in `snakeResidual`, whose `y` is the NEXT Snake's input (the next unit's, block's or output's).
    fn decoderBlocks(self: *CodecDecoder, x: mlx.mlx_array) !mlx.mlx_array {
        const s = self.s;
        var h = try castTo(x, self.dt, s);
        var y = try snakeBias(h, null, self.dec_blocks[0].snake_a, self.dec_blocks[0].snake_b, s);
        _ = mlx.mlx_array_free(h);
        for (&self.dec_blocks, 0..) |*b, bi| {
            h = try convTUp(y, b.up_w, b.up_b, b.rate, s);
            _ = mlx.mlx_array_free(y);
            y = try snakeBias(h, null, b.units[0].a1, b.units[0].b1, s);
            for (&b.units, 0..) |*u, ui| {
                const c1 = try causalConv1d(y, u.c1_w, null, 7, 1, u.dilation, 1, s);
                _ = mlx.mlx_array_free(y);
                const a2 = try snakeBias(c1, u.c1_b, u.a2, u.b2, s);
                _ = mlx.mlx_array_free(c1);
                const c2 = try matmul(a2, u.c2_w, s);
                _ = mlx.mlx_array_free(a2);
                defer _ = mlx.mlx_array_free(c2);
                const next_a, const next_b = if (ui + 1 < b.units.len)
                    .{ b.units[ui + 1].a1, b.units[ui + 1].b1 }
                else if (bi + 1 < self.dec_blocks.len)
                    .{ self.dec_blocks[bi + 1].snake_a, self.dec_blocks[bi + 1].snake_b }
                else
                    .{ self.out_snake_a, self.out_snake_b };
                const r = try snakeResidual(h, c2, u.c2_b, next_a, next_b, s);
                _ = mlx.mlx_array_free(h);
                h = r.sum;
                y = r.y;
            }
            _ = mlx.mlx_array_free(h);
        }
        defer _ = mlx.mlx_array_free(y);
        return causalConv1d(y, self.out_conv_w, self.out_conv_b, 7, 1, 1, 1, s);
    }
};

/// Compute a codebook embedding table: embedding_sum / clip(cluster_usage, 1e-5).
fn computeCodebook(w: *const Weights, a: std.mem.Allocator, s: S, comptime base_fmt: []const u8, args: anytype) !mlx.mlx_array {
    const es_key = try std.fmt.allocPrint(a, base_fmt ++ ".embedding_sum", args);
    defer a.free(es_key);
    const cu_key = try std.fmt.allocPrint(a, base_fmt ++ ".cluster_usage", args);
    defer a.free(cu_key);
    const es = try ownWeight(w, es_key); // [2048, 256]
    defer _ = mlx.mlx_array_free(es);
    const cu = try ownWeight(w, cu_key); // [2048]
    defer _ = mlx.mlx_array_free(cu);
    const size: c_int = mlx.getShape(cu)[0];
    var cu2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cu2);
    try mlx.check(mlx.mlx_reshape(&cu2, cu, &[_]c_int{ size, 1 }, 2, s));
    const eps = mlx.mlx_array_new_float(1e-5);
    defer _ = mlx.mlx_array_free(eps);
    var cu_clip = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cu_clip);
    try mlx.check(mlx.mlx_maximum(&cu_clip, cu2, eps, s));
    var embed_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_divide(&embed_w, es, cu_clip, s));
    return embed_w;
}

pub fn loadCodecDecoder(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !CodecDecoder {
    const dir = try std.fmt.allocPrint(allocator, "{s}/speech_tokenizer", .{model_dir});
    defer allocator.free(dir);
    var w = try model_mod.loadWeights(io, allocator, dir);
    defer w.deinit();

    var d: CodecDecoder = undefined;
    d.cfg = blk: {
        const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        defer allocator.free(path);
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch break :blk CodecConfig{};
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var rs = f.reader(io, &rb);
        const txt = try rs.interface.allocRemaining(allocator, .limited(1024 * 1024));
        defer allocator.free(txt);
        break :blk try parseCodecConfig(allocator, txt);
    };
    d.allocator = allocator;
    d.s = s;
    d.dt = codec_dt_override orelse if (mlx.streamIsGpu(s)) .float16 else .float32;
    d.has_encoder = encoder.ships(&w);

    // Quantizer.
    d.rvq_first_cb = try computeCodebook(&w, allocator, s, "decoder.quantizer.rvq_first.vq.layers.0._codebook", .{});
    d.rvq_first_oproj = try ownConvW(&w, "decoder.quantizer.rvq_first.output_proj.weight", s);
    d.rvq_rest_cb = try allocator.alloc(mlx.mlx_array, d.cfg.num_quant - d.cfg.num_sem);
    for (0..d.rvq_rest_cb.len) |i| {
        d.rvq_rest_cb[i] = try computeCodebook(&w, allocator, s, "decoder.quantizer.rvq_rest.vq.layers.{d}._codebook", .{i});
    }
    d.rvq_rest_oproj = try ownConvW(&w, "decoder.quantizer.rvq_rest.output_proj.weight", s);

    // pre_conv.
    d.pre_conv_w = try ownConvW(&w, "decoder.pre_conv.conv.weight", s);
    d.pre_conv_b = try ownWeight(&w, "decoder.pre_conv.conv.bias");

    // pre_transformer.
    d.pt_in_t = try ownT(&w, "decoder.pre_transformer.input_proj.weight", s);
    d.pt_in_b = try ownWeight(&w, "decoder.pre_transformer.input_proj.bias");
    d.pt_out_t = try ownT(&w, "decoder.pre_transformer.output_proj.weight", s);
    d.pt_out_b = try ownWeight(&w, "decoder.pre_transformer.output_proj.bias");
    d.pt_norm = try ownWeight(&w, "decoder.pre_transformer.norm.weight");
    d.pt_layers = try allocator.alloc(CodecTfLayer, d.cfg.layers);
    for (d.pt_layers, 0..) |*layer, i| {
        const p = "decoder.pre_transformer.layers.{d}.{s}";
        layer.* = .{
            .input_ln = try ownWfmt(&w, allocator, p, .{ i, "input_layernorm.weight" }),
            .post_ln = try ownWfmt(&w, allocator, p, .{ i, "post_attention_layernorm.weight" }),
            .q_t = try ownTfmt(&w, s, allocator, p, .{ i, "self_attn.q_proj.weight" }),
            .k_t = try ownTfmt(&w, s, allocator, p, .{ i, "self_attn.k_proj.weight" }),
            .v_t = try ownTfmt(&w, s, allocator, p, .{ i, "self_attn.v_proj.weight" }),
            .o_t = try ownTfmt(&w, s, allocator, p, .{ i, "self_attn.o_proj.weight" }),
            .attn_scale = try ownWfmt(&w, allocator, p, .{ i, "self_attn_layer_scale.scale" }),
            .mlp_scale = try ownWfmt(&w, allocator, p, .{ i, "mlp_layer_scale.scale" }),
            .gate_t = try ownTfmt(&w, s, allocator, p, .{ i, "mlp.gate_proj.weight" }),
            .up_t = try ownTfmt(&w, s, allocator, p, .{ i, "mlp.up_proj.weight" }),
            .down_t = try ownTfmt(&w, s, allocator, p, .{ i, "mlp.down_proj.weight" }),
        };
    }

    // upsample blocks.
    for (0..2) |i| {
        d.up_conv_w[i] = try ownConvTWfmt(&w, s, allocator, "decoder.upsample.{d}.0.conv.weight", .{i});
        d.up_conv_b[i] = try ownWfmt(&w, allocator, "decoder.upsample.{d}.0.conv.bias", .{i});
        const cp = "decoder.upsample.{d}.1.{s}";
        d.up_cnext[i] = .{
            .dwconv_w = try ownConvWfmt(&w, s, allocator, "decoder.upsample.{d}.1.dwconv.conv.weight", .{i}),
            .dwconv_b = try ownWfmt(&w, allocator, "decoder.upsample.{d}.1.dwconv.conv.bias", .{i}),
            .ln_w = try ownWfmt(&w, allocator, cp, .{ i, "norm.weight" }),
            .ln_b = try ownWfmt(&w, allocator, cp, .{ i, "norm.bias" }),
            .pw1_t = try ownTfmt(&w, s, allocator, cp, .{ i, "pwconv1.weight" }),
            .pw1_b = try ownWfmt(&w, allocator, cp, .{ i, "pwconv1.bias" }),
            .pw2_t = try ownTfmt(&w, s, allocator, cp, .{ i, "pwconv2.weight" }),
            .pw2_b = try ownWfmt(&w, allocator, cp, .{ i, "pwconv2.bias" }),
            .gamma = try ownWfmt(&w, allocator, cp, .{ i, "gamma" }),
        };
    }

    // decoder: init conv.
    d.dec_init_w = try ownConvW(&w, "decoder.decoder.0.conv.weight", s);
    d.dec_init_b = try ownWeight(&w, "decoder.decoder.0.conv.bias");
    // 4 decoder blocks (keys decoder.decoder.1..4).
    for (0..4) |bi| {
        const layer_idx = bi + 1;
        const in_dim = d.cfg.decoder_dim >> @intCast(bi);
        const out_dim = d.cfg.decoder_dim >> @intCast(bi + 1);
        const rate = d.cfg.upsample_rates[bi];
        var blk: DecBlock = undefined;
        blk.in_dim = in_dim;
        blk.out_dim = out_dim;
        blk.rate = rate;
        blk.snake_a = try ownWfmt(&w, allocator, "decoder.decoder.{d}.block.0.alpha", .{layer_idx});
        blk.snake_b = try ownWfmt(&w, allocator, "decoder.decoder.{d}.block.0.beta", .{layer_idx});
        blk.up_w = try ownPolyW(&w, s, allocator, d.dt, "decoder.decoder.{d}.block.1.conv.weight", .{layer_idx});
        blk.up_b = try ownDt(try ownWfmt(&w, allocator, "decoder.decoder.{d}.block.1.conv.bias", .{layer_idx}), d.dt, s);
        const dils = [_]u32{ 1, 3, 9 };
        for (0..3) |ui| {
            const bidx = ui + 2; // block.2/3/4
            const up = "decoder.decoder.{d}.block.{d}.{s}";
            blk.units[ui] = .{
                .a1 = try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "act1.alpha" }),
                .b1 = try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "act1.beta" }),
                .c1_w = try ownDt(try ownConvWfmt(&w, s, allocator, up, .{ layer_idx, bidx, "conv1.conv.weight" }), d.dt, s),
                .c1_b = try ownDt(try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "conv1.conv.bias" }), d.dt, s),
                .a2 = try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "act2.alpha" }),
                .b2 = try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "act2.beta" }),
                .c2_w = try ownDt(try ownPointwiseT(&w, s, allocator, up, .{ layer_idx, bidx, "conv2.conv.weight" }), d.dt, s),
                .c2_b = try ownDt(try ownWfmt(&w, allocator, up, .{ layer_idx, bidx, "conv2.conv.bias" }), d.dt, s),
                .dilation = dils[ui],
            };
        }
        d.dec_blocks[bi] = blk;
    }
    // output snake + conv (keys decoder.decoder.5 / .6).
    d.out_snake_a = try ownWeight(&w, "decoder.decoder.5.alpha");
    d.out_snake_b = try ownWeight(&w, "decoder.decoder.5.beta");
    d.out_conv_w = try ownDt(try ownConvW(&w, "decoder.decoder.6.conv.weight", s), d.dt, s);
    d.out_conv_b = try ownDt(try ownWeight(&w, "decoder.decoder.6.conv.bias"), d.dt, s);

    return d;
}

// ── Tests ──

test "TtsConfig defaults match 1.7B" {
    const cfg = TtsConfig{};
    try std.testing.expectEqual(@as(u32, 2048), cfg.t_hidden);
    try std.testing.expectEqual(@as(u32, 28), cfg.t_layers);
    try std.testing.expectEqual(@as(i32, 2150), cfg.codec_eos);
    try std.testing.expectEqual(@as(u32, 16), cfg.num_code_groups);
}

test "embed uses the table's native width, not a mismatched hidden (0.6B-Base crash)" {
    // Qwen3-TTS 0.6B-Base: text_embedding is 4-wide but the talker t_hidden is
    // 2 (the text_projection bridges them). Passing the WRONG hidden=2 must NOT
    // crash — the gather is always the table's native width. Red before the fix
    // (reshape 2x4=8 into 1x2x2=4 → mlx error).
    const s = mlx.mlx_default_cpu_stream_new();
    const data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }; // vocab=3, H=4
    const shape = [_]c_int{ 3, 4 };
    const table = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(table);
    const ids = [_]i32{ 0, 2 };
    const e = try embed(table, &ids, 2, s); // pass the WRONG (talker) hidden
    defer _ = mlx.mlx_array_free(e);
    _ = mlx.mlx_array_eval(e);
    const sh = mlx.getShape(e);
    try std.testing.expectEqual(@as(usize, 3), sh.len);
    try std.testing.expectEqual(@as(c_int, 1), sh[0]);
    try std.testing.expectEqual(@as(c_int, 2), sh[1]); // N
    try std.testing.expectEqual(@as(c_int, 4), sh[2]); // native H — NOT the passed 2
}

test "inferQuantGeometry resolves the mlx-community TTS bit widths" {
    // 8-bit gs64 (the shipped -8bit repos): in=1024 → w_cols=256, s_cols=16.
    // product 512 is ambiguous with (4,128); the gs preference order [64,32,128]
    // must resolve to (8,64) — mlx-community always converts at gs 64.
    try std.testing.expectEqual(@as(u32, 8), inferQuantGeometry(256, 16).bits);
    try std.testing.expectEqual(@as(u32, 64), inferQuantGeometry(256, 16).group_size);
    // 4-bit gs64: in=2048 → w_cols=256, s_cols=32.
    try std.testing.expectEqual(@as(u32, 4), inferQuantGeometry(256, 32).bits);
    try std.testing.expectEqual(@as(u32, 64), inferQuantGeometry(256, 32).group_size);
    // 6-bit gs64: in=1024 → w_cols=192, s_cols=16.
    try std.testing.expectEqual(@as(u32, 6), inferQuantGeometry(192, 16).bits);
    // Degenerate geometry → safe fallback.
    try std.testing.expectEqual(@as(u32, 8), inferQuantGeometry(256, 0).bits);
}

test "parseConfig reads talker dims" {
    const json =
        \\{"tts_bos_token_id":151672,"tts_eos_token_id":151673,"tts_pad_token_id":151671,
        \\ "talker_config":{"hidden_size":2048,"num_hidden_layers":28,"codec_eos_token_id":2150,
        \\   "code_predictor_config":{"hidden_size":1024,"num_hidden_layers":5,"num_code_groups":16}}}
    ;
    const cfg = try parseConfig(std.testing.allocator, json);
    try std.testing.expectEqual(@as(u32, 2048), cfg.t_hidden);
    try std.testing.expectEqual(@as(u32, 28), cfg.t_layers);
    try std.testing.expectEqual(@as(u32, 1024), cfg.cp_hidden);
    try std.testing.expectEqual(@as(u32, 5), cfg.cp_layers);
    try std.testing.expectEqual(@as(i32, 151673), cfg.tts_eos);
}

test "voices: the kind, the speakers and their dialects come from the config; a dialect voice keeps its dialect" {
    const cfg = try parseConfig(std.testing.allocator,
        \\{"tts_model_type":"custom_voice","tts_model_size":"1b7","talker_config":{"vocab_size":3072,
        \\   "codec_language_id":{"chinese":2055,"english":2050,"beijing_dialect":2074},
        \\   "spk_id":{"ryan":3061,"dylan":2878,"bogus":9999},"spk_is_dialect":{"ryan":false,"dylan":"beijing_dialect"}}}
    );
    try std.testing.expect(cfg.kind == .custom_voice and cfg.takesInstruct() and cfg.n_speakers == 2);
    const ryan = cfg.speaker("Ryan").?;
    const dylan = cfg.speaker("dylan").?;
    try std.testing.expect(ryan.id == 3061 and ryan.dialect == null and dylan.dialect.? == 2074);
    try std.testing.expect(cfg.speaker("bogus") == null and cfg.speaker("") == null);
    try std.testing.expectEqual(@as(?i32, 2074), cfg.spokenLanguage(dylan, null));
    try std.testing.expectEqual(@as(?i32, 2074), cfg.spokenLanguage(dylan, cfg.languageId("chinese")));
    try std.testing.expectEqual(@as(?i32, 2050), cfg.spokenLanguage(dylan, cfg.languageId("english")));
    try std.testing.expectEqual(@as(?i32, null), cfg.spokenLanguage(ryan, null));
    try std.testing.expectEqual(@as(?i32, 2050), cfg.spokenLanguage(null, 2050));

    var small = try parseConfig(std.testing.allocator, "{\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"0b6\"}");
    try std.testing.expect(!small.takesInstruct());
    small.kind = .voice_design;
    try std.testing.expect(small.takesInstruct());
    const base = try parseConfig(std.testing.allocator, "{\"tts_model_type\":\"something_new\"}");
    try std.testing.expect(base.kind == .base and !base.takesInstruct());
}

test "language: the table skips dialects and out-of-vocab ids; the prefill is the reference's auto or language prefix" {
    const json =
        \\{"talker_config":{"vocab_size":3072,"codec_think_id":2154,
        \\   "codec_language_id":{"English":2050,"portuguese":2071,"beijing_dialect":2074,"bogus":9999}}}
    ;
    const cfg = try parseConfig(std.testing.allocator, json);
    try std.testing.expectEqual(@as(?i32, 2071), cfg.languageId("Portuguese"));
    try std.testing.expectEqual(@as(?i32, 2050), cfg.languageId("english"));
    try std.testing.expectEqual(@as(?i32, null), cfg.languageId("beijing_dialect"));
    try std.testing.expectEqual(@as(?i32, null), cfg.languageId("bogus"));
    var buf: [4]i32 = undefined;
    try std.testing.expectEqualSlices(i32, &.{ 2155, 2156, 2157 }, cfg.codecPrefill(null, &buf));
    try std.testing.expectEqualSlices(i32, &.{ 2154, 2156, 2071, 2157 }, cfg.codecPrefill(2071, &buf));
}

// Gated on TTS_TEST_MODEL (any Qwen3-TTS dir): the frame loop gives chat its turn and
// stops when the client is gone.
test "generateCodes yields at frame boundaries and stops on cancel" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();

    const H = struct {
        yields: u32 = 0,
        fn emitCb(_: *anyopaque, _: []const u8, _: u32, _: u32) void {}
        fn cancelCb(ctx: *anyopaque) bool {
            return @as(*@This(), @ptrCast(@alignCast(ctx))).yields >= 2;
        }
        fn step(ctx: *anyopaque) void {
            @as(*@This(), @ptrCast(@alignCast(ctx))).yields += 1;
        }
        fn serve(_: *anyopaque, _: *const std.atomic.Value(bool)) void {}
        fn wake(_: *anyopaque) void {}
    };
    var h = H{};
    const y = sse.Yield{ .ctx = &h, .step = H.step, .serve_until = H.serve, .wake = H.wake };
    sse.genYield().* = &y;
    defer sse.genYield().* = null;
    const ids = [_]i32{ 9707, 11, 1879, 13 };
    const p = sse.Progress{ .ctx = &h, .cb = H.emitCb, .cancelled_cb = H.cancelCb };
    try std.testing.expectError(error.Cancelled, m.generateCodes(&ids, 2048, p, .{}));
    try std.testing.expectEqual(@as(u32, 2), h.yields);
}

// Live equivalence test against the Python pure-greedy oracle (rep_pen=1.0,
// top_k=0, top_p=1.0). Validates the first N frames of the talker + code
// predictor exactly (pure greedy + suppress; no repetition penalty needed,
// since rep penalty only activates after frame 0). Gated on env vars:
//   TTS_TEST_MODEL = model dir (Qwen3-TTS-12Hz-*-Base-bf16)
//   TTS_INPUT_IDS  = raw int32 file of the prompt token ids
//   TTS_REF_CODES  = raw int32 file of [T,16] reference codes (greedy)
//   TTS_FRAMES     = optional number of frames to check (default 24)
test "talker+predictor reproduce greedy oracle codes" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const ids_path = std.mem.span(std.c.getenv("TTS_INPUT_IDS") orelse return error.SkipZigTest);
    const codes_path = std.mem.span(std.c.getenv("TTS_REF_CODES") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;

    const n_frames: u32 = if (std.c.getenv("TTS_FRAMES")) |v|
        std.fmt.parseInt(u32, std.mem.span(v), 10) catch 24
    else
        24;

    const io = std.Io.Threaded.global_single_threaded.io();

    const ids = try readI32File(io, allocator, ids_path);
    defer allocator.free(ids);
    const ref = try readI32File(io, allocator, codes_path);
    defer allocator.free(ref);
    const ref_frames = ref.len / 16;
    const check_frames = @min(@as(usize, n_frames), ref_frames);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    m.cfg.rep_penalty = 1.0; // match the pure-greedy oracle (rep_pen=1.0)
    m.cfg.temperature = 0.0; // greedy (deterministic) for equivalence

    const codes = try m.generateCodes(ids, @intCast(check_frames), null, .{});
    defer allocator.free(codes);

    try std.testing.expect(codes.len >= check_frames);

    // Frame 0 (talker prefill → code0+suppress → full 15-step code predictor) must
    // be BIT-EXACT vs the reference — this exercises the entire talker + predictor +
    // all 16 codebook heads + codec embeddings + input assembly. Beyond frame 0 the
    // greedy path diverges by single bf16 near-tie flips that then cascade (same class
    // as the documented INT4 long-greedy tail in CLAUDE.md): mlx's fused incremental
    // attention rounds differently than the reference's, flipping near-ties. Both are
    // mathematically-valid greedy outputs; the audio is unaffected. We therefore pin
    // frame 0 exactly and track the leading code0 (talker) chain for several frames.
    var f0_mism: usize = 0;
    for (codes[0], 0..) |c, ci| {
        const r: u32 = @intCast(ref[ci]);
        if (c != r) {
            std.debug.print("  frame0 mismatch cb {d}: got {d} ref {d}\n", .{ ci, c, r });
            f0_mism += 1;
        }
    }

    // Diagnostic: overall match rate across the checked frames.
    var total_match: usize = 0;
    var code0_match: usize = 0;
    for (0..check_frames) |fi| {
        if (codes[fi][0] == @as(u32, @intCast(ref[fi * 16]))) code0_match += 1;
        for (codes[fi], 0..) |c, ci| {
            if (c == @as(u32, @intCast(ref[fi * 16 + ci]))) total_match += 1;
        }
    }
    std.debug.print("[tts-test] frame0 exact={}, code0 chain {d}/{d}, overall {d}/{d} codes match\n", .{ f0_mism == 0, code0_match, check_frames, total_match, check_frames * 16 });

    try std.testing.expectEqual(@as(usize, 0), f0_mism); // frame 0 bit-exact
    try std.testing.expect(code0_match >= 1); // talker code0 reproduced
}

// The voice paths against mlx-audio (tests/dump_qwen3_tts_voice_fixture.py): the talker's first input by cosine AND
// rms, then frame 0 of a greedy run exactly.
//   TTS_VOICE_MODEL = a CustomVoice or VoiceDesign pack; TTS_VOICE_FIXTURE = the dump's folder
test "a voice prefix matches the reference" {
    const model_dir = std.mem.span(std.c.getenv("TTS_VOICE_MODEL") orelse return error.SkipZigTest);
    const fx = std.mem.span(std.c.getenv("TTS_VOICE_FIXTURE") orelse return error.SkipZigTest);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = try readI32File(io, a, try std.fmt.allocPrint(a, "{s}/input_ids.i32", .{fx}));
    const instruct: ?[]i32 = readI32File(io, a, try std.fmt.allocPrint(a, "{s}/instruct_ids.i32", .{fx})) catch null;
    const ref_codes = try readI32File(io, a, try std.fmt.allocPrint(a, "{s}/codes.i32", .{fx}));
    const want = try readF32File(io, a, try std.fmt.allocPrint(a, "{s}/prefill.f32", .{fx}));
    const speaker_name: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/speaker.txt", .{fx}), a, .limited(64)) catch null;

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, std.testing.allocator, s, model_dir);
    defer m.deinit();
    m.cfg.rep_penalty = 1.0;
    m.cfg.temperature = 0.0;
    const speaker = if (speaker_name) |n| m.cfg.speaker(n).? else null;
    const cond: TtsModel.Cond = .{
        .speaker_id = if (speaker) |sp| sp.id else null,
        .language = m.cfg.spokenLanguage(speaker, null),
        .instruct_ids = instruct,
    };

    const pf = try m.prefill(ids, cond);
    defer for ([_]mlx.mlx_array{ pf.seq, pf.trailing, pf.tts_pad }) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try std.testing.expectEqual(@as(c_int, 0), mlx.getShape(pf.trailing)[1]);
    var seq32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(seq32);
    try mlx.check(mlx.mlx_astype(&seq32, pf.seq, .float32, s));
    try mlx.check(mlx.mlx_array_eval(seq32));
    const got = mlx.mlx_array_data_float32(seq32).?[0..mlx.mlx_array_size(seq32)];
    try std.testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    for (got, want) |g, w| {
        dot += @as(f64, g) * w;
        gg += @as(f64, g) * g;
        ww += @as(f64, w) * w;
    }
    const cos = dot / @sqrt(gg * ww);
    const rms_ratio = @sqrt(gg / ww);

    const frames: u32 = @intCast(@min(ref_codes.len / 16, 24));
    const codes = try m.generateCodes(ids, frames, null, cond);
    defer std.testing.allocator.free(codes);
    var chain: usize = 0;
    while (chain < codes.len and codes[chain][0] == @as(u32, @intCast(ref_codes[chain * 16]))) chain += 1;
    std.debug.print("[tts-test] voice prefix {d} positions: cos {d:.6}, rms ratio {d:.5}; greedy code0 chain {d}/{d}\n", .{ mlx.getShape(pf.seq)[1], cos, rms_ratio, chain, frames });
    try std.testing.expect(cos > 0.9999);
    try std.testing.expect(@abs(rms_ratio - 1) < 1e-3);
    for (codes[0], ref_codes[0..16]) |c, r| try std.testing.expectEqual(@as(u32, @intCast(r)), c);
}

/// Cosine and rms ratio of `got` against `want`.
fn agreement(got: []const f32, want: []const f32) !struct { cos: f64, rms: f64 } {
    try std.testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    for (got, want) |g, w| {
        dot += @as(f64, g) * w;
        gg += @as(f64, g) * g;
        ww += @as(f64, w) * w;
    }
    return .{ .cos = dot / @sqrt(gg * ww), .rms = @sqrt(gg / ww) };
}

// A transcript clone against Qwen's own package (tests/dump_qwen3_tts_icl_fixture.py, f32 on the CPU): the clip's codes,
// the talker's first input and the text left to feed, frame 0 of a greedy run, and the decode behind the clip.
//   TTS_ICL_MODEL = a Base pack of the dump's size; TTS_ICL_FIXTURE = the dump's folder
test "a transcript clone matches the reference" {
    const model_dir = std.mem.span(std.c.getenv("TTS_ICL_MODEL") orelse return error.SkipZigTest);
    const fx = std.mem.span(std.c.getenv("TTS_ICL_FIXTURE") orelse return error.SkipZigTest);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var f32s: [4][]f32 = undefined;
    inline for (.{ "ref", "prefill", "trailing", "audio" }, &f32s) |n, *x| x.* = try readF32File(io, a, try std.fmt.allocPrint(a, "{s}/" ++ n ++ ".f32", .{fx}));
    const ref, const want_prefill, const want_trailing, const want_audio = f32s;
    var texts: [2][]u8 = undefined;
    inline for (.{ "ref_text", "text" }, &texts) |n, *x| x.* = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/" ++ n ++ ".txt", .{fx}), a, .limited(4096));
    var want_codes: [2][]const [16]u32 = undefined;
    inline for (.{ "ref_codes", "codes" }, &want_codes) |n, *x| x.* = @ptrCast(try readI32File(io, a, try std.fmt.allocPrint(a, "{s}/" ++ n ++ ".i32", .{fx})));

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var synth = try Synthesizer.load(io, std.testing.allocator, s, model_dir);
    defer synth.deinit();
    const m = &synth.model;
    m.cfg.rep_penalty = 1.0;
    m.cfg.temperature = 0.0;

    _ = try synth.warmSpeaker(ref, true);
    const codes = try synth.clipCodes(ref);
    const got_codes = mlx.mlx_array_data_uint32(codes).?[0..mlx.mlx_array_size(codes)];
    const flat: []const u32 = @ptrCast(want_codes[0]);
    try std.testing.expectEqual(flat.len, got_codes.len);
    var same: usize = 0;
    for (got_codes, flat) |g, w| same += @intFromBool(g == w);

    const ids = try synth.buildInputIds(texts[1]);
    defer std.testing.allocator.free(ids);
    const emb = synth.spk_cache.get(clipHash(ref)).?;
    defer _ = mlx.mlx_array_free(emb);
    const cond: TtsModel.Cond = .{ .speaker_embed = emb, .clip = .{ .codes = codes, .text_ids = @ptrCast(try synth.tokenizer.encode(a, texts[0])) } };
    const pf = try m.prefill(ids, cond);
    defer for ([_]mlx.mlx_array{ pf.seq, pf.trailing, pf.tts_pad }) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    // With no text left the reference trails its padding row.
    const left = if (mlx.getShape(pf.trailing)[1] == 0) pf.tts_pad else pf.trailing;
    var got: [2][]const f32 = undefined;
    for ([_]mlx.mlx_array{ pf.seq, left }, &got) |x, *out| {
        const y = try g.astype(x, .float32);
        try ops.eval(y);
        out.* = mlx.mlx_array_data_float32(y).?[0..mlx.mlx_array_size(y)];
    }
    const prefix = try agreement(got[0], want_prefill);
    const trailing = try agreement(got[1], want_trailing);

    const frames = try m.generateCodes(ids, @intCast(want_codes[1].len), null, cond);
    defer std.testing.allocator.free(frames);
    var chain: usize = 0;
    while (chain < frames.len and frames[chain][0] == want_codes[1][chain][0]) chain += 1;
    const wav = try synth.codec.decodeAfter(want_codes[0], want_codes[1]);
    defer std.testing.allocator.free(wav);
    const audio = try agreement(wav, want_audio);
    std.debug.print("[tts-icl] clip codes {d}/{d}; prefix {d:.6} rms {d:.5}; trailing {d:.6} rms {d:.5}; greedy code0 chain {d}/{d}; audio {d:.5} rms {d:.5}\n", .{ same, flat.len, prefix.cos, prefix.rms, trailing.cos, trailing.rms, chain, want_codes[1].len, audio.cos, audio.rms });
    try std.testing.expect(same * 100 >= flat.len * 99);
    for ([_]@TypeOf(prefix){ prefix, trailing }) |x| {
        try std.testing.expect(x.cos > 0.999);
        try std.testing.expect(@abs(x.rms - 1) < 5e-3);
    }
    try std.testing.expect(chain > 0);
    try std.testing.expect(audio.cos > 0.99);
    try std.testing.expect(@abs(audio.rms - 1) < 0.02);
}

// Codec decoder equivalence (oracle B): decode the EXACT reference codes and
// compare to the reference waveform. Independent of the talker's bf16 drift.
//   TTS_TEST_MODEL = model dir; TTS_REF_CODES = [T,16] int32; TTS_REF_AUDIO = f32 waveform
test "codec decoder reproduces reference audio" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const codes_path = std.mem.span(std.c.getenv("TTS_REF_CODES") orelse return error.SkipZigTest);
    const audio_path = std.mem.span(std.c.getenv("TTS_REF_AUDIO") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const ref_codes = try readI32File(io, allocator, codes_path);
    defer allocator.free(ref_codes);
    const ref_audio = try readF32File(io, allocator, audio_path);
    defer allocator.free(ref_audio);
    const T = ref_codes.len / 16;

    const codes = try allocator.alloc([16]u32, T);
    defer allocator.free(codes);
    for (0..T) |t| for (0..16) |c| {
        codes[t][c] = @intCast(ref_codes[t * 16 + c]);
    };

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var dec = try loadCodecDecoder(io, allocator, s, model_dir);
    defer dec.deinit();

    const wav = try dec.decode(codes);
    defer allocator.free(wav);

    // Correlation + RMS error vs reference (bf16 rope means not bit-exact, but a
    // correct decoder is near-identical: high correlation, tiny RMS).
    const n = @min(wav.len, ref_audio.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    for (0..n) |i| {
        const a: f64 = wav[i];
        const b: f64 = ref_audio[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        se += (a - b) * (a - b);
    }
    const corr = if (na > 0 and nb > 0) dot / (std.math.sqrt(na) * std.math.sqrt(nb)) else 0;
    const rms_err = std.math.sqrt(se / @as(f64, @floatFromInt(n)));
    std.debug.print("[tts-codec] samples got={d} ref={d}, corr={d:.5}, rms_err={d:.5}\n", .{ wav.len, ref_audio.len, corr, rms_err });
    try std.testing.expectEqual(ref_audio.len, wav.len);
    try std.testing.expect(corr > 0.99);
    try std.testing.expect(rms_err < 0.02);
}

test "convTUp: the polyphase matmul and overlap-add equal the causal conv_transpose1d it replaces" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]u32{ 2, 3, 4, 5, 8 }) |rate| {
        const L: c_int = 7;
        const cin: c_int = 6;
        const cout: c_int = 4;
        const k: c_int = @intCast(2 * rate);
        var xs: [7 * 6]f32 = undefined;
        for (&xs, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.7);
        const ws = try std.testing.allocator.alloc(f32, @intCast(cout * k * cin));
        defer std.testing.allocator.free(ws);
        for (ws, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.31) * 0.5;
        const bs = [_]f32{ 0.1, -0.2, 0.3, -0.4 };
        const x = mlx.mlx_array_new_data(&xs, &[_]c_int{ 1, L, cin }, 3, .float32);
        defer _ = mlx.mlx_array_free(x);
        const w = mlx.mlx_array_new_data(ws.ptr, &[_]c_int{ cout, k, cin }, 3, .float32); // [out, k, in]
        defer _ = mlx.mlx_array_free(w);
        const b = mlx.mlx_array_new_data(&bs, &[_]c_int{cout}, 1, .float32);
        defer _ = mlx.mlx_array_free(b);
        const want = try causalConvT1d(x, w, b, @intCast(k), rate, cout, s);
        defer _ = mlx.mlx_array_free(want);
        const poly_w = try oobleck.repackConvT1Weight(w, s);
        defer _ = mlx.mlx_array_free(poly_w);
        const got = try convTUp(x, poly_w, b, rate, s);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        var d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d);
        try mlx.check(mlx.mlx_subtract(&d, got, want, s));
        var ad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ad);
        try mlx.check(mlx.mlx_abs(&ad, d, s));
        var mx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mx);
        try mlx.check(mlx.mlx_max(&mx, ad, false, s));
        try mlx.check(mlx.mlx_array_eval(mx));
        var err: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&err, mx));
        try std.testing.expect(err < 1e-5);
    }
}

// The f16 decoder tracks the f32 one on a real pack: cos > 0.999, rms within 1%.
//   TTS_TEST_MODEL = model dir (any Qwen3-TTS checkpoint)
test "codec decoder: f16 blocks track the f32 decoder on a real pack" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    const codes = try m.generateCodes(&ids, 48, null, .{});
    defer allocator.free(codes);
    try std.testing.expect(codes.len > 4);
    codec_dt_override = .float32;
    var d32 = try loadCodecDecoder(io, allocator, s, model_dir);
    defer d32.deinit();
    codec_dt_override = null;
    var d16 = try loadCodecDecoder(io, allocator, s, model_dir);
    defer d16.deinit();
    try std.testing.expectEqual(mlx.mlx_dtype.float16, d16.dt);
    const want = try d32.decode(codes);
    defer allocator.free(want);
    const got = try d16.decode(codes);
    defer allocator.free(got);
    try std.testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    for (got, want) |g, w| {
        dot += @as(f64, g) * w;
        gg += @as(f64, g) * g;
        ww += @as(f64, w) * w;
    }
    const cos = dot / @sqrt(gg * ww);
    const ratio = @sqrt(gg / ww);
    std.debug.print("[tts-codec] f16 vs f32: cos={d:.6} rms_ratio={d:.4}\n", .{ cos, ratio });
    try std.testing.expect(cos > 0.999);
    try std.testing.expectApproxEqAbs(@as(f64, 1), ratio, 0.01);
}

// Speaker encoder (ECAPA-TDNN) parity vs the Python reference. Validates the
// mel-spectrogram + the full ECAPA forward: the Zig speaker embedding must be
// (near-)identical to mlx_audio's `extract_speaker_embedding(ref_audio)`. This
// is the correctness gate for zero-shot voice cloning.
//   TTS_TEST_MODEL = model dir; TTS_SPK_REF = ref audio f32; TTS_SPK_EMB = oracle [enc_dim] f32
test "speaker encoder (ECAPA-TDNN) matches the Python oracle" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const ref_path = std.mem.span(std.c.getenv("TTS_SPK_REF") orelse return error.SkipZigTest);
    const emb_path = std.mem.span(std.c.getenv("TTS_SPK_EMB") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const ref = try readF32File(io, allocator, ref_path);
    defer allocator.free(ref);
    const oracle = try readF32File(io, allocator, emb_path);
    defer allocator.free(oracle);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = try model_mod.loadWeights(io, allocator, model_dir);
    defer w.deinit();
    var enc = try SpeakerEncoder.load(allocator, &w, s);
    defer enc.deinit();

    // Optional: validate the (deterministic, f32) mel-spectrogram in isolation,
    // to separate a mel bug from bf16 ECAPA drift.
    if (std.c.getenv("TTS_SPK_MEL")) |mp| {
        const mel_oracle = try readF32File(io, allocator, std.mem.span(mp));
        defer allocator.free(mel_oracle);
        const mel = try melSpectrogram(allocator, ref, enc.mel_basis, enc.hann, s);
        defer _ = mlx.mlx_array_free(mel);
        _ = mlx.mlx_array_eval(mel);
        const md = mlx.mlx_array_data_float32(mel) orelse return error.NoData;
        const mn = mel_oracle.len;
        var mdot: f64 = 0;
        var mna: f64 = 0;
        var mnb: f64 = 0;
        var mmax: f64 = 0;
        for (0..mn) |i| {
            const a: f64 = md[i];
            const b: f64 = mel_oracle[i];
            mdot += a * b;
            mna += a * a;
            mnb += b * b;
            mmax = @max(mmax, @abs(a - b));
        }
        std.debug.print("[tts-mel] cos={d:.6} maxabs={d:.6} n={d}\n", .{ mdot / (std.math.sqrt(mna) * std.math.sqrt(mnb)), mmax, mn });
    }

    const emb = try enc.embed(ref);
    defer _ = mlx.mlx_array_free(emb);
    _ = mlx.mlx_array_eval(emb);
    const d = mlx.mlx_array_data_float32(emb) orelse return error.NoData;

    const n = oracle.len; // enc_dim (1024)
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var maxabs: f64 = 0;
    for (0..n) |i| {
        const a: f64 = d[i];
        const b: f64 = oracle[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        maxabs = @max(maxabs, @abs(a - b));
    }
    const cos = if (na > 0 and nb > 0) dot / (std.math.sqrt(na) * std.math.sqrt(nb)) else 0;
    std.debug.print("[tts-spk] cos={d:.6} maxabs={d:.6} got_norm={d:.4} ref_norm={d:.4}\n", .{ cos, maxabs, std.math.sqrt(na), std.math.sqrt(nb) });
    // cos > 0.998 is cloning-grade: speaker embeddings this aligned are the
    // SAME voice (verification systems treat cos > ~0.7 as same speaker). The
    // residual vs the reference is a deterministic ECAPA accumulation micro-
    // difference (the mel input is f32-exact), not a structural error.
    try std.testing.expect(cos > 0.998);
}

// End-to-end: text ids → talker+predictor → codec → WAV. Writes a real WAV for
// audible verification and asserts it's non-silent with the right length.
//   TTS_TEST_MODEL, TTS_INPUT_IDS, TTS_WAV_OUT (output path, optional)
test "end-to-end native TTS produces non-silent audio" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const ids_path = std.mem.span(std.c.getenv("TTS_INPUT_IDS") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const ids = try readI32File(io, allocator, ids_path);
    defer allocator.free(ids);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    var dec = try loadCodecDecoder(io, allocator, s, model_dir);
    defer dec.deinit();

    const codes = try m.generateCodes(ids, 256, null, .{});
    defer allocator.free(codes);
    try std.testing.expect(codes.len > 8);

    const wav_samples = try dec.decode(codes);
    defer allocator.free(wav_samples);

    try std.testing.expectEqual(codes.len * 1920, wav_samples.len);
    var peak: f32 = 0;
    for (wav_samples) |x| peak = @max(peak, @abs(x));
    std.debug.print("[tts-e2e] {d} frames → {d} samples ({d:.2}s), peak={d:.4}\n", .{ codes.len, wav_samples.len, @as(f32, @floatFromInt(wav_samples.len)) / 24000.0, peak });
    try std.testing.expect(peak > 0.02);

    if (std.c.getenv("TTS_WAV_OUT")) |out_c| {
        const bytes = try wav_mod.encodePcm16Mono(allocator, wav_samples, 24000);
        defer allocator.free(bytes);
        const out = std.mem.span(out_c);
        const f = try std.Io.Dir.createFileAbsolute(io, out, .{});
        defer f.close(io);
        var wb: [4096]u8 = undefined;
        var fw = f.writer(io, &wb);
        try fw.interface.writeAll(bytes);
        try fw.interface.flush();
        std.debug.print("[tts-e2e] wrote {s}\n", .{out});
    }
}

// Native text → WAV via the Synthesizer (tokenizer + talker + codec). Verifies
// buildInputIds reproduces the reference Qwen2 chat-template ids, then that a
// full WAV comes out. Gated on TTS_TEST_MODEL.
test "Synthesizer: native text to WAV" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // Qwen3-TTS ships vocab.json+merges.txt (slow format), not tokenizer.json.
    // loadTokenizer needs tokenizer.json — skip until the vocab/merges loader
    // lands (the Synthesizer API itself is exercised once a tokenizer is present).
    var synth = Synthesizer.load(io, allocator, s, model_dir) catch |e| {
        if (e == error.FileNotFound) return error.SkipZigTest;
        return e;
    };
    defer synth.deinit();

    // Native tokenization must match the HF AutoTokenizer ids for this text.
    const text = "Hello world, this is a test of the local text to speech engine.";
    const ids = try synth.buildInputIds(text);
    defer allocator.free(ids);
    const expected = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    std.debug.print("[tts-synth] built {d} ids (expected {d})\n", .{ ids.len, expected.len });
    try std.testing.expectEqualSlices(i32, &expected, ids);

    const wav = try synth.synthesizeWav(text, 256, null, .{});
    defer allocator.free(wav);
    try std.testing.expect(wav.len > 44 + 1000); // real audio, not just a header
    try std.testing.expectEqualSlices(u8, "RIFF", wav[0..4]);
    std.debug.print("[tts-synth] WAV {d} bytes ({d:.2}s)\n", .{ wav.len, @as(f32, @floatFromInt(wav.len - 44)) / 2.0 / 24000.0 });
}

// 8-bit quantized checkpoint (mlx-community/Qwen3-TTS-12Hz-*-Base-8bit):
// affine 8-bit talker + code-predictor linears (group_size 64), dense
// embeddings/norms/speaker-encoder/codec. The dense-bf16-only loader chokes on
// the packed uint32 weights — this is the red/green gate for TtsLinear.
//   TTS_QUANT_TEST_MODEL = 8-bit model dir
test "8-bit quantized checkpoint loads and produces non-silent audio" {
    const model_dir = std.mem.span(std.c.getenv("TTS_QUANT_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    m.cfg.temperature = 0.0; // greedy → deterministic

    // Pre-tokenized "Hello world, this is a test of the local text to speech
    // engine." in the reference chat-template shape (same ids the Synthesizer
    // test pins against HF AutoTokenizer).
    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    const codes = try m.generateCodes(&ids, 64, null, .{});
    defer allocator.free(codes);
    try std.testing.expect(codes.len > 4); // real speech, not an instant EOS
    for (codes) |frame| for (frame) |c| {
        try std.testing.expect(c < m.cfg.codec_vocab);
    };

    var dec = try loadCodecDecoder(io, allocator, s, model_dir);
    defer dec.deinit();
    const wav_samples = try dec.decode(codes);
    defer allocator.free(wav_samples);
    var peak: f32 = 0;
    for (wav_samples) |x| {
        try std.testing.expect(std.math.isFinite(x));
        peak = @max(peak, @abs(x));
    }
    std.debug.print("[tts-quant] {d} frames → {d} samples ({d:.2}s), peak={d:.4}\n", .{ codes.len, wav_samples.len, @as(f32, @floatFromInt(wav_samples.len)) / 24000.0, peak });
    try std.testing.expect(peak > 0.02); // non-silent
}

// Parity: the same greedy prompt + synthetic reference clip through the bf16
// and 8-bit builds. Quantization changes numerics (codes are NOT bit-exact),
// but coherent 8-bit speech tracks the bf16 reference in shape: similar
// duration, non-silent, and decoded RMS energy in the same band. A broken
// quant path (wrong bits/gs, missing zero-points) produces near-instant EOS,
// silence, or noise-floor output — all caught below.
//   TTS_PARITY_BF16 = bf16 model dir; TTS_PARITY_8BIT = 8-bit model dir
test "8-bit checkpoint parity vs bf16 (greedy, cloned voice)" {
    const bf16_dir = std.mem.span(std.c.getenv("TTS_PARITY_BF16") orelse return error.SkipZigTest);
    const q8_dir = std.mem.span(std.c.getenv("TTS_PARITY_8BIT") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };

    // Synthetic 1 s "voice-ish" reference clip: a 160 Hz fundamental with
    // harmonics and a slow AM envelope. Deterministic; the speaker encoder is
    // dense in BOTH builds so any output delta comes from the quantized talker.
    const ref = try allocator.alloc(f32, 24000);
    defer allocator.free(ref);
    for (ref, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 24000.0;
        const amp = 0.5 + 0.5 * @sin(2.0 * std.math.pi * 3.0 * t);
        x.* = amp * (0.30 * @sin(2.0 * std.math.pi * 160.0 * t) + 0.15 * @sin(2.0 * std.math.pi * 320.0 * t) + 0.08 * @sin(2.0 * std.math.pi * 480.0 * t));
    }

    const Result = struct { frames: usize, peak: f32, rms: f64, code0: [16]u32 };
    var results: [2]Result = undefined;
    for ([_][]const u8{ bf16_dir, q8_dir }, 0..) |dir, di| {
        var m = try loadModel(io, allocator, s, dir);
        defer m.deinit();
        m.cfg.temperature = 0.0;
        var spk: ?mlx.mlx_array = null;
        defer if (spk) |e| {
            _ = mlx.mlx_array_free(e);
        };
        if (m.speaker) |*sp| spk = try sp.embed(ref);
        const codes = try m.generateCodes(&ids, 128, null, .{ .speaker_embed = spk });
        defer allocator.free(codes);
        try std.testing.expect(codes.len > 4);

        var dec = try loadCodecDecoder(io, allocator, s, dir);
        defer dec.deinit();
        const wav = try dec.decode(codes);
        defer allocator.free(wav);
        var peak: f32 = 0;
        var se: f64 = 0;
        for (wav) |x| {
            peak = @max(peak, @abs(x));
            se += @as(f64, x) * @as(f64, x);
        }
        results[di] = .{
            .frames = codes.len,
            .peak = peak,
            .rms = std.math.sqrt(se / @as(f64, @floatFromInt(wav.len))),
            .code0 = codes[0],
        };
    }

    var f0_match: usize = 0;
    for (results[0].code0, results[1].code0) |a, b| {
        if (a == b) f0_match += 1;
    }
    const fa: f64 = @floatFromInt(results[0].frames);
    const fb: f64 = @floatFromInt(results[1].frames);
    const dur_ratio = fb / fa;
    const rms_ratio = results[1].rms / results[0].rms;
    std.debug.print("[tts-parity] bf16: {d} frames peak={d:.3} rms={d:.4} | 8bit: {d} frames peak={d:.3} rms={d:.4} | dur_ratio={d:.3} rms_ratio={d:.3} frame0 {d}/16\n", .{ results[0].frames, results[0].peak, results[0].rms, results[1].frames, results[1].peak, results[1].rms, dur_ratio, rms_ratio, f0_match });

    try std.testing.expect(results[0].peak > 0.02 and results[1].peak > 0.02); // both non-silent
    try std.testing.expect(dur_ratio > 0.8 and dur_ratio < 1.25); // similar duration (~20%)
    try std.testing.expect(rms_ratio > 0.5 and rms_ratio < 2.0); // same energy band
}

fn readF32File(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]f32 {
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    const bytes = try rs.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024));
    defer allocator.free(bytes);
    const n = bytes.len / 4;
    const out = try allocator.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. n * 4]);
    return out;
}

fn readI32File(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]i32 {
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    const bytes = try rs.interface.allocRemaining(allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(bytes);
    const n = bytes.len / 4;
    const out = try allocator.alloc(i32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. n * 4]);
    return out;
}

// ── Speaker-embedding cache (voice-clone path) tests ──
// The cache is a pure function of clip content: same clip ⇒ same embedding ⇒
// bit-identical wav. Hermetic tests cover the LRU mechanics with tiny arrays;
// the TTS_TEST_MODEL-gated test pins bit-identity + skipped re-embed on the
// real encoder.

fn spkTestArray(vals: []const f32) mlx.mlx_array {
    const shape = [_]c_int{ 1, @intCast(vals.len) };
    return mlx.mlx_array_new_data(vals.ptr, &shape, 2, .float32);
}

fn spkTestFirstVal(arr: mlx.mlx_array) !f32 {
    _ = mlx.mlx_array_eval(arr);
    const d = mlx.mlx_array_data_float32(arr) orelse return error.NoData;
    return d[0];
}

test "spk cache: miss, hit bit-identical, distinct key misses" {
    var cache = SpkEmbCache{};
    defer cache.deinit();
    try std.testing.expect(cache.get(0x1234) == null);
    const vals = [_]f32{ 1.5, -2.25, 0.0, 42.0 };
    cache.put(0x1234, spkTestArray(&vals));
    const hit = cache.get(0x1234) orelse return error.TestExpectedHit;
    defer _ = mlx.mlx_array_free(hit);
    _ = mlx.mlx_array_eval(hit);
    const d = mlx.mlx_array_data_float32(hit) orelse return error.NoData;
    for (vals, 0..) |v, i| try std.testing.expectEqual(v, d[i]);
    // A different key is a miss, never a wrong-voice hit.
    try std.testing.expect(cache.get(0x9999) == null);
}

test "spk cache: LRU eviction at capacity, recently-used survives" {
    var cache = SpkEmbCache{};
    defer cache.deinit();
    var h: u64 = 1;
    while (h <= SpkEmbCache.CAP) : (h += 1) {
        const v = [_]f32{@as(f32, @floatFromInt(h))};
        cache.put(h, spkTestArray(&v));
    }
    // Touch key 1 so key 2 is now least-recently-used.
    const touched = cache.get(1) orelse return error.TestExpectedHit;
    _ = mlx.mlx_array_free(touched);
    const v_new = [_]f32{99.0};
    cache.put(100, spkTestArray(&v_new));
    try std.testing.expect(cache.get(2) == null); // LRU evicted
    const survivor = cache.get(1) orelse return error.TestExpectedHit; // recently used survives
    _ = mlx.mlx_array_free(survivor);
    const newest = cache.get(100) orelse return error.TestExpectedHit;
    _ = mlx.mlx_array_free(newest);
}

test "spk cache: duplicate put keeps one entry, deinit frees populated cache" {
    var cache = SpkEmbCache{};
    const v1 = [_]f32{7.0};
    const v2 = [_]f32{8.0};
    cache.put(5, spkTestArray(&v1));
    cache.put(5, spkTestArray(&v2)); // same key: incoming freed, entry kept
    const hit = cache.get(5) orelse return error.TestExpectedHit;
    try std.testing.expectEqual(@as(f32, 7.0), try spkTestFirstVal(hit));
    _ = mlx.mlx_array_free(hit);
    cache.put(6, spkTestArray(&v2));
    cache.deinit(); // frees both live entries; double-free/leak would crash or trip the debug allocator
}

// The cached path must (a) not re-run the encoder on a hit (embed_calls
// counter), and (b) hand back an embedding bit-identical to the uncached one.
//   TTS_TEST_MODEL = model dir (any Qwen3-TTS -Base checkpoint)
test "spk cache: cached path skips encoder, bit-identical to uncached" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = try model_mod.loadWeights(io, allocator, model_dir);
    defer w.deinit();
    var enc = try SpeakerEncoder.load(allocator, &w, s);
    defer enc.deinit();

    // Synthetic deterministic 1 s clip (the 8-bit-parity test's recipe).
    const ref = try allocator.alloc(f32, 24000);
    defer allocator.free(ref);
    for (ref, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 24000.0;
        x.* = (0.5 + 0.5 * @sin(2.0 * std.math.pi * 3.0 * t)) * (0.30 * @sin(2.0 * std.math.pi * 160.0 * t) + 0.15 * @sin(2.0 * std.math.pi * 320.0 * t));
    }

    const uncached = try enc.embed(ref);
    defer _ = mlx.mlx_array_free(uncached);
    _ = mlx.mlx_array_eval(uncached);
    try std.testing.expectEqual(@as(u64, 1), enc.embed_calls);

    var cache = SpkEmbCache{};
    defer cache.deinit();
    const first = try resolveSpeakerEmbedding(&enc, &cache, ref);
    defer _ = mlx.mlx_array_free(first);
    try std.testing.expectEqual(@as(u64, 2), enc.embed_calls);
    const second = try resolveSpeakerEmbedding(&enc, &cache, ref);
    defer _ = mlx.mlx_array_free(second);
    // The hit must NOT have re-run the encoder.
    try std.testing.expectEqual(@as(u64, 2), enc.embed_calls);

    const du = mlx.mlx_array_data_float32(uncached) orelse return error.NoData;
    const d1 = mlx.mlx_array_data_float32(first) orelse return error.NoData;
    const d2 = mlx.mlx_array_data_float32(second) orelse return error.NoData;
    for (0..enc.enc_dim) |i| {
        try std.testing.expectEqual(du[i], d1[i]);
        try std.testing.expectEqual(du[i], d2[i]);
    }
}

test "spk cache: warm path embeds once, reports hit on the second warm" {
    // Pre-warm contract (docs/qwentts-cache.md): warm embeds + caches without
    // synthesizing; a later synthesis (or warm) of the SAME clip must be a
    // hit that never re-runs the encoder. Exercised through the same
    // resolveSpeakerEmbedding chokepoint warmSpeaker uses, so a divergence
    // between warm and synthesis keying is structurally impossible.
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = try model_mod.loadWeights(io, allocator, model_dir);
    defer w.deinit();
    var enc = try SpeakerEncoder.load(allocator, &w, s);
    defer enc.deinit();

    const ref = try allocator.alloc(f32, 24000);
    defer allocator.free(ref);
    for (ref, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 24000.0;
        x.* = (0.5 + 0.5 * @sin(2.0 * std.math.pi * 3.0 * t)) * (0.30 * @sin(2.0 * std.math.pi * 160.0 * t) + 0.15 * @sin(2.0 * std.math.pi * 320.0 * t));
    }

    var cache = SpkEmbCache{};
    defer cache.deinit();
    // Warm (miss): embeds once and caches.
    const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ref));
    try std.testing.expect(cache.get(hash) == null);
    const warm1 = try resolveSpeakerEmbedding(&enc, &cache, ref);
    _ = mlx.mlx_array_free(warm1);
    try std.testing.expectEqual(@as(u64, 1), enc.embed_calls);
    // The "synthesis" after the warm: pure hit, encoder untouched.
    const emb = try resolveSpeakerEmbedding(&enc, &cache, ref);
    _ = mlx.mlx_array_free(emb);
    try std.testing.expectEqual(@as(u64, 1), enc.embed_calls);
    // Probe get() the way warmSpeaker does: +1 ref that must be freed.
    if (cache.get(hash)) |hit| {
        _ = mlx.mlx_array_free(hit);
    } else return error.ExpectedHit;
}

// ── GPU-chained code-predictor tests ──
// The chain keeps all 16 per-frame samples on the GPU and reads them back in
// ONE sync. Bit-identity with the host loop is by construction — sampling was
// already pure mlx ops keyed by a host counter — and pinned here.

test "gpu predict: lazy sampling matches eager readback (greedy + stochastic)" {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const vals = [_]f32{ 0.1, 2.5, -1.0, 0.7, 2.4, -3.0, 0.2, 1.9 };
    const shape = [_]c_int{ 1, 1, 8 };
    const logits = mlx.mlx_array_new_data(&vals, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    // Greedy: lazy argmax read back == eager argmax.
    {
        var rng_a: u64 = 7;
        var rng_b: u64 = 7;
        const eager = try sampleToken(logits, 0.0, 0, &rng_a, s);
        const lazy = try sampleTokenLazy(logits, 0.0, 0, &rng_b, s);
        defer _ = mlx.mlx_array_free(lazy);
        try std.testing.expectEqual(eager, try readTokenId(lazy));
        try std.testing.expectEqual(rng_a, rng_b); // greedy draws nothing
    }
    // Stochastic: same counter start ⇒ same key ⇒ same token; counter advances
    // identically at BUILD time.
    {
        var rng_a: u64 = 42;
        var rng_b: u64 = 42;
        const eager = try sampleToken(logits, 0.9, 4, &rng_a, s);
        const lazy = try sampleTokenLazy(logits, 0.9, 4, &rng_b, s);
        defer _ = mlx.mlx_array_free(lazy);
        try std.testing.expectEqual(eager, try readTokenId(lazy));
        try std.testing.expectEqual(rng_a, rng_b);
    }
}

// Full generateCodes equivalence, GPU chain vs host loop, greedy AND
// stochastic. The seed lives in cfg so both runs draw identical keys.
//   TTS_TEST_MODEL = model dir (any Qwen3-TTS -Base checkpoint)
test "gpu predict: generateCodes byte-identical to host predictor loop" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();

    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    for ([_]f32{ 0.0, 0.9 }) |temp| {
        m.cfg.temperature = temp;
        // The host loop re-forwards the whole predictor sequence, so the exact comparison is the full re-forward
        // chain; the KV-cached steps are a banded class (their own test below).
        cp_cache_override = false;
        defer cp_cache_override = null;
        gpu_predict_override = false;
        const host_codes = try m.generateCodes(&ids, 48, null, .{});
        defer allocator.free(host_codes);
        gpu_predict_override = true;
        const gpu_codes = try m.generateCodes(&ids, 48, null, .{});
        defer allocator.free(gpu_codes);
        gpu_predict_override = null;
        try std.testing.expectEqual(host_codes.len, gpu_codes.len);
        for (host_codes, gpu_codes) |hc, gc| {
            try std.testing.expectEqualSlices(u32, &hc, &gc);
        }
        try std.testing.expect(host_codes.len > 4);
    }
}

// The pipelined frame loop (frame f+1 started before f is read) equals the one-sync-per-frame loop on the
// default KV-cached predictor, including the frame count at EOS or max_frames.
test "gpu predict: pipelined frame loop equals the unpipelined one" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();

    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    gpu_predict_override = true;
    defer gpu_predict_override = null;
    for ([_]f32{ 0.0, 0.9 }) |temp| for ([_]u32{ 48, 12 }) |max_frames| for ([_]f32{ 1.0, 1.05 }) |rep| {
        m.cfg.temperature = temp;
        m.cfg.rep_penalty = rep;
        pipeline_override = false;
        const serial = try m.generateCodes(&ids, max_frames, null, .{});
        defer allocator.free(serial);
        pipeline_override = null;
        const piped = try m.generateCodes(&ids, max_frames, null, .{});
        defer allocator.free(piped);
        try std.testing.expectEqual(serial.len, piped.len);
        for (serial, piped) |a, b| try std.testing.expectEqualSlices(u32, &a, &b);
        try std.testing.expect(serial.len > 4);
    };
}

test "gpu predict: pipelined grouped speech equals independent voices" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, a, s, model_dir);
    defer m.deinit();
    var ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    m.cfg.rep_penalty = 1.05;
    m.cfg.temperature = 0.9;
    const cap = 40;
    var expected: [max_lanes][][16]u32 = undefined;
    var prepared: usize = 0;
    defer for (expected[0..prepared]) |v| a.free(v);
    for (&expected, 0..) |*v, i| {
        ids[3] = @intCast(9707 + i);
        v.* = try m.generateCodes(&ids, cap, null, .{ .seed = 71 * i });
        prepared += 1;
    }
    for ([_]usize{ 2, max_lanes }) |width| {
        var base: usize = 0;
        while (base < max_lanes) : (base += width) {
            var lanes: [max_lanes]TtsModel.VoiceLane = undefined;
            var count: usize = 0;
            defer for (lanes[0..count]) |*l| l.deinit(a);
            for (lanes[0..width], base..) |*l, i| {
                ids[3] = @intCast(9707 + i);
                l.* = try TtsModel.VoiceLane.init(&m, &ids, .{ .seed = 71 * i });
                count += 1;
            }
            var batch = try TtsModel.VoiceBatch.init(&m);
            defer batch.deinit(a);
            var ptrs: [max_lanes]*TtsModel.VoiceLane = undefined;
            // Stagger every position, cycling through the group widths
            // and back down as earlier speakers leave.
            const delay: usize = if (width == max_lanes) 3 else 0;
            for (0..cap + (width - 1) * delay) |f| {
                var active: usize = 0;
                for (lanes[0..width], 0..) |*l, i| {
                    const start = i * delay;
                    if (l.done or f < start or f >= start + cap) continue;
                    ptrs[active] = l;
                    active += 1;
                }
                if (active != 0) _ = try batch.step(&m, ptrs[0..active]);
            }
            for (lanes[0..width], base..) |*l, i| {
                try l.accept(&m);
                try std.testing.expectEqual(expected[i].len, l.frames.items.len);
                for (expected[i], l.frames.items) |ref, got| try std.testing.expectEqualSlices(u32, &ref, &got);
            }
        }
    }
}

// ── Compiled predictor-chain tests ──

test "compiled chain: explicit-key sampling matches counter-key sampling" {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const vals = [_]f32{ 0.1, 2.5, -1.0, 0.7, 2.4, -3.0, 0.2, 1.9 };
    const shape = [_]c_int{ 1, 1, 8 };
    const logits = mlx.mlx_array_new_data(&vals, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var rng: u64 = 42;
    const via_counter = try sampleTokenLazy(logits, 0.9, 4, &rng, s);
    defer _ = mlx.mlx_array_free(via_counter);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 42));
    const via_key = try sampleTokenWithKeyLazy(logits, 0.9, 4, key, s);
    defer _ = mlx.mlx_array_free(via_key);
    try std.testing.expectEqual(try readTokenId(via_counter), try readTokenId(via_key));
}

// The compiled chain is NOT bit-identical to the lazy chain (mlx_compile's
// elementwise fusion changes intermediate rounding — the documented silu-geglu
// class), so the guard is a BAND: greedy codes must agree on the vast
// majority of positions and the frame counts must be close.
//   TTS_TEST_MODEL = model dir (any Qwen3-TTS -Base checkpoint)
test "compiled chain: greedy codes agree with the lazy chain within band" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    m.cfg.temperature = 0.0;

    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    gpu_predict_override = true;
    defer gpu_predict_override = null;
    cp_compile_override = false;
    const lazy_codes = try m.generateCodes(&ids, 48, null, .{});
    defer allocator.free(lazy_codes);
    cp_compile_override = true;
    const compiled_codes = try m.generateCodes(&ids, 48, null, .{});
    defer allocator.free(compiled_codes);
    cp_compile_override = null;
    try std.testing.expect(m.cp_chain_compiled != null); // compile must have ENGAGED

    try std.testing.expect(lazy_codes.len > 4);
    try std.testing.expect(compiled_codes.len > 4);
    // Frame counts within 20% of each other (near-tie flips can move EOS).
    const fl: f64 = @floatFromInt(lazy_codes.len);
    const fc: f64 = @floatFromInt(compiled_codes.len);
    try std.testing.expect(fc / fl > 0.8 and fc / fl < 1.25);
    // Code agreement over the shared prefix ≥ 90% of all 16 codebooks.
    const n = @min(lazy_codes.len, compiled_codes.len);
    var same: usize = 0;
    var total: usize = 0;
    for (0..n) |f| {
        for (0..16) |c| {
            total += 1;
            if (lazy_codes[f][c] == compiled_codes[f][c]) same += 1;
        }
    }
    const agree = @as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(total));
    std.debug.print("[cp-compile] code agreement {d:.4} over {d} frames\n", .{ agree, n });
    try std.testing.expect(agree > 0.9);
}

// Same band contract for the KV-cached predictor steps (reduction-order
// deviation vs the full re-forward — positions/rope/causal scope identical).
//   TTS_TEST_MODEL = model dir (any Qwen3-TTS -Base checkpoint)
test "cached predictor: greedy codes agree with full re-forward within band" {
    const model_dir = std.mem.span(std.c.getenv("TTS_TEST_MODEL") orelse return error.SkipZigTest);
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = try loadModel(io, allocator, s, model_dir);
    defer m.deinit();
    m.cfg.temperature = 0.0;

    const ids = [_]i32{ 151644, 77091, 198, 9707, 1879, 11, 419, 374, 264, 1273, 315, 279, 2205, 1467, 311, 8806, 4712, 13, 151645, 198, 151644, 77091, 198 };
    gpu_predict_override = true;
    defer gpu_predict_override = null;
    cp_compile_override = false;
    defer cp_compile_override = null;
    cp_cache_override = false;
    const full_codes = try m.generateCodes(&ids, 48, null, .{});
    defer allocator.free(full_codes);
    cp_cache_override = true;
    const cached_codes = try m.generateCodes(&ids, 48, null, .{});
    defer allocator.free(cached_codes);
    cp_cache_override = null;

    try std.testing.expect(full_codes.len > 4);
    try std.testing.expect(cached_codes.len > 4);
    const fl: f64 = @floatFromInt(full_codes.len);
    const fc: f64 = @floatFromInt(cached_codes.len);
    try std.testing.expect(fc / fl > 0.8 and fc / fl < 1.25);
    const n = @min(full_codes.len, cached_codes.len);
    var same: usize = 0;
    var total: usize = 0;
    for (0..n) |f| {
        for (0..16) |c| {
            total += 1;
            if (full_codes[f][c] == cached_codes[f][c]) same += 1;
        }
    }
    const agree = @as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(total));
    std.debug.print("[cp-cache] code agreement {d:.4} over {d} frames\n", .{ agree, n });
    try std.testing.expect(agree > 0.9);
}
test "parseCodecConfig: the published decoder_config is the default geometry; a broken one is a named error" {
    const a = std.testing.allocator;
    const published =
        \\{"decoder_config":{"latent_dim":1024,"codebook_dim":512,"decoder_dim":1536,"hidden_size":512,"num_hidden_layers":8,
        \\ "num_attention_heads":16,"num_key_value_heads":16,"head_dim":64,"intermediate_size":1024,"rms_norm_eps":1e-05,
        \\ "rope_theta":10000,"codebook_size":2048,"num_quantizers":16,"num_semantic_quantizers":1,"upsample_rates":[8,5,4,3],
        \\ "upsampling_ratios":[2,2]}}
    ;
    try std.testing.expectEqualDeep(CodecConfig{}, try parseCodecConfig(a, published));
    try std.testing.expectEqualDeep(CodecConfig{}, try parseCodecConfig(a, "{}"));
    try std.testing.expectError(error.BadCodecConfig, parseCodecConfig(a, "{\"decoder_config\":{\"upsample_rates\":[8,5]}}"));
    try std.testing.expectError(error.BadCodecConfig, parseCodecConfig(a, "{\"decoder_config\":{\"num_quantizers\":8}}"));
}

fn testQuantLinear(rows: c_int, cols: c_int, seed: u64, s: S) !TtsLinear {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_normal(&w, &[_]c_int{ rows, cols }, 2, .bfloat16, 0, 0.5, key, s));
    const none: mlx.mlx_array = .{ .ctx = null };
    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    var pv = parts;
    try mlx.check(mlx.mlx_quantize(&pv, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", none, s));
    var lin: TtsLinear = .{ .quantized = true, .w = .{ .ctx = null }, .bits = 8, .group_size = 64 };
    inline for (.{ &lin.w, &lin.scales, &lin.biases }, 0..) |dst, i| {
        dst.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(dst, pv, i));
    }
    return lin;
}

// The input can change precision across steps. Only f32 rows should reuse the
// converted coefficients, and the original bf16 rows must still be available.
test "qwen3_tts: reuse widened predictor coefficients without changing either precision" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var lin = try testQuantLinear(64, 128, 7, s);
    defer lin.deinit();
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    var cache: AffineCache = .{};
    defer cache.deinit();
    const x = try g.arange(0, 128, 1, .float32);
    const row = try g.reshape(x, &.{ 1, 1, 128 });
    const small = try g.astype(row, .bfloat16);
    var first: ?*anyopaque = null;
    for ([_]mlx.mlx_array{ row, small, row }) |input| {
        const want = try g.adopt(try lin.forward(input, s));
        const got = try g.adopt(try cache.forward(&lin, input, s));
        try std.testing.expectEqual(ops.dtype(want), ops.dtype(got));
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, got, want, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
        try std.testing.expect(cache.scales.ctx != null);
        if (first == null) first = cache.scales.ctx;
        try std.testing.expectEqual(first, cache.scales.ctx);
    }
}

test "fused rows: one matmul over q|k|v equals the three separate linears, bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var a = try testQuantLinear(64, 128, 1, s);
    defer a.deinit();
    var b = try testQuantLinear(32, 128, 2, s);
    defer b.deinit();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 3));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, 0, 1, key, s));

    const ya = try a.forward(x, s);
    defer _ = mlx.mlx_array_free(ya);
    const yb = try b.forward(x, s);
    defer _ = mlx.mlx_array_free(yb);
    const want = try concat(&.{ ya, yb }, 2, s);
    defer _ = mlx.mlx_array_free(want);

    var fused = (try fuseLinears(&.{ &a, &b }, s)).?;
    defer fused.deinit();
    const got = try fused.forward(x, s);
    defer _ = mlx.mlx_array_free(got);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, got, want, false, s));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    var ok = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, all));
    try std.testing.expect(ok);
    // The parts still read the same rows through their views.
    const ya2 = try a.forward(x, s);
    defer _ = mlx.mlx_array_free(ya2);
    try mlx.check(mlx.mlx_array_equal(&eq, ya2, ya, false, s));
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    try mlx.check(mlx.mlx_array_item_bool(&ok, all));
    try std.testing.expect(ok);
}

test "readIds reads i32 argmax and u32 token arrays alike" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const i32s = [_]i32{ 5, 7, 9 };
    const u32s = [_]u32{ 5, 7, 9 };
    const ai = mlx.mlx_array_new_data(&i32s, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(ai);
    const au = mlx.mlx_array_new_data(&u32s, &[_]c_int{3}, 1, .uint32);
    defer _ = mlx.mlx_array_free(au);
    try std.testing.expectEqual([3]u32{ 5, 7, 9 }, try readIds(ai, 3));
    try std.testing.expectEqual([3]u32{ 5, 7, 9 }, try readIds(au, 3));
}
