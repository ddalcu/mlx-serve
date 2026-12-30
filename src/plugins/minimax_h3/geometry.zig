//! MiniMax-H3's geometry and the request arithmetic its bills share with the forward, MLX-free: the frame ladder,
//! the DiT / text-encoder / video-VAE geometry, the speed recipe.

const std = @import("std");
const env = @import("../../env.zig");
const pool_rule = @import("../../sdk/media/pool.zig");

pub const FPS: u32 = 24;
/// A request's canvas when it names none: the trained 1344x768 (the largest
/// landscape under the 768x1344 area cap).
pub const DEFAULT_CANVAS: Canvas = .{ .w = 1344, .h = 768 };
pub const DEFAULT_FRAMES: u32 = 56;
pub const AUDIO_LATENT_FPS: u32 = 40;
/// Spatial compression: VAE 16x, then the DiT's 2x2 patch → 32x effective.
pub const VAE_SPATIAL: u32 = 16;
pub const PATCH_H: u32 = 2;
pub const PATCH_W: u32 = 2;
/// The video VAE's ratios (16x spatial, 4x temporal).
pub const VAE_RATIO: u32 = 16;
pub const VAE_RATIO_T: u32 = 4;
/// The video VAE works in 17-frame clips and 256-px spatial tiles; the encoder's widest activation is 128 f32 channels.
pub const VAE_CLIP: u32 = 17;
pub const HISTORY_T: u32 = (VAE_CLIP + VAE_RATIO_T - 1) / VAE_RATIO_T;
// Include the shared frame in the recorded context. Eighteen frames span exactly thirty hops.
pub const HISTORY_AUDIO_T: u32 = @divExact((VAE_CLIP + 1) * AUDIO_LATENT_FPS, FPS);
pub const VAE_TILE: u32 = 256;
const ENC_WIDE_BYTES: u64 = 128 * 4;
/// Copies of that widest activation one encoder tile pass holds at its peak. A smaller tile holds less, so the full
/// tile bounds every canvas.
pub const ENC_PASS_COPIES: u64 = 28;

/// The peak of one encoder tile pass above what the encode already holds.
pub fn encodePassBytes() u64 {
    return ENC_PASS_COPIES * VAE_TILE * VAE_TILE * VAE_CLIP * ENC_WIDE_BYTES;
}

/// The pool an encode runs under: room for what one tile pass frees and the next allocates again, as much of it as
/// `headroom` holds. MLX hands a cached buffer only to a request of about its size, so that takes twice the pass's peak.
pub fn encodeLiftBytes(total_ram: u64, headroom: u64) u64 {
    return pool_rule.liftBytes(2 * encodePassBytes(), total_ram, headroom);
}

/// The whole-clip f32 copies an encode holds beside its passes: the pixels, the encoder's input and its padded clips.
pub fn encodeClipBytes(width: u32, height: u32, frames: u32) u64 {
    const padded: u64 = (@as(u64, frames) + VAE_CLIP - 1) / VAE_CLIP * VAE_CLIP;
    return 4 * padded * width * height * 3 * 4;
}

/// Snap UP to the model's 17k+5 grid. 40 -> 56, 200 -> 209, 363 -> 379.
pub fn alignFrameCount(n: u32) u32 {
    // Saturates near the u32 limit, where no ladder rung exists; the transport cap refuses it.
    return n +| (22 - n % 17) % 17;
}

/// Latent frames for an aligned source-frame count.
pub fn videoLatentT(frame_count: u32) u32 {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

pub const TemporalShape = struct { frame_count: u32, latent_t: u32, audio_t: u32 };

/// Aligned frame count + its latent-frame and audio-latent counts.
pub fn temporalShape(length: u32) TemporalShape {
    // 2^24 frames is past what the transport cap admits at any canvas, and keeps audio_t in range.
    const frame_count = alignFrameCount(std.math.clamp(length, 5, 1 << 24));
    const fc: f64 = @floatFromInt(frame_count);
    // audio_t = round(frame_count / 24 * 40) = round(frame_count * 5 / 3). The
    // reference uses Python's banker's rounding, but frame_count*5/3 can only
    // have fraction 0, 1/3 or 2/3 — never exactly 1/2 — so the two agree and
    // plain rounding is safe here. adaptCanvas is NOT so lucky; see below.
    const audio_t = @round(fc / @as(f64, @floatFromInt(FPS)) * @as(f64, @floatFromInt(AUDIO_LATENT_FPS)));
    return .{
        .frame_count = frame_count,
        .latent_t = videoLatentT(frame_count),
        .audio_t = @intFromFloat(audio_t),
    };
}

pub const CANVAS_MULTIPLE: u32 = 32;
pub const BASE_SHORT_EDGE: u32 = 768;
pub const MAX_PIXELS: u32 = 768 * 1344;
pub const MAX_REF_IMAGES: usize = 9;
pub const MAX_REF_VIDEOS: usize = 3;
pub const MAX_REF_AUDIOS: usize = 3;
pub const MAX_REF_TOTAL: usize = 12;
pub const MIN_REF_VIDEO_FRAMES: u32 = 5;

pub const Canvas = struct { w: u32, h: u32 };

/// Spatial DiT tokens per video frame on an aligned `(width, height)` canvas.
pub fn gridRows(width: u32, height: u32) u64 {
    return @as(u64, height / (VAE_SPATIAL * PATCH_H)) * @as(u64, width / (VAE_SPATIAL * PATCH_W));
}

/// Snap DOWN to the model's `17k + 5` ladder (0 below the 5-frame floor).
pub fn alignRefFrameCount(n: u32) u32 {
    if (n < 5) return 0;
    var v = n;
    while (v % 17 != 5) v -= 1;
    return v;
}

/// Continuation clip frames carried from window `w` to `w + 1` in REF2VA chains:
/// 5 on 5-frame runs, 22 (one 17k+5 rung) on longer runs so tail latent slicing stays aligned.
pub fn chainTailFrames(window_frames: u32) u32 {
    return @max(alignRefFrameCount(@min(window_frames, 22)), MIN_REF_VIDEO_FRAMES);
}

/// Python half-to-even rounding for non-negative inputs so 32-px snapping matches `nom_w / 32 = .5`.
pub fn roundHalfEven(x: f64) f64 {
    const fl = @floor(x);
    const frac = x - fl;
    if (frac > 0.5) return fl + 1;
    if (frac < 0.5) return fl;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1;
}

pub fn snap32(v: f64) u32 {
    const m: f64 = @floatFromInt(CANVAS_MULTIPLE);
    const r = roundHalfEven(v / m) * m;
    return @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(r)));
}

/// 768-short-edge canvas under the 768*1344 area cap, each axis rounded to 32.
pub fn adaptCanvas(w: u32, h: u32) Canvas {
    const fw: f64 = @floatFromInt(w);
    const fh: f64 = @floatFromInt(h);
    const ratio = fw / fh;
    const base: f64 = @floatFromInt(BASE_SHORT_EDGE);
    var nom_w: f64 = if (ratio >= 1.0) base * ratio else base;
    var nom_h: f64 = if (ratio >= 1.0) base else base / ratio;

    const cap: f64 = @floatFromInt(MAX_PIXELS);
    if (nom_w * nom_h > cap) {
        const s = @sqrt(cap / (nom_w * nom_h));
        nom_w *= s;
        nom_h *= s;
    }
    const m: f64 = @floatFromInt(CANVAS_MULTIPLE);
    return .{
        .w = @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(roundHalfEven(nom_w / m) * m))),
        .h = @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(roundHalfEven(nom_h / m) * m))),
    };
}

/// Reference video canvas: caps down past 768*1344 via `adaptCanvas`, never upscales smaller inputs.
pub fn refVideoCanvas(w: u32, h: u32) Canvas {
    const c = adaptCanvas(w, h);
    if (w * h < c.w * c.h) {
        return .{ .w = snap32(@floatFromInt(w)), .h = snap32(@floatFromInt(h)) };
    }
    return c;
}

pub const Config = struct {
    hidden_size: u32 = 5376,
    num_layers: u32 = 50,
    token_refiner_num_layers: u32 = 2,
    num_attention_heads: u32 = 56,
    attention_head_dim: u32 = 128,
    ffn_hidden_size: u32 = 14336,
    latents_dim: u32 = 24,
    audio_latents_dim: u32 = 32,
    text_dim: u32 = 5120,
    timestep_input_dim: u32 = 256,
    time_embed_hidden_size: u32 = 5376,
    time_embed_dim: u32 = 2688,
    rope_inv_freq_len: u32 = 16,
    norm_eps: f32 = 1e-5,
    qk_norm_eps: f32 = 1e-5,
    final_norm_eps: f32 = 1e-5,
    /// A two-time (HyperFlow) DiT's mix of its endpoint embedding: `temb = te(t) + gate * (ee(r) - te(t))`; 0 = one time.
    two_time_gate: f32 = 0,

    pub fn innerDim(self: Config) u32 {
        return self.num_attention_heads * self.attention_head_dim;
    }
    /// Rotary width: 3 axes x inv_freq_len, doubled by the split-half pairing.
    /// 96 of head_dim 128 — the remaining 32 dims per head pass through.
    pub fn rotDim(self: Config) u32 {
        return self.rope_inv_freq_len * 3 * 2;
    }
    pub fn videoPatchDim(self: Config) u32 {
        return self.latents_dim * PATCH_H * PATCH_W;
    }
};

pub const TeConfig = struct {
    hidden: c_int = 5120,
    heads: c_int = 64,
    kv_heads: c_int = 8,
    head_dim: c_int = 128,
    intermediate: c_int = 25600,
    layers: u32 = 50,
    theta: f64 = 5_000_000.0,
    eps: f32 = 1e-6,
};

/// The pack's geometry (`config.json`'s `transformer`, `text_encoder` and `video_vae` sections; the published values
/// where a key is absent).
pub const Geometry = struct {
    dit: Config = .{},
    te: TeConfig = .{},
    vae: DecCfg = .{},
    /// A two-time few-step DiT's schedule (`config.json` `two_time`); null for the base model.
    two_time: ?TwoTime = null,
};

/// A two-time DiT's trained schedules: raw (unshifted) sigma grids by step count, each shifted per modality when
/// sampled, and the step count a request without `steps` runs.
pub const TwoTime = struct {
    default_steps: u32,
    grids: [MAX_GRIDS][MAX_STEPS + 1]f64 = undefined,
    steps: [MAX_GRIDS]u32 = undefined,
    n_grids: u32 = 0,

    pub const MAX_GRIDS = 8;
    pub const MAX_STEPS = 32;

    /// The raw grid for `steps` forwards (`steps + 1` points from 1 to 0), or null when none was trained.
    pub fn grid(self: *const TwoTime, steps: u32) ?[]const f64 {
        for (self.steps[0..self.n_grids], 0..) |n, i| if (n == steps) return self.grids[i][0 .. n + 1];
        return null;
    }

    /// `sigma_grids` maps a step count to its grid; a grid that does not fall from 1 to 0, or a default without one,
    /// is refused.
    pub fn parse(o: std.json.ObjectMap) error{BadPackConfig}!TwoTime {
        const d = o.get("default_steps") orelse return error.BadPackConfig;
        const g = o.get("sigma_grids") orelse return error.BadPackConfig;
        if (d != .integer or d.integer < 1 or d.integer > MAX_STEPS or g != .object) return error.BadPackConfig;
        var tt = TwoTime{ .default_steps = @intCast(d.integer) };
        var it = g.object.iterator();
        while (it.next()) |e| {
            const n = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch return error.BadPackConfig;
            const pts = e.value_ptr.*;
            if (n < 1 or n > MAX_STEPS or tt.n_grids == MAX_GRIDS or pts != .array or pts.array.items.len != n + 1) return error.BadPackConfig;
            const row = &tt.grids[tt.n_grids];
            for (pts.array.items, 0..) |v, i| {
                row[i] = switch (v) {
                    .float => |f| f,
                    .integer => |x| @floatFromInt(x),
                    else => return error.BadPackConfig,
                };
                if (i > 0 and !(row[i] < row[i - 1])) return error.BadPackConfig;
            }
            if (row[0] != 1.0 or row[n] != 0.0) return error.BadPackConfig;
            tt.steps[tt.n_grids] = n;
            tt.n_grids += 1;
        }
        if (tt.grid(tt.default_steps) == null) return error.BadPackConfig;
        return tt;
    }
};

pub const SpeedConfig = struct { step_cache: f64, bcast_k: u32 };

/// The eyeball verdict on the same-seed capstone pair made the
/// fast recipe (velocity cache 0.05 + attention broadcast k=2 — 2.83x at the
/// trained config) DEFAULT-ON, with `"fast": false` on the request as the
/// off switch for final renders ("non fast just a smidge better").
///
/// Turbo and the fast recipe are ALTERNATIVES, not a stack: at 4-8 steps the
/// velocity cache's slow-drift premise is false (every step is a giant leap)
/// and the broadcast gates cover most of the schedule anyway, so `turbo`
/// forces both off regardless of `fast`.
/// A PDD student is `distilled` the same way.
pub fn resolveSpeed(fast: ?bool, distilled: bool) SpeedConfig {
    const want_fast = !distilled and (fast orelse true);
    return .{
        .step_cache = if (want_fast) 0.05 else 0,
        .bcast_k = if (want_fast) 2 else 0,
    };
}

/// A registered variable's value; unset and empty both read as null.
pub fn envStr(comptime name: []const u8) ?[]const u8 {
    const raw = env.named(name) orelse return null;
    const slice = std.mem.sliceTo(raw, 0);
    return if (slice.len == 0) null else slice;
}

/// Decoder geometry (ViT3DDecoder defaults, confirmed against the checkpoint).
pub const DecCfg = struct {
    layers: u32 = 36,
    heads: u32 = 32,
    head_dim: u32 = 64,
    in_channels: u32 = 24,
    out_channels: u32 = 3,
    patch_size: u32 = VAE_RATIO,
    patch_size_t: u32 = VAE_RATIO_T,
    rope_theta: f64 = 100.0,
    rope_dim_ratio: f64 = 0.75,
    /// (t, h, w) for the video decoder; the image decoder's 2D ViT ropes (h, w) only.
    rope_axes: u32 = 3,
    num_register_tokens: u32 = 4,
    eps: f32 = 1e-5,
    /// The blocks multiply and attend in bf16, whatever the stream's dtype.
    bf16_blocks: bool = false,

    /// MiniMax-H3-Image's 2D ViT decoder (`AutoencoderKLMiniMaxH3Image`).
    pub const image: DecCfg = .{ .layers = 24, .heads = 16, .head_dim = 64, .patch_size_t = 1, .rope_dim_ratio = 0.5, .rope_axes = 2 };

    pub fn dim(self: DecCfg) u32 {
        return self.heads * self.head_dim;
    }
    /// RotaryEmbeddingND(dim_head * rope_dim_ratio) over `rope_axes` axes: the inv_freq
    /// arange step is 2*n_dim/dim, so the count is ceil(dim / (2*n_dim)).
    pub fn ropeFreqs(self: DecCfg) u32 {
        const rd: u32 = @intFromFloat(@as(f64, @floatFromInt(self.head_dim)) * self.rope_dim_ratio);
        return (rd + 2 * self.rope_axes - 1) / (2 * self.rope_axes);
    }
    /// Rotated width per head: axes x freqs x 2 (split-half pairing).
    pub fn rotDim(self: DecCfg) u32 {
        return self.ropeFreqs() * self.rope_axes * 2;
    }
    pub fn outPatchDim(self: DecCfg) u32 {
        return self.out_channels * self.patch_size_t * self.patch_size * self.patch_size;
    }
};

// ── tests ──

test "h3 encode lift: twice the tile pass where the headroom holds it, less where not, never on a small-RAM Mac" {
    const GB: u64 = 1 << 30;
    try std.testing.expectEqual(2 * encodePassBytes(), encodeLiftBytes(36 * GB, 200 * GB));
    try std.testing.expectEqual(5 * GB, encodeLiftBytes(36 * GB, 5 * GB));
    try std.testing.expectEqual(@as(u64, 0), encodeLiftBytes(16 * GB, 200 * GB));
}

test "h3 geometry: chainTailFrames and refVideoCanvas keep ladder and area invariants" {
    try std.testing.expectEqual(@as(u32, 5), chainTailFrames(5));
    try std.testing.expectEqual(@as(u32, 22), chainTailFrames(22));
    try std.testing.expectEqual(@as(u32, 22), chainTailFrames(56));
    try std.testing.expectEqual(@as(u32, 22), chainTailFrames(124));
    try std.testing.expectEqual(Canvas{ .w = 64, .h = 64 }, refVideoCanvas(64, 64));
    try std.testing.expectEqual(Canvas{ .w = 960, .h = 544 }, refVideoCanvas(960, 544));
    const large = refVideoCanvas(1280, 1024);
    try std.testing.expect(large.w * large.h <= MAX_PIXELS);
}
