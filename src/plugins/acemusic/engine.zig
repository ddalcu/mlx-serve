//! ACE-Music-V1-Flash end to end: the looped LM writes the plan and the 25 Hz music codes (`stages.zig`), the DiT
//! turns the codes and the two condition texts into latents (`dit.zig`), the decoder turns the latents into 48 kHz
//! stereo (`decoder.zig`), and the listening master makes the WAV (`output.zig`). The reference's defaults: the LM
//! and the DiT's two text towers 4-bit at load, loop depth 2, the decoder in FP16, 15 AB3 steps.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const pool = @import("../../mlx/pool.zig");
const progress_mod = @import("../../sdk/media/progress.zig");
const lm_mod = @import("lm.zig");
const dit_mod = @import("dit.zig");
const decoder_mod = @import("decoder.zig");
const stages = @import("stages.zig");
const output = @import("output.zig");
const log = @import("../../sdk/util/log.zig");

pub const WEIGHT_BITS = 4;
pub const LOOP_DEPTH = 2;

pub const MusicRequest = struct {
    caption: []const u8,
    lyrics: []const u8 = "",
    seed: u64 = 42,
    /// Null: the model chooses (30 to 600 s).
    duration_seconds: ?f64 = null,
    bpm: ?u32 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    vocal_language: []const u8 = "en",
    steps: u32 = 15,
    use_abc: bool = false,
    abc: ?[]const u8 = null,
};

pub const Song = struct {
    wav: []u8,
    abc: ?[]u8 = null,
};

pub const Engine = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    lm: *lm_mod.Lm,
    dit: *dit_mod.Dit,
    dec: decoder_mod.Decoder,

    /// `dir` is the pack root (the published repo as is).
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8) !*Engine {
        const cap = pool.Cap.lower(1 << 30);
        defer cap.restore();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const s = mlx.gpuStream();
        errdefer _ = mlx.mlx_stream_free(s);
        const lm = try lm_mod.Lm.load(io, a, try sub(&buf, dir, "lm"), WEIGHT_BITS, LOOP_DEPTH, s);
        errdefer lm.deinit();
        // The drafter is optional: a pack without `drafter/` samples one token a step.
        // The weights land last (a fetch renames them into place), so a half-fetched drafter is not read.
        if (std.Io.Dir.cwd().access(io, try sub(&buf, dir, "drafter/model.safetensors"), .{})) |_| {
            try lm.attachDrafter(io, try sub(&buf, dir, "drafter"), WEIGHT_BITS);
        } else |_| {}
        const dit = try dit_mod.Dit.load(io, a, try sub(&buf, dir, "dit"), WEIGHT_BITS, s);
        errdefer dit.deinit();
        if (dit.codes != lm.music_tokens) return error.MusicVocabularyMismatch;
        var dec = try decoder_mod.Decoder.load(a, try sub(&buf, dir, "decoder"), .float16, s);
        errdefer dec.deinit();
        const e = try a.create(Engine);
        e.* = .{ .a = a, .s = s, .lm = lm, .dit = dit, .dec = dec };
        return e;
    }

    fn sub(buf: []u8, dir: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ dir, name });
    }

    pub fn deinit(e: *Engine) void {
        e.dec.deinit();
        e.dit.deinit();
        e.lm.deinit();
        _ = mlx.mlx_stream_free(e.s);
        e.a.destroy(e);
    }

    const Report = struct {
        p: progress_mod.Progress,
        dit_total: u32,
        chunks: u32 = 0,

        fn lm(ctx: ?*anyopaque, stage: []const u8, done: u32, total: u32) anyerror!void {
            const r: *Report = @ptrCast(@alignCast(ctx.?));
            r.p.emit(stage, done, total);
            if (r.p.boundary()) return error.Cancelled;
        }

        fn dit(ctx: ?*anyopaque, done: u32, total: u32) anyerror!void {
            const r: *Report = @ptrCast(@alignCast(ctx.?));
            r.p.emit("diffusion", done, total);
            if (r.p.boundary()) return error.Cancelled;
        }

        fn decode(ctx: ?*anyopaque, done: u32, total: u32) anyerror!void {
            const r: *Report = @ptrCast(@alignCast(ctx.?));
            r.chunks = total;
            r.p.emit("decode", done, total);
            if (r.p.boundary()) return error.Cancelled;
        }
    };

    /// The song as the reference's listening WAV (24-bit stereo, 48 kHz) plus optional ABC score (owned by `a`).
    pub fn generate(e: *Engine, a: std.mem.Allocator, req: MusicRequest, progress: progress_mod.Progress) !Song {
        const cap = pool.Cap.lower(2 << 30);
        defer cap.restore();
        var report: Report = .{ .p = progress, .dit_total = req.steps };
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = now(io);
        var song = try stages.compose(e.lm, a, .{
            .caption = req.caption,
            .lyrics = req.lyrics,
            .seed = req.seed,
            .duration = req.duration_seconds,
            .bpm = req.bpm,
            .keyscale = req.keyscale,
            .timesignature = req.timesignature,
            .vocal_language = req.vocal_language,
            .use_abc = req.use_abc,
            .score = req.abc,
        }, .{ .ctx = &report, .step = Report.lm });
        defer song.deinit(a);
        const t_music = now(io);
        const latent = try e.dit.generate(a, song.codes, song.caption, song.lyrics, req.seed, req.steps, .{ .ctx = &report, .step = Report.dit });
        defer a.free(latent);
        const t_dit = now(io);
        const pcm = try e.dec.decode(a, latent, .{ .ctx = &report, .step = Report.decode });
        defer a.free(pcm);
        const t_dec = now(io);
        // The master is CPU-only: off the inference thread, so chat keeps it.
        const wav = try progress_mod.offload(output.listeningWav, .{ a, pcm });
        errdefer a.free(wav);
        const abc_out: ?[]u8 = if (song.abc) |t| try a.dupe(u8, t) else null;
        const t_end = now(io);
        const music_ms = ms(t_music - t0) - ms(song.plan_ns) - ms(song.abc_ns);
        const music_rate = @as(f64, @floatFromInt(song.codes.len)) * 1000.0 / @max(music_ms, 1e-3);
        var abc_buf: [64]u8 = undefined;
        const abc_field = if (song.abc_tokens > 0 or song.abc_ns > 0)
            std.fmt.bufPrint(&abc_buf, "abc {d} tok {d:.0} ms, ", .{ song.abc_tokens, ms(song.abc_ns) }) catch ""
        else
            "";
        log.info("[acemusic] timing: plan {d} tok {d:.0} ms, {s}music {d} tok {d:.1} tok/s, dit {d} evals {d:.0} ms, decode {d} chunks {d:.0} ms, master {d:.0} ms, total {d:.0} ms\n", .{
            song.plan_tokens, ms(song.plan_ns), abc_field, song.codes.len, music_rate, req.steps + 1, ms(t_dit - t_music),
            report.chunks,    ms(t_dec - t_dit), ms(t_end - t_dec), ms(t_end - t0),
        });
        return .{ .wav = wav, .abc = abc_out };
    }

    fn now(io: std.Io) u64 {
        return @intCast(std.Io.Timestamp.now(io, .awake).toNanoseconds());
    }

    fn ms(ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1e6;
    }
};
