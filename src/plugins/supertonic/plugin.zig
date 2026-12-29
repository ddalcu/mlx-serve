//! Native Supertonic 3. The flow model generates a whole phrase at a time.
//! Streaming requests release each phrase before starting the next.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const job = @import("../../sdk/media/job.zig");
const wav = @import("../../sdk/media/wav.zig");
const Model = @import("model.zig").Model;
pub const config = @import("config.zig");
pub const plugin = config.plugin;
pub const conformanceFixture = @import("fixture.zig").make;
pub const table = abi.MediaTable{
    .name = .of(plugin.name),
    .claims = config.claims,
    .required_file = .of(config.required_file),
    .modality = config.modality,
    .caps = config.caps,
    .bill_load = config.billLoad,
    .bill_request = config.billRequest,
    .load = load,
    .unload = unload,
    .step = step,
    .encode = encode,
};
const a = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Engine = struct { model: Model, bytes: []u8 = &.{} };
fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = a.create(Engine) catch {
        out.* = .refuse(.failed, "Supertonic: out of memory");
        return null;
    };
    e.* = .{ .model = Model.init(ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch |err| {
        a.destroy(e);
        out.* = job.failure(err, "Supertonic model load failed");
        return null;
    } };
    return e;
}
fn unload(ptr: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    e.model.deinit();
    a.free(e.bytes);
    a.destroy(e);
}
const Progress = struct {
    p: *const abi.Progress,
    pub fn cancelled(self: Progress) bool {
        return self.p.boundary(self.p.ctx);
    }
};
fn language(code: []const u8) ?[]const u8 {
    var langs = std.mem.tokenizeScalar(u8, "ar bg cs da de el en es et fi fr hi hr hu id it ja ko lt lv nl pl pt ro ru sk sl sv tr uk vi", ' ');
    while (langs.next()) |lang| if (std.ascii.eqlIgnoreCase(code, lang)) return lang;
    return null;
}
// Prefer a sentence boundary, then whitespace, always cut between codepoints.
fn phrase(text: []const u8, live: bool) usize {
    var i: usize = 0;
    var space: usize = 0;
    var count: usize = 0;
    while (i < text.len and count < 140) : (count += 1) {
        const end = i + (std.unicode.utf8ByteSequenceLength(text[i]) catch unreachable);
        if (std.ascii.isWhitespace(text[i])) space = i;
        if ((live or count >= 90) and std.mem.indexOfScalar(u8, ".!?\n", text[i]) != null and (end == text.len or std.ascii.isWhitespace(text[end]))) return end;
        i = end;
    }
    return if (i < text.len and space != 0) space else i;
}

fn step(ptr: *anyopaque, r: *const abi.Request, p: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    a.free(e.bytes);
    e.bytes = &.{};
    var b = job.Body.parse(a, r.body.slice()) orelse return .refuse(.unsupported, "invalid JSON");
    defer b.deinit();
    var text = std.mem.trim(u8, b.str("input") orelse b.str("text") orelse "", " \n\t\r");
    if (text.len == 0 or (std.unicode.utf8CountCodepoints(text) catch 4097) > 4096) return .refuse(.unsupported, "expected 1 to 4096 UTF-8 characters");
    if (b.get("ref_audio") != null or b.flag("warm_only")) return .refuse(.unsupported, "Supertonic uses preset voices");
    if (b.str("instructions")) |s| if (s.len != 0) return .refuse(.unsupported, "Supertonic takes no 'instructions': pick a 'voice'");
    const lang = language(b.str("language") orelse "en") orelse return .refuse(.unsupported, "unsupported Supertonic language code");
    const name = b.str("voice") orelse "default";
    const voice = if (std.mem.eql(u8, name, "default")) "F1" else name;
    const speed: f32 = @floatCast(b.float("speed") orelse 1.05);
    if (!(speed >= 0.5 and speed <= 2)) return .refuse(.unsupported, "speed must be 0.5 to 2");
    const fmt = b.str("response_format") orelse "wav";
    const pcm = std.mem.eql(u8, fmt, "pcm");
    if (!pcm and !std.mem.eql(u8, fmt, "wav")) return .refuse(.unsupported, "expected wav or pcm");
    const emit = if (b.flag("stream") and p.size >= @sizeOf(abi.Progress)) p.pcm else null;
    const live = emit != null;
    // The host's live speech protocol advertises 24 kHz. Keep native WAVs at 44.1 kHz.
    const rate: u32 = if (pcm or live) 24000 else 44100;
    var samples: std.ArrayList(f32) = .empty;
    defer samples.deinit(a);
    var seed: u32 = @truncate(b.uint("seed") orelse 421);
    while (text.len != 0) {
        const n = phrase(text, live);
        const audio = e.model.synth(text[0..n], lang, voice, seed, speed, Progress{ .p = p }) catch |err| return switch (err) {
            error.Cancelled => job.client_left,
            error.EmptyText, error.TextTooLong, error.BadDuration => .refuse(.unsupported, "invalid Supertonic text or duration"),
            error.InvalidVoice => .refuse(.unsupported, "unknown Supertonic voice"),
            else => job.failure(err, "Supertonic synthesis failed"),
        };
        defer a.free(audio);
        if (!live) p.report(p.ctx, .{}, 0, 0);
        const result = if (rate == 44100) audio else wav.resampleSinc(a, audio, 44100, rate) catch return .refuse(.failed, "resampling failed");
        defer if (rate != 44100) a.free(result);
        if (emit) |send| {
            var buf: [3840]u8 = undefined;
            var rest: []const f32 = result;
            while (rest.len > 0) {
                // Widen the bounded sample count before doubling it for PCM16.
                const count: usize = @min(rest.len, buf.len / 2);
                const bytes = buf[0 .. count * @sizeOf(i16)];
                wav.writePcm16(bytes, rest[0..count]);
                if (!send(p.ctx, .of(bytes))) return job.client_left;
                rest = rest[count..];
            }
        }
        if (!(live and pcm)) samples.appendSlice(a, result) catch return .refuse(.failed, "out of memory");
        seed +%= 1;
        text = std.mem.trimStart(u8, text[n..], " \n\t\r");
    }
    if (!(live and pcm)) e.bytes = wav.encodePcm16Mono(a, samples.items, rate) catch |err| return job.failure(err, "WAV encoding failed");
    return .ok;
}
fn encode(ptr: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    if (e.bytes.len == 0) return .refuse(.failed, "no buffered audio");
    out.* = .of(e.bytes);
    return .ok;
}

test "supertonic: CPU fixture synthesizes a WAV and rejects unsupported voices and languages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(@This()).open(arena.allocator());
    defer pack.close();
    const body = "{\"input\":\"hello\",\"language\":\"ro\"}";
    const first = try arena.allocator().dupe(u8, (try pack.run(body)).ok);
    try std.testing.expect(first.len > 44);
    try std.testing.expectEqualSlices(u8, first, (try pack.run(body)).ok);
    try std.testing.expect((try pack.run("{\"input\":\"hello\",\"voice\":\"F7\"}")) == .refused);
    try std.testing.expect((try pack.run("{\"input\":\"hello\",\"language\":\"zz\"}")) == .refused);
    try std.testing.expect((try pack.run("{\"input\":\"hello\",\"instructions\":\"whisper\"}")) == .refused);
}

test "supertonic: sentence boundaries preserve Romanian Unicode" {
    const s = "Îți mulțumesc! Bună ziua.";
    try std.testing.expectEqualStrings("Îți mulțumesc!", s[0..phrase(s, true)]);
    try std.testing.expectEqual(s.len, phrase(s, false));
    try std.testing.expectEqualStrings("ro", language("RO").?);
    var long: [300]u8 = undefined;
    for (0..150) |i| @memcpy(long[2 * i ..][0..2], "ș");
    try std.testing.expectEqual(280, phrase(&long, false));
}
