//! Format 1 speech-mlx exports have no model_type. Each carries a source ID and its own weight filename.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const pack = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "voice_assessment",
    .kind = .media,
    .claims = &.{},
    .gate_models = &.{ "zealerx/campplus-mlx", "zealerx/emotion2vec_plus_large-mlx", "zealerx/UTMOS22-strong-mlx" },
};
pub const modality: abi.Modality = .assessment;
pub const required_file = ""; // The marker varies by source. identify checks it before claiming the folder.

pub const labels = [_][]const u8{ "生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral", "其他/other", "难过/sad", "吃惊/surprised", "<unk>" };
pub const Kind = enum {
    campplus,
    emotion2vec,
    utmos,

    pub fn file(self: Kind) []const u8 {
        return switch (self) {
            .campplus => "campplus.safetensors",
            .emotion2vec => "emotion2vec.safetensors",
            .utmos => "utmos.safetensors",
        };
    }
};

pub fn identify(dir: *const abi.PackDir) ?Kind {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const cfg = pack.readJson(arena.allocator(), dir, "config.json") orelse return null;
    const format = pack.path(cfg, &.{"format"}) orelse return null;
    if (format != .integer or format.integer != 1) return null;
    const source = pack.path(cfg, &.{ "source", "repo" }) orelse return null;
    if (source != .string) return null;
    if (std.mem.eql(u8, source.string, "funasr/campplus") and dir.fileBytes(Kind.campplus.file()) != 0) return .campplus;
    if (std.mem.eql(u8, source.string, "emotion2vec/emotion2vec_plus_large") and dir.fileBytes(Kind.emotion2vec.file()) != 0) {
        const names = pack.path(cfg, &.{"labels"}) orelse return null;
        if (names != .array or names.array.items.len != labels.len) return null;
        for (names.array.items, labels) |n, label| if (n != .string or !std.mem.eql(u8, n.string, label)) return null;
        return .emotion2vec;
    }
    if (std.mem.eql(u8, source.string, "tarepan/SpeechMOS") and dir.fileBytes(Kind.utmos.file()) != 0) {
        const entry = pack.path(cfg, &.{ "source", "entry" }) orelse return null;
        if (entry == .string and std.mem.eql(u8, entry.string, "utmos22_strong")) return .utmos;
    }
    return null;
}

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    return if (model_type.len == 0 and identify(dir) != null) .by_marker else .no;
}

pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    const kind = identify(dir) orelse return 0;
    return dir.fileBytes(kind.file());
}

pub const max_seconds = 30;

/// Above the resident weights: 30 s makes 96k x 512 float samples at the first convolution,
/// and up to 16 x 1510 x 1510 attention biases in the encoder.
pub fn billRequest(dir: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    const kind = identify(dir) orelse return 0;
    const scratch: u64 = if (kind == .campplus) 1 << 30 else 2 << 30;
    return dir.fileBytes(kind.file()) +| scratch;
}

test "voice_assessment: a config and only its own completed sidecar claim a pack" {
    const fixtures = @import("../../sdk/testing/fixture.zig");
    const cases = [_]struct { kind: Kind, cfg: []const u8 }{
        .{ .kind = .campplus, .cfg = "{\"format\":1,\"source\":{\"repo\":\"funasr/campplus\"}}" },
        .{ .kind = .emotion2vec, .cfg =
        \\{"format":1,"source":{"repo":"emotion2vec/emotion2vec_plus_large"},"labels":["生气/angry","厌恶/disgusted","恐惧/fearful","开心/happy","中立/neutral","其他/other","难过/sad","吃惊/surprised","<unk>"]}
        },
        .{ .kind = .utmos, .cfg = "{\"format\":1,\"source\":{\"repo\":\"tarepan/SpeechMOS\",\"entry\":\"utmos22_strong\"}}" },
    };
    for (cases) |item| {
        for (cases) |other| {
            const mem: fixtures.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = item.cfg }, .{ .name = other.kind.file(), .bytes = "weights" } } };
            const dir = mem.packDir();
            try std.testing.expectEqual(if (item.kind == other.kind) item.kind else null, identify(&dir));
            const scratch: u64 = if (item.kind == .campplus) 1 << 30 else 2 << 30;
            const peak = if (item.kind == other.kind) scratch + "weights".len else 0;
            try std.testing.expectEqual(peak, billRequest(&dir, &.{}, .of("{}")));
        }
    }
}

test "voice_assessment: unrelated CAM++ file cannot reduce a transformer bill" {
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{
        .{ .name = "config.json", .bytes = "{\"format\":1,\"source\":{\"repo\":\"tarepan/SpeechMOS\",\"entry\":\"utmos22_strong\"}}" },
        .{ .name = "utmos.safetensors", .bytes = "utmos" },
        .{ .name = "campplus.safetensors", .bytes = "unrelated" },
    } };
    const dir = mem.packDir();
    try std.testing.expectEqual(Kind.utmos, identify(&dir));
    try std.testing.expectEqual(@as(u64, (2 << 30) + "utmos".len), billRequest(&dir, &.{}, .of("{}")));
}
