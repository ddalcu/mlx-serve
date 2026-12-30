//! dots.tts.edit's converted bundle (the plain TTS sibling has the same model_type).
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/plugin.zig");

pub const model_types = [_][]const u8{"dots_tts"};
pub const plugin = sdk.Plugin{
    .name = "dots_tts_edit",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"zealerx/dots.tts.edit-mlx"},
};
pub const modality: abi.Modality = .audio;
pub const required_file = "source.json";
const edit_repo = "dots-studio/dots.tts.edit";

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    if (!std.mem.eql(u8, model_type.slice(), model_types[0])) return .no;
    return if (@import("../../sdk/media/pack_claims.zig").jsonStringIs(dir, required_file, &.{"repo"}, edit_repo)) .by_marker else .no;
}

pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true } };
}

// The LM keeps its storage dtype. The rest loads in float32, as do affine projections
// (at most 16 values per packed uint32). Include the original files while promoting.
fn residentBytes(dir: *const abi.PackDir, file: Text) u64 {
    const bytes = dir.fileBytes(file);
    if (bytes == 0) return 0;
    const ceiling = bytes *| 17;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const buf = a.alloc(u8, 1 << 20) catch return ceiling;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(file), buf.ptr, buf.len, &len).isOk()) return ceiling;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, buf[0..len], .{}) catch return ceiling;
    if (parsed != .object) return ceiling;
    var size = bytes;
    var it = parsed.object.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (entry.value_ptr.* != .object) return ceiling;
        const obj = entry.value_ptr.object;
        const dtype = obj.get("dtype") orelse return ceiling;
        if (dtype != .string) return ceiling;
        const affine = std.mem.eql(u8, dtype.string, "U32");
        if (!affine and (std.mem.startsWith(u8, key, "llm.model.") or std.mem.eql(u8, dtype.string, "F32"))) continue;
        const offsets = obj.get("data_offsets") orelse return ceiling;
        if (offsets != .array or offsets.array.items.len != 2) return ceiling;
        const ends = offsets.array.items;
        if (ends[0] != .integer or ends[1] != .integer or ends[0].integer < 0 or ends[1].integer < ends[0].integer) return ceiling;
        const n: u64 = @intCast(ends[1].integer - ends[0].integer);
        size +|= if (affine) n *| 16 else n;
    }
    return size;
}

pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return residentBytes(dir, "core.safetensors") +| dir.fileBytes("speaker.safetensors") +| residentBytes(dir, "vocoder.safetensors");
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return billLoad(dir, m) +| (6 << 30);
}

const Text = []const u8;
const Stack = struct {
    num_layers: u32,
    num_heads: i32,
    hidden_size: i32,
    ffn_hidden_size: i32,
    modulation: bool,
    qkv_bias: bool = false,
    rotary_theta: f32 = 10000,
    fn valid(s: Stack) bool {
        return s.num_layers > 0 and s.num_layers <= 32 and s.num_heads > 0 and s.hidden_size >= 8 and s.hidden_size <= 2048 and
            s.num_heads <= 128 and @mod(s.hidden_size, s.num_heads * 2) == 0 and s.ffn_hidden_size > 0 and s.ffn_hidden_size <= 8192 and !s.qkv_bias and s.rotary_theta == 10000;
    }
};
const Root = struct {
    model_type: Text,
    latent_dim: i32,
    patch_size: i32,
    campplus_embedding_size: i32,
    PatchEncoder: Stack,
    DiT: Stack,
    vocoder: struct { sample_rate: i32, upsample_rates: [6]i32, downsample_rates: [6]i32, upsample_initial_channel: i32, downsample_channels: [7]i32, mi_num_layers: u32 },
};
const Lm = struct {
    model_type: Text,
    vocab_size: i32,
    hidden_size: i32,
    num_hidden_layers: u32,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    intermediate_size: i32,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1e6,
    rope_traditional: bool = false,
};
pub const rates = [_]i32{ 10, 6, 4, 2, 2, 2 };

pub const Config = struct {
    root: Root,
    lm: Lm,

    pub fn read(a: std.mem.Allocator, dir: *const abi.PackDir) !Config {
        const source = try parse(struct { repo: Text }, a, dir, "source.json");
        const r = try parse(Root, a, dir, "config.json");
        const l = try parse(Lm, a, dir, "llm_config.json");
        const v = r.vocoder;
        if (!std.mem.eql(u8, source.repo, edit_repo) or !std.mem.eql(u8, r.model_type, "dots_tts") or
            !std.mem.eql(u8, l.model_type, "qwen2") or r.patch_size != 4 or r.latent_dim != 128 or r.campplus_embedding_size != 512 or
            !r.PatchEncoder.valid() or !r.DiT.valid() or r.PatchEncoder.modulation or !r.DiT.modulation or
            l.vocab_size < 1 or l.vocab_size > 200000 or l.hidden_size < 8 or l.hidden_size > 2048 or l.num_hidden_layers < 1 or l.num_hidden_layers > 32 or
            l.num_attention_heads < 1 or l.num_attention_heads > 128 or l.num_key_value_heads < 1 or @mod(l.num_attention_heads, l.num_key_value_heads) != 0 or
            @mod(l.hidden_size, l.num_attention_heads * 2) != 0 or l.intermediate_size < 8 or l.intermediate_size > 16384 or
            l.rms_norm_eps != 1e-6 or l.rope_theta != 1e6 or l.rope_traditional or
            v.sample_rate != 48000 or !std.mem.eql(i32, &v.upsample_rates, &rates) or v.upsample_initial_channel < 64 or v.upsample_initial_channel > 1536 or
            @mod(v.upsample_initial_channel, 64) != 0 or v.mi_num_layers == 0 or v.mi_num_layers > 4) return error.UnsupportedEditLayout;
        for (v.downsample_rates, 0..) |rate, i| if (rate != rates[5 - i]) return error.UnsupportedEditLayout;
        for (v.downsample_channels) |d| if (d < 1 or d > 768) return error.UnsupportedEditLayout;
        return .{ .root = r, .lm = l };
    }

    fn parse(comptime T: type, a: std.mem.Allocator, dir: *const abi.PackDir, name: Text) !T {
        var why: abi.Verdict = .{};
        const bytes = dir.readFile(name, try a.alloc(u8, 1 << 16), &why) orelse return error.UnsupportedEditLayout;
        return std.json.parseFromSliceLeaky(T, a, bytes, .{ .ignore_unknown_fields = true }) catch return error.UnsupportedEditLayout;
    }
};

test "dots_tts_edit claims only editing exports even when the base model shares model_type" {
    const MemDir = @import("../../sdk/testing/fixture.zig").MemDir;
    const plain = MemDir{ .files = &.{.{ .name = "source.json", .bytes = "{\"repo\":\"rednote-hilab/dots.tts-soar\"}" }} };
    const edit = MemDir{ .files = &.{.{ .name = "source.json", .bytes = "{\"repo\":\"dots-studio/dots.tts.edit\"}" }} };
    try std.testing.expect(claims(.of("dots_tts"), &plain.packDir()) == .no);
    try std.testing.expect(claims(.of("dots_tts"), &edit.packDir()) != .no);
    try std.testing.expect(claims(.of("other"), &edit.packDir()) == .no);
}

test "dots_tts_edit load counts only promoted non-LM bf16 weights twice" {
    const MemDir = @import("../../sdk/testing/fixture.zig").MemDir;
    const header =
        \\{"llm.model.embed_tokens.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},
        \\"dit.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[8,20]}}
    ;
    const bytes = std.mem.toBytes(@as(u64, header.len)) ++ header ++ "00000000000000000000";
    const dir = MemDir{ .files = &.{.{ .name = "core.safetensors", .bytes = bytes }} };
    try std.testing.expectEqual(bytes.len + 12, billLoad(&dir.packDir(), &.{}));
}
