//! d1's claims, caps and bills, MLX-free: a `config.json` whose `auto_map` names one of the cards' own `D1Model`s
//! (D1-3B's LFM2-VL, d1-2B's LFM3-VL, d1-Omni-2B's LFM3 Omni: what tells it from the chat model; a marker claim
//! outranks the trunk plugin's type claim), the decision route, the weights resident.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "d1",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{ "LiquidAI/d1-3B", "LiquidAI/d1-2B-MLX-8bit" },
};

pub const modality: abi.Modality = .decision;

pub const model_types = [_][]const u8{"d1"};

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = model_type;
    var buf: [64 << 10]u8 = undefined;
    var why: abi.Verdict = .{};
    const cfg = dir.readFile("config.json", &buf, &why) orelse return .no;
    var fba_buf: [256 << 10]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), cfg, .{}) catch return .no;
    if (v != .object) return .no;
    const map = v.object.get("auto_map") orelse return .no;
    if (map != .object) return .no;
    const cls = map.object.get("AutoModel") orelse return .no;
    if (cls != .string) return .no;
    for (marker_classes) |c| if (std.mem.eql(u8, cls.string, c)) return .by_marker;
    return .no;
}

/// The `auto_map.AutoModel` of each d1 card (D1-3B, d1-2B, d1-Omni-2B).
pub const marker_classes = [_][]const u8{ "modeling_d1.D1Model", "modeling_d1_lfm3_vl.D1Model", "modeling_d1_lfm3_omni.D1Model" };

/// No completeness marker: the pack counts as discovered (legacy had none).
pub const required_file = "";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return bill.safetensorsIn(dir, "");
}

/// d1-2B's set mask: a `[T, T]` square per row (bool terms and the bf16 mask, `MASK_BYTES` an element), T bounded
/// by the body's text bytes plus each picture's most tokens, and by the default input limit. D1-3B has none.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = m;
    var buf: [64 << 10]u8 = undefined;
    var why: abi.Verdict = .{};
    const cfg = dir.readFile("config.json", &buf, &why) orelse return 0;
    var fba_buf: [256 << 10]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const c = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), cfg, .{}) catch return 0;
    if (c != .object) return 0;
    const set = c.object.get("d1_attention") orelse return 0;
    if (set != .string or !std.mem.eql(u8, set.string, "set")) return 0;
    const px = c.object.get("d1_vision_max_pixels");
    const image_tokens: u64 = if (px != null and px.? == .integer and px.?.integer > 0) @intCast(@divFloor(px.?.integer, 32 * 32)) else 16384;
    const text: []const u8 = body.slice();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{}) catch return 0;
    var t: u64 = text.len + 1024;
    if (v == .object) if (v.object.get("images")) |im| if (im == .array) for (im.array.items) |x| {
        if (x == .string) t = t -| x.string.len;
        t += image_tokens;
    };
    t = @min(t, MAX_INPUT_TOKENS);
    return t * t * MASK_BYTES;
}

const MAX_INPUT_TOKENS = 32 * 1024;
const MASK_BYTES = 4;

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "d1 config: a d1-2B request bills its set mask by text and pictures; D1-3B bills none" {
    const two: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"d1_attention\":\"set\",\"d1_vision_max_pixels\":1638400}" }} };
    const three: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"d1\"}" }} };
    const d2 = two.packDir();
    const d3 = three.packDir();
    const m: abi.Machine = .{};
    const small = abi.Str.of("{\"state\":\"hi\"}");
    const pic = abi.Str.of("{\"state\":\"hi\",\"images\":[\"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\"]}");
    const t_small: u64 = small.len + 1024;
    try testing.expectEqual(t_small * t_small * MASK_BYTES, billRequest(&d2, &m, small));
    try testing.expect(billRequest(&d2, &m, pic) > (t_small + 1500) * (t_small + 1500) * MASK_BYTES);
    try testing.expectEqual(@as(u64, 0), billRequest(&d3, &m, pic));
}
