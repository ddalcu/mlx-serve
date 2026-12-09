//! HeartMuLa's claims, caps and bills, MLX-free: a `heartmula` config.json, complete once the codec lands; the
//! music route; both weight files resident plus the larger of the two stages' working sets.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");
const pack_bytes = @import("../../sdk/media/pack_bytes.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "heartmula",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"ddalcu/HeartMuLa-3B-MLX-Serve-8bit"},
};

pub const modality: abi.Modality = .audio;

pub const model_types = [_][]const u8{"heartmula"};

pub const claims = sdk.mediaClaimsByType(&model_types);

/// The converter writes the codec last: a pack without it is still converting.
pub const required_file = "codec.safetensors";

/// The non-weight working set, billed at the larger stage (the AR K/V is freed before the codec runs): the batch-2
/// backbone K/V at the 8192-position cap (~1.8 GB), or one decode window (the DiT's batch-2 activations, then the
/// f32 scalar decoder at 1.4 M samples a band, ~3 GB).
pub const gen_buffer_bytes: u64 = 4 * 1024 * 1024 * 1024;

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .music = true } };
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    var weights = bill.safetensorsIn(dir, "");
    if (weights == 0) return 0; // unknown dir: never block
    // The flow DiT lives in the codec shard: under `--w8a8` its linears are resident as int8 copies.
    if (m.w8a8) if (pack_bytes.int8Resident(dir, required_file)) |int8| {
        weights = weights -| dir.fileBytes(required_file) + int8;
    };
    return weights + gen_buffer_bytes;
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 0;
}

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");
const tensors = @import("../../sdk/testing/tensors.zig");

test "heartmula bill: --w8a8 re-bills the codec's DiT linears at their int8 copies, nothing else" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var codec = tensors.Tensors.init(a, 1);
    try codec.rand("flow_matching.estimator.transformer_blocks.0.attn.q_proj.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    try codec.rand("flow_matching.estimator.transformer_blocks_2.0.mlp.down.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    try codec.rand("flow_matching.estimator.transformer_blocks.0.attn_norm.weight", .{}, &.{256}, .BF16, 1);
    try codec.rand("flow_matching.estimator.proj_in.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    const codec_bytes = try codec.bytes();
    var lm = tensors.Tensors.init(a, 2);
    try lm.rand("backbone.layers.0.self_attn.q_proj.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    const lm_bytes = try lm.bytes();
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = required_file, .bytes = codec_bytes },
        .{ .name = "model.safetensors", .bytes = lm_bytes },
        .{ .name = "config.json", .bytes = "{}" },
    } };
    const dir = mem.packDir();
    const off = billLoad(&dir, &.{});
    const on = billLoad(&dir, &.{ .w8a8 = true });
    // Two 64x256 bf16 linears (q_proj, mlp.down) become 64x256 int8 + 4 bytes a row; the norm, proj_in and the LM stay.
    try testing.expectEqual(off - on, 2 * (64 * 256 * 2 - (64 * 256 + 4 * 64)));
}
