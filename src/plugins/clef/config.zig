//! Clef's joint head marker outranks the underlying Qwen chat model's type claim.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const ple = @import("../qwen4_exp/ple_table.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "clef",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{},
};

pub const modality: abi.Modality = .decision;

pub const model_types = [_][]const u8{"clef"};

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = model_type;
    return if (dir.has("joint_head_config.json")) .by_marker else .no;
}

/// No completeness marker: the pack counts as discovered (legacy had none).
pub const required_file = "";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return indexedBill(dir) catch bill.safetensorsIn(dir, "");
}

fn hasTable(dir: *const abi.PackDir, buf: []u8) bool {
    if (@import("builtin").os.tag == .windows) return false;
    const q4 = @import("../qwen4_exp/config.zig");
    var why: abi.Verdict = .{};
    const cfg = dir.readFile("config.json", buf, &why) orelse return false;
    var parsed: @import("../../abi/plugin.zig").Parsed = .{};
    if (!q4.parse(dir, .of(cfg), .{}, null, true, &parsed).isOk()) return false;
    defer q4.freeParsed(&parsed);
    return q4.of(&parsed).ple_layer_idx >= 0;
}

// The index can put table shards below the root. Only discount a mapped region in its shard of record.
fn indexedBill(dir: *const abi.PackDir) !u64 {
    const index = "model.safetensors.index.json";
    const n = dir.fileBytes(index);
    if (n == 0 or n > 64 << 20) return error.NoIndex;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: abi.Verdict = .{};
    const bytes = dir.readFile(index, try a.alloc(u8, @intCast(n)), &why) orelse return error.NoIndex;
    const owners = try ple.weightMap(a, bytes);
    var shards: std.StringHashMapUnmanaged(bool) = .empty;
    var it = owners.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) continue;
        const name = e.value_ptr.string;
        if (!ple.validFileName(name)) return error.InvalidShardName;
        const shard = try shards.getOrPut(a, name);
        if (!shard.found_existing) shard.value_ptr.* = false;
        if (ple.embeddedTensorName(e.key_ptr.*)) shard.value_ptr.* = true;
    }
    const head = "joint_head.safetensors";
    _ = shards.remove(head);
    const buf: []u8 = if (ple.hasEmbeddedShards(owners)) try a.alloc(u8, 64 << 20) else &.{};
    const mapped = buf.len != 0 and hasTable(dir, buf);
    var total: u64 = 0;
    var files = shards.iterator();
    while (files.next()) |shard| {
        const name = shard.key_ptr.*;
        const size = dir.fileBytes(name);
        const paged = if (mapped and shard.value_ptr.*)
            mappedBytes(dir, name, size, owners, buf) catch 0
        else
            0;
        total +|= size - paged;
    }
    if (total == 0) return error.NoIndex;
    return total +| dir.fileBytes(head);
}

fn mappedBytes(dir: *const abi.PackDir, file: []const u8, size: u64, owners: std.json.ObjectMap, buf: []u8) !u64 {
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(file), buf.ptr, buf.len, &len).isOk()) return error.InvalidHeader;
    const header = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, buf[0..len], .{});
    defer header.deinit();
    if (header.value != .object) return error.InvalidHeader;
    var total: u64 = 0;
    for (header.value.object.keys()) |name| {
        if (!ple.embeddedTensorName(name)) continue;
        const owner = owners.get(name) orelse continue;
        if (owner != .string or !std.mem.eql(u8, owner.string, file)) continue;
        const region = try ple.embeddedRegion(header.value.object, name, @intCast(size), len + 8);
        total = try std.math.add(u64, total, region.end - region.start);
    }
    if (total > size -| (len + 8)) return error.InvalidHeader;
    return total;
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 0;
}

const fixture = @import("../../sdk/testing/fixture.zig");
const ple_config = fixture.File{ .name = "config.json", .bytes =
    \\{"model_type":"qwen4_moe","num_experts":4,"ple_layer_ids":[2],"ple_embed_dim":2,"ngram_size":2,
    \\ "heads_per_ngram":1,"ngram_vocab_size_base":2,"make_ngram_vocab_size_divisible_by":2,"split_ngram_parts":1}
};
const key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";

test "clef: the n-gram table is paged even in a mixed shard with resident weights" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var t = @import("../../sdk/testing/tensors.zig").Tensors.init(arena.allocator(), 1);
    try t.fill(key, .{}, &.{ 2, 2 }, .BF16, 1);
    try t.fill("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .{}, &.{ 2, 2 }, .BF16, 1);
    try t.fill("lm_head.weight", .{}, &.{ 1, 1 }, .BF16, 1);
    const scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    try t.fill(scale, .{}, &.{1}, .BF16, 1);
    const shard = try t.bytes();
    var files = [_]fixture.File{
        ple_config,
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "shard.safetensors", .bytes = shard },
        .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"lm_head.weight\":\"shard.safetensors\",\"" ++ key ++ "\":\"shard.safetensors\"}}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectEqual(shard.len + 4 - 8, billLoad(&mem.packDir(), &.{}));
    files[3].bytes = "{\"weight_map\":{\"lm_head.weight\":\"shard.safetensors\",\"" ++ scale ++ "\":\"shard.safetensors\"}}";
    try std.testing.expectEqual(shard.len + 4, billLoad(&mem.packDir(), &.{}));
}

test "clef: an indexed table in a subfolder only discounts its own payload" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var t = @import("../../sdk/testing/tensors.zig").Tensors.init(arena.allocator(), 1);
    try t.fill(key, .{}, &.{ 2, 2 }, .BF16, 1);
    const shard = try t.bytes();
    var files = [_]fixture.File{
        ple_config,
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "model.safetensors", .bytes = "backbone" },
        .{ .name = "tables/part0/a.safetensors", .bytes = shard },
        .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"w\":\"model.safetensors\",\"" ++ key ++ "\":\"tables/part0/a.safetensors\"}}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectEqual(12 + shard.len - 8, billLoad(&mem.packDir(), &.{}));
    files[3].bytes = shard[0 .. shard.len - 1];
    try std.testing.expectEqual(12 + shard.len - 1, billLoad(&mem.packDir(), &.{}));
}

test "clef: ignore unindexed shards and count the joint head once" {
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "model.safetensors", .bytes = "backbone" },
        .{ .name = "stale.safetensors", .bytes = "unused" },
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "model.safetensors.index.json", .bytes =
        \\{"weight_map":{"w":"model.safetensors","b":"model.safetensors","head":"joint_head.safetensors"}}
        },
    } };
    try std.testing.expectEqual(12, billLoad(&mem.packDir(), &.{}));
}
