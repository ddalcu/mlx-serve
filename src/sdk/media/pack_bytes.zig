//! A media pack's weights as `--w8a8` leaves them resident, from its files alone (MLX-free: a plugin's `config.zig`
//! bills with it): the DiT shards re-billed at their int8 copies.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const w8a8_bill = @import("../blocks/dit/w8a8_bill.zig");
const bill = @import("bill.zig");

const PackDir = abi.PackDir;

const list_cap = 64 << 10;

fn isShard(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".safetensors");
}

fn join(buf: []u8, folder: []const u8, name: []const u8) ?[]const u8 {
    if (folder.len == 0) return name;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ folder, name }) catch null;
}

/// A top-level shard that holds a DiT: `transformer*` (Krea, H3, LTX, Music3), ACE-Step's `model` or Hunyuan3D's
/// `dit`.
fn isDitShardName(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "transformer") or std.mem.eql(u8, name, "model.safetensors") or std.mem.eql(u8, name, "dit.safetensors");
}

/// Shard `rel` resident under the int8 route; null when its header does not read.
pub fn int8Resident(dir: *const PackDir, rel: []const u8) ?u64 {
    return copyResident(dir, rel, .int8);
}

fn copyResident(dir: *const PackDir, rel: []const u8, copy: w8a8_bill.Copy) ?u64 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hdr = a.alloc(u8, 64 << 20) catch return null;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(rel), hdr.ptr, hdr.len, &len).isOk()) return null;
    return w8a8_bill.residentFromHeader(a, hdr[0..len], copy, switch (copy) {
        .int8 => &w8a8_bill.shapeEligible,
        .mxfp8 => &w8a8_bill.mxfp8Eligible,
    });
}

/// The DiT's shards: `transformer/*.safetensors`, else the top-level ones `isDitShardName` names.
const DitShards = struct {
    folder: []const u8,
    it: @import("../../abi/common.zig").Entries,
    pbuf: [1024]u8 = undefined,

    fn next(self: *DitShards) ?[]const u8 {
        while (self.it.next()) |e| {
            if (!isShard(e) or (self.folder.len == 0 and !isDitShardName(e))) continue;
            return join(&self.pbuf, self.folder, e) orelse continue;
        }
        return null;
    }
};

fn ditShards(dir: *const PackDir, buf: []u8) ?DitShards {
    const folder: []const u8 = if (dir.has("transformer")) "transformer" else "";
    return .{ .folder = folder, .it = dir.entries(folder, buf) orelse return null };
}

/// The DiT's shards' file bytes, or resident under `w8a8`.
pub fn ditBytes(dir: *const PackDir, w8a8: bool) u64 {
    return ditBytesAs(dir, if (w8a8) .int8 else null);
}

/// The DiT's shards with their converted linears at `copy`; null: their file bytes.
pub fn ditBytesAs(dir: *const PackDir, copy: ?w8a8_bill.Copy) u64 {
    var buf: [list_cap]u8 = undefined;
    var shards = ditShards(dir, &buf) orelse return 0;
    var total: u64 = 0;
    while (shards.next()) |rel| {
        const size = dir.fileBytes(rel);
        if (size == 0) continue;
        total += if (copy) |c| copyResident(dir, rel, c) orelse size else size;
    }
    return total;
}

/// Whether the DiT ships affine-quantized (its projections carry `.scales`). An ANE seam reads only a packed DiT,
/// so a backend keeps the packed weights for it only then; a bf16 DiT converts under `--w8a8` as without it.
pub fn ditQuantized(dir: *const PackDir) bool {
    var buf: [list_cap]u8 = undefined;
    var shards = ditShards(dir, &buf) orelse return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const hdr = arena.allocator().alloc(u8, 64 << 20) catch return false;
    while (shards.next()) |rel| {
        var len: usize = 0;
        if (!dir.safetensors_header(dir.ctx, .of(rel), hdr.ptr, hdr.len, &len).isOk()) continue;
        if (std.mem.indexOf(u8, hdr[0..len], ".scales\"") != null) return true;
    }
    return false;
}

/// The pack's weights (`bill.safetensorsIn`) as a backend whose DiT loaders convert under `--w8a8` holds them
/// (`converts`).
pub fn residentWeights(dir: *const PackDir, m: *const abi.Machine, converts: bool) u64 {
    const sum = bill.safetensorsIn(dir, "");
    if (!converts or !m.w8a8) return sum;
    return sum -| ditBytes(dir, false) + ditBytes(dir, true);
}

/// Whether a DiT's block linears load as MXFP8 copies, about twice a 4-bit pack's bytes: only where they leave a
/// quarter of the GPU's memory to the forward, so a 16 GB card keeps a 9B DiT packed.
pub fn fitsMxfp8(dir: *const PackDir, m: *const abi.Machine) bool {
    return m.takesMxfp8() and leavesForward(residentMxfp8(dir), m);
}

pub fn leavesForward(copies: u64, m: *const abi.Machine) bool {
    return copies <= m.gpu_working_set / 4 * 3;
}

/// The pack's weights with the DiT's converted linears as MXFP8 copies.
pub fn residentMxfp8(dir: *const PackDir) u64 {
    return bill.safetensorsIn(dir, "") -| ditBytes(dir, false) + ditBytesAs(dir, .mxfp8);
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../testing/fixture.zig");
const tensors = @import("../testing/tensors.zig");

test "pack bytes: a converted DiT bills its int8 copy, the rest of the pack its files" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dit = tensors.Tensors.init(a, 1);
    try dit.rand("transformer_blocks.0.attn.to_q.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    try dit.rand("x_embedder.weight", .{}, &.{ 8, 8 }, .BF16, 1);
    const dit_bytes = try dit.bytes();
    var vae = tensors.Tensors.init(a, 2);
    try vae.rand("conv.weight", .{}, &.{4}, .F32, 1);
    const vae_bytes = try vae.bytes();
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "transformer/diffusion_pytorch_model.safetensors", .bytes = dit_bytes },
        .{ .name = "vae/a/deep.safetensors", .bytes = vae_bytes },
        .{ .name = "vae/model.safetensors", .bytes = vae_bytes },
        .{ .name = "config.json", .bytes = "{}" },
    } };
    const dir = mem.packDir();
    const files: u64 = dit_bytes.len + vae_bytes.len;
    try testing.expectEqual(@as(u64, dit_bytes.len), ditBytes(&dir, false));
    const off: abi.Machine = .{};
    try testing.expectEqual(files, residentWeights(&dir, &off, true));
    const on: abi.Machine = .{ .w8a8 = true };
    // The 64x256 bf16 projection (32 KiB) becomes 64x256 int8 + 4 bytes per row.
    try testing.expectEqual(files - 64 * 256 * 2 + 64 * 256 + 4 * 64, residentWeights(&dir, &on, true));
    try testing.expectEqual(files, residentWeights(&dir, &on, false));
    // As MXFP8: a byte per weight and a scale byte per 32.
    try testing.expectEqual(files - 64 * 256 * 2 + 64 * 256 + 64 * 256 / 32, residentMxfp8(&dir));
    try testing.expect(!ditQuantized(&dir));
}

test "pack bytes: a DiT whose projections carry scales is quantized, a bf16 one is not" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dit = tensors.Tensors.init(a, 1);
    try dit.words("blocks.0.mlp.gate.weight", .{}, &.{ 64, 32 });
    try dit.rand("blocks.0.mlp.gate.scales", .{}, &.{ 64, 4 }, .BF16, 1);
    try dit.rand("blocks.0.mlp.gate.biases", .{}, &.{ 64, 4 }, .BF16, 1);
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "transformer_mixed_4_8.safetensors", .bytes = try dit.bytes() },
        .{ .name = "config.json", .bytes = "{}" },
    } };
    const dir = mem.packDir();
    try testing.expect(ditQuantized(&dir));
}
