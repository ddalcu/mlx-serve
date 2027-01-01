//! Numpy's two uncompressed float32 arrays in latent_stats.npz.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/media.zig");

pub const Stats = struct {
    mean: ops.Array,
    stddev: ops.Array,
    pub fn load(g: *ops.Graph, dir: *const abi.PackDir) !Stats {
        var buf: [8192]u8 = undefined;
        var why: abi.Verdict = .{};
        const data = dir.readFile("latent_stats.npz", &buf, &why) orelse return error.InvalidLatentStats;
        const mean = try read(data, "mean.npy");
        const variance = try read(data, "var.npy");
        for (variance) |v| if (v <= 0) return error.InvalidLatentStats;
        return .{ .mean = try g.fromSlice(f32, &mean, &.{128}), .stddev = try g.sqrt(try g.fromSlice(f32, &variance, &.{128})) };
    }
};

fn read(data: []const u8, key: []const u8) ![128]f32 {
    var bytes = data;
    const H = std.zip.LocalFileHeader;
    while (bytes.len >= @sizeOf(H)) {
        const hdr = std.mem.bytesToValue(H, bytes[0..@sizeOf(H)]);
        const off = @sizeOf(H) + @as(usize, hdr.filename_len) + hdr.extra_len;
        const end = off + hdr.compressed_size;
        if (!std.mem.eql(u8, &hdr.signature, &std.zip.local_file_header_sig) or hdr.compression_method != .store or end > bytes.len) break;
        const name = bytes[@sizeOf(H)..][0..hdr.filename_len];
        const entry = bytes[off..end];
        bytes = bytes[end..];
        if (!std.mem.eql(u8, name, key)) continue;
        if (entry.len < 10 or !std.mem.startsWith(u8, entry, "\x93NUMPY\x01\x00") or std.hash.Crc32.hash(entry) != hdr.crc32) break;
        const start = 10 + @as(usize, std.mem.readInt(u16, entry[8..10], .little));
        if (start + 512 != entry.len or std.mem.find(u8, entry[10..start], "'<f4'") == null or std.mem.find(u8, entry[10..start], "(128,)") == null) break;
        const values = std.mem.bytesToValue([128]f32, entry[start..][0..512]);
        for (values) |v| if (!std.math.isFinite(v)) return error.InvalidLatentStats;
        return values;
    }
    return error.InvalidLatentStats;
}

pub fn fixture(a: std.mem.Allocator) ![]const u8 {
    var bytes: std.ArrayList(u8) = .empty;
    var central: std.ArrayList(u8) = .empty;
    for ([_][]const u8{ "mean.npy", "var.npy" }, 0..) |name, i| {
        const header = "\x93NUMPY\x01\x00\x76\x00{'descr': '<f4', 'fortran_order': False, 'shape': (128,), }";
        const x: [128]f32 = @splat(@floatFromInt(i));
        var entry: [640]u8 = @splat(' ');
        @memcpy(entry[0..header.len], header);
        entry[127] = '\n';
        @memcpy(entry[128..], std.mem.asBytes(&x));
        var cd = std.mem.zeroes(std.zip.CentralDirectoryFileHeader);
        cd.signature = std.zip.central_file_header_sig;
        cd.version_needed_to_extract = 20;
        cd.filename_len = @intCast(name.len);
        cd.compressed_size = entry.len;
        cd.uncompressed_size = entry.len;
        cd.crc32 = std.hash.Crc32.hash(&entry);
        cd.local_file_header_offset = @intCast(bytes.items.len);
        try central.appendSlice(a, std.mem.asBytes(&cd));
        try central.appendSlice(a, name);
        try bytes.appendSlice(a, &std.zip.local_file_header_sig);
        try bytes.appendSlice(a, std.mem.asBytes(&cd)[6..32]);
        try bytes.appendSlice(a, name);
        try bytes.appendSlice(a, &entry);
    }
    var end = std.mem.zeroes(std.zip.EndRecord);
    end.signature = std.zip.end_record_sig;
    end.record_count_disk = 2;
    end.record_count_total = 2;
    end.central_directory_offset = @intCast(bytes.items.len);
    end.central_directory_size = @intCast(central.items.len);
    try bytes.appendSlice(a, central.items);
    try bytes.appendSlice(a, std.mem.asBytes(&end));
    return bytes.items;
}

test "dots_tts_edit rejects truncated and corrupted latent stats" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    const data = try a.dupe(u8, try fixture(a));
    try std.testing.expectEqual(@as(f32, 1), (try read(data, "var.npy"))[127]);
    try std.testing.expectError(error.InvalidLatentStats, read(data[0..75], "mean.npy"));
    data[300] ^= 1;
    try std.testing.expectError(error.InvalidLatentStats, read(data, "mean.npy"));
}
