//! Run one portrait fit in a separate process to isolate MLX's FP32 policy.
const std = @import("std");
const gmr = @import("gmr.zig");
const glr = @import("landmarks.zig");
const gpa = std.heap.c_allocator;

fn readPinned(io: std.Io, dir: std.Io.Dir, name: []const u8, limit: usize, expected: []const u8) ![]u8 {
    const bytes = try dir.readFileAlloc(io, name, gpa, .limited(limit));
    errdefer gpa.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), expected)) {
        std.debug.print("GNM: unsupported {s}\n", .{name});
        return error.WrongGnmPack;
    }
    return bytes;
}

fn loadModel(io: std.Io, dir: std.Io.Dir) !gmr.Model {
    const bytes = try readPinned(io, dir, "tflite/gmr_head/model.tflite", 2 << 30, gmr.digest);
    defer gpa.free(bytes);
    return gmr.Model.init(bytes);
}

pub fn run(io: std.Io, args: []const []const u8) !void {
    if (args.len != 3) return error.ExpectedPackWidthHeight;
    const w = try std.fmt.parseInt(usize, args[1], 10);
    const h = try std.fmt.parseInt(usize, args[2], 10);
    if (w == 0 or w > 8192 or h == 0 or h > 8192 or w * h > 4096 * 4096) return error.BadDimensions;
    const n = w * h * 3;
    const rgb = try gpa.alloc(u8, n + 1);
    defer gpa.free(rgb);
    var buffer: [4096]u8 = undefined;
    var reader = std.Io.File.stdin().readerStreaming(io, &buffer);
    if (try reader.interface.readSliceShort(rgb) != n) return error.ExpectedOneRGBImage;
    const dir = try std.Io.Dir.cwd().openDir(io, args[0], .{});
    defer dir.close(io);
    const lib = try readPinned(io, dir, "libLiteRt.dylib", 16 << 20, glr.runtime_digest);
    gpa.free(lib);
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/libLiteRt.dylib", .{args[0]}, 0);
    defer gpa.free(path);
    const handle = std.c.dlopen(path, .{ .NOW = true, .LOCAL = true }) orelse return error.DetectorLibraryUnavailable;
    defer _ = std.c.dlclose(handle);
    const api = try glr.Api.bind(handle);
    const glr_bytes = try readPinned(io, dir, "tflite/glr_head_small/model.tflite", 64 << 20, glr.digest);
    defer gpa.free(glr_bytes);
    const detector = try glr.Detector.init(&api, glr_bytes);
    defer detector.deinit();
    var crop: gmr.Crop = undefined;
    try detector.detect(.{ .data = rgb[0..n], .width = w, .height = h }, &crop);
    var model = try loadModel(io, dir);
    defer model.deinit();
    const portrait = try model.predict(&crop);
    var writer = std.Io.File.stdout().writerStreaming(io, &buffer);
    try writer.interface.writeAll("GNP1");
    try writer.interface.writeAll(std.mem.asBytes(&portrait));
    try writer.interface.flush();
}
