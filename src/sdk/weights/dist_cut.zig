//! Cut a safetensors pack for one tensor-parallel rank.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const shard = @import("shard.zig");
const Shard = shard.Shard;
const Cut = shard.TensorCut;

const Arguments = struct { sh: Shard, out_dir: ?[]const u8 };

fn arguments(args: []const []const u8) !Arguments {
    if (args.len == 0 or args[0].len == 0 or args[0][0] == '-') return error.Usage;
    var rank: ?u32 = null;
    var size: ?u32 = null;
    var in_place = false;
    var out_dir: ?[]const u8 = null;
    var stages = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--in-place") and !in_place) {
            in_place = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--stages") and !stages) {
            stages = true;
            continue;
        }
        i += 1;
        if (i == args.len) return error.Usage;
        if (std.mem.eql(u8, flag, "--out") and out_dir == null) {
            if (args[i].len == 0 or args[i][0] == '-') return error.Usage;
            out_dir = args[i];
            continue;
        }
        const n = Cut.decimal(u32, args[i]) catch return error.Usage;
        if (std.mem.eql(u8, flag, "--rank") and rank == null) {
            rank = n;
        } else if (std.mem.eql(u8, flag, "--size") and size == null) {
            size = n;
        } else return error.Usage;
    }
    const sh: Shard = .{ .rank = rank orelse return error.Usage, .size = size orelse return error.Usage, .stages = stages };
    if (in_place == (out_dir != null) or sh.size < 2 or sh.rank >= sh.size) return error.Usage;
    return .{ .sh = sh, .out_dir = out_dir };
}

pub fn run(io: Io, a: Allocator, args: []const []const u8) !void {
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    defer stdout.interface.flush() catch {};
    try runWithWriter(io, a, args, &stdout.interface);
}

pub fn runWithWriter(io: Io, a: Allocator, args: []const []const u8, out: *Io.Writer) !void {
    const opts = try arguments(args);
    const dir = try Io.Dir.cwd().openDir(io, args[0], .{ .iterate = true });
    defer dir.close(io);
    if (opts.out_dir == null) return cutDir(a, io, dir, opts.sh, null, out);
    var table = io.vtable.*;
    if (builtin.os.tag == .linux or builtin.os.tag == .macos) table.fileReadPositional = pread;
    try cutDir(a, .{ .userdata = io.userdata, .vtable = &table }, dir, opts.sh, opts.out_dir, out);
}

// The pack reader intercepts pread. Threaded uses preadv even for a single buffer.
fn pread(_: ?*anyopaque, file: Io.File, data: []const []u8, offset: u64) Io.File.ReadPositionalError!usize {
    const buf = data[0];
    while (true) {
        const n = std.posix.system.pread(file.handle, buf.ptr, buf.len, @intCast(offset));
        switch (std.posix.errno(n)) {
            .SUCCESS => return @intCast(n),
            .INTR => continue,
            else => return error.InputOutput,
        }
    }
}

fn readHeader(a: Allocator, r: *Io.Reader) !Value {
    var prefix: [8]u8 = undefined;
    try r.readSliceAll(&prefix);
    const len = std.mem.readInt(u64, &prefix, .little);
    if (len > 100_000_000) return error.InvalidSafetensors;
    const raw = try r.readAllocAll(a, @intCast(len));
    const doc = try std.json.parseFromSliceLeaky(Value, a, raw, .{});
    if (doc != .object) return error.InvalidSafetensors;
    return doc;
}

fn writeHeader(a: Allocator, doc: Value, w: *Io.Writer) !void {
    const json = try std.json.Stringify.valueAlloc(a, doc, .{});
    const padded = std.mem.alignForward(usize, json.len, 8);
    if (padded > 100_000_000) return error.InvalidSafetensors;
    try w.writeInt(u64, padded, .little);
    try w.writeAll(json);
    try w.splatByteAll(' ', padded - json.len);
}

fn natural(v: Value) !usize {
    if (v != .integer or v.integer < 0) return error.InvalidSafetensors;
    return @intCast(v.integer);
}

const Tensor = struct {
    name: []const u8,
    shape: []Value,
    offsets: []Value,
    start: usize,
    end: usize,
    runs: usize = 1,
    skip: usize = 0,
    take: usize,

    fn parse(name: []const u8, desc: Value) !Tensor {
        if (desc != .object) return error.InvalidSafetensors;
        const shape = desc.object.get("shape") orelse return error.InvalidSafetensors;
        const offsets = desc.object.get("data_offsets") orelse return error.InvalidSafetensors;
        const dtype = desc.object.get("dtype") orelse return error.InvalidSafetensors;
        if (dtype != .string or shape != .array or offsets != .array or offsets.array.items.len != 2) return error.InvalidSafetensors;
        const start = try natural(offsets.array.items[0]);
        const end = try natural(offsets.array.items[1]);
        if (end < start) return error.InvalidSafetensors;
        return .{ .name = name, .shape = shape.array.items, .offsets = offsets.array.items, .start = start, .end = end, .take = end - start };
    }

    fn before(_: void, x: Tensor, y: Tensor) bool {
        return x.start < y.start or (x.start == y.start and x.end < y.end);
    }

    fn split(t: *Tensor, sh: Shard, axis: Shard.Axis, out: *Io.Writer) !void {
        if (t.shape.len == 0 or (axis == .rows and t.shape.len < 2)) return error.InvalidSafetensors;
        const ax = axis.of(t.shape.len);
        const mid = try natural(t.shape[ax]);
        if (mid % sh.size != 0) {
            try out.print("[dist] {d} ranks cannot split {s} ({d} wide) evenly\n", .{ sh.size, t.name, mid });
            return error.DistShardUneven;
        }
        // Each outer row contributes one contiguous run, including for packed quantization words.
        var elements: usize = 1;
        for (t.shape, 0..) |dim, i| {
            if (i == ax) t.runs = elements;
            elements = try std.math.mul(usize, elements, try natural(dim));
        }
        const bytes = t.end - t.start;
        if ((elements == 0) != (bytes == 0) or (elements != 0 and bytes % elements != 0)) return error.InvalidSafetensors;
        t.shape[ax] = .{ .integer = @intCast(mid / sh.size) };
        t.take = if (bytes == 0) 0 else bytes / t.runs / sh.size;
        t.skip = sh.rank * t.take;
    }
};

fn parseCut(a: Allocator, meta: Value) !Cut {
    if (meta != .object) return error.InvalidSafetensors;
    for (meta.object.values()) |v| if (v != .string) return error.InvalidSafetensors;
    const part = meta.object.get(Cut.part_key);
    const list = meta.object.get(Cut.cut_key);
    return Cut.parse(a, if (part) |v| v.string else null, if (list) |v| v.string else null);
}

/// Pairing and preflight need the original header size too. Older cuts only tell us the missing payload.
pub fn wholeFileBytes(io: Io, dir: Io.Dir, name: []const u8) u64 {
    const st = dir.statFile(io, name, .{}) catch return 0;
    if (st.kind != .file) return 0;
    const file = dir.openFile(io, name, .{}) catch return st.size;
    defer file.close(io);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reader = file.reader(io, &.{});
    const doc = readHeader(a, &reader.interface) catch return st.size;
    var meta = doc.object.get("__metadata__") orelse return st.size;
    if (meta != .object) return st.size;
    // A malformed optional size must not invalidate the rank and tensor list.
    const recorded = meta.object.fetchSwapRemove(Cut.whole_key);
    const cut = parseCut(a, meta) catch return st.size;
    const part = cut.part orelse return st.size;
    var bytes: u64 = 0;
    var it = cut.names.keyIterator();
    while (it.next()) |key| {
        const t = Tensor.parse(key.*, doc.object.get(key.*) orelse return st.size) catch return st.size;
        bytes +|= t.end - t.start;
    }
    if (recorded) |entry| {
        if (entry.value == .string) {
            const whole = Cut.decimal(u64, entry.value.string) catch 0;
            if (whole >= st.size) return whole;
        }
    }
    return st.size +| (part.size - 1) *| bytes;
}

const Plan = struct {
    tensors: []Tensor = &.{},
    count: usize = 0,
    bytes: usize,
};

/// Header order is independent of data order. Keep the original ranges for reading while rewriting the JSON offsets.
fn plan(a: Allocator, doc: *Value, whole: u64, base: u64, sh: Shard, out: *Io.Writer) !Plan {
    const bytes: usize = @intCast(whole - base);
    var meta = doc.object.get("__metadata__") orelse Value{ .object = .empty };
    const cut = try parseCut(a, meta);
    if (cut.part) |p| {
        var it = cut.names.keyIterator();
        while (it.next()) |name| {
            if (!doc.object.contains(name.*) or std.mem.eql(u8, name.*, "__metadata__")) return error.InvalidTensorCut;
        }
        if (p.rank != sh.rank or p.size != sh.size) {
            try out.print("File already cut for {d}/{d}, requested {d}/{d}\n", .{ p.rank, p.size, sh.rank, sh.size });
            return error.DistTensorPartMismatch;
        }
        return .{ .bytes = bytes };
    }

    var tensors: std.ArrayList(Tensor) = .empty;
    var it = doc.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        try tensors.append(a, try Tensor.parse(e.key_ptr.*, e.value_ptr.*));
    }
    std.mem.sort(Tensor, tensors.items, {}, Tensor.before);
    var result: Plan = .{ .tensors = tensors.items, .bytes = 0 };
    var names: std.ArrayList([]const u8) = .empty;
    var pos: usize = 0;
    for (tensors.items) |*t| {
        if (t.start != pos or t.end > bytes) return error.InvalidSafetensors;
        pos = t.end;
        if (sh.axisOf(shard.dsv41Name(t.name))) |axis| {
            if (std.mem.indexOfAny(u8, t.name, ",\x00") != null) return error.InvalidTensorCut;
            try t.split(sh, axis, out);
            try names.append(a, t.name);
        }
        t.offsets[0] = .{ .integer = @intCast(result.bytes) };
        result.bytes += t.runs * t.take;
        t.offsets[1] = .{ .integer = @intCast(result.bytes) };
    }
    if (pos != bytes) return error.InvalidSafetensors;
    result.count = names.items.len;
    if (result.count > 0) {
        try meta.object.put(a, Cut.part_key, .{ .string = try std.fmt.allocPrint(a, "{d}/{d}", .{ sh.rank, sh.size }) });
        try meta.object.put(a, Cut.cut_key, .{ .string = try std.mem.join(a, ",", names.items) });
        try meta.object.put(a, Cut.whole_key, .{ .string = try std.fmt.allocPrint(a, "{d}", .{whole}) });
        try doc.object.put(a, "__metadata__", meta);
    }
    return result;
}

fn createTemp(io: Io, dir: Io.Dir, name: []const u8, permissions: Io.File.Permissions) !Io.File {
    // Unlink a stale temp before creating it exclusively so a symlink can never truncate the source.
    dir.deleteFile(io, name) catch |err| if (err != error.FileNotFound) return err;
    return dir.createFile(io, name, .{ .exclusive = true, .permissions = permissions });
}

const Result = struct { payload: usize, saved: i128 = 0 };
const file_mode: Io.File.Permissions = if (builtin.os.tag == .windows) .default_file else .fromMode(0o644);
const dir_mode: Io.File.Permissions = if (builtin.os.tag == .windows) .default_dir else .fromMode(0o755);

fn cutFile(gpa: Allocator, io: Io, dir: Io.Dir, name: []const u8, sh: ?Shard, apply: bool, dest: ?Io.Dir, out: *Io.Writer) !Result {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    var reader = file.reader(io, try a.alloc(u8, 256 * 1024));
    var doc = if (sh != null) try readHeader(a, &reader.interface) else Value.null;
    const base = reader.logicalPos();
    const p = if (sh) |rank| try plan(a, &doc, stat.size, base, rank, out) else Plan{ .bytes = 0 };
    if (!apply or (p.count == 0 and dest == null)) return .{ .payload = p.bytes };

    const target = dest orelse dir;
    const tmp = try std.mem.concat(a, u8, &.{ name, ".cut.tmp" });
    const dst = try createTemp(io, target, tmp, if (dest != null) file_mode else stat.permissions);
    defer dst.close(io);
    var writer = dst.writer(io, try a.alloc(u8, 1024 * 1024));
    reader.mode = .positional_simple;
    if (p.count == 0) {
        try reader.seekTo(0);
        try reader.interface.streamExact64(&writer.interface, stat.size);
    } else {
        try writeHeader(a, doc, &writer.interface);
        for (p.tensors) |t| {
            if (t.take == 0) continue;
            const stride = (t.end - t.start) / t.runs;
            for (0..t.runs) |i| {
                try reader.seekTo(base + t.start + i * stride + t.skip);
                // Scalar pread needs explicit read-ahead to avoid a syscall per narrow row.
                if (dest != null and t.runs > 1 and stride < reader.interface.buffer.len) try reader.interface.fill(t.take);
                try reader.interface.streamExact(&writer.interface, t.take);
            }
        }
    }
    try writer.interface.flush();
    try dst.sync(io);
    try target.rename(tmp, target, name, io);
    const after = writer.logicalPos();
    if (p.count == 0)
        try out.print("{s}: copied {d} bytes\n", .{ name, after })
    else
        try out.print("{s}: {d} tensors cut, {d} -> {d} bytes\n", .{ name, p.count, stat.size, after });
    try out.flush();
    return .{ .payload = p.bytes, .saved = @as(i128, stat.size) - after };
}

const index_name = "model.safetensors.index.json";

fn inside(root: []const u8, path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, root)) return false;
    return path.len == root.len or std.fs.path.isSep(root[root.len - 1]) or std.fs.path.isSep(path[root.len]);
}

fn checkSourceFile(a: Allocator, io: Io, dir: Io.Dir, src: []const u8, name: []const u8, out: *Io.Writer) !void {
    if (!inside(src, try dir.realPathFileAlloc(io, name, a))) {
        try out.print("{s}: file outside the source directory\n", .{name});
        return error.WeightOutsideSource;
    }
    if ((try dir.statFile(io, name, .{})).kind != .file) {
        try out.print("{s}: expected a regular file\n", .{name});
        return error.NotFile;
    }
}

fn openOutput(a: Allocator, io: Io, src: []const u8, path: []const u8, out: *Io.Writer) !Io.Dir {
    const base = Io.Dir.cwd();
    // A missing leaf must be checked through its real parent before mkdir, including symlinked parents.
    var missing = false;
    const resolved = base.realPathFileAlloc(io, path, a) catch |err| blk: {
        if (err != error.FileNotFound) return err;
        missing = true;
        break :blk try base.realPathFileAlloc(io, std.fs.path.dirname(path) orelse ".", a);
    };
    if (inside(src, resolved)) {
        try out.print("--out {s} must be outside the source directory {s}\n", .{ path, src });
        return error.OutputInsideSource;
    }
    if (missing) try base.createDir(io, path, dir_mode);
    const dir = try base.openDir(io, path, .{ .iterate = true });
    errdefer dir.close(io);
    var it = dir.iterate();
    if (try it.next(io) != null) {
        try out.print("--out {s} must be an empty directory\n", .{path});
        return error.OutputNotEmpty;
    }
    return dir;
}

fn cutDir(gpa: Allocator, io: Io, dir: Io.Dir, sh: Shard, out_dir: ?[]const u8, out: *Io.Writer) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const src = if (out_dir != null) try dir.realPathFileAlloc(io, ".", a) else null;
    if (src) |root| checkSourceFile(a, io, dir, root, index_name, out) catch |err| if (err != error.FileNotFound) return err;
    const raw = dir.readFileAlloc(io, index_name, a, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    var index = if (raw) |json| try std.json.parseFromSliceLeaky(Value, a, json, .{}) else Value{ .object = .empty };
    if (index != .object) return error.InvalidIndex;
    var referenced: std.StringHashMapUnmanaged(void) = .empty;
    var dirs: std.StringHashMapUnmanaged(void) = .empty;
    if (index.object.get("weight_map")) |wm| {
        if (wm != .object) return error.InvalidIndex;
        for (wm.object.values()) |v| {
            if (v != .string) return error.InvalidIndex;
            if ((try referenced.getOrPut(a, v.string)).found_existing) continue;
            for (v.string, 0..) |c, i| if (c == '/') try dirs.put(a, v.string[0..i], {});
        }
    }
    // Repacked Engram tables and projections can be named only by their own manifest or loader.
    if (out_dir != null) try dirs.put(a, "engram", {});
    const Input = struct { name: []const u8, weight: bool, symlink: bool };
    var files: std.ArrayList(Input) = .empty;
    var subdirs: std.ArrayList([]const u8) = .empty;
    var it = try dir.walkSelectively(a);
    defer it.deinit();
    var indexed = false;
    var have_weights = false;
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory and dirs.contains(entry.path)) {
            if (out_dir != null) try subdirs.append(a, try a.dupe(u8, entry.path));
            try it.enter(io, entry);
        }
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        const weight = std.mem.endsWith(u8, entry.basename, ".safetensors") and (entry.depth() == 1 or referenced.contains(entry.path));
        if (weight) {
            if (referenced.contains(entry.path)) indexed = true;
            have_weights = true;
        } else {
            if (out_dir == null or (entry.depth() > 1 and !std.mem.startsWith(u8, entry.path, "engram/"))) continue;
            if (std.mem.eql(u8, entry.path, index_name) or std.mem.endsWith(u8, entry.path, ".cut.tmp")) continue;
        }
        try files.append(a, .{ .name = try a.dupe(u8, entry.path), .weight = weight, .symlink = entry.kind == .sym_link });
    }
    if (!have_weights) return error.NoWeightFiles;

    // Check every header before changing the first file, especially on a restart with the wrong rank.
    var saved: i128 = 0;
    var payload: usize = 0;
    var dest: ?Io.Dir = null;
    defer if (dest) |d| d.close(io);
    for ([_]bool{ false, true }) |apply| {
        if (apply and out_dir != null) {
            dest = try openOutput(a, io, src.?, out_dir.?, out);
            for (subdirs.items) |path| try dest.?.createDir(io, path, dir_mode);
        }
        for (files.items) |file| {
            const name = file.name;
            const selected = file.weight and (!indexed or referenced.contains(name));
            if (file.symlink and src != null) {
                if (file.weight and !selected) continue;
                try checkSourceFile(a, io, dir, src.?, name, out);
            }
            if (!selected and dest == null) continue;
            const result = cutFile(gpa, io, dir, name, if (selected) sh else null, apply, dest, out) catch |err| {
                try out.print("{s}: {t}\n", .{ name, err });
                return err;
            };
            if (apply) {
                saved += result.saved;
                payload = try std.math.add(usize, payload, result.payload);
            }
        }
    }

    if (raw) |bytes| {
        const size = try updateIndex(a, io, dir, dest, &index, payload);
        if (dest != null) {
            if (size) |n| {
                saved += @as(i128, bytes.len) - n;
            } else {
                _ = try cutFile(gpa, io, dir, index_name, null, true, dest, out);
            }
        }
    }
    try out.print("Total saved: {d} bytes\n", .{saved});
}

/// Count every shard, including those renamed before an interrupted run.
fn updateIndex(a: Allocator, io: Io, dir: Io.Dir, dest: ?Io.Dir, index: *Value, payload: usize) !?usize {
    const meta = index.object.getPtr("metadata") orelse return null;
    if (meta.* != .object) return null;
    const total = meta.object.getPtr("total_size") orelse return null;
    if (total.* == .integer and total.integer == payload) return null;
    total.* = .{ .integer = std.math.cast(i64, payload) orelse return error.Overflow };
    const target = dest orelse dir;
    const tmp = index_name ++ ".cut.tmp";
    const dst = try createTemp(io, target, tmp, if (dest != null) file_mode else (try dir.statFile(io, index_name, .{})).permissions);
    defer dst.close(io);
    const data = try std.json.Stringify.valueAlloc(a, index.*, .{});
    try dst.writeStreamingAll(io, data);
    try dst.sync(io);
    try target.rename(tmp, target, index_name, io);
    return data.len;
}

const testing = std.testing;

fn fixture(dir: Io.Dir, file: []const u8, header: []const u8, data: []const u8) !void {
    const f = try dir.createFile(testing.io, file, .{});
    defer f.close(testing.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    try f.writeStreamingAll(testing.io, &len);
    try f.writeStreamingAll(testing.io, header);
    try f.writeStreamingAll(testing.io, data);
}

/// One split tensor and a whole MTP projection for the preflight and cluster tests.
pub fn writeTestPack(dir: Io.Dir, file: []const u8, rank: ?u32, comptime fc_bytes: usize) !u64 {
    const header = std.fmt.comptimePrint(
        \\{{"mtp.0.attn.attn_sink":{{"dtype":"BF16","shape":[256],"data_offsets":[0,512]}},
        \\"mtp.fc.weight":{{"dtype":"U8","shape":[1,{d}],"data_offsets":[512,{d}]}}}}
    , .{ fc_bytes, 512 + fc_bytes });
    const data: [512 + fc_bytes]u8 = @splat(0);
    try fixture(dir, file, header, &data);
    const whole = (try dir.statFile(testing.io, file, .{})).size;
    if (rank) |r| {
        var out: Io.Writer.Discarding = .init(&.{});
        try cutDir(testing.allocator, testing.io, dir, .{ .rank = r, .size = 2, .stages = true }, null, &out.writer);
        try testing.expect((try dir.statFile(testing.io, file, .{})).size < whole);
    }
    return whole;
}

test "dist-cut recovers the source file size even when the header grows" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const file = "w.safetensors";
    for (0..2) |rank| {
        const whole = try writeTestPack(tmp.dir, file, @intCast(rank), 4);
        try testing.expectEqual(whole, wholeFileBytes(testing.io, tmp.dir, file));
    }
}

test "dist-cut accepts a decimal whole size only on a cut file and falls back to the missing slices" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = "w.safetensors";
    const tensor =
        \\{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
    ;
    const prefix = tensor ++
        \\"__metadata__":{"mlx_serve.tensor_part":"0/2","mlx_serve.tensor_cut":"w"
    ;
    const key = ",\"mlx_serve.tensor_whole\":";
    inline for (.{ "", "500", "\"\"", "\"1\"", "\"+500\"", "\"5_00\"", "\"500 \"", "\"18446744073709551616\"" }) |value| {
        const hdr = prefix ++ (if (value.len == 0) "" else key ++ value) ++ "}}";
        try fixture(tmp.dir, file, hdr, "abcd");
        try testing.expectEqual(8 + hdr.len + 8, wholeFileBytes(testing.io, tmp.dir, file));
    }
    try fixture(tmp.dir, file, prefix ++ key ++ "\"5000000000\"}}", "abcd");
    try testing.expectEqual(5_000_000_000, wholeFileBytes(testing.io, tmp.dir, file));
    inline for (.{
        tensor ++ "\"__metadata__\":{\"mlx_serve.tensor_whole\":\"500\"}}",
        \\{"__metadata__":{"mlx_serve.tensor_part":"0/2","mlx_serve.tensor_cut":"absent","mlx_serve.tensor_whole":"500"}}
    }) |uncut| {
        try fixture(tmp.dir, file, uncut, "abcd");
        try testing.expectEqual(8 + uncut.len + 4, wholeFileBytes(testing.io, tmp.dir, file));
    }
}

test "dist-cut header round trip preserves dtype, offsets, names and metadata and aligns the payload" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\{"__metadata__":{"note":"escaped \"quote\""},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    ;
    var bytes = Io.Writer.Allocating.init(a);
    try writeHeader(a, try std.json.parseFromSliceLeaky(Value, a, raw, .{}), &bytes.writer);
    try testing.expect(bytes.written().len > 8 and bytes.written().len % 8 == 0);
    var r = Io.Reader.fixed(bytes.written());
    const doc = try readHeader(a, &r);
    try testing.expectEqualStrings(raw, try std.json.Stringify.valueAlloc(a, doc, .{}));
    try testing.expectEqual(bytes.written().len, r.seek);
}

test "dist-cut 3-D and 2-D rows, columns and sinks match Shard.slice for every rank in data order" {
    const raw =
        \\{"__metadata__":{"format":"mlx"},
        \\"layers.0.attn.wo_b.weight":{"dtype":"U32","shape":[3,8],"data_offsets":[171,267]},
        \\"language_model.layers.0.ffn.experts.w2.scales":{"dtype":"BF16","shape":[2,3,8],"data_offsets":[51,147]},
        \\"layers.0.ffn.gate.weight":{"dtype":"U8","shape":[3],"data_offsets":[48,51]},
        \\"layers.0.attn.attn_sink":{"dtype":"BF16","shape":[8],"data_offsets":[267,283]},
        \\"language_model.layers.0.ffn.experts.w1.weight":{"dtype":"U8","shape":[2,8,3],"data_offsets":[0,48]},
        \\"layers.0.ffn.shared_experts.w3.weight":{"dtype":"U8","shape":[8,3],"data_offsets":[147,171]}}
    ;
    var data: [283]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i * 37);
    for (0..4) |rank| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const file = "w.safetensors";
        try fixture(tmp.dir, file, raw, &data);
        const sh: Shard = .{ .rank = @intCast(rank), .size = 4 };
        var out = Io.Writer.Allocating.init(a);
        try cutDir(testing.allocator, testing.io, tmp.dir, sh, null, &out.writer);
        const got = try tmp.dir.readFileAlloc(testing.io, file, a, .limited(4096));
        var r = Io.Reader.fixed(got);
        const doc = try readHeader(a, &r);
        // On this tiny file the list of cut names costs more than the slices saved.
        try testing.expect(got.len > 8 + raw.len + data.len);
        try testing.expectEqual(r.seek + data.len, wholeFileBytes(testing.io, tmp.dir, file));
        var expected: [73]u8 = undefined;
        sh.slice(expected[0..12], data[0..48], 2, 8, 3);
        @memcpy(expected[12..15], data[48..51]);
        sh.slice(expected[15..39], data[51..147], 6, 8, 2);
        sh.slice(expected[39..45], data[147..171], 1, 8, 3);
        sh.slice(expected[45..69], data[171..267], 3, 8, 4);
        sh.slice(expected[69..73], data[267..], 1, 8, 2);
        try testing.expectEqualSlices(u8, &expected, got[r.seek..]);
        const meta = doc.object.get("__metadata__").?.object;
        try testing.expectEqual(@as(usize, 4), meta.count());
        try testing.expectEqualStrings(try std.fmt.allocPrint(a, "{d}", .{8 + raw.len + data.len}), meta.get("mlx_serve.tensor_whole").?.string);
        try testing.expectEqualStrings("mlx", meta.get("format").?.string);
        try testing.expectEqualStrings(try std.fmt.allocPrint(a, "{d}/4", .{rank}), meta.get("mlx_serve.tensor_part").?.string);
        const list = "language_model.layers.0.ffn.experts.w1.weight,language_model.layers.0.ffn.experts.w2.scales,layers.0.ffn.shared_experts.w3.weight,layers.0.attn.wo_b.weight,layers.0.attn.attn_sink";
        try testing.expectEqualStrings(list, meta.get("mlx_serve.tensor_cut").?.string);
        const w2 = doc.object.get("language_model.layers.0.ffn.experts.w2.scales").?;
        try testing.expectEqualStrings(
            \\{"dtype":"BF16","shape":[2,3,2],"data_offsets":[15,39]}
        , try std.json.Stringify.valueAlloc(a, w2, .{}));
        const w1 = doc.object.get("language_model.layers.0.ffn.experts.w1.weight").?;
        try testing.expectEqual(@as(i64, 2), w1.object.get("shape").?.array.items[1].integer);
    }
}

test "dist-cut opts prefixed DSpark stages in, leaving heads and Engram whole" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const raw =
        \\{"language_model.mtp.0.attn.wo_b.weight":{"dtype":"U8","shape":[2,4],"data_offsets":[0,8]},
        \\"language_model.mtp.0.markov_head.head.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[8,10]},
        \\"language_model.head.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[10,12]},
        \\"layers.0.engram.embed.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[12,14]}}
    ;
    const file = "draft.safetensors";
    try fixture(tmp.dir, file, raw, "abcdefghijkLMN");
    const before = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(before);
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try cutDir(a, io, tmp.dir, .{ .rank = 1, .size = 2 }, null, &out.writer);
    const whole = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(whole);
    try testing.expectEqualSlices(u8, before, whole);
    try cutDir(a, io, tmp.dir, .{ .rank = 1, .size = 2, .stages = true }, null, &out.writer);
    const cut = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(cut);
    try testing.expect(std.mem.endsWith(u8, cut, "cdghijkLMN"));
    var r = Io.Reader.fixed(cut);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = try readHeader(arena.allocator(), &r);
    try testing.expectEqualStrings("language_model.mtp.0.attn.wo_b.weight", doc.object.get("__metadata__").?.object.get(Cut.cut_key).?.string);
}

test "dist-cut resumes past a leftover temp, repairs the index and refuses a different part" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const sh: Shard = .{ .rank = 1, .size = 2 };
    const file = "one.safetensors";
    const index = "model.safetensors.index.json";
    const ix =
        \\{"metadata":{"total_size":12,"other":3},"weight_map":{"x.attn.attn_sink":"one.safetensors","x":"engram/two.safetensors"}}
    ;
    try fixture(tmp.dir, file,
        \\{"x.attn.attn_sink":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    , "abcdefgh");
    try tmp.dir.createDir(io, "engram", .default_dir);
    try fixture(tmp.dir, "engram/two.safetensors",
        \\{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}
    , "ijkl");
    try tmp.dir.writeFile(io, .{ .sub_path = "stray.safetensors", .data = "unreferenced" });
    try tmp.dir.writeFile(io, .{ .sub_path = index, .data = ix });
    try tmp.dir.writeFile(io, .{ .sub_path = file ++ ".cut.tmp", .data = "partial" });
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try cutDir(a, io, tmp.dir, sh, null, &out.writer);
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, file ++ ".cut.tmp", .{}));
    const first = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(first);
    try testing.expect(std.mem.endsWith(u8, first, "efgh"));
    try testing.expect(std.mem.indexOf(u8, out.written(), file) != null);
    try tmp.dir.writeFile(io, .{ .sub_path = index, .data = ix });
    try cutDir(a, io, tmp.dir, sh, null, &out.writer);
    const second = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(second);
    try testing.expectEqualSlices(u8, first, second);
    const updated = try tmp.dir.readFileAlloc(io, index, a, .limited(4096));
    defer a.free(updated);
    const parsed = try std.json.parseFromSlice(Value, a, updated, .{});
    defer parsed.deinit();
    const meta = parsed.value.object.get("metadata").?.object;
    try testing.expectEqual(@as(i64, 8), meta.get("total_size").?.integer);
    try testing.expectEqual(@as(i64, 3), meta.get("other").?.integer);
    try testing.expectEqualStrings(file, parsed.value.object.get("weight_map").?.object.get("x.attn.attn_sink").?.string);
    try testing.expectError(error.DistTensorPartMismatch, cutDir(a, io, tmp.dir, .{ .rank = 0, .size = 2 }, null, &out.writer));
}

test "dist-cut refuses an uneven width or truncated data without replacing the file" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const file = "w.safetensors";
    const hdr =
        \\{"x.attn.wo_b.weight":{"dtype":"U8","shape":[2,3],"data_offsets":[0,6]}}
    ;
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try fixture(tmp.dir, file, hdr, "123456");
    try testing.expectError(error.DistShardUneven, cutDir(a, io, tmp.dir, .{ .rank = 0, .size = 2 }, null, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "2 ranks cannot split x.attn.wo_b.weight (3 wide) evenly") != null);
    try fixture(tmp.dir, file, hdr, "12345");
    try testing.expectError(error.InvalidSafetensors, cutDir(a, io, tmp.dir, .{ .rank = 0, .size = 3 }, null, &out.writer));
    try testing.expectEqual(@as(u64, 8 + hdr.len + 5), (try tmp.dir.statFile(io, file, .{})).size);
}

test "dist-cut requires a directory, a destination and valid rank and size, with optional --stages" {
    for ([_][]const []const u8{
        &.{},
        &.{"dir"},
        &.{ "dir", "--rank", "0", "--size", "2" },
        &.{ "dir", "--rank", "0", "--size", "2", "--stages" },
        &.{ "dir", "--in-place", "--rank", "0" },
        &.{ "dir", "--in-place", "--size", "2" },
        &.{ "dir", "--in-place", "--size", "1", "--rank", "0" },
        &.{ "dir", "--in-place", "--size", "2", "--rank", "2" },
        &.{ "dir", "--in-place", "--size", "2", "--rank", "-1" },
        &.{ "dir", "--in-place", "--size", "2", "--rank", "1", "--stage" },
        &.{ "dir", "--in-place", "--size", "2", "--rank", "1", "--in-place" },
    }) |bad| try testing.expectError(error.Usage, arguments(bad));
    try testing.expectEqual(Shard{ .rank = 0, .size = 2 }, (try arguments(&.{ "dir", "--in-place", "--rank", "0", "--size", "2" })).sh);
    try testing.expectEqual(Shard{ .rank = 2, .size = 4, .stages = true }, (try arguments(&.{ "dir", "--size", "4", "--stages", "--rank", "2", "--in-place" })).sh);
}

test "dist-cut --out takes a directory and excludes --in-place" {
    const opts = try arguments(&.{ "dir", "--out", "rank1", "--rank", "1", "--size", "2", "--stages" });
    try testing.expectEqualStrings("rank1", opts.out_dir.?);
    try testing.expectEqual(Shard{ .rank = 1, .size = 2, .stages = true }, opts.sh);
    for ([_][]const []const u8{
        &.{ "dir", "--size", "2", "--rank", "1" },
        &.{ "dir", "--size", "2", "--rank", "1", "--out" },
        &.{ "dir", "--size", "2", "--rank", "1", "--out", "" },
        &.{ "dir", "--size", "2", "--rank", "1", "--out", "--stages" },
        &.{ "dir", "--out", "rank1", "--in-place", "--size", "2", "--rank", "1" },
        &.{ "dir", "--in-place", "--size", "2", "--rank", "1", "--out", "rank1" },
        &.{ "dir", "--out", "rank1", "--size", "2", "--rank", "1", "--out", "again" },
    }) |bad| try testing.expectError(error.Usage, arguments(bad));
}

fn outFixture(root: Io.Dir, name: []const u8) !void {
    const io = testing.io;
    const dir = try root.createDirPathOpen(io, name, .{});
    defer dir.close(io);
    try fixture(dir, "one.safetensors",
        \\{"x.attn.attn_sink":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    , "abcdefgh");
    try fixture(dir, "two.safetensors",
        \\{"x.attn.wo_b.weight":{"dtype":"U8","shape":[2,4],"data_offsets":[0,8]}}
    , "ijklmnop");
    try dir.createDir(io, "engram", .default_dir);
    try fixture(dir, "engram/table.safetensors",
        \\{ "table": {"dtype":"U8","shape":[4],"data_offsets":[0,4]} }
    , "qrst");
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}\n" });
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{ \"id\": 42 }" });
    try dir.writeFile(io, .{ .sub_path = index_name, .data =
        \\{ "metadata": {"total_size":20}, "weight_map": {"x.attn.attn_sink":"one.safetensors",
        \\"x.attn.wo_b.weight":"two.safetensors","table":"engram/table.safetensors"} }
    });
}

fn testCut(root: Io.Dir, source: []const u8, dest: ?[]const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base = try root.realPathFileAlloc(testing.io, ".", a);
    const src = try std.fs.path.join(a, &.{ base, source });
    const flags = [_][]const u8{ src, "--rank", "1", "--size", "2" };
    var out: Io.Writer.Discarding = .init(&.{});
    if (dest) |path| {
        const dst = try std.fs.path.join(a, &.{ base, path });
        return runWithWriter(testing.io, testing.allocator, &(flags ++ .{ "--out", dst }), &out.writer);
    }
    return runWithWriter(testing.io, testing.allocator, &(flags ++ .{"--in-place"}), &out.writer);
}

fn expectSameTree(root: Io.Dir, expected: []const u8, actual: []const u8, modes: bool) !void {
    const io = testing.io;
    const a = testing.allocator;
    const ref = try root.openDir(io, expected, .{ .iterate = true });
    defer ref.close(io);
    const got = try root.openDir(io, actual, .{ .iterate = true });
    defer got.close(io);
    var count: usize = 0;
    var it = try ref.walk(a);
    defer it.deinit();
    while (try it.next(io)) |entry| {
        count += 1;
        const stat = try got.statFile(io, entry.path, .{ .follow_symlinks = false });
        try testing.expectEqual(entry.kind, stat.kind);
        if (modes) try testing.expectEqual((try ref.statFile(io, entry.path, .{})).permissions, stat.permissions);
        if (entry.kind != .file) continue;
        const before = try ref.readFileAlloc(io, entry.path, a, .limited(4096));
        defer a.free(before);
        const after = try got.readFileAlloc(io, entry.path, a, .limited(4096));
        defer a.free(after);
        try testing.expectEqualSlices(u8, before, after);
    }
    var seen: usize = 0;
    var check = try got.walk(a);
    defer check.deinit();
    while (try check.next(io) != null) seen += 1;
    try testing.expectEqual(count, seen);
}

test "dist-cut --out matches in-place metadata, index and shard bytes" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "src", "ref" }) |name| {
        try outFixture(tmp.dir, name);
        const dir = try tmp.dir.openDir(testing.io, name, .{});
        defer dir.close(testing.io);
        try dir.writeFile(testing.io, .{ .sub_path = "stray.safetensors", .data = "unindexed" });
    }
    try tmp.dir.symLink(testing.io, "missing", "src/unused.safetensors", .{});
    try tmp.dir.createDir(testing.io, "src/ignored", .default_dir);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "src/ignored/bad.safetensors", .data = "unindexed" });
    try testCut(tmp.dir, "src", "src-rank1");
    try testCut(tmp.dir, "ref", null);
    try expectSameTree(tmp.dir, "ref", "src-rank1", false);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    inline for (.{ "one.safetensors", "two.safetensors" }, .{ "x.attn.attn_sink", "x.attn.wo_b.weight" }) |file, key| {
        const whole = (try tmp.dir.statFile(testing.io, "src/" ++ file, .{})).size;
        var r = Io.Reader.fixed(try tmp.dir.readFileAlloc(testing.io, "src-rank1/" ++ file, a, .limited(4096)));
        const doc = try readHeader(a, &r);
        const meta = doc.object.get("__metadata__") orelse return error.MissingMetadata;
        try testing.expectEqualStrings("1/2", meta.object.get(Cut.part_key).?.string);
        try testing.expectEqualStrings(key, meta.object.get(Cut.cut_key).?.string);
        try testing.expectEqualStrings(try std.fmt.allocPrint(a, "{d}", .{whole}), meta.object.get(Cut.whole_key).?.string);
    }
}

test "dist-cut --out preserves source file hashes and writes the requested slice" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/one.safetensors.cut.tmp", .data = "leftover" });
    const files = [_][]const u8{
        "src/one.safetensors", "src/two.safetensors", "src/engram/table.safetensors", "src/config.json",
        "src/tokenizer.json",  "src/" ++ index_name,  "src/one.safetensors.cut.tmp",
    };
    var before: [files.len][32]u8 = undefined;
    var buf: [4096]u8 = undefined;
    for (files, &before) |path, *digest| std.crypto.hash.sha2.Sha256.hash(try tmp.dir.readFile(io, path, &buf), digest, .{});
    try testCut(tmp.dir, "src", "out");
    for (files, before) |path, expected| {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(try tmp.dir.readFile(io, path, &buf), &digest, .{});
        try testing.expectEqualSlices(u8, &expected, &digest);
    }
    try testing.expect(std.mem.endsWith(u8, try tmp.dir.readFile(io, "out/one.safetensors", &buf), "efgh"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, "out/one.safetensors.cut.tmp", .{}));
}

test "dist-cut --out creates normal modes even for sticky stand-ins" {
    if (!@hasDecl(Io.File.Permissions, "fromMode")) {
        std.debug.print("this platform cannot set a sticky bit on a regular file\n", .{});
        return error.SkipZigTest;
    }
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    const normal = try tmp.dir.createFile(io, "normal", .{ .permissions = .fromMode(0o644) });
    defer normal.close(io);
    try tmp.dir.createDir(io, "normal-dir", .fromMode(0o755));
    const files = [_][]const u8{ "one.safetensors", "engram/table.safetensors", "config.json", index_name };
    inline for (files) |name| {
        const src = try tmp.dir.openFile(io, "src/" ++ name, .{});
        defer src.close(io);
        src.setPermissions(io, .fromMode(0o1744)) catch |err| switch (err) {
            error.AccessDenied, error.PermissionDenied => {
                std.debug.print("chmod refused the sticky bit on a regular file\n", .{});
                return error.SkipZigTest;
            },
            else => return err,
        };
    }
    try testCut(tmp.dir, "src", "out");
    inline for (files) |name| {
        try testing.expectEqual(0o1744, (try tmp.dir.statFile(io, "src/" ++ name, .{})).permissions.toMode() & 0o7777);
        try testing.expectEqual((try normal.stat(io)).permissions, (try tmp.dir.statFile(io, "out/" ++ name, .{})).permissions);
    }
    for ([_][]const u8{ "out", "out/engram" }) |path| {
        try testing.expectEqual((try tmp.dir.statFile(io, "normal-dir", .{})).permissions, (try tmp.dir.statFile(io, path, .{})).permissions);
    }
}

test "dist-cut --out refuses the resolved source and its descendants before writing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try outFixture(tmp.dir, "before");
    try tmp.dir.symLink(testing.io, "src", "alias", .{ .is_directory = true });
    for ([_][]const u8{ "src", "src/engram", "src/new", "alias", "alias/new" }) |path| {
        try testing.expectError(error.OutputInsideSource, testCut(tmp.dir, "src", path));
    }
    try testing.expectError(error.FileNotFound, testCut(tmp.dir, "src", "missing/new"));
    try expectSameTree(tmp.dir, "before", "src", true);
}

test "dist-cut --out refuses a non-empty directory without changing any entries" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    for ([_][]const u8{ "before", "out" }) |name| {
        const dir = try tmp.dir.createDirPathOpen(io, name, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = "keep" });
        try dir.writeFile(io, .{ .sub_path = "one.safetensors.cut.tmp", .data = "partial" });
    }
    const src = try tmp.dir.realPathFileAlloc(io, "src", a);
    defer a.free(src);
    const dst = try tmp.dir.realPathFileAlloc(io, "out", a);
    defer a.free(dst);
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try testing.expectError(error.OutputNotEmpty, runWithWriter(io, a, &.{ src, "--out", dst, "--rank", "1", "--size", "2" }, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), dst) != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "empty") != null);
    try expectSameTree(tmp.dir, "before", "out", true);
}

test "dist-cut --out accepts an empty directory and copies an already cut rank" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try tmp.dir.createDir(testing.io, "first", .default_dir);
    try testCut(tmp.dir, "src", "first");
    try testCut(tmp.dir, "first", "same-rank");
    try expectSameTree(tmp.dir, "first", "same-rank", true);
}

test "dist-cut --out checks all headers before creating the destination" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "src/two.safetensors", .data = "bad" });
    try testing.expectError(error.EndOfStream, testCut(tmp.dir, "src", "out"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "out", .{}));
}

test "dist-cut --out refuses an indexed shard symlink outside the source" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    const table = "src/engram/table.safetensors";
    try tmp.dir.rename(table, tmp.dir, "outside", testing.io);
    try tmp.dir.symLink(testing.io, "../../outside", table, .{});
    try testing.expectError(error.WeightOutsideSource, testCut(tmp.dir, "src", "out"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "out", .{}));
}

test "dist-cut --out preserves Engram files outside the shard index" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try tmp.dir.deleteFile(io, "src/" ++ index_name);
    try tmp.dir.writeFile(io, .{ .sub_path = "src/engram/engram-manifest.json", .data = "{}" });
    try testCut(tmp.dir, "src", "out");
    try expectSameTree(tmp.dir, "src/engram", "out/engram", false);
}

test "dist-cut --out copies linked config files only from within the source" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try outFixture(tmp.dir, "src");
    try tmp.dir.rename("src/config.json", tmp.dir, "src/base.json", io);
    try tmp.dir.symLink(io, "base.json", "src/config.json", .{});
    try testCut(tmp.dir, "src", "out");
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("{}\n", try tmp.dir.readFile(io, "out/config.json", &buf));
    try tmp.dir.rename("src/" ++ index_name, tmp.dir, "index", io);
    try tmp.dir.symLink(io, "../index", "src/" ++ index_name, .{});
    try testing.expectError(error.WeightOutsideSource, testCut(tmp.dir, "src", "other"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, "other", .{}));
}
