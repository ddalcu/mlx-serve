//! Fingerprints for reusing work across relinks of the split test binaries.
const std = @import("std");
const Hash = std.crypto.hash.sha2.Sha256;
const Str = []const u8;
const Digest = [32]u8;

const Scope = struct {
    code: Hash = Hash.init(.{}),
    shaders: Hash = Hash.init(.{}),
};

fn owner(path: Str) ?Str {
    const rest = std.mem.cutPrefix(u8, path, "src/plugins/") orelse return null;
    return rest[0 .. std.mem.indexOfScalar(u8, rest, '/') orelse return null];
}

const Tree = struct {
    a: std.mem.Allocator,
    shared: Scope = .{},
    edges: std.StringHashMapUnmanaged(std.ArrayList(Str)) = .empty,
    plugins: std.StringArrayHashMapUnmanaged(void) = .empty,
    files: std.StringHashMapUnmanaged(Digest) = .empty,

    fn edge(t: *Tree, from: Str, to: Str) !void {
        const deps = try t.edges.getOrPutValue(t.a, from, .empty);
        try deps.value_ptr.append(t.a, to);
    }

    fn add(t: *Tree, path: Str, data: Str) !void {
        const name = owner(path);
        var hash = Hash.init(.{});
        hash.update(std.mem.asBytes(&path.len));
        hash.update(path);
        hash.update(data);
        const sum = hash.finalResult();
        if (name) |id| {
            try t.plugins.put(t.a, id, {});
            try t.files.put(t.a, path, sum);
            try t.edge(id, path);
        } else if (std.mem.endsWith(u8, path, ".metal") or std.mem.eql(u8, path, "src/kernels/digests.txt")) {
            t.shared.shaders.update(&sum);
        } else {
            t.shared.code.update(&sum);
            if (std.mem.endsWith(u8, path, "/contract.zig")) try t.edge("", path);
        }
        if (!std.mem.startsWith(u8, path, "src/") or !std.mem.endsWith(u8, path, ".zig")) return;
        // Follow imports through shared helpers as well as direct plugin dependencies.
        const text = try t.a.allocSentinel(u8, data.len, 0);
        @memcpy(text, data);
        var tokens = std.zig.Tokenizer.init(text);
        while (true) {
            const tok = tokens.next();
            if (tok.tag == .eof) break;
            if (tok.tag != .builtin) continue;
            const op = data[tok.loc.start..tok.loc.end];
            if (!std.mem.eql(u8, op, "@import") and !std.mem.eql(u8, op, "@embedFile")) continue;
            if (tokens.next().tag != .l_paren) continue;
            const arg = tokens.next();
            if (arg.tag != .string_literal) continue;
            const imp = data[arg.loc.start + 1 .. arg.loc.end - 1];
            if (std.mem.indexOfScalar(u8, imp, '.') == null) continue;
            const full = try std.fs.path.resolveAllocPosix(t.a, &.{ std.fs.path.dirnamePosix(path).?, imp });
            try t.edge(path, full);
        }
    }

    fn digest(t: *Tree, name: Str, kernel: bool) !Digest {
        var h = Hash.init(.{});
        var shared = t.shared;
        h.update(&shared.code.finalResult());
        if (!kernel) h.update(&shared.shaders.finalResult());
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        try t.mix(&h, &seen, name, kernel);
        return h.finalResult();
    }

    fn mix(t: *Tree, h: *Hash, seen: *std.StringHashMapUnmanaged(void), name: Str, kernel: bool) !void {
        if ((try seen.getOrPut(t.a, name)).found_existing) return;
        if (t.files.get(name)) |sum| {
            if (!kernel or !std.mem.endsWith(u8, name, ".metal")) h.update(&sum);
        }
        if (t.edges.get(name)) |deps| for (deps.items) |dep| try t.mix(h, seen, dep, kernel);
    }
};

pub fn inputFiles(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir) ![]const Str {
    var paths: std.ArrayList(Str) = .empty;
    for ([_]Str{ "src", "build", "lib/ane", "lib/rdma_shim", "lib/fqms", "lib/xatlas", "lib/mlx/include", "lib/mlxc-src/mlx/c/private", "lib/llama_shim" }) |folder| {
        const dir = try root.openDir(io, folder, .{ .iterate = true });
        defer dir.close(io);
        var walk = try dir.walk(a);
        defer walk.deinit();
        while (try walk.next(io)) |e| {
            if (e.kind != .file or std.mem.startsWith(u8, e.basename, ".")) continue;
            try paths.append(a, try std.fs.path.join(a, &.{ folder, e.path }));
        }
    }
    std.mem.sort(Str, paths.items, {}, struct {
        fn lt(_: void, x: Str, y: Str) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    try paths.appendSlice(a, &.{ "build.zig", "lib/mlx/.version", "lib/mlx_steel_sources.zig", "lib/stb_image.h", "lib/stb_image_write.h", "lib/stb_image_impl.c", "lib/stb_image_write_impl.c", "lib/mlx/lib/libmlx.dylib", "lib/mlx/lib/libmlxc.dylib", "lib/mlx/lib/mlx.metallib" });
    const steel = "lib/mlx_steel_sources.zig";
    const source = try root.readFileAlloc(io, steel, a, .limited(1 << 20));
    for (try @import("kit_embeds.zig").of(a, source, steel)) |item| try paths.append(a, item.path);
    return paths.items;
}

pub fn device(h: *Hash) !void {
    for ([_][*:0]const u8{ "kern.osversion", "hw.model", "machdep.cpu.brand_string", "hw.memsize" }) |key| {
        var buf: [256]u8 = undefined;
        var n: usize = buf.len;
        if (std.c.sysctlbyname(key, &buf, &n, null, 0) != 0) return error.MissingDeviceIdentity;
        h.update(buf[0..n]);
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var tree = Tree{ .a = a };
    for (try inputFiles(a, io, .cwd())) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, init.gpa, .limited(512 << 20));
        defer init.gpa.free(bytes);
        try tree.add(path, bytes);
    }
    try tree.add(args[1], try std.Io.Dir.cwd().readFileAlloc(io, args[1], a, .limited(1 << 20)));
    tree.shared.code.update(@import("builtin").zig_version_string);
    tree.shared.code.update(args[2]);
    var out: std.ArrayList(u8) = .empty;
    for (0..tree.plugins.count() + 1) |i| {
        const name = if (i == 0) "" else tree.plugins.keys()[i - 1];
        try out.print(a, "{s}:{x}:{x},", .{ name, try tree.digest(name, false), try tree.digest(name, true) });
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = out.items });
}

test "test cache invalidates owners, transitive consumers and shared code" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tree = Tree{ .a = a };
    try tree.add("src/plugins/a/test.zig", "const b = @import(\"../b/mod.zig\");");
    try tree.add("src/plugins/b/mod.zig", "const c = @import(\"../c/mod.zig\");");
    try tree.add("src/plugins/c/mod.zig", "first");
    try tree.add("src/plugins/d/test.zig", "unrelated");
    const first = try tree.digest("a", false);
    const other = try tree.digest("d", false);
    try tree.add("src/plugins/c/extra.zig", "unrelated");
    try std.testing.expectEqual(first, try tree.digest("a", false));
    try tree.add("src/plugins/c/mod.zig", "edit");
    try std.testing.expect(!std.mem.eql(u8, &first, &try tree.digest("a", false)));
    try std.testing.expectEqual(other, try tree.digest("d", false));
    const kernel = try tree.digest("d", true);
    try tree.add("src/plugins/d/kernel.metal", "shader");
    try std.testing.expectEqual(kernel, try tree.digest("d", true));
    try std.testing.expect(!std.mem.eql(u8, &other, &try tree.digest("d", false)));
    try tree.add("src/sdk/blocks/block.zig", "shared");
    try std.testing.expect(!std.mem.eql(u8, &kernel, &try tree.digest("d", true)));
}

test "plugin cache tracks embedded fixtures from another plugin" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tree = Tree{ .a = arena.allocator() };
    try tree.add("src/plugins/a/test.zig", "test { _ = @embedFile(\"../b/data.bin\"); }");
    const first = try tree.digest("a", false);
    try tree.add("src/plugins/b/data.bin", "new");
    try std.testing.expect(!std.mem.eql(u8, &first, &try tree.digest("a", false)));
}
