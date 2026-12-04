//! The files a Zig source embeds (`@embedFile`), read from Zig's own tokenizer: `build/kit.zig` stages them, and
//! `zig build kit` runs this file over the staged kit (`kit_embeds <staged kit> <repository root>`), failing with each
//! embedded path the kit does not ship.
//!
//! A literal name is one file. A computed name (any other argument, e.g. `"metal/" ++ p ++ ".h"`) can be any file under
//! the narrowest folder its literal prefix names (the source's own folder when there is none), so that whole folder
//! ships. An embed inside a `test` block is a test's fixture: the kit's sources are a dependency module, whose tests no
//! plugin build compiles, so it is never read.

const std = @import("std");

/// `mlx/kernels.zig`'s `source` embeds a kernel by the path from `src/` its caller names: those are the kernel names
/// `kernels/digests.txt` lists and the kit stages with their digest lines (`build/kit.zig` `namedKernels`), not a folder.
pub const kernel_helper = "src/mlx/kernels.zig";
pub const digests = "src/kernels/digests.txt";

pub const Embed = struct {
    /// From the tree's root: the file, or for a computed name the folder that covers it.
    path: []const u8,
    computed: bool,
};

/// The embeds of `src` (the text of `by`, a path from the tree's root) outside `test` blocks, in source order.
pub fn of(a: std.mem.Allocator, src: []const u8, by: []const u8) ![]const Embed {
    const text = try a.allocSentinel(u8, src.len, 0);
    @memcpy(text, src);
    const dir = std.fs.path.dirnamePosix(by) orelse "";
    var out: std.ArrayList(Embed) = .empty;
    var tokens: std.zig.Tokenizer = .init(text);
    var depth: usize = 0;
    var test_depth: ?usize = null;
    var test_next = false;
    while (true) {
        const tok = tokens.next();
        switch (tok.tag) {
            .eof => return out.items,
            .keyword_test => test_next = true,
            .l_brace => {
                if (test_next and test_depth == null) test_depth = depth;
                test_next = false;
                depth += 1;
            },
            .r_brace => {
                depth -|= 1;
                if (test_depth != null and test_depth.? == depth) test_depth = null;
            },
            .builtin => {
                if (test_depth != null or !std.mem.eql(u8, text[tok.loc.start..tok.loc.end], "@embedFile")) continue;
                var ahead = tokens;
                if (ahead.next().tag != .l_paren) continue;
                const arg = ahead.next();
                const after = ahead.next().tag;
                const lit = if (arg.tag == .string_literal) text[arg.loc.start + 1 .. arg.loc.end - 1] else "";
                if (arg.tag == .string_literal and after == .r_paren) {
                    try out.append(a, .{ .path = try std.fs.path.resolveAllocPosix(a, &.{ dir, lit }), .computed = false });
                } else {
                    const prefix = if (arg.tag == .string_literal and after == .plus_plus) lit else "";
                    const folder = if (prefix.len == 0 or std.mem.endsWith(u8, prefix, "/")) prefix else std.fs.path.dirnamePosix(prefix) orelse "";
                    try out.append(a, .{ .path = try std.fs.path.resolveAllocPosix(a, &.{ dir, folder }), .computed = true });
                }
            },
            else => {},
        }
    }
}

pub const Missing = struct { path: []const u8, by: []const u8 };

/// Every path a `.zig` file of the staged kit embeds that the kit does not hold, each once: a literal name's file, each
/// file of the repository's copy of a computed name's folder, and for `kernel_helper` each file the staged digest list
/// names. `kit` and `repo` give `read(path)` and `list(folder)` (its files, from the tree's root; "" = the whole tree).
pub fn missing(a: std.mem.Allocator, kit: anytype, repo: anytype) ![]const Missing {
    const files = try kit.list("");
    var have: std.StringHashMapUnmanaged(void) = .empty;
    for (files) |f| try have.put(a, f, {});
    var out: std.ArrayList(Missing) = .empty;
    for (files) |f| {
        if (!std.mem.endsWith(u8, f, ".zig")) continue;
        for (try of(a, try kit.read(f), f)) |e| {
            if (!e.computed) {
                try want(a, &have, &out, e.path, f);
            } else if (std.mem.eql(u8, f, kernel_helper)) {
                var lines = std.mem.tokenizeScalar(u8, try kit.read(digests), '\n');
                while (lines.next()) |line| {
                    if (line.len > 66) try want(a, &have, &out, try std.fmt.allocPrint(a, "src/{s}", .{line[66..]}), f);
                }
            } else {
                const names = repo.list(e.path) catch {
                    try want(a, &have, &out, e.path, f);
                    continue;
                };
                for (names) |n| try want(a, &have, &out, n, f);
            }
        }
    }
    return out.items;
}

/// Records `path` as missing unless the kit holds it or it is already recorded.
fn want(a: std.mem.Allocator, have: *std.StringHashMapUnmanaged(void), out: *std.ArrayList(Missing), path: []const u8, by: []const u8) !void {
    if ((try have.getOrPut(a, path)).found_existing) return;
    try out.append(a, .{ .path = path, .by = by });
}

/// A folder on disk as `missing` reads it.
const FsTree = struct {
    dir: std.Io.Dir,
    io: std.Io,
    a: std.mem.Allocator,

    fn read(self: FsTree, path: []const u8) ![]const u8 {
        return self.dir.readFileAlloc(self.io, path, self.a, .limited(64 << 20));
    }

    fn list(self: FsTree, folder: []const u8) ![]const []const u8 {
        var sub = try self.dir.openDir(self.io, if (folder.len == 0) "." else folder, .{ .iterate = true });
        defer sub.close(self.io);
        var walker = try sub.walk(self.a);
        defer walker.deinit();
        var out: std.ArrayList([]const u8) = .empty;
        while (try walker.next(self.io)) |e| {
            if (e.kind != .file) continue;
            try out.append(self.a, if (folder.len == 0) try self.a.dupe(u8, e.path) else try std.fmt.allocPrint(self.a, "{s}/{s}", .{ folder, e.path }));
        }
        return out.items;
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer it.deinit();
    _ = it.skip();
    const kit_path = it.next() orelse std.process.fatal("usage: kit_embeds <staged kit> <repository root>", .{});
    const repo_path = it.next() orelse std.process.fatal("usage: kit_embeds <staged kit> <repository root>", .{});
    const kit: FsTree = .{ .dir = try std.Io.Dir.cwd().openDir(init.io, kit_path, .{ .iterate = true }), .io = init.io, .a = a };
    const repo: FsTree = .{ .dir = try std.Io.Dir.cwd().openDir(init.io, repo_path, .{ .iterate = true }), .io = init.io, .a = a };
    const gone = try missing(a, kit, repo);
    if (gone.len == 0) return;
    var msg: std.ArrayList(u8) = .empty;
    for (gone) |m| try msg.print(a, "\n  {s} (embedded by {s})", .{ m.path, m.by });
    std.process.fatal("kit: the staged kit does not ship {d} file(s) its sources embed:{s}", .{ gone.len, msg.items });
}
