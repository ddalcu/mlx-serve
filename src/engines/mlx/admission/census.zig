//! The census of the code that reads live memory or the ceiling (design v3.1 section 4), and of the work committed to
//! the GPU without waiting (amendment A2). Only the reserve
//! (`reserve_live.zig`) decides from live memory whether bytes a record could reserve fit; every other reader is listed
//! in `census.txt` with its verdict. The test scans `src/` and fails on a call site the census does not list, and on a
//! census line no call site matches any more, so a new decider in a listed file fails too.

const std = @import("std");

/// The readers the census covers, then (amendment A2) the commits that do not wait: `mlx_async_eval` and the helpers
/// that wrap it, each call site listed with its bound.
pub const symbols = [_][]const u8{
    "mlx_get_active_memory",    "currentGpuMemoryCeiling",  "idleCacheGpuMemoryCeiling", "prefillHeadroomNow",
    "mlx_get_cache_memory",     "mlx_get_peak_memory",      "maxRecommendedWorkingSet",  "memoryCeiling",
    "getAvailableMemBytes",     "getGpuWorkingSetLimit",    "getLoadAvailableMemBytes",  "getProcAvailableMemBytes",
    "getLoadRoomBytes",         "poolRoomNow",              "mlx_async_eval",            "ladderStepMulti",
    "scope_mod.queue",          "asyncEvalAll",             "asyncKick",                 "asyncMany",
    "recordedGpuMemoryCeiling", "recordedMachine",
};

/// One call site: the file, the function it is in (`-` at container level) and the symbol it reads.
pub const Site = struct {
    path: []const u8,
    func: []const u8,
    symbol: []const u8,

    fn eql(a: Site, b: Site) bool {
        return std.mem.eql(u8, a.path, b.path) and std.mem.eql(u8, a.func, b.func) and std.mem.eql(u8, a.symbol, b.symbol);
    }
};

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// The function a line opens (`fn name(`, after `pub`, `export`, `inline`), or null.
fn fnName(line: []const u8) ?[]const u8 {
    var rest = std.mem.trimStart(u8, line, " \t");
    inline for (.{ "pub ", "export ", "inline " }) |prefix| {
        if (std.mem.startsWith(u8, rest, prefix)) rest = std.mem.trimStart(u8, rest[prefix.len..], " \t");
    }
    if (!std.mem.startsWith(u8, rest, "fn ")) return null;
    rest = std.mem.trimStart(u8, rest[3..], " \t");
    var n: usize = 0;
    while (n < rest.len and isIdent(rest[n])) n += 1;
    if (n == 0) return null;
    const after = std.mem.trimStart(u8, rest[n..], " \t");
    if (after.len == 0 or after[0] != '(') return null;
    return rest[0..n];
}

/// Whether `code` declares `sym` rather than reads it: `fn sym(`, `const sym =`, an `extern fn`.
fn declares(code: []const u8, sym: []const u8) bool {
    if (std.mem.indexOf(u8, code, "extern fn") != null) return true;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, code, i, sym)) |at| : (i = at + sym.len) {
        const before = std.mem.trimEnd(u8, code[0..at], " \t");
        const after = std.mem.trimStart(u8, code[at + sym.len ..], " \t");
        if (std.mem.endsWith(u8, before, "fn") and after.len > 0 and after[0] == '(') return true;
        if (std.mem.endsWith(u8, before, "const") and after.len > 0 and after[0] == '=') return true;
    }
    return false;
}

/// `line` before its comment, each string literal's content blanked, in `buf` (a longer line is cut at its size).
fn codeOf(line: []const u8, buf: []u8) []const u8 {
    var n: usize = 0;
    var in_str = false;
    var i: usize = 0;
    while (i < line.len and n < buf.len) : (i += 1) {
        const c = line[i];
        if (in_str) {
            if (c == '\\') {
                i += 1;
                buf[n] = ' ';
            } else if (c == '"') {
                in_str = false;
                buf[n] = c;
            } else buf[n] = ' ';
        } else {
            if (c == '/' and i + 1 < line.len and line[i + 1] == '/') break;
            if (c == '"') in_str = true;
            buf[n] = c;
        }
        n += 1;
    }
    return buf[0..n];
}

/// Appends each call site in `source` (file `path`) to `out`, once per (function, symbol). Lines after the file's tests
/// marker and inside top-level `test` blocks are not call sites; nor is a comment.
pub fn scan(gpa: std.mem.Allocator, path: []const u8, source: []const u8, out: *std.ArrayList(Site)) !void {
    var func: []const u8 = "-";
    var in_test = false;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "// ── Tests") or std.mem.startsWith(u8, line, "// ── tests")) return;
        if (std.mem.startsWith(u8, line, "test") and (line.len == 4 or !isIdent(line[4]))) in_test = true;
        if (in_test) {
            if (std.mem.eql(u8, line, "}")) in_test = false;
            continue;
        }
        if (fnName(line)) |name| func = name;
        // A multiline string's line and a string literal name a symbol; they read nothing.
        if (std.mem.startsWith(u8, std.mem.trimStart(u8, line, " \t"), "\\\\")) continue;
        var buf: [4096]u8 = undefined;
        const code = codeOf(line, &buf);
        for (symbols) |sym| {
            var i: usize = 0;
            while (std.mem.indexOfPos(u8, code, i, sym)) |at| : (i = at + sym.len) {
                if (at > 0 and isIdent(code[at - 1])) continue;
                if (at + sym.len < code.len and isIdent(code[at + sym.len])) continue;
                if (declares(code, sym)) break;
                const site: Site = .{ .path = path, .func = func, .symbol = sym };
                for (out.items) |s| {
                    if (s.eql(site)) break;
                } else try out.append(gpa, site);
                break;
            }
        }
    }
}

/// The census lines, parsed: every non-comment line is `path<TAB>function<TAB>symbol<TAB>verdict`.
pub fn listed(gpa: std.mem.Allocator, text: []const u8) ![]Site {
    var out: std.ArrayList(Site) = .empty;
    errdefer out.deinit(gpa);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var f = std.mem.splitScalar(u8, line, '\t');
        const path = f.next() orelse return error.CensusLineMalformed;
        const func = f.next() orelse return error.CensusLineMalformed;
        const symbol = f.next() orelse return error.CensusLineMalformed;
        const verdict = f.next() orelse return error.CensusLineMalformed;
        if (verdict.len == 0) return error.CensusLineMalformed;
        try out.append(gpa, .{ .path = path, .func = func, .symbol = symbol });
    }
    return out.toOwnedSlice(gpa);
}

// ── tests ──

const testing = std.testing;

test "census: every live-memory or ceiling reader under src/ is listed with a verdict, and every line still matches one" {
    const io = testing.io;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var dir = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    var sites: std.ArrayList(Site) = .empty;
    while (try walker.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.path, ".zig") or std.mem.endsWith(u8, e.path, "_test.zig")) continue;
        const path = try std.fmt.allocPrint(arena, "src/{s}", .{e.path});
        const source = try dir.readFileAlloc(io, e.path, arena, .limited(64 << 20));
        try scan(arena, path, source, &sites);
    }
    const census = try listed(arena, @embedFile("census.txt"));
    var failed = false;
    for (sites.items) |s| {
        for (census) |c| {
            if (c.eql(s)) break;
        } else {
            std.debug.print("{s} {s}() reads {s}: not in admission/census.txt (give it a verdict, or move it to the reserve)\n", .{ s.path, s.func, s.symbol });
            failed = true;
        }
    }
    for (census) |c| {
        for (sites.items) |s| {
            if (c.eql(s)) break;
        } else {
            std.debug.print("admission/census.txt lists {s} {s}() reading {s}, which no call site does any more\n", .{ c.path, c.func, c.symbol });
            failed = true;
        }
    }
    try testing.expect(!failed);
}

test "census scan: a call site is the function it sits in; a declaration, a comment and a test block are not" {
    const source =
        \\pub fn getAvailableMemBytes() u64 {
        \\    return 0;
        \\}
        \\fn room() u64 {
        \\    // mlx_get_active_memory in a comment
        \\    _ = mlx.mlx_get_active_memory(&a);
        \\    _ = mlx.mlx_get_active_memory(&b);
        \\    return getAvailableMemBytes();
        \\}
        \\const poolRoomNow = @import("x.zig").poolRoomNow;
        \\const names = .{ "mlx_get_peak_memory", "a // b" };
        \\test "t" {
        \\    _ = mlx.mlx_get_peak_memory(&c);
        \\}
        \\// ── tests ──
        \\fn after() void { _ = mlx.mlx_get_cache_memory(&d); }
    ;
    var sites: std.ArrayList(Site) = .empty;
    defer sites.deinit(testing.allocator);
    try scan(testing.allocator, "src/x.zig", source, &sites);
    try testing.expectEqual(@as(usize, 2), sites.items.len);
    try testing.expectEqualStrings("room", sites.items[0].func);
    try testing.expectEqualStrings("mlx_get_active_memory", sites.items[0].symbol);
    try testing.expectEqualStrings("getAvailableMemBytes", sites.items[1].symbol);
}

test "census lines: a line without its four fields is refused" {
    try testing.expectError(error.CensusLineMalformed, listed(testing.allocator, "src/a.zig\troom\tmlx_get_active_memory\n"));
    try testing.expectError(error.CensusLineMalformed, listed(testing.allocator, "src/a.zig\troom\tmlx_get_active_memory\t\n"));
    const ok = try listed(testing.allocator, "# comment\nsrc/a.zig\troom\tmlx_get_active_memory\treport-only: a log\n");
    defer testing.allocator.free(ok);
    try testing.expectEqual(@as(usize, 1), ok.len);
}
