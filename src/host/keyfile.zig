//! Shared fail-closed secret-file reader (`--ablation-key-file`, `--api-key-file`): refuse, never fall back. One open
//! without following symlinks, every check on that descriptor, so the file checked is the file read; at most 4095
//! bytes trimmed.

const std = @import("std");
const builtin = @import("builtin");

pub const KeyError = error{
    /// Opened path is not a regular file (a directory, or a symlink refused by NOFOLLOW).
    NotRegular,
    /// The file is owned by another user.
    NotOwner,
    /// Group or other permission bits are set (mode must be 0600).
    GroupOrOtherAccess,
    /// The file is larger than the 4095-byte key budget.
    TooLong,
    Unreadable,
    /// POSIX-only checks (owner, mode) have no Windows form.
    Unsupported,
    OutOfMemory,
};

/// The file's bytes with surrounding ASCII whitespace trimmed (a trailing
/// newline, spaces, tabs, CR), allocated in `a`. The untrimmed buffer is
/// wiped before the copy is returned.
pub fn readTrimmedKey(a: std.mem.Allocator, path: []const u8) KeyError![]u8 {
    return if (builtin.os.tag == .windows) error.Unsupported else readTrimmedKeyPosix(a, path);
}

/// One human-readable line per error, shared by every caller of the reader so the wordings cannot drift apart.
pub fn reason(e: KeyError) []const u8 {
    return switch (e) {
        error.NotRegular => "not a regular file (a symlink is not followed)",
        error.NotOwner => "not owned by the server's user",
        error.GroupOrOtherAccess => "mode must be 0600 (no group or other access)",
        error.TooLong => "the file is larger than 4095 bytes",
        error.Unreadable, error.OutOfMemory => "unreadable",
        error.Unsupported => "key files need a POSIX host",
    };
}

fn readTrimmedKeyPosix(a: std.mem.Allocator, path: []const u8) KeyError![]u8 {
    const path_z = a.dupeSentinel(u8, path, 0) catch return error.OutOfMemory;
    defer a.free(path_z);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @intFromEnum(std.c.E.LOOP)) error.NotRegular else error.Unreadable;
    defer _ = std.c.close(fd);
    const st = try ownerMode(fd);
    if (st.mode & std.posix.S.IFMT != std.posix.S.IFREG) return error.NotRegular;
    if (st.uid != std.c.getuid()) return error.NotOwner;
    if (st.mode & 0o077 != 0) return error.GroupOrOtherAccess;
    var buf: [4096]u8 = undefined;
    if (st.size >= buf.len) return error.TooLong;
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.Unreadable;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    // The size check reads a snapshot; a file grown past it since must not round-trip as a key.
    if (len == buf.len) return error.TooLong;
    defer std.crypto.secureZero(u8, buf[0..len]);
    return a.dupe(u8, trim(buf[0..len])) catch error.OutOfMemory;
}

/// The owner and mode of an open file: `statx` on Linux, whose libc binding Zig leaves out, `fstat` elsewhere.
fn ownerMode(fd: std.c.fd_t) KeyError!struct { uid: u32, mode: u32, size: u64 } {
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        const rc = linux.statx(fd, "", 0x1000, .{ .TYPE = true, .MODE = true, .UID = true, .SIZE = true }, &sx); // AT_EMPTY_PATH
        if (linux.errno(rc) != .SUCCESS) return error.Unreadable;
        return .{ .uid = sx.uid, .mode = sx.mode, .size = sx.size };
    }
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.Unreadable;
    return .{ .uid = @intCast(st.uid), .mode = @intCast(st.mode), .size = @intCast(st.size) };
}

/// Header values and key files exclude surrounding ASCII whitespace alike (RFC 9110 section 5.5).
pub fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

test "key file: mode, owner, trim and refusal rules" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(testing.io, &root_buf)];
    const a = testing.allocator;
    const path = try std.fs.path.join(a, &.{ root, "key" });
    defer a.free(path);
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "  s3cret-key\n" });
    _ = std.c.chmod(path_z, 0o644);
    try testing.expectError(error.GroupOrOtherAccess, readTrimmedKey(a, path));
    _ = std.c.chmod(path_z, 0o600);
    const key = try readTrimmedKey(a, path);
    defer a.free(key);
    try testing.expectEqualStrings("s3cret-key", key);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = " \t\r\n" });
    const empty = try readTrimmedKey(a, path);
    defer a.free(empty);
    try testing.expectEqualStrings("", empty);
    const big = try a.alloc(u8, 5000);
    defer a.free(big);
    @memset(big, 'k');
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = big });
    try testing.expectError(error.TooLong, readTrimmedKey(a, path));
    try testing.expectError(error.NotRegular, readTrimmedKey(a, root));
    const link = try std.fs.path.join(a, &.{ root, "link" });
    defer a.free(link);
    const link_z = try a.dupeSentinel(u8, link, 0);
    defer a.free(link_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "s3cret-key" });
    try testing.expect(std.c.symlink(path_z, link_z) == 0);
    try testing.expectError(error.NotRegular, readTrimmedKey(a, link));
    try testing.expectError(error.Unreadable, readTrimmedKey(a, "/nonexistent/key"));
}
