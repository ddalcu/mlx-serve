//! Linux outside plugins. File checks use the same descriptor as reads, relative to the checked directory.

const std = @import("std");
const linux = std.os.linux;
const Dir = std.Io.Dir;
const File = std.Io.File;

pub const Role = enum { source, directory, settings, installed };

pub fn reason(err: anyerror, comptime role: Role) []const u8 {
    return switch (err) {
        error.SymLinkLoop => if (role == .source) "symlink loop: check the source path" else "symlink refused: replace it with a real file or directory",
        error.NotDir => "not a directory or is a symlink: use a real directory",
        error.NotRegular => if (role == .source) "not a regular file: specify a built .so" else "not a regular file: replace the special file",
        error.NotOwner => "not owned by the current user: use a copy owned by your account",
        error.UnsafeMode => "group- or world-writable: " ++ switch (role) {
            .settings => "run chmod go-w ~/.mlx-serve/plugins.json",
            .directory => "run chmod go-w ~/.mlx-serve/plugins",
            else => "remove write access with chmod go-w or reinstall from a trusted source",
        },
        error.NoHome => "HOME must be a non-empty absolute path",
        error.FileNotFound => "file not found: check the path and build the plugin first",
        error.NoDylibBuilt => "no .so in zig-out/lib: build the plugin first",
        error.SeveralDylibs => "multiple libraries in zig-out/lib: specify one .so file",
        error.Unreadable, error.AccessDenied, error.PermissionDenied => "cannot open: check the path and permissions",
        error.StatFailed => "cannot verify file metadata: check filesystem support for statx",
        error.StreamTooLong => "file too large: check the file contents",
        error.InstallBusy => "installation busy: retry once the other install finishes",
        error.CopyMismatch => "copied library hash mismatch: check the filesystem and retry",
        error.IsDir => "destination is a directory: move it aside and retry",
        else => @errorName(err),
    };
}

fn check(fd: std.c.fd_t, role: Role) !void {
    var st: linux.Statx = undefined;
    const rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true, .UID = true }, &st);
    if (linux.errno(rc) != .SUCCESS or !st.mask.TYPE) return error.StatFailed;
    const S = std.posix.S;
    if (role == .directory) {
        if (st.mode & S.IFMT != S.IFDIR) return error.NotDir;
    } else if (st.mode & S.IFMT != S.IFREG) return error.NotRegular;
    if (role == .source) return;
    if (!st.mask.MODE or !st.mask.UID) return error.StatFailed;
    if (st.uid != std.c.getuid()) return error.NotOwner;
    if (st.mode & 0o022 != 0) return error.UnsafeMode;
}

pub fn openDir(io: std.Io, path: []const u8, create: bool) !Dir {
    const opts: Dir.OpenOptions = .{ .iterate = true, .follow_symlinks = false };
    const dir = if (create)
        try Dir.cwd().createDirPathOpen(io, path, .{ .open_options = opts, .permissions = .fromMode(0o700) })
    else
        try Dir.cwd().openDir(io, path, opts);
    errdefer dir.close(io);
    try check(dir.handle, .directory);
    return dir;
}

pub fn openFile(a: std.mem.Allocator, dir: Dir, path: []const u8, role: Role) !File {
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = std.c.openat(dir.handle, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOCTTY = true, .NOFOLLOW = role != .source, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return switch (std.posix.errno(fd)) {
        .NOENT => error.FileNotFound,
        .LOOP => error.SymLinkLoop,
        else => error.Unreadable,
    };
    errdefer _ = std.c.close(fd);
    try check(fd, role);
    return .{ .handle = fd, .flags = .{ .nonblocking = true } };
}

pub fn hash(io: std.Io, file: File) ![64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [32 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const n = try file.readPositional(io, &.{&buf}, offset);
        if (n == 0) break;
        offset += n;
        if (offset > 1 << 30) return error.StreamTooLong;
        h.update(buf[0..n]);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub fn stage(io: std.Io, dir: Dir, tmp: []const u8, bytes: []const u8, expected: [64]u8) !File {
    const file = try dir.createFile(io, tmp, .{ .exclusive = true, .read = true, .permissions = .fromMode(0o600) });
    errdefer {
        file.close(io);
        dir.deleteFile(io, tmp) catch {};
    }
    try file.writeStreamingAll(io, bytes);
    try file.sync(io);
    const actual = try hash(io, file);
    if (!std.mem.eql(u8, &expected, &actual)) return error.CopyMismatch;
    return file;
}

/// Serialize publishers. Keep the old library linked until the receipt's rename commits the pair.
pub fn publish(io: std.Io, a: std.mem.Allocator, dir: Dir, tmp: []const u8, name: []const u8, json: []const u8) !void {
    const so = try std.fmt.allocPrint(a, "{s}.so", .{name});
    const backup = try std.fmt.allocPrint(a, "{s}.old", .{tmp});
    const path = try std.fmt.allocPrint(a, "{s}.json", .{name});
    var receipt = try dir.createFileAtomic(io, path, .{ .permissions = .fromMode(0o600), .replace = true });
    defer receipt.deinit(io);
    try receipt.file.writeStreamingAll(io, json);
    try receipt.file.sync(io);
    // The CLI holds the lock until the Dir closes. Long-lived callers must unlock after publish.
    if (std.c.flock(dir.handle, std.c.LOCK.EX | std.c.LOCK.NB) != 0) return error.InstallBusy;
    const saved = if (dir.hardLink(so, dir, backup, io, .{})) true else |e| switch (e) {
        error.FileNotFound => false,
        else => return e,
    };
    dir.rename(tmp, dir, so, io) catch |e| {
        if (saved) dir.deleteFile(io, backup) catch {};
        return e;
    };
    receipt.replace(io) catch |e| {
        if (saved) try dir.rename(backup, dir, so, io) else try dir.deleteFile(io, so);
        return e;
    };
    if (saved) dir.deleteFile(io, backup) catch {};
}
