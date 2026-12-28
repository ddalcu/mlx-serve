//! An authentication header for a curl we spawn. Argv is in the process table every user can
//! read, so the token goes into a pipe that curl inherits and reads as a header file.

const std = @import("std");
const builtin = @import("builtin");

pub const AuthHeader = struct {
    /// The value of curl's `-H`.
    arg: []u8,
    /// The pipe's read end. Windows shows a command line only to its owner and administrators, so
    /// the header rides argv there.
    fd: ?std.posix.fd_t = null,

    /// For curl --config - with a request body following the header on stdin.
    pub fn writeConfig(w: *std.Io.Writer, scheme: enum { bearer, api_key }, token: []const u8) !void {
        if (std.mem.indexOfAny(u8, token, "\r\n\x00") != null) return error.InvalidKey;
        try w.writeAll(if (scheme == .api_key) "header = \"x-api-key: " else "header = \"Authorization: Bearer ");
        try std.json.Stringify.encodeJsonStringChars(token, .{}, w);
        try w.writeAll("\"\n");
    }

    pub fn init(alloc: std.mem.Allocator, token: []const u8) !AuthHeader {
        if (builtin.os.tag == .windows) return .{ .arg = try std.fmt.allocPrint(alloc, "Authorization: Bearer {s}", .{token}) };
        const line = try std.fmt.allocPrint(alloc, "Authorization: Bearer {s}\n", .{token});
        defer alloc.free(line);
        // Written before curl exists, so it must fit the pipe's buffer.
        if (line.len > 16 * 1024) return error.TokenTooLong;
        const fds = try std.Io.Threaded.pipe2(.{ .CLOEXEC = true });
        errdefer _ = std.c.close(fds[0]);
        const written = std.c.write(fds[1], line.ptr, line.len);
        _ = std.c.close(fds[1]);
        if (written != line.len) return error.PipeFailed;
        // The read end stays open in the child.
        if (std.c.fcntl(fds[0], std.c.F.SETFD, @as(c_int, 0)) != 0) return error.PipeFailed;
        return .{ .arg = try std.fmt.allocPrint(alloc, "@/dev/fd/{d}", .{fds[0]}), .fd = fds[0] };
    }

    /// After curl has exited.
    pub fn deinit(self: AuthHeader, alloc: std.mem.Allocator) void {
        alloc.free(self.arg);
        if (builtin.os.tag != .windows) if (self.fd) |fd| {
            _ = std.c.close(fd);
        };
    }
};

/// Test upstream on loopback: answers `count` requests with `reply`, and notes while curl waits
/// whether `token` arrived as its bearer and whether any process's argv shows it.
pub const TestUpstream = struct {
    token: []const u8,
    reply: []const u8,
    count: usize = 1,
    listener: std.posix.fd_t = undefined,
    port: u16 = 0,
    thread: std.Thread = undefined,
    authorized: usize = 0,
    listed: usize = 0,
    /// The control: the waiting curl was in the listing.
    seen: usize = 0,

    pub fn start(self: *TestUpstream) !void {
        self.listener = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        var sa: std.posix.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
        var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
        try std.testing.expect(std.c.bind(self.listener, @ptrCast(&sa), len) == 0);
        try std.testing.expect(std.c.getsockname(self.listener, @ptrCast(&sa), &len) == 0);
        try std.testing.expect(std.c.listen(self.listener, 2) == 0);
        self.port = std.mem.bigToNative(u16, sa.port);
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    pub fn join(self: *TestUpstream) void {
        self.thread.join();
        _ = std.c.close(self.listener);
    }

    fn run(self: *TestUpstream) void {
        for (0..self.count) |_| {
            var fds = [_]std.posix.pollfd{.{ .fd = self.listener, .events = std.posix.POLL.IN, .revents = 0 }};
            if ((std.posix.poll(&fds, 10_000) catch return) == 0) return;
            const client = std.c.accept(self.listener, null, null);
            if (client < 0) return;
            defer _ = std.c.close(client);
            var buf: [8192]u8 = undefined;
            var total: usize = 0;
            while (total < buf.len and std.mem.indexOf(u8, buf[0..total], "\r\n\r\n") == null) {
                const n = std.c.read(client, buf[total..].ptr, buf.len - total);
                if (n <= 0) break;
                total += @intCast(n);
            }
            var want: [256]u8 = undefined;
            const bearer = std.fmt.bufPrint(&want, "\r\nAuthorization: Bearer {s}\r\n", .{self.token}) catch return;
            if (std.mem.indexOf(u8, buf[0..total], bearer) != null) self.authorized += 1;
            var url: [64]u8 = undefined;
            if (inArgv(std.fmt.bufPrint(&url, "127.0.0.1:{d}/", .{self.port}) catch return)) self.seen += 1;
            if (inArgv(self.token)) self.listed += 1;
            _ = std.c.write(client, self.reply.ptr, self.reply.len);
        }
    }

    /// Whether any process's command line matches `pattern` (`pgrep -f` skips itself).
    fn inArgv(pattern: []const u8) bool {
        const a = std.testing.allocator;
        const result = std.process.run(a, std.testing.io, .{ .argv = &.{ "pgrep", "-f", pattern } }) catch return false;
        defer a.free(result.stdout);
        defer a.free(result.stderr);
        return result.term == .exited and result.term.exited == 0;
    }
};
