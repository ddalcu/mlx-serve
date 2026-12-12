//! Multi-Mac inference over MLX's distributed group (JACCL = RDMA over
//! Thunderbolt 5, macOS 26.2+). Rank 0 is the server; every other rank is a
//! worker that executes what rank 0 tells it, in lockstep.
const std = @import("std");
const env = @import("../../../env.zig");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const mlx_device = @import("../../../mlx/device.zig");
const crt = @import("../../../sdk/util/crt.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const tp_mod = @import("../../../sdk/bases/tp.zig");
const status = @import("../../../host/status.zig");
const Qwen4Trunk = @import("../../../plugins/qwen4_exp/trunk.zig").Trunk;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const KVCache = @import("../kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const ssmFreeSpecCapture = @import("../ssm/entry.zig").ssmFreeSpecCapture;
const ssmRollbackFromCapture = @import("../ssm/entry.zig").ssmRollbackFromCapture;
const ssmFreeQsaState = @import("../../../plugins/qwen4_exp/qsa/history.zig").ssmFreeQsaState;
const h3_split = @import("../../../plugins/minimax_h3/cluster.zig");
const wire = @import("../../../sdk/util/wire.zig");
const lan = @import("../../../host/lan/lan.zig");
const dsv41_mod = @import("../../../plugins/deepseek_v41/deepseek_v41.zig");
const abi = @import("../../../abi/plugin.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const plugin_config = @import("../plugin/config.zig");
const plugin_driver = @import("../plugin/driver.zig");

pub const Mode = enum {
    /// Each rank owns a contiguous range of layers; the hidden stream hops at the seams.
    pipeline,
    /// Every rank runs every layer on its slice of each MoE expert; one all_sum per MoE layer.
    tensor,
    /// A video DiT whole on every rank, each step's rows split (`h3_split`); the group's
    /// model decides it, never the flag.
    rows,

    pub fn parse(s: []const u8) ?Mode {
        return std.meta.stringToEnum(Mode, s);
    }
};

/// The most ranks a group holds (JACCL's mesh: a cable from every Mac to every other).
pub const max_ranks = 8;

/// How this process joins the group. Each rank names only its OWN RDMA devices: in a pair the
/// one `rdma_enX` whose port faces the peer, past a pair a comma list with the port facing each
/// rank in rank order (its own entry `-` or empty). Ports joined by `+` are several cables to one
/// Mac. JACCL reads only its own row of the device matrix but validates the whole square, so the
/// other rows repeat names.
pub const Config = struct {
    rank: u32,
    size: u32 = 2,
    /// `ip:port` rank 0 listens on; workers connect out (no inbound firewall prompt there). Past a pair
    /// each worker dials rank 0's address on its own cable, so rank 0 listens on every address (`jacclCoordinator`).
    coordinator: []const u8,
    device: []const u8,
};

/// `cfg.device` as one entry per rank: a single device (a pair) faces the one peer.
fn deviceList(cfg: Config, out: *[max_ranks][]const u8) ![]const []const u8 {
    if (cfg.size < 2 or cfg.size > max_ranks or cfg.rank >= cfg.size) return error.DistDeviceList;
    if (std.mem.indexOfScalar(u8, cfg.device, ',') == null) {
        // One port faces one peer only.
        const one = std.mem.trim(u8, cfg.device, " ");
        if (cfg.size != 2 or one.len == 0 or std.mem.eql(u8, one, "-")) return error.DistDeviceList;
        for (out[0..2]) |*d| d.* = one;
        out[cfg.rank] = "-";
        return out[0..2];
    }
    var it = std.mem.splitScalar(u8, cfg.device, ',');
    var n: usize = 0;
    while (it.next()) |raw| : (n += 1) {
        if (n == cfg.size) return error.DistDeviceList;
        const d = std.mem.trim(u8, raw, " ");
        const own = d.len == 0 or std.mem.eql(u8, d, "-");
        if (own != (n == cfg.rank)) return error.DistDeviceList;
        out[n] = d;
    }
    if (n != cfg.size) return error.DistDeviceList;
    return out[0..n];
}

/// Writes the JACCL device matrix for `cfg` into `out`: this rank's row names the port facing each peer; row
/// `r` of another rank repeats those names, with the port facing `r` in this rank's column.
pub fn deviceMatrixJson(cfg: Config, out: []u8) ![]const u8 {
    var lb: [max_ranks][]const u8 = undefined;
    const list = try deviceList(cfg, &lb);
    // A port is one end of one cable, so it is named once. JACCL uses the smallest cable count in the file, so every
    // peer has the same number of cables.
    var ports: [64][]const u8 = undefined;
    var n: usize = 0;
    var wires: ?usize = null;
    for (list, 0..) |d, k| {
        if (k == cfg.rank) continue;
        var it = std.mem.splitScalar(u8, d, '+');
        var c: usize = 0;
        while (it.next()) |raw| : (c += 1) {
            const port = std.mem.trim(u8, raw, " ");
            if (port.len == 0 or std.mem.eql(u8, port, "-") or n == ports.len) return error.DistDeviceList;
            for (ports[0..n]) |q| if (std.mem.eql(u8, port, q)) return error.DistDeviceList;
            ports[n] = port;
            n += 1;
        }
        if ((wires orelse c) != c) return error.DistDeviceList;
        wires = c;
    }
    var w: std.Io.Writer = .fixed(out);
    try w.writeByte('[');
    for (0..cfg.size) |r| {
        if (r != 0) try w.writeByte(',');
        try w.writeByte('[');
        for (0..cfg.size) |c| {
            if (c != 0) try w.writeByte(',');
            if (r == c) try w.writeAll("null") else try writeWires(&w, list[if (c == cfg.rank) r else c]);
        }
        try w.writeByte(']');
    }
    try w.writeByte(']');
    return w.buffered();
}

/// One peer's entry: a port, or ports joined by `+` for several cables to that peer, written as a list. JACCL splits
/// a large message across them. Port k on each Mac is one end of cable k, so every Mac lists them in cable order.
fn writeWires(w: *std.Io.Writer, entry: []const u8) !void {
    if (std.mem.indexOfScalar(u8, entry, '+') == null) return w.print("\"{s}\"", .{entry});
    try w.writeByte('[');
    var it = std.mem.splitScalar(u8, entry, '+');
    var k: usize = 0;
    while (it.next()) |port| : (k += 1) {
        if (k != 0) try w.writeByte(',');
        try w.print("\"{s}\"", .{std.mem.trim(u8, port, " ")});
    }
    try w.writeByte(']');
}

/// The coordinator address JACCL uses on this rank: past a pair rank 0 listens on every address, since each
/// worker reaches it over its own cable and subnet; a worker, and a pair's rank 0, use the address given.
pub fn jacclCoordinator(cfg: Config, out: []u8) ![:0]const u8 {
    const c = try bellAddress(cfg);
    return std.fmt.bufPrintSentinel(out, "{d}.{d}.{d}.{d}:{d}", .{ c.ip4[0], c.ip4[1], c.ip4[2], c.ip4[3], c.port }, 0);
}

/// Where the bell listens (rank 0) or dials (a worker), on the coordinator's port + 1: as `jacclCoordinator`.
fn bellAddress(cfg: Config) !Coordinator {
    var c = try parseCoordinator(cfg.coordinator);
    if (cfg.rank == 0 and cfg.size > 2) c.ip4 = .{ 0, 0, 0, 0 };
    return c;
}

pub const LayerSpan = @import("../../../sdk/weights/shard.zig").LayerSpan;

pub const Shard = @import("../../../sdk/weights/shard.zig").Shard;

pub const headOnly = @import("../../../sdk/weights/shard.zig").headOnly;

pub const Link = struct {
    group: mlx.mlx_distributed_group,
    rank: u32,
    size: u32,
    /// Rank 0: the bell to each worker, by rank (entry 0 unused). A worker: its bell to rank 0, entry 0.
    bells: [max_ranks]Bell = @splat(.{}),

    /// Joins the group. Blocks until every rank has connected to the coordinator.
    pub fn open(io: std.Io, cfg: Config) !Link {
        if (comptime builtin.os.tag != .macos) return error.RdmaUnavailable;
        if (!mlx.mlx_distributed_is_available("jaccl")) {
            log.err("[dist] JACCL is unavailable: RDMA over Thunderbolt needs macOS 26.2+ and `rdma_ctl enable` (Recovery)\n", .{});
            return error.RdmaUnavailable;
        }
        var path_buf: [128]u8 = undefined;
        const path = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/mlx-serve-jaccl-{d}.json", .{std.c.getpid()}, 0);
        var json_buf: [1024]u8 = undefined;
        const json = deviceMatrixJson(cfg, &json_buf) catch |err| {
            log.err("[dist] the device needs one RDMA port per rank in rank order, this rank's own `-`, or ports joined by `+` for several cables to one Mac, the same number for every peer and each port named once ({d} ranks, rank {d}): got \"{s}\"\n", .{ cfg.size, cfg.rank, cfg.device });
            return err;
        };
        {
            const f = try std.Io.Dir.createFileAbsolute(io, path, .{});
            defer f.close(io);
            var wb: [256]u8 = undefined;
            var fw = f.writer(io, &wb);
            try fw.interface.writeAll(json);
            try fw.interface.flush();
        }
        var rank_buf: [16]u8 = undefined;
        var coord_buf: [128]u8 = undefined;
        _ = env.setForeign("MLX_RANK", try std.fmt.bufPrintSentinel(&rank_buf, "{d}", .{cfg.rank}, 0));
        _ = env.setForeign("MLX_JACCL_COORDINATOR", try jacclCoordinator(cfg, &coord_buf));
        _ = env.setForeign("MLX_IBV_DEVICES", path);
        log.info("[dist] joining as rank {d}/{d} via {s}, coordinator {s}\n", .{ cfg.rank, cfg.size, cfg.device, cfg.coordinator });
        // Rank 0 files each worker's bell, by the rank it names, while the group forms. A worker dials its bell
        // before JACCL, so a rank with no bell has not started: the join names it.
        const coord = try bellAddress(cfg);
        var rv: Rendezvous = .{ .listener = if (cfg.rank == 0) Bell.listen(coord, cfg.size - 1) else Bell.none, .size = cfg.size };
        defer rv.close();
        var acceptor: ?std.Thread = if (rv.listener != Bell.none) std.Thread.spawn(.{ .stack_size = 1 << 16 }, Rendezvous.run, .{&rv}) catch null else null;
        defer if (acceptor) |t| {
            rv.stop.store(true, .release);
            t.join();
        };
        var to_host: Bell = if (cfg.rank == 0) .{} else Bell.connect(coord, cfg.rank);
        errdefer if (to_host.open()) {
            _ = std.c.close(to_host.fd);
        };
        if (cfg.size > 2 and cfg.rank != 0 and !to_host.open()) {
            log.err("[dist] rank {d}: no bell connection to rank 0 at {s} (port + 1)\n", .{ cfg.rank, cfg.coordinator });
            return error.DistNoBell;
        }
        var g = mlx.mlx_distributed_group_new();
        mlx.check(mlx.mlx_distributed_init(&g, true, "jaccl")) catch {
            var eb: [512]u8 = undefined;
            log.err("[dist] JACCL init failed: {s}\n", .{mlx.takeError(&eb) orelse "unknown"});
            return error.RdmaInitFailed;
        };
        var rank: c_int = 0;
        var size: c_int = 0;
        if (mlx.mlx_distributed_group_get_rank(&rank, g) != 0 or mlx.mlx_distributed_group_get_size(&size, g) != 0) {
            var eb: [512]u8 = undefined;
            log.err("[dist] JACCL rank/size failed: {s}\n", .{mlx.takeError(&eb) orelse "unknown"});
            return error.RdmaInitFailed;
        }
        var link: Link = .{ .group = g, .rank = @intCast(rank), .size = @intCast(size) };
        if (link.rank != cfg.rank or link.size != cfg.size) return error.RdmaGroupMismatch;
        if (link.rank != 0) {
            // A worker started while rank 0 was down failed its first dial, and JACCL's own retries then met rank 0:
            // rank 0 still files bells for 10 s after the group forms.
            if (!to_host.open()) to_host = Bell.connect(coord, cfg.rank);
            link.bells[0] = to_host;
        } else if (acceptor) |t| {
            // Every worker dialed its bell before the group formed; a late one gets 10 s.
            _ = rv.waitAll(10_000);
            rv.stop.store(true, .release);
            t.join();
            acceptor = null;
            rv.handOver(&link);
        }
        requireBells(&link) catch |err| {
            link.deinit();
            return err;
        };
        log.info("[dist] joined: rank {d} of {d}\n", .{ link.rank, link.size });
        return link;
    }

    /// Protocol v7 requires the TCP bell side channel on every rank (including pairs) so handshake
    /// rejection and collective failure can abort peers out-of-band without deadlocking in JACCL.
    fn requireBells(link: *const Link) !void {
        if (link.rank != 0) {
            if (!link.bells[0].open()) {
                log.err("[dist] rank {d}: no bell connection to rank 0 (port + 1); v7 requires the side channel\n", .{link.rank});
                return error.DistNoBell;
            }
            return;
        }
        var mb: [64]u8 = undefined;
        const missing = missingRanks(bellMask(&link.bells, link.size), link.size, &mb);
        if (missing.len > 0) {
            log.err("[dist] no bell connection from rank {s}: v7 requires the side channel on every peer\n", .{missing});
            return error.DistNoBell;
        }
    }

    pub fn deinit(self: *Link) void {
        for (&self.bells) |*b| if (b.open()) {
            _ = std.c.close(b.fd);
            b.* = .{};
        };
        _ = mlx.mlx_distributed_group_free(self.group);
    }

    /// Next rank clockwise around the N-rank ring (`1 - rank` for a pair).
    pub fn nextRank(self: *const Link) u32 {
        return ringNext(self.rank, self.size);
    }

    /// Previous rank counter-clockwise around the N-rank ring (`1 - rank` for a pair).
    pub fn prevRank(self: *const Link) u32 {
        return ringPrev(self.rank, self.size);
    }

    // The collectives have CPU kernels only, so every op runs on this thread's CPU stream
    // (streams are thread-local); MLX fences the GPU work they read.

    /// Lazy send of `x` to `dst`; the returned array must be evaluated (or depended on).
    pub fn send(self: *const Link, x: mlx.mlx_array, dst: u32) !mlx.mlx_array {
        const cs = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cs);
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_distributed_send(&r, x, @intCast(dst), self.group, cs));
        return r;
    }

    pub fn recv(self: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
        const cs = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cs);
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_distributed_recv(&r, shape.ptr, shape.len, dtype, @intCast(src), self.group, cs));
        return r;
    }

    pub fn allSum(self: *const Link, x: mlx.mlx_array) !mlx.mlx_array {
        const cs = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cs);
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_distributed_all_sum(&r, x, self.group, cs));
        return r;
    }

    /// Every rank's `x` stacked on axis 0 in rank order; the shapes must match.
    pub fn allGather(self: *const Link, x: mlx.mlx_array) !mlx.mlx_array {
        const cs = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cs);
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_distributed_all_gather(&r, x, self.group, cs));
        return r;
    }
};

/// A plain TCP connection beside the RDMA link, on the coordinator's port + 1, one per worker. Rank 0
/// writes one byte before each control message to a worker and the worker sleeps on it before receiving
/// one: JACCL waits by polling the link in a loop, which held a core at 100% while a worker idled. A worker
/// names its rank in the first byte it writes. A `pipe_byte` alone is a DeepSeek-V4.1 tensor pipe step: no message
/// follows it (`OP_DSV41_TP_PIPE`).
const Bell = struct {
    fd: std.c.fd_t = none,

    const msg_byte: u8 = 1;
    const pipe_byte: u8 = 2;

    /// No connection. `fd_t` is a HANDLE on Windows, where a cluster never forms.
    const none: std.c.fd_t = if (builtin.os.tag == .windows) std.os.windows.INVALID_HANDLE_VALUE else -1;

    fn open(b: Bell) bool {
        return b.fd != none;
    }

    fn listen(coord: Coordinator, backlog: u32) std.c.fd_t {
        const fd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return none;
        const one: c_int = 1;
        _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.REUSEADDR, &one, @sizeOf(c_int));
        var sa: std.posix.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, coord.port +% 1), .addr = @bitCast(coord.ip4) };
        if (std.c.bind(fd, @ptrCast(&sa), @sizeOf(std.posix.sockaddr.in)) != 0 or std.c.listen(fd, @intCast(backlog)) != 0) {
            _ = std.c.close(fd);
            return none;
        }
        return fd;
    }

    /// One worker's connection and the rank it names, or null when none came within `ms`.
    fn acceptRank(listener: std.c.fd_t, ms: i32) ?struct { rank: u32, bell: Bell } {
        if (listener == none) return null;
        var fds = [_]std.posix.pollfd{.{ .fd = listener, .events = std.posix.POLL.IN, .revents = 0 }};
        if ((std.posix.poll(&fds, ms) catch return null) == 0) return null;
        const fd = std.c.accept(listener, null, null);
        if (fd < 0) return null;
        const b: Bell = .{ .fd = noDelay(fd) };
        var rb = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        var rank: [1]u8 = undefined;
        if ((std.posix.poll(&rb, 2000) catch 0) == 0 or (if (b.readAll(&rank)) |_| false else |_| true)) {
            _ = std.c.close(fd);
            return null;
        }
        return .{ .rank = rank[0], .bell = b };
    }

    /// A worker's bell: connected, then its rank.
    fn connect(coord: Coordinator, rank: u32) Bell {
        const fd = lan.connectTimeout(coord.ip4, coord.port +% 1, 3000) catch |err| {
            // macOS drops a worker's packets to rank 0 while mlx-serve lacks Local Network access.
            if (err == error.HostUnreachable) log.warn("[dist] worker: no route to the host at {d}.{d}.{d}.{d}; on macOS allow mlx-serve under Privacy & Security > Local Network, and start the worker from launchd or the app rather than an ssh shell\n", .{ coord.ip4[0], coord.ip4[1], coord.ip4[2], coord.ip4[3] });
            return .{};
        };
        const b: Bell = .{ .fd = noDelay(fd) };
        b.writeAll(&[_]u8{@intCast(rank)}) catch {
            _ = std.c.close(fd);
            return .{};
        };
        return b;
    }

    fn noDelay(fd: std.c.fd_t) std.c.fd_t {
        const one: c_int = 1;
        _ = std.c.setsockopt(fd, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, &one, @sizeOf(c_int));
        // An idle bell is read only by its watcher or `wait`: without probes a peer that vanished (a dropped link, the
        // worker's macOS dropping its traffic) leaves it half-open until a request rings it. Probes end it in ~60 s.
        if (comptime builtin.os.tag == .macos) {
            const T = std.posix.TCP;
            _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.KEEPALIVE, &one, @sizeOf(c_int));
            for ([_][2]c_int{ .{ T.KEEPALIVE, 30 }, .{ T.KEEPINTVL, 10 }, .{ T.KEEPCNT, 3 } }) |o|
                _ = std.c.setsockopt(fd, std.posix.IPPROTO.TCP, @intCast(o[0]), &o[1], @sizeOf(c_int));
        }
        return fd;
    }

    fn writeAll(b: Bell, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const n = std.c.write(b.fd, bytes.ptr + off, bytes.len - off);
            if (n <= 0) return error.DistPeerGone;
            off += @intCast(n);
        }
    }

    fn readAll(b: Bell, out: []u8) !void {
        var off: usize = 0;
        while (off < out.len) {
            const n = std.c.read(b.fd, out.ptr + off, out.len - off);
            if (n < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            if (n <= 0) return error.DistPeerGone;
            off += @intCast(n);
        }
    }

    fn ring(b: Bell) !void {
        return b.ringWith(msg_byte);
    }

    fn pipe(b: Bell) !void {
        return b.ringWith(pipe_byte);
    }

    fn ringWith(b: Bell, byte: u8) !void {
        if (!b.open()) return;
        if (std.c.write(b.fd, &[_]u8{byte}, 1) != 1) return error.DistPeerGone;
    }

    /// The byte rank 0 rang (`msg_byte` without a bell: a message follows on the link).
    fn wait(b: Bell) !u8 {
        if (!b.open()) return msg_byte;
        // Steps come a decode tick apart: poll that long before sleeping, so a step does not wait for the kernel to
        // wake this thread.
        if (comptime builtin.os.tag == .macos) {
            var fds = [_]std.posix.pollfd{.{ .fd = b.fd, .events = std.posix.POLL.IN, .revents = 0 }};
            for (0..spin_polls) |_| if ((std.posix.poll(&fds, 0) catch break) > 0) break;
        }
        var x: [1]u8 = undefined;
        while (true) {
            const n = std.c.read(b.fd, &x, 1);
            if (n == 1) return x[0];
            if (n < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.DistPeerGone;
        }
    }

    /// Blocks until the peer is gone (closed or errored: true) or this side closed the fd (false). It only peeks, so
    /// the rings stay for `wait`.
    fn untilGone(b: Bell) bool {
        var fds = [_]std.posix.pollfd{.{ .fd = b.fd, .events = std.posix.POLL.IN, .revents = 0 }};
        while (true) {
            _ = std.posix.poll(&fds, -1) catch return false;
            if (fds[0].revents & std.posix.POLL.NVAL != 0) return false;
            var x: [1]u8 = undefined;
            const n = std.c.recv(b.fd, &x, 1, std.c.MSG.PEEK);
            if (n < 0) switch (std.c._errno().*) {
                @backingInt(std.c.E.INTR) => continue,
                @backingInt(std.c.E.BADF), @backingInt(std.c.E.NOTSOCK) => return false,
                else => return true,
            };
            if (n == 0) return true;
            crt.sleepMs(20); // a ring the inference thread has yet to read
        }
    }
};

/// Rank 0's side of the bells while the group forms: files each connection under the rank it names, a
/// restarted worker's replacing the one before it, until stopped.
const Rendezvous = struct {
    listener: std.c.fd_t,
    size: u32,
    bells: [max_ranks]Bell = @splat(.{}),
    mu: std.atomic.Mutex = .unlocked,
    stop: std.atomic.Value(bool) = .init(false),

    fn lock(self: *Rendezvous) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn run(self: *Rendezvous) void {
        while (!self.stop.load(.acquire)) {
            const got = Bell.acceptRank(self.listener, 100) orelse continue;
            if (got.rank == 0 or got.rank >= self.size) {
                log.warn("[dist] a bell named rank {d} of a {d}-Mac group; closed\n", .{ got.rank, self.size });
                _ = std.c.close(got.bell.fd);
                continue;
            }
            self.lock();
            defer self.mu.unlock();
            if (self.bells[got.rank].open()) _ = std.c.close(self.bells[got.rank].fd);
            self.bells[got.rank] = got.bell;
            cluster().bells_seen.store(bellMask(&self.bells, self.size), .release);
        }
    }

    /// `bellMask` of the bells that have come.
    fn seen(self: *Rendezvous) u32 {
        self.lock();
        defer self.mu.unlock();
        return bellMask(&self.bells, self.size);
    }

    /// Whether every worker's bell came within `ms`.
    fn waitAll(self: *Rendezvous, ms: u32) bool {
        var waited: u32 = 0;
        while (self.seen() != allBells(self.size)) : (waited += 20) {
            if (waited >= ms) return false;
            crt.sleepMs(20);
        }
        return true;
    }

    /// The bells, now `link`'s.
    fn handOver(self: *Rendezvous, link: *Link) void {
        self.lock();
        defer self.mu.unlock();
        link.bells = self.bells;
        self.bells = @splat(.{});
    }

    fn close(self: *Rendezvous) void {
        for (&self.bells) |*b| if (b.open()) {
            _ = std.c.close(b.fd);
            b.* = .{};
        };
        if (self.listener != Bell.none) _ = std.c.close(self.listener);
        self.listener = Bell.none;
    }
};

/// Bit `k` set for each worker `k` of a `size`-Mac group with a bell in `bells`.
fn bellMask(bells: *const [max_ranks]Bell, size: u32) u32 {
    var m: u32 = 0;
    for (1..size) |k| if (bells[k].open()) {
        m |= @as(u32, 1) << @intCast(k);
    };
    return m;
}

/// `bellMask` with every worker's bell.
fn allBells(size: u32) u32 {
    return ((@as(u32, 1) << @intCast(size)) - 1) & ~@as(u32, 1);
}

/// The workers of a `size`-Mac group missing from `mask` (bit `k` = rank `k`), as "2, 3".
fn missingRanks(mask: u32, size: u32, out: []u8) []const u8 {
    var w: std.Io.Writer = .fixed(out);
    for (1..size) |k| {
        if (mask & (@as(u32, 1) << @intCast(k)) != 0) continue;
        if (w.end > 0) w.writeAll(", ") catch break;
        w.print("{d}", .{k}) catch break;
    }
    return w.buffered();
}

/// Zero-timeout polls `Bell.wait` makes before it blocks: some 50 ms.
const spin_polls = 50_000;

const Coordinator = struct { ip4: [4]u8, port: u16 };

fn parseCoordinator(text: []const u8) !Coordinator {
    const colon = std.mem.lastIndexOfScalar(u8, text, ':') orelse return error.DistBadCoordinator;
    var out: Coordinator = .{ .ip4 = undefined, .port = std.fmt.parseInt(u16, text[colon + 1 ..], 10) catch return error.DistBadCoordinator };
    var it = std.mem.splitScalar(u8, text[0..colon], '.');
    for (&out.ip4) |*b| b.* = std.fmt.parseInt(u8, it.next() orelse return error.DistBadCoordinator, 10) catch return error.DistBadCoordinator;
    if (it.next() != null) return error.DistBadCoordinator;
    return out;
}

// ── Wire protocol: fixed int32[8] control messages, then any payload tensor ──

pub const MAGIC = wire.MAGIC;
const VERSION: i32 = 7;
pub const Msg = wire.Msg;
const OP_FORWARD: i32 = 1;
pub const OP_STOP = wire.OP_STOP;
const OP_MOE: i32 = 3;
pub const OP_H3_JOB = wire.OP_H3_JOB;
pub const OP_H3_STEP = wire.OP_H3_STEP;
pub const OP_H3_END = wire.OP_H3_END;
const OP_DSV41: i32 = 7;
const OP_DSV41_TP: i32 = 9;
/// Tensor parallel: one batched step over several states, then the states' positions and ids.
const OP_DSV41_TP_BATCH: i32 = 10;
/// Tensor parallel: rank 0 dropped a state; the others drop theirs.
const OP_DSV41_TP_FREE: i32 = 11;
/// Tensor parallel: what rank 0 did with a prefix-cache snapshot (`dsv41.SnapOp`), for the others' copies.
const OP_DSV41_TP_SNAP: i32 = 12;
/// Tensor parallel: a snapshot rank 0 read from disk (`dsv41.tpLoadPlan`'s tensors), the worker's copy of its cache.
const OP_DSV41_TP_LOAD: i32 = 13;
/// Tensor parallel, a sharded DSpark draft: its states' gens, positions and first tokens (`dsv41.tpWorkerDraft`).
const OP_DSV41_TP_DRAFT: i32 = 14;
/// Never sent: what a worker's `recvMsg` returns for a `Bell.pipe_byte` (`dsv41.tpWorkerPipe`).
const OP_DSV41_TP_PIPE: i32 = 15;
/// Tensor parallel for a `ModelTable.dist` plugin: single-slot or `batched_rows` lockstep forward step.
const OP_PLUGIN_TP: i32 = 17;
/// Handshake ack sent by v7 host to each validated worker before ringing the next rank (disarms worker watchdog).
const OP_HELLO_ACK: i32 = 18;
/// Tensor parallel for a `ModelTable.dist` plugin: release a worker slot's KV + SSM state.
const OP_PLUGIN_TP_FREE: i32 = 19;
/// Tensor parallel for a `ModelTable.dist` plugin: truncate KV to `pos` and roll back SSM from spec verify capture.
const OP_PLUGIN_TP_ROLLBACK: i32 = 20;
pub const OP_RELEASE = wire.OP_RELEASE;

pub const HELLO_HANDSHAKE_TIMEOUT_MS: u32 = 5_000;
pub const MAX_TP_SLOTS: u32 = 32;
pub const MAX_TP_ROWS: u32 = 32_768;
pub const MAX_TP_TOTAL_ROWS: u32 = 65_536;
pub const TP_FLAG_CAPTURE_SPEC: u32 = 1 << 0;
pub const TP_FLAG_UNSUPPORTED_MASK: u32 = ~TP_FLAG_CAPTURE_SPEC;

/// `link` as a plugin's split job talks over it (`sdk/util/wire.zig`).
pub fn wireOf(link: *const Link) wire.Link {
    return .{ .ctx = link, .vt = &WireOps.vt };
}

const WireOps = struct {
    const vt: wire.Link.VTable = .{ .send_op = sendOp_, .recv_op = recvOp_, .send_now = sendNow_, .recv_now = recvNow_, .all_gather = allGather_ };

    fn of(ctx: *const anyopaque) *const Link {
        return @ptrCast(@alignCast(ctx));
    }
    fn sendOp_(ctx: *const anyopaque, m: Msg) anyerror!void {
        return sendOp(of(ctx), m);
    }
    fn recvOp_(ctx: *const anyopaque) anyerror!Msg {
        return recvOp(of(ctx));
    }
    fn sendNow_(ctx: *const anyopaque, x: mlx.mlx_array, dst: u32) anyerror!void {
        return sendNow(of(ctx), x, dst);
    }
    fn recvNow_(ctx: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) anyerror!mlx.mlx_array {
        return recvNow(of(ctx), shape, dtype, src);
    }
    fn allGather_(ctx: *const anyopaque, x: mlx.mlx_array) anyerror!mlx.mlx_array {
        return of(ctx).allGather(x);
    }
};

/// Next rank clockwise in an N-rank ring (`(rank + 1) % size`; equals `1 - rank` for a pair).
pub fn ringNext(rank: u32, size: u32) u32 {
    return (rank + 1) % size;
}

/// Previous rank counter-clockwise in an N-rank ring (`(rank + size - 1) % size`; equals `1 - rank` for a pair).
pub fn ringPrev(rank: u32, size: u32) u32 {
    return (rank + size - 1) % size;
}

/// A control message to the other rank of a two-Mac group (the rows wire pairs two Macs only).
pub fn sendOp(link: *const Link, m: Msg) !void {
    return sendMsg(link, m, 1 - link.rank);
}

pub fn recvOp(link: *const Link) !Msg {
    return recvMsg(link, 1 - link.rank);
}

/// `x` sent and complete before this returns.
pub fn sendNow(link: *const Link, x: mlx.mlx_array, dst: u32) !void {
    const r = try link.send(x, dst);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
}

pub fn recvNow(link: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
    return queuedRecv(link, shape, dtype, src);
}

fn sendMsg(link: *const Link, m: Msg, dst: u32) !void {
    if (link.rank == 0) {
        cluster().tp_live = null;
        try link.bells[dst].ring();
    }
    const shape = [_]c_int{8};
    const a = mlx.mlx_array_new_data(&m, &shape, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    const r = try link.send(a, dst);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
}

fn recvMsg(link: *const Link, src: u32) !Msg {
    if (link.rank != 0 and try link.bells[0].wait() == Bell.pipe_byte) return .{ OP_DSV41_TP_PIPE, 0, 0, 0, 0, 0, 0, 0 };
    const r = try link.recv(&.{8}, .int32, src);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
    const d = mlx.mlx_array_data_int32(r) orelse return error.DistBadMessage;
    var m: Msg = undefined;
    @memcpy(&m, d[0..8]);
    if (link.rank != 0 and m[0] == OP_STOP) cluster().stopping.store(true, .release);
    return m;
}

fn mib(b: u64) i32 {
    return @intCast(@min(b >> 20, std.math.maxInt(i32)));
}

/// Build & runtime compatibility identity verified in v7 `Hello`: full-content SHA-256 over the
/// executable + loaded `libmlx.dylib` + `mlx.metallib`, plus GPU NAX / arch-class parity flags.
pub const CompatIdentity = struct {
    digest: u64,
    arch_flags: u32,
};

/// Bit 0 = NAX supported; bits 1..7 = GPU generation class.
pub fn encodeArchFlags(nax: bool, gpu_gen: u32) u32 {
    return @as(u32, @intFromBool(nax)) | ((gpu_gen & 0x7f) << 1);
}

/// Signals out-of-band abort on `b` via `shutdown(SHUT_RDWR)` so blocked peers and watchers wake
/// immediately with EOF without closing or recycling the OS FD (single close ownership stays in `Link.deinit`).
fn shutdownBell(b: Bell) void {
    if (!b.open()) return;
    if (comptime builtin.os.tag != .windows) {
        _ = std.c.shutdown(b.fd, std.posix.SHUT.RDWR);
    }
}

/// Streams the full regular file at `path` in 64 KiB chunks into `h`; fails closed on embedded NULs,
/// non-regular files (FIFOs, devices, directories), or missing/unreadable/empty files.
pub fn hashFileFull(h: *std.crypto.hash.sha2.Sha256, path: []const u8) !void {
    if (path.len == 0 or path.len >= 4096) return error.DistIdentityUnavailable;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.DistIdentityUnavailable;
    var pbuf: [4096]u8 = undefined;
    @memcpy(pbuf[0..path.len], path);
    pbuf[path.len] = 0;
    const zpath = pbuf[0..path.len :0];
    const fd: c_int = if (comptime builtin.os.tag != .windows) blk: {
        const f = std.c.open(zpath, .{ .ACCMODE = .RDONLY, .NONBLOCK = true });
        if (f < 0) return error.DistIdentityUnavailable;
        if (comptime builtin.os.tag == .linux) {
            const linux = std.os.linux;
            var sx: linux.Statx = undefined;
            const rc = linux.statx(f, "", 0x1000, .{ .TYPE = true, .SIZE = true }, &sx); // AT_EMPTY_PATH
            if (linux.errno(rc) != .SUCCESS or (sx.mode & std.c.S.IFMT) != std.c.S.IFREG or sx.size == 0) {
                _ = std.c.close(f);
                return error.DistIdentityUnavailable;
            }
        } else {
            var st: std.c.Stat = undefined;
            if (std.c.fstat(f, &st) != 0 or (st.mode & std.c.S.IFMT) != std.c.S.IFREG or st.size <= 0) {
                _ = std.c.close(f);
                return error.DistIdentityUnavailable;
            }
        }
        break :blk f;
    } else blk: {
        const f = crt.openRead(zpath);
        if (f < 0) return error.DistIdentityUnavailable;
        break :blk f;
    };
    defer if (comptime builtin.os.tag != .windows) {
        _ = std.c.close(fd);
    } else crt.close(fd);
    var buf: [65536]u8 = undefined;
    var total: u64 = 0;
    while (true) {
        const got = if (comptime builtin.os.tag != .windows)
            std.c.read(fd, &buf, buf.len)
        else
            crt.read(fd, &buf);
        if (got < 0) {
            if (comptime builtin.os.tag != .windows) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            }
            return error.DistIdentityUnavailable;
        }
        if (got == 0) break;
        const n: usize = @intCast(got);
        h.update(buf[0..n]);
        total += n;
    }
    if (total == 0) return error.DistIdentityUnavailable;
    h.update(&[_]u8{0});
    h.update(std.mem.asBytes(&total));
}

fn canonicalPath(path: []const u8, out: *[4096]u8) ?[]const u8 {
    if (path.len == 0 or path.len >= 4096 or std.mem.indexOfScalar(u8, path, 0) != null) return null;
    if (comptime builtin.os.tag == .windows) return path;
    var zbuf: [4096]u8 = undefined;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    const res = std.c.realpath(zbuf[0..path.len :0], out.ptr) orelse return null;
    return std.mem.span(res);
}

fn dylibBasenameMatches(path: []const u8, lib_name: []const u8) bool {
    return std.mem.eql(u8, std.fs.path.basename(path), lib_name);
}

/// Fallible full-content SHA-256 compatibility digest (first 64 bits) over the engine exe, `libmlx.dylib`,
/// and `mlx.metallib`. Refuses missing or unreadable inputs (`error.DistIdentityUnavailable`).
pub fn computeCompatDigestFromPaths(exe_path: ?[]const u8, dylib_path: ?[]const u8, metallib_path: ?[]const u8) !u64 {
    const exe = exe_path orelse return error.DistIdentityUnavailable;
    const dylib = dylib_path orelse return error.DistIdentityUnavailable;
    const metal = metallib_path orelse return error.DistIdentityUnavailable;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try hashFileFull(&h, exe);
    try hashFileFull(&h, dylib);
    try hashFileFull(&h, metal);
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.mem.readInt(u64, out[0..8], .little);
}

fn selfExePath(buf: []u8) ?[]const u8 {
    switch (builtin.os.tag) {
        .macos, .ios, .tvos, .watchos, .visionos, .driverkit, .maccatalyst => {
            var n: u32 = @intCast(buf.len);
            if (std.c._NSGetExecutablePath(buf.ptr, &n) != 0) return null;
            return std.mem.sliceTo(@as([*:0]const u8, @ptrCast(buf.ptr)), 0);
        },
        .linux => {
            const got = std.c.readlink("/proc/self/exe", buf.ptr, buf.len - 1);
            if (got <= 0 or got >= buf.len - 1) return null;
            return buf[0..@intCast(got)];
        },
        else => return null,
    }
}

fn loadedMlxDylibPath(exe: []const u8, buf: []u8) ?[]const u8 {
    const lib_name = if (builtin.os.tag.isDarwin()) "libmlx.dylib" else "libmlx.so";
    if (comptime builtin.os.tag.isDarwin()) {
        const n = std.c._dyld_image_count();
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            const name = std.mem.span(std.c._dyld_get_image_name(i));
            if (dylibBasenameMatches(name, lib_name)) return name;
        }
    }
    const dir = std.fs.path.dirname(exe) orelse return null;
    for ([_][]const u8{ "../../lib/mlx/lib/", "../../../lib/mlx/lib/", "../lib/" }) |rel| {
        const p = std.fmt.bufPrint(buf, "{s}/{s}{s}", .{ dir, rel, lib_name }) catch continue;
        var zbuf: [4096]u8 = undefined;
        if (p.len >= zbuf.len) continue;
        @memcpy(zbuf[0..p.len], p);
        zbuf[p.len] = 0;
        const fd = crt.openRead(zbuf[0..p.len :0]);
        if (fd >= 0) {
            crt.close(fd);
            return p;
        }
    }
    return null;
}

/// Computes this process's full-content compatibility identity; never matches two unavailable ranks.
pub fn localCompatIdentity() !CompatIdentity {
    const digest = cluster().cached_compat_digest orelse blk: {
        var exe_raw_buf: [4096]u8 = undefined;
        const exe_raw = selfExePath(&exe_raw_buf) orelse return error.DistIdentityUnavailable;
        var exe_canon_buf: [4096]u8 = undefined;
        const exe = canonicalPath(exe_raw, &exe_canon_buf) orelse return error.DistIdentityUnavailable;
        var dylib_raw_buf: [4096]u8 = undefined;
        const dylib_raw = loadedMlxDylibPath(exe, &dylib_raw_buf) orelse return error.DistIdentityUnavailable;
        var dylib_canon_buf: [4096]u8 = undefined;
        const dylib = canonicalPath(dylib_raw, &dylib_canon_buf) orelse return error.DistIdentityUnavailable;
        var metal_buf: [4096]u8 = undefined;
        const dir = std.fs.path.dirname(dylib) orelse return error.DistIdentityUnavailable;
        const metal = std.fmt.bufPrint(&metal_buf, "{s}/mlx.metallib", .{dir}) catch return error.DistIdentityUnavailable;
        const d = try computeCompatDigestFromPaths(exe, dylib, metal);
        cluster().cached_compat_digest = d;
        break :blk d;
    };
    const gen = mlx_device.deviceGeneration();
    return .{ .digest = digest, .arch_flags = encodeArchFlags(mlx_device.naxAvailable(), gen.gen) };
}

/// What a worker reports on joining (protocol v7): memory, hostname length, 64-bit compat digest, and GPU arch flags.
const Hello = struct {
    avail_mib: i32,
    total_mib: i32,
    name_len: i32 = 0,
    compat_digest: u64 = 0,
    arch_flags: u32 = 0,

    fn here(name_len: usize) !Hello {
        const id = try localCompatIdentity();
        return .{
            .avail_mib = mib(status.getAvailableMemBytes()),
            .total_mib = mib(status.getTotalMemBytes()),
            .name_len = @intCast(name_len),
            .compat_digest = id.digest,
            .arch_flags = id.arch_flags,
        };
    }

    fn msg(h: Hello) Msg {
        const lo: u32 = @truncate(h.compat_digest);
        const hi: u32 = @truncate(h.compat_digest >> 32);
        return .{ MAGIC, VERSION, h.avail_mib, h.total_mib, h.name_len, @bitCast(lo), @bitCast(hi), @bitCast(h.arch_flags) };
    }

    fn parse(m: Msg) !Hello {
        if (m[0] != MAGIC or m[1] != VERSION) return error.DistProtocolMismatch;
        if (m[4] < 0 or m[4] > 64) return error.DistBadMessage;
        const lo: u64 = @as(u32, @bitCast(m[5]));
        const hi: u64 = @as(u32, @bitCast(m[6]));
        return .{
            .avail_mib = m[2],
            .total_mib = m[3],
            .name_len = m[4],
            .compat_digest = lo | (hi << 32),
            .arch_flags = @bitCast(m[7]),
        };
    }

    fn validateCompat(self: Hello, host_id: CompatIdentity) !void {
        if (self.arch_flags != host_id.arch_flags) return error.DistChipMismatch;
        if (self.compat_digest != host_id.digest) return error.DistBuildMismatch;
    }
};

/// Full 64-bit SHA-256 digest over effective runtime model geometry, RoPE/norm/quant settings,
/// and active local/launch `config_overrides` so mismatched overrides across ranks fail before READY.
pub fn effectiveConfigDigest(cfg: *const model_mod.ModelConfig) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const feed = struct {
        fn bytes(hasher: *std.crypto.hash.sha2.Sha256, s: []const u8) void {
            var lb: [8]u8 = undefined;
            std.mem.writeInt(u64, &lb, s.len, .little);
            hasher.update(&lb);
            hasher.update(s);
        }
        fn u32v(hasher: *std.crypto.hash.sha2.Sha256, v: u32) void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            hasher.update(&b);
        }
        fn f32v(hasher: *std.crypto.hash.sha2.Sha256, v: f32) void {
            u32v(hasher, @bitCast(v));
        }
        fn boolv(hasher: *std.crypto.hash.sha2.Sha256, v: bool) void {
            hasher.update(&[_]u8{@intFromBool(v)});
        }
    };
    feed.bytes(&h, cfg.model_type);
    feed.u32v(&h, cfg.vocab_size);
    feed.u32v(&h, cfg.hidden_size);
    feed.u32v(&h, cfg.intermediate_size);
    feed.u32v(&h, cfg.num_hidden_layers);
    feed.u32v(&h, cfg.num_attention_heads);
    feed.u32v(&h, cfg.num_key_value_heads);
    feed.u32v(&h, cfg.head_dim);
    feed.f32v(&h, cfg.rms_norm_eps);
    feed.u32v(&h, cfg.norm_groups);
    feed.u32v(&h, cfg.hadamard_block);
    feed.f32v(&h, cfg.rope_theta);
    feed.f32v(&h, cfg.rope_local_base_freq);
    feed.f32v(&h, cfg.rope_scaling_factor);
    feed.boolv(&h, cfg.rope_proportional);
    feed.f32v(&h, cfg.rope_proportional_factor);
    feed.boolv(&h, cfg.rope_llama3 != null);
    if (cfg.rope_llama3) |r| {
        feed.f32v(&h, r.factor);
        feed.f32v(&h, r.low_freq_factor);
        feed.f32v(&h, r.high_freq_factor);
        feed.f32v(&h, r.original_max_position_embeddings);
    }
    feed.boolv(&h, cfg.has_sliding_window);
    feed.u32v(&h, cfg.sliding_window);
    feed.u32v(&h, cfg.sliding_window_pattern);
    feed.u32v(&h, cfg.full_attention_interval);
    feed.u32v(&h, cfg.quant_bits);
    feed.u32v(&h, cfg.quant_group_size);
    feed.u32v(&h, @intFromEnum(cfg.quant_mode));
    feed.u32v(&h, cfg.query_pre_attn_scalar);
    feed.boolv(&h, cfg.tie_word_embeddings);
    feed.u32v(&h, @intFromEnum(cfg.hidden_act));
    feed.boolv(&h, cfg.norm_has_offset);
    feed.boolv(&h, cfg.scale_embeddings);
    feed.boolv(&h, cfg.has_pre_ff_norm);
    feed.boolv(&h, cfg.has_qk_norm);
    feed.boolv(&h, cfg.has_attn_sinks);
    feed.f32v(&h, cfg.swiglu_limit);
    feed.f32v(&h, cfg.swiglu_alpha);
    feed.boolv(&h, cfg.swiglu_clamp);
    feed.u32v(&h, cfg.num_experts);
    feed.u32v(&h, cfg.num_experts_per_tok);
    feed.u32v(&h, cfg.moe_intermediate_size);
    feed.u32v(&h, cfg.moe_latent_size);
    feed.u32v(&h, cfg.shared_expert_intermediate_size);
    feed.boolv(&h, cfg.moe_sigmoid_router);
    feed.boolv(&h, cfg.moe_logit_select);
    feed.boolv(&h, cfg.moe_route_norm);
    feed.f32v(&h, cfg.router_scaling_factor);
    feed.u32v(&h, cfg.first_k_dense_replace);
    feed.u32v(&h, cfg.moe_n_group);
    feed.u32v(&h, cfg.moe_topk_group);
    feed.u32v(&h, cfg.max_position_embeddings);
    feed.bytes(&h, cfg.config_overrides_applied orelse "");
    feed.bytes(&h, model_mod.getConfigOverrides() orelse "");
    var out: [32]u8 = undefined;
    h.final(&out);
    const d = std.mem.readInt(u64, out[0..8], .little);
    return if (d == 0) 1 else d;
}

/// What rank 0 asks a worker to load: the model by folder name, then its `modelIdentity`,
/// checked against the worker's own copy, and its part of it.
const Plan = struct {
    mode: Mode,
    span: LayerSpan,
    hidden: i32,
    experts: i32,
    /// DeepSeek-V4.1 tensor: how the sums carry their parts (`TpSumMode`), rank 0's choice.
    sum: u8 = 0,
    /// DeepSeek-V4.1 tensor: rank 0 serves its dense LM head 8-bit, so each worker's rows of it are too.
    head8: bool = false,
    /// DeepSeek-V4.1 tensor: every rank holds its slice of the DSpark stages and drafts (`Shard.stages`).
    stages: bool = false,
    /// 64-bit digest of rank 0's effective `ModelConfig` (including overrides); 0 = unchecked (rows/DiT).
    config_hash: u64 = 0,

    fn msg(p: Plan, name_len: usize) Msg {
        return .{ MAGIC, @backingInt(p.mode), @intCast(p.span.start), @intCast(p.span.end), @intCast(p.span.total), @intCast(name_len), p.hidden, p.experts };
    }
    fn parse(m: Msg) !Plan {
        if (m[0] != MAGIC) return error.DistProtocolMismatch;
        return .{ .mode = @fromBackingInt(@intCast(m[1])), .span = .{ .start = @intCast(m[2]), .end = @intCast(m[3]), .total = @intCast(m[4]) }, .hidden = m[6], .experts = m[7] };
    }
    fn matches(p: Plan, cfg: *const model_mod.ModelConfig) bool {
        if (cfg.num_hidden_layers != p.span.total or cfg.hidden_size != p.hidden or cfg.num_experts != p.experts) return false;
        if (p.config_hash != 0 and effectiveConfigDigest(cfg) != p.config_hash) return false;
        return true;
    }
    fn sendOne(p: Plan, link: *const Link, dst: u32, name: []const u8, id: u64) !void {
        try sendMsg(link, p.msg(name.len), dst);
        try sendBytes(link, name, dst);
        const cfg_lo: u32 = @truncate(p.config_hash);
        const cfg_hi: u32 = @truncate(p.config_hash >> 32);
        try sendMsg(link, .{ MAGIC, @bitCast(@as(u32, @truncate(id))), @bitCast(@as(u32, @truncate(id >> 32))), @intFromBool(p.stages), p.sum, @intFromBool(p.head8), @bitCast(cfg_lo), @bitCast(cfg_hi) }, dst);
    }

    /// Sends the plan for `model_dir` to every worker, each its whole plan before the next; returns that copy's
    /// `modelIdentity`. A worker takes its part from its own rank.
    fn send(p: Plan, link: *const Link, model_dir: []const u8) !u64 {
        const g = cluster().group.?;
        const id = try modelIdentity(g.io, g.allocator, model_dir);
        const name = std.fs.path.basename(model_dir);
        for (1..link.size) |k| try p.sendOne(link, @intCast(k), name, id);
        return id;
    }

    /// Sends each pipeline worker `1..size` its own contiguous `LayerSpan` from `spans`.
    fn sendPipeline(p: Plan, link: *const Link, model_dir: []const u8, spans: []const LayerSpan) !u64 {
        const g = cluster().group.?;
        const id = try modelIdentity(g.io, g.allocator, model_dir);
        const name = std.fs.path.basename(model_dir);
        for (1..link.size) |k| {
            var kp = p;
            kp.span = spans[k];
            try kp.sendOne(link, @intCast(k), name, id);
        }
        return id;
    }
};

/// One copy of a model: its `config.json` and the path and size of every weight file under
/// it, so two folders of one name in another quantization or revision never pair.
fn modelIdentity(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !u64 {
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    const cfg = try dir.readFileAlloc(io, "config.json", allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(cfg);
    var id = std.hash.Wyhash.hash(0, cfg);
    var walker = try dir.walk(allocator);
    defer walker.deinit();
    while (try walker.next(io)) |e| {
        if ((e.kind != .file and e.kind != .sym_link) or !(std.mem.endsWith(u8, e.basename, ".safetensors") or std.mem.endsWith(u8, e.basename, ".bin"))) continue;
        const st = try e.dir.statFile(io, e.basename, .{});
        // Summed, so the walk's order does not matter.
        id +%= std.hash.Wyhash.hash(st.size, e.path);
    }
    return id;
}

/// Worker failure codes in its READY message (0 = ready).
const NOT_FOUND: i32 = 2;
const MISMATCH: i32 = 3;
const LOAD_FAILED: i32 = 1;

/// Whether `layers` can split into `size` non-empty contiguous spans with interior seams on `@max(interval, 1)`.
pub fn pipelineCanSplit(layers: u32, interval: u32, size: u32) bool {
    if (size < 2 or size > max_ranks or layers == 0) return false;
    const g = @max(interval, 1);
    const n_groups = (layers + g - 1) / g;
    return n_groups >= size;
}

/// Distributes `total_units` (`>= avail.len`) proportionally to `avail`, giving every rank at least 1 unit.
fn allocateUnits(total_units: u32, avail: []const u64, out: []u32) void {
    const m = avail.len;
    var sum_w: f64 = 0;
    for (avail) |w| sum_w += @floatFromInt(w);
    var ideal: [max_ranks]f64 = undefined;
    var cur: u32 = 0;
    for (avail, 0..) |w, r| {
        ideal[r] = if (sum_w > 0)
            @as(f64, @floatFromInt(total_units)) * (@as(f64, @floatFromInt(w)) / sum_w)
        else
            @as(f64, @floatFromInt(total_units)) / @as(f64, @floatFromInt(m));
        const floored: u32 = @intFromFloat(@floor(ideal[r]));
        out[r] = @max(@as(u32, 1), floored);
        cur += out[r];
    }
    while (cur < total_units) : (cur += 1) {
        var best: usize = 0;
        var best_rem: f64 = -std.math.inf(f64);
        for (0..m) |r| {
            const rem = ideal[r] - @as(f64, @floatFromInt(out[r]));
            if (rem > best_rem) {
                best_rem = rem;
                best = r;
            }
        }
        out[best] += 1;
    }
    while (cur > total_units) : (cur -= 1) {
        var best: usize = 0;
        var best_over: f64 = -std.math.inf(f64);
        for (0..m) |r| {
            if (out[r] <= 1) continue;
            const over = @as(f64, @floatFromInt(out[r])) - ideal[r];
            if (over > best_over) {
                best_over = over;
                best = r;
            }
        }
        out[best] -= 1;
    }
}

/// Contiguous memory-proportional layer spans across `avail.len` ranks (`2..max_ranks`),
/// covering `0..layers` with every span non-empty and interior cuts on `@max(interval, 1)`.
/// When `first_cut` is set (`--dist-split`), rank 0 holds `[0, first_cut)` and ranks `1..` split the rest.
pub fn chooseSplits(layers: u32, interval: u32, avail: []const u64, first_cut: ?u32, out: *[max_ranks]LayerSpan) ![]const LayerSpan {
    if (avail.len < 2 or avail.len > max_ranks) return error.InvalidArgs;
    const size: u32 = @intCast(avail.len);
    if (!pipelineCanSplit(layers, interval, size)) return error.DistSplitOffInterval;
    const g = @max(interval, 1);
    const n_groups = (layers + g - 1) / g;
    var units: [max_ranks]u32 = @splat(0);
    if (first_cut) |k| {
        if (k == 0 or k >= layers or (interval != 0 and k % interval != 0)) return error.DistSplitOffInterval;
        const g0 = k / g;
        if (g0 >= n_groups or n_groups - g0 < size - 1) return error.DistSplitOffInterval;
        units[0] = g0;
        allocateUnits(n_groups - g0, avail[1..], units[1..size]);
    } else {
        allocateUnits(n_groups, avail, units[0..size]);
    }
    var cur: u32 = 0;
    for (0..size) |r| {
        const next = if (r + 1 == size) layers else @min(cur +| units[r] *| g, layers);
        if (next <= cur) return error.DistSplitOffInterval;
        out[r] = .{ .start = cur, .end = next, .total = layers };
        cur = next;
    }
    return out[0..size];
}

/// One worker as rank 0 knows it: its hello, its host name and what its load left resident (its READY message).
const Remote = struct {
    hello: Hello = .{ .avail_mib = 0, .total_mib = 0 },
    /// The worker's host name, as its LAN sharing names it.
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,
    resident_mib: u32 = 0,

    fn name(r: *const Remote) []const u8 {
        return r.name_buf[0..r.name_len];
    }
};

/// Rank 0's handle on the workers: the group, the split, and how far the worker's caches have advanced.
pub const Peer = struct {
    link: Link,
    mode: Mode,
    /// The model the group serves, by folder name (`--dist-model`, else `--model`).
    model: []const u8,
    split: ?u32,
    /// Each worker by rank (entry 0 unused). A pair's worker is rank 1, which the pipeline and rows wires talk to.
    remotes: [max_ranks]Remote = @splat(.{}),
    /// Set by the first load of `model` (`planFor`), reused by every reload.
    span: LayerSpan = .{ .start = 0, .end = 0, .total = 0 },
    /// Per-rank pipeline spans (`0..link.size`), set alongside `span` for N-rank pipeline groups.
    spans: [max_ranks]LayerSpan = @splat(.{ .start = 0, .end = 0, .total = 0 }),
    shard: ?Shard = null,
    planned: bool = false,
    /// The `modelIdentity` of the copy the plan was made for.
    plan_id: u64 = 0,
    /// DeepSeek-V4.1: the worker's layers in the middle or tail of the trunk.
    remote: ?LayerSpan = null,
    ready: bool = false,
    /// A worker refused or failed its load: it has left, and nothing waits on it again.
    failed: bool = false,
    /// Host aborted this TP group out-of-band after a post-dispatch failure: terminal for this peer so no
    /// subsequent plan/forward/rollback ever enters a synchronous JACCL send or READY receive.
    aborted: bool = false,
    /// Exchanges with the worker since the group formed (`/props` cluster).
    exchanges: u64 = 0,
    /// Tokens the worker's caches hold. Every forward must continue them or start over at 0.
    peer_pos: usize = 0,
    /// Rows mode: each Mac's time for one calibration pass, and the link's measured rate.
    host_calib_us: u64 = 0,
    worker_calib_us: u64 = 0,
    link_bytes_per_us: f64 = 0,
    /// `link` as the rows job talks over it (`rowsPair`).
    split_link: wire.Link = undefined,

    /// A pair's worker (rank 1).
    fn worker(self: *const Peer) *const Remote {
        return &self.remotes[1];
    }

    pub fn workerName(self: *const Peer) []const u8 {
        return self.worker().name();
    }

    /// Hands the stream around the pipeline ring (`0 -> 1 -> ... -> size-1 -> 0`) and returns the
    /// final output stream. Every worker's TCP bell rings before its RDMA hop; rank 1's header + tensor
    /// are chained async ahead of rank 0's receive from the last rank (`prevRank`).
    pub fn hop(self: *Peer, h: mlx.mlx_array, offset: usize) !mlx.mlx_array {
        if (self.aborted) return error.DistWorkerLeft;
        if (!self.ready) try self.awaitReady();
        const sh = mlx.getShape(h);
        log.debug("[dist] hop at {d}: {d}x{d} rows (worker holds {d})\n", .{ offset, sh[0], sh[1], self.peer_pos });
        if (offset != 0 and offset != self.peer_pos) {
            log.err("[dist] forward at {d} but the worker holds {d} tokens: its caches cannot follow this reuse\n", .{ offset, self.peer_pos });
            return error.DistPeerDiverged;
        }
        const hdr: Msg = .{ OP_FORWARD, sh[0], sh[1], @intCast(offset & 0x7fffffff), @intCast(offset >> 31), sh[2], @backingInt(mlx.mlx_array_dtype(h)), 0 };
        // Wake ranks 2..size-1 first so each posts its RDMA recv from `rank - 1` before rank 1's hop arrives.
        for (2..self.link.size) |k| try sendMsg(&self.link, hdr, @intCast(k));
        try self.sendOrdered(self.link.nextRank(), hdr, &.{h});
        self.peer_pos = offset + @as(usize, @intCast(sh[1]));
        self.exchanges += 1;
        return self.recvLike(h);
    }

    /// Tensor mode: one MoE layer's input and router logits to the worker.
    pub fn sendMoe(self: *Peer, x: mlx.mlx_array, logits: mlx.mlx_array, layer: u32) !void {
        if (!self.ready) try self.awaitReady();
        const xs = mlx.getShape(x);
        const ls = mlx.getShape(logits);
        self.exchanges += 1;
        try self.sendOrdered(1, .{ OP_MOE, xs[0], xs[1], xs[2], ls[ls.len - 1], @backingInt(mlx.mlx_array_dtype(x)), @intCast(layer), @backingInt(mlx.mlx_array_dtype(logits)) }, &.{ x, logits });
    }

    /// Receives a tensor shaped like `x` from the previous rank in the ring (`1` in a pair, `size - 1` on rank 0).
    pub fn recvLike(self: *Peer, x: mlx.mlx_array) !mlx.mlx_array {
        return queuedRecv(&self.link, mlx.getShape(x), mlx.mlx_array_dtype(x), self.link.prevRank());
    }

    /// Header, then each payload, chained so the comm stream runs them in order, and
    /// queued now (async) so a receive built after them cannot overtake them.
    fn sendOrdered(self: *Peer, dst: u32, hdr_host: Msg, payload: []const mlx.mlx_array) !void {
        const shape = [_]c_int{8};
        const hdr = mlx.mlx_array_new_data(&hdr_host, &shape, 1, .int32);
        defer _ = mlx.mlx_array_free(hdr);
        try self.link.bells[dst].ring();
        var last = try self.link.send(hdr, dst);
        defer _ = mlx.mlx_array_free(last);
        for (payload) |p| {
            const ordered = try dependsOn(p, last);
            defer _ = mlx.mlx_array_free(ordered);
            const sent = try self.link.send(ordered, dst);
            _ = mlx.mlx_array_free(last);
            last = sent;
        }
        const v = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{last}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_async_eval(v));
    }

    /// The worker holds its part of the copy the plan was made for: another folder of the same
    /// name (another quantization or revision) would pair this Mac's part with the wrong weights.
    fn samePlannedCopy(self: *const Peer, model_dir: []const u8) !void {
        const g = cluster().group.?;
        if (try modelIdentity(g.io, g.allocator, model_dir) == self.plan_id) return;
        log.err("[dist] {s} is not the copy the worker loaded; restart the server to pair with it\n", .{model_dir});
        return error.DistModelMismatch;
    }

    /// Every worker's READY, in rank order.
    fn awaitReady(self: *Peer) !void {
        if (self.aborted) return error.DistWorkerLeft;
        if (self.failed) return error.DistWorkerLoadFailed;
        for (1..self.link.size) |k| {
            const m = try recvMsg(&self.link, @intCast(k));
            if (m[0] != MAGIC or m[1] != 0) {
                self.failed = true;
                switch (m[1]) {
                    NOT_FOUND => log.err("[dist] worker rank {d} has no model named {s} in its model folders\n", .{ k, self.model }),
                    MISMATCH => log.err("[dist] worker rank {d}'s copy of {s} is not the same model (quantization, revision or geometry)\n", .{ k, self.model }),
                    else => log.err("[dist] worker rank {d} failed to load its part of {s}\n", .{ k, self.model }),
                }
                return error.DistWorkerLoadFailed;
            }
            self.remotes[k].resident_mib = @intCast(@max(m[2], 0));
            switch (self.mode) {
                .pipeline => if (self.remote) |r|
                    log.info("[dist] worker rank {d} ready: layers {d}..{d} resident, {d} MiB\n", .{ k, r.start, r.end, m[2] })
                else
                    log.info("[dist] worker rank {d} ready: layers {d}..{d} resident, {d} MiB\n", .{ k, self.spans[k].start, self.spans[k].end, m[2] }),
                .tensor => log.info("[dist] worker rank {d} ready: its 1/{d} of every expert and head resident, {d} MiB\n", .{ k, self.link.size, m[2] }),
                .rows => {
                    self.worker_calib_us = @intCast(m[3]);
                    log.info("[dist] worker ready: the whole DiT resident, {d} MiB\n", .{m[2]});
                },
            }
        }
        self.ready = true;
    }
};

/// A receive completed on the host before anything reads it. A lazy one lets a GPU command
/// buffer wait on it, and MLX signals a buffer's events only when the whole buffer ends: the
/// buffer that computes the payload can then also hold the wait for the reply to it, which
/// deadlocks until Metal's watchdog kills it. Done here, the receive also pairs with the
/// peer's send even when nobody reads it (a warmup that drops its output).
fn queuedRecv(link: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
    _ = cluster().recvs.fetchAdd(1, .acq_rel);
    defer _ = cluster().recvs.fetchSub(1, .acq_rel);
    const r = try link.recv(shape, dtype, src);
    errdefer _ = mlx.mlx_array_free(r);
    try evalOne(r);
    return r;
}

/// `x` that evaluates only after `dep`.
fn dependsOn(x: mlx.mlx_array, dep: mlx.mlx_array) !mlx.mlx_array {
    const ins = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{x}, 1);
    defer _ = mlx.mlx_vector_array_free(ins);
    const deps = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{dep}, 1);
    defer _ = mlx.mlx_vector_array_free(deps);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_depends(&out, ins, deps));
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&r, out, 0));
    return r;
}

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const ClusterState = struct {
    group: ?Group = null,
    cached_compat_digest: ?u64 = null,
    joined: std.atomic.Value(bool) = .init(false),
    joined_link: Link = undefined,
    last_job_buf: [160]u8 = undefined,
    last_job_len: usize = 0,
    /// The inference thread writes the note while `/props` reads it.
    last_job_mu: std.atomic.Mutex = .unlocked,
    last_split: [2]u32 = .{ 0, 0 },
    peer_slot: ?Peer = null,
    /// Round trips since the last timing line, and their totals (µs): the whole exchange and the
    /// worker's share of it.
    timing: struct { n: u32 = 0, round_us: u64 = 0, worker_us: u64 = 0 } = .{},
    /// DeepSeek-V4.1 tensor: the link the forward's sums run over (either rank), and the sums built since the last step
    /// began, which every rank must match step by step.
    tp_link: ?*const Link = null,
    tp_sums: u32 = 0,
    /// Values summed this step: the ranks agree on it as on the count, or their sums pair up wrong.
    tp_values: usize = 0,
    tp_last: struct { p0: usize = 0, rows: usize = 0 } = .{},
    /// Rank 0: the state the workers last stepped, while no other message has reached them since (`sendMsg` clears it).
    tp_live: ?TpLive = null,
    /// What each worker (by rank) said about the group's model when it joined: 0 has it, else NOT_FOUND or
    /// MISMATCH (-1 = not asked: no bell connection).
    copies: [max_ranks]std.atomic.Value(i32) = @splat(.init(-1)),
    /// Each worker's free memory as it answered on joining (MiB), for the load bill.
    free_mib: [max_ranks]std.atomic.Value(u32) = @splat(.init(0)),
    /// Bit `k` set once worker `k`'s bell has come, while the group forms (the join names the rest).
    bells_seen: std.atomic.Value(u32) = .init(0),
    /// The group is ending on purpose (`shutdown`, or a worker that read its stop in `recvMsg`): a bell that closes
    /// now is no loss.
    stopping: std.atomic.Value(bool) = .init(false),
    /// The worker whose bell closed (0: none).
    lost_rank: std.atomic.Value(u32) = .init(0),
    /// The worker's compute time for its last step (µs), sent over the bell after each one.
    worker_us: std.atomic.Value(u32) = .init(0),
    /// Receives from the worker in progress on the inference thread (`queuedRecv`).
    recvs: std.atomic.Value(u32) = .init(0),
};
pub const cluster_shared = @import("../../../sdk/util/shared.zig").Shared(ClusterState, "cluster_state", .{}, @This());
inline fn cluster() *ClusterState {
    return cluster_shared.get();
}

/// The group this server leads (`--dist`): set at startup, while a thread waits
/// for the worker to join; the handshake runs when the group's model loads.
pub const Group = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    mode: Mode,
    model: []const u8,
    split: ?u32,
    /// Macs in the group, rank 0 included.
    size: u32 = 2,
    /// How long after startup a load of the group model that finds a worker missing reads as the group still forming
    /// (0: missing at once, a pair's way). Either way the load fails at once: the inference thread never waits.
    join_timeout_s: u32 = 0,
    /// When the server started waiting for its workers (µs, monotonic).
    started_us: i64 = 0,
};

const JoinState = enum { joined, forming, late };

/// Whether the group has joined, is still forming `waited_ms` after startup, or is past its join timeout.
fn joinState(joined_now: bool, waited_ms: u64, timeout_s: u32) JoinState {
    if (joined_now) return .joined;
    return if (waited_ms < @as(u64, timeout_s) * 1000) .forming else .late;
}
/// The worker's bell connection closed: it left, and JACCL forms a group once per process,
/// so this server must restart to pair again (the app does it, `/props` cluster "worker_gone").
var worker_gone = std.atomic.Value(bool).init(false);

/// Each worker's answer about the group's model, by rank.
fn loadCopies() [max_ranks]i32 {
    var out: [max_ranks]i32 = undefined;
    for (&out, &cluster().copies) |*o, *c| o.* = c.load(.acquire);
    return out;
}

/// The first worker that lacks the group's model, by rank, and why (NOT_FOUND or MISMATCH).
fn firstRefusal(copies: []const i32, size: u32) ?struct { rank: u32, code: i32 } {
    for (1..size) |k| if (copies[k] == NOT_FOUND or copies[k] == MISMATCH) return .{ .rank = @intCast(k), .code = copies[k] };
    return null;
}

/// The `/props` "cluster" object (with its leading comma), empty when this server is
/// not rank 0 of a group: what the app draws the split from.
pub fn propsJson(allocator: std.mem.Allocator) ![]u8 {
    if (peer()) |p| return clusterJson(allocator, p);
    const g = cluster().group orelse return allocator.dupe(u8, "");
    var mb: [64]u8 = undefined;
    return std.fmt.allocPrint(allocator, ",\"cluster\":{{\"mode\":\"{s}\",\"model\":{f},\"joined\":{},\"planned\":false,\"worker_ready\":false,\"worker_model\":\"{s}\",\"worker_gone\":{},\"size\":{d},\"missing_ranks\":\"{s}\",\"lost_rank\":{d}}}", .{
        @tagName(g.mode),                                   std.json.fmt(std.fs.path.basename(g.model), .{}), cluster().joined.load(.acquire), workerCopyName(), worker_gone.load(.acquire), g.size,
        missingRanks(cluster().bells_seen.load(.acquire), g.size, &mb), cluster().lost_rank.load(.acquire),
    });
}

/// The `/v1/models` "machine" fields of a Thunderbolt pair this server leads (with a leading
/// comma), empty when it leads none: its model and whether the other Mac has joined, so that
/// Mac's app can offer to join it.
pub fn pairFields(allocator: std.mem.Allocator) ![]u8 {
    const g = cluster().group orelse return allocator.dupe(u8, "");
    return pairFieldsFor(allocator, std.fs.path.basename(g.model), cluster().joined.load(.acquire));
}

fn pairFieldsFor(allocator: std.mem.Allocator, model: []const u8, has_joined: bool) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"leads\":{f},\"joined\":{}", .{ std.json.fmt(model, .{}), has_joined });
}

fn workerSpan(p: *const Peer, k: usize) LayerSpan {
    if (p.mode != .pipeline) return .{ .start = 0, .end = p.span.total, .total = p.span.total };
    if (p.remote) |r| return r;
    if (p.spans[k].total > 0) return p.spans[k];
    return .{ .start = p.span.end, .end = p.span.total, .total = p.span.total };
}

fn clusterJson(allocator: std.mem.Allocator, p: *const Peer) ![]u8 {
    const sp = p.span;
    while (!cluster().last_job_mu.tryLock()) std.atomic.spinLoopHint();
    defer cluster().last_job_mu.unlock();
    // Rows mode: the worker's speed relative to this Mac and the link, once measured.
    const speed: f64 = if (p.worker_calib_us > 0 and p.host_calib_us > 0) @as(f64, @floatFromInt(p.host_calib_us)) / @as(f64, @floatFromInt(p.worker_calib_us)) else 0;
    // Every worker by rank; the pair's fields above them stay rank 1's.
    var workers: std.Io.Writer.Allocating = .init(allocator);
    defer workers.deinit();
    const copies = loadCopies();
    for (1..p.link.size) |k| {
        const r = &p.remotes[k];
        const wsp = workerSpan(p, k);
        try workers.writer.print("{s}{{\"rank\":{d},\"name\":{f},\"free_mib\":{d},\"total_mib\":{d},\"resident_mib\":{d},\"model\":\"{s}\",\"layers\":[{d},{d}]}}", .{
            if (k > 1) "," else "", k, std.json.fmt(r.name(), .{}), r.hello.avail_mib, r.hello.total_mib, r.resident_mib, copyName(copies[k]), wsp.start, wsp.end,
        });
    }
    const w = p.worker();
    const w1 = workerSpan(p, 1);
    return std.fmt.allocPrint(allocator, ",\"cluster\":{{\"mode\":\"{s}\",\"model\":{f},\"joined\":{},\"planned\":{},\"worker_ready\":{},\"layers\":{d},\"here\":[{d},{d}],\"worker\":[{d},{d}],\"expert_shards\":{d},\"worker_free_mib\":{d},\"worker_total_mib\":{d},\"exchanges\":{d},\"worker_name\":{f},\"worker_speed\":{d:.2},\"link_gbps\":{d:.1},\"last_job\":{f},\"split_rows\":[{d},{d}],\"worker_model\":\"{s}\",\"worker_gone\":{},\"size\":{d},\"lost_rank\":{d},\"workers\":[{s}]}}", .{
        @tagName(p.mode),           std.json.fmt(std.fs.path.basename(p.model), .{}),                     cluster().joined.load(.acquire),  p.planned,               p.ready,              sp.total,                  sp.start,                          sp.end,
        w1.start,                   w1.end,                                                               if (p.shard) |sh| sh.size else 0, w.hello.avail_mib,       w.hello.total_mib,    p.exchanges,               std.json.fmt(p.workerName(), .{}), speed,
        p.link_bytes_per_us / 1000, std.json.fmt(cluster().last_job_buf[0..cluster().last_job_len], .{}), cluster().last_split[0],          cluster().last_split[1], workerCopyName(),     worker_gone.load(.acquire), p.link.size,                       cluster().lost_rank.load(.acquire),
        workers.written(),
    });
}

/// `/props` cluster "worker_model": whether the workers have the group's model (the first that lacks it decides).
fn workerCopyName() []const u8 {
    const copies = loadCopies();
    const size = if (cluster().group) |g| g.size else 2;
    if (firstRefusal(&copies, size)) |r| return copyName(r.code);
    return copyName(copies[1]);
}

fn copyName(code: i32) []const u8 {
    return switch (code) {
        0 => "ok",
        NOT_FOUND => "missing",
        MISMATCH => "different",
        else => "unknown",
    };
}

/// What the last video job did with the worker (`/props` cluster "last_job", and its rows
/// on each Mac, zeros when it ran here alone).
fn noteJob(split: [2]u32, line: []const u8) void {
    while (!cluster().last_job_mu.tryLock()) std.atomic.spinLoopHint();
    defer cluster().last_job_mu.unlock();
    cluster().last_split = split;
    const n = if (line.len <= cluster().last_job_buf.len) line.len else 0;
    @memcpy(cluster().last_job_buf[0..n], line[0..n]);
    cluster().last_job_len = n;
}

/// Rank 0 at shutdown: releases the worker. A peer that vanishes mid-protocol crashes the
/// other side inside Apple's RDMA library, so the group always ends with this message.
pub fn shutdown() void {
    const p = peer() orelse return;
    if (cluster().stopping.swap(true, .acq_rel)) return;
    // The stopped workers post no more receives: a later message (the model's unload) would wait forever.
    p.ready = false;
    // Every worker gets its stop, even past one it did not reach.
    var stopped: u32 = 0;
    for (1..p.link.size) |k| {
        sendMsg(&p.link, .{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k)) catch |err| {
            var eb: [512]u8 = undefined;
            log.warn("[dist] the stop did not reach worker rank {d} ({s}: {s})\n", .{ k, @errorName(err), mlx.takeError(&eb) orelse "" });
            continue;
        };
        stopped += 1;
    }
    if (stopped > 0) log.info("[dist] {d} of {d} workers released\n", .{ stopped, p.link.size - 1 });
}

/// Rank 0, on the inference thread, when the group's model unloads here: every worker frees its
/// part too and waits for the next plan, which the model's next load sends.
pub fn release() void {
    const p = peer() orelse return;
    if (!p.ready) return;
    // Cleared first, and kept cleared past a worker the release missed: the ranks it did reach wait for a plan, and a
    // control message sent as if the model were still loaded would meet that plan's magic word.
    p.planned = false;
    p.ready = false;
    p.remote = null;
    p.shard = null;
    p.spans = @splat(.{ .start = 0, .end = 0, .total = 0 });
    p.peer_pos = 0;
    const released = releaseEach(p.link.size, LinkRelease{ .link = &p.link });
    log.info("[dist] {s} unloaded: {d} of {d} workers released their part\n", .{ std.fs.path.basename(p.model), released, p.link.size - 1 });
}

/// Tells every worker to release its part, past any it cannot reach; returns how many it reached.
fn releaseEach(size: u32, sender: anytype) u32 {
    var released: u32 = 0;
    for (1..size) |k| {
        sender.send(@intCast(k)) catch |err| {
            log.warn("[dist] the release did not reach worker rank {d} ({s})\n", .{ k, @errorName(err) });
            continue;
        };
        released += 1;
    }
    return released;
}

const LinkRelease = struct {
    link: *const Link,
    fn send(self: LinkRelease, rank: u32) !void {
        return sendMsg(self.link, .{ OP_RELEASE, 0, 0, 0, 0, 0, 0, 0 }, rank);
    }
};

/// Rank 0's peer, once `connect` has run.
pub fn peer() ?*Peer {
    return if (cluster().peer_slot) |*p| p else null;
}

/// A plan kept past a failed load fixes what the workers hold: they loaded the DSpark stages, or not, as it said, so a
/// load that now wants the other (the model's `mtp` setting changed) is refused rather than meet workers without them.
fn samePlannedStages(planned: Shard, wants: bool) !void {
    if (planned.stages == wants) return;
    log.err("[dist] the workers loaded their part with DSpark stages {s}, this load wants them {s}; restart the server to change `mtp` for the group\n", .{ if (planned.stages) "split" else "off", if (wants) "split" else "off" });
    return error.DistPlanStale;
}

/// What this rank holds of `model_dir`'s model when it is the group's model: on the first
/// load the split is chosen and the worker told to load its part; reloads reuse it.
pub const Part = union(enum) { span: LayerSpan, shard: Shard, remote: LayerSpan };

pub fn planFor(model_dir: []const u8, config: *const model_mod.ModelConfig) !?Part {
    if (!serves(model_dir)) return null;
    const p = try join();
    if (p.aborted) return error.DistWorkerLeft;
    if (p.planned) {
        try p.samePlannedCopy(model_dir);
        if (p.shard) |sh| if (config.isDsv41()) try samePlannedStages(sh, dsv41DraftShard(cluster().group.?.io, config, model_dir));
    } else try plan(p, config, model_dir);
    if (p.remote) |r| return .{ .remote = r };
    return if (p.shard) |sh| .{ .shard = sh } else .{ .span = p.span };
}

/// Pure, side-effect-free estimate of rank 0's planned pipeline `LayerSpan` across `avail` (free MiB per rank).
pub fn pipelineHostSpanForRanks(g: Group, config: *const model_mod.ModelConfig, avail: []const u64) ?LayerSpan {
    if (g.mode != .pipeline or !supportsPipelineFor(config, g.size)) return null;
    const n: u32 = config.num_hidden_layers;
    if (n == 0 or avail.len < 2 or avail.len > max_ranks or avail.len != g.size) return null;
    for (avail[1..]) |m| if (m == 0) return null;
    var spans_buf: [max_ranks]LayerSpan = undefined;
    const spans = chooseSplits(n, config.full_attention_interval, avail, g.split, &spans_buf) catch return null;
    return spans[0];
}

/// Rank 0's planned or estimated pipeline `LayerSpan` for `model_dir`, or null when `model_dir` is not
/// served on a pipeline group. Used by preflight to bill unsharded rank-0 tensors (embed + head) accurately
/// through a plugin's spanned `WeightHooks.resident_bytes` hook instead of naively scaling by `span / total`.
pub fn pipelineHostSpan(model_dir: []const u8, config: *const model_mod.ModelConfig) ?LayerSpan {
    if (!holds(model_dir)) return null;
    const g = cluster().group.?;
    if (g.mode != .pipeline or !supportsPipelineFor(config, g.size)) return null;
    const n: u32 = config.num_hidden_layers;
    if (n == 0) return null;
    if (peer()) |p| if (p.planned) return p.span;
    if (g.size < 2 or g.size > max_ranks) return null;
    var avail: [max_ranks]u64 = @splat(0);
    avail[0] = status.getAvailableMemBytes() >> 20;
    for (1..g.size) |r| {
        avail[r] = cluster().free_mib[r].load(.acquire);
        if (avail[r] == 0) return null;
    }
    return pipelineHostSpanForRanks(g, config, avail[0..g.size]);
}

/// What this Mac holds of `whole` resident bytes of `model_dir` when its group serves it: its run
/// of layers (or tensor share), chosen as the plan chooses it (or the plan itself once made); `whole` otherwise.
pub fn hostShare(model_dir: []const u8, config: *const model_mod.ModelConfig, whole: u64) u64 {
    if (!holds(model_dir)) return whole;
    const g = cluster().group.?;
    const n: u64 = config.num_hidden_layers;
    if (n == 0) return whole;
    if (peer()) |p| if (p.planned) {
        if (p.mode != .tensor) return whole * p.span.len() / n;
        if (config.isDsv41() or config.isQwen4()) return tensorShare(whole, g.size);
        return tensorShareFor(config, whole, g.size, 0);
    };
    if (g.size < 2 or g.size > max_ranks) return whole;
    var avail: [max_ranks]u64 = @splat(0);
    avail[0] = status.getAvailableMemBytes() >> 20;
    for (1..g.size) |r| avail[r] = cluster().free_mib[r].load(.acquire);
    return shareForRanks(g, config, whole, avail[0..g.size]);
}

/// A tensor rank's bill for legacy DSV4.1/Qwen4: 1/`size` of `whole`, plus a tenth for unsplit tensors.
fn tensorShare(whole: u64, size: u32) u64 {
    const unsplit = whole / 10;
    return whole / size + unsplit;
}

/// Derives the single-source-of-truth `TpPlacement` plan from a `ModelConfig`.
/// Missing or unrecognized geometry yields an invalid placement (`canServe() == false`), so billing falls back to `whole`.
pub fn placementForConfig(config: *const model_mod.ModelConfig, world_size: u32) tp_mod.TpPlacement {
    if (world_size < 2 or config.num_hidden_layers == 0 or config.num_hidden_layers > tp_mod.max_layers or
        config.hidden_size == 0 or config.vocab_size == 0)
    {
        return .{};
    }
    var layer_specs: [tp_mod.max_layers]tp_mod.LayerSpec = undefined;
    var plugin_layout: [tp_mod.max_layers]abi.LayerCache = undefined;
    var n_layout: u32 = 0;
    if (config.plugin) |b| {
        if (b.table.cache.layout) |layout_fn| {
            n_layout = layout_fn(&b.parsed, null, &plugin_layout, plugin_layout.len);
            if (n_layout > plugin_layout.len) return .{};
        }
    }
    const n_layers = config.num_hidden_layers;
    for (0..n_layers) |i| {
        const li: u32 = @intCast(i);
        var mixer: tp_mod.MixerKind = .attention;
        var kv_source: ?u32 = config.getKVSourceLayer(li);
        var kv_heads: u32 = config.num_key_value_heads;
        var head_dim: u32 = config.head_dim;
        if (i < n_layout) {
            const lc = plugin_layout[i];
            mixer = switch (lc.kind) {
                .full, .sliding => .attention,
                .linear => .gdn,
                .ssm => .mamba2,
                .conv => .gated_conv,
                .none => .other_replicated,
            };
            kv_source = if (lc.kv_source >= 0) @intCast(lc.kv_source) else null;
            if (lc.kv_heads > 0) kv_heads = lc.kv_heads;
            if (lc.k_dim > 0) head_dim = lc.k_dim;
        } else if (config.isLinearLayer(li)) {
            mixer = .gdn;
            kv_source = null;
        }
        layer_specs[i] = .{
            .mixer = mixer,
            .heads = config.num_attention_heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .kv_source = kv_source,
            .mlp_intermediate = if (config.num_experts == 0) config.intermediate_size else 0,
            .num_experts = config.num_experts,
            .moe_intermediate = config.moe_intermediate_size,
            .shared_expert_intermediate = config.shared_expert_intermediate_size,
        };
    }
    return tp_mod.TpPlacement.plan(.{
        .hidden_size = config.hidden_size,
        .intermediate_size = config.intermediate_size,
        .moe_intermediate_size = config.moe_intermediate_size,
        .shared_expert_intermediate_size = config.shared_expert_intermediate_size,
        .num_experts = config.num_experts,
        .num_hidden_layers = n_layers,
        .num_attention_heads = config.num_attention_heads,
        .num_key_value_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .vocab_size = config.vocab_size,
        .tie_word_embeddings = config.tie_word_embeddings,
        .quant_bits = config.quant_bits,
        .quant_group_size = config.quant_group_size,
        .layers = layer_specs[0..n_layers],
        .world_size = world_size,
    });
}

/// Per-rank weight bytes for a tensor-parallel plugin derived from `TpPlacement`:
/// `replicated_bytes + sharded_bytes / world_size + (rank == 0 ? untied_head_bytes : 0)`.
/// Falls back conservatively to `whole` when dimensions are missing or unrecognized.
pub fn tensorShareFor(config: *const model_mod.ModelConfig, whole: u64, size: u32, rank: u32) u64 {
    const pl = placementForConfig(config, size);
    if (!pl.canServe()) return whole;
    return pl.rankBytes(whole, rank);
}

/// Local KV head divisor (`world_size` when every KV-owning attention layer is sharded, else 1).
pub fn kvHeadDivFor(config: *const model_mod.ModelConfig, size: u32) u32 {
    const pl = placementForConfig(config, size);
    if (!pl.canServe()) return 1;
    return pl.uniformKvHeadDiv();
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist`.
pub fn pluginHasDist(config: *const model_mod.ModelConfig) bool {
    return plugin_config.hasDist(config);
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` tensor sharding for `size` ranks.
pub fn pluginSupportsTensor(config: *const model_mod.ModelConfig, size: u32) bool {
    return plugin_config.supportsTensor(config, size);
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` pipeline splitting for `size` ranks.
pub fn pluginSupportsPipeline(config: *const model_mod.ModelConfig, size: u32) bool {
    return plugin_config.supportsPipeline(config, size);
}

/// Whether `config` supports N-rank pipeline parallelism (legacy Qwen4 or a pipeline-capable `ModelTable.dist` plugin).
pub fn supportsPipelineFor(config: *const model_mod.ModelConfig, size: u32) bool {
    return config.isQwen4() or pluginSupportsPipeline(config, size);
}

/// Whether `config` supports pipeline parallelism (pair check; see `supportsPipelineFor` for arbitrary `size`).
pub fn supportsPipeline(config: *const model_mod.ModelConfig) bool {
    return supportsPipelineFor(config, 2);
}

/// Pure, side-effect-free estimate of rank 0's share of `whole` across `avail` (`2..max_ranks`, free MiB per rank).
/// Derives pipeline cuts through `chooseSplits` so the preflight bill matches `plan()`.
pub fn shareForRanks(g: Group, config: *const model_mod.ModelConfig, whole: u64, avail: []const u64) u64 {
    const n: u64 = config.num_hidden_layers;
    if (n == 0 or avail.len < 2 or avail.len > max_ranks or avail.len != g.size) return whole;
    for (avail[1..]) |m| if (m == 0) return whole;
    if (config.isDsv41()) {
        if (g.mode == .tensor) return tensorShare(whole, g.size);
        if (g.mode != .pipeline or g.size != 2) return whole;
        const r = dsv41_mod.pairRange(config, avail[0], avail[1]) orelse return whole;
        return whole * (n - (r[1] - r[0])) / n;
    }
    return switch (g.mode) {
        .tensor => if (config.isQwen4() and g.size == 2)
            tensorShare(whole, g.size)
        else if (pluginSupportsTensor(config, g.size))
            tensorShareFor(config, whole, g.size, 0)
        else
            whole,
        .rows => whole,
        .pipeline => blk: {
            if (!supportsPipelineFor(config, g.size)) return whole;
            var spans_buf: [max_ranks]LayerSpan = undefined;
            const spans = chooseSplits(@intCast(n), config.full_attention_interval, avail, g.split, &spans_buf) catch return whole;
            break :blk @intCast(@as(u128, whole) * spans[0].len() / n);
        },
    };
}

/// Whether a Thunderbolt pair holds `model_dir`: the worker joined, so no other load unloads it
/// to make room (an explicit unload still does, on both Macs: `release`).
pub fn holds(model_dir: []const u8) bool {
    return cluster().joined.load(.acquire) and serves(model_dir);
}

/// Whether this server is configured for or joined to an active JACCL distributed cluster (`--dist`).
pub fn isActive() bool {
    if (comptime builtin.os.tag != .macos) return false;
    return cluster().group != null or cluster().joined.load(.acquire);
}

/// Whether `model_dir` is the model this server's group serves.
pub fn serves(model_dir: []const u8) bool {
    if (comptime builtin.os.tag != .macos) return false; // a cluster exists only on macOS
    const g = cluster().group orelse return false;
    return samePath(g.model, model_dir);
}

/// One folder however it is spelled (symlinks, `..`, a trailing slash); a path that does not
/// resolve matches only itself. A folder elsewhere with the same name is another copy.
fn samePath(a: []const u8, b: []const u8) bool {
    if (std.mem.eql(u8, a, b)) return true;
    var za: [std.fs.max_path_bytes]u8 = undefined;
    var zb: [std.fs.max_path_bytes]u8 = undefined;
    var ra: [std.fs.max_path_bytes]u8 = undefined;
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    if (a.len >= za.len or b.len >= zb.len) return false;
    @memcpy(za[0..a.len], a);
    za[a.len] = 0;
    @memcpy(zb[0..b.len], b);
    zb[b.len] = 0;
    const pa = std.c.realpath(@ptrCast(&za), &ra) orelse return false;
    const pb = std.c.realpath(@ptrCast(&zb), &rb) orelse return false;
    return std.mem.eql(u8, std.mem.span(pa), std.mem.span(pb));
}

/// `planRows` as a split job reads it (`h3_split.Pair`).
fn rowsPair(model_dir: []const u8, hidden: i32, blocks: i32) anyerror!h3_split.Pair {
    const p = try planRows(model_dir, hidden, blocks);
    p.split_link = wireOf(&p.link);
    return .{
        .link = &p.split_link,
        .host_calib_us = &p.host_calib_us,
        .link_bytes_per_us = &p.link_bytes_per_us,
        .exchanges = &p.exchanges,
        .worker_calib_us = p.worker_calib_us,
        .worker_free_mib = @as(u64, @intCast(@max(p.worker().hello.avail_mib, 0))) -| p.worker().resident_mib,
    };
}

/// Rows mode: the worker told to load the group's video model whole, and ready.
fn planRows(model_dir: []const u8, hidden: i32, blocks: i32) !*Peer {
    if (cluster().group.?.size > 2) return error.DistNeedsPair; // the rows wire talks to rank 1 alone
    const p = try join();
    if (!p.planned) {
        p.mode = .rows;
        const pl: Plan = .{ .mode = .rows, .span = .{ .start = 0, .end = @intCast(blocks), .total = @intCast(blocks) }, .hidden = hidden, .experts = 0 };
        p.plan_id = try pl.send(&p.link, model_dir);
        p.planned = true;
    } else try p.samePlannedCopy(model_dir);
    if (!p.ready) try p.awaitReady();
    return p;
}

/// Transport adapter for `runHostHandshake` / `runWorkerHandshake` over a live JACCL `Link`.
const LinkHandshake = struct {
    link: *Link,

    fn size(self: *const LinkHandshake) u32 {
        return self.link.size;
    }
    fn ring(self: *LinkHandshake, rank: u32) !void {
        return self.link.bells[rank].ring();
    }
    fn waitBell(self: *LinkHandshake) !u8 {
        return self.link.bells[0].wait();
    }
    fn sendMsgTo(self: *LinkHandshake, m: Msg, dst: u32) !void {
        return sendMsg(self.link, m, dst);
    }
    fn recvMsgFrom(self: *LinkHandshake, src: u32) !Msg {
        return recvMsg(self.link, src);
    }
    fn sendBytesTo(self: *LinkHandshake, bytes: []const u8, dst: u32) !void {
        return sendBytes(self.link, bytes, dst);
    }
    fn recvBytesFrom(self: *LinkHandshake, out: []u8, src: u32) !void {
        return recvBytes(self.link, out, src);
    }
    fn closeAllWorkerBells(self: *LinkHandshake) void {
        abortHandshakeBells(self.link);
    }
    fn closeHostBell(self: *LinkHandshake) void {
        shutdownBell(self.link.bells[0]);
    }
};

/// Publishes `stopping=true, joined=false` FIRST, then shuts down every worker bell (`1..size-1`) out-of-band.
/// Never sends synchronous `OP_STOP` over JACCL on handshake failure (a mismatched peer may be blocked in `sendBytes`
/// and unrung ranks are blocked in `bells[0].wait()`). Uses `shutdown(SHUT_RDWR)` so FD ownership stays with `Link.deinit`.
fn abortHandshakeBells(link: *Link) void {
    cluster().stopping.store(true, .release);
    cluster().joined.store(false, .release);
    for (1..link.size) |r| shutdownBell(link.bells[r]);
}

/// Protocol v7 host handshake over `tr`: rings each rank `1..size-1`, validates `Hello` (version 7, matching
/// full-content compat digest, matching `arch_flags`), drains hostname, and sends `OP_HELLO_ACK` immediately
/// before ringing the next rank. On ANY mismatch or identity error, closes all worker bells out-of-band.
fn runHostHandshake(tr: anytype, host_id_res: anyerror!CompatIdentity, remotes: *[max_ranks]Remote) !void {
    errdefer tr.closeAllWorkerBells();
    const host_id = try host_id_res;
    const n = tr.size();
    for (1..n) |k| {
        const rank: u32 = @intCast(k);
        try tr.ring(rank);
        const r = &remotes[k];
        const m = try tr.recvMsgFrom(rank);
        r.hello = try Hello.parse(m);
        try r.hello.validateCompat(host_id);
        if (r.hello.name_len > 0) try tr.recvBytesFrom(r.name_buf[0..@intCast(r.hello.name_len)], rank);
        r.name_len = @intCast(r.hello.name_len);
        try tr.sendMsgTo(.{ OP_HELLO_ACK, VERSION, 0, 0, 0, 0, 0, 0 }, rank);
        log.info("[dist] worker rank {d} {s}: {d} MiB free of {d}\n", .{ k, r.name(), r.hello.avail_mib, r.hello.total_mib });
    }
}

/// Bounded watchdog for worker `Hello` -> `OP_HELLO_ACK` handshake. Disarmed immediately upon `OP_HELLO_ACK`
/// so a legitimate `groupFits` refusal or delayed model plan past `timeout_ms` never kills a healthy worker.
const HandshakeWatchdog = struct {
    disarmed: std.atomic.Value(bool) = .init(false),
    fired: std.atomic.Value(bool) = .init(false),
    timeout_ms: u32,
    on_timeout: *const fn (?*anyopaque) void,
    ctx: ?*anyopaque,

    fn run(self: *HandshakeWatchdog) void {
        var elapsed: u32 = 0;
        while (elapsed < self.timeout_ms) : (elapsed += 10) {
            if (self.disarmed.load(.acquire)) return;
            crt.sleepMs(10);
        }
        if (self.disarmed.load(.acquire)) return;
        self.fired.store(true, .release);
        self.on_timeout(self.ctx);
    }

    fn disarm(self: *HandshakeWatchdog) void {
        self.disarmed.store(true, .release);
    }
};

/// Protocol v7 worker handshake over `tr`: verifies local identity, waits for host ring, arms `timeout_ms`
/// watchdog, sends `Hello` + hostname, waits for `OP_HELLO_ACK`, and disarms watchdog immediately on ack.
fn runWorkerHandshake(tr: anytype, hello_res: anyerror!Hello, hostname: []const u8, timeout_ms: u32, on_timeout: *const fn (?*anyopaque) void, timeout_ctx: ?*anyopaque) !void {
    const hello = try hello_res;
    _ = try tr.waitBell();
    var wd: HandshakeWatchdog = .{ .timeout_ms = timeout_ms, .on_timeout = on_timeout, .ctx = timeout_ctx };
    const t = try std.Thread.spawn(.{ .stack_size = 1 << 16 }, HandshakeWatchdog.run, .{&wd});
    defer {
        wd.disarm();
        t.join();
    }
    tr.sendMsgTo(hello.msg(), 0) catch |err| {
        if (wd.fired.load(.acquire)) return error.DistProtocolMismatch;
        return err;
    };
    if (hostname.len > 0) {
        tr.sendBytesTo(hostname, 0) catch |err| {
            if (wd.fired.load(.acquire)) return error.DistProtocolMismatch;
            return err;
        };
    }
    const ack = tr.recvMsgFrom(0) catch |err| {
        if (wd.fired.load(.acquire)) return error.DistProtocolMismatch;
        return err;
    };
    if (ack[0] != OP_HELLO_ACK or ack[1] != VERSION) return error.DistProtocolMismatch;
    wd.disarm();
}

/// Every worker's hello, read once, in rank order.
fn join() !*Peer {
    if (cluster().peer_slot == null) {
        const g = cluster().group.?;
        try checkJoined(g);
        if (firstRefusal(&loadCopies(), g.size)) |r| {
            log.err("[dist] worker rank {d} {s} {s}: download the same model there, then join again\n", .{ r.rank, if (r.code == MISMATCH) "has another copy of" else "does not have", std.fs.path.basename(g.model) });
            return error.DistWorkerMissingModel;
        }
        const link = &cluster().joined_link;
        var p: Peer = .{ .link = link.*, .mode = g.mode, .model = g.model, .split = g.split };
        var tr: LinkHandshake = .{ .link = link };
        try runHostHandshake(&tr, localCompatIdentity(), &p.remotes);
        cluster().peer_slot = p;
    }
    return &cluster().peer_slot.?;
}

/// Fails the load at once while a worker is missing (`DistWorkerNotJoined`, a 503): as the group forming until the
/// join timeout, then naming the ranks with no bell. The inference thread serves every other model meanwhile.
fn checkJoined(g: Group) !void {
    const waited: u64 = @intCast(@max(@divTrunc(io_util.nowUsMonotonic(g.io) - g.started_us, 1000), 0));
    const state = joinState(cluster().joined.load(.acquire), waited, g.join_timeout_s);
    if (state == .joined) return;
    const seen = cluster().bells_seen.load(.acquire);
    if (g.size == 2) {
        log.err("[dist] {s} is served with a worker: start `mlx-serve worker` on the other Mac first\n", .{std.fs.path.basename(g.model)});
    } else if (state == .forming) {
        log.info("[dist] {s}: cluster forming ({d} of {d} Macs)\n", .{ std.fs.path.basename(g.model), @popCount(seen) + 1, g.size });
    } else {
        var mb: [64]u8 = undefined;
        const missing = missingRanks(seen, g.size, &mb);
        log.err("[dist] {s} is served by {d} Macs and rank {s} has not joined {d} s after startup: start `mlx-serve worker --rank k --size {d}` there\n", .{ std.fs.path.basename(g.model), g.size, if (missing.len > 0) missing else "(none; the group is still forming)", g.join_timeout_s, g.size });
    }
    return error.DistWorkerNotJoined;
}

/// Whether `size` Macs can serve `config` in `mode`: `size` in `2..max_ranks`, rows pair-only,
/// tensor past a pair for DeepSeek-V4.1 only (dividing heads/groups/experts evenly), and pipeline
/// for `2..max_ranks` (DeepSeek-V4.1 pipeline stays pair-only) with enough layers for every rank.
fn groupFits(mode: Mode, config: *const model_mod.ModelConfig, size: u32) !void {
    if (size < 2 or size > max_ranks) {
        log.err("[dist] --dist-size takes 2..{d} Macs, got {d}\n", .{ max_ranks, size });
        return error.InvalidArgs;
    }
    switch (mode) {
        .rows => if (size > 2) {
            log.err("[dist] {d} Macs cannot run --dist rows: it pairs two Macs\n", .{size});
            return error.DistNeedsPair;
        },
        .tensor => {
            if (pluginSupportsTensor(config, size)) return;
            if (size > 2 and !config.isDsv41()) {
                log.err("[dist] {d} Macs with --dist tensor serve only DeepSeek-V4.1 or a tensor-capable plugin; {s} pairs two\n", .{ size, config.model_type });
                return error.DistNeedsPair;
            }
            if (config.shardUneven(size)) |dim| {
                log.err("[dist] {d} Macs cannot split {s} of {s} evenly\n", .{ size, dim, config.model_type });
                return error.DistShardUneven;
            }
        },
        .pipeline => {
            if (size > 2 and config.isDsv41()) {
                log.err("[dist] {d} Macs with --dist pipeline: DeepSeek-V4.1 pairs two (use --dist tensor for {d})\n", .{ size, size });
                return error.DistNeedsPair;
            }
            if (!config.isDsv41() and !supportsPipelineFor(config, size)) {
                log.err("[dist] {s} has no pipeline-parallel path\n", .{config.model_type});
                return error.DistArchUnsupported;
            }
            if (!pipelineCanSplit(config.num_hidden_layers, config.full_attention_interval, size)) {
                log.err("[dist] {d} Macs cannot split {d} layers of {s} (interval {d}) into non-empty spans\n", .{ size, config.num_hidden_layers, config.model_type, config.full_attention_interval });
                return error.DistSplitOffInterval;
            }
        },
    }
}

fn tensorPlanShard(config: *const model_mod.ModelConfig, size: u32) !Shard {
    if (pluginSupportsTensor(config, size)) return .{ .rank = 0, .size = size };
    if (!config.isQwen4()) return error.DistArchUnsupported;
    if (config.num_experts == 0) return error.DistTensorNeedsMoe;
    return .{ .rank = 0, .size = 2 };
}

fn plan(self: *Peer, config: *const model_mod.ModelConfig, model_dir: []const u8) !void {
    if (self.aborted) return error.DistWorkerLeft;
    try groupFits(self.mode, config, cluster().group.?.size);
    if (config.isDsv41()) return planDsv41(self, config, model_dir);
    const can_pipe = self.mode == .pipeline and supportsPipelineFor(config, self.link.size);
    const can_tensor = self.mode == .tensor and (config.isQwen4() or pluginSupportsTensor(config, self.link.size));
    if (!can_pipe and !can_tensor) {
        log.err("[dist] {s}: this architecture ({s}) has no multi-Mac {s} path yet\n", .{ self.model, config.model_type, @tagName(self.mode) });
        return error.DistArchUnsupported;
    }
    const n = config.num_hidden_layers;
    const pl: Plan = .{ .mode = self.mode, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts), .config_hash = effectiveConfigDigest(config) };
    switch (self.mode) {
        .tensor => {
            self.shard = try tensorPlanShard(config, self.link.size);
            if (pluginSupportsTensor(config, self.link.size))
                log.info("[dist] tensor (plugin): {s} sharded across {d} Macs\n", .{ std.fs.path.basename(self.model), self.link.size })
            else
                log.info("[dist] tensor: each expert of {s} split across this Mac and the worker\n", .{std.fs.path.basename(self.model)});
        },
        .rows => return error.DistArchUnsupported,
        .pipeline => {
            var avail: [max_ranks]u64 = @splat(0);
            avail[0] = status.getAvailableMemBytes() >> 20;
            for (1..self.link.size) |r| {
                if (self.remotes[r].hello.avail_mib <= 0) {
                    log.err("[dist] worker rank {d} reported {d} MiB free memory\n", .{ r, self.remotes[r].hello.avail_mib });
                    return error.InsufficientMemory;
                }
                avail[r] = @intCast(self.remotes[r].hello.avail_mib);
            }
            const spans = try chooseSplits(n, config.full_attention_interval, avail[0..self.link.size], self.split, &self.spans);
            self.span = spans[0];
            for (0..self.link.size) |r| {
                if (r == 0) {
                    log.info("[dist] pipeline: rank 0 layers {d}..{d} of {s} here ({d} MiB free)\n", .{ spans[0].start, spans[0].end, std.fs.path.basename(self.model), avail[0] });
                } else {
                    log.info("[dist] pipeline: rank {d} layers {d}..{d} of {s} ({d} MiB free of {d})\n", .{ r, spans[r].start, spans[r].end, std.fs.path.basename(self.model), self.remotes[r].hello.avail_mib, self.remotes[r].hello.total_mib });
                }
            }
            self.plan_id = try pl.sendPipeline(&self.link, model_dir, spans);
            self.planned = true;
            return;
        },
    }
    self.plan_id = try pl.send(&self.link, model_dir);
    self.planned = true;
}

/// DeepSeek-V4.1: the worker takes a run of layers its share of the memory holds, cut where
/// no layer reads another Mac's state (`deepseek_v41.pairRange`); the stream and mix cross twice.
fn planDsv41(self: *Peer, config: *const model_mod.ModelConfig, model_dir: []const u8) !void {
    const n = config.num_hidden_layers;
    switch (self.mode) {
        .pipeline => {},
        .tensor => {
            const stages = dsv41DraftShard(cluster().group.?.io, config, model_dir);
            self.shard = .{ .rank = 0, .size = self.link.size, .stages = stages };
            log.info("[dist] tensor: every expert and attention head of {s} split across {d} Macs; DSpark {s}\n", .{ std.fs.path.basename(self.model), self.link.size, if (stages) "drafts on every rank" else "is off (turned off, or the pack ships no stages)" });
            const pl: Plan = .{ .mode = .tensor, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts), .stages = stages, .sum = @intFromEnum(try dsv41_mod.tpSumWanted()), .head8 = dsv41_mod.head8Wanted(), .config_hash = effectiveConfigDigest(config) };
            self.plan_id = try pl.send(&self.link, model_dir);
            self.planned = true;
            cluster().tp_link = &self.link;
            dsv41_mod.clusterHooks().tp_sum = &dsv41TpSum;
            dsv41_mod.clusterHooks().tp_gather = &dsv41TpGather;
            dsv41_mod.clusterHooks().tp_step = &dsv41TpStep;
            dsv41_mod.clusterHooks().tp_pipe = if (tpPipeWanted(&self.link)) &dsv41TpPipe else null;
            log.info("[dist] tensor: decode steps {s}\n", .{if (dsv41_mod.tpPipeOn()) "keep their token on the GPU, each rung on the bells alone" else "each send their id in a header (a worker has no bell)"});
            dsv41_mod.clusterHooks().tp_batch = &dsv41TpBatch;
            dsv41_mod.clusterHooks().tp_draft = &dsv41TpDraft;
            dsv41_mod.clusterHooks().tp_free = &dsv41TpFree;
            dsv41_mod.clusterHooks().tp_snap = &dsv41TpSnap;
            dsv41_mod.clusterHooks().tp_load = &dsv41TpLoad;
            return;
        },
        .rows => {
            log.err("[dist] {s}: DeepSeek-V4.1 splits by layers or experts (--dist pipeline|tensor)\n", .{self.model});
            return error.DistArchUnsupported;
        },
    }
    const mine: u64 = status.getAvailableMemBytes() >> 20;
    const r = dsv41_mod.pairRange(config, mine, @intCast(self.worker().hello.avail_mib)) orelse return error.DistSplitOffInterval;
    self.remote = .{ .start = @intCast(r[0]), .end = @intCast(r[1]), .total = n };
    self.span = .{ .start = 0, .end = @intCast(n - (r[1] - r[0])), .total = n };
    log.info("[dist] pipeline: layers {d}..{d} of {s} on the worker ({d} MiB free of {d}), the other {d} here ({d} MiB free)\n", .{ r[0], r[1], std.fs.path.basename(self.model), self.worker().hello.avail_mib, self.worker().hello.total_mib, n - (r[1] - r[0]), mine });
    const pl: Plan = .{ .mode = .pipeline, .span = self.remote.?, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts), .config_hash = effectiveConfigDigest(config) };
    self.plan_id = try pl.send(&self.link, model_dir);
    self.planned = true;
    dsv41_mod.clusterHooks().pair_exchange = &dsv41Exchange;
}

/// DeepSeek-V4.1 tensor, every rank: `x` summed over the group, lazily on this thread's CPU stream.
fn dsv41TpSum(x: mlx.mlx_array) anyerror!mlx.mlx_array {
    const link = cluster().tp_link orelse return error.DistWorkerNotJoined;
    cluster().tp_sums += 1;
    cluster().tp_values += mlx.mlx_array_size(x);
    return link.allSum(x);
}

/// DeepSeek-V4.1 tensor, every rank: every rank's `x` stacked on axis 0 in rank order, lazily on this thread's CPU
/// stream (each rank's slice of the logits, `deepseek_v41.headLogits`).
fn dsv41TpGather(x: mlx.mlx_array) anyerror!mlx.mlx_array {
    const link = cluster().tp_link orelse return error.DistWorkerNotJoined;
    return link.allGather(x);
}

/// The sums the step before this one built, logged where a prompt step ends or the count is not a decode step's.
fn noteTpStep(p0: usize, rows: usize) void {
    const c = cluster();
    if (c.tp_last.rows > 0 and (c.tp_last.rows > 1 or c.tp_sums != 80)) log.info("[dist] tensor step at {d}: {d} rows, {d} sums of {d} values\n", .{ c.tp_last.p0, c.tp_last.rows, c.tp_sums, c.tp_values });
    c.tp_sums = 0;
    c.tp_values = 0;
    c.tp_last = .{ .p0 = p0, .rows = rows };
}

/// Host, DeepSeek-V4.1 tensor: one step's ids to the worker, which runs the same forward on its halves.
fn dsv41TpStep(ids: []const u32, p0: usize, snap: bool, all: bool, verify: bool, gen: u64, images: ?mlx.mlx_array) anyerror!void {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    noteTpStep(p0, ids.len);
    // Ids fit an int32 (the vocabulary is checked before any forward).
    const a = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    self.exchanges += 1;
    const flags = @as(i32, @intFromBool(snap)) | @as(i32, @intFromBool(all)) << 1 | @as(i32, @intFromBool(verify)) << 2 | @as(i32, @intFromBool(images != null)) << 3;
    // Sent now, on the CPU stream alone: `sendOrdered` chains its sends through the GPU stream, and a GPU wait on a send
    // that blocks until the worker's receive deadlocked MLX's fast fences. Each worker gets its whole step before the
    // next, and all of them before this rank builds the step's first sum: a worker blocks only in a sum, which needs
    // every rank, so no send waits on a rank that waits on another.
    for (1..self.link.size) |k| {
        const dst: u32 = @intCast(k);
        try sendMsg(&self.link, tpHeader(ids, p0, flags, gen), dst);
        if (ids.len > 1) try sendNow(&self.link, a, dst);
        if (images) |r| try sendNow(&self.link, r, dst);
    }
    cluster().tp_live = TpLive.after(gen, p0 + ids.len, verify);
}

/// What rank 0 last told the workers of a DeepSeek-V4.1 tensor state: the one they stepped and where it now stands.
/// A step that opens a verify leaves none: the workers follow it only with the next header (`followVerify`).
const TpLive = struct {
    gen: u64,
    n: usize,

    fn after(gen: u64, end: usize, verify: bool) ?TpLive {
        return if (verify) null else .{ .gen = gen, .n = end };
    }

    fn follows(live: ?TpLive, gen: u64, n: usize) bool {
        const l = live orelse return false;
        return l.gen == gen and l.n == n;
    }
};

/// Host, DeepSeek-V4.1 tensor: the next decode step on the state the workers last stepped, rung on each bell alone;
/// every rank takes the step's token from rank 0 in its graph (`dsv41.tpToken`). False when the workers did not last
/// step `gen` to `n`, or heard anything since: the step goes with its header.
fn dsv41TpPipe(gen: u64, n: usize) anyerror!bool {
    const self = peer() orelse return error.DistWorkerNotJoined;
    const c = cluster();
    if (!TpLive.follows(c.tp_live, gen, n)) return false;
    noteTpStep(n, 1);
    self.exchanges += 1;
    for (1..self.link.size) |k| try self.link.bells[k].pipe();
    c.tp_live = .{ .gen = gen, .n = n + 1 };
    return true;
}

/// Rank 0 hands plain decode steps over by bell alone when every worker has its bell. Workers follow whatever their
/// bell says.
fn tpPipeWanted(link: *const Link) bool {
    return bellMask(&link.bells, link.size) == allBells(link.size);
}

/// Host: one batched step over the states `gens`, each at its position `p0s[k]` with its ids `chunks[k]`.
fn dsv41TpBatch(gens: []const u64, p0s: []const usize, chunks: []const []const u32, verify: bool) anyerror!void {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    var rows: usize = 0;
    for (chunks) |ch| rows += ch.len;
    noteTpStep(p0s[0], rows);
    const body = try std.heap.page_allocator.alloc(i32, tpBatchLen(gens.len, rows));
    defer std.heap.page_allocator.free(body);
    tpBatchPack(body, gens, p0s, chunks);
    const a = mlx.mlx_array_new_data(body.ptr, &[_]c_int{@intCast(body.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    self.exchanges += 1;
    for (1..self.link.size) |k| {
        try sendMsg(&self.link, .{ OP_DSV41_TP_BATCH, @intCast(gens.len), @intCast(rows), @intFromBool(verify), 0, 0, 0, 0 }, @intCast(k));
        try sendNow(&self.link, a, @intCast(k));
    }
}

/// Whether rank 0's DSpark stages load and split across the group: the pack declares them, ships their weights and the
/// plugin loads them (`dsparkWanted`).
fn dsv41DraftShard(io: std.Io, config: *const model_mod.ModelConfig, model_dir: []const u8) bool {
    const binding = config.plugin orelse return false;
    const cfg = @import("../../../plugins/deepseek_v41/config.zig").of(&binding.parsed);
    return cfg.dsparkStages() > 0 and dsv41_mod.dsparkWanted(cfg, null, config.mtp_override) and dsv41_mod.packShipsStages(io, model_dir);
}

/// Host: a sharded DSpark draft over the states `gens`, each at `p0s[k]` drafting from `t1s[k]` (a batch body with one
/// id a state). Its sums are not a step's: the tally restarts with no rows, so the next step logs only its own.
fn dsv41TpDraft(gens: []const u64, p0s: []const usize, t1s: []const u32) anyerror!void {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    noteTpStep(p0s[0], 0);
    var chunks: [dsv41_mod.region_rows][]const u32 = undefined;
    for (chunks[0..t1s.len], t1s) |*ch, *t| ch.* = t[0..1];
    var body: [tpBatchLen(dsv41_mod.region_rows, dsv41_mod.region_rows)]i32 = undefined;
    const len = tpBatchLen(gens.len, gens.len);
    tpBatchPack(body[0..len], gens, p0s, chunks[0..gens.len]);
    const a = mlx.mlx_array_new_data(&body, &[_]c_int{@intCast(len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    for (1..self.link.size) |k| {
        try sendMsg(&self.link, .{ OP_DSV41_TP_DRAFT, @intCast(gens.len), 0, 0, 0, 0, 0, 0 }, @intCast(k));
        try sendNow(&self.link, a, @intCast(k));
    }
}

/// Host: the state `gen` is gone; the workers drop their copies.
fn dsv41TpFree(gen: u64) void {
    const self = peer() orelse return;
    if (!self.ready) return;
    sendAll(&self.link, .{ OP_DSV41_TP_FREE, @intCast(gen & 0x7fffffff), @intCast(gen >> 31), 0, 0, 0, 0, 0 });
}

/// A control message with no payload to every worker. Best effort, like the pair's: a worker it misses has left,
/// and the bell's watcher ends the group.
fn sendAll(link: *const Link, m: Msg) void {
    for (1..link.size) |k| sendMsg(link, m, @intCast(k)) catch |err| log.warn("[dist] op {d} did not reach worker rank {d} ({s})\n", .{ m[0], k, @errorName(err) });
}

/// Fallible control broadcast for frames that commit ranks to a lockstep collective: propagates any send failure
/// so the caller immediately aborts the group out-of-band rather than letting a subset of ranks hang in `allSum`.
fn sendAllChecked(link: *const Link, m: Msg) !void {
    for (1..link.size) |k| try sendMsg(link, m, @intCast(k));
}

/// Aborts an active TP group out-of-band after a post-dispatch host failure: marks the peer terminally
/// aborted (so retries fail immediately with `DistWorkerLeft` without waiting on a READY receive, and slot
/// cleanup never blocks sending `OP_PLUGIN_TP_FREE` to a stuck worker) and shuts down all worker bells after
/// publishing `stopping=true, joined=false` so every worker's `watchHost` exits cleanly instead of hanging in `allSum`.
pub fn abortHostTpGroup(self: *Peer) void {
    self.aborted = true;
    self.failed = true;
    self.ready = false;
    self.planned = false;
    abortHandshakeBells(&self.link);
}

/// Host: the snapshot `id` it read from disk, as its ids and then `dsv41.tpLoadPlan`'s tensors in order.
fn dsv41TpLoad(id: u64, ids: []const u32, tensors: []const mlx.mlx_array) anyerror!void {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    const a = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    const t0 = io_util.nowUsMonotonic(cluster().group.?.io);
    var bytes: usize = 0;
    for (tensors) |t| bytes += mlx.mlx_array_size(t) * mlx.mlx_array_itemsize(t);
    // One worker after another, each its whole snapshot.
    for (1..self.link.size) |k| {
        const dst: u32 = @intCast(k);
        try sendMsg(&self.link, .{ OP_DSV41_TP_LOAD, @intCast(id & 0x7fffffff), @intCast(id >> 31), @intCast(ids.len & 0x7fffffff), @intCast(ids.len >> 31), @intCast(tensors.len), 0, 0 }, dst);
        try sendNow(&self.link, a, dst);
        for (tensors) |t| try sendNow(&self.link, t, dst);
    }
    if (self.link.size > 2) log.info("[dist] snapshot {d}: {d} MiB to {d} workers in {d} ms\n", .{ id, bytes >> 20, self.link.size - 1, @divTrunc(io_util.nowUsMonotonic(cluster().group.?.io) - t0, 1000) });
}

/// Host: what it did with a snapshot (`dsv41.SnapOp`); the worker does the same with its copy.
fn dsv41TpSnap(op: dsv41_mod.SnapOp, a: u64, b: u64) void {
    const self = peer() orelse return;
    if (!self.ready) return;
    sendAll(&self.link, .{ OP_DSV41_TP_SNAP, @intFromEnum(op), @intCast(a & 0x7fffffff), @intCast(a >> 31), @intCast(b & 0x7fffffff), @intCast(b >> 31), 0, 0 });
}

/// A tensor step's header: its rows, position, flags, the state it advances and, for one row, the id itself.
fn tpHeader(ids: []const u32, p0: usize, flags: i32, gen: u64) Msg {
    return .{ OP_DSV41_TP, @intCast(ids.len), @intCast(p0 & 0x7fffffff), @intCast(p0 >> 31), flags, if (ids.len == 1) @intCast(ids[0]) else 0, @intCast(gen & 0x7fffffff), @intCast(gen >> 31) };
}

fn joined(lo: i32, hi: i32) u64 {
    return @as(u64, @intCast(lo)) | (@as(u64, @intCast(hi)) << 31);
}

/// A batched step's body: per state its gen and position (two halves each) and its row count, then every row's id.
fn tpBatchLen(states: usize, rows: usize) usize {
    return 5 * states + rows;
}

fn tpBatchPack(out: []i32, gens: []const u64, p0s: []const usize, chunks: []const []const u32) void {
    var at = 5 * gens.len;
    for (gens, p0s, chunks, 0..) |g, p, ch, k| {
        out[5 * k ..][0..5].* = .{ @intCast(g & 0x7fffffff), @intCast(g >> 31), @intCast(p & 0x7fffffff), @intCast(p >> 31), @intCast(ch.len) };
        for (ch, out[at..][0..ch.len]) |t, *o| o.* = @intCast(t);
        at += ch.len;
    }
}

/// State `k` of a batched step's body: its gen, position and ids (pointing into `body`).
fn tpBatchState(body: []const i32, states: usize, k: usize) struct { gen: u64, p0: usize, ids: []const u32 } {
    var at = 5 * states;
    for (0..k) |j| at += @intCast(body[5 * j + 4]);
    const e = body[5 * k ..][0..5];
    const ids: [*]const u32 = @ptrCast(body.ptr + at);
    return .{ .gen = joined(e[0], e[1]), .p0 = @intCast(joined(e[2], e[3])), .ids = ids[0..@intCast(e[4])] };
}

test "dist: a lost worker ends a tensor pair at once, a pipeline pair at its next receive" {
    try std.testing.expect(exitWaitsForRecv(2, .pipeline));
    try std.testing.expect(exitWaitsForRecv(2, .rows));
    try std.testing.expect(!exitWaitsForRecv(2, .tensor));
    try std.testing.expect(!exitWaitsForRecv(3, .pipeline));
}

test "tensor step header: one id and the state's gen ride in it" {
    const m = tpHeader(&.{129279}, (1 << 33) + 5, 4, (1 << 40) + 3);
    try std.testing.expectEqual(@as(i32, 129279), m[5]);
    try std.testing.expectEqual(@as(i32, 4), m[4]);
    try std.testing.expectEqual(@as(u64, (1 << 33) + 5), joined(m[2], m[3]));
    try std.testing.expectEqual(@as(u64, (1 << 40) + 3), joined(m[6], m[7]));
    try std.testing.expectEqual(@as(i32, 0), tpHeader(&.{ 1, 2 }, 0, 0, 1)[5]);
}

test "dist N-rank: rank 0 pipes a decode step only on the state the workers last stepped, where they left it" {
    const live = TpLive.after(7, 40, false);
    try std.testing.expect(TpLive.follows(live, 7, 40));
    try std.testing.expect(!TpLive.follows(live, 7, 39));
    try std.testing.expect(!TpLive.follows(live, 8, 40));
    try std.testing.expect(TpLive.after(7, 40, true) == null);
    try std.testing.expect(!TpLive.follows(null, 7, 40));
}

test "tensor batched step body: every state's gen, position and ids come back in order" {
    const gens = [_]u64{ 7, (1 << 35) + 1 };
    const p0s = [_]usize{ 40, (1 << 32) + 9 };
    const chunks = [_][]const u32{ &.{ 5, 6, 7 }, &.{129279} };
    var body: [tpBatchLen(2, 4)]i32 = undefined;
    tpBatchPack(&body, &gens, &p0s, &chunks);
    for (0..2) |k| {
        const e = tpBatchState(&body, 2, k);
        try std.testing.expectEqual(gens[k], e.gen);
        try std.testing.expectEqual(p0s[k], e.p0);
        try std.testing.expectEqualSlices(u32, chunks[k], e.ids);
    }
}

/// Host, DeepSeek-V4.1: one step's stream and mix through the worker's layers and back.
fn dsv41Exchange(x: mlx.mlx_array, pre: mlx.mlx_array, p0: usize, snap: bool, verify: bool) anyerror![2]mlx.mlx_array {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    const xs = mlx.getShape(x);
    const t0 = io_util.nowUsMonotonic(cluster().group.?.io);
    defer noteRoundTrip(io_util.nowUsMonotonic(cluster().group.?.io) - t0);
    try self.sendOrdered(1, .{ OP_DSV41, xs[0], @intCast(p0 & 0x7fffffff), @intCast(p0 >> 31), @as(i32, @intFromBool(snap)) | @as(i32, @intFromBool(verify)) << 1, xs[1], @backingInt(mlx.mlx_array_dtype(x)), @backingInt(mlx.mlx_array_dtype(pre)) }, &.{ x, pre });
    self.exchanges += 1;
    const xo = try queuedRecv(&self.link, xs, mlx.mlx_array_dtype(x), 1);
    errdefer _ = mlx.mlx_array_free(xo);
    return .{ xo, try queuedRecv(&self.link, mlx.getShape(pre), mlx.mlx_array_dtype(pre), 1) };
}

/// Every 64 round trips: what one took, and how much of it the worker computed (the rest is the
/// link, both sends and the hand-off). The worker's time arrives over the bell, a step late.
fn noteRoundTrip(us: i64) void {
    cluster().timing.n += 1;
    cluster().timing.round_us += @intCast(@max(us, 0));
    cluster().timing.worker_us += cluster().worker_us.load(.acquire);
    if (cluster().timing.n < 64) return;
    const n: f64 = @floatFromInt(cluster().timing.n);
    const round = @as(f64, @floatFromInt(cluster().timing.round_us)) / n / 1000;
    const work = @as(f64, @floatFromInt(cluster().timing.worker_us)) / n / 1000;
    log.info("[dist] timing over {d} steps: round trip {d:.2} ms = worker {d:.2} ms + link {d:.2} ms\n", .{ cluster().timing.n, round, work, round - work });
    cluster().timing = .{};
}

/// Worker, DeepSeek-V4.1: its run of layers (`pl.span`) and one step per OP_DSV41, or the whole model on its half of
/// every expert and attention head and one step per OP_DSV41_TP, until rank 0 stops it.
fn serveDsv41(io: std.Io, allocator: std.mem.Allocator, link: *const Link, dir: []const u8, config: *model_mod.ModelConfig, pl: Plan) !bool {
    switch (pl.mode) {
        .tensor => config.applyShard(.{ .rank = link.rank, .size = link.size, .stages = pl.stages }) catch |err| {
            log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
            sendMsg(link, .{ MAGIC, LOAD_FAILED, 0, 0, 0, 0, 0, 0 }, 0) catch {};
            return err;
        },
        else => config.dist_dsv41 = .{ .lo = pl.span.start, .hi = pl.span.end, .worker = true },
    }
    var w = model_mod.loadModelWeights(io, allocator, dir, config, false) catch |err| {
        log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
        sendMsg(link, .{ MAGIC, LOAD_FAILED, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        return err;
    };
    defer w.deinit();
    const binding = config.plugin orelse return error.NotPluginServed;
    const m = dsv41_mod.init(allocator, @import("../../../plugins/deepseek_v41/config.zig").of(&binding.parsed), &w, mlx.gpuStream(), .{ .pair = config.dist_dsv41, .tp = config.dist_shard, .dspark = pl.stages, .draft_shard = pl.stages, .tp_sum = @enumFromInt(pl.sum), .head_8bit = pl.head8, .pack_dir = if (pl.mode == .tensor) dir else null }) catch |err| {
        log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
        sendMsg(link, .{ MAGIC, LOAD_FAILED, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        return err;
    };
    defer m.deinit();
    // Rank 0 drafts with this rank's stages: without them its first draft would wait on this rank forever.
    if (pl.stages and !m.draft_shard) {
        log.err("[dist] worker load failed: rank 0 drafts on every rank but this copy loaded no DSpark stages\n", .{});
        sendMsg(link, .{ MAGIC, LOAD_FAILED, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        return error.Dsv41DraftShardNoStages;
    }
    cluster().tp_link = link;
    dsv41_mod.clusterHooks().tp_sum = &dsv41TpSum;
    dsv41_mod.clusterHooks().tp_gather = &dsv41TpGather;
    defer {
        dsv41_mod.clusterHooks().tp_sum = null;
        dsv41_mod.clusterHooks().tp_gather = null;
        cluster().tp_link = null;
    }
    // Rank 0's other live states (its parked slots and idle state), by gen; the module holds the one it advances.
    var parked: dsv41_mod.Parked = .init(allocator);
    defer dsv41_mod.dropParked(&parked);
    var snaps: dsv41_mod.Snaps = .init(allocator);
    defer dsv41_mod.dropSnaps(&snaps, allocator);
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try sendMsg(link, .{ MAGIC, 0, mib(active), 0, 0, 0, 0, 0 }, 0);
    log.info("[dist] worker ready ({d} MiB resident)\n", .{active >> 20});
    const d: c_int = @intCast(config.hidden_size);
    var steps: u64 = 0;
    while (true) {
        const msg = try recvMsg(link, 0);
        switch (msg[0]) {
            OP_STOP => break,
            OP_RELEASE => return true,
            OP_DSV41 => {
                const p0: usize = @as(usize, @intCast(msg[2])) | (@as(usize, @intCast(msg[3])) << 31);
                const x = try queuedRecv(link, &.{ msg[1], msg[5], d }, @fromBackingInt(@intCast(msg[6])), 0);
                defer _ = mlx.mlx_array_free(x);
                const pre = try queuedRecv(link, &.{ msg[1], msg[5] }, @fromBackingInt(@intCast(msg[7])), 0);
                defer _ = mlx.mlx_array_free(pre);
                const t0 = io_util.nowUsMonotonic(io);
                const out = try dsv41_mod.workerStep(m, allocator, x, pre, p0, msg[4] & 1 != 0, msg[4] & 2 != 0);
                defer for (out) |o| {
                    _ = mlx.mlx_array_free(o);
                };
                var took: [4]u8 = undefined;
                std.mem.writeInt(u32, &took, @intCast(std.math.clamp(io_util.nowUsMonotonic(io) - t0, 0, std.math.maxInt(u32))), .little);
                link.bells[0].writeAll(&took) catch {};
                try sendNow(link, out[0], 0);
                try sendNow(link, out[1], 0);
                steps += 1;
                if (msg[1] > 1 or steps % 256 == 0) log.info("[dist] worker: step {d}: {d} rows at {d}\n", .{ steps, msg[1], p0 });
            },
            OP_DSV41_TP => {
                const p0: usize = @as(usize, @intCast(msg[2])) | (@as(usize, @intCast(msg[3])) << 31);
                const L: usize = @intCast(msg[1]);
                var one = [_]u32{@intCast(msg[5])};
                var sent: mlx.mlx_array = .{ .ctx = null };
                defer if (sent.ctx != null) {
                    _ = mlx.mlx_array_free(sent);
                };
                const ids = if (L == 1) one[0..] else blk: {
                    sent = try queuedRecv(link, &.{msg[1]}, .int32, 0);
                    const data = mlx.mlx_array_data_int32(sent) orelse return error.NoData;
                    break :blk @as([*]const u32, @ptrCast(data))[0..L];
                };
                // Bit 3: the rows of the chunk's image positions follow, one per position.
                var images: mlx.mlx_array = .{ .ctx = null };
                defer if (images.ctx != null) {
                    _ = mlx.mlx_array_free(images);
                };
                if (msg[4] & 8 != 0) images = try queuedRecv(link, &.{ @intCast(m.imageRows(ids)), @intCast(m.cfg.hidden_size) }, m.act, 0);
                noteTpStep(p0, L);
                try dsv41_mod.tpWorkerStep(m, allocator, &parked, joined(msg[6], msg[7]), ids, p0, msg[4] & 1 != 0, if (msg[4] & 2 != 0) .all else .last, msg[4] & 4 != 0, if (images.ctx != null) images else null);
                steps += 1;
            },
            OP_DSV41_TP_PIPE => {
                noteTpStep(if (m.dec_state) |st| st.n else 0, 1);
                try dsv41_mod.tpWorkerPipe(m, allocator);
                steps += 1;
            },
            OP_DSV41_TP_BATCH => {
                const n: usize = @intCast(msg[1]);
                const rows: usize = @intCast(msg[2]);
                const sent = try queuedRecv(link, &.{@intCast(tpBatchLen(n, rows))}, .int32, 0);
                defer _ = mlx.mlx_array_free(sent);
                const body = (mlx.mlx_array_data_int32(sent) orelse return error.NoData)[0..tpBatchLen(n, rows)];
                var gens: [dsv41_mod.region_rows]u64 = undefined;
                var p0s: [dsv41_mod.region_rows]usize = undefined;
                var chunks: [dsv41_mod.region_rows][]const u32 = undefined;
                if (n == 0 or n > gens.len) return error.DistBadMessage;
                for (0..n) |k| {
                    const e = tpBatchState(body, n, k);
                    gens[k] = e.gen;
                    p0s[k] = e.p0;
                    chunks[k] = e.ids;
                }
                noteTpStep(p0s[0], rows);
                try dsv41_mod.tpWorkerBatch(m, allocator, &parked, gens[0..n], p0s[0..n], chunks[0..n], msg[3] != 0);
                steps += 1;
            },
            OP_DSV41_TP_DRAFT => {
                const n: usize = @intCast(msg[1]);
                if (n == 0 or n > dsv41_mod.region_rows) return error.DistBadMessage;
                const sent = try queuedRecv(link, &.{@intCast(tpBatchLen(n, n))}, .int32, 0);
                defer _ = mlx.mlx_array_free(sent);
                const body = (mlx.mlx_array_data_int32(sent) orelse return error.NoData)[0..tpBatchLen(n, n)];
                var gens: [dsv41_mod.region_rows]u64 = undefined;
                var p0s: [dsv41_mod.region_rows]usize = undefined;
                var t1s: [dsv41_mod.region_rows]u32 = undefined;
                for (0..n) |k| {
                    const e = tpBatchState(body, n, k);
                    if (e.ids.len != 1) return error.DistBadMessage;
                    gens[k] = e.gen;
                    p0s[k] = e.p0;
                    t1s[k] = e.ids[0];
                }
                noteTpStep(p0s[0], 0);
                try dsv41_mod.tpWorkerDraft(m, allocator, &parked, gens[0..n], p0s[0..n], t1s[0..n]);
            },
            OP_DSV41_TP_FREE => dsv41_mod.tpWorkerFree(m, &parked, joined(msg[1], msg[2])),
            OP_DSV41_TP_SNAP => {
                const op = std.enums.fromInt(dsv41_mod.SnapOp, msg[1]) orelse return error.DistBadMessage;
                try dsv41_mod.tpWorkerSnap(m, allocator, &parked, &snaps, op, joined(msg[2], msg[3]), joined(msg[4], msg[5]));
            },
            OP_DSV41_TP_LOAD => {
                const n: usize = @intCast(joined(msg[3], msg[4]));
                const sent = try queuedRecv(link, &.{@intCast(n)}, .int32, 0);
                defer _ = mlx.mlx_array_free(sent);
                const ids = @as([*]const u32, @ptrCast(mlx.mlx_array_data_int32(sent) orelse return error.NoData))[0..n];
                const p = try dsv41_mod.tpLoadPlan(m, n);
                if (p.len != @as(usize, @intCast(msg[5]))) return error.DistPeerDiverged;
                const xs = try allocator.alloc(mlx.mlx_array, p.len);
                var got: usize = 0;
                defer {
                    for (xs[0..got]) |x| _ = mlx.mlx_array_free(x);
                    allocator.free(xs);
                }
                for (p.specs(), xs) |spec, *x| {
                    const shape = [_]c_int{ @intCast(spec.rows), @intCast(spec.width) };
                    x.* = try queuedRecv(link, shape[0..spec.rank()], spec.dtype, 0);
                    got += 1;
                }
                try dsv41_mod.tpWorkerLoad(m, allocator, &snaps, joined(msg[1], msg[2]), ids, xs);
            },
            else => return error.DistBadMessage,
        }
    }
    log.info("[dist] worker: stopped by rank 0 after {d} steps\n", .{steps});
    return false;
}

fn sendBytes(link: *const Link, bytes: []const u8, dst: u32) !void {
    const a = mlx.mlx_array_new_data(bytes.ptr, &[_]c_int{@intCast(bytes.len)}, 1, .uint8);
    defer _ = mlx.mlx_array_free(a);
    const r = try link.send(a, dst);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
}

fn recvBytes(link: *const Link, out: []u8, src: u32) !void {
    const r = try link.recv(&[_]c_int{@intCast(out.len)}, .uint8, src);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
    @memcpy(out, (mlx.mlx_array_data_uint8(r) orelse return error.DistBadMessage)[0..out.len]);
}

/// Rank 0 at startup: waits for the worker on a thread of its own, so the server
/// serves meanwhile. Only the RDMA link opens there; every message runs on the
/// inference thread, when `model` loads (`planFor`).
pub fn connect(io: std.Io, allocator: std.mem.Allocator, cfg: Config, mode: Mode, model: []const u8, split: ?u32, join_timeout_s: ?u32) !void {
    if (comptime builtin.os.tag != .macos) return error.RdmaUnavailable; // a cluster exists only on macOS
    try checkHost(cfg, mode);
    preferFastSynch();
    cluster().group = .{ .io = io, .allocator = allocator, .mode = mode, .model = try allocator.dupe(u8, model), .split = split, .size = cfg.size, .join_timeout_s = join_timeout_s orelse defaultJoinTimeout(cfg.size), .started_us = io_util.nowUsMonotonic(io) };
    h3_split.hooks().* = .{ .serves = &serves, .plan_rows = &rowsPair, .note_job = &noteJob };
    const t = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, waitForWorker, .{ io, cfg });
    t.detach();
}

/// A pair's worker is missing at once when absent (the app restarts it); a larger group reads as forming for ten
/// minutes before the log names the missing ranks.
fn defaultJoinTimeout(size: u32) u32 {
    return if (size > 2) 600 else 0;
}

/// The host's flags, refused at startup rather than on the link's thread: the size, the mode past a pair, the device list.
fn checkHost(cfg: Config, mode: Mode) !void {
    if (cfg.size < 2 or cfg.size > max_ranks) {
        log.err("[dist] --dist-size takes 2..{d} Macs, got {d}\n", .{ max_ranks, cfg.size });
        return error.InvalidArgs;
    }
    if (cfg.size > 2 and mode == .rows) {
        log.err("[dist] --dist-size {d} needs --dist pipeline or tensor: --dist rows pairs two Macs\n", .{cfg.size});
        return error.DistNeedsPair;
    }
    var buf: [1024]u8 = undefined;
    _ = deviceMatrixJson(cfg, &buf) catch |err| {
        log.err("[dist] --dist-device needs the port facing each of the {d} ranks in rank order, this Mac's own `-`, or ports joined by `+` for several cables to one Mac, the same number for every peer and each port named once: got \"{s}\"\n", .{ cfg.size, cfg.device });
        return err;
    };
}

/// The collectives run on the CPU stream between GPU work, and MLX's default fence waits on a command buffer at each
/// hand-off (~0.3 ms, two a tensor layer); its shared-memory fences take microseconds. MLX reads the switch once, at its
/// first fence, so it is set before anything runs; an explicit value wins.
fn preferFastSynch() void {
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
}

fn waitForWorker(io: std.Io, cfg: Config) void {
    cluster().joined_link = Link.open(io, cfg) catch |err| {
        log.err("[dist] the cluster link did not open: {s}\n", .{@errorName(err)});
        return;
    };
    // Asked before `joined`: the inference thread's first ring must not land inside the question.
    const link = &cluster().joined_link;
    for (1..link.size) |k| askForModel(link, @intCast(k)) catch |err| {
        log.err("[dist] worker rank {d} did not answer about the model ({s}); is it an older mlx-serve?\n", .{ k, @errorName(err) });
        return;
    };
    cluster().joined.store(true, .release);
    log.info("[dist] {d} workers joined; they load their parts with {s}\n", .{ link.size - 1, std.fs.path.basename(cluster().group.?.model) });
    watchWorker(link);
}

/// Waits on every worker's bell until one closes, and returns its rank (0: no bell to watch). After its answer a
/// worker writes only each step's compute time (µs, u32), stored to `last_us` (`ClusterState.worker_us`).
fn watchBells(link: *const Link, last_us: *u32) u32 {
    var fds: [max_ranks]std.posix.pollfd = undefined;
    var ranks: [max_ranks]u32 = undefined;
    var n: usize = 0;
    for (1..link.size) |k| if (link.bells[k].open()) {
        fds[n] = .{ .fd = link.bells[k].fd, .events = std.posix.POLL.IN, .revents = 0 };
        ranks[n] = @intCast(k);
        n += 1;
    };
    if (n == 0) return 0;
    while (true) {
        _ = std.posix.poll(fds[0..n], -1) catch return ranks[0];
        for (fds[0..n], ranks[0..n]) |*f, k| {
            if (f.revents == 0) continue;
            f.revents = 0;
            var x: [4]u8 = undefined;
            (Bell{ .fd = f.fd }).readAll(&x) catch return k;
            @atomicStore(u32, last_us, std.mem.readInt(u32, &x, .little), .release);
        }
    }
}

/// Waits on the bells for a worker to leave: a read returns only at its end.
/// Whether rank 0, having lost a worker, waits for a receive from it before exiting. Only a pipeline or rows pair
/// blocks there. A tensor step, or any step past a pair, waits in a sum over the group (a send inside it, live: a
/// `--dist tensor` pair hung for hours in `MeshGroup::send` with no receive ever counted), which never returns
/// either, so it exits at once.
fn exitWaitsForRecv(size: u32, mode: Mode) bool {
    return size == 2 and mode != .tensor;
}

/// Waits on `link`'s worker bells; when a worker disconnects (and the cluster is not shutting down),
/// publishes loss state and immediately shuts down every remaining worker bell so none hang in an in-flight collective.
fn onWorkerLostBells(link: *const Link) u32 {
    const lost = watchBells(link, &cluster().worker_us.raw);
    if (lost == 0 or cluster().stopping.load(.acquire)) return 0;
    cluster().lost_rank.store(lost, .release);
    worker_gone.store(true, .release);
    cluster().joined.store(false, .release);
    for (1..link.size) |r| if (r != lost) shutdownBell(link.bells[r]);
    return lost;
}

fn watchWorker(link: *const Link) void {
    const lost = onWorkerLostBells(link);
    if (lost == 0) return;
    log.warn("[dist] worker rank {d} left; this server restarts to form the group again\n", .{lost});
    // A receive from the worker, in progress or started later, never returns, and the inference thread with it: its
    // requests end by name and the process exits for the app (or a supervisor) to pair again.
    if (exitWaitsForRecv(link.size, if (cluster().group) |g| g.mode else .pipeline)) while (cluster().recvs.load(.acquire) == 0) crt.sleepMs(100);
    log.err("[dist] a step waits on worker rank {d}, which left; its requests end and this server exits\n", .{lost});
    if (@import("../../../host/http/server.zig").launch().global_scheduler) |sch| @import("../scheduler.zig").failInFlight(sch, "DistWorkerLeft");
    crt.sleepMs(2000);
    std.process.exit(1);
}

/// Right after the worker joins, over the bell connection (no MLX off the inference thread):
/// the group's model by name and `modelIdentity`, answered with whether the worker has it.
fn askForModel(link: *const Link, rank: u32) !void {
    const bell = link.bells[rank];
    if (!bell.open()) return;
    const g = cluster().group.?;
    const name = std.fs.path.basename(g.model);
    const id = try modelIdentity(g.io, g.allocator, g.model);
    var head: [10]u8 = undefined;
    std.mem.writeInt(u16, head[0..2], @intCast(name.len), .little);
    std.mem.writeInt(u64, head[2..10], id, .little);
    try bell.writeAll(&head);
    try bell.writeAll(name);
    var fds = [_]std.posix.pollfd{.{ .fd = bell.fd, .events = std.posix.POLL.IN, .revents = 0 }};
    if (try std.posix.poll(&fds, 30_000) == 0) return error.DistNoAnswer;
    var reply: [5]u8 = undefined;
    try bell.readAll(&reply);
    cluster().copies[rank].store(reply[0], .release);
    cluster().free_mib[rank].store(std.mem.readInt(u32, reply[1..5], .little), .release);
    if (reply[0] != 0) log.err("[dist] worker rank {d} does not have {s} ({s}): download the same model there, then join again\n", .{ rank, name, copyName(reply[0]) });
}

/// The worker's side of `askForModel`: looks the model up in its folders and answers with
/// that and its free memory.
fn answerModel(io: std.Io, allocator: std.mem.Allocator, link: *const Link, roots: []const []const u8) !bool {
    if (!link.bells[0].open()) return true;
    var head: [10]u8 = undefined;
    try link.bells[0].readAll(&head);
    var name_buf: [256]u8 = undefined;
    const len = std.mem.readInt(u16, head[0..2], .little);
    if (len == 0 or len > name_buf.len) return error.DistBadMessage;
    const name = name_buf[0..len];
    try link.bells[0].readAll(name);
    var reply: [5]u8 = undefined;
    std.mem.writeInt(u32, reply[1..5], @intCast(@min(status.getAvailableMemBytes() >> 20, std.math.maxInt(u32))), .little);
    const found = findModel(io, allocator, roots, name, std.mem.readInt(u64, head[2..10], .little)) catch |err| switch (err) {
        error.DistModelMismatch => {
            log.err("[dist] worker: {s} here is not the host's copy (quantization or revision)\n", .{name});
            reply[0] = @intCast(MISMATCH);
            try link.bells[0].writeAll(&reply);
            return false;
        },
        else => return err,
    };
    if (found) |dir| {
        allocator.free(dir);
        reply[0] = 0;
        try link.bells[0].writeAll(&reply);
        return true;
    }
    log.err("[dist] worker: no model named {s} in {s}\n", .{ name, roots[0] });
    reply[0] = @intCast(NOT_FOUND);
    try link.bells[0].writeAll(&reply);
    return false;
}

/// The folder named `name` in `roots` (`<root>/<name>` or `<root>/<org>/<name>`) whose
/// `modelIdentity` is `id`; `error.DistModelMismatch` when only other copies of that name exist.
fn findModel(io: std.Io, allocator: std.mem.Allocator, roots: []const []const u8, name: []const u8, id: u64) !?[]u8 {
    var seen = false;
    for (roots) |root| {
        if (try sameModel(io, allocator, &.{ root, name }, id, &seen)) |p| return p;
        var dir = std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var it = dir.iterate();
        while (it.next(io) catch null) |e| {
            if (e.kind != .directory) continue;
            if (try sameModel(io, allocator, &.{ root, e.name, name }, id, &seen)) |p| return p;
        }
    }
    return if (seen) error.DistModelMismatch else null;
}

fn sameModel(io: std.Io, allocator: std.mem.Allocator, parts: []const []const u8, id: u64, seen: *bool) !?[]u8 {
    const p = try std.fs.path.join(allocator, parts);
    errdefer allocator.free(p);
    const here = modelIdentity(io, allocator, p) catch {
        allocator.free(p);
        return null;
    };
    seen.* = true;
    if (here == id) return p;
    allocator.free(p);
    return null;
}

/// `mlx-serve worker --coordinator IP:PORT --device rdma_enX [--model-dir DIR]...`: joins
/// rank 0's group, loads the part of the model rank 0 names (found by folder name in its own
/// model folders, `~/.mlx-serve/models` by default), then runs forwards until rank 0 stops it.
pub fn cmdWorker(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !void {
    // JACCL (RDMA over Thunderbolt) exists only on macOS.
    if (comptime builtin.os.tag != .macos) return error.RdmaUnavailable;
    preferFastSynch();
    var roots: std.ArrayList([]const u8) = .empty;
    defer roots.deinit(allocator);
    var rest: std.ArrayList([]const u8) = .empty;
    defer rest.deinit(allocator);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model-dir") and i + 1 < args.len) {
            try roots.append(allocator, args[i + 1]);
            i += 1;
        } else try rest.append(allocator, args[i]);
    }
    var home_root: ?[]u8 = null;
    defer if (home_root) |h| allocator.free(h);
    if (roots.items.len == 0) {
        home_root = try @import("../../../host/cli/cli.zig").modelsRootPath(allocator, std.mem.span(env.get(.HOME) orelse "/tmp"));
        try roots.append(allocator, home_root.?);
    }
    const with_rank = try allocator.alloc([]const u8, rest.items.len + 2);
    defer allocator.free(with_rank);
    const cfg = try parseArgs(workerArgs(rest.items, with_rank));

    // A failed JACCL init leaks its socket, so a retry is a fresh process: the app restarts
    // the worker a few seconds later (headless: run it under launchd or in a loop).
    var link = Link.open(io, cfg) catch |err| {
        if (err == error.RdmaInitFailed) log.info("[dist] worker: the host at {s} is not listening yet; retrying\n", .{cfg.coordinator});
        return err;
    };
    defer link.deinit();
    var host_buf: [std.posix.HOST_NAME_MAX]u8 = undefined;
    const host = std.posix.gethostname(&host_buf) catch "mac";
    const short = host[0..@min(host.len, 64)];
    if (!try answerModel(io, allocator, &link, roots.items)) {
        // The host refuses to use this worker; sleep until it leaves (unpair, restart).
        while (true) _ = try link.bells[0].wait();
    }
    log.info("[dist] worker: joined, waiting for the host to load a model\n", .{});
    // A worker can wait inside JACCL on a host that died, where no bell reaches it: it leaves with rank 0.
    if (std.Thread.spawn(.{ .stack_size = 1 << 16 }, watchHost, .{link.bells[0]})) |t| t.detach() else |_| {}
    // Protocol v7 handshake: send Hello + hostname, await OP_HELLO_ACK under a bounded watchdog.
    var tr: LinkHandshake = .{ .link = &link };
    const onTimeout = struct {
        fn f(ctx: ?*anyopaque) void {
            const h: *LinkHandshake = @ptrCast(@alignCast(ctx.?));
            log.err("[dist] worker: handshake timed out after {d} ms waiting for OP_HELLO_ACK (protocol mismatch with host); exiting\n", .{HELLO_HANDSHAKE_TIMEOUT_MS});
            cluster().stopping.store(true, .release);
            h.closeHostBell();
            std.process.exit(1);
        }
    }.f;
    try runWorkerHandshake(&tr, Hello.here(short.len), short, HELLO_HANDSHAKE_TIMEOUT_MS, &onTimeout, &tr);
    while (true) {
        const pmsg = try recvMsg(&link, 0);
        if (pmsg[0] == OP_STOP or !try servePlan(io, allocator, &link, roots.items, pmsg)) break;
        log.info("[dist] worker: released its part, waiting for the host to load a model\n", .{});
    }
}

/// A worker: exits when rank 0's bell closes, even while the inference thread waits inside JACCL (a sum past a pair, a
/// pair's send or receive after a half-open bell).
fn watchHost(b: Bell) void {
    if (!b.untilGone()) return;
    // Rank 0 exits right behind its stop message, which this worker's loop may not have read yet.
    var waited: u32 = 0;
    while (waited < 2000 and !cluster().stopping.load(.acquire)) : (waited += 20) crt.sleepMs(20);
    if (cluster().stopping.load(.acquire)) return;
    log.err("[dist] rank 0 left; this worker exits\n", .{});
    std.process.exit(1);
}

/// One plan: finds and loads this Mac's part, then serves until rank 0 stops it (false) or
/// releases it (true: the host unloaded the model and may plan again).
fn servePlan(io: std.Io, allocator: std.mem.Allocator, link: *const Link, roots: []const []const u8, pmsg: Msg) !bool {
    var pl = try Plan.parse(pmsg);
    var name_buf: [256]u8 = undefined;
    const name_len: usize = @intCast(pmsg[5]);
    if (name_len == 0 or name_len > name_buf.len) return error.DistBadMessage;
    try recvBytes(link, name_buf[0..name_len], 0);
    const name = name_buf[0..name_len];
    const idm = try recvMsg(link, 0);
    if (idm[0] != MAGIC) return error.DistProtocolMismatch;
    const id = @as(u64, @as(u32, @bitCast(idm[1]))) | @as(u64, @as(u32, @bitCast(idm[2]))) << 32;
    pl.stages = idm[3] != 0;
    if (idm[4] < 0 or idm[4] >= std.enums.values(dsv41_mod.TpSumMode).len) return error.DistBadMessage;
    pl.sum = @intCast(idm[4]);
    pl.head8 = idm[5] != 0;
    pl.config_hash = @as(u64, @as(u32, @bitCast(idm[6]))) | (@as(u64, @as(u32, @bitCast(idm[7]))) << 32);
    switch (pl.mode) {
        .pipeline => log.info("[dist] worker: {s} layers {d}..{d} of {d} (pipeline)\n", .{ name, pl.span.start, pl.span.end, pl.span.total }),
        .tensor => log.info("[dist] worker rank {d}: {s}, 1/{d} of every expert (tensor)\n", .{ link.rank, name, link.size }),
        .rows => log.info("[dist] worker: {s}, the whole DiT (video steps)\n", .{name}),
    }

    const fail = struct {
        fn send(l: *const Link, code: i32) void {
            sendMsg(l, .{ MAGIC, code, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        }
    };
    const found = findModel(io, allocator, roots, name, id) catch |err| {
        if (err == error.DistModelMismatch) log.err("[dist] worker: {s} here is not the host's copy (quantization or revision)\n", .{name});
        fail.send(link, if (err == error.DistModelMismatch) MISMATCH else LOAD_FAILED);
        return err;
    };
    const dir = found orelse {
        log.err("[dist] worker: no model named {s} in {s}\n", .{ name, roots[0] });
        fail.send(link, NOT_FOUND);
        return error.DistModelNotFound;
    };
    defer allocator.free(dir);
    if (pl.mode == .rows) {
        const wl = wireOf(link);
        const released = h3_split.serveWorker(allocator, io, &wl, dir, pl.hidden, @intCast(pl.span.total)) catch |err| {
            log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
            fail.send(link, if (err == error.DistModelMismatch) MISMATCH else LOAD_FAILED);
            return err;
        };
        if (!released) log.info("[dist] worker: stopped by rank 0\n", .{});
        return released;
    }
    var config = try model_mod.parseConfig(io, allocator, dir);
    defer config.deinit(allocator);
    if (!pl.matches(&config)) {
        log.err("[dist] worker: {s} here has a different geometry than the host's\n", .{dir});
        fail.send(link, MISMATCH);
        return error.DistModelMismatch;
    }
    if (config.isDsv41()) return serveDsv41(io, allocator, link, dir, &config, pl) catch |err| {
        log.err("[dist] worker: {s}\n", .{@errorName(err)});
        return err;
    };
    if (pl.mode == .pipeline and pluginSupportsPipeline(&config, link.size)) return servePluginPipeline(io, allocator, link, dir, &config, pl) catch |err| {
        log.err("[dist] worker: {s}\n", .{@errorName(err)});
        return err;
    };
    if (pl.mode == .tensor and pluginSupportsTensor(&config, link.size)) return servePluginTensor(io, allocator, link, dir, &config) catch |err| {
        log.err("[dist] worker: {s}\n", .{@errorName(err)});
        return err;
    };
    var xfm = load(io, allocator, dir, &config, pl.mode, pl.span) catch |err| {
        log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
        fail.send(link, LOAD_FAILED);
        return err;
    };
    defer xfm.deinit(allocator);
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try sendMsg(link, .{ MAGIC, 0, mib(active), 0, 0, 0, 0, 0 }, 0);
    log.info("[dist] worker ready ({d} MiB resident)\n", .{active >> 20});

    const t = &xfm.t;
    var ctx: ForwardCtx = .{ .cache = &xfm.cache, .moe_seq_offset = &xfm.off, .ssm_entries = xfm.entries, .capture_hidden = null, .vision_embeddings = null };
    var forwards: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        switch (m[0]) {
            OP_STOP => break,
            OP_RELEASE => return true,
            OP_FORWARD => {
                const offset: usize = @as(usize, @intCast(m[3])) | (@as(usize, @intCast(m[4])) << 31);
                if (offset == 0) {
                    try xfm.reset();
                } else if (offset != xfm.off) {
                    log.err("[dist] forward at {d} but this worker holds {d} tokens\n", .{ offset, xfm.off });
                    return error.DistPeerDiverged;
                }
                const shape = [_]c_int{ m[1], m[2], m[5] };
                const h = try queuedRecv(link, &shape, @fromBackingInt(@intCast(m[6])), link.prevRank());
                defer _ = mlx.mlx_array_free(h);
                const raw = try t.forwardQwen4Stream(&ctx, h);
                defer _ = mlx.mlx_array_free(raw);
                // The next rank receives the exact byte count sent: JACCL sizes its buffers from the byte count.
                if (!std.mem.eql(c_int, mlx.getShape(raw), mlx.getShape(h))) return error.DistBadMessage;
                var out = raw;
                if (mlx.mlx_array_dtype(raw) != mlx.mlx_array_dtype(h)) {
                    out = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&out, raw, mlx.mlx_array_dtype(h), t.s));
                }
                defer if (out.ctx != raw.ctx) {
                    _ = mlx.mlx_array_free(out);
                };
                const sent = try link.send(out, link.nextRank());
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
                forwards += 1;
                if (m[1] * m[2] > 1 or forwards % 256 == 0) log.info("[dist] worker rank {d}: forward {d}: {d}x{d} rows, now at {d} tokens\n", .{ link.rank, forwards, m[1], m[2], xfm.off });
            },
            OP_MOE => {
                const x = try queuedRecv(link, &.{ m[1], m[2], m[3] }, @fromBackingInt(@intCast(m[5])), 0);
                defer _ = mlx.mlx_array_free(x);
                const logits = try queuedRecv(link, &.{ m[1], m[2], m[4] }, @fromBackingInt(@intCast(m[7])), 0);
                defer _ = mlx.mlx_array_free(logits);
                const raw = try t.moeExpertsRouted(x, @intCast(m[6]), logits);
                defer _ = mlx.mlx_array_free(raw);
                if (!std.mem.eql(c_int, mlx.getShape(raw), mlx.getShape(x))) return error.DistBadMessage;
                var out = raw;
                if (mlx.mlx_array_dtype(raw) != mlx.mlx_array_dtype(x)) {
                    out = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&out, raw, mlx.mlx_array_dtype(x), t.s));
                }
                defer if (out.ctx != raw.ctx) {
                    _ = mlx.mlx_array_free(out);
                };
                const sent = try link.send(out, 0);
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
                forwards += 1;
            },
            else => return error.DistBadMessage,
        }
    }
    log.info("[dist] worker: stopped by rank 0 after {d} forwards\n", .{forwards});
    return false;
}

/// Worker, generic `ModelTable.dist` pipeline: re-parses and loads this rank's layer span via the
/// plugin driver, then runs `dist.serve` (Stage 2) around the ring until rank 0 stops (`false`) or
/// releases (`true`) it.
fn servePluginPipeline(io: std.Io, allocator: std.mem.Allocator, link: *const Link, dir: []const u8, config: *model_mod.ModelConfig, pl: Plan) !bool {
    const fail = struct {
        fn send(l: *const Link, code: i32) void {
            sendMsg(l, .{ MAGIC, code, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        }
    };
    plugin_config.reparseWithSpan(io, allocator, dir, config, pl.span) catch |err| {
        log.err("[dist] worker span parse failed: {s}\n", .{@errorName(err)});
        fail.send(link, LOAD_FAILED);
        return err;
    };
    const b_cfg = config.plugin orelse {
        fail.send(link, LOAD_FAILED);
        return error.NotPluginServed;
    };
    const dist = plugin_config.tableDist(b_cfg.table) orelse {
        fail.send(link, LOAD_FAILED);
        return error.DistArchUnsupported;
    };
    const s = mlx.gpuStream();
    var xfm = plugin_driver.load(io, allocator, config, dir, s) catch |err| {
        log.err("[dist] worker load failed: {s}\n", .{@errorName(err)});
        fail.send(link, LOAD_FAILED);
        return err;
    };
    defer xfm.deinit();
    _ = mlx.applyWiredPolicy();

    const bound = xfm.plugin orelse {
        fail.send(link, LOAD_FAILED);
        return error.NotPluginServed;
    };
    var cache_layers: u32 = pl.span.len();
    if (b_cfg.table.cache.layout) |layout_fn| {
        var layout_buf: [128]abi.LayerCache = undefined;
        const n_lay = layout_fn(&b_cfg.parsed, null, &layout_buf, layout_buf.len);
        if (n_lay > 0) cache_layers = n_lay;
    }
    if (xfm.cache.entries.len != cache_layers) {
        xfm.cache.reinit(cache_layers, xfm.cache.config) catch |err| {
            fail.send(link, LOAD_FAILED);
            return err;
        };
    }

    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try sendMsg(link, .{ MAGIC, 0, mib(active), 0, 0, 0, 0, 0 }, 0);
    log.info("[dist] worker rank {d} ready ({d} MiB resident, layers {d}..{d})\n", .{ link.rank, active >> 20, pl.span.start, pl.span.end });

    var off: usize = 0;
    var forwards: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        switch (m[0]) {
            OP_STOP => break,
            OP_RELEASE => return true,
            OP_FORWARD => {
                if (m[1] != 1 or m[2] <= 0 or m[3] < 0 or m[4] < 0 or m[5] <= 0) return error.DistBadMessage;
                const offset: usize = @as(usize, @intCast(m[3])) | (@as(usize, @intCast(m[4])) << 31);
                const pos_u32 = std.math.cast(u32, offset) orelse return error.DistBadMessage;
                const dtype = std.enums.fromInt(mlx.mlx_dtype, m[6]) orelse return error.DistBadMessage;
                if (offset == 0) {
                    try xfm.cache.reinit(cache_layers, xfm.cache.config);
                    if (xfm.ssm_entries) |entries| for (entries) |*e| {
                        Loaded.freeEntry(e);
                        e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
                    };
                    off = 0;
                } else if (offset != off) {
                    log.err("[dist] forward at {d} but this worker holds {d} tokens\n", .{ offset, off });
                    return error.DistPeerDiverged;
                }
                const rows: u32 = @intCast(m[2]);
                const shape = [_]c_int{ m[1], m[2], m[5] };
                const h = try queuedRecv(link, &shape, dtype, link.prevRank());
                defer _ = mlx.mlx_array_free(h);

                var slot: cache_ops.Slot = .{ .kv = &xfm.cache, .ssm = xfm.ssm_entries orelse &.{} };
                const handles = [_]abi.Handle{slot.handle()};
                const slot_ids = [_]u32{0};
                const pos = [_]u32{pos_u32};
                const f: abi.Forward = .{
                    .mode = if (rows == 1) .decode else .prefill,
                    .logits = .none,
                    .want_hidden = true,
                    .rows = rows,
                    .tokens = .{},
                    .slots = .of(&slot_ids),
                    .positions = .of(&pos),
                    .caches = .of(&handles),
                    .cache_ops = &cache_ops.ops,
                    .embeds = .{ .ctx = h.ctx },
                    .eval_every = plugin_driver.evalEvery(config, bound.positions, rows, offset + rows, xfm.cache.config.scheme != .off),
                };
                var out: abi.ForwardOut = .{};
                const v = dist.serve(bound.model, &f, &out);
                if (!v.isOk()) {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                    if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                    log.err("[dist] worker rank {d}: dist.serve failed: {s}\n", .{ link.rank, v.why.slice() });
                    return error.PluginForwardFailed;
                }
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                if (out.hidden.ctx == null) {
                    log.err("[dist] worker rank {d}: dist.serve returned no hidden rows\n", .{link.rank});
                    return error.PluginForwardFailed;
                }
                const raw: mlx.mlx_array = .{ .ctx = out.hidden.ctx };
                defer _ = mlx.mlx_array_free(raw);
                // The next rank receives the exact byte count sent: JACCL sizes its buffers from the byte count.
                if (!std.mem.eql(c_int, mlx.getShape(raw), mlx.getShape(h))) return error.DistBadMessage;
                var wire_out = raw;
                defer if (wire_out.ctx != raw.ctx) {
                    _ = mlx.mlx_array_free(wire_out);
                };
                if (mlx.mlx_array_dtype(raw) != dtype) {
                    var cast = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cast);
                    try mlx.check(mlx.mlx_astype(&cast, raw, dtype, s));
                    wire_out = cast;
                }
                const sent = try link.send(wire_out, link.nextRank());
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
                off += rows;
                forwards += 1;
                if (m[1] * m[2] > 1 or forwards % 256 == 0) log.info("[dist] worker rank {d}: forward {d}: {d}x{d} rows, now at {d} tokens\n", .{ link.rank, forwards, m[1], m[2], off });
            },
            else => return error.DistBadMessage,
        }
    }
    log.info("[dist] worker rank {d}: stopped by rank 0 after {d} forwards\n", .{ link.rank, forwards });
    return false;
}

/// Collective operations (`abi.DistOps`) backed by `link`'s JACCL group for a tensor-parallel plugin.
pub fn makeDistOps(link: *const Link) abi.DistOps {
    const Call = struct {
        fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const l: *const Link = @ptrCast(@alignCast(ctx.?));
            const r = l.allSum(.{ .ctx = x.ctx }) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
            out.* = .{ .ctx = r.ctx };
            return .ok;
        }
        fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const l: *const Link = @ptrCast(@alignCast(ctx.?));
            const r = l.allGather(.{ .ctx = x.ctx }) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
            out.* = .{ .ctx = r.ctx };
            return .ok;
        }
    };
    return .{
        .ctx = @constCast(link),
        .rank = link.rank,
        .world_size = link.size,
        .all_sum = &Call.sum,
        .all_gather = &Call.gather,
    };
}

/// Decoded `OP_PLUGIN_TP` frame validated BEFORE any allocation or KV/SSM mutation on workers.
pub const PluginTpFrame = struct {
    mode: abi.Mode,
    slots: u32,
    rows: u32,
    flags: u32 = 0,
    slot_ids: []const u32,
    positions: []const u32,
    tokens: []const u32,

    pub fn captureSpec(self: PluginTpFrame) bool {
        return (self.flags & TP_FLAG_CAPTURE_SPEC) != 0;
    }
};

/// Static model bounds enforced by `validatePluginTpFrame`.
pub const PluginTpBounds = struct {
    vocab_size: u32,
    max_context: u32,
    batches_decode: bool,
};

/// Bounded worker-side slot table keyed by stable host `slot_id`, holding per-slot KV + SSM state.
pub const WorkerSlotTable = struct {
    pub const Entry = struct {
        active: bool = false,
        slot_id: u32 = 0,
        off: usize = 0,
        cache: KVCache = undefined,
        ssm_entries: ?[]SSMCacheEntry = null,
    };

    allocator: std.mem.Allocator,
    cache_layers: u32,
    kv_config: @FieldType(KVCache, "config"),
    needs_ssm: bool,
    ssm_layers: u32,
    entries: [MAX_TP_SLOTS]Entry = @splat(.{}),

    pub fn init(allocator: std.mem.Allocator, cache_layers: u32, kv_config: @FieldType(KVCache, "config"), needs_ssm: bool, ssm_layers: u32) WorkerSlotTable {
        return .{
            .allocator = allocator,
            .cache_layers = cache_layers,
            .kv_config = kv_config,
            .needs_ssm = needs_ssm,
            .ssm_layers = ssm_layers,
        };
    }

    pub fn deinit(self: *WorkerSlotTable) void {
        for (&self.entries) |*e| {
            if (!e.active) continue;
            self.releaseEntry(e);
        }
    }

    fn releaseEntry(self: *WorkerSlotTable, e: *Entry) void {
        if (e.ssm_entries) |ssm| {
            for (ssm) |*se| Loaded.freeEntry(se);
            self.allocator.free(ssm);
            e.ssm_entries = null;
        }
        e.cache.deinit();
        e.active = false;
        e.slot_id = 0;
        e.off = 0;
    }

    pub fn activeCount(self: *const WorkerSlotTable) usize {
        var n: usize = 0;
        for (self.entries) |e| if (e.active) {
            n += 1;
        };
        return n;
    }

    pub fn find(self: *WorkerSlotTable, slot_id: u32) ?*Entry {
        if (slot_id == 0) return null;
        for (&self.entries) |*e| if (e.active and e.slot_id == slot_id) return e;
        return null;
    }

    pub fn findConst(self: *const WorkerSlotTable, slot_id: u32) ?*const Entry {
        if (slot_id == 0) return null;
        for (&self.entries) |*e| if (e.active and e.slot_id == slot_id) return e;
        return null;
    }

    /// Ensures `slot_id` exists in the table (creating it ONLY at `pos == 0`) and prepares its cache
    /// to `pos` (reset at `pos == 0`, KV truncate when `pos < off`). Call AFTER `validatePluginTpFrame`.
    pub fn prepareSlot(self: *WorkerSlotTable, slot_id: u32, pos: usize, s: mlx.mlx_stream) !*Entry {
        if (self.find(slot_id)) |e| {
            if (pos == 0) {
                try e.cache.reinit(self.cache_layers, self.kv_config);
                if (e.ssm_entries) |ssm| for (ssm) |*se| {
                    Loaded.freeEntry(se);
                    se.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
                };
                e.off = 0;
            } else if (pos < e.off) {
                try e.cache.truncate(pos, s);
                e.off = pos;
            } else if (pos > e.off) {
                return error.DistPeerDiverged;
            }
            return e;
        }
        if (pos != 0) return error.DistStaleSlot;
        for (&self.entries) |*e| {
            if (e.active) continue;
            var cache = try KVCache.initWithConfig(self.allocator, self.cache_layers, self.kv_config);
            errdefer cache.deinit();
            var ssm: ?[]SSMCacheEntry = null;
            if (self.needs_ssm) {
                const arr = try self.allocator.alloc(SSMCacheEntry, self.ssm_layers);
                for (arr) |*se| se.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
                ssm = arr;
            }
            e.* = .{ .active = true, .slot_id = slot_id, .off = 0, .cache = cache, .ssm_entries = ssm };
            return e;
        }
        return error.DistTooManySlots;
    }

    pub fn freeSlot(self: *WorkerSlotTable, slot_id: u32) bool {
        const e = self.find(slot_id) orelse return false;
        self.releaseEntry(e);
        return true;
    }

    /// Validates rollback bounds and SSM capture shapes BEFORE mutating KV or SSM state, then truncates
    /// KV to `pos` and rolls back SSM from verify capture (`ssmRollbackFromCapture`) when present.
    pub fn rollbackSlot(self: *WorkerSlotTable, slot_id: u32, pos: usize, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
        const e = self.find(slot_id) orelse return error.DistStaleSlot;
        if (pos > e.off) return error.DistBadMessage;
        if (verify_len == 0 and accepted != 0) return error.DistBadMessage;
        if (verify_len > MAX_TP_ROWS) return error.DistBadMessage;
        if (verify_len > 0 and accepted >= verify_len) return error.DistBadMessage;
        const accepted_len: u64 = @as(u64, accepted) + 1;
        const needs_ssm_rollback = verify_len > 0 and accepted_len < verify_len;
        if (e.ssm_entries) |ssm| if (needs_ssm_rollback) {
            const v_cint: c_int = @intCast(verify_len);
            const acc_cint: c_int = @intCast(accepted);
            for (ssm) |*se| {
                if (se.spec_ple_input.ctx != null) {
                    const sh = mlx.getShape(se.spec_ple_input);
                    if (sh.len != 3 or sh[1] < v_cint) return error.DistBadMessage;
                }
                if (se.spec_conv_input.ctx != null) {
                    const sh = mlx.getShape(se.spec_conv_input);
                    if (sh.len != 3 or sh[1] < v_cint) return error.DistBadMessage;
                }
                if (se.spec_state_seq.ctx != null) {
                    const sh = mlx.getShape(se.spec_state_seq);
                    if (sh.len != 5 or acc_cint >= sh[0]) return error.DistBadMessage;
                }
            }
        };
        try e.cache.truncate(pos, s);
        if (e.ssm_entries) |ssm| {
            if (needs_ssm_rollback) {
                for (ssm) |*se| try ssmRollbackFromCapture(se, accepted, verify_len, s);
            }
            for (ssm) |*se| ssmFreeSpecCapture(se);
        }
        e.off = pos;
    }
};

/// Strict worker-side validation before ANY slot allocation, KV mutation, SSM mutation, or collective entry.
pub fn validatePluginTpFrame(table: *const WorkerSlotTable, bounds: PluginTpBounds, frame: PluginTpFrame) !void {
    if ((frame.flags & TP_FLAG_UNSUPPORTED_MASK) != 0) return error.DistUnsupportedFeature;
    if (frame.slots == 0 or frame.slots > MAX_TP_SLOTS) return error.DistBadMessage;
    if (frame.rows == 0 or frame.rows > MAX_TP_ROWS) return error.DistBadMessage;
    const total_rows = @as(u64, frame.slots) * @as(u64, frame.rows);
    if (total_rows == 0 or total_rows > MAX_TP_TOTAL_ROWS) return error.DistBadMessage;

    switch (frame.mode) {
        .decode => if (frame.slots != 1 or frame.rows != 1) return error.DistBadMessage,
        .prefill, .verify => if (frame.slots != 1) return error.DistBadMessage,
        .batched_rows => if (!bounds.batches_decode) return error.DistUnsupportedFeature,
    }

    if (frame.slot_ids.len != frame.slots or frame.positions.len != frame.slots) return error.DistBadMessage;
    if (frame.tokens.len != total_rows) return error.DistBadMessage;
    if (bounds.vocab_size == 0) return error.DistBadMessage;

    var new_slots_needed: usize = 0;
    for (frame.slot_ids, frame.positions, 0..) |sid, pos, i| {
        if (sid == 0) return error.DistBadMessage;
        for (frame.slot_ids[0..i]) |prev| if (prev == sid) return error.DistBadMessage;
        if (bounds.max_context > 0) {
            const end_pos = @as(u64, pos) + @as(u64, frame.rows);
            if (end_pos > bounds.max_context) return error.DistBadMessage;
        }
        if (table.findConst(sid)) |e| {
            if (pos > e.off) return error.DistPeerDiverged;
        } else {
            if (pos != 0) return error.DistStaleSlot;
            new_slots_needed += 1;
        }
    }
    if (table.activeCount() + new_slots_needed > MAX_TP_SLOTS) return error.DistTooManySlots;

    for (frame.tokens) |tok| {
        if (tok >= bounds.vocab_size) return error.DistBadMessage;
    }
}

/// Host (rank 0): broadcasts one single-slot lockstep tensor-parallel plugin forward step to every worker (`1..size-1`).
pub fn broadcastPluginTpStep(self: *Peer, mode: abi.Mode, slot_id: u32, pos: usize, tokens: []const u32, capture_spec: bool) !void {
    if (self.aborted) return error.DistWorkerLeft;
    if (!self.ready) try self.awaitReady();
    if (slot_id == 0 or tokens.len == 0 or tokens.len > MAX_TP_ROWS) return error.DistBadMessage;
    const rows_i32 = std.math.cast(i32, tokens.len) orelse return error.DistBadMessage;
    const pos_i32 = std.math.cast(i32, pos) orelse return error.DistBadMessage;
    const tok0: i32 = if (tokens.len == 1) @bitCast(tokens[0]) else 0;
    const flags: u32 = if (capture_spec) TP_FLAG_CAPTURE_SPEC else 0;
    errdefer abortHostTpGroup(self);
    try sendAllChecked(&self.link, .{
        OP_PLUGIN_TP,
        1,
        rows_i32,
        @intFromEnum(mode),
        @bitCast(slot_id),
        pos_i32,
        tok0,
        @bitCast(flags),
    });
    if (tokens.len > 1) {
        const a = mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{@intCast(tokens.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(a);
        for (1..self.link.size) |r| try sendNow(&self.link, a, @intCast(r));
    }
    self.exchanges += 1;
}

/// Host (rank 0): broadcasts a `batched_rows` multi-slot TP step (`slots` x `rows`) to every worker (`1..size-1`).
pub fn broadcastPluginTpBatch(self: *Peer, slot_ids: []const u32, positions: []const u32, rows: u32, tokens: []const u32, capture_spec: bool) !void {
    if (self.aborted) return error.DistWorkerLeft;
    if (!self.ready) try self.awaitReady();
    const slots = slot_ids.len;
    if (slots == 0 or slots > MAX_TP_SLOTS or positions.len != slots) return error.DistBadMessage;
    if (rows == 0 or rows > MAX_TP_ROWS or tokens.len != slots * rows or slots * rows > MAX_TP_TOTAL_ROWS) return error.DistBadMessage;
    if (slots == 1) {
        return broadcastPluginTpStep(self, .batched_rows, slot_ids[0], positions[0], tokens, capture_spec);
    }
    const flags: u32 = if (capture_spec) TP_FLAG_CAPTURE_SPEC else 0;
    errdefer abortHostTpGroup(self);
    try sendAllChecked(&self.link, .{
        OP_PLUGIN_TP,
        @intCast(slots),
        @intCast(rows),
        @intFromEnum(abi.Mode.batched_rows),
        0,
        0,
        0,
        @bitCast(flags),
    });
    var meta_buf: [MAX_TP_SLOTS * 2]i32 = undefined;
    for (0..slots) |i| {
        meta_buf[i] = @bitCast(slot_ids[i]);
        meta_buf[slots + i] = @bitCast(positions[i]);
    }
    const meta_arr = mlx.mlx_array_new_data(&meta_buf, &[_]c_int{@intCast(slots * 2)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);
    const tok_arr = mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{@intCast(tokens.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(tok_arr);
    for (1..self.link.size) |r| {
        try sendNow(&self.link, meta_arr, @intCast(r));
        try sendNow(&self.link, tok_arr, @intCast(r));
    }
    self.exchanges += 1;
}

/// Host (rank 0): tells every worker to release `slot_id`'s KV + SSM state (`OP_PLUGIN_TP_FREE`).
pub fn broadcastPluginTpFree(self: *Peer, slot_id: u32) void {
    if (self.aborted or !self.ready or slot_id == 0) return;
    sendAll(&self.link, .{ OP_PLUGIN_TP_FREE, @bitCast(slot_id), 0, 0, 0, 0, 0, 0 });
}

/// Host (rank 0): tells every worker to truncate KV to `pos` and roll back SSM from verify capture (`OP_PLUGIN_TP_ROLLBACK`).
pub fn broadcastPluginTpRollback(self: *Peer, slot_id: u32, pos: usize, accepted: u32, verify_len: u32) !void {
    if (self.aborted) return error.DistWorkerLeft;
    if (!self.ready) try self.awaitReady();
    if (slot_id == 0) return error.DistBadMessage;
    errdefer abortHostTpGroup(self);
    try sendAllChecked(&self.link, .{
        OP_PLUGIN_TP_ROLLBACK,
        @bitCast(slot_id),
        @intCast(pos & 0x7fffffff),
        @intCast(pos >> 31),
        @bitCast(accepted),
        @bitCast(verify_len),
        0,
        0,
    });
    self.exchanges += 1;
}

/// Executes one validated `PluginTpFrame` on a worker's `WorkerSlotTable` and model.
/// Workers ALWAYS run `f.logits = .none, f.want_hidden = true` and evaluate `out.hidden` so lazy `allSum`s
/// flush without touching untied `LmHead` weights.
pub fn executePluginTpStep(
    table: *WorkerSlotTable,
    bound: *const plugin_driver.Bound,
    config: *const model_mod.ModelConfig,
    bounds: PluginTpBounds,
    frame: PluginTpFrame,
    s: mlx.mlx_stream,
) !void {
    try validatePluginTpFrame(table, bounds, frame);
    var slot_ops: [MAX_TP_SLOTS]cache_ops.Slot = undefined;
    var handles: [MAX_TP_SLOTS]abi.Handle = undefined;
    var entries: [MAX_TP_SLOTS]*WorkerSlotTable.Entry = undefined;
    for (frame.slot_ids, frame.positions, 0..) |sid, pos, i| {
        const e = try table.prepareSlot(sid, pos, s);
        entries[i] = e;
        slot_ops[i] = .{ .kv = &e.cache, .ssm = e.ssm_entries orelse &.{} };
        handles[i] = slot_ops[i].handle();
    }
    const max_pos: usize = blk: {
        var mp: usize = 0;
        for (frame.positions) |p| mp = @max(mp, p);
        break :blk mp;
    };
    const f: abi.Forward = .{
        .mode = frame.mode,
        .logits = .none,
        .want_hidden = true,
        .rows = frame.rows,
        .tokens = .of(frame.tokens),
        .slots = .of(frame.slot_ids),
        .positions = .of(frame.positions),
        .caches = .of(handles[0..frame.slots]),
        .cache_ops = &cache_ops.ops,
        .eval_every = plugin_driver.evalEvery(config, bound.positions, frame.rows, max_pos + frame.rows, table.kv_config.scheme != .off),
    };
    var out: abi.ForwardOut = .{};
    const v = bound.table.forward(bound.model, &f, &out);
    if (!v.isOk()) {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
        log.err("[dist] worker tensor forward failed: {s}\n", .{v.why.slice()});
        return error.PluginForwardFailed;
    }
    defer {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
    }
    if (out.hidden.ctx == null) return error.PluginForwardFailed;
    try evalOne(.{ .ctx = out.hidden.ctx });
    for (entries[0..frame.slots]) |e| e.off += frame.rows;
}

/// Runs one `PluginTpFrame` on a worker and closes its bell to rank 0 immediately on any validation or
/// forward failure so rank 0's `watchWorker` triggers group-wide teardown.
fn dispatchPluginTpFrame(
    link: *const Link,
    slot_table: *WorkerSlotTable,
    bound: *const plugin_driver.Bound,
    config: *const model_mod.ModelConfig,
    bounds: PluginTpBounds,
    frame: PluginTpFrame,
    s: mlx.mlx_stream,
) !void {
    executePluginTpStep(slot_table, bound, config, bounds, frame, s) catch |err| {
        log.err("[dist] worker rank {d}: TP frame/step rejected ({s}); aborting group\n", .{ link.rank, @errorName(err) });
        closeWorkerBellOnAbort(link);
        return err;
    };
}

/// Shuts down a worker's bell to rank 0 out-of-band so rank 0's `watchWorker` triggers group-wide teardown
/// without hanging inside an in-flight collective or recycling the FD before `Link.deinit()`.
fn closeWorkerBellOnAbort(link: *const Link) void {
    shutdownBell(link.bells[0]);
}

const PluginTpHeader = struct {
    mode: abi.Mode,
    slots: u32,
    rows: u32,
    total_rows: usize,
    flags: u32,
};

/// Validates an `OP_PLUGIN_TP` wire header against mode and capability bounds BEFORE any `tok_buf`
/// allocation or blocking `recvNow` payload read.
fn validatePluginTpHeader(m: Msg, bounds: PluginTpBounds) !PluginTpHeader {
    if (m[1] <= 0 or m[1] > MAX_TP_SLOTS or m[2] <= 0 or m[2] > MAX_TP_ROWS) return error.DistBadMessage;
    const slots: u32 = @intCast(m[1]);
    const rows: u32 = @intCast(m[2]);
    const total_rows_u64 = @as(u64, slots) * @as(u64, rows);
    if (total_rows_u64 == 0 or total_rows_u64 > MAX_TP_TOTAL_ROWS) return error.DistBadMessage;
    const mode = std.enums.fromInt(abi.Mode, m[3]) orelse return error.DistBadMessage;
    const flags: u32 = @bitCast(m[7]);
    if ((flags & TP_FLAG_UNSUPPORTED_MASK) != 0) return error.DistUnsupportedFeature;
    switch (mode) {
        .decode => if (slots != 1 or rows != 1) return error.DistBadMessage,
        .prefill, .verify => if (slots != 1) return error.DistBadMessage,
        .batched_rows => if (!bounds.batches_decode) return error.DistUnsupportedFeature,
    }
    if (slots == 1) {
        const sid: u32 = @bitCast(m[4]);
        if (sid == 0 or m[5] < 0) return error.DistBadMessage;
    }
    return .{ .mode = mode, .slots = slots, .rows = rows, .total_rows = @intCast(total_rows_u64), .flags = flags };
}

/// Worker (`rank > 0`): loads a tensor-sharded `ModelTable.dist` plugin and runs lockstep forwards on
/// `OP_PLUGIN_TP`, `OP_PLUGIN_TP_FREE`, and `OP_PLUGIN_TP_ROLLBACK` over a bounded `WorkerSlotTable`.
fn servePluginTensor(io: std.Io, allocator: std.mem.Allocator, link: *const Link, dir: []const u8, config: *model_mod.ModelConfig) !bool {
    const fail = struct {
        fn send(l: *const Link, code: i32) void {
            sendMsg(l, .{ MAGIC, code, 0, 0, 0, 0, 0, 0 }, 0) catch {};
        }
    };
    config.dist_shard = .{ .rank = link.rank, .size = link.size };
    const b_cfg = config.plugin orelse {
        fail.send(link, LOAD_FAILED);
        return error.NotPluginServed;
    };
    const s = mlx.gpuStream();
    var dist_ops = makeDistOps(link);
    var xfm = plugin_driver.loadWithDist(io, allocator, config, dir, s, &dist_ops) catch |err| {
        log.err("[dist] worker tensor load failed: {s}\n", .{@errorName(err)});
        fail.send(link, LOAD_FAILED);
        return err;
    };
    defer xfm.deinit();
    _ = mlx.applyWiredPolicy();

    const bound = xfm.plugin orelse {
        fail.send(link, LOAD_FAILED);
        return error.NotPluginServed;
    };
    var cache_layers: u32 = config.num_hidden_layers;
    if (b_cfg.table.cache.layout) |layout_fn| {
        var layout_buf: [tp_mod.max_layers]abi.LayerCache = undefined;
        const n_lay = layout_fn(&b_cfg.parsed, null, &layout_buf, layout_buf.len);
        if (n_lay > layout_buf.len) {
            fail.send(link, LOAD_FAILED);
            return error.DistBadMessage;
        }
        if (n_lay > 0) cache_layers = n_lay;
    }

    var slot_table = WorkerSlotTable.init(allocator, cache_layers, xfm.cache.config, config.needsSsmEntries(), config.num_hidden_layers);
    defer slot_table.deinit();
    const bounds: PluginTpBounds = .{
        .vocab_size = config.vocab_size,
        .max_context = config.contextCap(),
        .batches_decode = b_cfg.parsed.caps.batches_decode,
    };

    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try sendMsg(link, .{ MAGIC, 0, mib(active), 0, 0, 0, 0, 0 }, 0);
    log.info("[dist] worker rank {d} ready ({d} MiB resident, tensor 1/{d})\n", .{ link.rank, active >> 20, link.size });

    var tok_buf: std.ArrayList(u32) = .empty;
    defer tok_buf.deinit(allocator);
    var slot_id_buf: [MAX_TP_SLOTS]u32 = undefined;
    var pos_buf: [MAX_TP_SLOTS]u32 = undefined;
    var forwards: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        switch (m[0]) {
            OP_STOP => break,
            OP_RELEASE => return true,
            OP_PLUGIN_TP_FREE => {
                const sid: u32 = @bitCast(m[1]);
                if (sid == 0) {
                    closeWorkerBellOnAbort(link);
                    return error.DistBadMessage;
                }
                _ = slot_table.freeSlot(sid);
            },
            OP_PLUGIN_TP_ROLLBACK => {
                const sid: u32 = @bitCast(m[1]);
                if (m[2] < 0 or m[3] < 0) {
                    closeWorkerBellOnAbort(link);
                    return error.DistBadMessage;
                }
                const pos: usize = @as(usize, @intCast(m[2])) | (@as(usize, @intCast(m[3])) << 31);
                const accepted: u32 = @bitCast(m[4]);
                const verify_len: u32 = @bitCast(m[5]);
                slot_table.rollbackSlot(sid, pos, accepted, verify_len, s) catch |err| {
                    closeWorkerBellOnAbort(link);
                    return err;
                };
            },
            OP_PLUGIN_TP => {
                const abort = struct {
                    fn failOut(l: *const Link, err: anyerror) anyerror {
                        closeWorkerBellOnAbort(l);
                        return err;
                    }
                }.failOut;
                const hdr = validatePluginTpHeader(m, bounds) catch |e| return abort(link, e);
                const slots = hdr.slots;
                const rows = hdr.rows;
                const total_rows = hdr.total_rows;
                const mode = hdr.mode;
                const flags = hdr.flags;

                if (slots == 1) {
                    slot_id_buf[0] = @bitCast(m[4]);
                    pos_buf[0] = @intCast(m[5]);
                    tok_buf.clearRetainingCapacity();
                    tok_buf.resize(allocator, rows) catch |e| return abort(link, e);
                    if (rows == 1) {
                        tok_buf.items[0] = @bitCast(m[6]);
                    } else {
                        const id_arr = recvNow(link, &.{@intCast(rows)}, .int32, 0) catch |e| return abort(link, e);
                        defer _ = mlx.mlx_array_free(id_arr);
                        const raw_ids = mlx.mlx_array_data_int32(id_arr) orelse return abort(link, error.DistBadMessage);
                        for (0..rows) |i| tok_buf.items[i] = @bitCast(raw_ids[i]);
                    }
                } else {
                    const meta_arr = recvNow(link, &.{@intCast(slots * 2)}, .int32, 0) catch |e| return abort(link, e);
                    defer _ = mlx.mlx_array_free(meta_arr);
                    const meta_raw = mlx.mlx_array_data_int32(meta_arr) orelse return abort(link, error.DistBadMessage);
                    for (0..slots) |i| {
                        slot_id_buf[i] = @bitCast(meta_raw[i]);
                        pos_buf[i] = @bitCast(meta_raw[slots + i]);
                    }
                    const id_arr = recvNow(link, &.{@intCast(total_rows)}, .int32, 0) catch |e| return abort(link, e);
                    defer _ = mlx.mlx_array_free(id_arr);
                    const raw_ids = mlx.mlx_array_data_int32(id_arr) orelse return abort(link, error.DistBadMessage);
                    tok_buf.clearRetainingCapacity();
                    tok_buf.resize(allocator, total_rows) catch |e| return abort(link, e);
                    for (0..total_rows) |i| tok_buf.items[i] = @bitCast(raw_ids[i]);
                }

                const frame: PluginTpFrame = .{
                    .mode = mode,
                    .slots = slots,
                    .rows = rows,
                    .flags = flags,
                    .slot_ids = slot_id_buf[0..slots],
                    .positions = pos_buf[0..slots],
                    .tokens = tok_buf.items[0..total_rows],
                };
                try dispatchPluginTpFrame(link, &slot_table, bound, config, bounds, frame, s);
                forwards += 1;
                if (total_rows > 1 or forwards % 256 == 0) {
                    log.info("[dist] worker rank {d}: tensor forward {d}: {d}x{d} rows (active slots={d})\n", .{ link.rank, forwards, slots, rows, slot_table.activeCount() });
                }
            },
            else => {
                closeWorkerBellOnAbort(link);
                return error.DistBadMessage;
            },
        }
    }
    log.info("[dist] worker rank {d}: stopped by rank 0 after {d} tensor forwards\n", .{ link.rank, forwards });
    return false;
}

/// The worker's part of the pack: its weights, the trunk module over them and the one request's caches.
const Loaded = struct {
    w: model_mod.Weights,
    t: Qwen4Trunk,
    cache: KVCache,
    entries: []SSMCacheEntry,
    off: usize = 0,

    /// A new request: no keys, no recurrent state.
    fn reset(self: *Loaded) !void {
        try self.cache.reinit(self.t.config.num_hidden_layers, self.cache.config);
        for (self.entries) |*e| {
            freeEntry(e);
            e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        }
        self.off = 0;
    }

    fn deinit(self: *Loaded, a: std.mem.Allocator) void {
        for (self.entries) |*e| freeEntry(e);
        a.free(self.entries);
        self.cache.deinit();
        self.t.deinit();
        self.w.deinit();
    }

    fn freeEntry(e: *SSMCacheEntry) void {
        ssmFreeSpecCapture(e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    }
};

fn load(io: std.Io, allocator: std.mem.Allocator, dir: []const u8, config: *model_mod.ModelConfig, mode: Mode, span: LayerSpan) !Loaded {
    if (!config.isQwen4()) return error.DistArchUnsupported;
    switch (mode) {
        .pipeline => try config.applyLayerSpan(span),
        .tensor => try config.applyShard(.{ .rank = 1, .size = 2 }),
        .rows => return error.DistArchUnsupported,
    }
    var w = try model_mod.loadModelWeights(io, allocator, dir, config, false);
    errdefer w.deinit();
    var t = try Qwen4Trunk.init(io, allocator, config.*, &w);
    errdefer t.deinit();
    _ = mlx.applyWiredPolicy();
    t.compileMoeRouting();
    if (config.linear_num_key_heads > 0) t.compileGdnGate();
    var cache = try KVCache.init(allocator, config.num_hidden_layers);
    errdefer cache.deinit();
    const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
    for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    return .{ .w = w, .t = t, .cache = cache, .entries = entries };
}

fn evalOne(a: mlx.mlx_array) !void {
    try mlx.check(mlx.mlx_array_eval(a));
}

/// `--chain`: a decode-shaped tensor-parallel token, `layers` x (a one-row matmul on the GPU, then an all_sum),
/// built as one graph and evaluated once, against the same token evaluated layer by layer, and without the all_sums.
fn chainProbe(io: std.Io, link: *const Link, s: mlx.mlx_stream) !void {
    const d: c_int = 5120;
    const layers = 40;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_normal(&w, &[_]c_int{ d, d }, 2, .bfloat16, 0, 1.0 / @sqrt(@as(f32, @floatFromInt(d))), key, s));
    var x0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x0);
    try mlx.check(mlx.mlx_ones(&x0, &[_]c_int{ 1, d }, 2, .bfloat16, s));
    try evalOne(w);
    try evalOne(x0);
    const half = mlx.mlx_array_new_float(0.5);
    defer _ = mlx.mlx_array_free(half);
    const Chain = enum { one_graph, per_layer, no_all_sum, all_sum_only, cpu_only };
    for (std.enums.values(Chain)) |mode| {
        var total: u64 = 0;
        const iters = 30;
        for (0..iters + 3) |it| {
            var sw = io_util.Stopwatch.init(io);
            var x = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&x, x0);
            const cs = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cs);
            for (0..layers) |_| {
                var y = mlx.mlx_array_new();
                if (mode == .all_sum_only or mode == .cpu_only) _ = mlx.mlx_array_set(&y, x) else try mlx.check(mlx.mlx_matmul(&y, x, w, s));
                if (mode != .no_all_sum) {
                    const r = try link.allSum(y);
                    _ = mlx.mlx_array_free(y);
                    y = r;
                }
                var z = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_multiply(&z, y, half, if (mode == .cpu_only) cs else s));
                _ = mlx.mlx_array_free(y);
                _ = mlx.mlx_array_free(x);
                x = z;
                if (mode == .per_layer) try evalOne(x);
            }
            try evalOne(x);
            _ = mlx.mlx_array_free(x);
            if (it >= 3) total += sw.read();
        }
        const per_token_us = @as(f64, @floatFromInt(total)) / iters / 1000.0;
        log.info("[dist-probe] chain {s}: {d} layers a token, {d:.1} us a token, {d:.1} us a layer\n", .{ @tagName(mode), layers, per_token_us, per_token_us / layers });
    }
}

/// Hidden dimension timed by `dist-probe --ring` (bf16 activation rows matching pipeline seams).
pub const ring_hidden: c_int = 5120;

/// One shape timed in `dist-probe --ring` (`[1, rows, hidden]` bfloat16 around `r -> (r + 1) % N`).
pub const RingStep = struct {
    rows: c_int,
    hidden: c_int = ring_hidden,
    iters: u32,

    pub fn bytes(self: RingStep) u64 {
        return @as(u64, @intCast(self.rows)) * @as(u64, @intCast(self.hidden)) * 2;
    }
};

/// Decode through full prefill chunk hidden shapes timed by `dist-probe --ring` (10 KiB .. 40 MiB bf16).
pub const ring_steps = [_]RingStep{
    .{ .rows = 1, .iters = 200 },
    .{ .rows = 8, .iters = 200 },
    .{ .rows = 64, .iters = 200 },
    .{ .rows = 512, .iters = 50 },
    .{ .rows = 2048, .iters = 20 },
    .{ .rows = 4096, .iters = 20 },
};

pub const ProbeMode = enum {
    standard,
    chain,
    pair_soak,
    ring,
    ring_soak,
};

pub const ProbePlan = struct {
    cfg: Config,
    mode: ProbeMode,
    soak_iters: u64 = 0,
    soak_secs: u64 = 0,
    next: u32,
    steps: []const RingStep = &.{},
};

/// Parses `dist-probe` CLI flags into an execution plan without opening RDMA.
pub fn parseProbeArgs(args: []const []const u8) !ProbePlan {
    var soak: u64 = 0;
    var soak_secs: u64 = 0;
    var chain = false;
    var ring = false;
    var rest: [16][]const u8 = undefined;
    var n_rest: usize = 0;
    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        if (std.mem.eql(u8, args[ai], "--soak")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            soak = std.fmt.parseInt(u64, args[ai + 1], 10) catch return error.InvalidArgs;
            if (soak == 0) return error.InvalidArgs;
            ai += 1;
        } else if (std.mem.eql(u8, args[ai], "--soak-secs")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            soak_secs = std.fmt.parseInt(u64, args[ai + 1], 10) catch return error.InvalidArgs;
            if (soak_secs == 0) return error.InvalidArgs;
            ai += 1;
        } else if (std.mem.eql(u8, args[ai], "--chain")) {
            chain = true;
        } else if (std.mem.eql(u8, args[ai], "--ring")) {
            ring = true;
        } else {
            if (n_rest >= rest.len) return error.InvalidArgs;
            rest[n_rest] = args[ai];
            n_rest += 1;
        }
    }
    if (chain and (ring or soak > 0 or soak_secs > 0)) return error.InvalidArgs;
    const cfg = try parseArgs(rest[0..n_rest]);
    const mode: ProbeMode = if (chain)
        .chain
    else if (ring)
        (if (soak > 0 or soak_secs > 0) .ring_soak else .ring)
    else if (soak > 0 or soak_secs > 0)
        (if (cfg.size == 2 and soak_secs == 0) .pair_soak else .ring_soak)
    else
        .standard;
    return .{
        .cfg = cfg,
        .mode = mode,
        .soak_iters = soak,
        .soak_secs = soak_secs,
        .next = ringNext(cfg.rank, cfg.size),
        .steps = if (mode == .ring) ring_steps[0..] else ring_steps[0..0],
    };
}

/// `--ring`: times `r -> (r + 1) % N` ring hops at prefill hidden sizes (`bfloat16`) across `2..max_ranks`.
fn ringProbe(io: std.Io, link: *const Link, steps: []const RingStep, s: mlx.mlx_stream) !void {
    const next = link.nextRank();
    const prev = link.prevRank();
    for (steps) |st| {
        const shape = [_]c_int{ 1, st.rows, st.hidden };
        var x: ?mlx.mlx_array = null;
        if (link.rank == 0) {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_ones(&a, &shape, 3, .bfloat16, s));
            try evalOne(a);
            x = a;
        }
        defer if (x) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var best: u64 = std.math.maxInt(u64);
        var total: u64 = 0;
        for (0..st.iters + 5) |i| {
            const sw = io_util.Stopwatch.init(io);
            if (link.rank == 0) {
                try sendNow(link, x.?, next);
                const back = try link.recv(&shape, .bfloat16, prev);
                defer _ = mlx.mlx_array_free(back);
                try evalOne(back);
            } else {
                const got = try link.recv(&shape, .bfloat16, prev);
                defer _ = mlx.mlx_array_free(got);
                try evalOne(got);
                try sendNow(link, got, next);
            }
            const ns = sw.read();
            if (i >= 5) {
                total += ns;
                best = @min(best, ns);
            }
        }
        if (link.rank == 0) {
            const bytes: f64 = @floatFromInt(st.bytes());
            const lap_mean_us = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(st.iters)) / 1000.0;
            const hop_mean_us = lap_mean_us / @as(f64, @floatFromInt(link.size));
            const hop_best_us = @as(f64, @floatFromInt(best)) / 1000.0 / @as(f64, @floatFromInt(link.size));
            log.info("[dist-probe] ring {d} ranks [1,{d},{d}] bf16 ({d:>9} B): lap {d:>9.1} us, hop mean {d:>8.1} us, hop best {d:>8.1} us, {d:>6.2} GB/s/hop\n", .{
                link.size, st.rows, st.hidden, st.bytes(), lap_mean_us, hop_mean_us, hop_best_us, bytes / (hop_mean_us * 1000.0),
            });
        }
    }
    log.info("[dist-probe] ring done ({d} ranks)\n", .{link.size});
}

/// Multi-rank ring soak (`--ring --soak N` / `--soak-secs S`): rank 0 rings every worker's bell
/// before each `r -> (r + 1) % N` RDMA hop and broadcasts `OP_STOP` so clock skew cannot deadlock.
fn soakRing(io: std.Io, link: *const Link, max_iters: u64, max_secs: u64, s: mlx.mlx_stream) !void {
    const next = link.nextRank();
    const prev = link.prevRank();
    if (link.rank == 0) {
        var rng = std.Random.DefaultPrng.init(0x5eed);
        const total_sw = io_util.Stopwatch.init(io);
        var report_sw = io_util.Stopwatch.init(io);
        const limit_ns: u64 = max_secs *| std.time.ns_per_s;
        var laps: u64 = 0;
        var report_laps: u64 = 0;
        var report_bytes: u64 = 0;
        while (true) {
            if ((max_iters > 0 and laps >= max_iters) or (limit_ns > 0 and total_sw.read() >= limit_ns)) {
                for (1..link.size) |k| try sendMsg(link, .{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k));
                break;
            }
            const rows: c_int = rng.random().intRangeAtMost(c_int, 1, 2400);
            const shape = [_]c_int{ 1, rows, ring_hidden };
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_ones(&x, &shape, 3, .bfloat16, s));
            try evalOne(x);
            const hdr: Msg = .{ OP_FORWARD, rows, @intCast(laps & 0x7fffffff), 0, 0, 0, 0, 0 };
            for (1..link.size) |k| try sendMsg(link, hdr, @intCast(k));
            try sendNow(link, x, next);
            const back = try link.recv(&shape, .bfloat16, prev);
            defer _ = mlx.mlx_array_free(back);
            try evalOne(back);
            laps += 1;
            report_laps += 1;
            report_bytes += @as(u64, @intCast(rows)) * @as(u64, @intCast(ring_hidden)) * 2;
            const report_ns = report_sw.read();
            if (report_laps >= 1000 or report_ns >= 10 * std.time.ns_per_s) {
                log.info("[dist-probe] ring soak ({d} ranks): {d} laps, {d} MB/hop in {d} ms\n", .{
                    link.size, laps, report_bytes >> 20, report_ns / std.time.ns_per_ms,
                });
                report_sw = io_util.Stopwatch.init(io);
                report_laps = 0;
                report_bytes = 0;
            }
        }
        log.info("[dist-probe] ring soak ({d} ranks): {d} laps clean in {d} ms\n", .{
            link.size, laps, total_sw.read() / std.time.ns_per_ms,
        });
        return;
    }
    var laps: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        if (m[0] == OP_STOP) break;
        if (m[0] != OP_FORWARD or m[1] <= 0) return error.DistBadMessage;
        const shape = [_]c_int{ 1, m[1], ring_hidden };
        const got = try link.recv(&shape, .bfloat16, prev);
        defer _ = mlx.mlx_array_free(got);
        try evalOne(got);
        try sendNow(link, got, next);
        laps += 1;
    }
    log.info("[dist-probe] ring soak rank {d}/{d}: {d} laps clean\n", .{ link.rank, link.size, laps });
}

/// `mlx-serve dist-probe --rank R [--size N] --coordinator IP:PORT --device rdma_enX [--ring] [--soak N | --soak-secs S] [--chain]`:
/// joins the group and measures round trips, N-rank ring hops, ring soak, or all_sum.
pub fn cmdProbe(io: std.Io, args: []const []const u8) !void {
    preferFastSynch();
    const probe = try parseProbeArgs(args);
    var link = try Link.open(io, probe.cfg);
    defer link.deinit();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    switch (probe.mode) {
        .pair_soak => return soakLink(io, &link, probe.next, probe.soak_iters, s),
        .chain => return chainProbe(io, &link, s),
        .ring => return ringProbe(io, &link, probe.steps, s),
        .ring_soak => return soakRing(io, &link, probe.soak_iters, probe.soak_secs, s),
        .standard => {},
    }
    const other: u32 = probe.next;

    // Round trips pair rank 0 with rank 1; the all_sum below is the part every rank of a larger group joins.
    const sizes = [_]c_int{ 1, 5120, 10240, 262144, 6553600 }; // f32 elements: 4 B .. 25 MB
    const pair_rounds = if (link.size == 2) sizes[0..] else sizes[0..0];
    for (pair_rounds) |n| {
        const shape = [_]c_int{n};
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&x, &shape, 1, .float32, s));
        defer _ = mlx.mlx_array_free(x);
        try evalOne(x);
        const iters: u32 = if (n > 1_000_000) 20 else 200;
        var best: u64 = std.math.maxInt(u64);
        var total: u64 = 0;
        for (0..iters + 5) |i| {
            var sw = io_util.Stopwatch.init(io);
            if (link.rank == 0) {
                const sent = try link.send(x, other);
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
                const back = try link.recv(&shape, .float32, other);
                defer _ = mlx.mlx_array_free(back);
                try evalOne(back);
            } else {
                const got = try link.recv(&shape, .float32, other);
                defer _ = mlx.mlx_array_free(got);
                try evalOne(got);
                const sent = try link.send(got, other);
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
            }
            const ns = sw.read();
            if (i >= 5) {
                total += ns;
                best = @min(best, ns);
            }
        }
        const bytes: f64 = @floatFromInt(@as(u64, @intCast(n)) * 4);
        const mean_us = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(iters)) / 1000.0;
        log.info("[dist-probe] round trip {d:>9} B: mean {d:>9.1} us, best {d:>9.1} us, {d:>6.2} GB/s each way\n", .{ n * 4, mean_us, @as(f64, @floatFromInt(best)) / 1000.0, 2.0 * bytes / (mean_us * 1000.0) });
    }
    for ([_]c_int{ 10240, 262144 }) |n| {
        const shape = [_]c_int{n};
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&x, &shape, 1, .bfloat16, s));
        defer _ = mlx.mlx_array_free(x);
        try evalOne(x);
        var total: u64 = 0;
        const iters: u32 = 200;
        var v: f32 = 0;
        for (0..iters + 5) |i| {
            var sw = io_util.Stopwatch.init(io);
            const r = try link.allSum(x);
            defer _ = mlx.mlx_array_free(r);
            try evalOne(r);
            if (i >= 5) total += sw.read();
            if (i == 0) {
                var first = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(first);
                var f32a = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(f32a);
                try mlx.check(mlx.mlx_astype(&f32a, r, .float32, s));
                try mlx.check(mlx.mlx_sum(&first, f32a, false, s));
                try mlx.check(mlx.mlx_array_item_float32(&v, first));
            }
        }
        log.info("[dist-probe] all_sum bf16 {d:>9} B: mean {d:>9.1} us (sum check {d} == {d})\n", .{ n * 2, @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(iters)) / 1000.0, v, n * @as(c_int, @intCast(link.size)) });
    }
    log.info("[dist-probe] done\n", .{});
}

fn soakLink(io: std.Io, link: *const Link, other: u32, n: u64, s: mlx.mlx_stream) !void {
    // Both ranks draw the same sizes: 1..2400 rows of a 20 KB stream, the range real hops span.
    var rng = std.Random.DefaultPrng.init(0x5eed);
    var sw = io_util.Stopwatch.init(io);
    var bytes: u64 = 0;
    for (0..n) |k| {
        const rows: c_int = rng.random().intRangeAtMost(c_int, 1, 2400);
        const shape = [_]c_int{ 1, rows, 10240 };
        if (link.rank == 0) {
            var x = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&x, &shape, 3, .bfloat16, s));
            defer _ = mlx.mlx_array_free(x);
            try evalOne(x);
            try sendMsg(link, .{ OP_FORWARD, rows, @intCast(k & 0x7fffffff), 0, 0, 0, 0, 0 }, other);
            const sent = try link.send(x, other);
            defer _ = mlx.mlx_array_free(sent);
            try evalOne(sent);
            const back = try link.recv(&shape, .bfloat16, other);
            defer _ = mlx.mlx_array_free(back);
            try evalOne(back);
        } else {
            const m = try recvMsg(link, other);
            if (m[1] != rows) return error.DistBadMessage;
            const got = try link.recv(&shape, .bfloat16, other);
            defer _ = mlx.mlx_array_free(got);
            try evalOne(got);
            const sent = try link.send(got, other);
            defer _ = mlx.mlx_array_free(sent);
            try evalOne(sent);
        }
        bytes += @as(u64, @intCast(rows)) * 20480;
        if ((k + 1) % 1000 == 0) {
            log.info("[dist-probe] soak: {d} round trips, {d} MB each way in {d} ms\n", .{ k + 1, bytes >> 20, sw.read() / std.time.ns_per_ms });
            sw = io_util.Stopwatch.init(io);
            bytes = 0;
        }
    }
    log.info("[dist-probe] soak: {d} round trips clean\n", .{n});
}

pub fn parseArgs(args: []const []const u8) !Config {
    var rank: ?u32 = null;
    var size: u32 = 2;
    var coordinator: ?[]const u8 = null;
    var device: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (i + 1 >= args.len) {
            log.err("[dist] {s} needs a value\n", .{a});
            return error.InvalidArgs;
        }
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--rank")) {
            rank = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, a, "--size")) {
            size = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, a, "--coordinator")) {
            coordinator = v;
        } else if (std.mem.eql(u8, a, "--device")) {
            device = v;
        } else {
            log.err("[dist] unknown option {s}\n", .{a});
            return error.InvalidArgs;
        }
        i += 1;
    }
    if (rank == null or coordinator == null or device == null) {
        log.err("usage: mlx-serve dist-probe --rank N [--size N] --coordinator IP:PORT --device rdma_enX[+rdma_enZ][,rdma_enY...]\n", .{});
        return error.InvalidArgs;
    }
    if (size < 2 or size > max_ranks or rank.? >= size) {
        log.err("[dist] --size takes 2..{d} ranks and --rank one below it: got rank {d} of {d}\n", .{ max_ranks, rank.?, size });
        return error.InvalidArgs;
    }
    return .{ .rank = rank.?, .size = size, .coordinator = coordinator.?, .device = device.? };
}

/// A worker's arguments with `--rank 1` added unless it names its own (a pair's worker is rank 1).
fn workerArgs(args: []const []const u8, out: [][]const u8) []const []const u8 {
    @memcpy(out[0..args.len], args);
    for (args) |a| if (std.mem.eql(u8, a, "--rank")) return out[0..args.len];
    out[args.len] = "--rank";
    out[args.len + 1] = "1";
    return out[0 .. args.len + 2];
}

test "deviceMatrixJson: each row names the local device, the diagonal is null" {
    var buf: [256]u8 = undefined;
    const j = try deviceMatrixJson(.{ .rank = 1, .coordinator = "x:1", .device = "rdma_en1" }, &buf);
    try std.testing.expectEqualStrings("[[null,\"rdma_en1\"],[\"rdma_en1\",null]]", j);
}

test "deviceMatrixJson: ports joined by + are cables to one peer, written as a list" {
    var buf: [512]u8 = undefined;
    const j = try deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "rdma_en3+rdma_en4" }, &buf);
    try std.testing.expectEqualStrings("[[null,[\"rdma_en3\",\"rdma_en4\"]],[[\"rdma_en3\",\"rdma_en4\"],null]]", j);
    const n = try deviceMatrixJson(.{ .rank = 0, .size = 3, .coordinator = "x:1", .device = "-,a+b,c+d" }, &buf);
    try std.testing.expectEqualStrings("[[null,[\"a\",\"b\"],[\"c\",\"d\"]],[[\"a\",\"b\"],null,[\"c\",\"d\"]],[[\"c\",\"d\"],[\"a\",\"b\"],null]]", n);
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "rdma_en3+" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "rdma_en3++rdma_en4" }, &buf));
    // Spaces around `+` and `,` read the same.
    const t = try deviceMatrixJson(.{ .rank = 0, .size = 3, .coordinator = "x:1", .device = "-, a + b , c+d" }, &buf);
    try std.testing.expectEqualStrings("[[null,[\"a\",\"b\"],[\"c\",\"d\"]],[[\"a\",\"b\"],null,[\"c\",\"d\"]],[[\"c\",\"d\"],[\"a\",\"b\"],null]]", t);
    // Every peer has the same number of cables, a port is named once (to one peer or across peers), and `-` is
    // never a cable.
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .size = 3, .coordinator = "x:1", .device = "-,a+b,c" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "rdma_en3+rdma_en3" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .size = 3, .coordinator = "x:1", .device = "-,a+b,b+c" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "rdma_en3+-" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = "-" }, &buf));
    // A pair's single port is trimmed as a list entry is.
    const one = try deviceMatrixJson(.{ .rank = 0, .coordinator = "x:1", .device = " rdma_en1 " }, &buf);
    try std.testing.expectEqualStrings("[[null,\"rdma_en1\"],[\"rdma_en1\",null]]", one);
}

test "dist N-rank: a device list names each peer's port in this rank's row, and every row is a valid mesh" {
    var buf: [512]u8 = undefined;
    // Rank 2 of 4: its own entry is `-`; the other rows repeat names so JACCL's whole-square check passes.
    const j = try deviceMatrixJson(.{ .rank = 2, .size = 4, .coordinator = "x:1", .device = "rdma_en2,rdma_en3,-,rdma_en5" }, &buf);
    try std.testing.expectEqualStrings("[[null,\"rdma_en3\",\"rdma_en2\",\"rdma_en5\"],[\"rdma_en2\",null,\"rdma_en3\",\"rdma_en5\"],[\"rdma_en2\",\"rdma_en3\",null,\"rdma_en5\"],[\"rdma_en2\",\"rdma_en3\",\"rdma_en5\",null]]", j);
    // An empty own entry reads as `-`.
    const e = try deviceMatrixJson(.{ .rank = 0, .size = 4, .coordinator = "x:1", .device = ",a,b,c" }, &buf);
    try std.testing.expectEqualStrings("[[null,\"a\",\"b\",\"c\"],[\"a\",null,\"b\",\"c\"],[\"b\",\"a\",null,\"c\"],[\"c\",\"a\",\"b\",null]]", e);
    // A pair's list writes the pair's matrix.
    const p = try deviceMatrixJson(.{ .rank = 1, .size = 2, .coordinator = "x:1", .device = "rdma_en1,-" }, &buf);
    try std.testing.expectEqualStrings("[[null,\"rdma_en1\"],[\"rdma_en1\",null]]", p);
    // Past a pair one port cannot face every peer; a list must have one entry per rank, own entry empty.
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .size = 4, .coordinator = "x:1", .device = "rdma_en1" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .size = 4, .coordinator = "x:1", .device = "-,a,b" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 1, .size = 4, .coordinator = "x:1", .device = "-,a,b,c" }, &buf));
    try std.testing.expectError(error.DistDeviceList, deviceMatrixJson(.{ .rank = 0, .size = 4, .coordinator = "x:1", .device = "-,a,,c" }, &buf));
}

test "dist N-rank: past a pair rank 0 listens on every address, each worker dials its own" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("10.254.77.1:32323", try jacclCoordinator(.{ .rank = 0, .size = 2, .coordinator = "10.254.77.1:32323", .device = "d" }, &buf));
    try std.testing.expectEqualStrings("0.0.0.0:32323", try jacclCoordinator(.{ .rank = 0, .size = 4, .coordinator = "10.254.12.1:32323", .device = "d" }, &buf));
    try std.testing.expectEqualStrings("10.254.13.1:32323", try jacclCoordinator(.{ .rank = 2, .size = 4, .coordinator = "10.254.13.1:32323", .device = "d" }, &buf));
    const pair = try bellAddress(.{ .rank = 0, .size = 2, .coordinator = "10.254.77.1:32323", .device = "d" });
    try std.testing.expectEqual([4]u8{ 10, 254, 77, 1 }, pair.ip4);
    const four = try bellAddress(.{ .rank = 0, .size = 4, .coordinator = "10.254.12.1:32323", .device = "d" });
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, four.ip4);
    try std.testing.expectEqual(@as(u16, 32323), four.port);
    const worker = try bellAddress(.{ .rank = 3, .size = 4, .coordinator = "10.254.14.1:32323", .device = "d" });
    try std.testing.expectEqual([4]u8{ 10, 254, 14, 1 }, worker.ip4);
}

test "dist N-rank: --rank and --size name the worker's place; a pair is the default" {
    const pair = try parseArgs(&.{ "--rank", "1", "--coordinator", "10.0.0.1:5", "--device", "rdma_en1" });
    try std.testing.expectEqual(@as(u32, 2), pair.size);
    const four = try parseArgs(&.{ "--rank", "3", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "a,b,c,-" });
    try std.testing.expectEqual(@as(u32, 3), four.rank);
    try std.testing.expectEqual(@as(u32, 4), four.size);
    try std.testing.expectError(error.InvalidArgs, parseArgs(&.{ "--rank", "4", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseArgs(&.{ "--rank", "0", "--size", "1", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseArgs(&.{ "--rank", "0", "--size", "99", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    // The worker's own --rank wins over the default it adds.
    var out: [12][]const u8 = undefined;
    const w = workerArgs(&.{ "--rank", "2", "--size", "4", "--coordinator", "c:1", "--device", "d" }, &out);
    try std.testing.expectEqual(@as(u32, 2), (try parseArgs(w)).rank);
    const d = workerArgs(&.{ "--coordinator", "c:1", "--device", "d" }, &out);
    try std.testing.expectEqual(@as(u32, 1), (try parseArgs(d)).rank);
}

test "LayerSpan.remap: a later rank renumbers its trunk layers and drops the head-only towers" {
    var buf: [128]u8 = undefined;
    const tail: LayerSpan = .{ .start = 32, .end = 48, .total = 48 };
    try std.testing.expectEqualStrings("model.language_model.layers.0.mlp.gate.weight", tail.remap("model.language_model.layers.32.mlp.gate.weight", &buf).?);
    try std.testing.expectEqualStrings("language_model.model.layers.15.self_attn.q_proj.weight", tail.remap("language_model.model.layers.47.self_attn.q_proj.weight", &buf).?);
    try std.testing.expect(tail.remap("model.language_model.layers.31.mlp.gate.weight", &buf) == null);
    try std.testing.expect(tail.remap("mtp.layers.0.attn_hyper_connection.hc_norm.weight", &buf) == null);
    try std.testing.expect(tail.remap("model.visual.blocks.3.attn.qkv.weight", &buf) == null);
    try std.testing.expectEqualStrings("lm_head.weight", tail.remap("lm_head.weight", &buf).?);

    const head: LayerSpan = .{ .start = 0, .end = 32, .total = 48 };
    try std.testing.expectEqualStrings("model.language_model.layers.31.mlp.gate.weight", head.remap("model.language_model.layers.31.mlp.gate.weight", &buf).?);
    try std.testing.expect(head.remap("model.language_model.layers.32.mlp.gate.weight", &buf) == null);
    try std.testing.expectEqualStrings("mtp.layers.0.attn_hyper_connection.hc_norm.weight", head.remap("mtp.layers.0.attn_hyper_connection.hc_norm.weight", &buf).?);
}

test "chooseSplits: a 2:1 memory split puts two thirds of the layers on rank 0, on a group boundary" {
    var buf: [max_ranks]LayerSpan = undefined;
    try std.testing.expectEqual(@as(u32, 32), (try chooseSplits(48, 4, &.{ 240_000, 120_000 }, null, &buf))[0].end);
    try std.testing.expectEqual(@as(u32, 24), (try chooseSplits(48, 4, &.{ 100, 100 }, null, &buf))[0].end);
    try std.testing.expectEqual(@as(u32, 44), (try chooseSplits(48, 4, &.{ 1000, 1 }, null, &buf))[0].end);
    try std.testing.expectEqual(@as(u32, 4), (try chooseSplits(48, 4, &.{ 1, 1000 }, null, &buf))[0].end);
}

test "Shard: gate/up keep a band of rows per expert, down a band of columns" {
    try std.testing.expect(Shard.axis("language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight").? == .rows);
    try std.testing.expect(Shard.axis("language_model.model.layers.3.mlp.shared_expert.down_proj.scales").? == .cols);
    try std.testing.expect(Shard.axis("language_model.model.layers.3.mlp.switch_mlp.gate_proj.expert_scale") == null);
    try std.testing.expect(Shard.axis("language_model.model.layers.3.mlp.shared_expert_gate.weight") == null);
    try std.testing.expect(Shard.axis("mtp.layers.0.mlp.switch_mlp.up_proj.weight") == null);
    // [2 experts, 4 rows, 2 bytes]: rank 1 of 2 keeps rows 2..3 of each expert.
    const buf = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17 };
    var out: [8]u8 = undefined;
    (Shard{ .rank = 1, .size = 2 }).slice(&out, &buf, 2, 4, 2);
    try std.testing.expectEqualSlices(u8, &.{ 4, 5, 6, 7, 14, 15, 16, 17 }, &out);
}

test "Shard: DeepSeek-V4.1 splits its experts and its attention by heads, not its indexer, compressor, routers or DSpark stages" {
    try std.testing.expect(Shard.axis("layers.3.ffn.experts.w1.weight").? == .rows);
    try std.testing.expect(Shard.axis("layers.3.ffn.experts.w3.scales").? == .rows);
    try std.testing.expect(Shard.axis("layers.3.ffn.experts.w2.weight").? == .cols);
    try std.testing.expect(Shard.axis("layers.3.ffn.shared_experts.w1.weight").? == .rows);
    try std.testing.expect(Shard.axis("layers.3.ffn.shared_experts.w2.scales").? == .cols);
    try std.testing.expect(Shard.axis("language_model.layers.3.attn.wq_b.scales").? == .rows);
    try std.testing.expect(Shard.axis("language_model.layers.3.attn.wo_a.weight").? == .rows);
    try std.testing.expect(Shard.axis("language_model.layers.3.attn.wo_b.weight").? == .cols);
    try std.testing.expect(Shard.axis("language_model.layers.3.attn.attn_sink").? == .vec);
    try std.testing.expect(Shard.axis("layers.3.attn.indexer.wq_b.weight") == null);
    try std.testing.expect(Shard.axis("layers.3.attn.wq_a.weight") == null);
    try std.testing.expect(Shard.axis("layers.3.attn.wkv.weight") == null);
    try std.testing.expect(Shard.axis("layers.3.attn.compressor.wkv.weight") == null);
    try std.testing.expect(Shard.axis("layers.3.ffn.gate.weight") == null);
    try std.testing.expect(Shard.axis("layers.3.ffn.gate.bias") == null);
    try std.testing.expect(Shard.axis("mtp.0.ffn.experts.w1.weight") == null);
    try std.testing.expect(Shard.axis("mtp.0.attn.wq_b.weight") == null);
}

test "clusterJson: valid JSON naming both ranks' layers and the worker" {
    const a = std.testing.allocator;
    var p: Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 2 }, .mode = .pipeline, .model = "/m/org/Flash-FP4", .split = null, .span = .{ .start = 0, .end = 16, .total = 48 }, .planned = true, .ready = true, .exchanges = 3 };
    p.remotes[1].hello = .{ .avail_mib = 100, .total_mib = 128 };
    const name = "Mac \"two\"";
    @memcpy(p.remotes[1].name_buf[0..name.len], name);
    p.remotes[1].name_len = name.len;
    const j = try clusterJson(a, &p);
    defer a.free(j);
    const doc = try std.fmt.allocPrint(a, "{{{s}}}", .{j[1..]});
    defer a.free(doc);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, doc, .{});
    defer parsed.deinit();
    const c = parsed.value.object.get("cluster").?.object;
    try std.testing.expectEqualStrings("pipeline", c.get("mode").?.string);
    try std.testing.expectEqualStrings("Flash-FP4", c.get("model").?.string);
    try std.testing.expectEqual(@as(i64, 16), c.get("here").?.array.items[1].integer);
    try std.testing.expectEqualStrings(name, c.get("worker_name").?.string);
}

test "findModel pairs the host's copy of a name, not another quantization of it" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "org-a/Flash", "org-b/Flash" }, [_][]const u8{ "4bit", "8bit" }) |dir, q| {
        try tmp.dir.createDirPath(io, dir);
        const cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        defer allocator.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = cfg, .data = q });
        const w = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir});
        defer allocator.free(w);
        try tmp.dir.writeFile(io, .{ .sub_path = w, .data = q });
    }
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd)));
    const root = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(root);
    const b = try std.fmt.allocPrint(allocator, "{s}/org-b/Flash", .{root});
    defer allocator.free(b);

    const found = (try findModel(io, allocator, &.{root}, "Flash", try modelIdentity(io, allocator, b))).?;
    defer allocator.free(found);
    try std.testing.expectEqualStrings(b, found);
    try std.testing.expectError(error.DistModelMismatch, findModel(io, allocator, &.{root}, "Flash", 42));
    try std.testing.expect((try findModel(io, allocator, &.{root}, "Other", 42)) == null);
}

test "pairFields names the model a Thunderbolt pair leads, as valid JSON" {
    const a = std.testing.allocator;
    const f = try pairFieldsFor(a, "MiniMax \"H3\"", false);
    defer a.free(f);
    const j = try std.fmt.allocPrint(a, "{{\"os\":\"macos\"{s}}}", .{f});
    defer a.free(j);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, j, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("MiniMax \"H3\"", parsed.value.object.get("leads").?.string);
    try std.testing.expect(!parsed.value.object.get("joined").?.bool);
}

test "a plan made for one copy refuses another folder of the same name" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "a/Flash", "b/Flash" }, [_][]const u8{ "4bit", "8bit" }) |dir, q| {
        try tmp.dir.createDirPath(io, dir);
        const cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        defer allocator.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = cfg, .data = q });
    }
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd)));
    const a = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}/a/Flash", .{ cwd, tmp.sub_path });
    defer allocator.free(a);
    const b = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}/b/Flash", .{ cwd, tmp.sub_path });
    defer allocator.free(b);

    cluster().group = .{ .io = io, .allocator = allocator, .mode = .pipeline, .model = a, .split = null };
    defer cluster().group = null;
    var p: Peer = undefined;
    p.plan_id = try modelIdentity(io, allocator, a);
    try p.samePlannedCopy(a);
    try std.testing.expectError(error.DistModelMismatch, p.samePlannedCopy(b));
}

test "the pair holds its own folder, not another one with the same name" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest; // a cluster exists only on macOS
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "a/Flash");
    try tmp.dir.createDirPath(io, "b/Flash");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const a = try std.fmt.allocPrint(allocator, "{s}/a/Flash", .{root});
    defer allocator.free(a);
    const a_spelled = try std.fmt.allocPrint(allocator, "{s}/b/../a/Flash/", .{root});
    defer allocator.free(a_spelled);
    const b = try std.fmt.allocPrint(allocator, "{s}/b/Flash", .{root});
    defer allocator.free(b);

    cluster().group = .{ .io = io, .allocator = allocator, .mode = .pipeline, .model = a, .split = null };
    defer cluster().group = null;
    cluster().joined.store(true, .release);
    defer cluster().joined.store(false, .release);
    try std.testing.expect(holds(a));
    try std.testing.expect(holds(a_spelled));
    try std.testing.expect(!holds(b));
    // The other folder loads, and is billed, whole.
    var c: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 8 };
    cluster().free_mib[1].store(40, .release);
    defer cluster().free_mib[1].store(0, .release);
    try std.testing.expectEqual(@as(u64, 800), hostShare(b, &c, 800));
}

test "parseCoordinator reads the host's address and port" {
    const c = try parseCoordinator("10.254.77.1:32323");
    try std.testing.expectEqual([4]u8{ 10, 254, 77, 1 }, c.ip4);
    try std.testing.expectEqual(@as(u16, 32323), c.port);
    try std.testing.expectError(error.DistBadCoordinator, parseCoordinator("10.254.77:32323"));
    try std.testing.expectError(error.DistBadCoordinator, parseCoordinator("10.254.77.1"));
}

test "the bell wakes rank 1 once per ring, says which ring, and reports a host that left" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39411 };
    const listener = Bell.listen(coord, 1);
    try std.testing.expect(listener >= 0);
    defer _ = std.c.close(listener);
    const worker = Bell.connect(coord, 1);
    try std.testing.expect(worker.open());
    const got = Bell.acceptRank(listener, 10_000).?;
    try std.testing.expectEqual(@as(u32, 1), got.rank);
    const host = got.bell;
    try host.ring();
    try host.pipe();
    try host.ring();
    try std.testing.expectEqual(Bell.msg_byte, try worker.wait());
    try std.testing.expectEqual(Bell.pipe_byte, try worker.wait());
    try std.testing.expectEqual(Bell.msg_byte, try worker.wait());
    _ = std.c.close(host.fd);
    try std.testing.expectError(error.DistPeerGone, worker.wait());
    _ = std.c.close(worker.fd);
}

test "the worker's watcher leaves the rings to wait and ends when rank 0's bell closes" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    const host: Bell = .{ .fd = sv[0] };
    const worker: Bell = .{ .fd = sv[1] };
    defer _ = std.c.close(worker.fd);
    try host.ring();
    const Watch = struct {
        fn run(b: Bell, gone: *std.atomic.Value(bool)) void {
            gone.store(b.untilGone(), .release);
        }
    };
    var gone = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Watch.run, .{ worker, &gone });
    crt.sleepMs(100);
    var fds = [_]std.posix.pollfd{.{ .fd = worker.fd, .events = std.posix.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(@as(usize, 1), try std.posix.poll(&fds, 2000));
    try std.testing.expectEqual(Bell.msg_byte, try worker.wait());
    _ = std.c.close(host.fd);
    t.join();
    try std.testing.expect(gone.load(.acquire));
}

test "an idle bell notices a peer that vanished within a minute, on both ends" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39441 };
    const listener = Bell.listen(coord, 1);
    try std.testing.expect(listener >= 0);
    defer _ = std.c.close(listener);
    const worker = Bell.connect(coord, 1);
    try std.testing.expect(worker.open());
    defer _ = std.c.close(worker.fd);
    const host = Bell.acceptRank(listener, 10_000).?.bell;
    defer _ = std.c.close(host.fd);
    for ([_]Bell{ host, worker }) |b| {
        var v: [4]c_int = .{ 0, 0, 0, 0 };
        const opts = [_][2]i32{
            .{ std.posix.SOL.SOCKET, std.posix.SO.KEEPALIVE },
            .{ std.posix.IPPROTO.TCP, std.posix.TCP.KEEPALIVE },
            .{ std.posix.IPPROTO.TCP, std.posix.TCP.KEEPINTVL },
            .{ std.posix.IPPROTO.TCP, std.posix.TCP.KEEPCNT },
        };
        for (opts, &v) |o, *out| {
            var len: std.posix.socklen_t = @sizeOf(c_int);
            try std.testing.expectEqual(@as(c_int, 0), std.c.getsockopt(b.fd, o[0], @intCast(o[1]), out, &len));
        }
        try std.testing.expect(v[0] != 0);
        try std.testing.expect(v[1] + v[2] * v[3] <= 60);
    }
}

test "the worker answers whether it has the host's copy of the model when it joins" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "host/Flash", "worker/Flash", "other/Flash" }, [_][]const u8{ "4bit", "4bit", "8bit" }) |dir, q| {
        try tmp.dir.createDirPath(io, dir);
        const cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        defer allocator.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = cfg, .data = q });
    }
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd)));
    const base = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(base);
    const host_model = try std.fmt.allocPrint(allocator, "{s}/host/Flash", .{base});
    defer allocator.free(host_model);
    cluster().group = .{ .io = io, .allocator = allocator, .mode = .pipeline, .model = host_model, .split = null };
    defer cluster().group = null;
    defer cluster().copies[1].store(-1, .release);

    const Case = struct { root: []const u8, want: i32 };
    for ([_]Case{ .{ .root = "worker", .want = 0 }, .{ .root = "other", .want = MISMATCH }, .{ .root = "nowhere", .want = NOT_FOUND } }) |c| {
        const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39421 };
        const listener = Bell.listen(coord, 1);
        try std.testing.expect(listener >= 0);
        defer _ = std.c.close(listener);
        var worker: Link = .{ .group = undefined, .rank = 1, .size = 2 };
        worker.bells[0] = Bell.connect(coord, 1);
        defer _ = std.c.close(worker.bells[0].fd);
        var host: Link = .{ .group = undefined, .rank = 0, .size = 2 };
        host.bells[1] = Bell.acceptRank(listener, 10_000).?.bell;
        defer _ = std.c.close(host.bells[1].fd);
        const asker = try std.Thread.spawn(.{}, askForModel, .{ &host, 1 });
        const root = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, c.root });
        defer allocator.free(root);
        const has = try answerModel(io, allocator, &worker, &.{root});
        asker.join();
        try std.testing.expectEqual(c.want == 0, has);
        try std.testing.expectEqual(c.want, cluster().copies[1].load(.acquire));
    }
}

test "a paired model is never picked to unload while the worker is joined" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest; // a cluster exists only on macOS
    const reg_mod = @import("../../../host/registry/registry.zig");
    var reg = try reg_mod.ModelRegistry.init(std.testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const flash = try reg.registerStub("Flash", "/m/Flash", 100);
    const other = try reg.registerStub("other", "other", 100);
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(flash, 100);
    reg.markReadyLocked(other, 100);
    reg.mutex.unlock(reg.io);
    _ = try reg.ensureLoaded("other");
    reg.release(other); // `other` is now the newest; Flash the oldest

    cluster().group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Flash", .split = null };
    defer cluster().group = null;
    cluster().joined.store(true, .release);
    defer cluster().joined.store(false, .release);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    try std.testing.expectEqualStrings("other", reg.pickLruEvictable("", false).?.id);
    try std.testing.expect(!reg_mod.ModelRegistry.idleEvictable(flash, std.math.maxInt(i64), 0));
    cluster().joined.store(false, .release);
    try std.testing.expectEqualStrings("Flash", reg.pickLruEvictable("", false).?.id);
}

test "the leader bills only the layers it keeps of a model its pair splits" {
    var c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    c.dsv4_compress_ratios[0..8].* = .{ 0, 0, 2, 2, 2, 1, 1, 1 };
    c.dsv41_kv_sources = (1 << 2) | (1 << 5);
    c.dsv41_index_sources = (1 << 2) | (1 << 5) | (1 << 7);
    c.dsv41_candidate_source = 5;
    c.dsv41_engram_layers[0..2].* = .{ 1, 2 };
    c.dsv41_n_engram_layers = 2;
    const g: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/V41", .split = null };
    // The worker's 40% holds layers 5..8: this Mac keeps 5 of 8.
    try std.testing.expectEqual(@as(u64, 500), shareForRanks(g, &c, 800, &.{ 60, 40 }));
    // A worker that has not said how much it has: the whole model.
    try std.testing.expectEqual(@as(u64, 800), shareForRanks(g, &c, 800, &.{ 60, 0 }));
}

test "dist N-rank: rank 0 files each worker's bell under the rank it names, and a restarted worker's replaces the old one" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39431 };
    var rv: Rendezvous = .{ .listener = Bell.listen(coord, 3), .size = 4 };
    try std.testing.expect(rv.listener >= 0);
    defer rv.close();
    const t = try std.Thread.spawn(.{}, Rendezvous.run, .{&rv});
    const w3 = Bell.connect(coord, 3);
    const w1 = Bell.connect(coord, 1);
    try std.testing.expect(w3.open() and w1.open());
    defer _ = std.c.close(w3.fd);
    try std.testing.expect(rv.waitAll(3000) == false);
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("2", missingRanks(rv.seen(), 4, &buf));
    // Rank 1 restarts: its new connection wins and the old one is closed.
    const w1b = Bell.connect(coord, 1);
    defer _ = std.c.close(w1b.fd);
    _ = std.c.close(w1.fd);
    const w2 = Bell.connect(coord, 2);
    defer _ = std.c.close(w2.fd);
    try std.testing.expect(rv.waitAll(3000));
    rv.stop.store(true, .release);
    t.join();
    try std.testing.expectEqualStrings("", missingRanks(rv.seen(), 4, &buf));
    var link: Link = .{ .group = undefined, .rank = 0, .size = 4 };
    rv.handOver(&link);
    for (1..4) |k| try std.testing.expect(link.bells[k].open());
    defer for (1..4) |k| {
        _ = std.c.close(link.bells[k].fd);
    };
    try link.bells[1].ring();
    try std.testing.expectEqual(Bell.msg_byte, try w1b.wait());
    try link.bells[3].pipe();
    try std.testing.expectEqual(Bell.pipe_byte, try w3.wait());
    try std.testing.expectEqual(@as(u32, 0b1110), bellMask(&link.bells, 4));
}

test "dist N-rank: the watcher names the worker whose bell closed, after reading the others' step times" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var pairs: [4][2]std.c.fd_t = undefined;
    var link: Link = .{ .group = undefined, .rank = 0, .size = 4 };
    for (1..4) |k| {
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pairs[k]));
        link.bells[k] = .{ .fd = pairs[k][0] };
    }
    defer for (1..4) |k| {
        _ = std.c.close(pairs[k][0]);
        if (k != 2) _ = std.c.close(pairs[k][1]);
    };
    var took: [4]u8 = undefined;
    std.mem.writeInt(u32, &took, 1234, .little);
    try (Bell{ .fd = pairs[1][1] }).writeAll(&took);
    var last: u32 = 0;
    // Rank 1's time is read first; then rank 2 leaves.
    const t = try std.Thread.spawn(.{}, struct {
        fn leave(fd: std.c.fd_t) void {
            crt.sleepMs(200);
            _ = std.c.close(fd);
        }
    }.leave, .{pairs[2][1]});
    defer t.join();
    try std.testing.expectEqual(@as(u32, 2), watchBells(&link, &last));
    try std.testing.expectEqual(@as(u32, 1234), last);
}

test "dist N-rank: a load before every worker joined fails at once, as forming until the join timeout and late after it" {
    try std.testing.expectEqual(JoinState.joined, joinState(true, 0, 600));
    try std.testing.expectEqual(JoinState.forming, joinState(false, 599_999, 600));
    try std.testing.expectEqual(JoinState.late, joinState(false, 600_000, 600));
    // A pair's timeout is 0: late at once.
    try std.testing.expectEqual(JoinState.late, joinState(false, 0, 0));
}

test "dist N-rank: the join names every rank that has not joined, and refuses a rank without the model by its number" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("2, 3", missingRanks(0b0010, 4, &buf));
    try std.testing.expectEqualStrings("1, 2, 3", missingRanks(0, 4, &buf));
    try std.testing.expectEqualStrings("1", missingRanks(0, 2, &buf));
    try std.testing.expectEqualStrings("", missingRanks(0b1110, 4, &buf));
    try std.testing.expect(firstRefusal(&.{ 0, 0, 0, 0 }, 4) == null);
    const r = firstRefusal(&.{ 0, 0, MISMATCH, NOT_FOUND }, 4).?;
    try std.testing.expectEqual(@as(u32, 2), r.rank);
    try std.testing.expectEqual(MISMATCH, r.code);
    // A rank that was never asked (no bell) is no refusal.
    try std.testing.expect(firstRefusal(&.{ 0, -1, 0, 0 }, 4) == null);
}

test "dist N-rank: /props lists every worker of a four-Mac group" {
    const a = std.testing.allocator;
    var p: Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 4 }, .mode = .tensor, .model = "/m/V41", .split = null, .span = .{ .start = 0, .end = 43, .total = 43 }, .planned = true, .ready = true };
    for (1..4) |k| {
        p.remotes[k].hello = .{ .avail_mib = @intCast(100 * k), .total_mib = 256 };
        const name = try std.fmt.bufPrint(&p.remotes[k].name_buf, "studio{d}", .{k + 1});
        p.remotes[k].name_len = name.len;
        p.remotes[k].resident_mib = @intCast(10 * k);
    }
    const j = try clusterJson(a, &p);
    defer a.free(j);
    const doc = try std.fmt.allocPrint(a, "{{{s}}}", .{j[1..]});
    defer a.free(doc);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, doc, .{});
    defer parsed.deinit();
    const c = parsed.value.object.get("cluster").?.object;
    try std.testing.expectEqual(@as(i64, 4), c.get("size").?.integer);
    // The pair's fields stay rank 1's.
    try std.testing.expectEqualStrings("studio2", c.get("worker_name").?.string);
    const ws = c.get("workers").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), ws.len);
    try std.testing.expectEqual(@as(i64, 3), ws[2].object.get("rank").?.integer);
    try std.testing.expectEqualStrings("studio4", ws[2].object.get("name").?.string);
    try std.testing.expectEqual(@as(i64, 300), ws[2].object.get("free_mib").?.integer);
    try std.testing.expectEqual(@as(i64, 30), ws[2].object.get("resident_mib").?.integer);
}

test "dist N-rank: each of four Macs bills a quarter of a tensor split, plus the same tenth" {
    const c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    const g: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .tensor, .model = "/m/V41", .split = null, .size = 4 };
    try std.testing.expectEqual(@as(u64, 200 + 80), shareForRanks(g, &c, 800, &.{ 60, 40, 40, 40 }));
    var pair = g;
    pair.size = 2;
    try std.testing.expectEqual(@as(u64, 400 + 80), shareForRanks(pair, &c, 800, &.{ 60, 40 }));
    const q: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 8 };
    try std.testing.expectEqual(@as(u64, 400 + 80), shareForRanks(pair, &q, 800, &.{ 60, 40 }));
}

test "dist N-rank: tensor DSpark stages split only when the pack declares and ships them and they are wanted" {
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer ds.restore();
    const io = std.testing.io;
    const v41 = @import("../../../plugins/deepseek_v41/config.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = "" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    var table: @import("../../../abi/plugin.zig").ModelTable = undefined;
    table.passes = null;
    var cfg: v41.Config = .{ .num_hidden_layers = 4 };
    var b: @import("../plugin/config.zig").Binding = .{ .table = &table, .parsed = .{ .private = &cfg } };
    var c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .plugin = &b };
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.0.main_proj.weight\":\"a.safetensors\"}}" });
    try std.testing.expect(!dsv41DraftShard(io, &c, dir));
    cfg.dsv4_dspark_block_size = 5;
    cfg.dsv4_n_compress_ratios = 7;
    try std.testing.expect(dsv41DraftShard(io, &c, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"language_model.mtp.0.main_proj.weight\":\"a.safetensors\"}}" });
    try std.testing.expect(dsv41DraftShard(io, &c, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"layers.0.attn.wkv.weight\":\"a.safetensors\"}}" });
    try std.testing.expect(!dsv41DraftShard(io, &c, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.0.main_proj.weight\":\"a.safetensors\"}}" });
    c.mtp_override = false;
    try std.testing.expect(!dsv41DraftShard(io, &c, dir));
}

test "dist N-rank: an unload tells every worker to release, past one it cannot reach" {
    const Sender = struct {
        tried: *[max_ranks]bool,
        fn send(self: @This(), rank: u32) !void {
            self.tried[rank] = true;
            if (rank == 2) return error.DistPeerGone;
        }
    };
    var tried: [max_ranks]bool = @splat(false);
    try std.testing.expectEqual(@as(u32, 2), releaseEach(4, Sender{ .tried = &tried }));
    try std.testing.expect(!tried[0] and tried[1] and tried[2] and tried[3]);
}

test "dist N-rank: a plan kept past a failed load refuses a load that wants other DSpark stages" {
    const on: Shard = .{ .rank = 0, .size = 4, .stages = true };
    const off: Shard = .{ .rank = 0, .size = 4 };
    try samePlannedStages(on, true);
    try samePlannedStages(off, false);
    try std.testing.expectError(error.DistPlanStale, samePlannedStages(off, true));
    try std.testing.expectError(error.DistPlanStale, samePlannedStages(on, false));
}

test "dist N-rank: past a pair only DeepSeek-V4.1's tensor split forms a group, and only one its heads divide" {
    var c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .num_attention_heads = 64, .dsv4_o_groups = 8, .moe_intermediate_size = 2304 };
    try groupFits(.tensor, &c, 2);
    try groupFits(.tensor, &c, 4);
    try groupFits(.pipeline, &c, 2);
    try std.testing.expectError(error.DistShardUneven, groupFits(.tensor, &c, 3));
    try std.testing.expectError(error.DistNeedsPair, groupFits(.pipeline, &c, 4));
    try std.testing.expectError(error.DistNeedsPair, groupFits(.rows, &c, 4));
    var q: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 8, .num_experts = 4, .moe_intermediate_size = 512 };
    try groupFits(.tensor, &q, 2);
    try std.testing.expectError(error.DistNeedsPair, groupFits(.tensor, &q, 4));
}

test "dist N-rank: plugin with DistHooks.supports_tensor takes tensor mode and 1/N share; one without is refused" {
    const Hooks = struct {
        fn planFn(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn serveFn(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn supports4(_: *const abi.Parsed, hosts: u32) callconv(.c) bool {
            return hosts == 2 or hosts == 4;
        }
        const tensor_dist: abi.DistHooks = .{ .plan = &planFn, .serve = &serveFn, .supports_tensor = &supports4 };
        const pipe_only_dist: abi.DistHooks = .{ .plan = &planFn, .serve = &serveFn, .supports_tensor = null };
        const cache_hooks: abi.CacheHooks = .{};
        const weight_hooks: abi.WeightHooks = .{};
        const tensor_table: abi.ModelTable = .{
            .name = .of("toy_tp"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache_hooks,
            .dist = &tensor_dist,
            .weights = &weight_hooks,
        };
        const pipe_table: abi.ModelTable = .{
            .name = .of("toy_pp"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache_hooks,
            .dist = &pipe_only_dist,
            .weights = &weight_hooks,
        };
    };

    var tp_binding: plugin_config.Binding = .{ .table = &Hooks.tensor_table };
    var tp_cfg: model_mod.ModelConfig = .{
        .model_type = "toy_tp",
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_hidden_layers = 8,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .plugin = &tp_binding,
    };
    var pp_binding: plugin_config.Binding = .{ .table = &Hooks.pipe_table };
    var pp_cfg: model_mod.ModelConfig = .{ .model_type = "toy_pp", .num_hidden_layers = 8, .plugin = &pp_binding };

    const g4: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .tensor, .model = "/m/Toy", .split = null, .size = 4 };
    try groupFits(.tensor, &tp_cfg, 4);
    const want_share = placementForConfig(&tp_cfg, 4).rankBytes(800, 0);
    try std.testing.expect(want_share < 400);
    try std.testing.expectEqual(want_share, shareForRanks(g4, &tp_cfg, 800, &.{ 60, 40, 40, 40 }));
    try std.testing.expectEqual(Shard{ .rank = 0, .size = 4 }, try tensorPlanShard(&tp_cfg, 4));
    // Missing/unknown dimensions fall back conservatively to billing whole.
    var missing_cfg = tp_cfg;
    missing_cfg.hidden_size = 0;
    try std.testing.expectEqual(@as(u64, 800), shareForRanks(g4, &missing_cfg, 800, &.{ 60, 40, 40, 40 }));
    // Unsupported rank count (N=3) is refused and bills the whole model.
    var g3 = g4;
    g3.size = 3;
    try std.testing.expectError(error.DistNeedsPair, groupFits(.tensor, &tp_cfg, 3));
    try std.testing.expectEqual(@as(u64, 800), shareForRanks(g3, &tp_cfg, 800, &.{ 60, 40, 40 }));
    try std.testing.expectError(error.DistArchUnsupported, tensorPlanShard(&tp_cfg, 3));

    // Pipeline-only plugin without `supports_tensor` is refused for N=4 tensor and takes full share.
    try std.testing.expectError(error.DistNeedsPair, groupFits(.tensor, &pp_cfg, 4));
    try std.testing.expectEqual(@as(u64, 800), shareForRanks(g4, &pp_cfg, 800, &.{ 60, 40, 40, 40 }));
    try std.testing.expectError(error.DistArchUnsupported, tensorPlanShard(&pp_cfg, 4));
}

test "after the stop message rank 0 sends the worker nothing more" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest; // a cluster exists only on macOS
    // A read-only bell fails to ring, so no message reaches the (absent) RDMA link.
    const fd = std.c.open("/dev/null", .{ .ACCMODE = .RDONLY });
    defer _ = std.c.close(fd);
    cluster().peer_slot = .{ .link = .{ .group = undefined, .rank = 0, .size = 2 }, .mode = .pipeline, .model = "/m/H3", .split = null, .ready = true };
    cluster().peer_slot.?.link.bells[1] = .{ .fd = fd };
    defer {
        cluster().peer_slot = null;
        cluster().stopping.store(false, .release);
    }
    shutdown();
    try std.testing.expect(!peer().?.ready); // the model's unload at teardown must not message a stopped worker
    try std.testing.expect(cluster().stopping.load(.acquire));
}

test "dist N-rank: ring next and prev peer indexing forms a single cycle for N = 2, 3, 4, 8" {
    for ([_]u32{ 2, 3, 4, 8 }) |size| {
        var seen: [max_ranks]bool = @splat(false);
        var cur: u32 = 0;
        for (0..size) |step| {
            try std.testing.expectEqual(@as(u32, @intCast(step)), cur);
            try std.testing.expect(!seen[cur]);
            seen[cur] = true;
            const l: Link = .{ .group = undefined, .rank = cur, .size = size };
            const nxt = l.nextRank();
            const prv = l.prevRank();
            try std.testing.expectEqual((cur + 1) % size, nxt);
            try std.testing.expectEqual((cur + size - 1) % size, prv);
            try std.testing.expectEqual(cur, ringPrev(nxt, size));
            try std.testing.expectEqual(cur, ringNext(prv, size));
            if (size == 2) {
                try std.testing.expectEqual(1 - cur, nxt);
                try std.testing.expectEqual(1 - cur, prv);
            }
            cur = nxt;
        }
        try std.testing.expectEqual(@as(u32, 0), cur);
        for (0..size) |r| try std.testing.expect(seen[r]);
    }
}

test "dist N-rank: checkHost validates 2, 4, 8 ranks for pipeline and tensor and refuses bad size, rank, mode, or devices" {
    try checkHost(.{ .rank = 0, .size = 2, .coordinator = "10.0.0.1:5", .device = "rdma_en1" }, .pipeline);
    try checkHost(.{ .rank = 0, .size = 2, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1" }, .rows);
    try checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3" }, .pipeline);
    try checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3" }, .tensor);
    try checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3,rdma_en4,rdma_en5,rdma_en6,rdma_en7" }, .pipeline);
    try checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3,rdma_en4,rdma_en5,rdma_en6,rdma_en7" }, .tensor);
    try std.testing.expectError(error.InvalidArgs, checkHost(.{ .rank = 0, .size = 1, .coordinator = "10.0.0.1:5", .device = "-" }, .pipeline));
    try std.testing.expectError(error.InvalidArgs, checkHost(.{ .rank = 0, .size = max_ranks + 1, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f,g,h" }, .pipeline));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 4, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,a,b,c" }, .pipeline));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 8, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f,g" }, .pipeline));
    try std.testing.expectError(error.DistNeedsPair, checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,a,b,c" }, .rows));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "rdma_en1" }, .pipeline));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f" }, .pipeline));
}

test "dist N-rank: groupFits, hostShare, and /props scale across 2, 4, 8 pipeline ranks" {
    const q: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 48, .full_attention_interval = 4, .num_experts = 4, .moe_intermediate_size = 512 };
    for ([_]u32{ 2, 4, 8 }) |size| try groupFits(.pipeline, &q, size);
    try std.testing.expectError(error.InvalidArgs, groupFits(.pipeline, &q, 1));
    try std.testing.expectError(error.InvalidArgs, groupFits(.pipeline, &q, max_ranks + 1));
    var small = q;
    small.num_hidden_layers = 8;
    try groupFits(.pipeline, &small, 2);
    try std.testing.expectError(error.DistSplitOffInterval, groupFits(.pipeline, &small, 4));
    try std.testing.expectError(error.DistSplitOffInterval, groupFits(.pipeline, &small, 8));

    const ds: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .num_attention_heads = 64, .dsv4_o_groups = 8, .moe_intermediate_size = 4096 };
    for ([_]u32{ 2, 4, 8 }) |size| try groupFits(.tensor, &ds, size);
    try std.testing.expectError(error.InvalidArgs, groupFits(.tensor, &ds, max_ranks + 1));

    const gib: u64 = 1 << 30;
    const whole: u64 = 48 * gib;
    const g2: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Q", .split = null, .size = 2 };
    const g4: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Q", .split = null, .size = 4 };
    const g8: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Q", .split = null, .size = 8 };
    try std.testing.expectEqual(@as(u64, 24 * gib), shareForRanks(g2, &q, whole, &.{ 64_000, 64_000 }));
    try std.testing.expectEqual(@as(u64, 12 * gib), shareForRanks(g4, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000 }));
    // 48 layers with interval 4 = 12 groups across 8 equal ranks: ranks 0..3 hold 2 groups (8 layers), ranks 4..7 hold 1 (4 layers).
    try std.testing.expectEqual(@as(u64, 8 * gib), shareForRanks(g8, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000 }));
    const u: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 64, .full_attention_interval = 0 };
    try std.testing.expectEqual(@as(u64, 32 * gib), shareForRanks(g2, &u, 64 * gib, &.{ 64_000, 64_000 }));
    try std.testing.expectEqual(@as(u64, 16 * gib), shareForRanks(g4, &u, 64 * gib, &.{ 64_000, 64_000, 64_000, 64_000 }));
    try std.testing.expectEqual(@as(u64, 8 * gib), shareForRanks(g8, &u, 64 * gib, &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000 }));
    try std.testing.expectEqual(@as(u64, 20 * gib), shareForRanks(g4, &q, whole, &.{ 256_000, 128_000, 128_000, 64_000 }));

    // Any worker with 0 free MiB, an unsupported arch, or mismatched/invalid size falls back to billing whole.
    try std.testing.expectEqual(whole, shareForRanks(g4, &q, whole, &.{ 64_000, 64_000, 64_000, 0 }));
    try std.testing.expectEqual(whole, shareForRanks(g8, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 0 }));
    const other_arch: model_mod.ModelConfig = .{ .model_type = "llama", .num_hidden_layers = 48 };
    try std.testing.expectEqual(whole, shareForRanks(g4, &other_arch, whole, &.{ 64_000, 64_000, 64_000, 64_000 }));
    try std.testing.expectEqual(whole, shareForRanks(g4, &q, whole, &.{ 64_000, 64_000 }));
    const g9: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Q", .split = null, .size = max_ranks + 1 };
    try std.testing.expectEqual(whole, shareForRanks(g9, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000 }));

    // /props cluster JSON reports each pipeline worker's own span rather than [span.end, total].
    {
        const a = std.testing.allocator;
        var p: Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 4 }, .mode = .pipeline, .model = "/m/Q4", .split = null, .planned = true, .ready = true };
        const spans = try chooseSplits(48, 4, &.{ 256_000, 128_000, 128_000, 64_000 }, null, &p.spans);
        p.span = spans[0];
        for (1..4) |k| {
            const name = try std.fmt.bufPrint(&p.remotes[k].name_buf, "studio{d}", .{k + 1});
            p.remotes[k].name_len = name.len;
        }
        const j = try clusterJson(a, &p);
        defer a.free(j);
        const doc = try std.fmt.allocPrint(a, "{{{s}}}", .{j[1..]});
        defer a.free(doc);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, doc, .{});
        defer parsed.deinit();
        const c = parsed.value.object.get("cluster").?.object;
        try std.testing.expectEqual(@as(i64, 0), c.get("here").?.array.items[0].integer);
        try std.testing.expectEqual(@as(i64, 20), c.get("here").?.array.items[1].integer);
        try std.testing.expectEqual(@as(i64, 20), c.get("worker").?.array.items[0].integer);
        try std.testing.expectEqual(@as(i64, 32), c.get("worker").?.array.items[1].integer);
        const ws = c.get("workers").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), ws.len);
        const want = [_][2]i64{ .{ 20, 32 }, .{ 32, 44 }, .{ 44, 48 } };
        for (ws, want) |w, lr| {
            const arr = w.object.get("layers").?.array.items;
            try std.testing.expectEqual(lr[0], arr[0].integer);
            try std.testing.expectEqual(lr[1], arr[1].integer);
        }
    }

    if (comptime builtin.os.tag == .macos) {
        const io = std.testing.io;
        const allocator = std.testing.allocator;
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "M4");
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        const mdir = try std.fmt.allocPrint(allocator, "{s}/M4", .{root});
        defer allocator.free(mdir);
        cluster().group = .{ .io = io, .allocator = allocator, .mode = .pipeline, .model = mdir, .split = null, .size = 4 };
        defer cluster().group = null;
        cluster().joined.store(true, .release);
        defer cluster().joined.store(false, .release);
        const mine: u64 = status.getAvailableMemBytes() >> 20;
        const wmem: u32 = @intCast(@min(@max(mine, 1024), std.math.maxInt(u32)));
        for (1..4) |r| cluster().free_mib[r].store(wmem, .release);
        defer for (1..4) |r| cluster().free_mib[r].store(0, .release);
        const s4 = hostShare(mdir, &q, 4800);
        try std.testing.expect(s4 > 0 and s4 < 2400);
        // Zeroing rank 3 alone while ranks 1 and 2 remain populated falls back to billing whole.
        cluster().free_mib[3].store(0, .release);
        try std.testing.expectEqual(@as(u64, 4800), hostShare(mdir, &q, 4800));
    }
}

test "dist N-rank: chooseSplits partitions layers contiguously with non-empty spans, headOnly on rank 0, and memory weighting" {
    var buf: [max_ranks]LayerSpan = undefined;
    const Case = struct { layers: u32, interval: u32, avail: []const u64 };
    for ([_]Case{
        .{ .layers = 48, .interval = 4, .avail = &.{ 200, 100 } },
        .{ .layers = 48, .interval = 4, .avail = &.{ 300, 200, 100 } },
        .{ .layers = 48, .interval = 4, .avail = &.{ 256_000, 128_000, 128_000, 64_000 } },
        .{ .layers = 50, .interval = 4, .avail = &.{ 100, 100, 100, 100 } },
        .{ .layers = 64, .interval = 0, .avail = &.{ 512, 512, 256, 256, 128, 128, 64, 64 } },
        .{ .layers = 16, .interval = 2, .avail = &.{ 1000, 1, 1, 1, 1, 1, 1, 1 } },
    }) |tc| {
        const spans = try chooseSplits(tc.layers, tc.interval, tc.avail, null, &buf);
        try std.testing.expectEqual(tc.avail.len, spans.len);
        try std.testing.expectEqual(@as(u32, 0), spans[0].start);
        try std.testing.expectEqual(tc.layers, spans[spans.len - 1].end);
        var covered: u32 = 0;
        var kbuf: [128]u8 = undefined;
        for (spans, 0..) |sp, r| {
            try std.testing.expectEqual(tc.layers, sp.total);
            try std.testing.expect(sp.len() > 0);
            try std.testing.expectEqual(covered, sp.start);
            if (r > 0 and tc.interval > 0) try std.testing.expectEqual(@as(u32, 0), sp.start % tc.interval);
            try std.testing.expectEqual(r == 0, sp.first());
            for ([_][]const u8{ "mtp.layers.0.mlp.gate.weight", "model.visual.blocks.0.attn.qkv.weight", "audio.encoder.0.weight" }) |hk| {
                try std.testing.expect(headOnly(hk));
                try std.testing.expectEqual(r == 0, sp.remap(hk, &kbuf) != null);
            }
            covered = sp.end;
        }
        try std.testing.expectEqual(tc.layers, covered);
        for (0..tc.layers) |li| {
            var name_buf: [64]u8 = undefined;
            const key = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.gate.weight", .{li});
            var owners: u32 = 0;
            for (spans) |sp| {
                if (sp.remap(key, &kbuf)) |mapped| {
                    owners += 1;
                    var want_buf: [64]u8 = undefined;
                    const want = try std.fmt.bufPrint(&want_buf, "model.layers.{d}.mlp.gate.weight", .{@as(u32, @intCast(li)) - sp.start});
                    try std.testing.expectEqualStrings(want, mapped);
                }
            }
            try std.testing.expectEqual(@as(u32, 1), owners);
        }
    }

    const w4 = try chooseSplits(48, 4, &.{ 256_000, 128_000, 128_000, 64_000 }, null, &buf);
    try std.testing.expectEqual(@as(u32, 20), w4[0].len());
    try std.testing.expectEqual(@as(u32, 12), w4[1].len());
    try std.testing.expectEqual(@as(u32, 12), w4[2].len());
    try std.testing.expectEqual(@as(u32, 4), w4[3].len());

    const pinned = try chooseSplits(48, 4, &.{ 100, 200, 100, 100 }, 16, &buf);
    try std.testing.expectEqual(@as(u32, 16), pinned[0].end);
    try std.testing.expectEqual(@as(u32, 16), pinned[1].len());
    try std.testing.expectEqual(@as(u32, 8), pinned[2].len());
    try std.testing.expectEqual(@as(u32, 8), pinned[3].len());

    try std.testing.expectError(error.InvalidArgs, chooseSplits(48, 4, &.{100}, null, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseSplits(48, 4, &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 }, null, &buf));
    try std.testing.expectError(error.DistSplitOffInterval, chooseSplits(0, 0, &.{ 100, 100 }, null, &buf));
    try std.testing.expectError(error.DistSplitOffInterval, chooseSplits(3, 0, &.{ 100, 100, 100, 100 }, null, &buf));
    try std.testing.expectError(error.DistSplitOffInterval, chooseSplits(8, 4, &.{ 100, 100, 100, 100 }, null, &buf));
    try std.testing.expectError(error.DistSplitOffInterval, chooseSplits(48, 4, &.{ 100, 100, 100, 100 }, 10, &buf));
    try std.testing.expectError(error.DistSplitOffInterval, chooseSplits(48, 4, &.{ 100, 100, 100, 100 }, 40, &buf));
}

test "dist-probe sets MLX_METAL_FAST_SYNCH=1 unless the user set it" {
    const ov = env.override(.MLX_METAL_FAST_SYNCH, null);
    defer ov.restore();
    // Refused flags end the probe before it opens the link.
    const bad: []const []const u8 = &.{ "--chain", "--ring", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "rdma_en1" };
    try std.testing.expectError(error.InvalidArgs, cmdProbe(std.testing.io, bad));
    try std.testing.expectEqualStrings("1", env.span(.MLX_METAL_FAST_SYNCH) orelse "unset");
    env.set(.MLX_METAL_FAST_SYNCH, "0");
    try std.testing.expectError(error.InvalidArgs, cmdProbe(std.testing.io, bad));
    try std.testing.expectEqualStrings("0", env.span(.MLX_METAL_FAST_SYNCH) orelse "unset");
}

test "dist N-rank: dist-probe ring CLI parsing and plan generation for N = 2..8" {
    const std_pair = try parseProbeArgs(&.{ "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "rdma_en1" });
    try std.testing.expectEqual(ProbeMode.standard, std_pair.mode);
    try std.testing.expectEqual(@as(u32, 2), std_pair.cfg.size);
    try std.testing.expectEqual(@as(u32, 1), std_pair.next);
    try std.testing.expectEqual(@as(usize, 0), std_pair.steps.len);

    const pair_soak = try parseProbeArgs(&.{ "--rank", "1", "--coordinator", "10.0.0.1:5", "--device", "rdma_en1", "--soak", "500" });
    try std.testing.expectEqual(ProbeMode.pair_soak, pair_soak.mode);
    try std.testing.expectEqual(@as(u64, 500), pair_soak.soak_iters);
    try std.testing.expectEqual(@as(u32, 0), pair_soak.next);

    for ([_]u32{ 2, 3, 4, 8 }) |size| {
        var sbuf: [8]u8 = undefined;
        const size_s = try std.fmt.bufPrint(&sbuf, "{d}", .{size});
        for (0..size) |r_us| {
            const r: u32 = @intCast(r_us);
            var rbuf: [8]u8 = undefined;
            const rank_s = try std.fmt.bufPrint(&rbuf, "{d}", .{r});
            const p = try parseProbeArgs(&.{ "--ring", "--rank", rank_s, "--size", size_s, "--coordinator", "10.0.0.1:5", "--device", "d" });
            try std.testing.expectEqual(ProbeMode.ring, p.mode);
            try std.testing.expectEqual(ringNext(r, size), p.next);
            try std.testing.expect(p.steps.len >= 4);
            try std.testing.expectEqual(@as(c_int, 1), p.steps[0].rows);
            try std.testing.expect(p.steps[p.steps.len - 1].rows >= 2048);
            var prev_bytes: u64 = 0;
            for (p.steps) |st| {
                const b = st.bytes();
                try std.testing.expect(b > prev_bytes);
                try std.testing.expect(st.iters > 0);
                prev_bytes = b;
            }
        }
    }

    const rs_iters = try parseProbeArgs(&.{ "--ring", "--soak", "2000", "--rank", "2", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "d" });
    try std.testing.expectEqual(ProbeMode.ring_soak, rs_iters.mode);
    try std.testing.expectEqual(@as(u64, 2000), rs_iters.soak_iters);
    try std.testing.expectEqual(@as(u64, 0), rs_iters.soak_secs);
    try std.testing.expectEqual(@as(u32, 3), rs_iters.next);

    const rs_secs = try parseProbeArgs(&.{ "--ring", "--soak-secs", "300", "--rank", "7", "--size", "8", "--coordinator", "10.0.0.1:5", "--device", "d" });
    try std.testing.expectEqual(ProbeMode.ring_soak, rs_secs.mode);
    try std.testing.expectEqual(@as(u64, 0), rs_secs.soak_iters);
    try std.testing.expectEqual(@as(u64, 300), rs_secs.soak_secs);
    try std.testing.expectEqual(@as(u32, 0), rs_secs.next);

    const auto_ring = try parseProbeArgs(&.{ "--soak", "100", "--rank", "0", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "d" });
    try std.testing.expectEqual(ProbeMode.ring_soak, auto_ring.mode);
    const ch = try parseProbeArgs(&.{ "--chain", "--rank", "0", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "d" });
    try std.testing.expectEqual(ProbeMode.chain, ch.mode);

    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--chain", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--chain", "--soak", "10", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--chain", "--soak-secs", "60", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--soak", "0", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--soak-secs", "0", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--rank", "0", "--coordinator", "10.0.0.1:5", "--device", "d", "--soak-secs" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--rank", "0", "--size", "9", "--coordinator", "10.0.0.1:5", "--device", "d" }));
    try std.testing.expectError(error.InvalidArgs, parseProbeArgs(&.{ "--ring", "--rank", "4", "--size", "4", "--coordinator", "10.0.0.1:5", "--device", "d" }));
}

test "dist N-rank: ModelTable.dist plugin supports pipeline across 2, 4, 8 Macs with memory-proportional splits" {
    const Fake = struct {
        fn planFn(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn serveFn(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
    };
    var hooks: abi.DistHooks = .{ .plan = &Fake.planFn, .serve = &Fake.serveFn };
    const cache: abi.CacheHooks = .{};
    const weights: abi.WeightHooks = .{};
    var table: abi.ModelTable = .{
        .name = .of("toy_dist_pipe"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache,
        .dist = &hooks,
        .weights = &weights,
    };
    var binding: plugin_config.Binding = .{ .table = &table };
    var cfg: model_mod.ModelConfig = .{
        .model_type = "toy_dist",
        .num_hidden_layers = 64,
        .full_attention_interval = 0,
        .hidden_size = 8192,
        .plugin = &binding,
    };

    try std.testing.expect(pluginHasDist(&cfg));
    try std.testing.expect(supportsPipeline(&cfg));

    // Fits N = 2, 4, 8 Macs; refuses out-of-range N and layers < N.
    for ([_]u32{ 2, 4, 8 }) |size| try groupFits(.pipeline, &cfg, size);
    try std.testing.expectError(error.InvalidArgs, groupFits(.pipeline, &cfg, 1));
    try std.testing.expectError(error.InvalidArgs, groupFits(.pipeline, &cfg, max_ranks + 1));
    var tiny = cfg;
    tiny.num_hidden_layers = 3;
    try groupFits(.pipeline, &tiny, 2);
    try std.testing.expectError(error.DistSplitOffInterval, groupFits(.pipeline, &tiny, 4));
    tiny.num_hidden_layers = 7;
    try std.testing.expectError(error.DistSplitOffInterval, groupFits(.pipeline, &tiny, 8));

    // Equal and heterogeneous memory-proportional splits across N = 2, 4, 8 Macs.
    const gib: u64 = 1 << 30;
    const whole: u64 = 584 * gib;
    const g2: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 2 };
    const g4: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 4 };
    const g8: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 8 };
    try std.testing.expectEqual(@as(u64, 292 * gib), shareForRanks(g2, &cfg, whole, &.{ 256_000, 256_000 }));
    try std.testing.expectEqual(@as(u64, 146 * gib), shareForRanks(g4, &cfg, whole, &.{ 256_000, 256_000, 256_000, 256_000 }));
    try std.testing.expectEqual(@as(u64, 73 * gib), shareForRanks(g8, &cfg, whole, &.{ 256_000, 256_000, 256_000, 256_000, 256_000, 256_000, 256_000, 256_000 }));

    var buf: [max_ranks]LayerSpan = undefined;
    const het_avail = [_]u64{ 512_000, 256_000, 256_000, 128_000 };
    const het_spans = try chooseSplits(64, 0, &het_avail, null, &buf);
    try std.testing.expectEqual(@as(usize, 4), het_spans.len);
    try std.testing.expectEqual(@as(u32, 0), het_spans[0].start);
    try std.testing.expectEqual(@as(u32, 64), het_spans[3].end);
    try std.testing.expect(het_spans[0].len() > het_spans[1].len() and het_spans[1].len() > het_spans[3].len());
    try std.testing.expectEqual(@as(u64, @intCast(@as(u128, whole) * het_spans[0].len() / 64)), shareForRanks(g4, &cfg, whole, &het_avail));

    // Tensor mode is not enabled by DistHooks alone; zero free MiB falls back to billing whole.
    const gt: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .tensor, .model = "/m/Dist64", .split = null, .size = 2 };
    try std.testing.expectEqual(whole, shareForRanks(gt, &cfg, whole, &.{ 256_000, 256_000 }));
    try std.testing.expectEqual(whole, shareForRanks(g4, &cfg, whole, &.{ 256_000, 256_000, 0, 256_000 }));

    // Removing dist or truncating table/hook sizes disables pipeline cleanly.
    hooks.size = @sizeOf(u32);
    try std.testing.expect(!pluginHasDist(&cfg) and !supportsPipeline(&cfg));
    try std.testing.expectError(error.DistArchUnsupported, groupFits(.pipeline, &cfg, 4));
    hooks.size = @sizeOf(abi.DistHooks);
    table.size = @offsetOf(abi.ModelTable, "dist");
    try std.testing.expect(!pluginHasDist(&cfg) and !supportsPipeline(&cfg));
    table.size = @sizeOf(abi.ModelTable);
    table.dist = null;
    try std.testing.expect(!pluginHasDist(&cfg) and !supportsPipeline(&cfg));
    try std.testing.expectEqual(whole, shareForRanks(g4, &cfg, whole, &.{ 256_000, 256_000, 256_000, 256_000 }));
}

test "dist v7: TP-only llama plugin accepts --dist tensor and rejects --dist pipeline with DistArchUnsupported" {
    const llama = @import("../../../plugins/llama/plugin.zig");
    var parsed: abi.Parsed = .{};
    const cfg_json =
        \\{"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,
        \\ "num_key_value_heads":8,"head_dim":128,"vocab_size":32000,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2}
    ;
    const fixture = @import("../../../sdk/testing/fixture.zig");
    var mem: fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    try std.testing.expect(llama.table.parse(&dir, .of(cfg_json), .of(""), null, false, &parsed).isOk());
    defer llama.table.free_parsed(&parsed);

    var binding: plugin_config.Binding = .{ .table = &llama.table, .parsed = parsed };
    const cfg: model_mod.ModelConfig = .{
        .model_type = "llama",
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_hidden_layers = 32,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .plugin = &binding,
    };
    try groupFits(.tensor, &cfg, 2);
    try groupFits(.tensor, &cfg, 4);
    try std.testing.expectError(error.DistArchUnsupported, groupFits(.pipeline, &cfg, 2));
    try std.testing.expectError(error.DistArchUnsupported, groupFits(.pipeline, &cfg, 4));
    try std.testing.expect(!supportsPipelineFor(&cfg, 2));
    try std.testing.expect(pluginSupportsTensor(&cfg, 4));
    try std.testing.expectEqual(@as(u32, 4), kvHeadDivFor(&cfg, 4));
}

test "dist v7: full-content SHA-256 identity detects mid-file diff, refuses unavailable files, and enforces NAX/arch parity" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const size_bytes: usize = 2 * 1024 * 1024;
    const data_a = try std.testing.allocator.alloc(u8, size_bytes);
    defer std.testing.allocator.free(data_a);
    @memset(data_a, 0x5A);
    const data_b = try std.testing.allocator.dupe(u8, data_a);
    defer std.testing.allocator.free(data_b);
    // Flip a single byte in the middle (outside any 6 x 64 KiB head/mid/tail sampling window).
    data_b[912_345] ^= 0x01;

    try tmp.dir.writeFile(io, .{ .sub_path = "exe", .data = data_a });
    try tmp.dir.writeFile(io, .{ .sub_path = "libmlx_a.dylib", .data = data_a });
    try tmp.dir.writeFile(io, .{ .sub_path = "libmlx_b.dylib", .data = data_b });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx.metallib", .data = "metallib-v7" });
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.bin", .data = "" });

    const exe_p = try std.fmt.allocPrint(std.testing.allocator, "{s}/exe", .{root});
    defer std.testing.allocator.free(exe_p);
    const lib_a = try std.fmt.allocPrint(std.testing.allocator, "{s}/libmlx_a.dylib", .{root});
    defer std.testing.allocator.free(lib_a);
    const lib_b = try std.fmt.allocPrint(std.testing.allocator, "{s}/libmlx_b.dylib", .{root});
    defer std.testing.allocator.free(lib_b);
    const met_p = try std.fmt.allocPrint(std.testing.allocator, "{s}/mlx.metallib", .{root});
    defer std.testing.allocator.free(met_p);
    const empty_p = try std.fmt.allocPrint(std.testing.allocator, "{s}/empty.bin", .{root});
    defer std.testing.allocator.free(empty_p);
    const missing_p = try std.fmt.allocPrint(std.testing.allocator, "{s}/does-not-exist", .{root});
    defer std.testing.allocator.free(missing_p);

    // Unavailable or empty artifact fails closed with DistIdentityUnavailable.
    try std.testing.expectError(error.DistIdentityUnavailable, computeCompatDigestFromPaths(missing_p, lib_a, met_p));
    try std.testing.expectError(error.DistIdentityUnavailable, computeCompatDigestFromPaths(exe_p, missing_p, met_p));
    try std.testing.expectError(error.DistIdentityUnavailable, computeCompatDigestFromPaths(exe_p, lib_a, empty_p));

    // Equal-size artifacts differing by 1 byte produce distinct full-content SHA-256 digests.
    const d_a = try computeCompatDigestFromPaths(exe_p, lib_a, met_p);
    const d_b = try computeCompatDigestFromPaths(exe_p, lib_b, met_p);
    try std.testing.expect(d_a != d_b);

    const id_a: CompatIdentity = .{ .digest = d_a, .arch_flags = encodeArchFlags(true, 5) };
    const id_b: CompatIdentity = .{ .digest = d_b, .arch_flags = encodeArchFlags(true, 5) };
    const id_no_nax: CompatIdentity = .{ .digest = d_a, .arch_flags = encodeArchFlags(false, 4) };

    const h_a: Hello = .{ .avail_mib = 100, .total_mib = 200, .name_len = 4, .compat_digest = id_a.digest, .arch_flags = id_a.arch_flags };
    const parsed_a = try Hello.parse(h_a.msg());
    try parsed_a.validateCompat(id_a);
    try std.testing.expectError(error.DistBuildMismatch, parsed_a.validateCompat(id_b));
    try std.testing.expectError(error.DistChipMismatch, parsed_a.validateCompat(id_no_nax));

    // v6 Hello fails Hello.parse immediately with DistProtocolMismatch.
    var v6_msg = h_a.msg();
    v6_msg[1] = 6;
    try std.testing.expectError(error.DistProtocolMismatch, Hello.parse(v6_msg));
}

test "dist v7: mixed-version Hello v6<->v7 handshake completes boundedly with zero hang and disarms watchdog on OP_HELLO_ACK" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;

    // Blocking rendezvous channel with bell-EOF abort, modeling synchronous JACCL send/recv + TCP bell.
    const Chan = struct {
        mu: std.atomic.Mutex = .unlocked,
        closed: std.atomic.Value(bool) = .init(false),
        has_msg: bool = false,
        msg: Msg = undefined,
        has_bytes: bool = false,
        bytes_len: usize = 0,
        bytes_buf: [64]u8 = undefined,
        op_stops: std.atomic.Value(u32) = .init(0),

        fn close(self: *@This()) void {
            self.closed.store(true, .release);
        }
        fn sendMsg(self: *@This(), m: Msg) !void {
            if (m[0] == OP_STOP) _ = self.op_stops.fetchAdd(1, .release);
            while (true) {
                if (self.closed.load(.acquire)) return error.DistPeerGone;
                while (!self.mu.tryLock()) std.Thread.yield() catch {};
                const ok = !self.has_msg;
                if (ok) {
                    self.msg = m;
                    self.has_msg = true;
                }
                self.mu.unlock();
                if (ok) return;
                std.Thread.yield() catch {};
            }
        }
        fn recvMsg(self: *@This()) !Msg {
            while (true) {
                if (self.closed.load(.acquire)) return error.DistPeerGone;
                while (!self.mu.tryLock()) std.Thread.yield() catch {};
                const ok = self.has_msg;
                const m = self.msg;
                if (ok) self.has_msg = false;
                self.mu.unlock();
                if (ok) return m;
                std.Thread.yield() catch {};
            }
        }
        /// Synchronous rendezvous sendBytes: blocks until peer drains or channel closes (like JACCL sendBytes).
        fn sendBytesSync(self: *@This(), data: []const u8) !void {
            while (!self.mu.tryLock()) std.Thread.yield() catch {};
            @memcpy(self.bytes_buf[0..data.len], data);
            self.bytes_len = data.len;
            self.has_bytes = true;
            self.mu.unlock();
            while (true) {
                if (self.closed.load(.acquire)) return error.DistPeerGone;
                while (!self.mu.tryLock()) std.Thread.yield() catch {};
                const drained = !self.has_bytes;
                self.mu.unlock();
                if (drained) return;
                std.Thread.yield() catch {};
            }
        }
        fn recvBytes(self: *@This(), out: []u8) !void {
            while (true) {
                if (self.closed.load(.acquire)) return error.DistPeerGone;
                while (!self.mu.tryLock()) std.Thread.yield() catch {};
                const ok = self.has_bytes and self.bytes_len == out.len;
                if (ok) {
                    @memcpy(out, self.bytes_buf[0..out.len]);
                    self.has_bytes = false;
                }
                self.mu.unlock();
                if (ok) return;
                std.Thread.yield() catch {};
            }
        }
    };

    const MockCluster = struct {
        host_link: Link,
        worker_bells: [max_ranks]Bell = @splat(.{}),
        h2w: [max_ranks]Chan = @splat(.{}),
        w2h: [max_ranks]Chan = @splat(.{}),

        fn init(n: u32) !@This() {
            var self: @This() = .{ .host_link = .{ .group = undefined, .rank = 0, .size = n } };
            for (1..n) |r| {
                var fds: [2]std.c.fd_t = undefined;
                if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketPairFailed;
                self.host_link.bells[r] = .{ .fd = fds[0] };
                self.worker_bells[r] = .{ .fd = fds[1] };
            }
            return self;
        }
        fn deinit(self: *@This()) void {
            for (1..self.host_link.size) |r| {
                self.h2w[r].close();
                self.w2h[r].close();
                if (self.host_link.bells[r].open()) {
                    _ = std.c.close(self.host_link.bells[r].fd);
                    self.host_link.bells[r] = .{};
                }
                if (self.worker_bells[r].open()) {
                    _ = std.c.close(self.worker_bells[r].fd);
                    self.worker_bells[r] = .{};
                }
            }
        }
        fn closeAllWorkerBells(self: *@This()) void {
            // Exercise production abortHandshakeBells directly (publication order + closing all worker bells).
            abortHandshakeBells(&self.host_link);
        }
    };

    const HostTr = struct {
        mc: *MockCluster,
        fn size(self: *@This()) u32 {
            return self.mc.host_link.size;
        }
        fn ring(self: *@This(), rank: u32) !void {
            try self.mc.host_link.bells[rank].ring();
        }
        fn recvMsgFrom(self: *@This(), rank: u32) !Msg {
            return self.mc.w2h[rank].recvMsg();
        }
        fn recvBytesFrom(self: *@This(), out: []u8, rank: u32) !void {
            return self.mc.w2h[rank].recvBytes(out);
        }
        fn sendMsgTo(self: *@This(), m: Msg, rank: u32) !void {
            return self.mc.h2w[rank].sendMsg(m);
        }
        fn closeAllWorkerBells(self: *@This()) void {
            self.mc.closeAllWorkerBells();
        }
    };

    const WorkerTr = struct {
        mc: *MockCluster,
        rank: u32,
        fn waitBell(self: *@This()) !u8 {
            return self.mc.worker_bells[self.rank].wait();
        }
        fn sendMsgTo(self: *@This(), m: Msg, _: u32) !void {
            return self.mc.w2h[self.rank].sendMsg(m);
        }
        fn sendBytesTo(self: *@This(), data: []const u8, _: u32) !void {
            return self.mc.w2h[self.rank].sendBytesSync(data);
        }
        fn recvMsgFrom(self: *@This(), _: u32) !Msg {
            return self.mc.h2w[self.rank].recvMsg();
        }
    };

    const host_id: CompatIdentity = .{ .digest = 0x1122334455667788, .arch_flags = encodeArchFlags(true, 5) };

    // Case A: v7 host vs v6 worker (nonempty hostname "studio-w1") + pending unrung rank 2.
    // Both workers verify stopping=true & joined=false at the instant bell EOF arrives from abortHandshakeBells.
    {
        var mc = try MockCluster.init(3);
        defer mc.deinit();
        cluster().stopping.store(false, .release);
        cluster().joined.store(true, .release);
        defer {
            cluster().stopping.store(false, .release);
            cluster().joined.store(false, .release);
        }

        var r1_done = std.atomic.Value(bool).init(false);
        var r1_saw_stopping = std.atomic.Value(bool).init(false);
        const w1 = try std.Thread.spawn(.{}, struct {
            fn run(m: *MockCluster, done: *std.atomic.Value(bool), saw: *std.atomic.Value(bool)) void {
                defer done.store(true, .release);
                _ = m.worker_bells[1].wait() catch return;
                // Watch host bell (mirroring watchHost): EOF from abortHandshakeBells cancels sendBytes.
                const watcher = std.Thread.spawn(.{}, struct {
                    fn w(mm: *MockCluster, s_flag: *std.atomic.Value(bool)) void {
                        _ = mm.worker_bells[1].wait() catch {};
                        s_flag.store(cluster().stopping.load(.acquire) and !cluster().joined.load(.acquire), .release);
                        mm.w2h[1].close();
                        mm.h2w[1].close();
                    }
                }.w, .{ m, saw }) catch return;
                defer watcher.join();
                m.w2h[1].sendMsg(.{ MAGIC, 6, 100, 200, 9, 0, 0, 0 }) catch return;
                m.w2h[1].sendBytesSync("studio-w1") catch return;
            }
        }.run, .{ &mc, &r1_done, &r1_saw_stopping });

        var r2_done = std.atomic.Value(bool).init(false);
        var r2_saw_stopping = std.atomic.Value(bool).init(false);
        const w2 = try std.Thread.spawn(.{}, struct {
            fn run(m: *MockCluster, done: *std.atomic.Value(bool), saw: *std.atomic.Value(bool)) void {
                defer done.store(true, .release);
                _ = m.worker_bells[2].wait() catch {};
                saw.store(cluster().stopping.load(.acquire) and !cluster().joined.load(.acquire), .release);
            }
        }.run, .{ &mc, &r2_done, &r2_saw_stopping });

        var htr: HostTr = .{ .mc = &mc };
        var remotes: [max_ranks]Remote = @splat(.{});
        try std.testing.expectError(error.DistProtocolMismatch, runHostHandshake(&htr, host_id, &remotes));

        w1.join();
        w2.join();
        try std.testing.expect(r1_done.load(.acquire) and r2_done.load(.acquire));
        try std.testing.expect(r1_saw_stopping.load(.acquire) and r2_saw_stopping.load(.acquire));
        // Bells remain open for single-owner close in deinit (shutdownBell signaled EOF without FD recycling).
        try std.testing.expect(mc.host_link.bells[1].open() and mc.host_link.bells[2].open());
        try std.testing.expectEqual(@as(u32, 0), mc.h2w[1].op_stops.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), mc.h2w[2].op_stops.load(.acquire));
    }

    // Case B: v7 worker vs unchanged v6 host (nonempty hostname "studio-w1", host never drains name or closes bell).
    {
        var mc = try MockCluster.init(2);
        defer mc.deinit();

        const v6_host = try std.Thread.spawn(.{}, struct {
            fn run(m: *MockCluster) void {
                m.host_link.bells[1].ring() catch return;
                const msg = m.w2h[1].recvMsg() catch return;
                _ = msg;
            }
        }.run, .{&mc});

        const TimeoutCtx = struct {
            mc: *MockCluster,
            fired: std.atomic.Value(bool) = .init(false),
            fn fire(p: ?*anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(p.?));
                self.fired.store(true, .release);
                self.mc.w2h[1].close();
                self.mc.h2w[1].close();
                if (self.mc.worker_bells[1].open()) {
                    _ = std.c.close(self.mc.worker_bells[1].fd);
                    self.mc.worker_bells[1] = .{};
                }
            }
        };
        var tctx: TimeoutCtx = .{ .mc = &mc };
        var wtr: WorkerTr = .{ .mc = &mc, .rank = 1 };
        const hello: Hello = .{ .avail_mib = 100, .total_mib = 200, .name_len = 9, .compat_digest = host_id.digest, .arch_flags = host_id.arch_flags };
        try std.testing.expectError(error.DistProtocolMismatch, runWorkerHandshake(&wtr, hello, "studio-w1", 120, &TimeoutCtx.fire, &tctx));
        v6_host.join();
        try std.testing.expect(tctx.fired.load(.acquire));
    }

    // Case C: matching v7 pair disarms watchdog immediately on OP_HELLO_ACK so a delayed plan past timeout_ms stays alive!
    {
        var mc = try MockCluster.init(2);
        defer mc.deinit();

        const TimeoutGuard = struct {
            fired: std.atomic.Value(bool) = .init(false),
            fn fire(p: ?*anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(p.?));
                self.fired.store(true, .release);
            }
        };
        var guard: TimeoutGuard = .{};
        var w_err: ?anyerror = null;
        const worker = try std.Thread.spawn(.{}, struct {
            fn run(m: *MockCluster, g: *TimeoutGuard, ep: *?anyerror, id: CompatIdentity) void {
                var wtr: WorkerTr = .{ .mc = m, .rank = 1 };
                const h: Hello = .{ .avail_mib = 100, .total_mib = 200, .name_len = 9, .compat_digest = id.digest, .arch_flags = id.arch_flags };
                runWorkerHandshake(&wtr, h, "studio-w1", 80, &TimeoutGuard.fire, g) catch |e| {
                    ep.* = e;
                    return;
                };
                // Simulate waiting past timeout_ms for a slow groupFits / delayed model plan.
                crt.sleepMs(160);
            }
        }.run, .{ &mc, &guard, &w_err, host_id });

        var htr: HostTr = .{ .mc = &mc };
        var remotes: [max_ranks]Remote = @splat(.{});
        try runHostHandshake(&htr, host_id, &remotes);
        try std.testing.expectEqualStrings("studio-w1", remotes[1].name());
        worker.join();
        try std.testing.expect(w_err == null);
        try std.testing.expect(!guard.fired.load(.acquire));
        try std.testing.expect(mc.worker_bells[1].open());
    }

    // Unavailable local identity fails closed on both host and worker before touching the wire.
    {
        var mc = try MockCluster.init(2);
        defer mc.deinit();
        var htr: HostTr = .{ .mc = &mc };
        var remotes: [max_ranks]Remote = @splat(.{});
        try std.testing.expectError(error.DistIdentityUnavailable, runHostHandshake(&htr, error.DistIdentityUnavailable, &remotes));

        var wtr: WorkerTr = .{ .mc = &mc, .rank = 1 };
        const noop = struct {
            fn f(_: ?*anyopaque) void {}
        }.f;
        try std.testing.expectError(error.DistIdentityUnavailable, runWorkerHandshake(&wtr, error.DistIdentityUnavailable, "w1", 80, &noop, null));
    }
}

test "dist v7: TP4 validatePluginTpFrame rejection aborts group cleanly with zero mutation and disposes accepting ranks" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const bounds: PluginTpBounds = .{ .vocab_size = 1000, .max_context = 4096, .batches_decode = true };

    // Direct negative frame-bound checks.
    {
        var t = WorkerSlotTable.init(std.testing.allocator, 2, .dense, false, 0);
        defer t.deinit();
        try std.testing.expectError(error.DistUnsupportedFeature, validatePluginTpFrame(&t, bounds, .{
            .mode = .decode, .slots = 1, .rows = 1, .flags = 1 << 2, .slot_ids = &.{1}, .positions = &.{0}, .tokens = &.{5},
        }));
        try std.testing.expectError(error.DistBadMessage, validatePluginTpFrame(&t, bounds, .{
            .mode = .decode, .slots = 0, .rows = 1, .slot_ids = &.{}, .positions = &.{}, .tokens = &.{},
        }));
        try std.testing.expectError(error.DistBadMessage, validatePluginTpFrame(&t, bounds, .{
            .mode = .prefill, .slots = 1, .rows = MAX_TP_ROWS + 1, .slot_ids = &.{1}, .positions = &.{0}, .tokens = &.{5},
        }));
        try std.testing.expectError(error.DistBadMessage, validatePluginTpFrame(&t, bounds, .{
            .mode = .decode, .slots = 1, .rows = 1, .slot_ids = &.{1}, .positions = &.{0}, .tokens = &.{1000}, // vocab overflow
        }));
        try std.testing.expectError(error.DistBadMessage, validatePluginTpFrame(&t, bounds, .{
            .mode = .prefill, .slots = 1, .rows = 2, .slot_ids = &.{1}, .positions = &.{4095}, .tokens = &.{ 1, 2 }, // context overflow
        }));
        try std.testing.expectError(error.DistBadMessage, validatePluginTpFrame(&t, bounds, .{
            .mode = .batched_rows, .slots = 2, .rows = 1, .slot_ids = &.{ 7, 7 }, .positions = &.{ 0, 0 }, .tokens = &.{ 1, 2 }, // duplicate slot
        }));
        try std.testing.expectError(error.DistUnsupportedFeature, validatePluginTpFrame(&t, .{ .vocab_size = 1000, .max_context = 4096, .batches_decode = false }, .{
            .mode = .batched_rows, .slots = 2, .rows = 1, .slot_ids = &.{ 1, 2 }, .positions = &.{ 0, 0 }, .tokens = &.{ 1, 2 },
        }));
        try std.testing.expectError(error.DistStaleSlot, validatePluginTpFrame(&t, bounds, .{
            .mode = .decode, .slots = 1, .rows = 1, .slot_ids = &.{7}, .positions = &.{4}, .tokens = &.{5},
        }));
        try std.testing.expectEqual(@as(usize, 0), t.activeCount());
    }

    // TP4 teardown scenario exercising real production `dispatchPluginTpFrame` (worker bell close on
    // rejection) and `onWorkerLostBells` (host detects rank 2 disconnect via `watchBells` and closes
    // remaining peer bells 1 & 3 so accepting ranks unblock from real bell EOF, never a poll timeout).
    const prev_stopping = cluster().stopping.swap(false, .acq_rel);
    const prev_joined = cluster().joined.swap(true, .acq_rel);
    const prev_lost = cluster().lost_rank.swap(0, .acq_rel);
    const prev_gone = worker_gone.swap(false, .acq_rel);
    defer {
        cluster().stopping.store(prev_stopping, .release);
        cluster().joined.store(prev_joined, .release);
        cluster().lost_rank.store(prev_lost, .release);
        worker_gone.store(prev_gone, .release);
    }

    var host_link: Link = .{ .group = undefined, .rank = 0, .size = 4 };
    var worker_links: [4]Link = undefined;
    for (1..4) |r| {
        var fds: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketPairFailed;
        host_link.bells[r] = .{ .fd = fds[0] };
        worker_links[r] = .{ .group = undefined, .rank = @intCast(r), .size = 4 };
        worker_links[r].bells[0] = .{ .fd = fds[1] };
    }
    var lost_out = std.atomic.Value(u32).init(0);
    defer {
        // shutdownBell never closes OS FDs, so single-owner close here never double-closes or leaks.
        for (1..4) |r| {
            if (host_link.bells[r].open()) _ = std.c.close(host_link.bells[r].fd);
            if (worker_links[r].bells[0].open()) _ = std.c.close(worker_links[r].bells[0].fd);
        }
    }

    var tables: [4]WorkerSlotTable = undefined;
    for (1..4) |r| tables[r] = WorkerSlotTable.init(std.testing.allocator, 2, .dense, false, 0);
    // Pre-populate slot 7 at off=4 on accepting ranks 1 and 3 only (rank 2 lacks slot 7 -> stale slot).
    for ([_]usize{ 1, 3 }) |r| {
        const e = try tables[r].prepareSlot(7, 0, s);
        e.off = 4;
    }

    const CollectiveStub = struct {
        bell: *const Bell,
        eof_seen: std.atomic.Value(bool) = .init(false),
        timed_out: std.atomic.Value(bool) = .init(false),
        succeeded: std.atomic.Value(u32) = .init(0),

        fn forward(mp: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const self: *@This() = @ptrCast(@alignCast(mp));
            // Block simulating an in-flight collective until host's onWorkerLostBells closes our peer bell.
            var pfd = [_]std.posix.pollfd{.{ .fd = self.bell.fd, .events = std.posix.POLL.IN, .revents = 0 }};
            const rc = std.posix.poll(&pfd, 1500) catch 0;
            if (rc <= 0) {
                self.timed_out.store(true, .release);
                return abi.Verdict.refuse(.failed, "TestPollTimeout");
            }
            var byte: [1]u8 = undefined;
            if (std.c.read(self.bell.fd, &byte, 1) <= 0) {
                self.eof_seen.store(true, .release);
                return abi.Verdict.refuse(.failed, "DistPeerGone");
            }
            _ = self.succeeded.fetchAdd(1, .release);
            return .ok;
        }
    };
    const stub_cache: abi.CacheHooks = .{};
    const stub_weights: abi.WeightHooks = .{};
    const stub_table: abi.ModelTable = .{
        .name = .of("tp4_teardown_stub"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = &CollectiveStub.forward,
        .cache = &stub_cache,
        .weights = &stub_weights,
    };

    var stubs: [4]CollectiveStub = undefined;
    var bounds_arr: [4]plugin_driver.Bound = undefined;
    for (1..4) |r| {
        stubs[r] = .{ .bell = &worker_links[r].bells[0] };
        bounds_arr[r] = .{ .table = &stub_table, .model = @ptrCast(&stubs[r]) };
    }
    const cfg: model_mod.ModelConfig = .{ .model_type = "llama", .num_hidden_layers = 2, .vocab_size = 1000 };

    // Host runs production `onWorkerLostBells(&host_link)`.
    const host_watcher = try std.Thread.spawn(.{}, struct {
        fn run(hl: *const Link, out_lost: *std.atomic.Value(u32)) void {
            out_lost.store(onWorkerLostBells(hl), .release);
        }
    }.run, .{ &host_link, &lost_out });

    const frame: PluginTpFrame = .{
        .mode = .decode,
        .slots = 1,
        .rows = 1,
        .slot_ids = &.{7},
        .positions = &.{4},
        .tokens = &.{42},
    };
    var rank_errs: [4]?anyerror = @splat(null);
    var rank2_active_before_teardown = std.atomic.Value(usize).init(99);
    const WorkerRunner = struct {
        fn run(
            rank: usize,
            wl: *const Link,
            tbl: *WorkerSlotTable,
            bnd: *const plugin_driver.Bound,
            mc: *const model_mod.ModelConfig,
            pb: PluginTpBounds,
            fr: PluginTpFrame,
            err_p: *?anyerror,
            r2_cnt: *std.atomic.Value(usize),
        ) void {
            defer tbl.deinit();
            const ts = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(ts);
            dispatchPluginTpFrame(wl, tbl, bnd, mc, pb, fr, ts) catch |e| {
                if (rank == 2) r2_cnt.store(tbl.activeCount(), .release);
                err_p.* = e;
                return;
            };
        }
    };
    var th: [4]std.Thread = undefined;
    for (1..4) |r| {
        th[r] = try std.Thread.spawn(.{}, WorkerRunner.run, .{ r, &worker_links[r], &tables[r], &bounds_arr[r], &cfg, bounds, frame, &rank_errs[r], &rank2_active_before_teardown });
    }
    for (1..4) |r| th[r].join();
    // If rank 2 failed to shut down its bell (e.g. regression), shut down host bells after join so host_watcher exits.
    if (lost_out.load(.acquire) == 0) {
        cluster().stopping.store(true, .release);
        for (1..4) |r| shutdownBell(host_link.bells[r]);
    }
    host_watcher.join();

    // Production closeWorkerBellOnAbort (rank 2) + production onWorkerLostBells (host -> ranks 1 & 3).
    try std.testing.expectEqual(@as(u32, 2), lost_out.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), cluster().lost_rank.load(.acquire));
    try std.testing.expect(worker_gone.load(.acquire));
    try std.testing.expect(!cluster().joined.load(.acquire));
    try std.testing.expectEqual(error.DistStaleSlot, rank_errs[2].?);
    try std.testing.expectEqual(@as(usize, 0), rank2_active_before_teardown.load(.acquire));
    try std.testing.expectEqual(error.PluginForwardFailed, rank_errs[1].?);
    try std.testing.expectEqual(error.PluginForwardFailed, rank_errs[3].?);
    try std.testing.expect(stubs[1].eof_seen.load(.acquire) and !stubs[1].timed_out.load(.acquire));
    try std.testing.expect(stubs[3].eof_seen.load(.acquire) and !stubs[3].timed_out.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), stubs[1].succeeded.load(.acquire) + stubs[3].succeeded.load(.acquire));
    for (1..4) |r| try std.testing.expectEqual(@as(usize, 0), tables[r].activeCount());
}

test "dist v7: WorkerSlotTable reordered batched_rows, OP_PLUGIN_TP_FREE cleanup, and hybrid KV+SSM rollback parity" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const parity = @import("../../../sdk/testing/parity.zig");

    var tbl = WorkerSlotTable.init(std.testing.allocator, 1, .dense, true, 1);
    defer tbl.deinit();
    const bounds: PluginTpBounds = .{ .vocab_size = 1000, .max_context = 4096, .batches_decode = true };

    // Create two slots (10 and 20) in order [10, 20], then step reordered batched_rows [20, 10].
    const e10 = try tbl.prepareSlot(10, 0, s);
    e10.off = 3;
    const e20 = try tbl.prepareSlot(20, 0, s);
    e20.off = 5;
    try validatePluginTpFrame(&tbl, bounds, .{
        .mode = .batched_rows,
        .slots = 2,
        .rows = 1,
        .slot_ids = &.{ 20, 10 },
        .positions = &.{ 5, 3 },
        .tokens = &.{ 11, 22 },
    });
    const r20 = try tbl.prepareSlot(20, 5, s);
    const r10 = try tbl.prepareSlot(10, 3, s);
    r20.off += 1;
    r10.off += 1;
    try std.testing.expectEqual(@as(usize, 6), tbl.find(20).?.off);
    try std.testing.expectEqual(@as(usize, 4), tbl.find(10).?.off);
    try std.testing.expectEqual(@as(usize, 2), tbl.activeCount());

    // Hybrid KV + SSM rollback parity: populate slot 10 with KV (len=7) and a 4-step verify SSM capture
    // (anchor=3, verify_len=4, accepted=1 -> target_pos=5), then compare WorkerSlotTable.rollbackSlot
    // against standalone TP1 ssmRollbackFromCapture(accepted=1, verify_len=4).
    const k_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7 };
    const kv_k = mlx.mlx_array_new_data(&k_vals, &[_]c_int{ 1, 1, 7, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(kv_k);
    const kv_v = mlx.mlx_array_new_data(&k_vals, &[_]c_int{ 1, 1, 7, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(kv_v);
    _ = try r10.cache.update(0, kv_k, kv_v, s, 64);
    r10.off = 7;

    const conv_in_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 10, 11, 20, 21, 30, 31, 40, 41 }; // [1, 3+4, 2]
    const state_seq_vals = [_]f32{ 100, 101, 200, 201, 300, 301, 400, 401 }; // [4, 1, 1, 1, 2]
    const mk = struct {
        fn f(vals: []const f32, sh: []const c_int) mlx.mlx_array {
            const a = mlx.mlx_array_new_data(vals.ptr, sh.ptr, @intCast(sh.len), .float32);
            _ = mlx.mlx_array_eval(a);
            return a;
        }
    }.f;

    // Worker slot 10 SSM entry
    const w_se = &r10.ssm_entries.?[0];
    w_se.conv_state = mk(&.{ 99, 99, 99, 99, 99, 99 }, &.{ 1, 3, 2 });
    w_se.ssm_state = mk(&.{ 999, 999 }, &.{ 1, 1, 1, 2 });
    w_se.spec_conv_input = mk(&conv_in_vals, &.{ 1, 7, 2 });
    w_se.spec_state_seq = mk(&state_seq_vals, &.{ 4, 1, 1, 1, 2 });
    w_se.initialized = true;

    // Standalone TP1 reference SSM entry
    var ref_se: SSMCacheEntry = .{
        .conv_state = mk(&.{ 99, 99, 99, 99, 99, 99 }, &.{ 1, 3, 2 }),
        .ssm_state = mk(&.{ 999, 999 }, &.{ 1, 1, 1, 2 }),
        .spec_conv_input = mk(&conv_in_vals, &.{ 1, 7, 2 }),
        .spec_state_seq = mk(&state_seq_vals, &.{ 4, 1, 1, 1, 2 }),
        .initialized = true,
    };
    defer Loaded.freeEntry(&ref_se);

    try tbl.rollbackSlot(10, 5, 1, 4, s);
    try ssmRollbackFromCapture(&ref_se, 1, 4, s);
    ssmFreeSpecCapture(&ref_se);

    try std.testing.expectEqual(@as(usize, 5), tbl.find(10).?.off);
    try std.testing.expectEqual(@as(usize, 5), tbl.find(10).?.cache.entries[0].offset);
    try std.testing.expectEqual(@as(f32, 0), try parity.maxAbsDiffF32(w_se.conv_state, ref_se.conv_state, s));
    try std.testing.expectEqual(@as(f32, 0), try parity.maxAbsDiffF32(w_se.ssm_state, ref_se.ssm_state, s));

    // OP_PLUGIN_TP_FREE releases both slots leaving zero leaked entries.
    try std.testing.expect(tbl.freeSlot(10));
    try std.testing.expect(tbl.freeSlot(20));
    try std.testing.expect(!tbl.freeSlot(10));
    try std.testing.expectEqual(@as(usize, 0), tbl.activeCount());
}

test "dist v7: pair bell is required on both host and worker and effective config mismatch fails Plan.matches" {
    // Missing bell is refused on both rank 0 and rank 1 even for a 2-rank pair.
    const host_no_bell: Link = .{ .group = undefined, .rank = 0, .size = 2 };
    try std.testing.expectError(error.DistNoBell, Link.requireBells(&host_no_bell));
    const worker_no_bell: Link = .{ .group = undefined, .rank = 1, .size = 2 };
    try std.testing.expectError(error.DistNoBell, Link.requireBells(&worker_no_bell));

    if (comptime builtin.os.tag != .windows) {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
        defer {
            _ = std.c.close(fds[0]);
            _ = std.c.close(fds[1]);
        }
        var host_ok: Link = .{ .group = undefined, .rank = 0, .size = 2 };
        host_ok.bells[1] = .{ .fd = fds[0] };
        try Link.requireBells(&host_ok);
        var worker_ok: Link = .{ .group = undefined, .rank = 1, .size = 2 };
        worker_ok.bells[0] = .{ .fd = fds[1] };
        try Link.requireBells(&worker_ok);
    }

    // Effective config digest detects local RoPE or config_overrides mismatches before READY.
    const base_cfg: model_mod.ModelConfig = .{
        .model_type = "llama",
        .num_hidden_layers = 32,
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .rope_theta = 500000.0,
    };
    const pl: Plan = .{
        .mode = .tensor,
        .span = .{ .start = 0, .end = 32, .total = 32 },
        .hidden = 4096,
        .experts = 0,
        .config_hash = effectiveConfigDigest(&base_cfg),
    };
    try std.testing.expect(pl.matches(&base_cfg));

    var diff_rope = base_cfg;
    diff_rope.rope_theta = 10000.0;
    try std.testing.expect(!pl.matches(&diff_rope));

    var diff_override = base_cfg;
    diff_override.config_overrides_applied = "{\"rope_theta\":10000.0}";
    try std.testing.expect(!pl.matches(&diff_override));
}

test "dist v7 security: rollback overflow/OOB leaves KV untouched, placement layout overflow, hashFileFull regular-file/NUL, basename match, and header pre-recv validation" {
    // 1. hashFileFull rejects embedded NULs, directories, and character devices (/dev/zero); exact basename check.
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try std.testing.expectError(error.DistIdentityUnavailable, hashFileFull(&h, "/tmp/a\x00b"));
    if (comptime builtin.os.tag != .windows) {
        try std.testing.expectError(error.DistIdentityUnavailable, hashFileFull(&h, "/dev/zero"));
        try std.testing.expectError(error.DistIdentityUnavailable, hashFileFull(&h, "/tmp"));
    }
    try std.testing.expect(!dylibBasenameMatches("/tmp/evil_libmlx.dylib", "libmlx.dylib"));
    try std.testing.expect(dylibBasenameMatches("/opt/mlx/lib/libmlx.dylib", "libmlx.dylib"));

    // 2. placementForConfig fails closed if plugin layout callback reports n_layout > max_layers (no OOB stack read).
    const BadLayout = struct {
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, _: [*]abi.LayerCache, _: u32) callconv(.c) u32 {
            return tp_mod.max_layers + 17;
        }
        const ch: abi.CacheHooks = .{ .layout = &layout };
        const wh: abi.WeightHooks = .{};
        const tbl: abi.ModelTable = .{
            .name = .of("bad_layout"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &ch,
            .weights = &wh,
        };
    };
    var bad_bind: plugin_config.Binding = .{ .table = &BadLayout.tbl };
    const bad_cfg: model_mod.ModelConfig = .{
        .model_type = "bad_layout",
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_hidden_layers = 160,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .plugin = &bad_bind,
    };
    const bad_pl = placementForConfig(&bad_cfg, 2);
    try std.testing.expect(!bad_pl.canServe());
    try std.testing.expectEqual(@as(u64, 1000), bad_pl.rankBytes(1000, 0));

    // 3. validatePluginTpHeader rejects mismatched mode/slots/rows and zero slot_id BEFORE tok_buf resize / recvNow.
    const b_ok: PluginTpBounds = .{ .vocab_size = 1000, .max_context = 4096, .batches_decode = true };
    const b_no_batch: PluginTpBounds = .{ .vocab_size = 1000, .max_context = 4096, .batches_decode = false };
    try std.testing.expectError(error.DistBadMessage, validatePluginTpHeader(.{ OP_PLUGIN_TP, 1, 32768, @intFromEnum(abi.Mode.decode), 1, 0, 0, 0 }, b_ok));
    try std.testing.expectError(error.DistBadMessage, validatePluginTpHeader(.{ OP_PLUGIN_TP, 32, 1, @intFromEnum(abi.Mode.prefill), 0, 0, 0, 0 }, b_ok));
    try std.testing.expectError(error.DistUnsupportedFeature, validatePluginTpHeader(.{ OP_PLUGIN_TP, 4, 1, @intFromEnum(abi.Mode.batched_rows), 0, 0, 0, 0 }, b_no_batch));
    try std.testing.expectError(error.DistBadMessage, validatePluginTpHeader(.{ OP_PLUGIN_TP, 1, 1, @intFromEnum(abi.Mode.decode), 0, 0, 5, 0 }, b_ok));
    _ = try validatePluginTpHeader(.{ OP_PLUGIN_TP, 1, 1, @intFromEnum(abi.Mode.decode), 7, 0, 5, 0 }, b_ok);

    // 4. OP_PLUGIN_TP_ROLLBACK rejects u32 overflow / OOB capture dims with ZERO KV cache mutation.
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var tbl = WorkerSlotTable.init(std.testing.allocator, 1, .dense, true, 1);
    defer tbl.deinit();
    const e = try tbl.prepareSlot(10, 0, s);
    const kv_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7 };
    const kv_a = mlx.mlx_array_new_data(&kv_vals, &[_]c_int{ 1, 1, 7, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(kv_a);
    _ = try e.cache.update(0, kv_a, kv_a, s, 64);
    e.off = 7;
    const conv_in = mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, &[_]c_int{ 1, 4, 2 }, 3, .float32);
    const seq_in = mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4 }, &[_]c_int{ 2, 1, 1, 1, 2 }, 5, .float32);
    _ = mlx.mlx_array_eval(conv_in);
    _ = mlx.mlx_array_eval(seq_in);
    e.ssm_entries.?[0].spec_conv_input = conv_in;
    e.ssm_entries.?[0].spec_state_seq = seq_in;
    e.ssm_entries.?[0].initialized = true;

    try std.testing.expectError(error.DistBadMessage, tbl.rollbackSlot(10, 5, 0xFFFF_FFFF, 0, s));
    try std.testing.expectError(error.DistBadMessage, tbl.rollbackSlot(10, 5, 0x8000_0000, 0x8000_0001, s));
    try std.testing.expectError(error.DistBadMessage, tbl.rollbackSlot(10, 5, 1, 8, s)); // verify_len > conv_in.shape[1]=4
    try std.testing.expectError(error.DistBadMessage, tbl.rollbackSlot(10, 5, 2, 4, s)); // accepted=2 >= seq_in.shape[0]=2
    // KV cache and slot offset must be completely untouched after all 4 rejected rollbacks!
    try std.testing.expectEqual(@as(usize, 7), tbl.find(10).?.off);
    try std.testing.expectEqual(@as(usize, 7), tbl.find(10).?.cache.entries[0].offset);

    // 5. 132-layer all-linear hybrid must classify layers >= 128 as replicated (not truncated at 128).
    const Linear132 = struct {
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out_l: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const n: u32 = @min(cap, 132);
            for (0..n) |i| out_l[i] = .{ .kind = .linear };
            return 132;
        }
        const ch: abi.CacheHooks = .{ .layout = &layout };
        const wh: abi.WeightHooks = .{};
        const tbl_l: abi.ModelTable = .{
            .name = .of("lin132"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &ch,
            .weights = &wh,
        };
    };
    var lin_bind: plugin_config.Binding = .{ .table = &Linear132.tbl_l };
    const lin_cfg: model_mod.ModelConfig = .{
        .model_type = "lin132",
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_hidden_layers = 132,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .plugin = &lin_bind,
    };
    const lin_pl = placementForConfig(&lin_cfg, 4);
    try std.testing.expect(lin_pl.canServe());
    try std.testing.expect(!lin_pl.layer(127).attn_sharded);
    try std.testing.expect(!lin_pl.layer(128).attn_sharded);
    try std.testing.expect(!lin_pl.layer(131).attn_sharded);
    try std.testing.expectEqual(@as(u32, 1), lin_pl.uniformKvHeadDiv());

    // 6. MAX_TP_SLOTS overflow (32 active + 1 new) returns DistTooManySlots before allocation.
    var full_tbl = WorkerSlotTable.init(std.testing.allocator, 1, .dense, false, 0);
    defer full_tbl.deinit();
    for (0..MAX_TP_SLOTS) |i| _ = try full_tbl.prepareSlot(@intCast(i + 1), 0, s);
    try std.testing.expectEqual(@as(usize, MAX_TP_SLOTS), full_tbl.activeCount());
    try std.testing.expectError(error.DistTooManySlots, validatePluginTpFrame(&full_tbl, b_ok, .{
        .mode = .decode, .slots = 1, .rows = 1, .slot_ids = &.{MAX_TP_SLOTS + 1}, .positions = &.{0}, .tokens = &.{5},
    }));

    // 7. executePluginTpStep forces logits=.none, want_hidden=true, evaluates hidden root, and advances slot.off.
    const StepModel = struct {
        saw_logits_none: bool = false,
        saw_want_hidden: bool = false,
        fn fwd(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const self: *@This() = @ptrCast(@alignCast(mp));
            self.saw_logits_none = (f.logits == .none);
            self.saw_want_hidden = f.want_hidden;
            const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            const a = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, @intCast(f.rows), 2 }, 3, .float32);
            out.hidden = .{ .ctx = a.ctx };
            return .ok;
        }
        const ch: abi.CacheHooks = .{};
        const wh: abi.WeightHooks = .{};
        const tbl_m: abi.ModelTable = .{
            .name = .of("step_stub"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = &fwd,
            .cache = &ch,
            .weights = &wh,
        };
    };
    var sm: StepModel = .{};
    const bound_m: plugin_driver.Bound = .{ .table = &StepModel.tbl_m, .model = @ptrCast(&sm) };
    const step_cfg: model_mod.ModelConfig = .{ .model_type = "llama", .num_hidden_layers = 1, .vocab_size = 1000 };
    var step_tbl = WorkerSlotTable.init(std.testing.allocator, 1, .dense, false, 0);
    defer step_tbl.deinit();
    try executePluginTpStep(&step_tbl, &bound_m, &step_cfg, b_ok, .{
        .mode = .prefill, .slots = 1, .rows = 2, .slot_ids = &.{9}, .positions = &.{0}, .tokens = &.{ 3, 7 },
    }, s);
    try std.testing.expect(sm.saw_logits_none and sm.saw_want_hidden);
    try std.testing.expectEqual(@as(usize, 2), step_tbl.find(9).?.off);
}
