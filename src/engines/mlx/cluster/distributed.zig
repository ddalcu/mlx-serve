//! Multi-Mac inference over MLX's distributed group (JACCL = RDMA over
//! Thunderbolt 5, macOS 26.2+). Rank 0 is the server; every other rank is a
//! worker that executes what rank 0 tells it, in lockstep.
const std = @import("std");
const env = @import("../../../env.zig");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const crt = @import("../../../sdk/util/crt.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const status = @import("../../../host/status.zig");
const Qwen4Trunk = @import("../../../plugins/qwen4_exp/trunk.zig").Trunk;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const KVCache = @import("../kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const ssmFreeSpecCapture = @import("../ssm/entry.zig").ssmFreeSpecCapture;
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
            if (!to_host.open()) log.warn("[dist] no bell connection: this worker waits on the RDMA link, one core busy\n", .{});
        } else if (acceptor) |t| {
            // Every worker dialed its bell before the group formed; a late one gets 10 s.
            _ = rv.waitAll(10_000);
            rv.stop.store(true, .release);
            t.join();
            acceptor = null;
            rv.handOver(&link);
        }
        if (link.rank == 0) {
            var mb: [64]u8 = undefined;
            const missing = missingRanks(bellMask(&link.bells, link.size), link.size, &mb);
            if (missing.len > 0 and link.size > 2) {
                log.err("[dist] no bell connection from rank {s}: is that worker an older mlx-serve?\n", .{missing});
                link.deinit();
                return error.DistNoBell;
            }
            if (missing.len > 0) log.warn("[dist] no bell connection: the worker waits on the RDMA link, one core busy\n", .{});
        }
        log.info("[dist] joined: rank {d} of {d}\n", .{ link.rank, link.size });
        return link;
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
const VERSION: i32 = 6;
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
/// Tensor parallel for a `ModelTable.dist` plugin: one lockstep forward step (rows, pos, mode, logits, tok0/ids).
const OP_PLUGIN_TP: i32 = 17;
/// Pipelined prefill session open (broadcast rank 0 -> 1..N-1 over bell+RDMA): { op, batch, hidden, dtype, off_lo, off_hi, 0, 0 }.
const OP_PIPE_PREFILL: i32 = 18;
/// In-band ring chunk during pipelined prefill (prevRank -> rank -> nextRank, no bell): { op, rows, off_lo, off_hi, flags, 0, 0, 0 }.
const OP_PIPE_CHUNK: i32 = 19;
/// In-band clean end of pipelined prefill (0 -> 1 -> ... -> N-1, acknowledged by OP_PIPE_ACK from N-1 -> 0).
const OP_PIPE_END: i32 = 20;
/// In-band ordered "drop slot" abort marker (0 -> 1 -> ... -> N-1, frees partial KV/SSM state on every rank, acked by N-1 -> 0).
const OP_PIPE_ABORT: i32 = 21;
/// Completion ack sent from rank N-1 -> rank 0 for OP_PIPE_END and OP_PIPE_ABORT: { op, acked_op, 0, ... }.
const OP_PIPE_ACK: i32 = 22;
/// Flag on OP_PIPE_CHUNK: rank N-1 returns this chunk's output hidden tensor to rank 0.
const PIPE_CHUNK_RETURN: i32 = 1;
pub const OP_RELEASE = wire.OP_RELEASE;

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

/// Counts a blocking JACCL send or receive on the inference thread so `watchWorker` unblocks
/// and exits promptly if a 2-Mac pipeline/rows peer dies while rank 0 is blocked in `MeshGroup`.
const LinkWait = struct {
    fn enter() LinkWait {
        _ = cluster().recvs.fetchAdd(1, .acq_rel);
        return .{};
    }
    fn exit(_: LinkWait) void {
        _ = cluster().recvs.fetchSub(1, .acq_rel);
    }
    fn anyActive() bool {
        return cluster().recvs.load(.acquire) > 0;
    }
};

/// Evaluates a blocking JACCL send under `LinkWait` accounting.
fn sendBlocking(link: *const Link, x: mlx.mlx_array, dst: u32) !void {
    const wait = LinkWait.enter();
    defer wait.exit();
    const r = try link.send(x, dst);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
}

/// `x` sent and complete before this returns.
pub fn sendNow(link: *const Link, x: mlx.mlx_array, dst: u32) !void {
    return sendBlocking(link, x, dst);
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
    return sendBlocking(link, a, dst);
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

/// In-band ring control message (`rank -> dst`) during an active pipelined prefill session; no TCP bell.
fn sendRingMsg(link: *const Link, m: Msg, dst: u32) !void {
    const shape = [_]c_int{8};
    const a = mlx.mlx_array_new_data(&m, &shape, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    return sendBlocking(link, a, dst);
}

/// In-band ring control message from `src` during an active pipelined prefill session; no TCP bell.
fn recvRingMsg(link: *const Link, src: u32) !Msg {
    const wait = LinkWait.enter();
    defer wait.exit();
    const r = try link.recv(&.{8}, .int32, src);
    defer _ = mlx.mlx_array_free(r);
    try evalOne(r);
    const d = mlx.mlx_array_data_int32(r) orelse return error.DistBadMessage;
    var m: Msg = undefined;
    @memcpy(&m, d[0..8]);
    return m;
}

fn mib(b: u64) i32 {
    return @intCast(@min(b >> 20, std.math.maxInt(i32)));
}

/// What a worker reports on joining: its memory, then its host name (`name_len` bytes).
const Hello = struct {
    avail_mib: i32,
    total_mib: i32,
    name_len: i32 = 0,

    fn here(name_len: usize) Hello {
        return .{ .avail_mib = mib(status.getAvailableMemBytes()), .total_mib = mib(status.getTotalMemBytes()), .name_len = @intCast(name_len) };
    }
    fn msg(h: Hello) Msg {
        return .{ MAGIC, VERSION, h.avail_mib, h.total_mib, h.name_len, 0, 0, 0 };
    }
    fn parse(m: Msg) !Hello {
        if (m[0] != MAGIC or m[1] != VERSION) return error.DistProtocolMismatch;
        if (m[4] < 0 or m[4] > 64) return error.DistBadMessage;
        return .{ .avail_mib = m[2], .total_mib = m[3], .name_len = m[4] };
    }
};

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

    fn msg(p: Plan, name_len: usize) Msg {
        return .{ MAGIC, @backingInt(p.mode), @intCast(p.span.start), @intCast(p.span.end), @intCast(p.span.total), @intCast(name_len), p.hidden, p.experts };
    }
    fn parse(m: Msg) !Plan {
        if (m[0] != MAGIC) return error.DistProtocolMismatch;
        return .{ .mode = @fromBackingInt(@intCast(m[1])), .span = .{ .start = @intCast(m[2]), .end = @intCast(m[3]), .total = @intCast(m[4]) }, .hidden = m[6], .experts = m[7] };
    }
    fn matches(p: Plan, cfg: *const model_mod.ModelConfig) bool {
        return cfg.num_hidden_layers == p.span.total and cfg.hidden_size == p.hidden and cfg.num_experts == p.experts;
    }
    fn sendOne(p: Plan, link: *const Link, dst: u32, name: []const u8, id: u64) !void {
        try sendMsg(link, p.msg(name.len), dst);
        try sendBytes(link, name, dst);
        try sendMsg(link, .{ MAGIC, @bitCast(@as(u32, @truncate(id))), @bitCast(@as(u32, @truncate(id >> 32))), @intFromBool(p.stages), p.sum, @intFromBool(p.head8), 0, 0 }, dst);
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

const max_balanced_layers = 256;

/// Compute and memory parameters for time-balanced pipeline stage cuts (`chooseBalancedSplits`).
pub const SplitProfile = struct {
    /// Rank 0's extra compute cost (embedding, final norm, lm_head) in layer-equivalent units.
    rank0_overhead: f64 = 0,
    /// Optional per-layer compute weights (length = layers); empty treats every layer as weight 1.0.
    layer_weights: []const f64 = &.{},
    /// Approximate resident weight MiB per transformer layer (0 = unknown; derive headroom from `avail` ratios).
    layer_mem_mib: f64 = 0,
    /// Approximate resident weight MiB held unsharded on rank 0 (embed + lm_head).
    rank0_mem_overhead_mib: f64 = 0,

    pub fn hasComputeInfo(self: SplitProfile) bool {
        return self.rank0_overhead > 0 or self.layer_weights.len > 0 or self.layer_mem_mib > 0;
    }
};

/// Derives a pure, deterministic `SplitProfile` from `config` alone so `plan()`, `pipelineHostSpanForRanks()`,
/// and `shareForRanks()` always compute identical stage cuts. Returns an empty profile for minimal configs
/// without geometry (`hidden_size == 0` or `vocab_size == 0`), preserving pure memory-proportional splits.
pub fn splitProfileFor(config: *const model_mod.ModelConfig, layer_weights_buf: *[max_balanced_layers]f64) SplitProfile {
    const n = config.num_hidden_layers;
    if (n == 0 or config.hidden_size == 0 or config.vocab_size == 0) return .{};
    const h: f64 = @floatFromInt(config.hidden_size);
    const v: f64 = @floatFromInt(config.vocab_size);
    const q_dim: f64 = if (config.num_attention_heads > 0 and config.head_dim > 0)
        @floatFromInt(@as(u64, config.num_attention_heads) * config.head_dim)
    else
        h;
    const kv_dim: f64 = if (config.num_key_value_heads > 0 and config.head_dim > 0)
        @floatFromInt(@as(u64, config.num_key_value_heads) * config.head_dim)
    else
        q_dim;
    const attn_params = 2.0 * h * q_dim + 2.0 * h * kv_dim;
    const dense_inter: f64 = if (config.intermediate_size > 0) @floatFromInt(config.intermediate_size) else 4.0 * h;
    const is_moe = config.num_experts > 0 and config.moe_intermediate_size > 0;
    // Outside `ModelTable.dist` MoE plugins (`abi.Shell`) expose top-k and `moe_intermediate_size`
    // without total `num_experts`, so total per-layer weight memory is unknown.
    const moe_unknown_experts = config.num_experts == 0 and (config.moe_intermediate_size > 0 or config.num_experts_per_tok > 0);
    const shared_inter: f64 = @floatFromInt(config.shared_expert_intermediate_size);
    const active_ffn: f64 = if (is_moe or (moe_unknown_experts and config.moe_intermediate_size > 0)) blk: {
        const top_k: f64 = @floatFromInt(@max(config.num_experts_per_tok, 1));
        const moe_inter: f64 = @floatFromInt(config.moe_intermediate_size);
        break :blk 3.0 * h * (top_k * moe_inter + shared_inter);
    } else 3.0 * h * dense_inter;
    const total_ffn: f64 = if (is_moe) blk: {
        const experts: f64 = @floatFromInt(config.num_experts);
        const moe_inter: f64 = @floatFromInt(config.moe_intermediate_size);
        break :blk 3.0 * h * (experts * moe_inter + shared_inter);
    } else active_ffn;

    const active_layer_params = @max(attn_params + active_ffn, 1.0);
    const total_layer_params = attn_params + total_ffn;
    const head_params = v * h;
    const rank0_overhead = std.math.clamp(head_params / active_layer_params, 0.5, 4.0);

    const bits: f64 = if (config.quant_bits > 0) @floatFromInt(config.quant_bits) else 16.0;
    const bytes_per_param: f64 = if (config.quant_bits > 0 and config.quant_bits < 16) (bits / 8.0) * 1.12 else bits / 8.0;
    const mib_div: f64 = 1024.0 * 1024.0;
    const layer_mem_mib = if (moe_unknown_experts) 0.0 else (total_layer_params * bytes_per_param) / mib_div;
    const embed_head_mult: f64 = if (config.tie_word_embeddings) 1.0 else 2.0;
    const rank0_mem_overhead_mib = if (moe_unknown_experts) 0.0 else (embed_head_mult * head_params * bytes_per_param) / mib_div;

    var weights: []const f64 = &.{};
    const has_non_uniform = config.has_sliding_window or config.full_attention_interval > 1 or (is_moe and config.first_k_dense_replace > 0);
    if (has_non_uniform and n <= max_balanced_layers) {
        const dense_ratio = if (is_moe and config.first_k_dense_replace > 0)
            std.math.clamp((attn_params + 3.0 * h * dense_inter) / active_layer_params, 0.25, 4.0)
        else
            1.0;
        var varies = false;
        for (0..n) |i| {
            const li: u32 = @intCast(i);
            var w: f64 = 1.0;
            if (config.has_sliding_window) {
                if ((config.has_explicit_layer_types and li < 128) or config.sliding_window_pattern > 0) {
                    if (config.isGlobalLayer(li)) w *= 1.35;
                }
            } else if (config.full_attention_interval > 1 and (li + 1) % config.full_attention_interval == 0) {
                w *= 1.25;
            }
            if (is_moe and li < config.first_k_dense_replace) w *= dense_ratio;
            layer_weights_buf[i] = w;
            if (i > 0 and @abs(w - layer_weights_buf[0]) > 1e-6) varies = true;
        }
        if (varies) weights = layer_weights_buf[0..n];
    }
    return .{
        .rank0_overhead = rank0_overhead,
        .layer_weights = weights,
        .layer_mem_mib = layer_mem_mib,
        .rank0_mem_overhead_mib = rank0_mem_overhead_mib,
    };
}

/// Whether every host in `avail` is within 10% of the smallest host's memory (overflow-safe `u128`).
fn hostsMemoryBalanced(avail: []const u64) bool {
    var min_a: u64 = std.math.maxInt(u64);
    var max_a: u64 = 0;
    for (avail) |a| {
        min_a = @min(min_a, a);
        max_a = @max(max_a, a);
    }
    return max_a == 0 or @as(u128, max_a) * 10 <= @as(u128, min_a) * 11;
}

/// Upper bound on units a rank may own under unknown layer memory on skewed hosts.
fn memoryShareCap(total_units: u32, rank_avail: u64, sum_avail: f64) u32 {
    if (sum_avail <= 0) return total_units;
    const share = @as(f64, @floatFromInt(total_units)) * (@as(f64, @floatFromInt(rank_avail)) / sum_avail);
    const cap: u32 = @intFromFloat(@ceil(share));
    return @min(@max(@as(u32, 1), cap), total_units);
}

/// Computes per-rank maximum group counts that fit each host's memory headroom while guaranteeing `sum >= total_groups`.
fn computeGroupCaps(
    total_groups: u32,
    layers: u32,
    avail: []const u64,
    profile: SplitProfile,
    pinned_g0: ?u32,
    caps: *[max_ranks]u32,
) void {
    const size = avail.len;
    const start_r: usize = if (pinned_g0 != null) 1 else 0;
    const rem_groups: u32 = if (pinned_g0) |g0| total_groups - g0 else total_groups;
    if (pinned_g0) |g0| caps[0] = g0;

    if (profile.layer_mem_mib > 0) {
        const avg_group_mib = profile.layer_mem_mib * (@as(f64, @floatFromInt(layers)) / @as(f64, @floatFromInt(total_groups)));
        // Leave 15% headroom for KV cache, prefill activations, and OS; relax to 100% only when the cluster is tight.
        for ([_]f64{ 0.85, 1.0 }) |frac| {
            var sum_caps: u32 = 0;
            for (start_r..size) |r| {
                const usable = @as(f64, @floatFromInt(avail[r])) * frac;
                const overhead = if (r == 0) profile.rank0_mem_overhead_mib else 0.0;
                const room = @max(usable - overhead, 0.0);
                const fit: u32 = if (avg_group_mib > 0) @intFromFloat(@min(@floor(room / avg_group_mib), @as(f64, @floatFromInt(rem_groups)))) else rem_groups;
                caps[r] = @max(@as(u32, 1), fit);
                sum_caps +|= caps[r];
            }
            if (sum_caps >= rem_groups) return;
        }
        var eff_avail: [max_ranks]u64 = @splat(0);
        for (start_r..size) |r| {
            const oh: u64 = if (r == 0) blk: {
                const v = @max(profile.rank0_mem_overhead_mib, 0.0);
                if (v >= @as(f64, @floatFromInt(avail[r]))) break :blk avail[r];
                break :blk @intFromFloat(v);
            } else 0;
            eff_avail[r] = @max(avail[r] -| oh, 1);
        }
        allocateUnits(rem_groups, eff_avail[start_r..size], caps[start_r..size]);
        return;
    }

    // Unknown layer memory: allow unconstrained compute balancing on equal-memory hosts, and cap skewed hosts by memory share.
    if (hostsMemoryBalanced(avail[start_r..size])) {
        for (start_r..size) |r| caps[r] = rem_groups;
        return;
    }
    var sum_a: f64 = 0;
    for (avail[start_r..size]) |a| sum_a += @floatFromInt(a);
    var sum_caps: u32 = 0;
    for (start_r..size) |r| {
        caps[r] = memoryShareCap(rem_groups, avail[r], sum_a);
        sum_caps +|= caps[r];
    }
    if (sum_caps < rem_groups) {
        allocateUnits(rem_groups, avail[start_r..size], caps[start_r..size]);
    }
}

/// Time-balanced minimax stage partition across `avail.len` ranks (`2..max_ranks`), accounting for rank 0's
/// embedding + `lm_head` overhead and optional per-layer compute weights while respecting each host's memory headroom.
/// Interior cuts land on `@max(interval, 1)` and every rank owns at least one group.
pub fn chooseBalancedSplits(
    layers: u32,
    interval: u32,
    avail: []const u64,
    first_cut: ?u32,
    profile: SplitProfile,
    out: *[max_ranks]LayerSpan,
) ![]const LayerSpan {
    if (avail.len < 2 or avail.len > max_ranks) return error.InvalidArgs;
    if (profile.rank0_overhead < 0 or std.math.isNan(profile.rank0_overhead) or std.math.isInf(profile.rank0_overhead)) return error.InvalidArgs;
    if (profile.layer_mem_mib < 0 or std.math.isNan(profile.layer_mem_mib) or std.math.isInf(profile.layer_mem_mib)) return error.InvalidArgs;
    if (profile.rank0_mem_overhead_mib < 0 or std.math.isNan(profile.rank0_mem_overhead_mib) or std.math.isInf(profile.rank0_mem_overhead_mib)) return error.InvalidArgs;
    if (profile.layer_weights.len > 0) {
        if (profile.layer_weights.len != layers) return error.InvalidArgs;
        for (profile.layer_weights) |w| if (w <= 0 or std.math.isNan(w) or std.math.isInf(w)) return error.InvalidArgs;
    }
    if (!profile.hasComputeInfo()) return chooseSplits(layers, interval, avail, first_cut, out);
    const size: u32 = @intCast(avail.len);
    if (!pipelineCanSplit(layers, interval, size)) return error.DistSplitOffInterval;
    const g = @max(interval, 1);
    const n_groups = (layers + g - 1) / g;

    var pinned_g0: ?u32 = null;
    if (first_cut) |k| {
        if (k == 0 or k >= layers or (interval != 0 and k % interval != 0)) return error.DistSplitOffInterval;
        const g0 = k / g;
        if (g0 >= n_groups or n_groups - g0 < size - 1) return error.DistSplitOffInterval;
        pinned_g0 = g0;
    }

    if (n_groups > max_balanced_layers) return chooseSplits(layers, interval, avail, first_cut, out);

    // Prefix sum of compute weight over atomic layer groups 0..n_groups.
    var pref: [max_balanced_layers + 1]f64 = undefined;
    pref[0] = 0;
    for (0..n_groups) |u| {
        const l0 = @as(u32, @intCast(u)) * g;
        const l1 = @min(l0 + g, layers);
        var w: f64 = 0;
        if (profile.layer_weights.len > 0) {
            for (l0..l1) |li| w += profile.layer_weights[li];
        } else {
            w = @floatFromInt(l1 - l0);
        }
        pref[u + 1] = pref[u] + w;
    }

    var caps: [max_ranks]u32 = @splat(n_groups);
    computeGroupCaps(n_groups, layers, avail, profile, pinned_g0, &caps);

    const inf = std.math.inf(f64);
    var dp_max: [max_ranks][max_balanced_layers + 1]f64 = undefined;
    var dp_sq: [max_ranks][max_balanced_layers + 1]f64 = undefined;
    var parent: [max_ranks][max_balanced_layers + 1]u16 = undefined;
    for (0..size) |r| {
        for (0..n_groups + 1) |j| {
            dp_max[r][j] = inf;
            dp_sq[r][j] = inf;
            parent[r][j] = 0;
        }
    }

    // Rank 0 base case.
    if (pinned_g0) |g0| {
        const c0 = profile.rank0_overhead + pref[g0];
        dp_max[0][g0] = c0;
        dp_sq[0][g0] = c0 * c0;
    } else {
        const max_j0 = @min(caps[0], n_groups - (size - 1));
        for (1..max_j0 + 1) |j| {
            const c0 = profile.rank0_overhead + pref[j];
            dp_max[0][j] = c0;
            dp_sq[0][j] = c0 * c0;
        }
    }

    // Ranks 1..size-1 transitions: minimize max stage cost, tie-break by smaller sum of squares.
    for (1..size) |r| {
        const min_j = r + 1;
        const max_j = n_groups - (size - 1 - r);
        for (min_j..max_j + 1) |j| {
            const lo_i: usize = @max(r, j -| caps[r]);
            for (lo_i..j) |i| {
                const prev_max = dp_max[r - 1][i];
                if (std.math.isInf(prev_max)) continue;
                const stage = pref[j] - pref[i];
                const cand_max = @max(prev_max, stage);
                const cand_sq = dp_sq[r - 1][i] + stage * stage;
                const eps = 1e-9;
                const better = (cand_max + eps < dp_max[r][j]) or
                    (@abs(cand_max - dp_max[r][j]) <= eps and cand_sq + eps < dp_sq[r][j]);
                if (better) {
                    dp_max[r][j] = cand_max;
                    dp_sq[r][j] = cand_sq;
                    parent[r][j] = @intCast(i);
                }
            }
        }
    }

    if (std.math.isInf(dp_max[size - 1][n_groups])) {
        return chooseSplits(layers, interval, avail, first_cut, out);
    }

    var ends: [max_ranks]u32 = undefined;
    var cur_j: u32 = n_groups;
    var r_idx: usize = size;
    while (r_idx > 0) {
        r_idx -= 1;
        ends[r_idx] = cur_j;
        cur_j = parent[r_idx][cur_j];
    }

    var start_l: u32 = 0;
    for (0..size) |r| {
        const end_l = if (r + 1 == size) layers else @min(ends[r] *| g, layers);
        if (end_l <= start_l) return error.DistSplitOffInterval;
        out[r] = .{ .start = start_l, .end = end_l, .total = layers };
        start_l = end_l;
    }
    return out[0..size];
}

/// Validates a plugin's `DistHooks.plan` advisory against `layers`, `interval`, and host memory headroom.
fn pluginAdvisorySplits(
    config: *const model_mod.ModelConfig,
    avail: []const u64,
    profile: SplitProfile,
    out: *[max_ranks]LayerSpan,
) ?[]const LayerSpan {
    const binding = config.plugin orelse return null;
    const dist = plugin_config.tableDist(binding.table) orelse return null;
    const size: u32 = @intCast(avail.len);
    const layers = config.num_hidden_layers;
    var raw: [max_ranks]abi.LayerSpan = undefined;
    const got = dist.plan(&binding.parsed, size, &raw, size);
    if (got != size) return null;
    const skewed_unknown = profile.layer_mem_mib <= 0 and !hostsMemoryBalanced(avail);
    var sum_a: f64 = 0;
    if (skewed_unknown) for (avail) |a| {
        sum_a += @floatFromInt(a);
    };
    var cur: u32 = 0;
    for (0..size) |r| {
        if (raw[r].count == 0 or raw[r].first != cur) return null;
        if (r > 0 and config.full_attention_interval > 0 and cur % config.full_attention_interval != 0) return null;
        const end = cur +| raw[r].count;
        if (end > layers) return null;
        if (profile.layer_mem_mib > 0) {
            const need = @as(f64, @floatFromInt(raw[r].count)) * profile.layer_mem_mib + (if (r == 0) profile.rank0_mem_overhead_mib else 0.0);
            if (need > @as(f64, @floatFromInt(avail[r])) * 0.90) return null;
        } else if (skewed_unknown) {
            if (raw[r].count > memoryShareCap(layers, avail[r], sum_a)) return null;
        }
        out[r] = .{ .start = cur, .end = end, .total = layers };
        cur = end;
    }
    if (cur != layers) return null;
    return out[0..size];
}

/// Chooses pipeline spans for `config` across `avail`: uses a memory-feasible plugin advisory when offered,
/// else time-balanced minimax cuts (`chooseBalancedSplits`), falling back to memory-proportional `chooseSplits`
/// when `config` carries no model geometry.
pub fn chooseSplitsForConfig(
    config: *const model_mod.ModelConfig,
    avail: []const u64,
    first_cut: ?u32,
    out: *[max_ranks]LayerSpan,
) ![]const LayerSpan {
    if (avail.len < 2 or avail.len > max_ranks) return error.InvalidArgs;
    var wbuf: [max_balanced_layers]f64 = undefined;
    const profile = splitProfileFor(config, &wbuf);
    if (first_cut == null) if (pluginAdvisorySplits(config, avail, profile, out)) |adv| return adv;
    return chooseBalancedSplits(config.num_hidden_layers, config.full_attention_interval, avail, first_cut, profile, out);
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
    /// Active pipelined prefill session (`beginPrefillPipeline` .. `endPrefillPipeline`/`abortPrefillPipeline`).
    pipe: ?PipeSession = null,

    /// A pair's worker (rank 1).
    fn worker(self: *const Peer) *const Remote {
        return &self.remotes[1];
    }

    pub fn workerName(self: *const Peer) []const u8 {
        return self.worker().name();
    }

    /// Arms a FIFO rendezvous pipelined prefill session; lazily broadcasts `OP_PIPE_PREFILL` on the first `hop`.
    pub fn beginPrefillPipeline(self: *Peer) void {
        self.pipe = .{};
    }

    /// Marks the next `hop` in an active pipelined prefill session to return the final-stage hidden tensor from rank N-1.
    pub fn pipeReturnNext(self: *Peer) void {
        if (self.pipe) |*ps| ps.return_next = true;
    }

    /// Ends an active pipelined prefill session cleanly: sends `OP_PIPE_END` down the ring and waits
    /// for `OP_PIPE_ACK` from rank N-1 so every worker is back in its idle loop.
    pub fn endPrefillPipeline(self: *Peer) !void {
        var ps = self.pipe orelse return;
        self.pipe = null;
        if (!ps.started) return;
        const transport: LinkPipeTransport = .{ .link = &self.link };
        try pipeHostClose(&ps, &self.peer_pos, self.link.size, OP_PIPE_END, transport);
        log.debug("[dist] pipelined prefill complete: {d} chunks across {d} ranks (pos={d})\n", .{ ps.chunks_sent, self.link.size, self.peer_pos });
    }

    /// Aborts an active pipelined prefill session: sends the ordered `OP_PIPE_ABORT` ("drop slot")
    /// marker down the ring so every worker frees partial KV/SSM state and returns to idle, and waits
    /// for `OP_PIPE_ACK` from rank N-1 before resetting `peer_pos = 0`.
    pub fn abortPrefillPipeline(self: *Peer) void {
        var ps = self.pipe orelse return;
        self.pipe = null;
        if (!ps.started) return;
        const transport: LinkPipeTransport = .{ .link = &self.link };
        pipeHostClose(&ps, &self.peer_pos, self.link.size, OP_PIPE_ABORT, transport) catch |err| {
            log.warn("[dist] pipelined prefill abort failed after {d} chunk(s): {s}\n", .{ ps.chunks_sent, @errorName(err) });
            self.peer_pos = 0;
            return;
        };
        log.info("[dist] pipelined prefill aborted after {d} chunk(s): {d} ranks dropped partial state\n", .{ ps.chunks_sent, self.link.size });
    }

    /// Hands the stream around the pipeline ring (`0 -> 1 -> ... -> size-1 -> 0`) and returns the
    /// final output stream. During an active pipelined prefill session (`beginPrefillPipeline`),
    /// uses strict per-rank FIFO rendezvous so rank 0 overlaps micro-chunks across all N stages.
    pub fn hop(self: *Peer, h: mlx.mlx_array, offset: usize) !mlx.mlx_array {
        if (self.pipe != null) return self.pipeHop(h, offset);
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

    /// One micro-chunk inside an active pipelined prefill session: evaluates `h` before `sendNow`, sends
    /// `OP_PIPE_CHUNK` + `h` to rank 1, and either returns immediately (cache-only chunk) or completes
    /// `queuedRecv` from rank N-1 when `return_next` was requested.
    fn pipeHop(self: *Peer, h: mlx.mlx_array, offset: usize) !mlx.mlx_array {
        if (!self.ready) try self.awaitReady();
        const sh = mlx.getShape(h);
        if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return error.DistBadMessage;
        const shape = [3]c_int{ sh[0], sh[1], sh[2] };
        const dtype = mlx.mlx_array_dtype(h);
        const ps = &self.pipe.?;
        const want_return = ps.return_next;
        ps.return_next = false;
        const transport: LinkPipeTransport = .{ .link = &self.link };
        try pipeHostSubmit(ps, &self.peer_pos, &self.exchanges, self.link.size, transport, h, shape, dtype, offset, want_return);
        if (want_return) return transport.recvPayload(shape, dtype, ringPrev(0, self.link.size));
        var ret = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ret);
        try mlx.check(mlx.mlx_array_set(&ret, h));
        return ret;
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

/// Rank 0's FIFO rendezvous state during one pipelined prefill session.
pub const PipeSession = struct {
    started: bool = false,
    batch: c_int = 0,
    hidden: c_int = 0,
    dtype: mlx.mlx_dtype = .bfloat16,
    return_next: bool = false,
    chunks_sent: u32 = 0,
};

/// Real JACCL RDMA transport for `pipeHost*` and `pipeWorkerLoop`.
const LinkPipeTransport = struct {
    link: *const Link,

    fn sendControl(self: LinkPipeTransport, m: Msg, dst: u32) !void {
        return sendMsg(self.link, m, dst);
    }
    fn sendRing(self: LinkPipeTransport, m: Msg, dst: u32) !void {
        return sendRingMsg(self.link, m, dst);
    }
    fn recvRing(self: LinkPipeTransport, src: u32) !Msg {
        return recvRingMsg(self.link, src);
    }
    fn evalPayload(_: LinkPipeTransport, x: mlx.mlx_array) !void {
        return evalOne(x);
    }
    fn sendPayload(self: LinkPipeTransport, x: mlx.mlx_array, dst: u32) !void {
        return sendNow(self.link, x, dst);
    }
    fn recvPayload(self: LinkPipeTransport, shape: [3]c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
        return queuedRecv(self.link, &shape, dtype, src);
    }
    fn freePayload(_: LinkPipeTransport, x: mlx.mlx_array) void {
        _ = mlx.mlx_array_free(x);
    }
};

/// Submits one micro-chunk from rank 0 into the FIFO pipeline ring. Evaluates `payload` before `sendNow`
/// and broadcasts `OP_PIPE_PREFILL` lazily on chunk 0.
fn pipeHostSubmit(
    session: *PipeSession,
    peer_pos: *usize,
    exchanges: *u64,
    size: u32,
    transport: anytype,
    payload: anytype,
    shape: [3]c_int,
    dtype: mlx.mlx_dtype,
    offset: usize,
    return_hidden: bool,
) !void {
    if (shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0) return error.DistBadMessage;
    if ((session.started or offset != 0) and offset != peer_pos.*) {
        log.err("[dist] pipelined forward at {d} but the worker holds {d} tokens: its caches cannot follow this reuse\n", .{ offset, peer_pos.* });
        return error.DistPeerDiverged;
    }
    try transport.evalPayload(payload);
    if (!session.started) {
        const open_hdr: Msg = .{
            OP_PIPE_PREFILL,
            shape[0],
            shape[2],
            @backingInt(dtype),
            @intCast(offset & 0x7fffffff),
            @intCast(offset >> 31),
            0,
            0,
        };
        for (1..size) |k| try transport.sendControl(open_hdr, @intCast(k));
        session.started = true;
        session.batch = shape[0];
        session.hidden = shape[2];
        session.dtype = dtype;
    } else if (shape[0] != session.batch or shape[2] != session.hidden or dtype != session.dtype) {
        return error.DistBadMessage;
    }
    const flags: i32 = if (return_hidden) PIPE_CHUNK_RETURN else 0;
    const chunk_hdr: Msg = .{
        OP_PIPE_CHUNK,
        shape[1],
        @intCast(offset & 0x7fffffff),
        @intCast(offset >> 31),
        flags,
        0,
        0,
        0,
    };
    const next = ringNext(0, size);
    try transport.sendRing(chunk_hdr, next);
    try transport.sendPayload(payload, next);
    peer_pos.* = offset + @as(usize, @intCast(shape[1]));
    exchanges.* += 1;
    session.chunks_sent += 1;
}

/// Closes a pipelined prefill session with `OP_PIPE_END` or `OP_PIPE_ABORT` and waits for rank `size - 1`'s
/// matching `OP_PIPE_ACK`. Resets `peer_pos` to 0 on abort.
fn pipeHostClose(session: *PipeSession, peer_pos: *usize, size: u32, close_op: i32, transport: anytype) !void {
    std.debug.assert(close_op == OP_PIPE_END or close_op == OP_PIPE_ABORT);
    if (!session.started) return;
    try transport.sendRing(.{ close_op, 0, 0, 0, 0, 0, 0, 0 }, ringNext(0, size));
    const ack = try transport.recvRing(ringPrev(0, size));
    if (ack[0] != OP_PIPE_ACK or ack[1] != close_op) return error.DistBadMessage;
    if (close_op == OP_PIPE_ABORT) peer_pos.* = 0;
}

/// Hard local upper bounds enforced by workers before allocating a pipelined prefill receive buffer.
pub const PIPE_MAX_CHUNK_ROWS: u32 = 65_536;
pub const PIPE_MAX_CHUNK_BYTES: u64 = 512 * 1024 * 1024;
const PIPE_DEFAULT_MAX_CONTEXT: usize = 1024 * 1024;

pub const PipeChunkLimits = struct {
    max_rows: u32 = PIPE_MAX_CHUNK_ROWS,
    max_context: usize = PIPE_DEFAULT_MAX_CONTEXT,
    max_bytes: u64 = PIPE_MAX_CHUNK_BYTES,
    expected_hidden: c_int = 0,
};

fn pipeDtypeBytes(dtype: mlx.mlx_dtype) u64 {
    return switch (dtype) {
        .bool_, .uint8, .int8 => 1,
        .uint16, .int16, .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64, .complex64 => 8,
    };
}

fn workerPipeLimits(config: *const model_mod.ModelConfig, expected_hidden: c_int) PipeChunkLimits {
    return .{
        .max_rows = PIPE_MAX_CHUNK_ROWS,
        .max_context = if (config.max_position_embeddings > 0) @intCast(config.max_position_embeddings) else PIPE_DEFAULT_MAX_CONTEXT,
        .max_bytes = PIPE_MAX_CHUNK_BYTES,
        .expected_hidden = expected_hidden,
    };
}

/// Validates an incoming `OP_PIPE_CHUNK` against local row, remaining-context, and checked byte limits
/// before any receive buffer is allocated on the worker.
pub fn validatePipeChunk(
    batch: c_int,
    rows_i32: i32,
    hidden: c_int,
    dtype: mlx.mlx_dtype,
    offset: usize,
    flags: i32,
    limits: PipeChunkLimits,
) !u32 {
    if (batch != 1 or rows_i32 <= 0 or hidden <= 0) return error.DistBadMessage;
    if ((flags & ~PIPE_CHUNK_RETURN) != 0) return error.DistBadMessage;
    if (limits.expected_hidden > 0 and hidden != limits.expected_hidden) return error.DistBadMessage;
    const rows: u32 = @intCast(rows_i32);
    if (rows > limits.max_rows) return error.DistBadMessage;
    const end_offset = std.math.add(usize, offset, rows) catch return error.DistBadMessage;
    if (end_offset > limits.max_context) return error.DistBadMessage;
    const elem_bytes = pipeDtypeBytes(dtype);
    const elems = std.math.mul(u64, rows, @as(u64, @intCast(hidden))) catch return error.DistBadMessage;
    const total_bytes = std.math.mul(u64, elems, elem_bytes) catch return error.DistBadMessage;
    if (total_bytes > limits.max_bytes) return error.DistBadMessage;
    return rows;
}

/// Worker-side FIFO rendezvous loop shared by `servePluginPipeline`, `servePlan`, and ring unit tests:
/// strictly executes `recv(k) -> compute(k) -> send(k)` and handles in-band `OP_PIPE_END` and `OP_PIPE_ABORT`.
fn pipeWorkerLoop(
    rank: u32,
    size: u32,
    batch: c_int,
    hidden: c_int,
    dtype: mlx.mlx_dtype,
    start_offset: usize,
    limits: PipeChunkLimits,
    transport: anytype,
    stage: anytype,
) !u64 {
    if (batch != 1 or hidden <= 0 or rank == 0 or rank >= size) return error.DistBadMessage;
    if (limits.expected_hidden > 0 and hidden != limits.expected_hidden) return error.DistBadMessage;
    if (start_offset > limits.max_context) return error.DistBadMessage;
    try stage.begin(start_offset);
    const prev = ringPrev(rank, size);
    const next = ringNext(rank, size);
    var chunks: u64 = 0;
    while (true) {
        const cmd = try transport.recvRing(prev);
        switch (cmd[0]) {
            OP_PIPE_CHUNK => {
                if (cmd[2] < 0 or cmd[3] < 0) return error.DistBadMessage;
                const offset: usize = @as(usize, @intCast(cmd[2])) | (@as(usize, @intCast(cmd[3])) << 31);
                const rows = try validatePipeChunk(batch, cmd[1], hidden, dtype, offset, cmd[4], limits);
                if (offset != stage.offset()) {
                    log.err("[dist] worker rank {d}: pipelined chunk at {d} but holds {d} tokens\n", .{ rank, offset, stage.offset() });
                    return error.DistPeerDiverged;
                }
                const shape = [3]c_int{ batch, cmd[1], hidden };
                const h_in = try transport.recvPayload(shape, dtype, prev);
                defer transport.freePayload(h_in);
                const h_out = try stage.forward(h_in, offset, rows);
                defer transport.freePayload(h_out);
                if (rank + 1 < size) {
                    try transport.sendRing(cmd, next);
                    try transport.sendPayload(h_out, next);
                } else if ((cmd[4] & PIPE_CHUNK_RETURN) != 0) {
                    try transport.sendPayload(h_out, 0);
                }
                stage.afterChunk(rows);
                chunks += 1;
            },
            OP_PIPE_END, OP_PIPE_ABORT => {
                if (cmd[0] == OP_PIPE_ABORT) try stage.dropSlot();
                if (rank + 1 < size) {
                    try transport.sendRing(cmd, next);
                } else {
                    try transport.sendRing(.{ OP_PIPE_ACK, cmd[0], 0, 0, 0, 0, 0, 0 }, 0);
                }
                break;
            },
            else => return error.DistBadMessage,
        }
    }
    return chunks;
}

/// Evaluates `out` alongside initialized KV and SSM entries so a worker's hidden state is complete before `sendNow`
/// and rank N-1's cache-only chunks materialize and free their activation graphs per micro-chunk.
fn evalWorkerChunk(out: mlx.mlx_array, cache: *const KVCache, ssm_entries: ?[]const SSMCacheEntry) !void {
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    _ = mlx.mlx_vector_array_append_value(eval_vec, out);
    for (cache.entries) |*entry| {
        if (!entry.initialized) continue;
        _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys);
        _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values);
    }
    if (ssm_entries) |entries| for (entries) |*e| {
        if (!e.initialized) continue;
        if (e.conv_state.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, e.ssm_state);
    };
    try mlx.check(mlx.mlx_eval(eval_vec));
}

/// A receive completed on the host before anything reads it. A lazy one lets a GPU command
/// buffer wait on it, and MLX signals a buffer's events only when the whole buffer ends: the
/// buffer that computes the payload can then also hold the wait for the reply to it, which
/// deadlocks until Metal's watchdog kills it. Done here, the receive also pairs with the
/// peer's send even when nobody reads it (a warmup that drops its output).
fn queuedRecv(link: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
    const wait = LinkWait.enter();
    defer wait.exit();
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
    p.pipe = null;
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
    if (p.planned) {
        try p.samePlannedCopy(model_dir);
        if (p.shard) |sh| if (config.isDsv41()) try samePlannedStages(sh, dsv41DraftShard(cluster().group.?.io, config, model_dir));
    } else try plan(p, config, model_dir);
    if (p.remote) |r| return .{ .remote = r };
    return if (p.shard) |sh| .{ .shard = sh } else .{ .span = p.span };
}

/// Pure, side-effect-free estimate of rank 0's planned pipeline `LayerSpan` across `avail` (free MiB per rank).
pub fn pipelineHostSpanForRanks(g: Group, config: *const model_mod.ModelConfig, avail: []const u64) ?LayerSpan {
    if (g.mode != .pipeline or !supportsPipeline(config)) return null;
    const n: u32 = config.num_hidden_layers;
    if (n == 0 or avail.len < 2 or avail.len > max_ranks or avail.len != g.size) return null;
    for (avail[1..]) |m| if (m == 0) return null;
    var spans_buf: [max_ranks]LayerSpan = undefined;
    const spans = chooseSplitsForConfig(config, avail, g.split, &spans_buf) catch return null;
    return spans[0];
}

/// Rank 0's planned or estimated pipeline `LayerSpan` for `model_dir`, or null when `model_dir` is not
/// served on a pipeline group. Used by preflight to bill unsharded rank-0 tensors (embed + head) accurately
/// through a plugin's spanned `WeightHooks.resident_bytes` hook instead of naively scaling by `span / total`.
pub fn pipelineHostSpan(model_dir: []const u8, config: *const model_mod.ModelConfig) ?LayerSpan {
    if (!holds(model_dir)) return null;
    const g = cluster().group.?;
    if (g.mode != .pipeline or !supportsPipeline(config)) return null;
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
    if (peer()) |p| if (p.planned) return if (p.mode == .tensor) tensorShare(whole, g.size) else whole * p.span.len() / n;
    if (g.size < 2 or g.size > max_ranks) return whole;
    var avail: [max_ranks]u64 = @splat(0);
    avail[0] = status.getAvailableMemBytes() >> 20;
    for (1..g.size) |r| avail[r] = cluster().free_mib[r].load(.acquire);
    return shareForRanks(g, config, whole, avail[0..g.size]);
}

/// A tensor rank's bill: its 1/`size` of `whole`, plus a tenth of `whole` for the tensors every rank keeps unsplit.
fn tensorShare(whole: u64, size: u32) u64 {
    const unsplit = whole / 10;
    return whole / size + unsplit;
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist`.
pub fn pluginHasDist(config: *const model_mod.ModelConfig) bool {
    return plugin_config.hasDist(config);
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` tensor sharding for `size` ranks.
pub fn pluginSupportsTensor(config: *const model_mod.ModelConfig, size: u32) bool {
    return plugin_config.supportsTensor(config, size);
}

/// Whether `config` supports N-rank pipeline parallelism (legacy Qwen4 or a `ModelTable.dist` plugin).
pub fn supportsPipeline(config: *const model_mod.ModelConfig) bool {
    return config.isQwen4() or pluginHasDist(config);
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
        .tensor => if ((config.isQwen4() and g.size == 2) or pluginSupportsTensor(config, g.size)) tensorShare(whole, g.size) else whole,
        .rows => whole,
        .pipeline => blk: {
            if (!supportsPipeline(config)) return whole;
            var spans_buf: [max_ranks]LayerSpan = undefined;
            const spans = chooseSplitsForConfig(config, avail, g.split, &spans_buf) catch return whole;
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
        for (1..link.size) |k| {
            // A worker sends its hello only once rung: JACCL's send polls until this recv is posted.
            try link.bells[k].ring();
            const r = &p.remotes[k];
            r.hello = try Hello.parse(try recvMsg(link, @intCast(k)));
            if (r.hello.name_len > 0) try recvBytes(link, r.name_buf[0..@intCast(r.hello.name_len)], @intCast(k));
            r.name_len = @intCast(r.hello.name_len);
            log.info("[dist] worker rank {d} {s}: {d} MiB free of {d}\n", .{ k, r.name(), r.hello.avail_mib, r.hello.total_mib });
        }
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
            if (!config.isDsv41() and !supportsPipeline(config)) {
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
    try groupFits(self.mode, config, cluster().group.?.size);
    if (config.isDsv41()) return planDsv41(self, config, model_dir);
    const can_pipe = self.mode == .pipeline and supportsPipeline(config);
    const can_tensor = self.mode == .tensor and (config.isQwen4() or pluginSupportsTensor(config, self.link.size));
    if (!can_pipe and !can_tensor) {
        log.err("[dist] {s}: this architecture ({s}) has no multi-Mac {s} path yet\n", .{ self.model, config.model_type, @tagName(self.mode) });
        return error.DistArchUnsupported;
    }
    const n = config.num_hidden_layers;
    const pl: Plan = .{ .mode = self.mode, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts) };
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
            const spans = try chooseSplitsForConfig(config, avail[0..self.link.size], self.split, &self.spans);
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
            const pl: Plan = .{ .mode = .tensor, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts), .stages = stages, .sum = @intFromEnum(try dsv41_mod.tpSumWanted()), .head8 = dsv41_mod.head8Wanted() };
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
    const pl: Plan = .{ .mode = .pipeline, .span = self.remote.?, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts) };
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

fn watchWorker(link: *const Link) void {
    const lost = watchBells(link, &cluster().worker_us.raw);
    if (lost == 0 or cluster().stopping.load(.acquire)) return;
    cluster().lost_rank.store(lost, .release);
    worker_gone.store(true, .release);
    cluster().joined.store(false, .release);
    log.warn("[dist] worker rank {d} left; this server restarts to form the group again\n", .{lost});
    // A receive from the worker, in progress or started later, never returns, and the inference thread with it: its
    // requests end by name and the process exits for the app (or a supervisor) to pair again.
    if (exitWaitsForRecv(link.size, if (cluster().group) |g| g.mode else .pipeline)) while (!LinkWait.anyActive()) crt.sleepMs(100);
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
    // The host rings when it reads the hello, which it does when it first loads the model.
    _ = try link.bells[0].wait();
    try sendMsg(&link, Hello.here(short.len).msg(), 0);
    if (short.len > 0) try sendBytes(&link, short, 0);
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
    if (pl.mode == .pipeline and pluginHasDist(&config)) return servePluginPipeline(io, allocator, link, dir, &config, pl) catch |err| {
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
            OP_PIPE_PREFILL => {
                if (m[1] != 1 or m[2] <= 0 or m[4] < 0 or m[5] < 0) return error.DistBadMessage;
                const dtype = std.enums.fromInt(mlx.mlx_dtype, m[3]) orelse return error.DistBadMessage;
                const start_offset: usize = @as(usize, @intCast(m[4])) | (@as(usize, @intCast(m[5])) << 31);
                const expected_hidden = std.math.cast(c_int, @as(u64, config.hidden_size) * @max(config.hc_count, 1)) orelse return error.DistBadMessage;
                const limits = workerPipeLimits(&config, expected_hidden);
                const Qwen4Stage = struct {
                    xfm: *Loaded,
                    ctx: *ForwardCtx,
                    dtype: mlx.mlx_dtype,

                    fn begin(st: *@This(), off0: usize) !void {
                        if (off0 == 0) {
                            try st.xfm.reset();
                        } else if (off0 != st.xfm.off) {
                            log.err("[dist] pipelined prefill at {d} but this worker holds {d} tokens\n", .{ off0, st.xfm.off });
                            return error.DistPeerDiverged;
                        }
                    }
                    fn offset(st: *const @This()) usize {
                        return st.xfm.off;
                    }
                    fn forward(st: *@This(), h: mlx.mlx_array, _: usize, _: u32) !mlx.mlx_array {
                        const raw = try st.xfm.t.forwardQwen4Stream(st.ctx, h);
                        if (!std.mem.eql(c_int, mlx.getShape(raw), mlx.getShape(h))) {
                            _ = mlx.mlx_array_free(raw);
                            return error.DistBadMessage;
                        }
                        var out = raw;
                        if (mlx.mlx_array_dtype(raw) != st.dtype) {
                            var cast = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(cast);
                            mlx.check(mlx.mlx_astype(&cast, raw, st.dtype, st.xfm.t.s)) catch |err| {
                                _ = mlx.mlx_array_free(raw);
                                return err;
                            };
                            _ = mlx.mlx_array_free(raw);
                            out = cast;
                        }
                        errdefer _ = mlx.mlx_array_free(out);
                        try evalWorkerChunk(out, &st.xfm.cache, st.xfm.entries);
                        return out;
                    }
                    fn afterChunk(_: *@This(), _: u32) void {
                        _ = mlx.mlx_clear_cache();
                    }
                    fn dropSlot(st: *@This()) !void {
                        try st.xfm.reset();
                        _ = mlx.mlx_clear_cache();
                    }
                };
                var stage: Qwen4Stage = .{ .xfm = &xfm, .ctx = &ctx, .dtype = dtype };
                const transport: LinkPipeTransport = .{ .link = link };
                const chunks = try pipeWorkerLoop(link.rank, link.size, m[1], m[2], dtype, start_offset, limits, transport, &stage);
                forwards += chunks;
                log.info("[dist] worker rank {d}: pipelined prefill finished ({d} chunks, now at {d} tokens)\n", .{ link.rank, chunks, xfm.off });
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

    const resetState = struct {
        fn run(x: anytype, layers: u32, cur_off: *usize) !void {
            try x.cache.reinit(layers, x.cache.config);
            if (x.ssm_entries) |entries| for (entries) |*e| {
                Loaded.freeEntry(e);
                e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
            };
            cur_off.* = 0;
        }
    }.run;
    const runStage = struct {
        fn run(
            x: anytype,
            cfg: *const model_mod.ModelConfig,
            bnd: anytype,
            d: *const abi.DistHooks,
            rank: u32,
            h: mlx.mlx_array,
            offset: usize,
            rows: u32,
            dtype: mlx.mlx_dtype,
            stream: mlx.mlx_stream,
        ) !mlx.mlx_array {
            const pos_u32 = std.math.cast(u32, offset) orelse return error.DistBadMessage;
            var slot: cache_ops.Slot = .{ .kv = &x.cache, .ssm = x.ssm_entries orelse &.{} };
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
                .eval_every = plugin_driver.evalEvery(cfg, bnd.positions, rows, offset + rows, x.cache.config.scheme != .off),
            };
            var out: abi.ForwardOut = .{};
            const v = d.serve(bnd.model, &f, &out);
            if (!v.isOk()) {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                log.err("[dist] worker rank {d}: dist.serve failed: {s}\n", .{ rank, v.why.slice() });
                return error.PluginForwardFailed;
            }
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
            if (out.hidden.ctx == null) {
                log.err("[dist] worker rank {d}: dist.serve returned no hidden rows\n", .{rank});
                return error.PluginForwardFailed;
            }
            const raw: mlx.mlx_array = .{ .ctx = out.hidden.ctx };
            // The next rank receives the exact byte count sent: JACCL sizes its buffers from the byte count.
            if (!std.mem.eql(c_int, mlx.getShape(raw), mlx.getShape(h))) {
                _ = mlx.mlx_array_free(raw);
                return error.DistBadMessage;
            }
            if (mlx.mlx_array_dtype(raw) == dtype) return raw;
            var cast = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cast);
            mlx.check(mlx.mlx_astype(&cast, raw, dtype, stream)) catch |err| {
                _ = mlx.mlx_array_free(raw);
                return err;
            };
            _ = mlx.mlx_array_free(raw);
            return cast;
        }
    }.run;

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
                const dtype = std.enums.fromInt(mlx.mlx_dtype, m[6]) orelse return error.DistBadMessage;
                if (offset == 0) {
                    try resetState(&xfm, cache_layers, &off);
                } else if (offset != off) {
                    log.err("[dist] forward at {d} but this worker holds {d} tokens\n", .{ offset, off });
                    return error.DistPeerDiverged;
                }
                const rows: u32 = @intCast(m[2]);
                const shape = [_]c_int{ m[1], m[2], m[5] };
                const h = try queuedRecv(link, &shape, dtype, link.prevRank());
                defer _ = mlx.mlx_array_free(h);
                const wire_out = try runStage(&xfm, config, bound, dist, link.rank, h, offset, rows, dtype, s);
                defer _ = mlx.mlx_array_free(wire_out);
                const sent = try link.send(wire_out, link.nextRank());
                defer _ = mlx.mlx_array_free(sent);
                try evalOne(sent);
                off += rows;
                forwards += 1;
                if (m[1] * m[2] > 1 or forwards % 256 == 0) log.info("[dist] worker rank {d}: forward {d}: {d}x{d} rows, now at {d} tokens\n", .{ link.rank, forwards, m[1], m[2], off });
            },
            OP_PIPE_PREFILL => {
                if (m[1] != 1 or m[2] <= 0 or m[4] < 0 or m[5] < 0) return error.DistBadMessage;
                const dtype = std.enums.fromInt(mlx.mlx_dtype, m[3]) orelse return error.DistBadMessage;
                const start_offset: usize = @as(usize, @intCast(m[4])) | (@as(usize, @intCast(m[5])) << 31);
                const PluginStage = struct {
                    xfm: *@TypeOf(xfm),
                    config: *const model_mod.ModelConfig,
                    bound: @TypeOf(bound),
                    dist: *const abi.DistHooks,
                    rank: u32,
                    cache_layers: u32,
                    off: *usize,
                    dtype: mlx.mlx_dtype,
                    stream: mlx.mlx_stream,

                    fn begin(st: *@This(), off0: usize) !void {
                        if (off0 == 0) {
                            try resetState(st.xfm, st.cache_layers, st.off);
                        } else if (off0 != st.off.*) {
                            log.err("[dist] worker rank {d}: pipelined prefill at {d} but holds {d} tokens\n", .{ st.rank, off0, st.off.* });
                            return error.DistPeerDiverged;
                        }
                    }
                    fn offset(st: *const @This()) usize {
                        return st.off.*;
                    }
                    fn forward(st: *@This(), h: mlx.mlx_array, off_now: usize, rows: u32) !mlx.mlx_array {
                        const wire_out = try runStage(st.xfm, st.config, st.bound, st.dist, st.rank, h, off_now, rows, st.dtype, st.stream);
                        errdefer _ = mlx.mlx_array_free(wire_out);
                        try evalWorkerChunk(wire_out, &st.xfm.cache, st.xfm.ssm_entries);
                        return wire_out;
                    }
                    fn afterChunk(st: *@This(), rows: u32) void {
                        st.off.* += rows;
                        _ = mlx.mlx_clear_cache();
                    }
                    fn dropSlot(st: *@This()) !void {
                        try resetState(st.xfm, st.cache_layers, st.off);
                        _ = mlx.mlx_clear_cache();
                    }
                };
                var stage: PluginStage = .{
                    .xfm = &xfm,
                    .config = config,
                    .bound = bound,
                    .dist = dist,
                    .rank = link.rank,
                    .cache_layers = cache_layers,
                    .off = &off,
                    .dtype = dtype,
                    .stream = s,
                };
                const expected_hidden = std.math.cast(c_int, config.hidden_size) orelse return error.DistBadMessage;
                const limits = workerPipeLimits(config, expected_hidden);
                const transport: LinkPipeTransport = .{ .link = link };
                const chunks = try pipeWorkerLoop(link.rank, link.size, m[1], m[2], dtype, start_offset, limits, transport, &stage);
                forwards += chunks;
                log.info("[dist] worker rank {d}: pipelined prefill finished ({d} chunks, now at {d} tokens)\n", .{ link.rank, chunks, off });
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

/// Host (rank 0): broadcasts one lockstep tensor-parallel plugin forward step to every worker rank (`1..size-1`).
pub fn broadcastPluginTpStep(self: *Peer, mode: abi.Mode, logits: abi.Logits, pos: usize, tokens: []const u32) !void {
    if (!self.ready) try self.awaitReady();
    if (tokens.len == 0) return error.DistBadMessage;
    const rows_i32 = std.math.cast(i32, tokens.len) orelse return error.DistBadMessage;
    const tok0: i32 = if (tokens.len == 1) @intCast(tokens[0]) else 0;
    sendAll(&self.link, .{
        OP_PLUGIN_TP,
        rows_i32,
        @intCast(pos & 0x7fffffff),
        @intCast(pos >> 31),
        @intFromEnum(mode),
        tok0,
        @intFromEnum(logits),
        0,
    });
    if (tokens.len > 1) {
        const a = mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{@intCast(tokens.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(a);
        for (1..self.link.size) |r| try sendNow(&self.link, a, @intCast(r));
    }
    self.exchanges += 1;
}

/// Worker (`rank > 0`): loads a tensor-sharded `ModelTable.dist` plugin and runs lockstep forwards on `OP_PLUGIN_TP`.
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
    log.info("[dist] worker rank {d} ready ({d} MiB resident, tensor 1/{d})\n", .{ link.rank, active >> 20, link.size });

    var tok_buf: std.ArrayList(u32) = .empty;
    defer tok_buf.deinit(allocator);
    var off: usize = 0;
    var forwards: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        switch (m[0]) {
            OP_STOP => break,
            OP_RELEASE => return true,
            OP_PLUGIN_TP => {
                if (m[1] <= 0 or m[2] < 0 or m[3] < 0) return error.DistBadMessage;
                const rows: u32 = @intCast(m[1]);
                const pos: usize = @as(usize, @intCast(m[2])) | (@as(usize, @intCast(m[3])) << 31);
                const pos_u32 = std.math.cast(u32, pos) orelse return error.DistBadMessage;
                const mode = std.enums.fromInt(abi.Mode, m[4]) orelse return error.DistBadMessage;
                const logits_mode = std.enums.fromInt(abi.Logits, m[6]) orelse return error.DistBadMessage;

                tok_buf.clearRetainingCapacity();
                try tok_buf.resize(allocator, rows);
                if (rows == 1) {
                    if (m[5] < 0) return error.DistBadMessage;
                    tok_buf.items[0] = @intCast(m[5]);
                } else {
                    const id_arr = try recvNow(link, &.{@intCast(rows)}, .int32, 0);
                    defer _ = mlx.mlx_array_free(id_arr);
                    const raw_ids = mlx.mlx_array_data_int32(id_arr) orelse return error.DistBadMessage;
                    for (0..rows) |i| tok_buf.items[i] = @intCast(raw_ids[i]);
                }

                if (pos == 0) {
                    try xfm.cache.reinit(cache_layers, xfm.cache.config);
                    if (xfm.ssm_entries) |entries| for (entries) |*e| {
                        Loaded.freeEntry(e);
                        e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
                    };
                    off = 0;
                } else if (pos < off) {
                    try xfm.cache.truncate(pos, s);
                    off = pos;
                } else if (pos > off) {
                    log.err("[dist] tensor forward at {d} but worker rank {d} holds {d} tokens\n", .{ pos, link.rank, off });
                    return error.DistPeerDiverged;
                }

                var slot: cache_ops.Slot = .{ .kv = &xfm.cache, .ssm = xfm.ssm_entries orelse &.{} };
                const handles = [_]abi.Handle{slot.handle()};
                const slot_ids = [_]u32{0};
                const positions = [_]u32{pos_u32};
                const f: abi.Forward = .{
                    .mode = mode,
                    .logits = logits_mode,
                    .want_hidden = logits_mode == .none,
                    .rows = rows,
                    .tokens = .of(tok_buf.items),
                    .slots = .of(&slot_ids),
                    .positions = .of(&positions),
                    .caches = .of(&handles),
                    .cache_ops = &cache_ops.ops,
                    .eval_every = plugin_driver.evalEvery(config, bound.positions, rows, pos + rows, xfm.cache.config.scheme != .off),
                };
                var out: abi.ForwardOut = .{};
                const v = bound.table.forward(bound.model, &f, &out);
                if (!v.isOk()) {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                    if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                    log.err("[dist] worker rank {d}: tensor forward failed: {s}\n", .{ link.rank, v.why.slice() });
                    return error.PluginForwardFailed;
                }
                defer {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                    if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                }
                if (out.logits.ctx != null) {
                    try evalOne(.{ .ctx = out.logits.ctx });
                } else if (out.hidden.ctx != null) {
                    try evalOne(.{ .ctx = out.hidden.ctx });
                }
                off += rows;
                forwards += 1;
                if (rows > 1 or forwards % 256 == 0) log.info("[dist] worker rank {d}: tensor forward {d}: {d} rows, now at {d} tokens\n", .{ link.rank, forwards, rows, off });
            },
            else => return error.DistBadMessage,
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
    var tp_cfg: model_mod.ModelConfig = .{ .model_type = "toy_tp", .num_hidden_layers = 8, .plugin = &tp_binding };
    var pp_binding: plugin_config.Binding = .{ .table = &Hooks.pipe_table };
    var pp_cfg: model_mod.ModelConfig = .{ .model_type = "toy_pp", .num_hidden_layers = 8, .plugin = &pp_binding };

    const g4: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .tensor, .model = "/m/Toy", .split = null, .size = 4 };
    try groupFits(.tensor, &tp_cfg, 4);
    try std.testing.expectEqual(@as(u64, 200 + 80), shareForRanks(g4, &tp_cfg, 800, &.{ 60, 40, 40, 40 }));
    try std.testing.expectEqual(Shard{ .rank = 0, .size = 4 }, try tensorPlanShard(&tp_cfg, 4));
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
    var sb: [max_ranks]LayerSpan = undefined;
    try std.testing.expectEqual(@as(u64, 24 * gib), shareForRanks(g2, &q, whole, &.{ 64_000, 64_000 }));
    try std.testing.expectEqual(@as(u64, 12 * gib), shareForRanks(g4, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000 }));
    // 48 layers with interval 4 = 12 groups across 8 equal ranks: rank 0 carries embed+lm_head overhead so it takes 1 group (4 layers).
    try std.testing.expectEqual(@as(u64, 4 * gib), shareForRanks(g8, &q, whole, &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000 }));
    const u: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 64, .full_attention_interval = 0 };
    for ([_]struct { g: Group, avail: []const u64 }{
        .{ .g = g2, .avail = &.{ 64_000, 64_000 } },
        .{ .g = g4, .avail = &.{ 64_000, 64_000, 64_000, 64_000 } },
        .{ .g = g8, .avail = &.{ 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000, 64_000 } },
    }) |tc| {
        const sp = try chooseSplitsForConfig(&u, tc.avail, null, &sb);
        // Time-balanced cuts give rank 0 <= equal share to offset embed + lm_head overhead.
        try std.testing.expect(sp[0].len() <= 64 / tc.g.size);
        try std.testing.expectEqual(@as(u64, sp[0].len()) * gib, shareForRanks(tc.g, &u, 64 * gib, tc.avail));
    }
    const q_het = try chooseSplitsForConfig(&q, &.{ 256_000, 128_000, 128_000, 64_000 }, null, &sb);
    try std.testing.expectEqual(@as(u64, q_het[0].len()) * gib, shareForRanks(g4, &q, whole, &.{ 256_000, 128_000, 128_000, 64_000 }));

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

    // Equal and heterogeneous time-balanced splits across N = 2, 4, 8 Macs.
    const gib: u64 = 1 << 30;
    const whole: u64 = 584 * gib;
    const g2: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 2 };
    const g4: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 4 };
    const g8: Group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/Dist64", .split = null, .size = 8 };
    var buf: [max_ranks]LayerSpan = undefined;
    for ([_]struct { g: Group, avail: []const u64 }{
        .{ .g = g2, .avail = &.{ 256_000, 256_000 } },
        .{ .g = g4, .avail = &.{ 256_000, 256_000, 256_000, 256_000 } },
        .{ .g = g8, .avail = &.{ 256_000, 256_000, 256_000, 256_000, 256_000, 256_000, 256_000, 256_000 } },
    }) |tc| {
        const sp = try chooseSplitsForConfig(&cfg, tc.avail, null, &buf);
        try std.testing.expect(sp[0].len() < 64 / tc.g.size);
        try std.testing.expectEqual(@as(u64, @intCast(@as(u128, whole) * sp[0].len() / 64)), shareForRanks(tc.g, &cfg, whole, tc.avail));
    }

    const het_avail = [_]u64{ 512_000, 256_000, 256_000, 128_000 };
    const het_spans = try chooseSplits(64, 0, &het_avail, null, &buf);
    try std.testing.expectEqual(@as(usize, 4), het_spans.len);
    try std.testing.expectEqual(@as(u32, 0), het_spans[0].start);
    try std.testing.expectEqual(@as(u32, 64), het_spans[3].end);
    try std.testing.expect(het_spans[0].len() > het_spans[1].len() and het_spans[1].len() > het_spans[3].len());
    const bal_het = try chooseSplitsForConfig(&cfg, &het_avail, null, &buf);
    try std.testing.expectEqual(@as(u64, @intCast(@as(u128, whole) * bal_het[0].len() / 64)), shareForRanks(g4, &cfg, whole, &het_avail));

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

/// Strict buffer-0 blocking rendezvous channel modeling MLX JACCL `send`/`recv` semantics in tests:
/// `send` blocks until `recv` meets it (and vice versa), with a bounded watchdog timeout so any
/// protocol ordering bug fails as `error.RendezvousDeadlock` instead of hanging the test suite.
fn RendezvousChan(comptime T: type) type {
    return struct {
        const Self = @This();
        mu: std.atomic.Mutex = .unlocked,
        has_val: std.atomic.Value(bool) = .init(false),
        val: T = undefined,
        taken: std.atomic.Value(bool) = .init(false),

        fn lock(self: *Self) void {
            while (!self.mu.tryLock()) std.atomic.spinLoopHint();
        }

        fn send(self: *Self, item: T) !void {
            var waited: u32 = 0;
            while (self.has_val.load(.acquire)) : (waited += 1) {
                if (waited >= 5000) return error.RendezvousDeadlock;
                crt.sleepMs(1);
            }
            self.lock();
            self.val = item;
            self.taken.store(false, .release);
            self.has_val.store(true, .release);
            self.mu.unlock();
            // Strict buffer-0 rendezvous: sender blocks until receiver consumes the item.
            waited = 0;
            while (!self.taken.load(.acquire)) : (waited += 1) {
                if (waited >= 5000) return error.RendezvousDeadlock;
                crt.sleepMs(1);
            }
        }

        fn recv(self: *Self) !T {
            var waited: u32 = 0;
            while (!self.has_val.load(.acquire)) : (waited += 1) {
                if (waited >= 5000) return error.RendezvousDeadlock;
                crt.sleepMs(1);
            }
            self.lock();
            const item = self.val;
            self.has_val.store(false, .release);
            self.taken.store(true, .release);
            self.mu.unlock();
            return item;
        }
    };
}

/// Test payload verifying shape, dtype, eval-before-send invariant, and exact cumulative layer transform.
const MockPipePayload = struct {
    rows: c_int,
    hidden: c_int,
    dtype: mlx.mlx_dtype,
    evaluated: bool = false,
    /// Deterministic running hash/value transformed by each stage's layers and KV state.
    acc: u64,
};

/// Multi-rank in-memory JACCL ring simulator backed by strict buffer-0 rendezvous channels.
const MockPipeRing = struct {
    size: u32,
    ctrl: [max_ranks]RendezvousChan(Msg) = @splat(.{}),
    ring_msg: [max_ranks]RendezvousChan(Msg) = @splat(.{}),
    ring_data: [max_ranks]RendezvousChan(MockPipePayload) = @splat(.{}),
    control_sent: std.atomic.Value(u32) = .init(0),
    active_compute: std.atomic.Value(u32) = .init(0),
    peak_compute: std.atomic.Value(u32) = .init(0),
    stage_delay_ms: u32 = 0,

    fn endpoint(self: *MockPipeRing, rank: u32) MockPipeEndpoint {
        return .{ .ring = self, .rank = rank };
    }

    fn noteComputeEnter(self: *MockPipeRing) void {
        const now = self.active_compute.fetchAdd(1, .acq_rel) + 1;
        var prev = self.peak_compute.load(.acquire);
        while (now > prev) {
            if (self.peak_compute.cmpxchgWeak(prev, now, .acq_rel, .acquire)) |cur| {
                prev = cur;
            } else break;
        }
    }

    fn noteComputeExit(self: *MockPipeRing) void {
        _ = self.active_compute.fetchSub(1, .acq_rel);
    }
};

const MockPipeEndpoint = struct {
    ring: *MockPipeRing,
    rank: u32,

    fn sendControl(self: MockPipeEndpoint, m: Msg, dst: u32) !void {
        _ = self.ring.control_sent.fetchAdd(1, .acq_rel);
        return self.ring.ctrl[dst].send(m);
    }
    fn recvControl(self: MockPipeEndpoint) !Msg {
        return self.ring.ctrl[self.rank].recv();
    }
    fn sendRing(self: MockPipeEndpoint, m: Msg, dst: u32) !void {
        // Channel index is the destination rank for clockwise ring messages (dst == (rank + 1) % size).
        if (dst != ringNext(self.rank, self.ring.size)) return error.DistBadMessage;
        return self.ring.ring_msg[dst].send(m);
    }
    fn recvRing(self: MockPipeEndpoint, src: u32) !Msg {
        if (src != ringPrev(self.rank, self.ring.size)) return error.DistBadMessage;
        return self.ring.ring_msg[self.rank].recv();
    }
    fn evalPayload(_: MockPipeEndpoint, p: *MockPipePayload) !void {
        p.evaluated = true;
    }
    fn sendPayload(self: MockPipeEndpoint, p: *MockPipePayload, dst: u32) !void {
        if (!p.evaluated) return error.UnevaluatedSend;
        if (dst != ringNext(self.rank, self.ring.size)) return error.DistBadMessage;
        return self.ring.ring_data[dst].send(p.*);
    }
    fn recvPayload(self: MockPipeEndpoint, shape: [3]c_int, dtype: mlx.mlx_dtype, src: u32) !*MockPipePayload {
        if (src != ringPrev(self.rank, self.ring.size)) return error.DistBadMessage;
        const got = try self.ring.ring_data[self.rank].recv();
        if (got.rows != shape[1] or got.hidden != shape[2] or got.dtype != dtype) return error.DistBadMessage;
        const heap = try std.heap.page_allocator.create(MockPipePayload);
        heap.* = got;
        return heap;
    }
    fn freePayload(_: MockPipeEndpoint, p: *MockPipePayload) void {
        std.heap.page_allocator.destroy(p);
    }
};

/// Deterministic stage transform over `(acc, kv_state, rank, offset, rows)` used to assert bit-exact parity
/// between synchronous 1-chunk hops and FIFO rendezvous pipelined prefill.
fn mockStageTransform(acc: u64, kv_state: *u64, rank: u32, offset: usize, rows: u32) u64 {
    const mix = acc *% 0x9e3779b97f4a7c15 ^ (@as(u64, rank + 1) *% 0xbf58476d1ce4e5b9) ^ (@as(u64, offset) << 17) ^ rows;
    kv_state.* = (kv_state.* *% 0x94d049bb133111eb) ^ mix;
    return mix ^ kv_state.*;
}

const MockWorkerState = struct {
    ring: *MockPipeRing,
    rank: u32,
    off: usize = 0,
    kv_state: u64 = 0,
    drop_count: std.atomic.Value(u32) = .init(0),
    sessions: std.atomic.Value(u32) = .init(0),
    err: ?anyerror = null,

    fn run(self: *MockWorkerState) void {
        self.serve() catch |e| {
            self.err = e;
        };
    }

    fn serve(self: *MockWorkerState) !void {
        const ep = self.ring.endpoint(self.rank);
        const Stage = struct {
            w: *MockWorkerState,

            fn begin(st: *@This(), off0: usize) !void {
                if (off0 == 0) {
                    st.w.off = 0;
                    st.w.kv_state = 0;
                } else if (off0 != st.w.off) {
                    return error.DistPeerDiverged;
                }
            }
            fn offset(st: *const @This()) usize {
                return st.w.off;
            }
            fn forward(st: *@This(), h_in: *MockPipePayload, off_now: usize, rows: u32) !*MockPipePayload {
                st.w.ring.noteComputeEnter();
                defer st.w.ring.noteComputeExit();
                if (st.w.ring.stage_delay_ms > 0) crt.sleepMs(st.w.ring.stage_delay_ms);
                const out = try std.heap.page_allocator.create(MockPipePayload);
                out.* = .{
                    .rows = h_in.rows,
                    .hidden = h_in.hidden,
                    .dtype = h_in.dtype,
                    .evaluated = true,
                    .acc = mockStageTransform(h_in.acc, &st.w.kv_state, st.w.rank, off_now, rows),
                };
                return out;
            }
            fn afterChunk(st: *@This(), rows: u32) void {
                st.w.off += rows;
            }
            fn dropSlot(st: *@This()) !void {
                st.w.off = 0;
                st.w.kv_state = 0;
                _ = st.w.drop_count.fetchAdd(1, .acq_rel);
            }
        };

        while (true) {
            const m = try ep.recvControl();
            switch (m[0]) {
                OP_STOP => break,
                OP_PIPE_PREFILL => {
                    const dtype = std.enums.fromInt(mlx.mlx_dtype, m[3]) orelse return error.DistBadMessage;
                    const start_off: usize = @as(usize, @intCast(m[4])) | (@as(usize, @intCast(m[5])) << 31);
                    var st: Stage = .{ .w = self };
                    _ = try pipeWorkerLoop(self.rank, self.ring.size, m[1], m[2], dtype, start_off, .{}, ep, &st);
                    _ = self.sessions.fetchAdd(1, .acq_rel);
                },
                OP_FORWARD => {
                    const off0: usize = @as(usize, @intCast(m[3])) | (@as(usize, @intCast(m[4])) << 31);
                    if (off0 == 0) {
                        self.off = 0;
                        self.kv_state = 0;
                    } else if (off0 != self.off) {
                        return error.DistPeerDiverged;
                    }
                    const rows: u32 = @intCast(m[2]);
                    const dtype = std.enums.fromInt(mlx.mlx_dtype, m[6]) orelse return error.DistBadMessage;
                    const h_in = try ep.recvPayload(.{ m[1], m[2], m[5] }, dtype, ringPrev(self.rank, self.ring.size));
                    defer ep.freePayload(h_in);
                    var out: MockPipePayload = .{
                        .rows = h_in.rows,
                        .hidden = h_in.hidden,
                        .dtype = h_in.dtype,
                        .evaluated = true,
                        .acc = mockStageTransform(h_in.acc, &self.kv_state, self.rank, off0, rows),
                    };
                    self.off += rows;
                    try ep.sendPayload(&out, ringNext(self.rank, self.ring.size));
                },
                else => return error.DistBadMessage,
            }
        }
    }
};

fn syncReferenceTransform(size: u32, chunks: []const u32, final_rows: u32) struct { final_acc: u64, decode_acc: u64 } {
    var kvs: [max_ranks]u64 = @splat(0);
    var offset: usize = 0;
    for (chunks) |rows| {
        var acc: u64 = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + rows);
        for (1..size) |r| acc = mockStageTransform(acc, &kvs[r], @intCast(r), offset, rows);
        offset += rows;
    }
    var final_acc: u64 = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + final_rows);
    for (1..size) |r| final_acc = mockStageTransform(final_acc, &kvs[r], @intCast(r), offset, final_rows);
    offset += final_rows;
    var decode_acc: u64 = 0xfeedfacecafebeef ^ offset;
    for (1..size) |r| decode_acc = mockStageTransform(decode_acc, &kvs[r], @intCast(r), offset, 1);
    return .{ .final_acc = final_acc, .decode_acc = decode_acc };
}

test "dist N-rank pipeline: FIFO rendezvous prefill matches synchronous hops across N = 2, 3, 4, 8 ranks" {
    const chunk_sets = [_][]const u32{
        &.{4},
        &.{ 3, 5, 2, 6 },
        &.{ 2, 2, 3, 4, 5, 1, 3, 2 },
    };
    for ([_]u32{ 2, 3, 4, 8 }) |size| {
        var ring: MockPipeRing = .{ .size = size };
        var workers: [max_ranks]MockWorkerState = undefined;
        var threads: [max_ranks]std.Thread = undefined;
        for (1..size) |r| {
            workers[r] = .{ .ring = &ring, .rank = @intCast(r) };
            threads[r] = try std.Thread.spawn(.{}, MockWorkerState.run, .{&workers[r]});
        }
        const host = ring.endpoint(0);

        for (chunk_sets) |chunks| {
            const want = syncReferenceTransform(size, chunks, 1);
            var session: PipeSession = .{};
            var peer_pos: usize = 0;
            var exchanges: u64 = 0;
            var offset: usize = 0;
            // Cache-only prefill micro-chunks (no return traffic).
            for (chunks) |rows| {
                var p: MockPipePayload = .{
                    .rows = @intCast(rows),
                    .hidden = 64,
                    .dtype = .bfloat16,
                    .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + rows),
                };
                try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &p, .{ 1, @intCast(rows), 64 }, .bfloat16, offset, false);
                offset += rows;
            }
            // Final logits span inside the same pipeline session with PIPE_CHUNK_RETURN.
            var final_p: MockPipePayload = .{
                .rows = 1,
                .hidden = 64,
                .dtype = .bfloat16,
                .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + 1),
            };
            try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &final_p, .{ 1, 1, 64 }, .bfloat16, offset, true);
            const got_final = try host.recvPayload(.{ 1, 1, 64 }, .bfloat16, ringPrev(0, size));
            defer host.freePayload(got_final);
            try std.testing.expectEqual(want.final_acc, got_final.acc);
            try pipeHostClose(&session, &peer_pos, size, OP_PIPE_END, host);
            offset += 1;
            try std.testing.expectEqual(offset, peer_pos);
            try std.testing.expectEqual(@as(u64, chunks.len + 1), exchanges);

            // Follow-up synchronous decode step (OP_FORWARD) proves every worker exited back to idle at exact `offset`.
            const dec_hdr: Msg = .{ OP_FORWARD, 1, 1, @intCast(offset & 0x7fffffff), @intCast(offset >> 31), 64, @backingInt(mlx.mlx_dtype.bfloat16), 0 };
            for (1..size) |k| try host.sendControl(dec_hdr, @intCast(k));
            var dec_p: MockPipePayload = .{
                .rows = 1,
                .hidden = 64,
                .dtype = .bfloat16,
                .evaluated = true,
                .acc = 0xfeedfacecafebeef ^ offset,
            };
            try host.sendPayload(&dec_p, ringNext(0, size));
            const got_dec = try host.recvPayload(.{ 1, 1, 64 }, .bfloat16, ringPrev(0, size));
            defer host.freePayload(got_dec);
            try std.testing.expectEqual(want.decode_acc, got_dec.acc);
            for (1..size) |r| try std.testing.expectEqual(offset + 1, workers[r].off);
        }

        for (1..size) |k| try host.sendControl(.{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k));
        for (1..size) |r| {
            threads[r].join();
            try std.testing.expect(workers[r].err == null);
            try std.testing.expectEqual(@as(u32, chunk_sets.len), workers[r].sessions.load(.acquire));
        }
    }
}

test "dist N-rank pipeline: cache-only micro-chunks overlap stages concurrently and match synchronous parity" {
    for ([_]u32{ 2, 4 }) |size| {
        var ring: MockPipeRing = .{ .size = size, .stage_delay_ms = 5 };
        var workers: [max_ranks]MockWorkerState = undefined;
        var threads: [max_ranks]std.Thread = undefined;
        for (1..size) |r| {
            workers[r] = .{ .ring = &ring, .rank = @intCast(r) };
            threads[r] = try std.Thread.spawn(.{}, MockWorkerState.run, .{&workers[r]});
        }
        const host = ring.endpoint(0);

        const chunks = [_]u32{ 4, 3, 5, 2, 4, 6, 3, 2 };
        const want = syncReferenceTransform(size, &chunks, 1);

        var session: PipeSession = .{};
        var peer_pos: usize = 0;
        var exchanges: u64 = 0;
        var offset: usize = 0;
        for (chunks) |rows| {
            // Rank 0 computes its local stage while downstream ranks process earlier cache-only micro-chunks.
            ring.noteComputeEnter();
            crt.sleepMs(ring.stage_delay_ms);
            ring.noteComputeExit();

            var p: MockPipePayload = .{
                .rows = @intCast(rows),
                .hidden = 32,
                .dtype = .bfloat16,
                .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + rows),
            };
            try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &p, .{ 1, @intCast(rows), 32 }, .bfloat16, offset, false);
            offset += rows;
        }
        var final_p: MockPipePayload = .{
            .rows = 1,
            .hidden = 32,
            .dtype = .bfloat16,
            .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + 1),
        };
        try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &final_p, .{ 1, 1, 32 }, .bfloat16, offset, true);
        const got_final = try host.recvPayload(.{ 1, 1, 32 }, .bfloat16, ringPrev(0, size));
        defer host.freePayload(got_final);
        try std.testing.expectEqual(want.final_acc, got_final.acc);
        try pipeHostClose(&session, &peer_pos, size, OP_PIPE_END, host);
        try std.testing.expectEqual(offset + 1, peer_pos);
        try std.testing.expectEqual(@as(u64, chunks.len + 1), exchanges);

        for (1..size) |k| try host.sendControl(.{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k));
        for (1..size) |r| {
            threads[r].join();
            try std.testing.expect(workers[r].err == null);
        }
        // Multiple pipeline stages actually overlapped in parallel.
        const min_overlap: u32 = if (size >= 4) 3 else 2;
        try std.testing.expect(ring.peak_compute.load(.acquire) >= min_overlap);
    }
}

test "dist N-rank pipeline: in-band OP_PIPE_ABORT drops partial state on every rank without hanging and next request succeeds" {
    for ([_]u32{ 2, 3, 4, 8 }) |size| {
        var ring: MockPipeRing = .{ .size = size };
        var workers: [max_ranks]MockWorkerState = undefined;
        var threads: [max_ranks]std.Thread = undefined;
        for (1..size) |r| {
            workers[r] = .{ .ring = &ring, .rank = @intCast(r) };
            threads[r] = try std.Thread.spawn(.{}, MockWorkerState.run, .{&workers[r]});
        }
        const host = ring.endpoint(0);

        // 1. Abort before chunk 0 (session armed, never started): zero wire traffic.
        {
            var session: PipeSession = .{};
            var peer_pos: usize = 0;
            const before = ring.control_sent.load(.acquire);
            try pipeHostClose(&session, &peer_pos, size, OP_PIPE_ABORT, host);
            try std.testing.expectEqual(before, ring.control_sent.load(.acquire));
        }

        // 2. Abort after 1 cache-only chunk (before all stages fill).
        {
            var session: PipeSession = .{};
            var peer_pos: usize = 0;
            var exchanges: u64 = 0;
            var p: MockPipePayload = .{ .rows = 2, .hidden = 64, .dtype = .bfloat16, .acc = 0x4444 };
            try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &p, .{ 1, 2, 64 }, .bfloat16, 0, false);
            try pipeHostClose(&session, &peer_pos, size, OP_PIPE_ABORT, host);
            try std.testing.expectEqual(@as(usize, 0), peer_pos);
            for (1..size) |r| {
                try std.testing.expectEqual(@as(usize, 0), workers[r].off);
                try std.testing.expectEqual(@as(u64, 0), workers[r].kv_state);
                try std.testing.expectEqual(@as(u32, 1), workers[r].drop_count.load(.acquire));
            }
        }

        // 3. Abort mid-prefill with cache-only chunks saturating all N stages.
        {
            var session: PipeSession = .{};
            var peer_pos: usize = 0;
            var exchanges: u64 = 0;
            var offset: usize = 0;
            for (0..size + 1) |k| {
                const rows: u32 = 3;
                var p: MockPipePayload = .{ .rows = 3, .hidden = 64, .dtype = .bfloat16, .acc = 0x5555 ^ k };
                try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &p, .{ 1, 3, 64 }, .bfloat16, offset, false);
                offset += rows;
            }
            try pipeHostClose(&session, &peer_pos, size, OP_PIPE_ABORT, host);
            try std.testing.expectEqual(@as(usize, 0), peer_pos);
            for (1..size) |r| {
                try std.testing.expectEqual(@as(usize, 0), workers[r].off);
                try std.testing.expectEqual(@as(u64, 0), workers[r].kv_state);
                try std.testing.expectEqual(@as(u32, 2), workers[r].drop_count.load(.acquire));
            }
        }

        // 4. Subsequent full pipelined request and follow-up synchronous decode succeed cleanly with exact parity.
        {
            const chunks = [_]u32{ 4, 5, 3 };
            const want = syncReferenceTransform(size, &chunks, 1);
            var session: PipeSession = .{};
            var peer_pos: usize = 0;
            var exchanges: u64 = 0;
            var offset: usize = 0;
            for (chunks) |rows| {
                var p: MockPipePayload = .{
                    .rows = @intCast(rows),
                    .hidden = 64,
                    .dtype = .bfloat16,
                    .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + rows),
                };
                try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &p, .{ 1, @intCast(rows), 64 }, .bfloat16, offset, false);
                offset += rows;
            }
            var final_p: MockPipePayload = .{
                .rows = 1,
                .hidden = 64,
                .dtype = .bfloat16,
                .acc = 0x123456789abcdef0 ^ (@as(u64, offset) *% 31 + 1),
            };
            try pipeHostSubmit(&session, &peer_pos, &exchanges, size, host, &final_p, .{ 1, 1, 64 }, .bfloat16, offset, true);
            const got = try host.recvPayload(.{ 1, 1, 64 }, .bfloat16, ringPrev(0, size));
            defer host.freePayload(got);
            try std.testing.expectEqual(want.final_acc, got.acc);
            try pipeHostClose(&session, &peer_pos, size, OP_PIPE_END, host);
            offset += 1;

            const dec_hdr: Msg = .{ OP_FORWARD, 1, 1, @intCast(offset & 0x7fffffff), @intCast(offset >> 31), 64, @backingInt(mlx.mlx_dtype.bfloat16), 0 };
            for (1..size) |k| try host.sendControl(dec_hdr, @intCast(k));
            var dec_p: MockPipePayload = .{
                .rows = 1,
                .hidden = 64,
                .dtype = .bfloat16,
                .evaluated = true,
                .acc = 0xfeedfacecafebeef ^ offset,
            };
            try host.sendPayload(&dec_p, ringNext(0, size));
            const got_dec = try host.recvPayload(.{ 1, 1, 64 }, .bfloat16, ringPrev(0, size));
            defer host.freePayload(got_dec);
            try std.testing.expectEqual(want.decode_acc, got_dec.acc);
        }

        for (1..size) |k| try host.sendControl(.{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k));
        for (1..size) |r| {
            threads[r].join();
            try std.testing.expect(workers[r].err == null);
        }
    }
}

test "dist N-rank: chooseBalancedSplits balances rank-0 overhead, unequal layer weights, and host memory headroom" {
    var buf: [max_ranks]LayerSpan = undefined;

    // 1. Equal memory + rank-0 embed/lm_head overhead: rank 0 takes fewer layers than workers, lowering bottleneck cost.
    {
        const spans = try chooseBalancedSplits(64, 0, &.{ 256_000, 256_000, 256_000, 256_000 }, null, .{
            .rank0_overhead = 2.5,
            .layer_mem_mib = 1000,
            .rank0_mem_overhead_mib = 4000,
        }, &buf);
        try std.testing.expectEqual(@as(usize, 4), spans.len);
        try std.testing.expect(spans[0].len() < 16);
        try std.testing.expectEqual(@as(u32, 14), spans[0].len());
        var max_cost: f64 = 0;
        for (spans, 0..) |sp, r| {
            const c = @as(f64, @floatFromInt(sp.len())) + (if (r == 0) @as(f64, 2.5) else 0.0);
            max_cost = @max(max_cost, c);
        }
        try std.testing.expect(max_cost <= 17.0 + 1e-6); // vs 18.5 for naive [16,16,16,16]
    }

    // 2. Unequal per-layer compute weights (8 heavy dense layers of weight 2.0 + 24 light layers of weight 1.0 = total 40.0).
    {
        var weights: [32]f64 = undefined;
        for (0..8) |i| weights[i] = 2.0;
        for (8..32) |i| weights[i] = 1.0;
        const spans = try chooseBalancedSplits(32, 0, &.{ 128_000, 128_000 }, null, .{
            .rank0_overhead = 0,
            .layer_weights = &weights,
        }, &buf);
        // Optimal cut at layer 12 gives weight 8*2 + 4*1 = 20 on rank 0 and 20*1 = 20 on rank 1.
        try std.testing.expectEqual(@as(u32, 12), spans[0].len());
        try std.testing.expectEqual(@as(u32, 20), spans[1].len());
    }

    // 3. Heterogeneous memory with ample RAM: balances time instead of skewing to the largest host.
    {
        const avail = [_]u64{ 400_000, 300_000, 300_000, 200_000 };
        const spans = try chooseBalancedSplits(64, 0, &avail, null, .{
            .rank0_overhead = 1.5,
            .layer_mem_mib = 1800, // 64 * 1.8 GiB = ~115 GiB total; every host fits >= 17 layers
            .rank0_mem_overhead_mib = 4000,
        }, &buf);
        try std.testing.expectEqual(@as(u32, 15), spans[0].len());
        for (spans[1..]) |sp| try std.testing.expect(sp.len() >= 16 and sp.len() <= 17);
    }

    // 4. Heterogeneous memory with tight RAM on rank 3: caps rank 3 within 85% headroom while balancing ranks 0..2.
    {
        const avail = [_]u64{ 512_000, 256_000, 256_000, 96_000 };
        const spans = try chooseBalancedSplits(64, 0, &avail, null, .{
            .rank0_overhead = 1.5,
            .layer_mem_mib = 6400, // ~400 GiB model; rank 3 (96 GiB * 0.85 = 81.6 GiB) fits at most 12 layers
            .rank0_mem_overhead_mib = 12_000,
        }, &buf);
        try std.testing.expect(spans[3].len() <= 12);
        try std.testing.expect(spans[0].len() <= 18); // vs 29 under raw memory-proportional
        try std.testing.expectEqual(@as(u32, 64), spans[3].end);
    }

    // 5. Interval alignment and pinned --dist-split first_cut remain strictly respected.
    {
        const spans = try chooseBalancedSplits(48, 4, &.{ 256_000, 256_000, 256_000, 256_000 }, 16, .{
            .rank0_overhead = 2.0,
            .layer_mem_mib = 1000,
        }, &buf);
        try std.testing.expectEqual(@as(u32, 16), spans[0].end);
        for (spans, 0..) |sp, r| {
            if (r > 0) try std.testing.expectEqual(@as(u32, 0), sp.start % 4);
            try std.testing.expect(sp.len() > 0);
        }
        var rem_sum: u32 = 0;
        for (spans[1..]) |sp| {
            try std.testing.expect(sp.len() == 8 or sp.len() == 12);
            rem_sum += sp.len();
        }
        try std.testing.expectEqual(@as(u32, 32), rem_sum);
    }

    // 6. DistHooks.plan advisory is honored when memory-feasible and rejected when a rank would exceed headroom.
    {
        const Adv = struct {
            fn planFn(_: *const abi.Parsed, hosts: u32, out: [*]abi.LayerSpan, cap: u32) callconv(.c) u32 {
                if (hosts != 2 or cap < 2) return 0;
                out[0] = .{ .first = 0, .count = 10 };
                out[1] = .{ .first = 10, .count = 22 };
                return 2;
            }
            fn serveFn(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
                return .ok;
            }
            const hooks: abi.DistHooks = .{ .plan = &planFn, .serve = &serveFn };
            const cache: abi.CacheHooks = .{};
            const weights: abi.WeightHooks = .{};
            const table: abi.ModelTable = .{
                .name = .of("toy_adv"),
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
        };
        var binding: plugin_config.Binding = .{ .table = &Adv.table };
        var cfg: model_mod.ModelConfig = .{
            .model_type = "toy_adv",
            .num_hidden_layers = 32,
            .hidden_size = 8192,
            .intermediate_size = 24576,
            .vocab_size = 151936,
            .quant_bits = 4,
            .plugin = &binding,
        };
        const ample = try chooseSplitsForConfig(&cfg, &.{ 256_000, 256_000 }, null, &buf);
        try std.testing.expectEqual(@as(u32, 10), ample[0].len());
        try std.testing.expectEqual(@as(u32, 22), ample[1].len());
        // Tight rank 1 cannot hold 22 advised layers (~10 GiB), so host falls back to memory-respecting balanced cuts.
        const tight = try chooseSplitsForConfig(&cfg, &.{ 256_000, 4_000 }, null, &buf);
        try std.testing.expect(tight[1].len() < 22);
        try std.testing.expectEqual(@as(u32, 32), tight[1].end);
    }

    // 7. Rejects invalid profile floats and layer_weights without panicking.
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .rank0_overhead = -1.0 }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .rank0_overhead = std.math.inf(f64) }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .layer_mem_mib = -1.0 }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .layer_mem_mib = std.math.inf(f64) }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .rank0_mem_overhead_mib = std.math.inf(f64) }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .rank0_mem_overhead_mib = std.math.nan(f64) }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(8, 0, &.{ 100, 100 }, null, .{ .layer_weights = &.{ 1.0, 1.0 } }, &buf));
    try std.testing.expectError(error.InvalidArgs, chooseBalancedSplits(2, 0, &.{ 100, 100 }, null, .{ .layer_weights = &.{ 1.0, 0.0 } }, &buf));

    // 8. Huge finite rank0_mem_overhead_mib (>= 2^64) and huge avail values (> maxInt(u64)/11) never panic.
    {
        const spans = try chooseBalancedSplits(16, 0, &.{ 10_000, 10_000 }, null, .{
            .rank0_overhead = 1.0,
            .layer_mem_mib = 5_000.0,
            .rank0_mem_overhead_mib = 1.0e30,
        }, &buf);
        try std.testing.expectEqual(@as(u32, 16), spans[1].end);

        const huge_spans = try chooseBalancedSplits(16, 0, &.{ std.math.maxInt(u64), std.math.maxInt(u64) / 2 }, null, .{
            .rank0_overhead = 1.0,
            .layer_mem_mib = 0,
        }, &buf);
        try std.testing.expectEqual(@as(u32, 16), huge_spans[1].end);
    }

    // 9. Sliding-window config with sliding_window_pattern == 0 does not divide by zero in splitProfileFor.
    {
        var wbuf: [max_balanced_layers]f64 = undefined;
        const sw_cfg: model_mod.ModelConfig = .{
            .num_hidden_layers = 8,
            .hidden_size = 1024,
            .vocab_size = 32000,
            .has_sliding_window = true,
            .has_explicit_layer_types = false,
            .sliding_window_pattern = 0,
        };
        const prof = splitProfileFor(&sw_cfg, &wbuf);
        try std.testing.expect(prof.rank0_overhead >= 0.5);
    }

    // 10. Outside ModelTable.dist MoE plugin via plugin_config.modelConfig() (num_experts == 0) caps skewed hosts
    //     by memory share instead of underestimating layer memory, and rejects an OOM-inducing DistHooks.plan advisory.
    {
        const MoeAdv = struct {
            fn planFn(_: *const abi.Parsed, hosts: u32, out: [*]abi.LayerSpan, cap: u32) callconv(.c) u32 {
                if (hosts != 4 or cap < 4) return 0;
                out[0] = .{ .first = 0, .count = 15 };
                out[1] = .{ .first = 15, .count = 16 };
                out[2] = .{ .first = 31, .count = 16 };
                out[3] = .{ .first = 47, .count = 17 };
                return 4;
            }
            fn serveFn(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
                return .ok;
            }
            const hooks: abi.DistHooks = .{ .plan = &planFn, .serve = &serveFn };
            const cache: abi.CacheHooks = .{};
            const weights: abi.WeightHooks = .{};
            const table: abi.ModelTable = .{
                .name = .of("outside_moe"),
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
        };
        var parsed: abi.Parsed = .{};
        parsed.shell.model_type = .of("outside_moe");
        parsed.shell.num_hidden_layers = 64;
        parsed.shell.hidden_size = 7168;
        parsed.shell.intermediate_size = 0;
        parsed.shell.moe_intermediate_size = 2048;
        parsed.shell.num_experts_per_tok = 8;
        parsed.shell.vocab_size = 129280;
        parsed.shell.quant = .{ .bits = 4, .group_size = 64, .mode = .affine };
        var binding: plugin_config.Binding = .{ .table = &MoeAdv.table, .parsed = parsed };
        var cfg = plugin_config.modelConfig(&parsed);
        cfg.plugin = &binding;

        var wbuf: [max_balanced_layers]f64 = undefined;
        const prof = splitProfileFor(&cfg, &wbuf);
        try std.testing.expectEqual(@as(f64, 0.0), prof.layer_mem_mib);
        try std.testing.expect(prof.rank0_overhead >= 0.5);

        const avail = [_]u64{ 512_000, 256_000, 256_000, 96_000 };
        const spans = try chooseSplitsForConfig(&cfg, &avail, null, &buf);
        try std.testing.expectEqual(@as(usize, 4), spans.len);
        // Advisory assigning 17 layers to 96 GiB rank 3 is rejected; memory-share cap keeps rank 3 <= 6 layers.
        try std.testing.expect(spans[3].len() <= 6);
        try std.testing.expectEqual(@as(u32, 64), spans[3].end);
    }
}

test "dist N-rank pipeline: pipeHostSubmit rejects mid-session offset 0 without poisoning workers and LinkWait unblocks watchWorker" {
    // 1. Mid-session offset == 0 is refused before wire send, and OP_PIPE_ABORT still recovers all ranks cleanly.
    {
        var ring: MockPipeRing = .{ .size = 4 };
        var workers: [max_ranks]MockWorkerState = undefined;
        var threads: [max_ranks]std.Thread = undefined;
        for (1..4) |r| {
            workers[r] = .{ .ring = &ring, .rank = @intCast(r) };
            threads[r] = try std.Thread.spawn(.{}, MockWorkerState.run, .{&workers[r]});
        }
        const host = ring.endpoint(0);

        var session: PipeSession = .{};
        var peer_pos: usize = 0;
        var exchanges: u64 = 0;
        var p0: MockPipePayload = .{ .rows = 4, .hidden = 64, .dtype = .bfloat16, .acc = 0x1111 };
        try pipeHostSubmit(&session, &peer_pos, &exchanges, 4, host, &p0, .{ 1, 4, 64 }, .bfloat16, 0, false);

        var p_bad: MockPipePayload = .{ .rows = 2, .hidden = 64, .dtype = .bfloat16, .acc = 0x2222 };
        try std.testing.expectError(
            error.DistPeerDiverged,
            pipeHostSubmit(&session, &peer_pos, &exchanges, 4, host, &p_bad, .{ 1, 2, 64 }, .bfloat16, 0, false),
        );
        try std.testing.expectEqual(@as(usize, 4), peer_pos);
        try std.testing.expectEqual(@as(u64, 1), exchanges);

        try pipeHostClose(&session, &peer_pos, 4, OP_PIPE_ABORT, host);
        try std.testing.expectEqual(@as(usize, 0), peer_pos);
        for (1..4) |k| try host.sendControl(.{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, @intCast(k));
        for (1..4) |r| {
            threads[r].join();
            try std.testing.expect(workers[r].err == null);
            try std.testing.expectEqual(@as(u32, 1), workers[r].drop_count.load(.acquire));
        }
    }

    // 2. Rejected OP_PIPE_ACK (wrong opcode or mismatched close op) fails pipeHostClose cleanly.
    {
        const BadAckTransport = struct {
            ack: Msg,
            fn sendRing(_: @This(), _: Msg, _: u32) !void {}
            fn recvRing(self: @This(), _: u32) !Msg {
                return self.ack;
            }
        };
        var session: PipeSession = .{ .started = true };
        var peer_pos: usize = 8;
        try std.testing.expectError(
            error.DistBadMessage,
            pipeHostClose(&session, &peer_pos, 4, OP_PIPE_END, BadAckTransport{ .ack = .{ OP_PIPE_ACK, OP_PIPE_ABORT, 0, 0, 0, 0, 0, 0 } }),
        );
        try std.testing.expectError(
            error.DistBadMessage,
            pipeHostClose(&session, &peer_pos, 4, OP_PIPE_ABORT, BadAckTransport{ .ack = .{ OP_STOP, OP_PIPE_ABORT, 0, 0, 0, 0, 0, 0 } }),
        );
    }

    // 3. LinkWait (used by sendBlocking/sendNow/sendRingMsg/recvRingMsg/queuedRecv) unblocks a 2-Mac pipeline watcher.
    {
        try std.testing.expect(exitWaitsForRecv(2, .pipeline));
        try std.testing.expect(!LinkWait.anyActive());
        var unblocked = std.atomic.Value(bool).init(false);
        const Watcher = struct {
            fn run(flag: *std.atomic.Value(bool)) void {
                while (exitWaitsForRecv(2, .pipeline) and !LinkWait.anyActive()) crt.sleepMs(1);
                flag.store(true, .release);
            }
        };
        const th = try std.Thread.spawn(.{}, Watcher.run, .{&unblocked});
        crt.sleepMs(5);
        try std.testing.expect(!unblocked.load(.acquire));
        {
            const wait = LinkWait.enter();
            defer wait.exit();
            th.join();
        }
        try std.testing.expect(unblocked.load(.acquire));
        try std.testing.expect(!LinkWait.anyActive());
    }
}

test "dist N-rank pipeline: pipeWorkerLoop rejects oversized rows, context overrun, byte overflow, and bad hidden before recvPayload" {
    const RejectTransport = struct {
        cmd: Msg,
        recv_payload_calls: u32 = 0,
        send_calls: u32 = 0,

        fn recvRing(self: *@This(), _: u32) !Msg {
            return self.cmd;
        }
        fn sendRing(self: *@This(), _: Msg, _: u32) !void {
            self.send_calls += 1;
        }
        fn recvPayload(self: *@This(), _: [3]c_int, _: mlx.mlx_dtype, _: u32) !u8 {
            self.recv_payload_calls += 1;
            return 0;
        }
        fn sendPayload(self: *@This(), _: u8, _: u32) !void {
            self.send_calls += 1;
        }
        fn freePayload(_: *@This(), _: u8) void {}
    };
    const NoopStage = struct {
        off: usize = 0,
        forward_calls: u32 = 0,

        fn begin(self: *@This(), off0: usize) !void {
            self.off = off0;
        }
        fn offset(self: *const @This()) usize {
            return self.off;
        }
        fn forward(self: *@This(), _: u8, _: usize, _: u32) !u8 {
            self.forward_calls += 1;
            return 0;
        }
        fn afterChunk(self: *@This(), rows: u32) void {
            self.off += rows;
        }
        fn dropSlot(self: *@This()) !void {
            self.off = 0;
        }
    };

    const limits: PipeChunkLimits = .{
        .max_rows = 16,
        .max_context = 32,
        .max_bytes = 1024,
        .expected_hidden = 64,
    };

    const Case = struct {
        batch: c_int = 1,
        hidden: c_int = 64,
        dtype: mlx.mlx_dtype = .bfloat16,
        start_off: usize = 0,
        cmd: Msg,
    };
    const cases = [_]Case{
        // Exceeds local max_rows (17 > 16) at valid current offset 0.
        .{ .cmd = .{ OP_PIPE_CHUNK, 17, 0, 0, 0, 0, 0, 0 } },
        // Exceeds remaining context (offset 24 + rows 10 = 34 > max_context 32).
        .{ .start_off = 24, .cmd = .{ OP_PIPE_CHUNK, 10, 24, 0, 0, 0, 0, 0 } },
        // Exceeds checked byte budget (1 * 12 * 64 * 2 = 1536 > 1024) even though rows <= max_rows and offset+rows <= max_context.
        .{ .cmd = .{ OP_PIPE_CHUNK, 12, 0, 0, 0, 0, 0, 0 } },
        // Unknown flag bits in cmd[4].
        .{ .cmd = .{ OP_PIPE_CHUNK, 2, 0, 0, 0x10, 0, 0, 0 } },
        // Hidden dim mismatch against local model expectation.
        .{ .hidden = 128, .cmd = .{ OP_PIPE_CHUNK, 2, 0, 0, 0, 0, 0, 0 } },
        // Start offset already past max_context.
        .{ .start_off = 33, .cmd = .{ OP_PIPE_CHUNK, 1, 33, 0, 0, 0, 0, 0 } },
        // Non-unit batch refused on single-slot v1 pipeline.
        .{ .batch = 2, .cmd = .{ OP_PIPE_CHUNK, 2, 0, 0, 0, 0, 0, 0 } },
    };

    for (cases) |tc| {
        var tr: RejectTransport = .{ .cmd = tc.cmd };
        var st: NoopStage = .{};
        try std.testing.expectError(
            error.DistBadMessage,
            pipeWorkerLoop(1, 4, tc.batch, tc.hidden, tc.dtype, tc.start_off, limits, &tr, &st),
        );
        try std.testing.expectEqual(@as(u32, 0), tr.recv_payload_calls);
        try std.testing.expectEqual(@as(u32, 0), tr.send_calls);
        try std.testing.expectEqual(@as(u32, 0), st.forward_calls);
    }

    // Checked arithmetic rejects huge byte counts and usize offset+rows overflow before any allocation.
    try std.testing.expectError(error.DistBadMessage, validatePipeChunk(1, std.math.maxInt(i32), std.math.maxInt(c_int), .float64, 0, 0, .{
        .max_rows = std.math.maxInt(u32),
        .max_context = std.math.maxInt(usize),
        .max_bytes = 512 * 1024 * 1024,
    }));
    try std.testing.expectError(error.DistBadMessage, validatePipeChunk(1, 8, 64, .bfloat16, std.math.maxInt(usize) - 2, 0, .{
        .max_rows = 16,
        .max_context = std.math.maxInt(usize),
        .max_bytes = 512 * 1024 * 1024,
    }));
}
