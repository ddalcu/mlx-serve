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
const dist_cut = @import("../../../sdk/weights/dist_cut.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const status = @import("../../../host/status.zig");
const Qwen4Trunk = @import("../../../plugins/qwen4_exp/trunk.zig").Trunk;
const Transformer = @import("../transformer.zig").Transformer;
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
const ablation_req = @import("../../../sdk/request/ablation.zig");
const max_strength = ablation_req.max_strength;
const cache_ops = @import("../kv/cache_ops.zig");
const plugin_config = @import("../plugin/config.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");
const fit_key = @import("../plugin/fit_key.zig");
const tensor_prefix = @import("tensor_prefix.zig");
const tensor_head = @import("tensor_head.zig");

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

/// An IPv4 network, both words as they sit on the wire.
const Subnet = struct {
    addr: u32,
    mask: u32,

    fn has(s: Subnet, ip4: [4]u8) bool {
        return (@as(u32, @bitCast(ip4)) ^ s.addr) & s.mask == 0;
    }
};

const IfAddrs = extern struct {
    next: ?*const IfAddrs,
    name: [*:0]const u8,
    flags: c_uint,
    addr: ?*const std.posix.sockaddr,
    netmask: ?*const std.posix.sockaddr,
    dstaddr: ?*const std.posix.sockaddr,
    data: ?*anyopaque,
};
extern "c" fn getifaddrs(list: *?*IfAddrs) c_int;
extern "c" fn freeifaddrs(list: ?*IfAddrs) void;

/// The address in an AF_INET `sockaddr`, or in a netmask, which macOS may cut short of its zero bytes.
fn ipv4Word(sa: *const std.posix.sockaddr) u32 {
    const raw: [*]const u8 = @ptrCast(sa);
    var ip: [4]u8 = @splat(0);
    for (&ip, 4..) |*b, i| if (i < sa.len) {
        b.* = raw[i];
    };
    return @bitCast(ip);
}

/// The networks a bell may come from past a pair, where rank 0 listens on every address: each cable port
/// `--device` names, and the network of the coordinator address it was given. A worker dials over one of
/// these; a host elsewhere on the LAN does not, and gets no rank.
fn bellSubnets(cfg: Config, out: []Subnet) ![]const Subnet {
    const given: u32 = @bitCast((try parseCoordinator(cfg.coordinator)).ip4);
    var lb: [max_ranks][]const u8 = undefined;
    const devices = try deviceList(cfg, &lb);
    var list: ?*IfAddrs = null;
    if (getifaddrs(&list) != 0) return error.DistNoBell;
    defer freeifaddrs(list);
    var n: usize = 0;
    var next: ?*const IfAddrs = list;
    while (next) |i| : (next = i.next) {
        const sa = i.addr orelse continue;
        const mask = i.netmask orelse continue;
        if (sa.family != std.posix.AF.INET or n == out.len) continue;
        const addr = ipv4Word(sa);
        if (addr != given and !namesPort(devices, std.mem.span(i.name))) continue;
        const m = ipv4Word(mask);
        if (m == 0) continue;
        out[n] = .{ .addr = addr, .mask = m };
        n += 1;
    }
    return out[0..n];
}

/// Whether `--device`'s ports include the network interface `name` (`rdma_en3` is `en3`'s).
fn namesPort(devices: []const []const u8, name: []const u8) bool {
    for (devices) |entry| {
        var it = std.mem.splitScalar(u8, entry, '+');
        while (it.next()) |raw| {
            const port = std.mem.trim(u8, raw, " ");
            if (std.mem.startsWith(u8, port, "rdma_") and std.mem.eql(u8, port["rdma_".len..], name)) return true;
        }
    }
    return false;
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
        var subnet_buf: [32]Subnet = undefined;
        const allowed: ?[]const Subnet = if (cfg.rank == 0 and cfg.size > 2) try bellSubnets(cfg, &subnet_buf) else null;
        var rv: Rendezvous = .{ .listener = if (cfg.rank == 0) Bell.listen(coord, cfg.size - 1) else Bell.none, .size = cfg.size, .allowed = allowed };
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
            if (missing.len > 0) log.warn("[dist] no bell connection: the worker waits on the RDMA link, one core busy. A link failure may require restarting both ranks manually.\n", .{});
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

    /// One worker's connection, its address and the rank it names, or null when none came within `ms`. A
    /// caller outside `allowed` (null: any) is closed at once, so it holds up no worker.
    fn acceptRank(listener: std.c.fd_t, ms: i32, allowed: ?[]const Subnet) ?struct { rank: u32, bell: Bell, ip4: [4]u8 } {
        if (listener == none) return null;
        var fds = [_]std.posix.pollfd{.{ .fd = listener, .events = std.posix.POLL.IN, .revents = 0 }};
        if ((std.posix.poll(&fds, ms) catch return null) == 0) return null;
        var sa: std.posix.sockaddr.in = undefined;
        var sa_len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
        const fd = std.c.accept(listener, @ptrCast(&sa), &sa_len);
        if (fd < 0) return null;
        const ip4: [4]u8 = @bitCast(sa.addr);
        if (allowed) |nets| {
            for (nets) |net| {
                if (net.has(ip4)) break;
            } else {
                log.warn("[dist] a bell from {d}.{d}.{d}.{d} is on no cable of --device nor the coordinator's network; closed\n", .{ ip4[0], ip4[1], ip4[2], ip4[3] });
                _ = std.c.close(fd);
                return null;
            }
        }
        const b: Bell = .{ .fd = noDelay(fd) };
        var rb = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        var rank: [1]u8 = undefined;
        if ((std.posix.poll(&rb, 2000) catch 0) == 0 or (if (b.readAll(&rank)) |_| false else |_| true)) {
            _ = std.c.close(fd);
            return null;
        }
        return .{ .rank = rank[0], .bell = b, .ip4 = ip4 };
    }

    /// Whether the peer has closed or errored, without waiting.
    fn gone(b: Bell) bool {
        var x: [1]u8 = undefined;
        const n = std.c.recv(b.fd, &x, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
        return n == 0 or (n < 0 and std.c._errno().* != @backingInt(std.c.E.AGAIN));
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
            // A peek keeps returning the queued ring when the inference thread is stuck in a send.
            if (fds[0].revents & std.posix.POLL.HUP != 0) return true;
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
/// restarted worker's replacing the one before it, until stopped. A live rank is never taken by another host.
const Rendezvous = struct {
    listener: std.c.fd_t,
    size: u32,
    /// Where a bell may come from; null: anywhere the listener is reached.
    allowed: ?[]const Subnet = null,
    bells: [max_ranks]Bell = @splat(.{}),
    /// Each filed bell's address.
    from: [max_ranks][4]u8 = undefined,
    mu: std.atomic.Mutex = .unlocked,
    stop: std.atomic.Value(bool) = .init(false),

    fn lock(self: *Rendezvous) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn run(self: *Rendezvous) void {
        while (!self.stop.load(.acquire)) {
            const got = Bell.acceptRank(self.listener, 100, self.allowed) orelse continue;
            if (got.rank == 0 or got.rank >= self.size) {
                log.warn("[dist] a bell named rank {d} of a {d}-Mac group; closed\n", .{ got.rank, self.size });
                _ = std.c.close(got.bell.fd);
                continue;
            }
            self.lock();
            defer self.mu.unlock();
            const old = self.bells[got.rank];
            if (old.open() and !std.mem.eql(u8, &self.from[got.rank], &got.ip4) and !old.gone()) {
                log.warn("[dist] a second Mac named rank {d}, which is connected; closed\n", .{got.rank});
                _ = std.c.close(got.bell.fd);
                continue;
            }
            if (old.open()) _ = std.c.close(old.fd);
            self.bells[got.rank] = got.bell;
            self.from[got.rank] = got.ip4;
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
const WIRE_ID = @import("build_options").wire_id;
pub const Msg = wire.Msg;
pub const OP_FORWARD = wire.op("forward");
pub const OP_STOP = wire.OP_STOP;
pub const OP_H3_JOB = wire.OP_H3_JOB;
pub const OP_H3_STEP = wire.OP_H3_STEP;
pub const OP_H3_END = wire.OP_H3_END;
pub const OP_DSV41 = wire.op("dsv41");
pub const OP_DSV41_TP = wire.op("dsv41_tp");
/// Tensor parallel: one batched step over several states, then the states' positions and ids.
pub const OP_DSV41_TP_BATCH = wire.op("dsv41_tp_batch");
/// Tensor parallel: rank 0 dropped a state; the others drop theirs.
pub const OP_DSV41_TP_FREE = wire.op("dsv41_tp_free");
/// Tensor parallel: what rank 0 did with a prefix-cache snapshot (`dsv41.SnapOp`), for the others' copies.
pub const OP_DSV41_TP_SNAP = wire.op("dsv41_tp_snap");
/// Tensor parallel: a snapshot rank 0 read from disk (`dsv41.tpLoadPlan`'s tensors), the worker's copy of its cache.
pub const OP_DSV41_TP_LOAD = wire.op("dsv41_tp_load");
/// Tensor parallel, a sharded DSpark draft: its states' gens, positions and first tokens (`dsv41.tpWorkerDraft`).
pub const OP_DSV41_TP_DRAFT = wire.op("dsv41_tp_draft");
/// Never sent: what a worker's `recvMsg` returns for a `Bell.pipe_byte` (`dsv41.tpWorkerPipe`).
pub const OP_DSV41_TP_PIPE = wire.op("dsv41_tp_pipe");
/// Tensor parallel: the ablation a state runs under (`dsv41.tpWorkerArm`): rows (-1 = none), sites, its strength's bits
/// and key, then its write and read tables `[max(rows, 1), hidden]`.
pub const OP_DSV41_TP_ARM = wire.op("dsv41_tp_arm");
/// Tensor parallel for a `ModelTable.dist` plugin: one lockstep forward step (rows, pos, mode, logits, tok0/ids), then
/// a prompt step's media rows (`mediaFlags`).
pub const OP_PLUGIN_TP = wire.op("plugin_tp");
pub const OP_PLUGIN_PREFIX = wire.op("plugin_prefix");
pub const OP_PLUGIN_TP_BATCH = wire.op("plugin_tp_batch");
pub const OP_PLUGIN_TP_SELECT = wire.op("plugin_tp_select");
pub const OP_PLUGIN_TP_FREE = wire.op("plugin_tp_free");
/// A native drafter's round on one request or several (`DraftKind`), then what rank 0 kept of it.
pub const OP_PLUGIN_TP_DRAFT = wire.op("plugin_tp_draft");
pub const OP_PLUGIN_TP_COMMIT = wire.op("plugin_tp_commit");
/// The load's suppress mask, once: a worker has no tokenizer to derive it from.
pub const OP_PLUGIN_TP_MASK = wire.op("plugin_tp_mask");
pub const OP_PLUGIN_TP_HEAD = wire.op("plugin_tp_head");
/// The ablation a new generation runs under until its free (`pluginArmHeader`), then `OP_DSV41_TP_ARM`'s two tables.
pub const OP_PLUGIN_TP_ARM = wire.op("plugin_tp_arm");
pub const OP_RELEASE = wire.OP_RELEASE;

comptime {
    if (wire.opcodeCollision(&.{ wire, @This() })) |msg| @compileError(msg);
}

/// `link` as a plugin's split job talks over it (`sdk/util/wire.zig`).
pub fn wireOf(link: *const Link) wire.Link {
    return .{ .ctx = link, .vt = &WireOps.vt, .rank = link.rank, .size = link.size };
}

const WireOps = struct {
    const vt: wire.Link.VTable = .{ .send_op = sendOp_, .recv_op = recvOp_, .send_now = sendNow_, .recv_now = recvNow_, .drop = drop_ };

    fn of(ctx: *const anyopaque) *const Link {
        return @ptrCast(@alignCast(ctx));
    }
    fn sendOp_(ctx: *const anyopaque, m: Msg, dst: u32) anyerror!void {
        return sendMsg(of(ctx), m, dst);
    }
    fn recvOp_(ctx: *const anyopaque, src: u32) anyerror!Msg {
        return recvMsg(of(ctx), src);
    }
    fn sendNow_(ctx: *const anyopaque, x: mlx.mlx_array, dst: u32) anyerror!void {
        return sendNow(of(ctx), x, dst);
    }
    fn recvNow_(ctx: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) anyerror!mlx.mlx_array {
        return recvNow(of(ctx), shape, dtype, src);
    }
    fn drop_(ctx: *const anyopaque) void {
        log.err("[dist] a step failed halfway: ending the workers that wait in it\n", .{});
        endByBell(of(ctx));
    }
};

/// Ends every worker through its bell: one that waits in a collective reads no message.
fn endByBell(link: *const Link) void {
    if (comptime builtin.os.tag == .macos) {
        for (link.bells) |bell| if (bell.open()) {
            _ = std.c.shutdown(bell.fd, 2);
        };
    }
}

/// Next rank clockwise in an N-rank ring (`(rank + 1) % size`; equals `1 - rank` for a pair).
pub fn ringNext(rank: u32, size: u32) u32 {
    return (rank + 1) % size;
}

/// Previous rank counter-clockwise in an N-rank ring (`(rank + size - 1) % size`; equals `1 - rank` for a pair).
pub fn ringPrev(rank: u32, size: u32) u32 {
    return (rank + size - 1) % size;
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
    // Rank 0 waiting on a worker (its READY after a load) counts as a receive: when that worker has left,
    // `watchWorker` ends the wait instead of holding the server until a request's receive begins.
    if (link.rank == 0) _ = cluster().recvs.fetchAdd(1, .acq_rel);
    defer if (link.rank == 0) {
        _ = cluster().recvs.fetchSub(1, .acq_rel);
    };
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

/// `OP_FORWARD`'s header: the hidden rows' shape, the position they start at, their dtype, and whether the last rank
/// sends the result back to rank 0 (field 7: 1 = it does not).
fn forwardHeader(sh: []const c_int, offset: usize, dtype: mlx.mlx_dtype, returns: bool) Msg {
    return .{ OP_FORWARD, sh[0], sh[1], @intCast(offset & 0x7fffffff), @intCast(offset >> 31), sh[2], @backingInt(dtype), @intFromBool(!returns) };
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
        return .{ MAGIC, WIRE_ID, h.avail_mib, h.total_mib, h.name_len, 0, 0, 0 };
    }
    fn parse(m: Msg) !Hello {
        if (m[0] != MAGIC or m[1] != WIRE_ID) return error.DistProtocolMismatch;
        if (m[4] < 0 or m[4] > 64) return error.DistBadMessage;
        return .{ .avail_mib = m[2], .total_mib = m[3], .name_len = m[4] };
    }
};

fn otherWireId(m: Msg) ?i32 {
    return if (m[0] == MAGIC and m[1] != WIRE_ID) m[1] else null;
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
    /// Tensor: every rank holds its part of what drafts, DeepSeek-V4.1's DSpark stages (`Shard.stages`) or a plugin's MTP head.
    stages: bool = false,
    /// DeepSeek-V4.1 tensor: the most rows a rank's fused mxfp4 MoE takes (`InitOpts.tp_moe_rows`), rank 0's cap.
    moe_rows: u8 = 0,
    /// Both ranks must submit the same number of sums in the same order.
    prefill_overlap: bool = false,
    /// Zero keeps the single-cache plugin protocol.
    tensor_slots: u32 = 0,
    /// `Caps.tensor_media` of rank 0's plugin: a worker whose plugin says otherwise declines the plan.
    tensor_media: bool = false,
    /// Rank 0 runs with `--skip-mem-preflight`: a worker loads whatever its own check would say.
    skip_mem_preflight: bool = false,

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
        try sendMsg(link, p.idMsg(id), dst);
    }

    /// The plan's second message: the model's identity, then rank 0's choices for the group.
    fn idMsg(p: Plan, id: u64) Msg {
        const flags = (p.tensor_slots << 3) | (@as(u32, @intFromBool(p.skip_mem_preflight)) << 2) | (@as(u32, @intFromBool(p.tensor_media)) << 1) | @intFromBool(p.prefill_overlap);
        return .{ MAGIC, @bitCast(@as(u32, @truncate(id))), @bitCast(@as(u32, @truncate(id >> 32))), @intFromBool(p.stages), p.sum, @intFromBool(p.head8), p.moe_rows, @bitCast(flags) };
    }

    /// `idMsg` read back into `p`: the identity it names. A cap past this build's fused MoE is refused.
    fn takeIdMsg(p: *Plan, idm: Msg) !u64 {
        if (idm[0] != MAGIC) return error.DistProtocolMismatch;
        if (idm[4] < 0 or idm[4] >= std.enums.values(dsv41_mod.TpSumMode).len) return error.DistBadMessage;
        if (idm[6] < 0 or idm[6] > dsv41_mod.tp_moe_cap) return error.DistBadMessage;
        p.stages = idm[3] != 0;
        p.sum = @intCast(idm[4]);
        p.head8 = idm[5] != 0;
        p.moe_rows = @intCast(idm[6]);
        p.prefill_overlap = idm[7] & 1 != 0;
        p.tensor_media = idm[7] & 2 != 0;
        p.skip_mem_preflight = idm[7] & 4 != 0;
        p.tensor_slots = @as(u32, @bitCast(idm[7])) >> 3;
        return @as(u64, @as(u32, @bitCast(idm[1]))) | @as(u64, @as(u32, @bitCast(idm[2]))) << 32;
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

/// Hash the config (`config.json`, or `params.json` for a raw release) and each weight file's path and original size so a tensor rank can pair with a whole copy.
fn modelIdentity(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !u64 {
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    const limit: std.Io.Limit = .limited(16 * 1024 * 1024);
    const cfg = dir.readFileAlloc(io, "config.json", allocator, limit) catch |err| switch (err) {
        error.FileNotFound => try dir.readFileAlloc(io, "params.json", allocator, limit),
        else => return err,
    };
    defer allocator.free(cfg);
    var id = std.hash.Wyhash.hash(0, cfg);
    var walker = try dir.walk(allocator);
    defer walker.deinit();
    while (try walker.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        const bytes = if (std.mem.endsWith(u8, e.basename, ".safetensors"))
            dist_cut.wholeFileBytes(io, e.dir, e.basename)
        else if (std.mem.endsWith(u8, e.basename, ".bin"))
            (try e.dir.statFile(io, e.basename, .{})).size
        else
            continue;
        // Summed, so the walk's order does not matter.
        id +%= std.hash.Wyhash.hash(bytes, e.path);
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
    prefix_capable: bool = false,
    /// It takes a prompt's state from inside a step (`HostPrefix.fold`).
    folds: bool = false,
    /// Rows mode: this worker's time for one calibration pass.
    calib_us: u64 = 0,
    /// Tensor plugins: what the worker drafts with (`draftWord`).
    drafts: i32 = 0,
    /// The outside plugin the worker loaded (`fit_key.pluginWord`).
    plugin: i32 = 0,

    /// A worker's READY (`readyMsg`).
    pub fn takeReady(r: *Remote, m: Msg) void {
        r.resident_mib = @intCast(@max(m[2], 0));
        r.prefix_capable = m[4] == 1 or m[4] == 2;
        r.folds = m[4] == 2;
        r.drafts = m[6];
        r.plugin = m[3];
    }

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
    /// Each worker by rank (entry 0 unused). A pair's worker is rank 1, which the pipeline wire talks to.
    remotes: [max_ranks]Remote = @splat(.{}),
    /// Set by the first load of `model` (`planFor`), reused by every reload.
    span: LayerSpan = .{ .start = 0, .end = 0, .total = 0 },
    /// Per-rank pipeline spans (`0..link.size`), set alongside `span` for N-rank pipeline groups.
    spans: [max_ranks]LayerSpan = @splat(.{ .start = 0, .end = 0, .total = 0 }),
    shard: ?Shard = null,
    planned: bool = false,
    prefill_overlap: bool = false,
    /// The `modelIdentity` of the copy the plan was made for.
    plan_id: u64 = 0,
    /// DeepSeek-V4.1: the worker's layers in the middle or tail of the trunk.
    remote: ?LayerSpan = null,
    ready: bool = false,
    /// A failed load or partial broadcast leaves the group unable to accept another step.
    failed: bool = false,
    /// Exchanges with the worker since the group formed (`/props` cluster).
    exchanges: u64 = 0,
    /// Tokens the worker's caches hold. Every forward must continue them or start over at 0.
    peer_pos: usize = 0,
    /// Rows mode: this Mac's time for one calibration pass (each worker's is its `Remote.calib_us`), and the bytes
    /// per microsecond a rank receives through an all_gather.
    host_calib_us: u64 = 0,
    link_bytes_per_us: f64 = 0,
    tensor_slots: u32 = 0,
    /// Every rank loads its part of the plugin's MTP head and follows rank 0's head steps.
    head_steps: bool = false,
    /// Rank 0's own `Remote.plugin`, set before the workers' READY is read.
    plugin: i32 = 0,
    /// Every rank loaded the same native drafter and follows rank 0's rounds.
    native_drafts: bool = false,
    draft_mask_sent: bool = false,
    /// The rounds whose verify every rank holds open.
    open_rounds: [plugin_driver.max_native_group]abi.Round = undefined,
    selected: u32 = 0,
    /// Control and payload link for rows jobs and tensor plugins.
    split_link: wire.Link = undefined,
    mirror_prefix: bool = false,
    prefix_serial: u64 = 0,

    pub fn workersSupportPrefix(self: *const Peer) bool {
        if (!self.ready or self.link.size < 2) return false;
        for (self.remotes[1..self.link.size]) |r| if (!r.prefix_capable) return false;
        return true;
    }

    pub fn workersFold(self: *const Peer) bool {
        for (self.remotes[1..self.link.size]) |r| if (!r.folds) return false;
        return true;
    }

    /// Whether the workers know each generation by its slot. Otherwise they hold one unnamed cache.
    pub fn namesSlots(self: *const Peer) bool {
        return self.tensor_slots != 0 or self.mirror_prefix;
    }

    /// The generation the workers run next. Without slots it replaces the last one: a cancelled request can leave the
    /// scheduler before its slot cleanup reaches the inference thread.
    pub fn select(self: *Peer, gen: u32) !void {
        if (self.selected == gen) return;
        if (self.tensor_slots == 0 and self.selected != 0) broadcastPluginTpFree(self, self.selected);
        if (!self.ready) return error.DistWorkerLoadFailed;
        try self.split_link.sendOpAll(.{ OP_PLUGIN_TP_SELECT, @bitCast(gen), 0, 0, 0, 0, 0, 0 });
        self.selected = gen;
    }

    /// Whether a failed exchange can leave a worker waiting for a payload or collective.
    pub fn endsByBell(self: *const Peer) bool {
        return self.mirror_prefix or self.head_steps or self.native_drafts;
    }

    /// The group takes no further step. A worker that may still be waiting is ended through its bell.
    pub fn breakTensorLink(self: *Peer) void {
        self.failed = true;
        self.ready = false;
        if (!self.endsByBell()) return;
        log.err("[dist] tensor protocol failed, restart the group\n", .{});
        endByBell(&self.link);
    }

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
        try self.feed(h, offset, true);
        return self.recvLike(h);
    }

    /// The same hop with no return: the last rank sends nothing back and rank 0 waits for nothing. A prompt chunk that
    /// only fills the caches (the result of `hop` would be dropped) leaves rank 0 free to run the next chunk's layers
    /// while the workers run this one's.
    pub fn feedOnly(self: *Peer, h: mlx.mlx_array, offset: usize) !void {
        try self.feed(h, offset, false);
    }

    fn feed(self: *Peer, h: mlx.mlx_array, offset: usize, returns: bool) !void {
        if (!self.ready) try self.awaitReady();
        const sh = mlx.getShape(h);
        log.debug("[dist] hop at {d}: {d}x{d} rows (worker holds {d})\n", .{ offset, sh[0], sh[1], self.peer_pos });
        if (offset != 0 and offset != self.peer_pos) {
            log.err("[dist] forward at {d} but the worker holds {d} tokens: its caches cannot follow this reuse\n", .{ offset, self.peer_pos });
            return error.DistPeerDiverged;
        }
        const hdr = forwardHeader(sh, offset, mlx.mlx_array_dtype(h), returns);
        // Wake ranks 2..size-1 first so each posts its RDMA recv from `rank - 1` before rank 1's hop arrives.
        for (2..self.link.size) |k| try sendMsg(&self.link, hdr, @intCast(k));
        try self.sendOrdered(self.link.nextRank(), hdr, &.{h});
        self.peer_pos = offset + @as(usize, @intCast(sh[1]));
        self.exchanges += 1;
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

    /// Refuses worker `k` where it runs another version of the model's plugin: two versions can order their collectives
    /// differently. 0 is a model of the server's own.
    fn samePlugin(self: *const Peer, k: usize) !void {
        const theirs = self.remotes[k].plugin;
        if (theirs == 0 or self.plugin == 0 or theirs == self.plugin) return;
        log.err("[dist] worker rank {d} serves {s} with another version of its plugin; install the same version on every Mac and restart the servers\n", .{ k, self.model });
        return error.DistPluginMismatch;
    }

    /// Whether every worker drafts with what `word` says rank 0 has (`draftWord`).
    pub fn draftsAlike(self: *const Peer, word: i32) bool {
        for (self.remotes[1..self.link.size]) |*r| if (r.drafts != word) return false;
        return word != 0;
    }

    /// Every worker's READY, in rank order.
    pub fn awaitReady(self: *Peer) !void {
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
            self.remotes[k].takeReady(m);
            if (self.mode == .tensor) self.samePlugin(k) catch |err| {
                self.failed = true;
                return err;
            };
            switch (self.mode) {
                .pipeline => if (self.remote) |r|
                    log.info("[dist] worker rank {d} ready: layers {d}..{d} resident, {d} MiB\n", .{ k, r.start, r.end, m[2] })
                else
                    log.info("[dist] worker rank {d} ready: layers {d}..{d} resident, {d} MiB\n", .{ k, self.spans[k].start, self.spans[k].end, m[2] }),
                .tensor => log.info("[dist] worker rank {d} ready: its 1/{d} of every expert and head resident, {d} MiB\n", .{ k, self.link.size, m[2] }),
                .rows => {
                    self.remotes[k].calib_us = @intCast(m[3]);
                    log.info("[dist] worker rank {d} ready: the whole DiT resident, {d} MiB\n", .{ k, m[2] });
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
    joined: std.atomic.Value(bool) = .init(false),
    joined_link: Link = undefined,
    last_job_buf: [160]u8 = undefined,
    last_job_len: usize = 0,
    /// The inference thread writes the note while `/props` reads it.
    last_job_mu: std.atomic.Mutex = .unlocked,
    last_split: [2]u32 = .{ 0, 0 },
    peer_slot: ?Peer = null,
    /// A join failed once the workers were talking: their hellos are spent, and each waits for the plan.
    join_failed: bool = false,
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
    const speed: f64 = if (p.worker().calib_us > 0 and p.host_calib_us > 0) @as(f64, @floatFromInt(p.host_calib_us)) / @as(f64, @floatFromInt(p.worker().calib_us)) else 0;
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
    stopWorkers(p, LinkStop{ .peer = p });
}

fn stopWorkers(p: *Peer, group: anytype) void {
    // A worker blocked sending its reply to the plan takes no stop, so that reply is read first. One that refused or
    // left gets none: the rest leave when this server's bells close.
    if (p.planned and !p.ready) {
        if (p.failed or cluster().lost_rank.load(.acquire) != 0) return;
        group.awaitReady() catch return;
    }
    // The stopped workers post no more receives: a later message (the model's unload) would wait forever.
    p.ready = false;
    // Every worker gets its stop, even past one it did not reach.
    const stopped = sendEach(p.link.size, group);
    if (stopped > 0) log.info("[dist] {d} of {d} workers released\n", .{ stopped, p.link.size - 1 });
}

const LinkStop = struct {
    peer: *Peer,
    fn awaitReady(self: LinkStop) !void {
        return self.peer.awaitReady();
    }
    fn send(self: LinkStop, rank: u32) !void {
        return sendMsg(&self.peer.link, .{ OP_STOP, 0, 0, 0, 0, 0, 0, 0 }, rank);
    }
};

/// Rank 0, on the inference thread, when the group's model unloads here: every worker frees its
/// part too and waits for the next plan, which the model's next load sends.
pub fn release() void {
    const p = peer() orelse return;
    p.selected = 0;
    if (!p.ready) return;
    // Cleared first, and kept cleared past a worker the release missed: the ranks it did reach wait for a plan, and a
    // control message sent as if the model were still loaded would meet that plan's magic word.
    p.planned = false;
    p.ready = false;
    p.remote = null;
    p.shard = null;
    p.spans = @splat(.{ .start = 0, .end = 0, .total = 0 });
    p.peer_pos = 0;
    p.mirror_prefix = false;
    p.head_steps = false;
    // The next load's worker gathers again (`h3_split.serveWorker`): the next job must measure beside it.
    p.host_calib_us = 0;
    p.link_bytes_per_us = 0;
    const released = sendEach(p.link.size, LinkRelease{ .link = &p.link });
    log.info("[dist] {s} unloaded: {d} of {d} workers released their part\n", .{ std.fs.path.basename(p.model), released, p.link.size - 1 });
}

/// Sends `sender`'s message to every worker, past any it cannot reach; returns how many it reached. A worker that left
/// (`watchWorker`) is skipped: a send to it waits inside JACCL for a receive that never comes, which held rank 0's
/// shutdown past SIGTERM.
fn sendEach(size: u32, sender: anytype) u32 {
    const lost = cluster().lost_rank.load(.acquire);
    var reached: u32 = 0;
    for (1..size) |k| {
        if (k == lost) continue;
        sender.send(@intCast(k)) catch |err| {
            log.warn("[dist] the message did not reach worker rank {d} ({s})\n", .{ k, @errorName(err) });
            continue;
        };
        reached += 1;
    }
    return reached;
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
    return planForSlots(model_dir, config, 1, false);
}

pub fn tensorSlots(caps: abi.Caps, limit: u32) u32 {
    if (!caps.tensor_batched or !caps.batches_decode or caps.streamed_weights) return 0;
    if (caps.owns_decode_state and !caps.slot_state) return 0;
    return @min(limit, std.math.maxInt(i32));
}

/// Whether the load brings a native drafter that may run on every rank. A round names its requests, as batched decode does.
pub fn draftsNatively(config: *const model_mod.ModelConfig) bool {
    const b = config.plugin orelse return false;
    return b.parsed.caps.tensor_drafts and b.parsed.spec.native_stages != 0 and tensorSlots(b.parsed.caps, 1) != 0;
}

/// Whether every rank runs its part of the plugin's MTP head: the load turns MTP on and the plugin splits the head.
fn headSteps(config: *const model_mod.ModelConfig, slots: u32, mtp: bool) bool {
    const b = config.plugin orelse return false;
    return mtp and slots == 0 and b.parsed.caps.tensor_drafts and b.parsed.spec.mtp_layout != .none and b.parsed.spec.mtp_heads <= 1;
}

/// In a group without head steps no rank loads its part of the head.
fn dropHead(config: *const model_mod.ModelConfig) void {
    const b = config.plugin orelse return;
    if (b.parsed.caps.tensor_drafts) b.parsed.spec.mtp_layout = .none;
}

/// `mtp`: this load turns MTP on.
pub fn planForSlots(model_dir: []const u8, config: *const model_mod.ModelConfig, limit: u32, mtp: bool) !?Part {
    if (!serves(model_dir)) return null;
    const p = try join();
    if (p.planned) {
        try p.samePlannedCopy(model_dir);
        if (p.shard) |sh| if (nativeDsv41(config, p.mode)) try samePlannedStages(sh, dsv41DraftShard(cluster().group.?.io, config, model_dir));
    } else try plan(p, config, model_dir, limit, mtp);
    if (p.mode == .tensor and !p.head_steps) dropHead(config);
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
    const spans = chooseSplits(n, config.full_attention_interval, avail, g.split, &spans_buf) catch return null;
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
/// With no whole bill yet, only a plugin's exact tensor bill can answer.
pub fn hostShare(model_dir: []const u8, config: *const model_mod.ModelConfig, whole: ?u64) !?u64 {
    if (!holds(model_dir)) return whole;
    const g = cluster().group.?;
    const n: u64 = config.num_hidden_layers;
    if (n == 0) return whole;
    if (peer()) |p| if (p.planned) {
        if (p.mode == .tensor) return tensorShare(model_dir, config, whole, g.size);
        return (whole orelse return null) * p.span.len() / n;
    };
    if (g.size < 2 or g.size > max_ranks) return whole;
    var avail: [max_ranks]u64 = @splat(0);
    avail[0] = status.getAvailableMemBytes() >> 20;
    for (1..g.size) |r| avail[r] = cluster().free_mib[r].load(.acquire);
    return shareForRanks(g, config, whole, avail[0..g.size]);
}

fn pluginRankBytes(dir: []const u8, config: *const model_mod.ModelConfig, sh: Shard) !?u64 {
    const b = config.plugin orelse return null;
    const d = plugin_config.tableDist(b.table) orelse return null;
    const bill = d.rankBytes() orelse return null;
    var bytes: u64 = 0;
    var settings: [256]u8 = undefined;
    const v = bill(&b.parsed, .of(dir), .of(plugin_driver.loadSettings(&settings, config)), sh.rank, sh.size, &bytes);
    if (!v.isOk()) {
        log.err("[preflight] {s} rank {d}/{d}: {s}\n", .{ b.table.name.slice(), sh.rank, sh.size, v.why.slice() });
        return error.ResidentBytesRefused;
    }
    log.info("[preflight] {s} rank {d}/{d}: weights {d} bytes\n", .{ b.table.name.slice(), sh.rank, sh.size, bytes });
    return bytes;
}

fn tensorShare(dir: []const u8, config: *const model_mod.ModelConfig, whole: ?u64, size: u32) !?u64 {
    if (try pluginRankBytes(dir, config, .{ .rank = 0, .size = size })) |bytes| return bytes;
    const bytes = whole orelse return null;
    return bytes / size + bytes / 10;
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist`.
pub fn pluginHasDist(config: *const model_mod.ModelConfig) bool {
    return plugin_config.hasDist(config);
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` tensor sharding for `size` ranks.
pub fn pluginSupportsTensor(config: *const model_mod.ModelConfig, size: u32) bool {
    return plugin_config.supportsTensor(config, size);
}

// A plugin can claim the same model type with its own private parse and tensor layout.
fn nativeDsv41(config: *const model_mod.ModelConfig, mode: Mode) bool {
    return config.isDsv41() and (mode != .tensor or !pluginHasDist(config));
}

/// Whether every rank of a `size`-Mac tensor group runs the plugin's whole forward on its slice, summing over the
/// group's collectives (`makeDistOps`): a `ModelTable.dist` plugin, or Qwen4's expert split when `size` divides
/// every expert evenly.
pub fn lockstepTensor(config: *const model_mod.ModelConfig, size: u32) bool {
    if (pluginSupportsTensor(config, size)) return true;
    if (!config.isQwen4()) return false;
    // Rank 0 binds collectives after applyShard has validated and divided the expert widths.
    if (config.dist_shard) |sh| return sh.size == size;
    return config.shardUneven(size) == null;
}

/// Whether `config` supports N-rank pipeline parallelism (legacy Qwen4 or a `ModelTable.dist` plugin that serves it).
pub fn supportsPipeline(config: *const model_mod.ModelConfig) bool {
    return config.isQwen4() or plugin_config.supportsPipeline(config, 2);
}

/// Rank 0's share of `whole` across `avail` (`2..max_ranks`, free MiB per rank).
/// Derives pipeline cuts through `chooseSplits` so the preflight bill matches `plan()`.
pub fn shareForRanks(g: Group, config: *const model_mod.ModelConfig, whole: ?u64, avail: []const u64) !?u64 {
    const n: u64 = config.num_hidden_layers;
    if (n == 0 or avail.len < 2 or avail.len > max_ranks or avail.len != g.size) return whole;
    for (avail[1..]) |m| if (m == 0) return whole;
    if (g.mode == .tensor) {
        if (nativeDsv41(config, g.mode) or lockstepTensor(config, g.size)) return tensorShare(g.model, config, whole, g.size);
        return whole;
    }
    const bytes = whole orelse return null;
    if (nativeDsv41(config, g.mode)) {
        if (g.mode != .pipeline or g.size != 2) return whole;
        const r = dsv41_mod.pairRange(config, avail[0], avail[1]) orelse return whole;
        return bytes * (n - (r[1] - r[0])) / n;
    }
    if (g.mode != .pipeline or !supportsPipeline(config)) return whole;
    var spans_buf: [max_ranks]LayerSpan = undefined;
    const spans = chooseSplits(@intCast(n), config.full_attention_interval, avail, g.split, &spans_buf) catch return whole;
    return @intCast(@as(u128, bytes) * spans[0].len() / n);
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
    var pair: h3_split.Pair = .{
        .link = &p.split_link,
        .ops = makeDistOps(&p.link),
        .host_calib_us = &p.host_calib_us,
        .link_bytes_per_us = &p.link_bytes_per_us,
        .exchanges = &p.exchanges,
        .worker_free_mib = std.math.maxInt(u64),
    };
    for (1..p.link.size) |k| {
        const r = &p.remotes[k];
        pair.worker_calib_us[k] = r.calib_us;
        pair.worker_free_mib = @min(pair.worker_free_mib, @as(u64, @intCast(@max(r.hello.avail_mib, 0))) -| r.resident_mib);
    }
    return pair;
}

/// Rows mode: every worker told to load the group's video model whole, and ready.
fn planRows(model_dir: []const u8, hidden: i32, blocks: i32) !*Peer {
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
        // Read again, a hello never comes: the worker waits on the plan, and both ends would receive forever.
        if (cluster().join_failed) {
            log.err("[dist] joining the workers failed earlier; restart this server to form the group again\n", .{});
            return error.DistJoinFailed;
        }
        errdefer cluster().join_failed = true;
        const link = &cluster().joined_link;
        var p: Peer = .{ .link = link.*, .mode = g.mode, .model = g.model, .split = g.split };
        for (1..link.size) |k| {
            // A worker sends its hello only once rung: JACCL's send polls until this recv is posted.
            try link.bells[k].ring();
            const r = &p.remotes[k];
            const m = try recvMsg(link, @intCast(k));
            if (otherWireId(m)) |id| log.err(
                "[dist] worker rank {d} has wire ID 0x{x:0>8} and this server has 0x{x:0>8}. Run the same mlx-serve on every Mac\n",
                .{ k, @as(u32, @bitCast(id)), @as(u32, WIRE_ID) },
            );
            r.hello = try Hello.parse(m);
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

/// Whether `size` Macs can serve `config` in `mode`: `size` in `2..max_ranks`,
/// tensor past a pair for DeepSeek-V4.1 and Qwen4 (dividing heads/groups/experts evenly), and pipeline
/// for `2..max_ranks` (DeepSeek-V4.1 pipeline stays pair-only) with enough layers for every rank.
fn groupFits(mode: Mode, config: *const model_mod.ModelConfig, size: u32) !void {
    if (size < 2 or size > max_ranks) {
        log.err("[dist] --dist-size takes 2..{d} Macs, got {d}\n", .{ max_ranks, size });
        return error.InvalidArgs;
    }
    switch (mode) {
        .rows => {},
        .tensor => {
            if (pluginSupportsTensor(config, size)) return;
            if (size > 2 and !nativeDsv41(config, mode) and !config.isQwen4()) {
                log.err("[dist] {d} Macs with --dist tensor serve only DeepSeek-V4.1, Qwen4 or a tensor-capable plugin; {s} pairs two\n", .{ size, config.model_type });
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
    return .{ .rank = 0, .size = size };
}

fn plan(self: *Peer, config: *const model_mod.ModelConfig, model_dir: []const u8, limit: u32, mtp: bool) !void {
    try groupFits(self.mode, config, cluster().group.?.size);
    if (nativeDsv41(config, self.mode)) return planDsv41(self, config, model_dir);
    const can_pipe = self.mode == .pipeline and supportsPipeline(config);
    const can_tensor = self.mode == .tensor and lockstepTensor(config, self.link.size);
    if (!can_pipe and !can_tensor) {
        log.err("[dist] {s}: this architecture ({s}) has no multi-Mac {s} path yet\n", .{ self.model, config.model_type, @tagName(self.mode) });
        return error.DistArchUnsupported;
    }
    const n = config.num_hidden_layers;
    var pl: Plan = .{ .mode = self.mode, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts) };
    switch (self.mode) {
        .tensor => {
            self.shard = try tensorPlanShard(config, self.link.size);
            pl.prefill_overlap = self.link.size == 2 and env.one(.MLX_SERVE_TP_PREFILL_OVERLAP);
            self.prefill_overlap = pl.prefill_overlap;
            self.split_link = wireOf(&self.link);
            self.selected = 0;
            self.draft_mask_sent = false;
            self.tensor_slots = if (pluginSupportsTensor(config, self.link.size)) tensorSlots(config.caps(), limit) else 0;
            pl.tensor_slots = self.tensor_slots;
            pl.tensor_media = config.caps().tensor_media;
            pl.skip_mem_preflight = @import("../scheduler.zig").globals().skip_mem_preflight;
            self.head_steps = headSteps(config, self.tensor_slots, mtp);
            pl.stages = self.head_steps;
            log.info("[dist] tensor plugin: {d} live text slot(s)\n", .{@max(1, pl.tensor_slots)});
            if (pluginSupportsTensor(config, self.link.size))
                log.info("[dist] tensor (plugin): {s} sharded across {d} Macs\n", .{ std.fs.path.basename(self.model), self.link.size })
            else
                log.info("[dist] tensor: each expert of {s} split across {d} Macs\n", .{ std.fs.path.basename(self.model), self.link.size });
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

/// DeepSeek-V4.1 tensor: what rank 0 tells every worker, its choices for the group as its own load makes them.
fn dsv41TensorPlan(config: *const model_mod.ModelConfig, stages: bool) !Plan {
    const n = config.num_hidden_layers;
    return .{ .mode = .tensor, .span = .{ .start = 0, .end = n, .total = n }, .hidden = @intCast(config.hidden_size), .experts = @intCast(config.num_experts), .stages = stages, .sum = @intFromEnum(try dsv41_mod.tpSumWanted()), .head8 = dsv41_mod.head8Wanted(), .moe_rows = @intCast(dsv41_mod.tpMoeRowsWanted()) };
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
            const pl = try dsv41TensorPlan(config, stages);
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
            dsv41_mod.clusterHooks().tp_arm = &dsv41TpArm;
            dsv41_mod.clusterHooks().tp_snap = &dsv41TpSnap;
            dsv41_mod.clusterHooks().tp_load = &dsv41TpLoad;
            dsv41_mod.clusterHooks().tp_failed = &dsv41TpFailed;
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

/// Host, DeepSeek-V4.1 tensor: rank 0's step failed; no later one may follow, by header or by bell (`tp_live`).
fn dsv41TpFailed() void {
    if (peer()) |p| {
        log.err("[dist] tensor step failed on this Mac, restart the group\n", .{});
        p.breakTensorLink();
    }
    cluster().tp_live = null;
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

/// Host: the state `gen` runs under `w`'s ablation (null: none); every worker arms its copy before the state's next step.
fn dsv41TpArm(gen: u64, w: ?*const dsv41_mod.AblationWire) anyerror!void {
    const self = peer() orelse return error.DistWorkerNotJoined;
    if (!self.ready) try self.awaitReady();
    try sendTpArm(wireOf(&self.link), gen, w);
}

/// The header, then the write and the read table; with no ablation the header alone.
fn sendTpArm(link: wire.Link, gen: u64, w: ?*const dsv41_mod.AblationWire) !void {
    try sendPayloads(link, tpArmHeader(gen, w), if (w) |x| .{ x.r, x.q } else .{ .{}, .{} });
}

/// The `OP_DSV41_TP_ARM` header for state `gen` under `w` (null: none).
fn tpArmHeader(gen: u64, w: ?*const dsv41_mod.AblationWire) Msg {
    const lo: i32 = @intCast(gen & 0x7fffffff);
    const hi: i32 = @intCast(gen >> 31);
    const x = w orelse return .{ OP_DSV41_TP_ARM, lo, hi, -1, 0, 0, 0, 0 };
    const key_lo: u32 = @truncate(x.key);
    const key_hi: u32 = @truncate(x.key >> 32);
    return .{ OP_DSV41_TP_ARM, lo, hi, @intCast(x.rows), x.sites, @bitCast(x.strength), @bitCast(key_lo), @bitCast(key_hi) };
}

/// A received `tpArmHeader`'s scalars (its tables follow; null: none). What rank 0 cannot send is refused before a table
/// is received.
fn tpArmScalars(m: Msg) !?dsv41_mod.AblationWire {
    if (m[3] == -1) return null;
    const sites = abi.ablation_site_embed | abi.ablation_site_attn | abi.ablation_site_ffn | abi.ablation_site_engram;
    const strength: f32 = @bitCast(m[5]);
    if (m[3] < 0 or m[3] > ablation_req.max_rows or m[4] < 0 or m[4] > sites or !(strength >= 0 and strength <= max_strength)) return error.DistBadMessage;
    const key_lo: u32 = @bitCast(m[6]);
    const key_hi: u32 = @bitCast(m[7]);
    return .{ .rows = @intCast(m[3]), .sites = @intCast(m[4]), .strength = strength, .key = @as(u64, key_hi) << 32 | key_lo, .r = .{ .ctx = null }, .q = .{ .ctx = null } };
}

/// The tables behind the header `w` was read from, for the caller to free.
fn recvArmTables(link: wire.Link, w: *dsv41_mod.AblationWire, hidden: u32) !void {
    const shape = [_]c_int{ @intCast(@max(w.rows, 1)), @intCast(hidden) };
    w.r = try link.recvNow(&shape, .float32, 0);
    errdefer _ = mlx.mlx_array_free(w.r);
    w.q = try link.recvNow(&shape, .float32, 0);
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

test "dist: dropping a plugin's link ends each worker through its bell" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer for (sv) |fd| {
        _ = std.c.close(fd);
    };
    var link: Link = .{ .group = undefined, .rank = 0, .size = 2 };
    link.bells[1] = .{ .fd = sv[0] };
    const worker: Bell = .{ .fd = sv[1] };
    try std.testing.expect(!worker.gone());
    wireOf(&link).drop();
    try std.testing.expect(worker.gone());
}

test "dist: a lost worker ends a tensor pair at once, a pipeline pair at its next receive" {
    try std.testing.expect(exitWaitsForRecv(2, .pipeline));
    try std.testing.expect(exitWaitsForRecv(2, .rows));
    try std.testing.expect(!exitWaitsForRecv(2, .tensor));
    try std.testing.expect(!exitWaitsForRecv(3, .pipeline));
}

test "tensor arm header: what rank 0 sends reads back; rows, sites or a strength it cannot send are refused" {
    const w: dsv41_mod.AblationWire = .{ .rows = 79, .sites = abi.ablation_site_ffn, .r = .{ .ctx = null }, .q = .{ .ctx = null }, .strength = max_strength, .key = (1 << 40) + 3 };
    const m = tpArmHeader((1 << 33) + 5, &w);
    try std.testing.expectEqual(@as(u64, (1 << 33) + 5), joined(m[1], m[2]));
    const got = (try tpArmScalars(m)) orelse return error.TestExpectedArm;
    try std.testing.expectEqual(w, got);
    try std.testing.expect(try tpArmScalars(tpArmHeader(7, null)) == null);
    const nan: i32 = @bitCast(std.math.nan(f32));
    const over: i32 = @bitCast(max_strength + 0.5);
    for ([_][2]i32{ .{ 3, -2 }, .{ 3, ablation_req.max_rows + 1 }, .{ 4, -1 }, .{ 4, 16 }, .{ 5, nan }, .{ 5, over } }) |bad| {
        var b = m;
        b[@intCast(bad[0])] = bad[1];
        try std.testing.expectError(error.DistBadMessage, tpArmScalars(b));
    }
}

test "tensor arm: a worker gets the header, then the write and the read table; no ablation is the header alone" {
    const t = std.testing;
    const shape = [_]c_int{ 2, 2 };
    const r = mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4 }, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(r);
    const q = mlx.mlx_array_new_data(&[_]f32{ 5, 6, 7, 8 }, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q);
    const w: dsv41_mod.AblationWire = .{ .rows = 2, .sites = abi.ablation_site_ffn, .r = r, .q = q, .strength = 1, .key = 3 };
    var pipe: MediaPipe = .{};
    try sendTpArm(pipe.link(0), 7, &w);
    try sendTpArm(pipe.link(0), 7, null);
    try t.expectEqualSlices(Msg, &.{ .{ OP_DSV41_TP_ARM, 7, 0, 2, 4, @bitCast(@as(f32, 1)), 3, 0 }, .{ OP_DSV41_TP_ARM, 7, 0, -1, 0, 0, 0, 0 } }, pipe.ops[0..pipe.n_ops]);
    var got = (try tpArmScalars(pipe.ops[0])).?;
    try recvArmTables(pipe.link(1), &got, 2);
    defer for ([_]mlx.mlx_array{ got.r, got.q }) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try t.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, mlx.mlx_array_data_float32(got.r).?[0..4]);
    try t.expectEqualSlices(f32, &.{ 5, 6, 7, 8 }, mlx.mlx_array_data_float32(got.q).?[0..4]);
    try t.expectEqual(pipe.n_sent, pipe.received);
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

/// What a worker loads DeepSeek-V4.1 with: its part (`config`), and rank 0's choices for the group from its plan.
fn dsv41WorkerOpts(config: *const model_mod.ModelConfig, pl: Plan, dir: []const u8) dsv41_mod.InitOpts {
    return .{ .pair = config.dist_dsv41, .tp = config.dist_shard, .dspark = pl.stages, .draft_shard = pl.stages, .tp_sum = @enumFromInt(pl.sum), .head_8bit = pl.head8, .tp_moe_rows = pl.moe_rows, .pack_dir = if (pl.mode == .tensor) dir else null };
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
    const m = dsv41_mod.init(allocator, @import("../../../plugins/deepseek_v41/config.zig").of(&binding.parsed), &w, mlx.gpuStream(), dsv41WorkerOpts(config, pl, dir)) catch |err| {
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
            OP_DSV41_TP_ARM => {
                const gen = joined(msg[1], msg[2]);
                var arm = try tpArmScalars(msg) orelse {
                    try dsv41_mod.tpWorkerArm(m, gen, null);
                    continue;
                };
                try recvArmTables(wireOf(link), &arm, @intCast(m.cfg.hidden_size));
                defer for ([_]mlx.mlx_array{ arm.r, arm.q }) |t| {
                    _ = mlx.mlx_array_free(t);
                };
                try dsv41_mod.tpWorkerArm(m, gen, &arm);
            },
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
    try checkHost(cfg);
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

/// The host's flags, refused at startup rather than on the link's thread: the size and the device list.
fn checkHost(cfg: Config) !void {
    if (cfg.size < 2 or cfg.size > max_ranks) {
        log.err("[dist] --dist-size takes 2..{d} Macs, got {d}\n", .{ max_ranks, cfg.size });
        return error.InvalidArgs;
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
    var times: [max_ranks][4]u8 = undefined;
    var used: [max_ranks]usize = @splat(0);
    while (true) {
        _ = std.posix.poll(fds[0..n], -1) catch return ranks[0];
        for (fds[0..n], ranks[0..n]) |*f, k| {
            if (f.revents == 0) continue;
            f.revents = 0;
            // A TCP read can split a step time. Waiting here for the rest hides another worker's disconnect.
            const rest = times[k][used[k]..];
            const got = std.c.read(f.fd, rest.ptr, rest.len);
            if (got < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            if (got <= 0) return k;
            used[k] += @intCast(got);
            if (used[k] == times[k].len) {
                @atomicStore(u32, last_us, std.mem.readInt(u32, &times[k], .little), .release);
                used[k] = 0;
            }
        }
    }
}

/// Whether rank 0, having lost a worker, waits for a receive from it before exiting. Only a pipeline or rows pair
/// blocks there. A tensor step, or any step past a pair, waits in a sum over the group (a send inside it, live: a
/// `--dist tensor` pair hung for hours in `MeshGroup::send` with no receive ever counted), which never returns
/// either, so it exits at once.
fn exitWaitsForRecv(size: u32, mode: Mode) bool {
    return size == 2 and mode != .tensor;
}

/// Wait for a worker's bell to close. A partial timing report on another bell can still be pending.
fn watchWorker(link: *const Link) void {
    const lost = watchBells(link, &cluster().worker_us.raw);
    if (lost == 0 or cluster().stopping.load(.acquire)) return;
    cluster().lost_rank.store(lost, .release);
    worker_gone.store(true, .release);
    cluster().joined.store(false, .release);
    log.warn("[dist] worker rank {d} left; this server restarts to form the group again\n", .{lost});
    // A receive from the worker, in progress or started later, never returns, and the inference thread with it: its
    // requests end by name and the process exits for the app (or a supervisor) to pair again.
    if (exitWaitsForRecv(link.size, if (cluster().group) |g| g.mode else .pipeline)) while (cluster().recvs.load(.acquire) == 0) crt.sleepMs(100);
    log.err("[dist] a step waits on worker rank {d}, which left; its requests end and this server exits\n", .{lost});
    if (@import("../../../host/http/server.zig").launch().global_scheduler) |sch| @import("server_root").mlx_scheduler.failInFlight(sch, "DistWorkerLeft");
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
    const Plans = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        link: *const Link,
        roots: []const []const u8,
        fn serveNext(p: @This()) !bool {
            const pmsg = try recvMsg(p.link, 0);
            return pmsg[0] != OP_STOP and try servePlan(p.io, p.allocator, p.link, p.roots, pmsg);
        }
    };
    try servePlans(Plans{ .io = io, .allocator = allocator, .link = &link, .roots = roots.items });
}

/// Serves plan after plan until rank 0 stops this worker. A released part's memory leaves MLX's pool and counts as
/// just unloaded before the next plan's preflight reads what is free, as on the host.
fn servePlans(plans: anytype) !void {
    const system = @import("../../../sdk/util/system.zig");
    const registry = @import("../../../host/registry/registry.zig");
    while (true) {
        _ = mlx.mlx_reset_peak_memory();
        if (!try plans.serveNext()) return;
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        _ = mlx.mlx_clear_cache();
        registry.generations().last_unload.record(registry.monotonicMs(), peak -| system.memoryNow().active);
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
    const id = try pl.takeIdMsg(try recvMsg(link, 0));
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
        const released = h3_split.serveWorker(allocator, io, &wl, makeDistOps(link), dir, pl.hidden, @intCast(pl.span.total)) catch |err| {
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
    if ((pl.mode == .tensor and config.caps().tensor_media != pl.tensor_media) or
        (pl.tensor_slots != 0 and (pl.mode != .tensor or !pluginSupportsTensor(&config, link.size) or
            tensorSlots(config.caps(), pl.tensor_slots) != pl.tensor_slots)))
    {
        fail.send(link, MISMATCH);
        return error.DistArchUnsupported;
    }
    if (nativeDsv41(&config, pl.mode)) return serveDsv41(io, allocator, link, dir, &config, pl) catch |err| {
        log.err("[dist] worker: {s}\n", .{@errorName(err)});
        return err;
    };
    if (pl.mode == .pipeline and pluginHasDist(&config)) return servePluginPipeline(io, allocator, link, dir, &config, pl) catch |err| {
        log.err("[dist] worker: {s}\n", .{@errorName(err)});
        return err;
    };
    if (pl.mode == .tensor and lockstepTensor(&config, link.size)) return servePluginTensor(io, allocator, link, dir, &config, pl) catch |err| {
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
                if (m[1] != 1 or m[2] <= 0 or m[3] < 0 or m[4] < 0 or m[5] <= 0 or m[7] < 0 or m[7] > 1) return error.DistBadMessage;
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
                // A cache-only chunk's result is not wanted back: the last rank ends the chunk here.
                if (m[7] == 0 or link.nextRank() != 0) {
                    const sent = try link.send(wire_out, link.nextRank());
                    defer _ = mlx.mlx_array_free(sent);
                    try evalOne(sent);
                } else try evalOne(raw);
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

pub fn tensorOps(link: *const Link, prefill_overlap: bool) abi.DistOps {
    var d = makeDistOps(link);
    if (prefill_overlap) @import("overlap.zig").install(&d);
    return d;
}

const max_tensor_batch = @import("../batched/layered.zig").MAX_BATCH_ROWS;

/// Complete the header and payloads on each link before moving to the next rank.
fn sendPayloads(link: wire.Link, m: Msg, payloads: [2]mlx.mlx_array) !void {
    for (1..link.size) |r| {
        try link.sendOp(m, @intCast(r));
        for (payloads) |x| if (x.ctx != null) try link.sendNow(x, @intCast(r));
    }
}

pub fn sendPluginStep(link: wire.Link, m: Msg, body: []const i32, media: mlx.mlx_array) !void {
    const a = if (body.len == 0) mlx.mlx_array{} else mlx.mlx_array_new_data(body.ptr, &.{@intCast(body.len)}, 1, .int32);
    defer if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    try sendPayloads(link, m, .{ a, media });
}

/// What a step's media rows travel in; a header names one by its place here plus one.
const media_dtypes = [_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 };

/// `OP_PLUGIN_TP`'s flags for the media rows `[1, k, hidden]` that follow its tokens: the dtype in bits 2 and 3, k above.
fn mediaFlags(x: mlx.mlx_array) !i32 {
    if (x.ctx == null) return 0;
    const i = std.mem.indexOfScalar(mlx.mlx_dtype, &media_dtypes, mlx.mlx_array_dtype(x)) orelse return error.PluginForwardUnsupported;
    return mlx.getShape(x)[1] << 4 | @as(i32, @intCast(i + 1)) << 2;
}

pub fn broadcastPluginTpFree(self: *Peer, gen: u32) void {
    if (!self.ready) return;
    if (self.selected == gen) self.selected = 0;
    for (1..self.split_link.size) |r| {
        self.split_link.sendOp(.{ OP_PLUGIN_TP_FREE, @bitCast(gen), 0, 0, 0, 0, 0, 0 }, @intCast(r)) catch |err| {
            self.breakTensorLink();
            log.err("[dist] tensor slot release failed on rank {d}: {s}\n", .{ r, @errorName(err) });
        };
    }
}

/// `tpArmHeader`'s words for a plugin's generation, behind its id and cache share.
fn pluginArmHeader(gen: u32, prefix: ablation_req.Prefix, w: *const dsv41_mod.AblationWire) Msg {
    return [_]i32{ OP_PLUGIN_TP_ARM, @bitCast(gen), @intFromBool(prefix == .shared) } ++ tpArmHeader(0, w)[3..].*;
}

/// Every worker opens the new generation `gen` with the request's tables and ablates each of its steps by them.
pub fn broadcastPluginTpArm(self: *Peer, gen: u32, a: *const ablation_req.Request) !void {
    if (!self.ready) try self.awaitReady();
    const shape = [_]c_int{ @intCast(@max(a.rows, 1)), @intCast(a.hidden()) };
    const r = mlx.mlx_array_new_data(a.direction.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(r);
    const q = mlx.mlx_array_new_data(if (a.rows > 0) a.read.ptr else a.direction.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q);
    if (r.ctx == null or q.ctx == null) return error.MlxError;
    const w: dsv41_mod.AblationWire = .{ .r = r, .q = q, .strength = a.strength, .key = a.key, .rows = a.rows, .sites = a.sites };
    try sendPayloads(self.split_link, pluginArmHeader(gen, a.prefix, &w), .{ r, q });
}

/// Rank zero sends the step before any rank enters the plugin's collectives.
pub fn broadcastPluginTpStep(self: *Peer, f: *const abi.Forward) !void {
    const ids = f.slots.slice();
    const tokens = f.tokens.slice();
    const n = ids.len;
    if (n == 0 or f.positions.len != n or f.rows == 0 or tokens.len != n * f.rows) return error.DistBadMessage;
    // Workers infer hidden output from the logits mode and never receive layer captures.
    if (f.media.ctx != null and !f.prefill) return error.PluginForwardUnsupported;
    if (self.tensor_slots != 0 and (f.mode == .verify or f.mrope.ctx != null or
        f.capture_layers.len != 0 or f.want_hidden != (f.logits == .none) or
        f.embeds.ctx != null or f.mask_add.ctx != null or f.adapter_id != 0 or f.glp))
        return error.PluginForwardUnsupported;
    // Workers without slots have no generation to arm: they would run this step plain.
    if (self.tensor_slots == 0 and f.ablation != null) return error.PluginForwardUnsupported;
    // Without slots only a prompt's start may replace the generation the workers hold.
    if (self.mirror_prefix and self.tensor_slots == 0 and ids[0] != self.selected and f.positions.slice()[0] != 0) return error.DistPeerDiverged;
    if (f.mode == .batched_rows) {
        if (n > self.tensor_slots or n > max_tensor_batch or f.rows != 1) return error.DistBadMessage;
    } else if (n != 1) return error.DistBadMessage;
    const media: mlx.mlx_array = .{ .ctx = f.media.ctx };
    const media_flags = try mediaFlags(media);
    if (!self.ready) try self.awaitReady();
    errdefer self.breakTensorLink();
    // A one-token prompt suffix runs in decode mode but still belongs to prefill.
    const flags: i32 = if (!self.namesSlots() and media_flags == 0) 0 else @as(i32, @intFromBool(f.prefill)) |
        (@as(i32, @intFromBool(f.row_exact)) << 1) | media_flags;
    if (f.mode == .batched_rows) {
        var gens: [max_tensor_batch]u64 = undefined;
        var starts: [max_tensor_batch]usize = undefined;
        var chunks: [max_tensor_batch][]const u32 = undefined;
        for (ids, f.positions.slice(), 0..) |gen, pos, i| {
            gens[i] = gen;
            starts[i] = pos;
            chunks[i] = tokens[i..][0..1];
        }
        var buf: [tpBatchLen(max_tensor_batch, max_tensor_batch)]i32 = undefined;
        const body = buf[0..tpBatchLen(n, n)];
        tpBatchPack(body, gens[0..n], starts[0..n], chunks[0..n]);
        try sendPluginStep(self.split_link, .{ OP_PLUGIN_TP_BATCH, @intCast(n), @intCast(n), 0, @backingInt(f.mode), 0, @backingInt(f.logits), flags }, body, .{});
    } else {
        if (self.namesSlots()) try self.select(ids[0]);
        const rows = std.math.cast(i32, tokens.len) orelse return error.DistBadMessage;
        const pos = f.positions.slice()[0];
        const tok0: i32 = if (rows == 1) @intCast(tokens[0]) else 0;
        try sendPluginStep(self.split_link, .{
            OP_PLUGIN_TP,        rows, @intCast(pos & 0x7fffffff), @intCast(pos >> 31),
            @backingInt(f.mode), tok0, @backingInt(f.logits),      flags,
        }, if (rows == 1) &.{} else @ptrCast(tokens), media);
    }
    self.exchanges += 1;
}

/// What a tensor rank drafts with, for its READY; 0 = nothing. The group drafts only if every rank says the same.
pub fn draftWord(xfm: *const Transformer) i32 {
    const stages = if (draftsNatively(&xfm.config)) plugin_driver.nativeStages(xfm) else 0;
    if (stages == 0) return 0;
    const Word = packed struct(i32) { stages: u8, block: u8, split: bool, whole_groups: bool, width: u8, _: u6 = 0 };
    const groups = plugin_driver.nativeGroups(xfm);
    return @bitCast(Word{
        .stages = @truncate(stages),
        .block = @truncate(xfm.config.plugin.?.parsed.spec.native_block),
        .split = plugin_driver.nativeSplit(xfm),
        .whole_groups = groups and plugin_driver.nativeStepGroupAvail(xfm),
        // A rank with a smaller group would refuse a round the others have begun.
        .width = if (groups) @intCast(plugin_driver.nativeGroupWidth(xfm)) else 0,
    });
}

/// What a rank does with prompt states: 0 = it keeps none, 1 = it does, 2 = also those a folded step files.
pub fn prefixWord(xfm: *const Transformer) i32 {
    if (!plugin_driver.tensorPrefixCapable(xfm)) return 0;
    const h = xfm.plugin.?.host_prefix orelse return 1;
    return if (h.folds) 2 else 1;
}

/// `prefix`: `prefixWord`.
pub fn readyMsg(active: usize, prefix: i32, plugin: i32, drafts: i32) Msg {
    return .{ MAGIC, 0, mib(active), plugin, prefix, 0, drafts, 0 };
}

/// How a round runs on every rank: `NativeDrafter.step` for one request, `step_group`, or a `verify` (of several,
/// `verify_group`) that stays open until rank 0's counts arrive.
pub const DraftKind = enum(i32) { step, group, verify };

/// One request's inputs to a round; its stop ids, copied drafts and round times follow.
const DraftLane = extern struct {
    slot: u32,
    pos: u32,
    token: u32,
    cap: u32,
    stops: u32,
    copy: u32,
    ms: u32,
    temperature: f32,
    seed: [2]u32,
    top_k: u32,
    top_p: f32,
    min_p: f32,

    const words = @sizeOf(DraftLane) / @sizeOf(i32);
};

/// Rank zero sends a round's inputs before any rank enters the drafter's collectives.
pub fn broadcastPluginTpDraft(self: *Peer, kind: DraftKind, fs: []const abi.Forward) !void {
    // The workers are told of neither, as in a plain step. An ablation they hold with the generation.
    for (fs) |*f| if (f.adapter_id != 0 or f.glp) return error.PluginForwardUnsupported;
    if (!self.ready) try self.awaitReady();
    const a = std.heap.c_allocator;
    var body: std.ArrayList(i32) = .empty;
    defer body.deinit(a);
    for (fs) |*f| {
        const lane: DraftLane = .{
            .slot = f.slots.slice()[0],
            .pos = f.positions.slice()[0],
            .token = f.tokens.slice()[0],
            .cap = f.accept_cap,
            .stops = @intCast(f.stop_ids.len),
            .copy = @intCast(f.draft_ids.len),
            .ms = @intCast(f.round_ms.len),
            .temperature = f.draft_temperature,
            .seed = @bitCast(f.draft_seed),
            .top_k = f.top_k,
            .top_p = f.top_p,
            .min_p = f.min_p,
        };
        try body.appendSlice(a, @as(*const [DraftLane.words]i32, @ptrCast(&lane)));
        inline for (.{ f.stop_ids, f.draft_ids, f.round_ms }) |xs| try body.appendSlice(a, @ptrCast(xs.slice()));
    }
    errdefer self.breakTensorLink();
    const mask = fs[0].suppress_mask;
    if (mask.ctx != null and !self.draft_mask_sent) try sendDraftMask(self, .{ .ctx = mask.ctx });
    try sendPluginStep(self.split_link, .{ OP_PLUGIN_TP_DRAFT, @intCast(fs.len), @intCast(body.items.len), @backingInt(kind), 0, 0, 0, 0 }, body.items, .{});
    self.exchanges += 1;
}

fn sendDraftMask(self: *Peer, mask: mlx.mlx_array) !void {
    const n = mlx.mlx_array_size(mask);
    const data = mlx.mlx_array_data_bool(mask) orelse return error.DistBadMessage;
    const words = try std.heap.c_allocator.alloc(i32, (n + 3) / 4);
    defer std.heap.c_allocator.free(words);
    @memset(words, 0);
    @memcpy(std.mem.sliceAsBytes(words)[0..n], std.mem.sliceAsBytes(data[0..n]));
    try sendPluginStep(self.split_link, .{ OP_PLUGIN_TP_MASK, @intCast(n), 0, 0, 0, 0, 0, 0 }, words, .{});
    self.draft_mask_sent = true;
}

/// What rank 0 kept of `rounds`: a worker whose own rounds read differently has left lockstep.
fn commitMsg(rounds: []const abi.Round, verified: bool) Msg {
    var crc: std.hash.Crc32 = .init();
    for (rounds) |*r| {
        crc.update(std.mem.asBytes(&[_]u32{ r.accepted, r.n, r.rows, r.next_token }));
        crc.update(std.mem.sliceAsBytes(r.tokens[0..r.n]));
    }
    return .{ OP_PLUGIN_TP_COMMIT, @intCast(rounds.len), @bitCast(crc.final()), @intFromBool(verified), 0, 0, 0, 0 };
}

/// Closes rounds that every rank ran whole. The caller ends the group where this fails, or `broadcastPluginTpFinish`.
pub fn broadcastPluginTpCommit(self: *Peer, rounds: []const abi.Round) !void {
    try sendPluginStep(self.split_link, commitMsg(rounds, false), &.{}, .{});
    self.exchanges += 1;
}

/// Closes the verifies that every rank holds open (`open_rounds`), `accepted[k]` drafts kept of each.
pub fn broadcastPluginTpFinish(self: *Peer, accepted: []const u32) !void {
    const rounds = self.open_rounds[0..accepted.len];
    for (rounds, accepted) |*r, n| r.accepted = n;
    try sendPluginStep(self.split_link, commitMsg(rounds, true), @ptrCast(accepted), .{});
    self.exchanges += 1;
}

pub const TensorWorker = struct {
    allocator: std.mem.Allocator,
    config: *const model_mod.ModelConfig,
    bound: *const plugin_driver.Bound,
    s: mlx.mlx_stream,
    base: cache_ops.Slot,
    limit: u32,
    selected: u32 = 0,
    newest: u32 = 0,
    legacy_pos: usize = 0,
    /// Rows of the last step when it was a verify: its recurrent layers hold the state after each of them.
    verified: u32 = 0,
    /// Set on a rank that can mirror prompts. Without slots (`limit == 0`) it then holds one named generation.
    prefix: ?*tensor_prefix.Worker = null,
    /// The load, for its native drafter.
    xfm: ?*Transformer = null,
    /// The rounds this rank ran, until rank zero's commit: nothing else may arrive before it.
    n_open: usize = 0,
    verify_open: bool = false,
    rounds: [plugin_driver.max_native_group]abi.Round = undefined,
    /// The open rounds': a verify keeps its cache handle until the finish.
    draft_ctx: [plugin_driver.max_native_group]ForwardCtx = undefined,
    /// Set where rank 0 drafts with the MTP head. Such a group holds one live request.
    head: ?*tensor_head.Worker = null,
    states: std.AutoHashMapUnmanaged(u32, State) = .empty,
    /// The media rows of the step in hand.
    media: mlx.mlx_array = .{},

    pub const State = struct {
        kv: KVCache,
        ssm: []SSMCacheEntry,
        pos: usize = 0,
        /// What a snapshot of this generation has to match (`tensor_prefix`).
        prompt: std.ArrayList(u32) = .empty,
        /// The request's ablation (`arm`); its tables are the worker's own.
        ablation: ?ablation_req.Request = null,

        pub fn slot(st: *State) cache_ops.Slot {
            return .{ .kv = &st.kv, .ssm = st.ssm };
        }
    };

    pub fn deinit(self: *TensorWorker) void {
        var it = self.states.iterator();
        while (it.next()) |e| self.drop(e.key_ptr.*, e.value_ptr);
        self.states.deinit(self.allocator);
    }

    fn drop(self: *TensorWorker, gen: u32, st: *State) void {
        if (self.bound.table.release_slot) |release_slot| release_slot(self.bound.model, gen);
        if (self.bound.host_prefix) |h| h.release(gen);
        for (st.ssm) |*e| Loaded.freeEntry(e);
        self.allocator.free(st.ssm);
        st.kv.deinit();
        st.prompt.deinit(self.allocator);
        if (st.ablation) |a| for ([_][]const f32{ a.direction, a.read }) |t| self.allocator.free(t);
    }

    /// New generations start with a singleton prompt or its restore. A delayed step cannot reopen a freed generation.
    pub fn state(self: *TensorWorker, gen: u32, pos: u32) !*State {
        if (self.states.getPtr(gen)) |st| return st;
        if (gen == 0 or pos != 0 or self.states.count() >= @max(self.limit, 1)) return error.DistBadMessage;
        if (gen != ForwardCtx.shell_slot and @as(i32, @bitCast(gen -% self.newest)) <= 0) return error.DistBadMessage;
        const a = self.allocator;
        try self.states.ensureUnusedCapacity(a, 1);
        var kv = try KVCache.initWithConfig(a, @intCast(self.base.kv.entries.len), self.base.kv.config);
        errdefer kv.deinit();
        const ssm = try a.alloc(SSMCacheEntry, self.base.ssm.len);
        for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        self.states.putAssumeCapacityNoClobber(gen, .{ .kv = kv, .ssm = ssm });
        if (gen != ForwardCtx.shell_slot) self.newest = gen;
        return self.states.getPtr(gen).?;
    }

    pub fn payloadLen(self: *const TensorWorker, m: Msg) !c_int {
        if (m[0] == OP_PLUGIN_TP or m[0] == OP_PLUGIN_TP_HEAD) return if (m[1] > 1) m[1] else 0;
        switch (m[0]) {
            OP_PLUGIN_TP_MASK => return if (m[1] > 0) @divFloor(m[1] - 1, 4) + 1 else error.DistBadMessage,
            OP_PLUGIN_TP_DRAFT, OP_PLUGIN_TP_COMMIT => {
                if (m[1] <= 0 or m[1] > plugin_driver.max_native_group) return error.DistBadMessage;
                return if (m[0] == OP_PLUGIN_TP_DRAFT) m[2] else if (m[3] != 0) m[1] else 0;
            },
            else => {},
        }
        if (m[0] != OP_PLUGIN_TP_BATCH) return 0;
        if (m[1] <= 0 or m[1] > max_tensor_batch or m[1] > self.limit or m[2] != m[1] or
            m[4] != @backingInt(abi.Mode.batched_rows)) return error.DistBadMessage;
        return @intCast(tpBatchLen(@intCast(m[1]), @intCast(m[2])));
    }

    /// The media rows that follow a step's tokens, null for none. This rank's own count and width size the receive, so a
    /// header that disagrees is refused first.
    fn mediaOf(self: *const TensorWorker, m: Msg, body: []const i32) !?struct { shape: [3]c_int, dtype: mlx.mlx_dtype } {
        if (m[0] != OP_PLUGIN_TP or m[7] >> 2 == 0) return null;
        const c = self.config;
        const k = @import("../generate.zig").countSpliceRows(if (m[1] == 1) m[5..6] else body, c.image_token_id, c.audio_token_id, c.video_token_id);
        const dtype: usize = @intCast((m[7] >> 2) & 3);
        if (!c.caps().tensor_media or m[7] & 1 == 0 or dtype == 0 or k == 0 or m[7] >> 4 != k) return error.DistPeerDiverged;
        return .{ .shape = .{ 1, @intCast(k), @intCast(c.hidden_size) }, .dtype = media_dtypes[dtype - 1] };
    }

    /// Receives what follows the header `m` and runs it.
    fn take(self: *TensorWorker, link: wire.Link, m: Msg) !void {
        if (m[0] == OP_PLUGIN_TP_ARM) return self.arm(link, m);
        const len = try self.payloadLen(m);
        const payload = if (len == 0) mlx.mlx_array{} else try link.recvNow(&.{len}, .int32, 0);
        defer if (payload.ctx != null) {
            _ = mlx.mlx_array_free(payload);
        };
        const body: []const i32 = if (len == 0) &.{} else (mlx.mlx_array_data_int32(payload) orelse return error.DistBadMessage)[0..@intCast(len)];
        if (try self.mediaOf(m, body)) |r| self.media = try link.recvNow(&r.shape, r.dtype, 0);
        defer if (self.media.ctx != null) {
            _ = mlx.mlx_array_free(self.media);
            self.media = .{};
        };
        try self.handle(m, body);
    }

    pub fn handle(self: *TensorWorker, m: Msg, body: []const i32) !void {
        if (body.len != try self.payloadLen(m)) return error.DistBadMessage;
        if (self.n_open != 0 and m[0] != OP_PLUGIN_TP_COMMIT) return error.DistPeerDiverged;
        switch (m[0]) {
            OP_PLUGIN_TP_MASK => {
                const xfm = self.xfm orelse return error.DistBadMessage;
                if (xfm.suppress_mask) |old| _ = mlx.mlx_array_free(old);
                xfm.suppress_mask = mlx.mlx_array_new_data(body.ptr, &.{m[1]}, 1, .bool_);
            },
            OP_PLUGIN_TP_DRAFT => try self.draft(m, body),
            OP_PLUGIN_TP_COMMIT => try self.commit(m, body),
            OP_PLUGIN_TP_SELECT, OP_PLUGIN_TP_FREE => {
                if ((self.limit == 0 and self.prefix == null) or m[1] == 0) return error.DistBadMessage;
                const gen: u32 = @bitCast(m[1]);
                if (m[0] == OP_PLUGIN_TP_SELECT) {
                    self.selected = gen;
                } else {
                    // A late release of an older request leaves the running one's head history alone.
                    if (self.selected == gen) {
                        self.selected = 0;
                        if (self.head) |h| try h.reset();
                    }
                    if (self.states.fetchRemove(gen)) |e| {
                        var st = e.value;
                        self.drop(gen, &st);
                    }
                }
            },
            OP_PLUGIN_TP_BATCH => try self.batch(m, body),
            OP_PLUGIN_TP => try self.single(m, body),
            OP_PLUGIN_TP_HEAD => try (self.head orelse return error.DistBadMessage).step(m, body),
            else => return error.DistBadMessage,
        }
    }

    fn draft(self: *TensorWorker, m: Msg, body: []const i32) !void {
        const max = plugin_driver.max_native_group;
        const xfm = self.xfm orelse return error.DistBadMessage;
        const kind = std.enums.fromInt(DraftKind, m[3]) orelse return error.DistBadMessage;
        const n: usize = @intCast(m[1]);
        const rounds = self.rounds[0..n];
        var ctxs: [max]*ForwardCtx = undefined;
        var t1s: [max]u32 = undefined;
        var asks: [max]plugin_driver.RoundAsk = undefined;
        var rest = body;
        for (self.draft_ctx[0..n], ctxs[0..n], t1s[0..n], asks[0..n]) |*ctx, *c, *t1, *ask| {
            const lane: *const DraftLane = @ptrCast((try takeWords(&rest, DraftLane.words)).ptr);
            const st = self.states.getPtr(lane.slot) orelse return error.DistBadMessage;
            if (st.pos != lane.pos) return error.DistPeerDiverged;
            // The round reads its start off the cache, which a model that owns its state never appended to.
            st.kv.step = st.pos;
            ctx.* = .{ .cache = &st.kv, .moe_seq_offset = &st.pos, .ssm_entries = st.ssm, .capture_hidden = null, .vision_embeddings = null, .plugin_slot = lane.slot, .ablation = st.ablation };
            try plugin_settle.activate(xfm, ctx);
            c.* = ctx;
            t1.* = lane.token;
            ask.* = .{ .cap = lane.cap, .law = .{ .temperature = lane.temperature, .seed = @bitCast(lane.seed) }, .top_k = lane.top_k, .top_p = lane.top_p, .min_p = lane.min_p };
            ask.stops = @ptrCast(try takeWords(&rest, lane.stops));
            ask.copy = @ptrCast(try takeWords(&rest, lane.copy));
            ask.round_ms = @ptrCast(try takeWords(&rest, lane.ms));
        }
        switch (kind) {
            .step => rounds[0] = try plugin_driver.nativeRound(xfm, ctxs[0], t1s[0], asks[0]),
            .group => plugin_driver.nativeStepGroup(xfm, ctxs[0..n], t1s[0..n], asks[0..n], rounds) catch |e| {
                // Refused on rank zero too, which sends another kind of round next.
                return if (e == error.PluginStepGroupUnsupported) {} else e;
            },
            .verify => {
                var verified: [max]plugin_driver.Verified = undefined;
                if (n == 1) {
                    verified[0] = try plugin_driver.nativeVerify(xfm, ctxs[0], t1s[0], asks[0]);
                } else try plugin_driver.nativeVerifyGroup(xfm, ctxs[0..n], t1s[0..n], asks[0..n], verified[0..n]);
                defer for (verified[0..n]) |v| v.free();
                try plugin_driver.evalVerified(verified[0..n], rounds);
            },
        }
        self.verify_open = kind == .verify;
        self.n_open = n;
    }

    /// The next `n` words of a round's body.
    fn takeWords(rest: *[]const i32, n: usize) ![]const i32 {
        if (n > rest.len) return error.DistBadMessage;
        defer rest.* = rest.*[n..];
        return rest.*[0..n];
    }

    fn commit(self: *TensorWorker, m: Msg, counts: []const i32) !void {
        const n = self.n_open;
        if (m[1] != n or (m[3] != 0) != self.verify_open) return error.DistPeerDiverged;
        const rounds = self.rounds[0..n];
        // The digest below covers whatever count arrives.
        if (self.verify_open) for (rounds, counts) |*r, kept| {
            if (kept < 0 or kept >= r.n) return error.DistPeerDiverged;
            r.accepted = @intCast(kept);
        };
        if (!std.mem.eql(i32, &m, &commitMsg(rounds, self.verify_open))) return error.DistPeerDiverged;
        if (self.verify_open) {
            var ctxs: [plugin_driver.max_native_group]*ForwardCtx = undefined;
            for (self.draft_ctx[0..n], ctxs[0..n]) |*ctx, *c| c.* = ctx;
            if (n == 1) {
                _ = try plugin_driver.nativeFinish(self.xfm.?, ctxs[0], rounds[0].accepted);
            } else try plugin_driver.nativeFinishGroup(self.xfm.?, ctxs[0..n], @ptrCast(counts));
        }
        self.n_open = 0;
    }

    /// Opens a generation under its ablation. What rank zero cannot send is refused before a table is received.
    fn arm(self: *TensorWorker, link: wire.Link, m: Msg) !void {
        if (self.n_open != 0) return error.DistPeerDiverged;
        const caps = self.config.caps();
        const gen: u32 = @bitCast(m[1]);
        var w = try tpArmScalars(m) orelse return error.DistBadMessage;
        if (self.limit == 0 or !caps.ablation or (!caps.ablation_layers and (w.rows != 0 or w.sites != 0)) or
            (m[2] != 0 and m[2] != 1) or w.strength == 0 or self.states.contains(gen)) return error.DistBadMessage;
        const st = try self.state(gen, 0);
        try recvArmTables(link, &w, self.config.hidden_size);
        defer for ([_]mlx.mlx_array{ w.r, w.q }) |t| {
            _ = mlx.mlx_array_free(t);
        };
        const r = (mlx.mlx_array_data_float32(w.r) orelse return error.NoData)[0..mlx.mlx_array_size(w.r)];
        const q = (mlx.mlx_array_data_float32(w.q) orelse return error.NoData)[0..if (w.rows > 0) r.len else 0];
        const direction = try self.allocator.dupe(f32, r);
        errdefer self.allocator.free(direction);
        st.ablation = .{ .direction = direction, .read = try self.allocator.dupe(f32, q), .strength = w.strength, .key = w.key, .rows = w.rows, .sites = w.sites, .prefix = if (m[2] == 1) .shared else .isolated };
    }

    fn single(self: *TensorWorker, m: Msg, body: []const i32) !void {
        if (m[1] <= 0 or m[2] < 0 or m[3] < 0 or m[3] > 1 or m[5] < 0) return error.DistBadMessage;
        const rows: u32 = @intCast(m[1]);
        const pos: u32 = @intCast(joined(m[2], m[3]));
        const mode = std.enums.fromInt(abi.Mode, m[4]) orelse return error.DistBadMessage;
        const logits = std.enums.fromInt(abi.Logits, m[6]) orelse return error.DistBadMessage;
        const gen = self.selected;
        var slot = self.base;
        var off = &self.legacy_pos;
        if (self.limit != 0 or gen != 0) {
            if (self.limit != 0 and (mode == .verify or mode == .batched_rows)) return error.DistBadMessage;
            const st = try self.state(gen, pos);
            slot = st.slot();
            off = &st.pos;
            // Where the host keeps the caches of the one live request, a verify that missed steps back.
            const rewinds = self.limit == 0 and self.bound.host_prefix != null and pos < off.*;
            if (pos != off.* and gen != ForwardCtx.shell_slot and !rewinds) return error.DistPeerDiverged;
        }
        if (pos == 0 and (self.limit == 0 or off.* != 0)) {
            try slot.kv.reinit(@intCast(slot.kv.entries.len), slot.kv.config);
            for (slot.ssm) |*e| {
                Loaded.freeEntry(e);
                e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
            }
            if (self.head) |h| try h.reset();
        } else if (pos < off.*) {
            try self.rewind(slot, off.* - pos);
            try slot.kv.truncate(pos, self.s);
        } else if (pos > off.*) return error.DistPeerDiverged;
        if (self.verified != 0) for (slot.ssm) |*e| ssmFreeSpecCapture(e);
        self.verified = if (mode == .verify) rows else 0;
        const end = @as(usize, pos) + rows;
        const tok = [_]u32{@intCast(m[5])};
        try self.call(&.{
            .mode = mode,
            .logits = logits,
            .want_hidden = logits == .none or self.head != null,
            .prefill = m[7] & 1 != 0,
            .row_exact = m[7] & 2 != 0,
            .rows = rows,
            .tokens = .of(if (rows == 1) &tok else @ptrCast(body)),
            .media = .{ .ctx = self.media.ctx },
            .slots = .of(&.{gen}),
            .positions = .of(&.{pos}),
            .caches = .of(&.{slot.handle()}),
            .cache_ops = &cache_ops.ops,
            .eval_every = plugin_driver.evalEvery(self.config, self.bound.positions, rows, end, slot.kv.config.scheme != .off),
        });
        off.* = end;
    }

    /// Takes the recurrent layers back `dropped` rows. Only a verify files the states that allows.
    fn rewind(self: *TensorWorker, slot: cache_ops.Slot, dropped: usize) !void {
        for (slot.ssm) |*e| {
            if (e.ssm_state.ctx == null and e.conv_state.ctx == null) continue;
            if (dropped >= self.verified or e.spec_state_seq.ctx == null or e.spec_conv_input.ctx == null) {
                log.err("[dist] a recurrent layer cannot go back {d} rows: the last verify filed {d}\n", .{ dropped, self.verified });
                return error.DistPeerDiverged;
            }
            try ssmRollbackFromCapture(e, @intCast(self.verified - dropped - 1), self.verified, self.s);
        }
    }

    fn batch(self: *TensorWorker, m: Msg, body: []const i32) !void {
        const n: usize = @intCast(m[1]);
        const logits = std.enums.fromInt(abi.Logits, m[6]) orelse return error.DistBadMessage;
        var slots: [max_tensor_batch]cache_ops.Slot = undefined;
        var handles: [max_tensor_batch]abi.Handle = undefined;
        var gens: [max_tensor_batch]u32 = undefined;
        var positions: [max_tensor_batch]u32 = undefined;
        for (body) |v| if (v < 0) return error.DistBadMessage;
        for (0..n) |i| {
            if (body[5 * i + 4] != 1) return error.DistBadMessage;
            const e = tpBatchState(body, n, i);
            const gen = std.math.cast(u32, e.gen) orelse return error.DistBadMessage;
            const st = self.states.getPtr(gen) orelse return error.DistBadMessage;
            if (e.p0 != st.pos or std.mem.indexOfScalar(u32, gens[0..i], gen) != null) return error.DistBadMessage;
            gens[i] = gen;
            positions[i] = std.math.cast(u32, e.p0) orelse return error.DistBadMessage;
            slots[i] = st.slot();
            handles[i] = slots[i].handle();
        }
        try self.call(&.{
            .mode = .batched_rows,
            .logits = logits,
            .want_hidden = logits == .none,
            .row_exact = m[7] & 2 != 0,
            .rows = 1,
            .tokens = .of(@ptrCast(body[5 * n ..])),
            .slots = .of(gens[0..n]),
            .positions = .of(positions[0..n]),
            .caches = .of(handles[0..n]),
            .cache_ops = &cache_ops.ops,
        });
        for (gens[0..n]) |gen| self.states.getPtr(gen).?.pos += 1;
    }

    fn call(self: *TensorWorker, f: *const abi.Forward) !void {
        if (self.prefix) |p| p.width = @max(p.width, f.rows * @as(u32, @intCast(f.slots.len)));
        var step = f.*;
        var ablated: plugin_driver.Ablated = .{};
        defer ablated.deinit();
        if (self.limit != 0) {
            var held: [max_tensor_batch]*const State = undefined;
            for (f.slots.slice(), held[0..f.slots.len]) |gen, *st| st.* = self.states.getPtr(gen).?;
            step.ablation = try ablated.of(State, held[0..f.slots.len]);
        }
        var out: abi.ForwardOut = .{};
        try plugin_driver.callTensor(self.bound, null, &step, &out, &.{});
        defer plugin_driver.freeOut(&out, &.{});
        const head = self.head orelse return;
        if (out.hidden.ctx == null) return error.PluginForwardFailed;
        head.keep(f.positions.slice()[0], .{ .ctx = out.hidden.ctx });
        out.hidden = .{};
    }
};

fn servePrefix(link: *const Link, worker: *TensorWorker, m: Msg) !Msg {
    const p = worker.prefix orelse return error.DistBadMessage;
    if (m[1] == @backingInt(tensor_prefix.Op.begin)) {
        if (m[5] <= 0) return error.DistBadMessage;
        const arr = try recvNow(link, &.{m[5]}, .int32, 0);
        defer _ = mlx.mlx_array_free(arr);
        const ids = mlx.mlx_array_data_int32(arr) orelse return error.DistBadMessage;
        return p.accept(worker, m, ids[0..@intCast(m[5])], 0);
    }
    var room: u64 = 0;
    var active: usize = 0;
    if (m[1] == @backingInt(tensor_prefix.Op.store) and mlx.mlx_get_active_memory(&active) == 0) {
        // Active memory holds every live generation. Keep room for one more step as wide as this rank has served.
        const bills = @import("../admission/bills.zig");
        const ceiling = @import("../../../host/registry/memory_ceiling.zig").idleCacheGpuMemoryCeiling(worker.config, active);
        room = ceiling -| active -| bills.prefillTransientReserve(worker.config, bills.defaultKvBits(worker.config), p.width);
    }
    return p.accept(worker, m, &.{}, room);
}

fn workerTensorPreflight(io: std.Io, dir: []const u8, config: *model_mod.ModelConfig, pl: Plan) !void {
    const preflight = @import("../runtime/preflight.zig");
    const sh = config.dist_shard.?;
    const bytes = try pluginRankBytes(dir, config, sh) orelse return;
    config.resident_bill = bytes;
    if (pl.skip_mem_preflight) return;
    const avail = preflight.availForLoad(null, io, bytes);
    if (preflight.memInsufficientForLoad(bytes, avail)) {
        log.err("[preflight] worker rank {d}/{d} needs {d} bytes including headroom, available {d}\n", .{ sh.rank, sh.size, preflight.loadRequirementBytes(bytes), avail });
        return error.InsufficientMemory;
    }
}

/// Worker (`rank > 0`): loads a tensor-sharded `ModelTable.dist` plugin and runs lockstep forwards.
fn servePluginTensor(io: std.Io, allocator: std.mem.Allocator, link: *const Link, dir: []const u8, config: *model_mod.ModelConfig, pl: Plan) !bool {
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
    if (!pl.stages) dropHead(config);
    workerTensorPreflight(io, dir, config, pl) catch |err| {
        fail.send(link, LOAD_FAILED);
        return err;
    };
    const s = mlx.gpuStream();
    var dist_ops = tensorOps(link, pl.prefill_overlap);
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
    var head: ?tensor_head.Worker = if (!pl.stages) null else tensor_head.Worker.load(io, allocator, bound, &b_cfg.parsed, dir, s) catch |err| {
        fail.send(link, LOAD_FAILED);
        return err;
    };
    defer if (head) |*h| h.deinit();

    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    const keeps = prefixWord(&xfm);
    try sendMsg(link, readyMsg(active, keeps, fit_key.pluginWord(b_cfg.table), draftWord(&xfm)), 0);
    log.info("[dist] worker rank {d} ready ({d} MiB resident, tensor 1/{d})\n", .{ link.rank, active >> 20, link.size });

    var prefix: tensor_prefix.Worker = .{ .xfm = &xfm, .allocator = allocator };
    defer prefix.deinit();
    var worker: TensorWorker = .{
        .allocator = allocator,
        .config = config,
        .bound = bound,
        .s = s,
        .base = .{ .kv = &xfm.cache, .ssm = xfm.ssm_entries orelse &.{} },
        .limit = pl.tensor_slots,
        .prefix = if (keeps != 0) &prefix else null,
        .xfm = &xfm,
        .head = if (head) |*h| h else null,
    };
    defer worker.deinit();
    var forwards: u64 = 0;
    while (true) {
        const m = try recvMsg(link, 0);
        if (m[0] == OP_STOP) break;
        if (m[0] == OP_RELEASE) return true;
        if (m[0] == OP_PLUGIN_PREFIX) {
            try sendMsg(link, try servePrefix(link, &worker, m), 0);
            continue;
        }
        try worker.take(wireOf(link), m);
        if (m[0] == OP_PLUGIN_TP or m[0] == OP_PLUGIN_TP_BATCH) {
            forwards += 1;
            if (forwards % 256 == 0 or (m[0] == OP_PLUGIN_TP and m[1] > 1)) {
                var peak: usize = 0;
                _ = mlx.mlx_get_peak_memory(&peak);
                if (m[0] == OP_PLUGIN_TP) {
                    const end = joined(m[2], m[3]) + @as(usize, @intCast(m[1]));
                    log.info("[dist] worker rank {d}: tensor forward {d}: {d} rows, now at {d} tokens, peak_bytes={d}\n", .{ link.rank, forwards, m[1], end, peak });
                } else log.info("[dist] worker rank {d}: tensor forward {d}: {d} rows, peak_bytes={d}\n", .{ link.rank, forwards, m[1], peak });
            }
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
        .tensor, .rows => return error.DistArchUnsupported,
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

test "modelIdentity pairs a whole pack with either dist-cut rank and distinguishes one extra byte" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(io, &path)];
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    const file = "model.safetensors";
    const whole = try dist_cut.writeTestPack(tmp.dir, file, null, 4);
    const id = try modelIdentity(io, a, dir);
    for (0..2) |rank| {
        _ = try dist_cut.writeTestPack(tmp.dir, file, @intCast(rank), 4);
        try std.testing.expectEqual(id, try modelIdentity(io, a, dir));
    }
    for ([_]?u32{ null, 0, 1 }) |rank| {
        try std.testing.expectEqual(whole + 1, try dist_cut.writeTestPack(tmp.dir, file, rank, 5));
        try std.testing.expect(id != try modelIdentity(io, a, dir));
    }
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
    const got = Bell.acceptRank(listener, 10_000, null).?;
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

test "the bell watcher notices a hangup even with an unread ring" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    const host: Bell = .{ .fd = sv[0] };
    const worker: Bell = .{ .fd = sv[1] };
    defer _ = std.c.close(host.fd);
    defer _ = std.c.close(worker.fd);
    try host.ring();
    try std.testing.expectEqual(@as(c_int, 0), std.c.shutdown(host.fd, 2));
    const Watch = struct {
        fn run(b: Bell, gone: *std.atomic.Value(bool)) void {
            gone.store(b.untilGone(), .release);
        }
    };
    var gone = std.atomic.Value(bool).init(false);
    const thread = try std.Thread.spawn(.{}, Watch.run, .{ worker, &gone });
    defer thread.join();
    for (0..100) |_| {
        if (gone.load(.acquire)) break;
        crt.sleepMs(10);
    }
    const saw_hangup = gone.load(.acquire);
    // Draining the ring also lets a watcher that missed the hangup finish before the join.
    try std.testing.expectEqual(Bell.msg_byte, try worker.wait());
    try std.testing.expect(saw_hangup);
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
    const host = Bell.acceptRank(listener, 10_000, null).?.bell;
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
        host.bells[1] = Bell.acceptRank(listener, 10_000, null).?.bell;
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

test "dist N-rank: past a pair a bell is taken only from a named cable port or the coordinator's network" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // `lo0` stands in for a cable port: loopback is the only network a test has.
    var buf: [32]Subnet = undefined;
    const cases = [_]struct { device: []const u8, coordinator: []const u8, taken: bool }{
        .{ .device = "-,rdma_lo0,rdma_en99", .coordinator = "10.254.77.1:39451", .taken = true },
        .{ .device = "-,rdma_en98,rdma_en99", .coordinator = "127.0.0.1:39451", .taken = true },
        .{ .device = "-,rdma_en98,rdma_en99", .coordinator = "10.254.77.1:39451", .taken = false },
    };
    for (cases) |c| {
        const allowed = try bellSubnets(.{ .rank = 0, .size = 3, .coordinator = c.coordinator, .device = c.device }, &buf);
        const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39451 };
        const listener = Bell.listen(coord, 2);
        try std.testing.expect(listener >= 0);
        defer _ = std.c.close(listener);
        const worker = Bell.connect(coord, 1);
        try std.testing.expect(worker.open());
        defer _ = std.c.close(worker.fd);
        const got = Bell.acceptRank(listener, 10_000, allowed);
        defer if (got) |g| {
            _ = std.c.close(g.bell.fd);
        };
        try std.testing.expectEqual(c.taken, got != null);
    }
}

test "dist N-rank: another host cannot take a connected worker's rank; a gone worker's rank is free" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const coord: Coordinator = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = 39461 };
    var rv: Rendezvous = .{ .listener = Bell.listen(coord, 2), .size = 3 };
    try std.testing.expect(rv.listener >= 0);
    defer rv.close();
    // The worker's bell, from an address other than the one the newcomer dials from.
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    rv.bells[1] = .{ .fd = sv[0] };
    rv.from[1] = .{ 10, 254, 77, 2 };
    const worker: Bell = .{ .fd = sv[1] };
    const t = try std.Thread.spawn(.{}, Rendezvous.run, .{&rv});
    defer {
        rv.stop.store(true, .release);
        t.join();
    }
    const other = Bell.connect(coord, 1);
    try std.testing.expect(other.open());
    defer _ = std.c.close(other.fd);
    // Refused: its connection ends, and the worker's bell is still the one that rings.
    var fds = [_]std.posix.pollfd{.{ .fd = other.fd, .events = std.posix.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(@as(usize, 1), try std.posix.poll(&fds, 3000));
    try std.testing.expectError(error.DistPeerGone, other.wait());
    try rv.bells[1].ring();
    try std.testing.expectEqual(Bell.msg_byte, try worker.wait());

    _ = std.c.close(worker.fd);
    const next = Bell.connect(coord, 1);
    defer _ = std.c.close(next.fd);
    var waited: u32 = 0;
    while (rv.seen() != 0b10 or std.mem.eql(u8, &rv.from[1], &.{ 10, 254, 77, 2 })) : (waited += 10) {
        try std.testing.expect(waited < 3000);
        crt.sleepMs(10);
    }
    rv.lock();
    defer rv.mu.unlock();
    try rv.bells[1].ring();
    try std.testing.expectEqual(Bell.msg_byte, try next.wait());
}

// Bar: a join that failed past the first ring is never read again, which would wait on a worker that waits on us.
test "dist: after a failed join a load fails at once instead of ringing the worker again" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const st = cluster();
    const saved = .{ st.group, st.joined_link, st.join_failed, st.joined.load(.acquire), st.copies[1].load(.acquire) };
    defer {
        st.group = saved[0];
        st.joined_link = saved[1];
        st.join_failed = saved[2];
        st.joined.store(saved[3], .release);
        st.copies[1].store(saved[4], .release);
        st.peer_slot = null;
    }
    // The read end of a pipe stands for a bell that cannot be rung.
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&fds));
    defer for (fds) |fd| {
        _ = std.c.close(fd);
    };
    var link: Link = .{ .group = undefined, .rank = 0, .size = 2 };
    link.bells[1] = .{ .fd = fds[0] };
    st.group = .{ .io = std.testing.io, .allocator = std.testing.allocator, .mode = .pipeline, .model = "/m/x", .split = null };
    st.joined_link = link;
    st.join_failed = false;
    st.peer_slot = null;
    st.copies[1].store(-1, .release);
    st.joined.store(true, .release);
    try std.testing.expectError(error.DistPeerGone, join());
    try std.testing.expectError(error.DistJoinFailed, join());
}

test "dist N-rank: in the host watcher a partial step time cannot hide another worker leaving" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var link: Link = .{ .group = undefined, .rank = 0, .size = 3 };
    var first: [2]std.c.fd_t = undefined;
    var second: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &first));
    defer for (first) |fd| {
        _ = std.c.close(fd);
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &second));
    defer for (second) |fd| {
        _ = std.c.close(fd);
    };
    link.bells[1] = .{ .fd = first[0] };
    link.bells[2] = .{ .fd = second[0] };
    // Bound a blocking read on rank 1 so a regression reports the wrong rank instead of hanging.
    const timeout = std.c.timeval{ .sec = 1, .usec = 0 };
    try std.posix.setsockopt(first[0], std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&timeout));
    try (Bell{ .fd = first[1] }).writeAll(&.{1});
    try std.testing.expectEqual(@as(c_int, 0), std.c.shutdown(second[1], 2));
    var last: u32 = 0;
    try std.testing.expectEqual(@as(u32, 2), watchBells(&link, &last));
    try std.testing.expectEqual(@as(u32, 0), last);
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

// Bar: a failed step ends the worker of a group that drafts, which may wait in a sum, and leaves a plain group's bell open.
test "dist: a failed step ends the workers of a drafting group through their bells" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ false, false } }) |drafts| {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
        defer for (fds) |fd| {
            _ = std.c.close(fd);
        };
        var p: Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 2 }, .mode = .tensor, .model = "", .split = null, .ready = true, .head_steps = drafts[0], .native_drafts = drafts[1] };
        p.link.bells[1] = .{ .fd = fds[0] };
        p.breakTensorLink();
        try std.testing.expect(p.failed and !p.ready);
        const worker: Bell = .{ .fd = fds[1] };
        if (drafts[0] or drafts[1]) {
            try std.testing.expectError(error.DistPeerGone, worker.wait());
        } else {
            try p.link.bells[1].ring();
            try std.testing.expectEqual(Bell.msg_byte, try worker.wait());
        }
    }
}

test "dist: after a failed DeepSeek-V4.1 step no later one goes out, by header or by bell" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    cluster().peer_slot = .{ .link = .{ .group = undefined, .rank = 0, .size = 2 }, .mode = .tensor, .model = "", .split = null, .ready = true };
    cluster().tp_live = TpLive.after(7, 3, false);
    defer {
        cluster().peer_slot = null;
        cluster().tp_live = null;
    }
    dsv41TpFailed();
    try std.testing.expect(!try dsv41TpPipe(7, 3));
    try std.testing.expectError(error.DistWorkerLoadFailed, dsv41TpStep(&.{5}, 3, false, false, false, 7, null));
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

test "dist: hello accepts our wire identity and refuses other identities and legacy versions" {
    const t = std.testing;
    const here: Hello = .{ .avail_mib = 100, .total_mib = 128, .name_len = 3 };
    var m = here.msg();
    try t.expectEqual(WIRE_ID, m[1]);
    try t.expectEqual(here, try Hello.parse(m));
    try t.expectEqual(null, otherWireId(m));
    for ([_]i32{ 7, 8, 9, 10, 0x5408_760d, m[1] ^ 1 }) |id| {
        m[1] = id;
        try t.expectError(error.DistProtocolMismatch, Hello.parse(m));
        try t.expectEqual(id, otherWireId(m).?);
    }
    m[0] = 0;
    try t.expectEqual(null, otherWireId(m));
    m[1] = WIRE_ID;
    try t.expectError(error.DistProtocolMismatch, Hello.parse(m));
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
    try std.testing.expectEqual(@as(u32, 2), sendEach(4, Sender{ .tried = &tried }));
    try std.testing.expect(!tried[0] and tried[1] and tried[2] and tried[3]);
}

test "dist: a worker that left is sent neither the stop nor the release, so rank 0's SIGTERM is not held by it" {
    const Sender = struct {
        tried: *[max_ranks]bool,
        fn send(self: @This(), rank: u32) !void {
            self.tried[rank] = true;
        }
    };
    cluster().lost_rank.store(2, .release);
    defer cluster().lost_rank.store(0, .release);
    var tried: [max_ranks]bool = @splat(false);
    try std.testing.expectEqual(@as(u32, 2), sendEach(4, Sender{ .tried = &tried }));
    try std.testing.expect(tried[1] and !tried[2] and tried[3]);
}

test "dist: a cache-only forward header tells the last rank to keep its result" {
    const sh = [_]c_int{ 1, 2048, 2560 };
    const back = forwardHeader(&sh, 4096, .bfloat16, true);
    const only = forwardHeader(&sh, 4096, .bfloat16, false);
    try std.testing.expectEqual(@as(i32, 0), back[7]);
    try std.testing.expectEqual(@as(i32, 1), only[7]);
    try std.testing.expectEqualSlices(i32, back[0..7], only[0..7]);
}

test "dist N-rank: a plan kept past a failed load refuses a load that wants other DSpark stages" {
    const on: Shard = .{ .rank = 0, .size = 4, .stages = true };
    const off: Shard = .{ .rank = 0, .size = 4 };
    try samePlannedStages(on, true);
    try samePlannedStages(off, false);
    try std.testing.expectError(error.DistPlanStale, samePlannedStages(off, true));
    try std.testing.expectError(error.DistPlanStale, samePlannedStages(on, false));
}

test "dist: rank 0's DeepSeek-V4.1 tensor plan carries the fused MoE cap its own load runs, and a worker loads with it" {
    const t = std.testing;
    const c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .hidden_size = 64, .num_experts = 4 };
    const pl = try dsv41TensorPlan(&c, true);
    try t.expectEqual(@as(u8, @intCast(dsv41_mod.tpMoeRowsWanted())), pl.moe_rows);
    const id: u64 = 0x1234_5678_9abc_def0;
    var got = try Plan.parse(pl.msg(4));
    try t.expectEqual(id, try got.takeIdMsg(pl.idMsg(id)));
    try t.expect(got.moe_rows == pl.moe_rows and got.stages and got.sum == pl.sum and got.head8 == pl.head8);
    try t.expectEqual(@as(usize, pl.moe_rows), dsv41WorkerOpts(&c, got, "/m/V41").tp_moe_rows.?);
}

test "dist: a worker runs rank 0's fused MoE cap over its own; a cap past its launches and an older peer are refused" {
    const t = std.testing;
    const c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .hidden_size = 64, .num_experts = 4 };
    var pl = try dsv41TensorPlan(&c, false);
    var got = try Plan.parse(pl.msg(4));
    // Neither GPU's own cap, a non-NAX one's and a NAX one's: a value fixed or dropped on the way fails on any machine.
    for ([_]usize{ 6, 8, dsv41_mod.tp_moe_cap }) |rows| {
        pl.moe_rows = @intCast(rows);
        _ = try got.takeIdMsg(pl.idMsg(1));
        try t.expectEqual(rows, dsv41WorkerOpts(&c, got, "/m/V41").tp_moe_rows.?);
    }
    var past = pl.idMsg(1);
    for ([_]i32{ dsv41_mod.tp_moe_cap + 1, -1 }) |rows| {
        past[6] = rows;
        try t.expectError(error.DistBadMessage, got.takeIdMsg(past));
    }
    try t.expectEqual(@as(u8, dsv41_mod.tp_moe_cap), got.moe_rows);
    // A version 6 peer fixed its cap at build time.
    var old = (Hello{ .avail_mib = 1, .total_mib = 2 }).msg();
    old[1] = 6;
    try t.expectError(error.DistProtocolMismatch, Hello.parse(old));
}

test "dist N-rank: past a pair DeepSeek-V4.1's and Qwen4's tensor splits form a group, only where their widths divide" {
    var c: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .num_attention_heads = 64, .dsv4_o_groups = 8, .moe_intermediate_size = 2304 };
    try groupFits(.tensor, &c, 2);
    try groupFits(.tensor, &c, 4);
    try groupFits(.pipeline, &c, 2);
    try std.testing.expectError(error.DistShardUneven, groupFits(.tensor, &c, 3));
    try std.testing.expectError(error.DistNeedsPair, groupFits(.pipeline, &c, 4));
    try groupFits(.rows, &c, 4);
    try groupFits(.rows, &c, 8);
    var q: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .num_hidden_layers = 8, .num_experts = 4, .moe_intermediate_size = 512 };
    try groupFits(.tensor, &q, 2);
    try groupFits(.tensor, &q, 4);
    try groupFits(.tensor, &q, 8);
    try std.testing.expectEqual(Shard{ .rank = 0, .size = 4 }, try tensorPlanShard(&q, 4));
    // 512 wide in 64-wide quant groups: three Macs, or sixteen, cannot each take whole groups.
    try std.testing.expectError(error.DistShardUneven, groupFits(.tensor, &q, 3));
    // A Qwen4 group runs the lockstep forward on every Mac (workers load through the plugin driver); no other
    // in-tree model does.
    try std.testing.expect(lockstepTensor(&q, 2));
    try std.testing.expect(lockstepTensor(&q, 4));
    try std.testing.expect(!lockstepTensor(&q, 3));
    try std.testing.expect(!lockstepTensor(&c, 2));
}

test "dist: head steps want MTP on, one live request and a plugin that splits one head, and without them no rank loads it" {
    const table: abi.ModelTable = undefined;
    const Case = struct { splits: bool = true, layout: abi.MtpLayout = .in_checkpoint, heads: u32 = 1, slots: u32 = 0, mtp: bool = true, steps: bool = false };
    for ([_]Case{ .{ .steps = true }, .{ .splits = false }, .{ .layout = .none }, .{ .heads = 2 }, .{ .slots = 1 }, .{ .mtp = false } }) |c| {
        var b: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .tensor_drafts = c.splits }, .spec = .{ .mtp_layout = c.layout, .mtp_heads = c.heads } } };
        const cfg: model_mod.ModelConfig = .{ .plugin = &b };
        errdefer std.debug.print("{any}\n", .{c});
        try std.testing.expectEqual(c.steps, headSteps(&cfg, c.slots, c.mtp));
        dropHead(&cfg);
        try std.testing.expectEqual(if (c.splits) .none else c.layout, b.parsed.spec.mtp_layout);
    }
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
    tp_cfg.model_type = "deepseek_v41";
    try std.testing.expectError(error.DistNeedsPair, groupFits(.tensor, &tp_cfg, 3));

    // Pipeline-only plugin without `supports_tensor` is refused for N=4 tensor and takes full share.
    try std.testing.expectError(error.DistNeedsPair, groupFits(.tensor, &pp_cfg, 4));
    try std.testing.expectEqual(@as(u64, 800), shareForRanks(g4, &pp_cfg, 800, &.{ 60, 40, 40, 40 }));
    try std.testing.expectError(error.DistArchUnsupported, tensorPlanShard(&pp_cfg, 4));
}

test "dist preflight: plugin rank bytes on the host before and after planning and on the worker" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest; // a cluster exists only on macOS
    const T = struct {
        fn supports(_: *const abi.Parsed, n: u32) callconv(.c) bool {
            return n == 2;
        }
        fn bill(_: *const abi.Parsed, dir: abi.Str, settings: abi.Str, rank: u32, size: u32, out: *u64) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, dir.slice(), "/m/Toy") or size != 2) return abi.Verdict.refuse(.failed, "wrong pack or group");
            out.* = (if (std.mem.indexOf(u8, settings.slice(), "\"accel\":false") != null) @as(u64, 211) else 311) + rank;
            return .ok;
        }
        fn whole(_: *const abi.Parsed, _: abi.Str, _: abi.Str, _: u64, _: *u64) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.failed, "unexpected whole pack scan");
        }
        fn refuse(_: *const abi.Parsed, _: abi.Str, _: abi.Str, _: u32, _: u32, _: *u64) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.failed, "bad rank header");
        }
    };
    const preflight = @import("../runtime/preflight.zig");
    const io = std.testing.io;
    const a = std.testing.allocator;
    const dir = "/m/Toy";
    var hooks: abi.DistHooks = .{ .plan = undefined, .serve = undefined, .supports_tensor = &T.supports };
    const table: abi.ModelTable = .{
        .name = .of("toy_tp"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = &.{ .resident_bytes = &T.whole },
        .dist = &hooks,
    };
    var binding: plugin_config.Binding = .{ .table = &table };
    var cfg: model_mod.ModelConfig = .{ .num_hidden_layers = 8, .plugin = &binding };
    cluster().group = .{ .io = io, .allocator = a, .mode = .tensor, .model = dir, .split = null };
    defer cluster().group = null;
    cluster().joined.store(true, .release);
    defer cluster().joined.store(false, .release);
    cluster().free_mib[1].store(40, .release);
    defer cluster().free_mib[1].store(0, .release);
    try std.testing.expectEqual(480, try hostShare(dir, &cfg, 800));
    hooks.rank_bytes = &T.bill;
    try std.testing.expectEqual(311, try hostShare(dir, &cfg, 800));
    cfg.accel_declined = true;
    try std.testing.expectEqual(211, try hostShare(dir, &cfg, 800));
    cfg.accel_declined = false;
    try std.testing.expectEqual(311, try preflight.residentModelDiskBytes(a, io, dir, &cfg));
    cluster().peer_slot = .{ .link = undefined, .mode = .tensor, .model = dir, .split = null, .planned = true };
    defer cluster().peer_slot = null;
    try std.testing.expectEqual(311, try hostShare(dir, &cfg, 800));
    try std.testing.expectEqual(800, try hostShare("/m/Other", &cfg, 800));
    cfg.dist_shard = .{ .rank = 1, .size = 2 };
    const mem = @import("../../../sdk/util/system.zig").memoryOverrides();
    const saved = mem.*;
    defer mem.* = saved;
    mem.load_available = preflight.loadRequirementBytes(312);
    var pl: Plan = .{ .mode = .tensor, .span = .{ .start = 0, .end = 8, .total = 8 }, .hidden = 0, .experts = 0 };
    try workerTensorPreflight(io, dir, &cfg, pl);
    try std.testing.expectEqual(312, cfg.resident_bill);
    mem.load_available = preflight.loadRequirementBytes(312) - 1;
    try std.testing.expectError(error.InsufficientMemory, workerTensorPreflight(io, dir, &cfg, pl));
    pl.skip_mem_preflight = true;
    try workerTensorPreflight(io, dir, &cfg, pl);
    pl.skip_mem_preflight = false;
    hooks.rank_bytes = null;
    try workerTensorPreflight(io, dir, &cfg, pl);
    hooks.rank_bytes = &T.refuse;
    try std.testing.expectError(error.ResidentBytesRefused, workerTensorPreflight(io, dir, &cfg, pl));
    cfg.dist_shard = null;
    try std.testing.expectError(error.ResidentBytesRefused, preflight.residentModelDiskBytes(a, io, dir, &cfg));
}

test "dist: what a worker's released part held counts as just unloaded before its next plan" {
    const registry = @import("../../../host/registry/registry.zig");
    const mark = &registry.generations().last_unload;
    const saved = mark.*;
    defer mark.* = saved;
    mark.* = .{};
    const Plans = struct {
        const held = 8 << 20;
        served: u32 = 0,
        freed: u64 = 0,
        pool: usize = 0,
        fn serveNext(p: *@This()) !bool {
            p.served += 1;
            if (p.served == 2) {
                p.freed = registry.generations().last_unload.bytes;
                _ = mlx.mlx_get_cache_memory(&p.pool);
                return false;
            }
            const cpu = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cpu);
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_zeros(&part, &.{held}, 1, .uint8, cpu));
            try evalOne(part);
            return true;
        }
    };
    var plans: Plans = .{};
    try servePlans(&plans);
    try std.testing.expectEqual(2, plans.served);
    try std.testing.expect(plans.freed >= Plans.held);
    try std.testing.expectEqual(0, plans.pool);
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

test "dist: an unload forgets what the loaded model measured, so the next job gathers beside its reloaded worker" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest; // a cluster exists only on macOS
    cluster().peer_slot = .{ .link = .{ .group = undefined, .rank = 0, .size = 1 }, .mode = .rows, .model = "/m/H3", .split = null, .planned = true, .ready = true, .host_calib_us = 5, .link_bytes_per_us = 3 };
    defer cluster().peer_slot = null;
    release();
    try std.testing.expectEqual(0, peer().?.host_calib_us);
    try std.testing.expectEqual(0, peer().?.link_bytes_per_us);
}

test "shutdown reads a worker's reply to the plan before its stop, and sends none to one that refused" {
    const Workers = struct {
        refuses: bool,
        owed: bool = true,
        stops: u32 = 0,
        // A worker blocked sending its reply takes no message: a stop sent first would wait forever.
        blocked_stops: u32 = 0,
        fn awaitReady(w: *@This()) !void {
            w.owed = false;
            if (w.refuses) return error.DistWorkerLoadFailed;
        }
        fn send(w: *@This(), _: u32) !void {
            if (w.owed) w.blocked_stops += 1 else w.stops += 1;
        }
    };
    for ([_]bool{ false, true }) |refuses| {
        var p: Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 2 }, .mode = .tensor, .model = "/m/N", .split = null, .planned = true };
        var w: Workers = .{ .refuses = refuses };
        stopWorkers(&p, &w);
        try std.testing.expectEqual(@as(u32, 0), w.blocked_stops);
        try std.testing.expectEqual(@as(u32, @intFromBool(!refuses)), w.stops);
    }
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
    try checkHost(.{ .rank = 0, .size = 2, .coordinator = "10.0.0.1:5", .device = "rdma_en1" });
    try checkHost(.{ .rank = 0, .size = 2, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1" });
    try checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3" });
    try checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3" });
    try checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3,rdma_en4,rdma_en5,rdma_en6,rdma_en7" });
    try checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,rdma_en1,rdma_en2,rdma_en3,rdma_en4,rdma_en5,rdma_en6,rdma_en7" });
    try std.testing.expectError(error.InvalidArgs, checkHost(.{ .rank = 0, .size = 1, .coordinator = "10.0.0.1:5", .device = "-" }));
    try std.testing.expectError(error.InvalidArgs, checkHost(.{ .rank = 0, .size = max_ranks + 1, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f,g,h" }));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 4, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,a,b,c" }));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 8, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f,g" }));
    try checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "-,a,b,c" });
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 0, .size = 4, .coordinator = "10.0.0.1:5", .device = "rdma_en1" }));
    try std.testing.expectError(error.DistDeviceList, checkHost(.{ .rank = 0, .size = 8, .coordinator = "10.0.0.1:5", .device = "-,a,b,c,d,e,f" }));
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
        const s4 = (try hostShare(mdir, &q, 4800)).?;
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

test "dist N-rank: Qwen4 stays in lockstep after the host applies its expert shard" {
    for ([_]u32{ 2, 4, 8 }) |size| {
        var q: model_mod.ModelConfig = .{
            .model_type = "qwen4_exp",
            .num_experts = 256,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .quant_group_size = 64,
        };
        try groupFits(.tensor, &q, size);
        try std.testing.expect(lockstepTensor(&q, size));
        try q.applyShard(try tensorPlanShard(&q, size));
        try std.testing.expect(lockstepTensor(&q, size));
        if (size != 2) try std.testing.expect(!lockstepTensor(&q, 2));
    }
}

test "dist: raw releases pair only with the same params.json and weight sizes" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = "nano" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "abc" });
    const id = try modelIdentity(io, a, path);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "abcd" });
    try std.testing.expect(id != try modelIdentity(io, a, path));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "abc" });
    try std.testing.expectEqual(id, try modelIdentity(io, a, path));
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = "flash" });
    try std.testing.expect(id != try modelIdentity(io, a, path));
}

test "dist: prefill overlap follows rank zero's tensor pair plan" {
    for ([_]bool{ false, true }) |on| {
        const pl: Plan = .{ .mode = .tensor, .span = .{ .start = 0, .end = 2, .total = 2 }, .hidden = 128, .experts = 0, .prefill_overlap = on };
        var got = try Plan.parse(pl.msg(4));
        for ([_]u32{ 0, 1, 32, std.math.maxInt(u29) }) |slots| {
            var sent = pl;
            sent.tensor_slots = slots;
            sent.tensor_media = slots == 1;
            sent.skip_mem_preflight = slots == 32;
            try std.testing.expectEqual(@as(u64, 42), try got.takeIdMsg(sent.idMsg(42)));
            try std.testing.expectEqual(slots, got.tensor_slots);
            try std.testing.expectEqual(slots == 1, got.tensor_media);
            try std.testing.expectEqual(slots == 32, got.skip_mem_preflight);
            try std.testing.expectEqual(on, got.prefill_overlap);
        }
        for ([_]u32{ 2, 4 }) |n| {
            const link: Link = .{ .rank = 1, .size = n, .group = undefined };
            const d = tensorOps(&link, got.prefill_overlap);
            try std.testing.expectEqual(on and n == 2, d.prefill_halves != null);
        }
    }
}

/// The workers of a tensor group on rank zero's own thread, for tests: each runs a message as rank zero sends it.
pub const TensorLoopback = struct {
    workers: [max_ranks]TensorWorker = undefined,
    size: u32,
    msg: [max_ranks]Msg = undefined,
    /// What ended a worker. A real link does not tell rank zero, nor does this one.
    ended: [max_ranks]?anyerror = @splat(null),
    /// The rank that is gone when rank zero sends `op`.
    lost: ?struct { rank: u32, op: i32 } = null,
    /// An ablation's header and tables, which each worker takes with its own receives.
    arming: [max_ranks]MediaPipe = @splat(.{}),

    const vt: wire.Link.VTable = .{ .send_op = send, .send_now = body, .recv_op = undefined, .recv_now = undefined };

    /// Serves `loads[1..]` as the workers of `loads[0]` and returns rank zero's peer, every READY taken.
    pub fn open(self: *TensorLoopback, loads: []const *Transformer, slots: u32) Peer {
        self.* = .{ .size = @intCast(loads.len) };
        var p: Peer = .{ .mode = .tensor, .link = .{ .group = undefined, .rank = 0, .size = self.size }, .model = "", .split = null, .ready = true, .tensor_slots = slots, .split_link = .{ .vt = &vt, .ctx = self, .rank = 0, .size = self.size } };
        for (loads[1..], self.workers[1..loads.len], p.remotes[1..loads.len]) |xfm, *w, *r| {
            w.* = .{ .allocator = std.testing.allocator, .config = &xfm.config, .bound = xfm.plugin.?, .s = xfm.s, .base = .{ .kv = &xfm.cache }, .limit = slots, .xfm = xfm };
            r.takeReady(readyMsg(0, 0, 0, draftWord(xfm)));
        }
        return p;
    }

    pub fn close(self: *TensorLoopback) void {
        for (self.workers[1..self.size]) |*w| w.deinit();
    }

    fn get(ctx: *const anyopaque) *TensorLoopback {
        return @ptrCast(@alignCast(@constCast(ctx)));
    }

    fn send(ctx: *const anyopaque, m: Msg, rank: u32) !void {
        const self = get(ctx);
        if (self.lost) |l| if (l.rank == rank and l.op == m[0]) return error.DistPeerGone;
        if (m[0] == OP_PLUGIN_TP_ARM) return self.arming[rank].link(0).sendOp(m, 1);
        self.msg[rank] = m;
        const len = self.workers[rank].payloadLen(m) catch |e| {
            self.ended[rank] = e;
            return;
        };
        if (len == 0) self.run(rank, &.{});
    }

    fn body(ctx: *const anyopaque, a: mlx.mlx_array, rank: u32) !void {
        const self = get(ctx);
        const arming = &self.arming[rank];
        if (arming.n_ops == 0) return self.run(rank, mlx.mlx_array_data_int32(a).?[0..mlx.mlx_array_size(a)]);
        try arming.link(0).sendNow(a, 1);
        if (arming.n_sent == 2 and self.ended[rank] == null) arming.deliver(&self.workers[rank]) catch |e| {
            self.ended[rank] = e;
        };
    }

    fn run(self: *TensorLoopback, rank: u32, data: []const i32) void {
        if (self.ended[rank] == null) self.workers[rank].handle(self.msg[rank], data) catch |e| {
            self.ended[rank] = e;
        };
    }
};

test "dist: a worker with another version of the model's plugin is refused" {
    const t = std.testing;
    const own = fit_key.word(&.{ "glm", "0.2.0" });
    const other = fit_key.word(&.{ "glm", "0.3.0" });
    // 0: a model of the server's own.
    for ([_]struct { host: i32, worker: i32, same: bool }{
        .{ .host = own, .worker = own, .same = true },
        .{ .host = own, .worker = other, .same = false },
        .{ .host = 0, .worker = own, .same = true },
        .{ .host = own, .worker = 0, .same = true },
    }) |c| {
        var p: Peer = .{ .mode = .tensor, .link = .{ .group = undefined, .rank = 0, .size = 4 }, .model = "", .split = null, .plugin = c.host };
        p.remotes[3].takeReady(readyMsg(0, 0, c.worker, 0));
        if (c.same) try p.samePlugin(3) else try t.expectError(error.DistPluginMismatch, p.samePlugin(3));
    }
}

test "dist: plugin tensor batch preserves slot order and frees each generation before reuse" {
    const settle = @import("../plugin/settle.zig");
    const Fixture = struct {
        worker: TensorWorker,
        msg: Msg = undefined,
        batches: usize = 0,
        freed: usize = 0,
        const vt: wire.Link.VTable = .{ .send_op = send, .send_now = body, .recv_op = undefined, .recv_now = undefined };
        fn get(ctx: *const anyopaque) *@This() {
            return @ptrCast(@alignCast(@constCast(ctx)));
        }
        fn send(ctx: *const anyopaque, m: Msg, _: u32) !void {
            const f = get(ctx);
            f.msg = m;
            if (try f.worker.payloadLen(m) == 0) try f.worker.handle(m, &.{});
        }
        fn body(ctx: *const anyopaque, a: mlx.mlx_array, _: u32) !void {
            const f = get(ctx);
            try f.worker.handle(f.msg, mlx.mlx_array_data_int32(a).?[0..mlx.mlx_array_size(a)]);
        }
        fn release(ctx: *anyopaque, _: u32) callconv(.c) void {
            get(ctx).freed += 1;
        }
        fn forward(ctx: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (f.want_hidden and f.logits != .none) return .refuse(.unsupported, "no hidden rows with logits");
            if (f.mode == .decode and !f.prefill) return .refuse(.failed, "lost prompt tail");
            if (f.mode == .batched_rows) {
                if (!std.mem.eql(u32, f.slots.slice(), &.{ 3, 1, 2 }) or !std.mem.eql(u32, f.positions.slice(), &.{ 1, 3, 2 }) or
                    !std.mem.eql(u32, f.tokens.slice(), &.{ 9, 7, 8 })) return .refuse(.failed, "wrong row order");
                for (f.slots.slice(), f.caches.slice()) |id, h| {
                    const slot: *cache_ops.Slot = @ptrCast(@alignCast(h.?));
                    if (slot.kv != get(ctx).worker.base.kv and slot.kv != &get(ctx).worker.states.getPtr(id).?.kv) return .refuse(.failed, "wrong cache");
                }
                get(ctx).batches += 1;
            }
            out.logits = .{ .ctx = mlx.mlx_array_new_data(f.tokens.ptr.?, &.{@intCast(f.tokens.len)}, 1, .int32).ctx };
            return .ok;
        }
    };
    var table: abi.ModelTable = undefined;
    table.forward = &Fixture.forward;
    table.release_slot = &Fixture.release;
    table.name = .of("fixture");
    var binding: plugin_config.Binding = .{ .table = &table };
    var xfm: @import("../transformer.zig").Transformer = undefined;
    xfm.allocator = std.testing.allocator;
    xfm.config = .{ .plugin = &binding };
    xfm.batched_kv_append_override = null;
    xfm.s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(xfm.s);
    var kv = try KVCache.init(std.testing.allocator, 1);
    defer kv.deinit();
    const sent: Plan = .{ .mode = .tensor, .span = .{ .start = 0, .end = 1, .total = 1 }, .hidden = 1, .experts = 0, .tensor_slots = 3 };
    var received = try Plan.parse(sent.msg(0));
    _ = try received.takeIdMsg(sent.idMsg(7));
    var ssm: [1]SSMCacheEntry = undefined;
    var fixture: Fixture = undefined;
    var host_peer: Peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .tensor_slots = sent.tensor_slots, .split_link = .{ .vt = &Fixture.vt, .ctx = &fixture, .rank = 0, .size = 2 } };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = &fixture, .dist_peer = &host_peer };
    xfm.plugin = &bound;
    fixture = .{ .worker = .{ .allocator = std.testing.allocator, .config = &xfm.config, .bound = &bound, .s = xfm.s, .base = .{ .kv = &kv, .ssm = &ssm }, .limit = received.tensor_slots } };
    defer fixture.worker.deinit();
    try broadcastPluginTpStep(&host_peer, &.{ .mode = .prefill, .rows = 1, .tokens = .of(&.{5}), .slots = .of(&.{ForwardCtx.shell_slot}), .positions = .of(&.{0}) });
    var ctx: [3]ForwardCtx = @splat(.{ .cache = &kv, .moe_seq_offset = undefined, .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null });
    for (0..16) |cycle| {
        for (&ctx, 0..) |*c, i| {
            const id = settle.slotId(&bound, c);
            const tokens = ([_]u32{ 5, 6, 7 })[i..];
            try broadcastPluginTpStep(&host_peer, &.{ .mode = if (i == 2) .decode else .prefill, .prefill = true, .rows = @intCast(tokens.len), .tokens = .of(tokens), .slots = .of(&.{id}), .positions = .of(&.{0}) });
        }
        try std.testing.expectEqual(3, fixture.worker.states.count());
        if (cycle == 0) {
            const order = [_]*ForwardCtx{ &ctx[2], &ctx[0], &ctx[1] };
            var hidden: ?[]mlx.mlx_array = null;
            try std.testing.expectError(error.PluginForwardUnsupported, plugin_driver.forwardBatched(&xfm, &bound, &.{ 9, 7, 8 }, &order, &.{ 1, 3, 2 }, &hidden));
            try std.testing.expectEqual(0, fixture.batches);
            const rows = try plugin_driver.forwardBatched(&xfm, &bound, &.{ 9, 7, 8 }, &order, &.{ 1, 3, 2 }, null);
            defer {
                for (rows) |r| _ = mlx.mlx_array_free(r);
                std.testing.allocator.free(rows);
            }
            try std.testing.expectEqual(2, fixture.batches);
        }
        for (&ctx) |*c| settle.release(&xfm, c);
        try std.testing.expectEqual(0, fixture.worker.states.count());
        try std.testing.expectEqual(0, bound.tensor_live);
    }
    try std.testing.expectEqual(2 + 16 * 3 * 2, fixture.freed);
    try std.testing.expectError(error.DistBadMessage, fixture.worker.state(1, 0));
}

test "dist: plugin tensor batch refuses layer capture before rank one waits in a sum" {
    const Pair = struct {
        worker: TensorWorker,
        step: ?Msg = null,

        const Rank = struct { id: u32, host_sum: *std.Io.Event };
        const vt: wire.Link.VTable = .{ .send_op = send, .send_now = undefined, .recv_op = undefined, .recv_now = undefined };
        fn send(ctx: *const anyopaque, m: Msg, dst: u32) !void {
            const pair: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
            try std.testing.expectEqual(1, dst);
            if (m[0] == OP_PLUGIN_TP_SELECT) return pair.worker.handle(m, &.{});
            // Deliver the queued step after rank zero has either joined the sum or refused.
            pair.step = m;
        }
        fn forward(ctx: *anyopaque, f: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const rank: *const Rank = @ptrCast(@alignCast(ctx));
            if (f.capture_layers.len != 0) return .refuse(.unsupported, "no layer capture");
            if (rank.id == 0) {
                rank.host_sum.set(std.testing.io);
            } else {
                rank.host_sum.waitTimeout(std.testing.io, .{ .duration = .{ .raw = .fromSeconds(1), .clock = .awake } }) catch |err| {
                    std.debug.print("rank one waiting for rank zero in the first sum: {t}\n", .{err});
                    return .refuse(.failed, "rank one timed out in the first sum");
                };
            }
            return .ok;
        }
    };
    var table: abi.ModelTable = undefined;
    table.forward = &Pair.forward;
    table.release_slot = null;
    table.name = .of("pair");
    var sum: std.Io.Event = .unset;
    var rank0: Pair.Rank = .{ .id = 0, .host_sum = &sum };
    var rank1: Pair.Rank = .{ .id = 1, .host_sum = &sum };
    const bound: plugin_driver.Bound = .{ .table = &table, .model = &rank0 };
    const worker_bound: plugin_driver.Bound = .{ .table = &table, .model = &rank1 };
    var kv = try KVCache.init(std.testing.allocator, 1);
    defer kv.deinit();
    var pair: Pair = .{ .worker = .{
        .allocator = std.testing.allocator,
        .config = &.{},
        .bound = &worker_bound,
        .s = mlx.mlx_default_cpu_stream_new(),
        .base = .{ .kv = &kv },
        .limit = 2,
    } };
    defer _ = mlx.mlx_stream_free(pair.worker.s);
    defer pair.worker.deinit();
    var host: Peer = .{
        .mode = .tensor,
        .link = undefined,
        .model = "",
        .split = null,
        .ready = true,
        .tensor_slots = 2,
        .split_link = .{ .vt = &Pair.vt, .ctx = &pair, .rank = 0, .size = 2 },
    };
    var f: abi.Forward = .{
        .mode = .prefill,
        .rows = 1,
        .tokens = .of(&.{5}),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{pair.worker.base.handle()}),
        .capture_layers = .of(&.{0}),
    };
    var captured = [_]abi.Array{.{}};
    var out: abi.ForwardOut = .{ .captured = &captured };
    const result = plugin_driver.callTensor(&bound, &host, &f, &out, &captured);
    if (pair.step) |step| try pair.worker.handle(step, &.{});
    try std.testing.expectError(error.PluginForwardUnsupported, result);
    try std.testing.expect(pair.step == null and pair.worker.selected == 0 and host.ready and !host.failed);

    f.capture_layers = .{};
    f.logits = .none;
    f.want_hidden = true;
    try plugin_driver.callTensor(&bound, &host, &f, &out, &.{});
    try pair.worker.handle(pair.step.?, &.{});
    try std.testing.expectEqual(1, pair.worker.states.get(1).?.pos);
}

test "tensor prefix one-token suffix preserves prefill and row exact in decode mode" {
    const t = std.testing;
    const Ranks = struct {
        worker: TensorWorker = undefined,
        prefill: bool = false,
        row_exact: bool = false,

        const vt: wire.Link.VTable = .{ .send_op = send, .send_now = undefined, .recv_op = undefined, .recv_now = undefined };
        fn send(ctx: *const anyopaque, m: Msg, _: u32) !void {
            const r: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
            try r.worker.handle(m, &.{});
        }
        fn forward(ctx: *anyopaque, f: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.prefill = f.prefill;
            r.row_exact = f.row_exact;
            return if (f.mode == .decode and f.slots.slice()[0] == r.worker.selected) .ok else .refuse(.failed, "wrong step");
        }
    };
    var ranks: Ranks = .{};
    var table: abi.ModelTable = undefined;
    table.forward = &Ranks.forward;
    table.release_slot = null;
    table.name = .of("mirror");
    const bound: plugin_driver.Bound = .{ .table = &table, .model = &ranks };
    var kv = try KVCache.init(t.allocator, 1);
    defer kv.deinit();
    var prefix: tensor_prefix.Worker = .{ .xfm = undefined, .allocator = t.allocator };
    ranks.worker = .{ .allocator = t.allocator, .config = &.{}, .bound = &bound, .s = mlx.mlx_default_cpu_stream_new(), .base = .{ .kv = &kv }, .limit = 0, .prefix = &prefix };
    defer _ = mlx.mlx_stream_free(ranks.worker.s);
    defer ranks.worker.deinit();
    var host: Peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .split_link = .{ .vt = &Ranks.vt, .ctx = &ranks, .rank = 0, .size = 2 } };
    var f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{16}), .slots = .of(&.{7}), .positions = .of(&.{0}), .prefill = true };
    // Another worker declined: this one keeps the single unnamed cache and hears no flags.
    try broadcastPluginTpStep(&host, &f);
    try t.expect(!ranks.prefill and ranks.worker.states.count() == 0 and ranks.worker.legacy_pos == 1);
    host.mirror_prefix = true;
    try host.select(7);
    (try ranks.worker.state(7, 0)).pos = 3;
    f.positions = .of(&.{3});
    try broadcastPluginTpStep(&host, &f);
    try t.expect(ranks.prefill and !ranks.row_exact and ranks.worker.states.get(7).?.pos == 4);
    f.prefill = false;
    f.row_exact = true;
    f.positions = .of(&.{4});
    try broadcastPluginTpStep(&host, &f);
    try t.expect(!ranks.prefill and ranks.row_exact and ranks.worker.states.get(7).?.pos == 5);
    // Only the worker keeps the position it stands at: it ends on a step beside it.
    try t.expectError(error.DistPeerDiverged, ranks.worker.handle(.{ OP_PLUGIN_TP, 1, 4, 0, @backingInt(abi.Mode.decode), 16, 0, 2 }, &.{}));
    host.link.size = 2;
    try t.expect(!host.workersSupportPrefix());
    host.remotes[1].prefix_capable = true;
    host.tensor_slots = 1;
    try t.expect(host.workersSupportPrefix());
    // What a worker says of its prompt states: none, kept, or also taken from inside a step.
    for ([_]i32{ 0, 1, 2 }) |word| {
        host.remotes[1].takeReady(readyMsg(0, word, 0, 0));
        try t.expect(host.workersSupportPrefix() == (word > 0) and host.workersFold() == (word == 2));
    }
}

/// Rank zero's messages in order. The worker takes them with its own receives, and one no send matches would hang.
pub const MediaPipe = struct {
    ops: [8]Msg = undefined,
    n_ops: usize = 0,
    sent: [8]mlx.mlx_array = undefined,
    n_sent: usize = 0,
    received: usize = 0,
    /// Every payload send fails.
    broken: bool = false,

    const vt: wire.Link.VTable = .{ .send_op = sendOp, .send_now = send, .recv_op = undefined, .recv_now = recv };

    pub fn link(p: *MediaPipe, rank: u32) wire.Link {
        return .{ .vt = &vt, .ctx = p, .rank = rank, .size = 2 };
    }
    fn get(ctx: *const anyopaque) *MediaPipe {
        return @ptrCast(@alignCast(@constCast(ctx)));
    }
    fn sendOp(ctx: *const anyopaque, m: Msg, _: u32) !void {
        const p = get(ctx);
        p.ops[p.n_ops] = m;
        p.n_ops += 1;
    }
    fn send(ctx: *const anyopaque, x: mlx.mlx_array, _: u32) !void {
        const p = get(ctx);
        // Rows still to compute could fail with the worker already in its receive.
        if (p.broken or !mlx.arrayIsAvailable(x)) return error.WouldHang;
        p.sent[p.n_sent] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&p.sent[p.n_sent], x));
        p.n_sent += 1;
    }
    fn recv(ctx: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, _: u32) !mlx.mlx_array {
        const p = get(ctx);
        if (p.received == p.n_sent) return error.WouldHang;
        const x = p.sent[p.received];
        if (!std.mem.eql(c_int, mlx.getShape(x), shape) or mlx.mlx_array_dtype(x) != dtype) return error.WouldHang;
        p.received += 1;
        return x;
    }
    /// The worker runs all rank zero sent, down to the last payload.
    pub fn deliver(p: *MediaPipe, worker: *TensorWorker) !void {
        for (p.ops[0..p.n_ops]) |m| try worker.take(p.link(1), m);
        try std.testing.expectEqual(p.n_sent, p.received);
        p.* = .{};
    }
};

/// One rank of a plugin that keeps the bytes of the media rows its last forward got.
const MediaRank = struct {
    bytes: [32]u8 = undefined,
    len: usize = 0,

    fn forward(ctx: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        const r: *MediaRank = @ptrCast(@alignCast(ctx));
        r.len = 0;
        if (f.media.ctx != null) {
            const x: mlx.mlx_array = .{ .ctx = f.media.ctx };
            const sh = mlx.getShape(x);
            if (f.media_offset != 0 or sh.len != 3 or sh[0] != 1 or sh[2] != 2) return .refuse(.failed, "not this step's rows");
            r.len = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
            @memcpy(r.bytes[0..r.len], mlx.mlx_array_data_uint8(x).?[0..r.len]);
        }
        out.logits = .{ .ctx = mlx.mlx_array_new_data(f.tokens.ptr.?, &.{@intCast(f.tokens.len)}, 1, .int32).ctx };
        return .ok;
    }
};

test "dist: a prompt step brings each tensor rank the media rows of its own placeholders" {
    const t = std.testing;
    var table: abi.ModelTable = undefined;
    table.forward = &MediaRank.forward;
    table.release_slot = null;
    table.name = .of("fixture");
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .images = true, .tensor_media = true, .owns_decode_state = true } } };
    const s = mlx.mlx_default_cpu_stream_new();
    var xfm = try @import("../modules/shell.zig").moduleShell(t.allocator, .{ .plugin = &binding, .num_hidden_layers = 0, .hidden_size = 2, .image_token_id = 9 }, s);
    defer xfm.deinit();
    var ranks: [2]MediaRank = @splat(.{});
    var pipe: MediaPipe = .{};
    const worker_bound: plugin_driver.Bound = .{ .table = &table, .model = &ranks[1] };
    var worker: TensorWorker = .{ .allocator = t.allocator, .config = &xfm.config, .bound = &worker_bound, .s = s, .base = .{ .kv = &xfm.cache }, .limit = 2 };
    defer worker.deinit();
    var host: Peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .tensor_slots = 2, .split_link = pipe.link(0) };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = &ranks[0], .dist_peer = &host };
    xfm.plugin = &bound;
    defer xfm.plugin = null;

    const values = mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4, 5, 6 }, &.{ 1, 3, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(values);
    const wide = mlx.mlx_array_new_data(&@as([12]f32, @splat(1)), &.{ 1, 4, 3 }, 3, .float32);
    defer _ = mlx.mlx_array_free(wide);
    const ints = mlx.mlx_array_new_data(&@as([8]i32, @splat(1)), &.{ 1, 4, 2 }, 3, .int32);
    defer _ = mlx.mlx_array_free(ints);
    // Two live requests, then the one-request group of a plugin without `tensor_batched`.
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32, .bfloat16 }, [_]u32{ 2, 2, 0 }) |dtype, slots| {
        worker.limit = slots;
        host.tensor_slots = slots;
        var media = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(media);
        try mlx.check(mlx.mlx_astype(&media, values, dtype, s));
        try mlx.check(mlx.mlx_array_eval(media));
        const row = 2 * mlx.mlx_array_itemsize(media);
        var caches: [2]KVCache = .{ try KVCache.init(t.allocator, 0), try KVCache.init(t.allocator, 0) };
        defer for (&caches) |*c| c.deinit();
        var pos: [2]usize = @splat(0);
        var image: ForwardCtx = .{ .cache = &caches[0], .moe_seq_offset = &pos[0], .capture_hidden = null, .vision_embeddings = media, .ssm_entries = null };
        var text: ForwardCtx = .{ .cache = &caches[1], .moe_seq_offset = &pos[1], .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null };

        const Step = struct { ctx: *ForwardCtx, ids: []const i32, offset: usize = 0, k: usize = 0, prefill: bool = true };
        for ([_]Step{
            .{ .ctx = &image, .ids = &.{ 5, 9, 9, 6 }, .k = 2 },
            .{ .ctx = &text, .ids = &.{ 9, 6 } },
            .{ .ctx = &image, .ids = &.{9}, .offset = 2, .k = 1 },
            .{ .ctx = &image, .ids = &.{ 7, 8 }, .offset = 3 },
            .{ .ctx = &image, .ids = &.{9}, .offset = 3, .prefill = false },
        }) |step| {
            if (slots == 0 and step.ctx == &text) continue;
            const ids = mlx.mlx_array_new_data(step.ids.ptr, &.{ 1, @intCast(step.ids.len) }, 2, .int32);
            defer _ = mlx.mlx_array_free(ids);
            step.ctx.prefill = step.prefill;
            step.ctx.vision_splice_offset = step.offset;
            _ = mlx.mlx_array_free(try plugin_driver.forward(&xfm, &bound, step.ctx, ids));
            try t.expectEqual(@as(usize, @intFromBool(step.ids.len > 1)) + @intFromBool(step.k > 0), pipe.n_sent);
            try pipe.deliver(&worker);
            const want = mlx.mlx_array_data_uint8(media).?[step.offset * row ..][0 .. step.k * row];
            for (&ranks) |*r| try t.expectEqualSlices(u8, want, r.bytes[0..r.len]);
        }

        // Rows rank zero cannot hand out fail the request before a worker hears of the step: too few, too wide, integers.
        const two = mlx.mlx_array_new_data(&[_]i32{ 9, 9 }, &.{ 1, 2 }, 2, .int32);
        defer _ = mlx.mlx_array_free(two);
        image.prefill = true;
        image.vision_splice_offset = 2;
        for ([_]mlx.mlx_array{ media, wide, ints }) |bad| {
            image.vision_embeddings = bad;
            try t.expectError(error.PluginForwardUnsupported, plugin_driver.forward(&xfm, &bound, &image, two));
            try t.expect(pipe.n_ops == 0 and host.ready and !host.failed);
        }
        for ([_]*ForwardCtx{ &image, &text }) |c| @import("../plugin/settle.zig").release(&xfm, c);
        try pipe.deliver(&worker);
        try t.expectEqual(0, worker.states.count());
    }
}

test "dist: a tensor worker refuses a media header that disagrees with its own step before it receives" {
    const t = std.testing;
    var table: abi.ModelTable = undefined;
    table.release_slot = null;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .images = true, .tensor_media = true } } };
    const config: model_mod.ModelConfig = .{ .plugin = &binding, .hidden_size = 2, .image_token_id = 9 };
    var kv = try KVCache.init(t.allocator, 0);
    defer kv.deinit();
    const bound: plugin_driver.Bound = .{ .table = &table, .model = &kv };
    var worker: TensorWorker = .{ .allocator = t.allocator, .config = &config, .bound = &bound, .s = undefined, .base = .{ .kv = &kv }, .limit = 2 };
    defer worker.deinit();
    var pipe: MediaPipe = .{};
    // One placeholder: one bf16 row fits it.
    const fits = 1 | 1 << 2 | 1 << 4;
    const headers = [_]i32{ 1 | 1 << 2, 1 | 1 << 4, 1 << 2 | 1 << 4, 1 | 1 << 2 | 2 << 4, std.math.maxInt(i32), std.math.minInt(i32) | fits };
    for ([_]u32{ 2, 0 }) |limit| {
        worker.limit = limit;
        for (headers) |flags| try t.expectError(error.DistPeerDiverged, worker.take(pipe.link(1), .{ OP_PLUGIN_TP, 1, 0, 0, 0, 9, 0, flags }));
        try t.expectError(error.DistPeerDiverged, worker.take(pipe.link(1), .{ OP_PLUGIN_TP, 1, 0, 0, 0, 7, 0, fits }));
        try t.expectError(error.WouldHang, worker.take(pipe.link(1), .{ OP_PLUGIN_TP, 1, 0, 0, 0, 9, 0, fits }));
    }
    // A step's prefill and row-exact bits announce no rows.
    try t.expect(try worker.mediaOf(.{ OP_PLUGIN_TP, 1, 0, 0, 0, 9, 0, 3 }, &.{}) == null);
    binding.parsed.caps.tensor_media = false;
    try t.expectError(error.DistPeerDiverged, worker.take(pipe.link(1), .{ OP_PLUGIN_TP, 1, 0, 0, 0, 9, 0, fits }));
}

/// One rank of a plugin that keeps, byte for byte, the ablation table its last forward got.
pub const AblatedRank = struct {
    buf: [8192]u8 = undefined,
    len: usize = 0,

    fn forward(ctx: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        const r: *AblatedRank = @ptrCast(@alignCast(ctx));
        r.keep(f.ablation) catch return .refuse(.failed, "the table does not fit");
        out.logits = .{ .ctx = mlx.mlx_array_new_data(f.tokens.ptr.?, &.{@intCast(f.tokens.len)}, 1, .int32).ctx };
        return .ok;
    }
    pub fn keep(r: *AblatedRank, table: ?*const abi.Ablation) !void {
        r.len = 0;
        const a = table orelse return;
        var w: std.Io.Writer = .fixed(&r.buf);
        for ([_]mlx.mlx_array{ .{ .ctx = a.directions.ctx }, .{ .ctx = a.reads.ctx } }) |x| if (x.ctx != null) {
            try w.writeAll(std.mem.sliceAsBytes(mlx.getShape(x)));
            try w.writeAll(std.mem.sliceAsBytes(mlx.mlx_array_data_float32(x).?[0..mlx.mlx_array_size(x)]));
        };
        inline for (.{ a.strengths, a.keys, a.shared, a.rows, a.sites }) |s| try w.writeAll(std.mem.sliceAsBytes(s.slice()));
        r.len = w.end;
    }
};

test "dist: every tensor rank's forward gets the same ablation table, one request's and a mixed batch's" {
    const t = std.testing;
    const settle = @import("../plugin/settle.zig");
    var table: abi.ModelTable = undefined;
    table.forward = &AblatedRank.forward;
    table.release_slot = null;
    table.name = .of("fixture");
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .ablation = true, .ablation_layers = true, .owns_decode_state = true } } };
    const s = mlx.mlx_default_cpu_stream_new();
    var xfm = try @import("../modules/shell.zig").moduleShell(t.allocator, .{ .plugin = &binding, .num_hidden_layers = 0, .hidden_size = 2 }, s);
    defer xfm.deinit();
    var ranks: [2]AblatedRank = @splat(.{});
    var pipe: MediaPipe = .{};
    const worker_bound: plugin_driver.Bound = .{ .table = &table, .model = &ranks[1] };
    var worker: TensorWorker = .{ .allocator = t.allocator, .config = &xfm.config, .bound = &worker_bound, .s = s, .base = .{ .kv = &xfm.cache }, .limit = 3 };
    defer worker.deinit();
    var host: Peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .tensor_slots = 3, .split_link = pipe.link(0) };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = &ranks[0], .dist_peer = &host };
    xfm.plugin = &bound;
    defer xfm.plugin = null;

    const one: ablation_req.Request = .{ .direction = &.{ 0.6, 0.8 }, .strength = max_strength, .key = (1 << 63) + 5, .prefix = .shared };
    const layered: ablation_req.Request = .{ .direction = &.{ 1, 2, 3, 4, 5, 6 }, .read = &.{ 0, 1, 1, 0, 0.8, 0.6 }, .rows = 3, .sites = abi.ablation_site_attn, .strength = 0.5, .key = 7 };
    var caches: [3]KVCache = undefined;
    for (&caches) |*c| c.* = try KVCache.init(t.allocator, 0);
    defer for (&caches) |*c| c.deinit();
    var pos: [3]usize = @splat(0);
    var ctx: [3]ForwardCtx = undefined;
    for (&ctx, &caches, &pos, [_]?ablation_req.Request{ one, null, layered }) |*c, *kv, *p, a|
        c.* = .{ .cache = kv, .moe_seq_offset = p, .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null, .ablation = a };
    // A prompt and a decode step each: the tables travel ahead of the first alone.
    for ([_][]const i32{ &.{ 5, 6 }, &.{7} }) |tokens| for (&ctx) |*c| {
        const ids = mlx.mlx_array_new_data(tokens.ptr, &.{ 1, @intCast(tokens.len) }, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);
        c.prefill = tokens.len > 1;
        _ = mlx.mlx_array_free(try plugin_driver.forward(&xfm, &bound, c, ids));
        try t.expectEqual(c.prefill and c.ablation != null, pipe.ops[0][0] == OP_PLUGIN_TP_ARM);
        try pipe.deliver(&worker);
        try t.expectEqual(c.ablation != null, ranks[0].len > 0);
        try t.expectEqualSlices(u8, ranks[0].buf[0..ranks[0].len], ranks[1].buf[0..ranks[1].len]);
    };
    // All three, then the plain one beside the layered one once the other has ended.
    const all = [_]*ForwardCtx{ &ctx[2], &ctx[0], &ctx[1] };
    for ([_][]const *ForwardCtx{ &all, &.{ &ctx[1], &ctx[2] } }, [_]u32{ 3, 4 }) |group, at| {
        const rows = try plugin_driver.forwardBatched(&xfm, &bound, ([_]u32{ 7, 8, 9 })[0..group.len], group, ([_]u32{ at, at, at })[0..group.len], null);
        for (rows) |r| _ = mlx.mlx_array_free(r);
        t.allocator.free(rows);
        try t.expectEqual(1, pipe.n_ops);
        try pipe.deliver(&worker);
        try t.expect(ranks[0].len > 0);
        try t.expectEqualSlices(u8, ranks[0].buf[0..ranks[0].len], ranks[1].buf[0..ranks[1].len]);
        settle.release(&xfm, &ctx[0]);
        try pipe.deliver(&worker);
        try t.expectEqual(2, worker.states.count());
    }
    // A freed generation holds nothing: the test's allocator sees a table left behind.
    for (ctx[1..]) |*c| settle.release(&xfm, c);
    try pipe.deliver(&worker);
    try t.expectEqual(0, worker.states.count());
}

test "dist: a tensor worker refuses an ablation rank zero cannot send before it receives a table" {
    const t = std.testing;
    var table: abi.ModelTable = undefined;
    table.release_slot = null;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .ablation = true } } };
    const config: model_mod.ModelConfig = .{ .plugin = &binding, .hidden_size = 2 };
    var kv = try KVCache.init(t.allocator, 0);
    defer kv.deinit();
    const bound: plugin_driver.Bound = .{ .table = &table, .model = &kv };
    var worker: TensorWorker = .{ .allocator = t.allocator, .config = &config, .bound = &bound, .s = undefined, .base = .{ .kv = &kv }, .limit = 2 };
    defer worker.deinit();
    var pipe: MediaPipe = .{};
    const plain = pluginArmHeader(1, .isolated, &.{ .r = .{}, .q = .{}, .strength = 1, .key = 9 });
    // The generation, the share, then the scalars: none, too many rows, unknown sites, strength 0 and beyond the most.
    for ([_]usize{ 1, 2, 3, 3, 4, 5, 5 }, [_]i32{ 0, 2, -1, ablation_req.max_rows + 1, 16, 0, @bitCast(max_strength + 1) }) |at, bad| {
        var m = plain;
        m[at] = bad;
        try t.expectError(error.DistBadMessage, worker.take(pipe.link(1), m));
    }
    // Layers and sites need their own capability; no slots, no generation to keep them with.
    for ([_]usize{ 3, 4 }) |at| {
        var m = plain;
        m[at] = 1;
        try t.expectError(error.DistBadMessage, worker.take(pipe.link(1), m));
    }
    worker.limit = 0;
    try t.expectError(error.DistBadMessage, worker.take(pipe.link(1), plain));
    worker.limit = 2;
    binding.parsed.caps.ablation = false;
    try t.expectError(error.DistBadMessage, worker.take(pipe.link(1), plain));
    binding.parsed.caps.ablation = true;
    try t.expectEqual(0, worker.states.count());
    // The header those came from asks for its tables, once.
    try t.expectError(error.WouldHang, worker.take(pipe.link(1), plain));
    try t.expectError(error.DistBadMessage, worker.take(pipe.link(1), plain));
}

test "dist: an ablated step runs on no rank when the workers cannot ablate it" {
    const t = std.testing;
    var table: abi.ModelTable = undefined;
    table.forward = &AblatedRank.forward;
    table.release_slot = null;
    table.name = .of("fixture");
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .ablation = true, .owns_decode_state = true } } };
    const s = mlx.mlx_default_cpu_stream_new();
    var xfm = try @import("../modules/shell.zig").moduleShell(t.allocator, .{ .plugin = &binding, .num_hidden_layers = 0, .hidden_size = 2 }, s);
    defer xfm.deinit();
    const ids = mlx.mlx_array_new_data(&[_]i32{ 5, 6 }, &.{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    // A worker that holds no slots, then one whose table send fails.
    for ([_]u32{ 0, 2 }, [_]anyerror{ error.PluginForwardUnsupported, error.DistWorkerLoadFailed }) |slots, want| {
        var pipe: MediaPipe = .{ .broken = slots != 0 };
        var rank: AblatedRank = .{};
        var host: Peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .tensor_slots = slots, .split_link = pipe.link(0) };
        var bound: plugin_driver.Bound = .{ .table = &table, .model = &rank, .dist_peer = &host };
        xfm.plugin = &bound;
        defer xfm.plugin = null;
        var cache = try KVCache.init(t.allocator, 0);
        defer cache.deinit();
        var pos: usize = 0;
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &pos, .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null, .prefill = true, .ablation = .{ .direction = &.{ 0.6, 0.8 }, .strength = 1, .key = 5 } };
        try t.expectError(want, plugin_driver.forward(&xfm, &bound, &ctx, ids));
        for (pipe.ops[0..pipe.n_ops]) |m| try t.expectEqual(OP_PLUGIN_TP_ARM, m[0]);
        try t.expectEqual(@intFromBool(slots != 0), pipe.n_ops);
        try t.expectEqual(0, rank.len);
    }
}
