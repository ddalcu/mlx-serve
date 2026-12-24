//! Remote Valkey/Redis prefix-cache tier over RESP2: off-GPU-thread restores under hard wall-clock deadlines and async background exports.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../../env.zig");
const crt = @import("../../../sdk/util/crt.zig");
const os_mutex = @import("../../../sdk/util/os_mutex.zig");
const log = @import("../../../sdk/util/log.zig");
const valkey_url = @import("../../../sdk/util/valkey_url.zig");
const kv_quant = @import("../../../sdk/blocks/attention/kv_quant.zig");
const prefill_chunk = @import("../admission/prefill_chunk.zig");
const budget = @import("budget.zig");
const pack_identity = @import("pack_identity.zig");
const peer_transfer = @import("peer_transfer.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const requests = @import("../../../host/gpu_thread/requests.zig");
const HotCacheDigest = @import("../../../host/gpu_thread/scheduler.zig").HotCacheDigest;
const Metrics = @import("../../../host/metrics/metrics.zig").Metrics;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

const is_windows = builtin.os.tag == .windows;
const is_macos = builtin.os.tag == .macos;
const is_linux = builtin.os.tag == .linux;

pub const MIN_REMOTE_TOKENS: usize = 256;
const MAX_HKEYS_ITEMS: usize = 4096;
const MAX_HKEYS_BYTES: usize = 256 * 1024;
const MAX_QUEUED_JOBS: usize = 8;
const MAX_QUEUED_BYTES: usize = 1024 * 1024 * 1024;
/// Valkey's and Redis's default `proto-max-bulk-len`.
const DEFAULT_MAX_VALUE_BYTES: usize = 512 * 1024 * 1024;
const MIN_EXPORT_HEADROOM_BYTES: usize = 4096;
const META_DEADLINE_MS: i64 = 1_000;
const BLOB_DEADLINE_MS: i64 = 8_000;
const STORE_DEADLINE_MS: i64 = 15_000;
const COOLDOWN_MS: i64 = 5_000;

pub const Namespace = struct {
    hi: u64,
    lo: u64,

    pub fn compute(
        layout_key: u64,
        pack_id: u64,
        settings: u64,
        variant: u64,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
    ) Namespace {
        var h1 = std.hash.Wyhash.init(0x7661_6c6b_6579_6869);
        var h2 = std.hash.Wyhash.init(0x7661_6c6b_6579_6c6f);
        const fields = .{
            layout_key,
            pack_id,
            settings,
            variant,
            has_tools,
            @backingInt(quant.scheme),
            quant.bits,
            quant.group_size,
        };
        std.hash.autoHash(&h1, fields);
        std.hash.autoHash(&h2, fields);
        return .{ .hi = h1.final(), .lo = h2.final() };
    }
};

pub fn anchorHash(ids: []const u32) u64 {
    std.debug.assert(ids.len >= MIN_REMOTE_TOKENS);
    return std.hash.Wyhash.hash(0x616e_6368_6f72_3235, std.mem.sliceAsBytes(ids[0..MIN_REMOTE_TOKENS]));
}

pub fn prefixHash(ids: []const u32) u64 {
    return prefix_cache_mod.HotPrefixCache.prefixContentHash(ids);
}

pub fn formatIndexKey(buf: []u8, key_ns: []const u8, ns: Namespace, anchor: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}:kv:v1:idx:{x:0>16}{x:0>16}:{x:0>16}", .{ key_ns, ns.hi, ns.lo, anchor });
}

pub fn formatIndexField(buf: []u8, n: usize, hash: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{d}:{x:0>16}", .{ n, hash });
}

pub fn formatBlobKey(buf: []u8, key_ns: []const u8, ns: Namespace, n: usize, hash: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}:kv:v1:blob:{x:0>16}{x:0>16}:{d}:{x:0>16}", .{ key_ns, ns.hi, ns.lo, n, hash });
}

pub const Candidate = struct {
    n: usize,
    hash: u64,
};

pub fn parseIndexField(field: []const u8) ?Candidate {
    const colon = std.mem.indexOfScalar(u8, field, ':') orelse return null;
    if (colon == 0 or field.len - colon - 1 != 16) return null;
    const n = std.fmt.parseInt(usize, field[0..colon], 10) catch return null;
    const hash = std.fmt.parseInt(u64, field[colon + 1 ..], 16) catch return null;
    return .{ .n = n, .hash = hash };
}

pub fn rankCandidates(
    allocator: std.mem.Allocator,
    fields: []const []const u8,
    max_prefix: usize,
    local_best: usize,
) ![]Candidate {
    var list: std.ArrayList(Candidate) = .empty;
    errdefer list.deinit(allocator);
    for (fields) |f| {
        const c = parseIndexField(f) orelse continue;
        if (c.n >= MIN_REMOTE_TOKENS and c.n <= max_prefix and c.n > local_best) {
            try list.append(allocator, c);
        }
    }
    std.mem.sort(Candidate, list.items, {}, struct {
        fn desc(_: void, a: Candidate, b: Candidate) bool {
            return if (a.n != b.n) a.n > b.n else a.hash > b.hash;
        }
    }.desc);
    return list.toOwnedSlice(allocator);
}

const fd_t = if (is_windows) c_int else std.c.fd_t;

fn setNonblock(fd: fd_t) !void {
    if (comptime is_windows) return error.UnsupportedPlatform;
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    const flags = std.c.fcntl(fd, std.c.F.GETFL);
    if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) {
        return error.ConnectFailed;
    }
}

fn waitFd(fd: fd_t, events: i16, deadline_ms: i64) !void {
    if (comptime is_windows) return error.NotConnected;
    const rem = deadline_ms - crt.monotonicMs();
    if (rem <= 0) return error.TimedOut;
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
    const timeout: i32 = @intCast(@min(rem, std.math.maxInt(i32)));
    const ready = std.posix.poll(&fds, timeout) catch return error.ReadFailed;
    if (ready == 0) return error.TimedOut;
    if (fds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL) != 0) {
        return error.ReadFailed;
    }
}

const RespConn = struct {
    fd: fd_t = -1,
    rx_buf: [16 * 1024]u8 = undefined,
    rx_start: usize = 0,
    rx_end: usize = 0,

    fn close(self: *RespConn) void {
        if (comptime !is_windows) {
            if (self.fd >= 0) {
                _ = std.c.close(self.fd);
            }
        }
        self.* = .{};
    }

    fn isOpen(self: *const RespConn) bool {
        return if (comptime is_windows) false else self.fd >= 0;
    }

    fn writeAll(self: *RespConn, data: []const u8, deadline_ms: i64) !void {
        if (comptime is_windows) return error.NotConnected;
        if (self.fd < 0) return error.NotConnected;
        const flags: u32 = if (comptime is_linux) std.posix.MSG.NOSIGNAL else 0;
        var off: usize = 0;
        while (off < data.len) {
            if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
            const n = std.c.send(self.fd, data.ptr + off, data.len - off, flags);
            if (n > 0) {
                off += @intCast(n);
            } else if (n < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) {
                continue;
            } else if (n < 0 and std.c._errno().* == @backingInt(std.c.E.AGAIN)) {
                // A peer that closes during the wait refused the data, as one that closed before `send` did.
                waitFd(self.fd, std.posix.POLL.OUT, deadline_ms) catch |err|
                    return if (err == error.ReadFailed) error.WriteFailed else err;
            } else {
                return error.WriteFailed;
            }
        }
    }

    fn readChunk(self: *RespConn, dest: []u8, deadline_ms: i64) !usize {
        if (comptime is_windows) return error.NotConnected;
        if (self.fd < 0) return error.NotConnected;
        while (true) {
            if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
            const n = std.c.read(self.fd, dest.ptr, dest.len);
            if (n > 0) return @intCast(n);
            if (n == 0) return error.EndOfStream;
            const eno = std.c._errno().*;
            if (eno == @backingInt(std.c.E.INTR)) continue;
            if (eno != @backingInt(std.c.E.AGAIN)) return error.ReadFailed;
            try waitFd(self.fd, std.posix.POLL.IN, deadline_ms);
        }
    }

    fn readByte(self: *RespConn, deadline_ms: i64) !u8 {
        if (self.rx_start >= self.rx_end) {
            self.rx_start = 0;
            self.rx_end = try self.readChunk(&self.rx_buf, deadline_ms);
        }
        defer self.rx_start += 1;
        return self.rx_buf[self.rx_start];
    }

    fn readExact(self: *RespConn, dest: []u8, deadline_ms: i64) !void {
        var off: usize = @min(self.rx_end - self.rx_start, dest.len);
        if (off > 0) {
            @memcpy(dest[0..off], self.rx_buf[self.rx_start .. self.rx_start + off]);
            self.rx_start += off;
        }
        while (off < dest.len) {
            off += try self.readChunk(dest[off..], deadline_ms);
        }
    }

    fn readLine(self: *RespConn, line_buf: []u8, deadline_ms: i64) ![]const u8 {
        for (0..line_buf.len) |len| {
            const b = try self.readByte(deadline_ms);
            if (b == '\r') {
                if ((try self.readByte(deadline_ms)) != '\n') return error.BadRespFrame;
                return line_buf[0..len];
            }
            line_buf[len] = b;
        }
        return error.RespLineTooLong;
    }

    fn expectSimpleOk(self: *RespConn, deadline_ms: i64) !void {
        var buf: [256]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len == 0 or line[0] != '+') return error.RespError;
    }

    fn readInteger(self: *RespConn, deadline_ms: i64) !i64 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len < 2 or line[0] != ':') return error.RespError;
        return std.fmt.parseInt(i64, line[1..], 10) catch error.BadRespFrame;
    }

    fn readBulkAlloc(self: *RespConn, allocator: std.mem.Allocator, max_bytes: usize, deadline_ms: i64) !?[]u8 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len < 2 or line[0] != '$') return error.RespError;
        const n_signed = std.fmt.parseInt(i64, line[1..], 10) catch return error.BadRespFrame;
        if (n_signed < 0) return null;
        const n = std.math.cast(usize, n_signed) orelse return error.RespTooLarge;
        if (n > max_bytes) return error.RespTooLarge;
        const out = try allocator.alloc(u8, n);
        errdefer allocator.free(out);
        try self.readExact(out, deadline_ms);
        var crlf: [2]u8 = undefined;
        try self.readExact(&crlf, deadline_ms);
        if (crlf[0] != '\r' or crlf[1] != '\n') return error.BadRespFrame;
        return out;
    }

    fn readBulkArrayAlloc(
        self: *RespConn,
        allocator: std.mem.Allocator,
        max_items: usize,
        max_total_bytes: usize,
        deadline_ms: i64,
    ) ![][]u8 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len < 2 or line[0] != '*') return error.RespError;
        const count_signed = std.fmt.parseInt(i64, line[1..], 10) catch return error.BadRespFrame;
        if (count_signed <= 0) return allocator.alloc([]u8, 0);
        const count = std.math.cast(usize, count_signed) orelse return error.RespTooLarge;
        if (count > max_items) return error.RespTooLarge;
        var items: std.ArrayList([]u8) = .empty;
        errdefer {
            for (items.items) |it| allocator.free(it);
            items.deinit(allocator);
        }
        var total: usize = 0;
        for (0..count) |_| {
            const s = (try self.readBulkAlloc(allocator, max_total_bytes -| total, deadline_ms)) orelse continue;
            total += s.len;
            try items.append(allocator, s);
        }
        return items.toOwnedSlice(allocator);
    }
};

pub fn writeRespCommand(buf: []u8, args: []const []const u8) ![]const u8 {
    var stream = std.Io.Writer.fixed(buf);
    try stream.print("*{d}\r\n", .{args.len});
    for (args) |a| {
        try stream.print("${d}\r\n{s}\r\n", .{ a.len, a });
    }
    return stream.buffered();
}

const PosixDial = struct {
    fn sockaddr(sa: *const std.posix.sockaddr, sa_len: std.posix.socklen_t, deadline_ms: i64) !fd_t {
        if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
        const fd = std.c.socket(@intCast(sa.family), std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.ConnectFailed;
        errdefer _ = std.c.close(fd);
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        if (comptime is_macos) {
            std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.c.SO.NOSIGPIPE, std.mem.asBytes(&one)) catch {};
        }
        std.posix.setsockopt(fd, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&one)) catch {};
        try setNonblock(fd);
        if (std.c.connect(fd, sa, sa_len) != 0) {
            if (std.c._errno().* != @backingInt(std.c.E.INPROGRESS)) return error.ConnectFailed;
            try waitFd(fd, std.posix.POLL.OUT, deadline_ms);
            var so_err: c_int = 0;
            var so_len: std.posix.socklen_t = @sizeOf(c_int);
            if (std.c.getsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.ERROR, &so_err, &so_len) != 0 or so_err != 0) {
                return error.ConnectFailed;
            }
        }
        return fd;
    }
};

fn dialEndpoint(ep: valkey_url.Endpoint, env_password: ?[]const u8, deadline_ms: i64) !RespConn {
    if (comptime is_windows) return error.UnsupportedPlatform;
    var host_z: [256]u8 = undefined;
    if (ep.host.len >= host_z.len) return error.HostTooLong;
    @memcpy(host_z[0..ep.host.len], ep.host);
    host_z[ep.host.len] = 0;

    var port_z: [16]u8 = undefined;
    const port_slice = try std.fmt.bufPrint(&port_z, "{d}", .{ep.port});
    port_z[port_slice.len] = 0;

    var hints: std.c.addrinfo = std.mem.zeroes(std.c.addrinfo);
    hints.family = std.posix.AF.UNSPEC;
    hints.socktype = std.posix.SOCK.STREAM;
    var res: ?*std.c.addrinfo = null;
    const rc = std.c.getaddrinfo(@ptrCast(&host_z), @ptrCast(&port_z), &hints, &res);
    if (rc != @as(std.c.EAI, @fromBackingInt(@intCast(0))) or res == null) return error.ResolveFailed;
    defer std.c.freeaddrinfo(res.?);

    var conn: RespConn = .{};
    var cur = res;
    while (cur) |ai| : (cur = ai.next) {
        if (ai.addr) |addr| {
            conn.fd = PosixDial.sockaddr(@ptrCast(addr), ai.addrlen, deadline_ms) catch continue;
            break;
        }
    }
    if (!conn.isOpen()) return error.ConnectFailed;
    errdefer conn.close();

    if (ep.password orelse env_password) |secret| {
        if (secret.len > 0) {
            var cmd_buf: [1024]u8 = undefined;
            const auth_cmd = if (ep.user) |u|
                try writeRespCommand(&cmd_buf, &.{ "AUTH", u, secret })
            else
                try writeRespCommand(&cmd_buf, &.{ "AUTH", secret });
            try conn.writeAll(auth_cmd, deadline_ms);
            try conn.expectSimpleOk(deadline_ms);
        }
    }
    return conn;
}

const ExportJob = struct {
    ns: Namespace,
    anchor: u64,
    n: usize,
    hash: u64,
    bytes: []u8,
};

pub const FetchedSnapshot = struct {
    n: usize,
    hash: u64,
    bytes: []u8,
};

const ExportedKey = struct {
    ns: Namespace = .{ .hi = 0, .lo = 0 },
    n: usize = 0,
    hash: u64 = 0,
};

pub fn modelMetaForLoad(entry: *const LoadedModel) ?LoadedModel.RemoteCacheMeta {
    const hc = entry.prefix_cache orelse return null;
    if (!hc.ram_enabled or hc.max_entries == 0) return null;
    const xfm = entry.transformer orelse return null;
    const cfg = entry.config orelse return null;
    if (@import("../plugin/driver.zig").tensorPeer(xfm) != null) return null;
    const module_owned = prefix_cache_mod.ModuleBinding.init(xfm) != null;
    if (hc.qsa_history_required and !module_owned) return null;
    return .{
        .layout_key = peer_transfer.modelLayoutKey(cfg, xfm),
        .settings_key = peer_transfer.modelSettingsKey(entry, cfg, xfm),
        .module_owned = module_owned,
    };
}

pub fn localBestFromDigests(
    digests: []const HotCacheDigest,
    cache: ?*const prefix_cache_mod.HotPrefixCache,
    prompt_ids: []const u32,
    variant: u64,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
) usize {
    var best: usize = 0;
    for (digests) |d| {
        if (d.cache != cache or d.prefix_hash == 0 or d.restorable_len < MIN_REMOTE_TOKENS) continue;
        if (d.restorable_len > prompt_ids.len) continue;
        if (d.variant != variant or d.has_tools != has_tools) continue;
        if (!std.meta.eql(d.quant, quant)) continue;
        if (prefixHash(prompt_ids[0..d.restorable_len]) == d.prefix_hash) {
            best = @max(best, d.restorable_len);
        }
    }
    return best;
}

fn slotBasicEligible(slot: *const Slot) bool {
    return !slot.skip_prefix_cache and
        slot.media.len == 0 and
        slot.mrope_pos == null and
        slot.vision_embeddings == null;
}

fn slotNamespace(slot: *const Slot) ?Namespace {
    const meta = slot.model.remote_cache_meta orelse return null;
    if (!meta.module_owned and slot.cache_variant != 0) return null;
    return switch (pack_identity.status(slot.model.pack_identity)) {
        .ready => |id| Namespace.compute(
            meta.layout_key,
            id,
            meta.settings_key,
            slot.cache_variant,
            slot.has_tools,
            slot.cache.config,
        ),
        .pending, .unsupported => null,
    };
}

fn publishedLocalBest(sch: *Scheduler, slot: *const Slot) usize {
    sch.digest_mu.lockUncancelable(sch.io);
    defer sch.digest_mu.unlock(sch.io);
    return localBestFromDigests(
        sch.hot_cache_digests,
        slot.model.prefix_cache,
        slot.full_prompt,
        slot.cache_variant,
        slot.has_tools,
        slot.cache.config,
    );
}

pub const LiveGauges = struct {
    enabled: u64 = 0,
    healthy: u64 = 0,
    staged_bytes: u64 = 0,
};

var live_tiers: std.atomic.Value(u32) = .init(0);
var live_staged_bytes: std.atomic.Value(u64) = .init(0);
var live_cooldown_until_ms: std.atomic.Value(i64) = .init(0);

pub fn liveGauges() LiveGauges {
    const enabled = live_tiers.load(.acquire);
    if (enabled == 0) return .{};
    const until = live_cooldown_until_ms.load(.acquire);
    const healthy: u64 = if (until != 0 and crt.monotonicMs() < until) 0 else 1;
    return .{
        .enabled = 1,
        .healthy = healthy,
        .staged_bytes = live_staged_bytes.load(.acquire),
    };
}

pub const ValkeyTier = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg_arena: ?std.heap.ArenaAllocator = null,
    key_namespace: []const u8,
    env_password: ?[]const u8 = null,
    endpoint: valkey_url.Endpoint,
    metrics: ?*Metrics = null,
    registered_live: bool = false,
    cooldown_until_ms: std.atomic.Value(i64) = .init(0),
    /// The largest entry worth sending, lowered once the server refuses a larger one.
    max_value_bytes: std.atomic.Value(u64) = .init(MAX_QUEUED_BYTES),
    staged_bytes: std.atomic.Value(u64) = .init(0),
    exported_mu: os_mutex.Mutex = .{},
    exported_ring: [256]ExportedKey = @splat(.{}),
    exported_cap: usize = 64,
    exported_at: usize = 0,
    queue_mu: std.Io.Mutex = .init,
    queue_cond: std.Io.Condition = .init,
    queue: std.ArrayList(ExportJob) = .empty,
    queued_bytes: usize = 0,
    stop: bool = false,
    writer_thread: ?std.Thread = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        raw_endpoint: []const u8,
        explicit_namespace: []const u8,
        cache_capacity: usize,
        metrics: ?*Metrics,
    ) !?*ValkeyTier {
        if (comptime is_windows) return null;
        if (raw_endpoint.len == 0) return null;
        if ((try valkey_url.parse(raw_endpoint)) == null) return null;
        const chosen_ns = if (explicit_namespace.len > 0)
            try valkey_url.validateNamespace(explicit_namespace)
        else
            valkey_url.default_namespace;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const ca = arena.allocator();
        const ep = (try valkey_url.parse(try ca.dupe(u8, raw_endpoint))).?;
        const ns_copy = try ca.dupe(u8, chosen_ns);
        const env_pw: ?[]const u8 = if (env.span(.MLX_SERVE_VALKEY_PASSWORD)) |pw|
            if (pw.len > 0) try ca.dupe(u8, pw) else null
        else
            null;

        const self = try allocator.create(ValkeyTier);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .cfg_arena = arena,
            .key_namespace = ns_copy,
            .env_password = env_pw,
            .endpoint = ep,
            .metrics = metrics,
            .registered_live = true,
            .exported_cap = @max(1, @min(cache_capacity *| 2, 256)),
        };
        self.writer_thread = try std.Thread.spawn(.{}, writerMain, .{self});
        _ = live_tiers.fetchAdd(1, .acq_rel);
        log.info(
            "[valkey-cache] remote prefix tier armed: host={s}:{d} ns={s}\n",
            .{ ep.host, ep.port, ns_copy },
        );
        return self;
    }

    pub fn deinit(self: *ValkeyTier) void {
        self.queue_mu.lockUncancelable(self.io);
        self.stop = true;
        self.queue_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
        if (self.writer_thread) |t| t.join();
        for (self.queue.items) |job| {
            _ = live_staged_bytes.fetchSub(@intCast(job.bytes.len), .acq_rel);
            self.allocator.free(job.bytes);
        }
        if (self.registered_live and live_tiers.fetchSub(1, .acq_rel) == 1) {
            live_cooldown_until_ms.store(0, .release);
        }
        self.queue.deinit(self.allocator);
        if (self.cfg_arena) |*ca| ca.deinit();
        self.allocator.destroy(self);
    }

    pub fn stagedBytes(self: *const ValkeyTier) u64 {
        return self.staged_bytes.load(.acquire);
    }

    fn inCooldown(self: *const ValkeyTier) bool {
        const until = self.cooldown_until_ms.load(.acquire);
        return until != 0 and crt.monotonicMs() < until;
    }

    fn tripCooldown(self: *ValkeyTier, reason: []const u8) void {
        if (self.metrics) |m| m.valkey_cache_errors_total.inc();
        const now = crt.monotonicMs();
        const until = now + COOLDOWN_MS;
        live_cooldown_until_ms.store(until, .release);
        const prev = self.cooldown_until_ms.swap(until, .acq_rel);
        if (now >= prev) {
            log.warn(
                "[valkey-cache] {s}:{d} unreachable ({s}); backing off {d} ms\n",
                .{ self.endpoint.host, self.endpoint.port, reason, COOLDOWN_MS },
            );
        }
    }

    fn markExported(self: *ValkeyTier, ns: Namespace, n: usize, hash: u64) void {
        if (n < MIN_REMOTE_TOKENS) return;
        self.exported_mu.lock();
        defer self.exported_mu.unlock();
        for (self.exported_ring[0..self.exported_cap]) |e| {
            if (e.ns.hi == ns.hi and e.ns.lo == ns.lo and e.n == n and e.hash == hash) return;
        }
        self.exported_ring[self.exported_at] = .{ .ns = ns, .n = n, .hash = hash };
        self.exported_at = (self.exported_at + 1) % self.exported_cap;
    }

    fn coveredByExported(self: *ValkeyTier, ns: Namespace, ids: []const u32) bool {
        self.exported_mu.lock();
        defer self.exported_mu.unlock();
        for (self.exported_ring[0..self.exported_cap]) |e| {
            if (e.ns.hi == ns.hi and
                e.ns.lo == ns.lo and
                e.n > 0 and
                e.n <= ids.len and
                ids.len - e.n < MIN_REMOTE_TOKENS and
                e.hash == prefixHash(ids[0..e.n]))
            {
                return true;
            }
        }
        return false;
    }

    fn fetchFromConn(
        self: *ValkeyTier,
        conn: *RespConn,
        allocator: std.mem.Allocator,
        ns: Namespace,
        anchor: u64,
        prompt_ids: []const u32,
        local_best: usize,
    ) !?FetchedSnapshot {
        var key_buf: [256]u8 = undefined;
        var cmd_buf: [512]u8 = undefined;
        const meta_dl = crt.monotonicMs() + META_DEADLINE_MS;
        const idx_key = try formatIndexKey(&key_buf, self.key_namespace, ns, anchor);
        try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HKEYS", idx_key }), meta_dl);
        const fields = try conn.readBulkArrayAlloc(allocator, MAX_HKEYS_ITEMS, MAX_HKEYS_BYTES, meta_dl);
        defer {
            for (fields) |f| allocator.free(f);
            allocator.free(fields);
        }
        if (fields.len == 0) return null;

        const candidates = try rankCandidates(allocator, fields, prompt_ids.len, local_best);
        defer allocator.free(candidates);
        for (candidates) |c| {
            if (prefixHash(prompt_ids[0..c.n]) != c.hash) continue;
            const blob_dl = crt.monotonicMs() + BLOB_DEADLINE_MS;
            var blob_key_buf: [256]u8 = undefined;
            const blob_key = try formatBlobKey(&blob_key_buf, self.key_namespace, ns, c.n, c.hash);
            try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "GET", blob_key }), blob_dl);
            if (try conn.readBulkAlloc(allocator, MAX_QUEUED_BYTES, blob_dl)) |blob| {
                return .{ .n = c.n, .hash = c.hash, .bytes = blob };
            }
            var field_buf: [64]u8 = undefined;
            const field = formatIndexField(&field_buf, c.n, c.hash) catch continue;
            const hdel_cmd = writeRespCommand(&cmd_buf, &.{ "HDEL", idx_key, field }) catch continue;
            const hdel_dl = crt.monotonicMs() + META_DEADLINE_MS;
            conn.writeAll(hdel_cmd, hdel_dl) catch return null;
            _ = conn.readInteger(hdel_dl) catch return null;
        }
        return null;
    }

    pub fn fetchBestSnapshot(
        self: *ValkeyTier,
        allocator: std.mem.Allocator,
        ns: Namespace,
        anchor: u64,
        prompt_ids: []const u32,
        local_best: usize,
    ) !?FetchedSnapshot {
        if (self.inCooldown()) return error.InCooldown;
        var conn = dialEndpoint(self.endpoint, self.env_password, crt.monotonicMs() + META_DEADLINE_MS) catch |err| {
            return self.failFetch(err);
        };
        defer conn.close();
        return self.fetchFromConn(&conn, allocator, ns, anchor, prompt_ids, local_best) catch |err| {
            return self.failFetch(err);
        };
    }

    fn failFetch(self: *ValkeyTier, err: anyerror) anyerror {
        self.tripCooldown(@errorName(err));
        return err;
    }

    pub fn stageBeforeQueue(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot) void {
        if (sch.inference_thread == null or
            sch.shutdown.load(.acquire) or
            !slotBasicEligible(slot) or
            slot.full_prompt.len < MIN_REMOTE_TOKENS)
        {
            return;
        }
        const ns = slotNamespace(slot) orelse return;
        const local_best = publishedLocalBest(sch, slot);
        if (slot.full_prompt.len -| local_best < MIN_REMOTE_TOKENS) return;

        const t0 = crt.monotonicMs();
        const anchor = anchorHash(slot.full_prompt);
        const hit = (self.fetchBestSnapshot(sch.allocator, ns, anchor, slot.full_prompt, local_best) catch return) orelse {
            if (self.metrics) |m| m.valkey_cache_misses_total.inc();
            return;
        };
        _ = self.staged_bytes.fetchAdd(@intCast(hit.bytes.len), .acq_rel);
        _ = live_staged_bytes.fetchAdd(@intCast(hit.bytes.len), .acq_rel);
        defer {
            _ = self.staged_bytes.fetchSub(@intCast(hit.bytes.len), .acq_rel);
            _ = live_staged_bytes.fetchSub(@intCast(hit.bytes.len), .acq_rel);
            sch.allocator.free(hit.bytes);
        }
        if (sch.shutdown.load(.acquire)) return;

        var req: requests.CacheImportRequest = .{
            .model = slot.model,
            .body = hit.bytes,
            .allocator = sch.allocator,
        };
        peer_transfer.importCache(sch, &req) catch |err| {
            log.warn("[valkey-cache] import n={d} failed: {s}\n", .{ hit.n, @errorName(err) });
            return;
        };
        switch (req.outcome) {
            .ok => |stats| {
                if (stats.n >= MIN_REMOTE_TOKENS and stats.n <= slot.full_prompt.len) {
                    self.markExported(ns, stats.n, prefixHash(slot.full_prompt[0..stats.n]));
                }
                if (self.metrics) |m| {
                    m.valkey_cache_hits_total.inc();
                    m.valkey_cache_tokens_restored_total.add(stats.n);
                    m.valkey_cache_bytes_restored_total.add(stats.bytes);
                }
                log.info(
                    "[valkey-cache] restored n={d} bytes={d} ({d} ms)\n",
                    .{ stats.n, stats.bytes, @max(crt.monotonicMs() - t0, 0) },
                );
            },
            .refused => |reason| {
                if (reason == .stale) self.markExported(ns, hit.n, hit.hash);
                if (self.metrics) |m| m.valkey_cache_misses_total.inc();
            },
        }
    }

    pub fn onSlotCommitted(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot, committed_ids: []const u32) void {
        if (!slotBasicEligible(slot)) return;
        const ns = slotNamespace(slot) orelse return;
        if (committed_ids.len <= slot.full_prompt.len) {
            self.exportSlice(sch, slot, ns, committed_ids);
        } else {
            self.exportSlice(sch, slot, ns, slot.full_prompt);
            if (committed_ids.len - slot.full_prompt.len >= MIN_REMOTE_TOKENS) {
                self.exportSlice(sch, slot, ns, committed_ids);
            }
        }
    }

    fn exportSlice(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot, ns: Namespace, ids: []const u32) void {
        if (ids.len < MIN_REMOTE_TOKENS or self.inCooldown() or self.coveredByExported(ns, ids)) return;
        const cfg = slot.model.config orelse return;
        const room = blk: {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            if (self.stop or self.queue.items.len >= MAX_QUEUED_JOBS) break :blk @as(usize, 0);
            break :blk MAX_QUEUED_BYTES -| self.queued_bytes;
        };
        const headroom = prefill_chunk.prefillHeadroomNow(cfg, budget.stagedHostBytes(sch));
        const max_bytes: usize = @intCast(@min(@as(u64, room), headroom, self.max_value_bytes.load(.monotonic)));
        if (max_bytes < MIN_EXPORT_HEADROOM_BYTES) return;

        const outcome = peer_transfer.exportWireModule(
            sch.allocator,
            sch.io,
            sch,
            slot.model,
            ids,
            slot.has_tools,
            slot.cache.config,
            slot.cache_variant,
            slot.cache_key,
            max_bytes,
        ) catch return;
        if (outcome != .ok) return;
        const exp = outcome.ok;
        if (exp.n < MIN_REMOTE_TOKENS or exp.n > ids.len or self.coveredByExported(ns, ids[0..exp.n])) {
            sch.allocator.free(exp.bytes);
            return;
        }
        self.enqueue(.{
            .ns = ns,
            .anchor = anchorHash(ids[0..exp.n]),
            .n = exp.n,
            .hash = prefixHash(ids[0..exp.n]),
            .bytes = exp.bytes,
        });
    }

    fn enqueue(self: *ValkeyTier, job: ExportJob) void {
        self.queue_mu.lockUncancelable(self.io);
        const ok = !self.stop and
            self.queue.items.len < MAX_QUEUED_JOBS and
            self.queued_bytes + job.bytes.len <= MAX_QUEUED_BYTES and
            (self.queue.append(self.allocator, job) catch null) != null;
        if (ok) {
            self.queued_bytes += job.bytes.len;
            _ = self.staged_bytes.fetchAdd(@intCast(job.bytes.len), .acq_rel);
            _ = live_staged_bytes.fetchAdd(@intCast(job.bytes.len), .acq_rel);
            self.queue_cond.signal(self.io);
        }
        self.queue_mu.unlock(self.io);
        if (!ok) self.allocator.free(job.bytes);
    }

    fn writerMain(self: *ValkeyTier) void {
        var conn: RespConn = .{};
        defer conn.close();
        while (true) {
            self.queue_mu.lockUncancelable(self.io);
            while (!self.stop and self.queue.items.len == 0) {
                self.queue_cond.waitUncancelable(self.io, &self.queue_mu);
            }
            if (self.stop and self.queue.items.len == 0) {
                self.queue_mu.unlock(self.io);
                return;
            }
            const job = self.queue.orderedRemove(0);
            self.queued_bytes -= job.bytes.len;
            self.queue_mu.unlock(self.io);

            const was_open = conn.isOpen();
            if (self.storeJob(&conn, job)) |_| {
                self.markExported(job.ns, job.n, job.hash);
            } else |first_err| {
                conn.close();
                if (was_open and first_err != error.InCooldown) {
                    if (self.storeJob(&conn, job)) |_| {
                        self.markExported(job.ns, job.n, job.hash);
                    } else |retry_err| {
                        conn.close();
                        if (retry_err != error.InCooldown) self.tripCooldown(@errorName(retry_err));
                    }
                } else if (first_err != error.InCooldown) {
                    self.tripCooldown(@errorName(first_err));
                }
            }
            _ = self.staged_bytes.fetchSub(@intCast(job.bytes.len), .acq_rel);
            _ = live_staged_bytes.fetchSub(@intCast(job.bytes.len), .acq_rel);
            self.allocator.free(job.bytes);
        }
    }

    fn storeJob(self: *ValkeyTier, conn: *RespConn, job: ExportJob) !void {
        if (self.inCooldown()) return error.InCooldown;
        const t0 = crt.monotonicMs();
        const deadline = t0 + STORE_DEADLINE_MS;
        if (!conn.isOpen()) {
            conn.* = try dialEndpoint(self.endpoint, self.env_password, t0 + META_DEADLINE_MS);
        }

        var idx_buf: [256]u8 = undefined;
        var field_buf: [64]u8 = undefined;
        var blob_buf: [256]u8 = undefined;
        var cmd_buf: [640]u8 = undefined;
        var ttl_buf: [16]u8 = undefined;

        const idx_key = try formatIndexKey(&idx_buf, self.key_namespace, job.ns, job.anchor);
        const field = try formatIndexField(&field_buf, job.n, job.hash);
        const blob_key = try formatBlobKey(&blob_buf, self.key_namespace, job.ns, job.n, job.hash);
        const argc: usize = if (self.endpoint.ttl_secs > 0) 5 else 3;
        const set_hdr = try std.fmt.bufPrint(
            &cmd_buf,
            "*{d}\r\n$3\r\nSET\r\n${d}\r\n{s}\r\n${d}\r\n",
            .{ argc, blob_key.len, blob_key, job.bytes.len },
        );
        try conn.writeAll(set_hdr, deadline);
        conn.writeAll(job.bytes, deadline) catch |err| {
            if (err != error.WriteFailed or job.bytes.len <= DEFAULT_MAX_VALUE_BYTES) return err;
            // The server closes on a value past its limit: not an outage, and not worth sending again.
            conn.close();
            self.max_value_bytes.store(DEFAULT_MAX_VALUE_BYTES, .monotonic);
            log.warn("[valkey-cache] server refused n={d} bytes={d} (proto-max-bulk-len); entries over 512 MiB stay local\n", .{ job.n, job.bytes.len });
            return;
        };
        if (self.endpoint.ttl_secs > 0) {
            const ttl_str = try std.fmt.bufPrint(&ttl_buf, "{d}", .{self.endpoint.ttl_secs});
            const ex_tail = try std.fmt.bufPrint(&cmd_buf, "\r\n$2\r\nEX\r\n${d}\r\n{s}\r\n", .{ ttl_str.len, ttl_str });
            try conn.writeAll(ex_tail, deadline);
        } else {
            try conn.writeAll("\r\n", deadline);
        }
        try conn.expectSimpleOk(deadline);

        try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HSET", idx_key, field, "1" }), deadline);
        // Fields only accumulate and a lookup refuses more than MAX_HKEYS_ITEMS, so a long index starts over.
        if (try conn.readInteger(deadline) == 1) {
            try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HLEN", idx_key }), deadline);
            if (try conn.readInteger(deadline) > MAX_HKEYS_ITEMS / 2) {
                try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "DEL", idx_key }), deadline);
                _ = try conn.readInteger(deadline);
                try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HSET", idx_key, field, "1" }), deadline);
                _ = try conn.readInteger(deadline);
            }
        }
        if (self.endpoint.ttl_secs > 0) {
            const ttl_str = try std.fmt.bufPrint(&ttl_buf, "{d}", .{self.endpoint.ttl_secs});
            try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "EXPIRE", idx_key, ttl_str }), deadline);
            _ = try conn.readInteger(deadline);
        }
        if (self.metrics) |m| {
            m.valkey_cache_stores_total.inc();
            m.valkey_cache_bytes_stored_total.add(job.bytes.len);
        }
        log.info("[valkey-cache] stored n={d} bytes={d} ({d} ms)\n", .{ job.n, job.bytes.len, @max(crt.monotonicMs() - t0, 0) });
    }
};

test "valkey_tier: namespace, digest matching, pack_identity, candidate ranking, RESP2 round-trip and drip deadline" {
    const ns = Namespace.compute(1, 2, 3, 0, true, kv_quant.KVQuantConfig.dense);
    try std.testing.expect(!std.meta.eql(ns, Namespace.compute(1, 99, 3, 0, true, kv_quant.KVQuantConfig.dense)));
    try std.testing.expect(!std.meta.eql(ns, Namespace.compute(1, 2, 3, 0, false, kv_quant.KVQuantConfig.dense)));

    var idx_buf: [256]u8 = undefined;
    const idx_key = try formatIndexKey(&idx_buf, "studio:prod", ns, 0x1234);
    try std.testing.expect(std.mem.startsWith(u8, idx_key, "studio:prod:kv:v1:idx:"));

    var f_a: [64]u8 = undefined;
    var f_b: [64]u8 = undefined;
    var f_c: [64]u8 = undefined;
    const ranked = try rankCandidates(
        std.testing.allocator,
        &.{
            try formatIndexField(&f_a, 512, 0xaa),
            "bad",
            "128:0000000000000001",
            try formatIndexField(&f_b, 4096, 0xbb),
            try formatIndexField(&f_c, 8192, 0xcc),
        },
        6000,
        300,
    );
    defer std.testing.allocator.free(ranked);
    try std.testing.expectEqual(@as(usize, 2), ranked.len);
    try std.testing.expectEqual(@as(usize, 4096), ranked[0].n);
    try std.testing.expectEqual(@as(usize, 512), ranked[1].n);

    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i + 1);
    const digests = [_]HotCacheDigest{
        .{
            .fingerprint = 1,
            .len = 384,
            .kv_bytes = 1024,
            .restorable_len = 384,
            .prefix_hash = prefixHash(ids[0..384]),
            .variant = 0,
            .has_tools = false,
            .quant = kv_quant.KVQuantConfig.dense,
        },
    };
    try std.testing.expectEqual(@as(usize, 384), localBestFromDigests(&digests, null, &ids, 0, false, kv_quant.KVQuantConfig.dense));
    try std.testing.expectEqual(@as(usize, 0), localBestFromDigests(&digests, null, &ids, 0, true, kv_quant.KVQuantConfig.dense));
    try std.testing.expectEqual(@as(usize, 0), localBestFromDigests(&digests, null, ids[0..300], 0, false, kv_quant.KVQuantConfig.dense));

    var tmp_a = std.testing.tmpDir(.{});
    defer tmp_a.cleanup();
    var tmp_b = std.testing.tmpDir(.{});
    defer tmp_b.cleanup();
    const io = std.testing.io;
    try tmp_a.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp_b.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp_a.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789abcdef_weight_A_payload" });
    try tmp_b.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789abcdef_weight_B_payload" });

    var pa: [std.fs.max_path_bytes]u8 = undefined;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var ja: ?*pack_identity.Job = null;
    var jb: ?*pack_identity.Job = null;
    defer pack_identity.drop(&ja);
    defer pack_identity.drop(&jb);
    try pack_identity.start(io, std.testing.allocator, &ja, pa[0..try tmp_a.dir.realPathFile(io, ".", &pa)]);
    try pack_identity.start(io, std.testing.allocator, &jb, pb[0..try tmp_b.dir.realPathFile(io, ".", &pb)]);
    try std.testing.expect((try pack_identity.waitReady(io, ja)) != (try pack_identity.waitReady(io, jb)));

    if (comptime is_windows) return;
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
    try setNonblock(fds[0]);
    try setNonblock(fds[1]);
    var client: RespConn = .{ .fd = fds[0] };
    defer client.close();
    var server: RespConn = .{ .fd = fds[1] };
    defer server.close();

    const dl = crt.monotonicMs() + 2_000;
    try server.writeAll("-NOAUTH\r\n$1048576\r\n", dl);
    try std.testing.expectError(error.RespError, client.expectSimpleOk(dl));
    try std.testing.expectError(error.RespTooLarge, client.readBulkAlloc(std.testing.allocator, 1024, dl));

    var tier: ValkeyTier = .{
        .allocator = std.testing.allocator,
        .io = io,
        .key_namespace = "team-alpha",
        .endpoint = .{ .host = "127.0.0.1", .ttl_secs = 120 },
    };
    try server.writeAll("+OK\r\n:1\r\n:1\r\n:1\r\n", dl);
    try tier.storeJob(&client, .{
        .ns = ns,
        .anchor = anchorHash(&ids),
        .n = ids.len,
        .hash = prefixHash(&ids),
        .bytes = @constCast("MSVPFC-wire"),
    });
    for (0..4) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }

    var fbuf: [64]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const fld = try formatIndexField(&fbuf, ids.len, prefixHash(&ids));
    try server.writeAll(
        try std.fmt.bufPrint(&rbuf, "*1\r\n${d}\r\n{s}\r\n$11\r\nMSVPFC-wire\r\n", .{ fld.len, fld }),
        dl,
    );
    const hit = (try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)).?;
    defer std.testing.allocator.free(hit.bytes);
    try std.testing.expectEqualStrings("MSVPFC-wire", hit.bytes);

    try server.writeAll(
        try std.fmt.bufPrint(&rbuf, "*1\r\n${d}\r\n{s}\r\n$-1\r\n:1\r\n", .{ fld.len, fld }),
        dl,
    );
    try std.testing.expect((try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)) == null);

    var fds2: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds2));
    try setNonblock(fds2[0]);
    var drip_client: RespConn = .{ .fd = fds2[0] };
    defer drip_client.close();
    const dt = try std.Thread.spawn(.{}, struct {
        fn run(fd: c_int) void {
            defer _ = std.c.close(fd);
            _ = std.c.send(fd, "$64\r\n", 5, 0);
            for (0..20) |_| {
                var ts = std.c.timespec{ .sec = 0, .nsec = 20 * 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
                const send_flags: u32 = if (comptime is_linux) std.posix.MSG.NOSIGNAL else 0;
                if (std.c.send(fd, "x", 1, send_flags) <= 0) break;
            }
        }
    }.run, .{fds2[1]});
    defer dt.join();
    const t0 = crt.monotonicMs();
    try std.testing.expectError(error.TimedOut, drip_client.readBulkAlloc(std.testing.allocator, 1024, t0 + 110));
    try std.testing.expect(crt.monotonicMs() - t0 < 400);
}

test "valkey_tier: a full index is started over before a lookup would refuse it" {
    if (comptime is_windows) return;
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
    try setNonblock(fds[0]);
    try setNonblock(fds[1]);
    var client: RespConn = .{ .fd = fds[0] };
    defer client.close();
    var server: RespConn = .{ .fd = fds[1] };
    defer server.close();
    var tier: ValkeyTier = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
        .key_namespace = "ns",
        .endpoint = .{ .host = "127.0.0.1" },
    };
    var ids: [MIN_REMOTE_TOKENS]u32 = @splat(7);

    const dl = crt.monotonicMs() + 2_000;
    // SET, a new index field, a length past what a lookup reads, DEL, the field again.
    try server.writeAll("+OK\r\n:1\r\n:4097\r\n:1\r\n:1\r\n", dl);
    try tier.storeJob(&client, .{
        .ns = .{ .hi = 1, .lo = 2 },
        .anchor = anchorHash(&ids),
        .n = ids.len,
        .hash = prefixHash(&ids),
        .bytes = @constCast("wire"),
    });
    for ([_][]const u8{ "SET", "HSET", "HLEN", "DEL", "HSET" }) |want| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        defer {
            for (cmd) |a| std.testing.allocator.free(a);
            std.testing.allocator.free(cmd);
        }
        try std.testing.expectEqualStrings(want, cmd[0]);
    }
}

test "valkey_tier: a value past the server's limit is dropped, not an outage" {
    if (comptime is_windows) return;
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
    try setNonblock(fds[0]);
    var client: RespConn = .{ .fd = fds[0] };
    defer client.close();
    var tier: ValkeyTier = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
        .key_namespace = "ns",
        .endpoint = .{ .host = "127.0.0.1" },
    };
    // Raw, so the pages stay untouched: the peer is gone before the value is read.
    const len = DEFAULT_MAX_VALUE_BYTES + 1;
    const raw = std.heap.page_allocator.rawAlloc(len, .@"1", @returnAddress()) orelse return error.OutOfMemory;
    defer std.heap.page_allocator.rawFree(raw[0..len], .@"1", @returnAddress());
    const bytes = raw[0..len];
    var ids: [MIN_REMOTE_TOKENS]u32 = @splat(7);
    // A server closes on a value past `proto-max-bulk-len`; the header still fits the socket buffer.
    const Server = struct {
        fn run(fd: c_int) void {
            var buf: [64]u8 = undefined;
            _ = std.c.read(fd, &buf, buf.len);
            // Long enough that the client has filled the socket and waits in `poll`.
            const ts = std.c.timespec{ .sec = 0, .nsec = 200 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
            _ = std.c.close(fd);
        }
    };
    const server = try std.Thread.spawn(.{}, Server.run, .{fds[1]});
    defer server.join();
    try tier.storeJob(&client, .{
        .ns = .{ .hi = 1, .lo = 2 },
        .anchor = anchorHash(&ids),
        .n = ids.len,
        .hash = prefixHash(&ids),
        .bytes = bytes,
    });
    try std.testing.expect(!client.isOpen());
    try std.testing.expectEqual(@as(u64, DEFAULT_MAX_VALUE_BYTES), tier.max_value_bytes.load(.monotonic));
}

test "valkey_tier: liveGauges and error counter track arming and cooldown" {
    const base_tiers = live_tiers.load(.acquire);
    var m = Metrics.init();
    const tier = (try ValkeyTier.init(std.testing.allocator, std.testing.io, "127.0.0.1:6379", "test-ns", 4, &m)).?;
    var defer_deinit = true;
    defer if (defer_deinit) tier.deinit();

    const armed = liveGauges();
    try std.testing.expectEqual(@as(u64, 1), armed.enabled);
    try std.testing.expectEqual(@as(u64, 1), armed.healthy);

    tier.tripCooldown("test");
    try std.testing.expectEqual(@as(u64, 1), m.valkey_cache_errors_total.load());
    try std.testing.expectEqual(@as(u64, 0), liveGauges().healthy);

    defer_deinit = false;
    tier.deinit();
    if (base_tiers == 0) {
        try std.testing.expectEqual(@as(u64, 0), liveGauges().enabled);
    }
}
