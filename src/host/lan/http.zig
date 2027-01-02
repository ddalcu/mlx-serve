//! LAN gate/proxy, provider proxy

const std = @import("std");
const builtin = @import("builtin");
const crt = @import("../../sdk/util/crt.zig");
const log = @import("../../sdk/util/log.zig");
const model_registry_mod = @import("../registry/registry.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;
const io_util = @import("../../sdk/util/io_util.zig");
const lan_mod = @import("lan.zig");
const providers_mod = @import("../api/providers.zig");
const nowMsMonotonic = io_util.nowMsMonotonic;
const http_server = @import("../http/server.zig");
const request_model = @import("../api/request_model.zig");

const Conn = @import("../http/conn.zig").Conn;
const isRoute = @import("server_root").http_routes.isRoute;
const resolveRequestModelId = @import("../api/request_model.zig").resolveRequestModelId;
const sendResponse = @import("../http/respond.zig").sendResponse;
const logSafePath = @import("../http/respond.zig").logSafePath;
const peerIsThisMachine = @import("../http/auth.zig").peerIsThisMachine;
const findHeaderValueCI = @import("../http/auth.zig").findHeaderValueCI;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const jsonEscape = @import("../api/format.zig").jsonEscape;

/// True when the LAN-share gate governs this request: sharing on, keyless
/// mode (a configured --api-key already gated non-loopback traffic), and the
/// client is not local.
pub fn lanGateApplies(stream: *const Conn) bool {
    const l = http_server.g_lan orelse return false;
    return l.sharing() and http_server.g_api_key == null and !peerIsThisMachine(stream);
}

/// True when this request arrived through another mlx-serve's LAN tunnel
/// (`lan.tunnel` stamps `X-MLX-LAN: 1` on every request it forwards).
/// Tunneled requests are never proxied again — THAT is the multi-hop bound
/// (depth 1 by construction), so proxying no longer keys on loopback-ness:
/// any direct client (the local app, the agent-sandbox VM arriving over the
/// NAT interface, a phone on the LAN) may initiate the single hop.
pub fn isTunneledRequest(raw_headers: []const u8) bool {
    return findHeaderValueCI(raw_headers, "x-mlx-lan") != null;
}

/// LAN-share gate decision for one non-loopback request; null = allowed.
/// `requested` is the id dispatch runs (body `model`, else `?model=`), and it resolves as dispatch resolves it
/// (unknown/absent ids fall back to the default model, or 404 under `--strict-model-ids`).
pub fn lanShareDenial(l: *lan_mod.Lan, registry: *ModelRegistry, method: []const u8, path: []const u8, requested: []const u8, tunneled: bool) ?[]const u8 {
    switch (lan_mod.routeClass(method, path)) {
        .open => return null,
        .denied => return "This endpoint is host-local; LAN sharing exposes inference on shared models only",
        .model_gated => {},
    }
    // A `+glp` id runs its base model: the gate asks about that one, as dispatch does.
    const mid = request_model.glpBase(requested, path) orelse requested;
    if (lan_mod.splitRemoteId(mid) != null and registry.peek(mid) == null) {
        // A remote (@peer) id from a DIRECT client is allowed — dispatch
        // proxies exactly one hop and the peer's own gate governs its model
        // (the old blanket deny also 403'd the agent-sandbox guest, which is
        // non-loopback by construction; live). A request that
        // arrived through a peer's tunnel never hops again.
        if (tunneled) return "Remote (@peer) model ids cannot be proxied onward — ask that peer directly";
        return null;
    }
    const effective = switch (resolveRequestModelId(registry, &request_model.g_model_aliases, mid, path)) {
        .id => |id| if (id.len > 0 and !std.mem.eql(u8, id, "mlx-serve")) id else registry.default_id,
        .unknown_name => if (http_server.g_strict_model_ids) return null else registry.default_id,
        // Dispatch answers 404 and runs nothing.
        .unknown_path => return null,
    };
    if (!l.sharedAllows(effective)) return "Model not shared on this host";
    return null;
}

/// The 401 a sharing, keyed server gives a discovering peer that sent `X-MLX-LAN-Challenge`, with
/// proof that it knows the key for the address the peer dialed (`lan.lanProof`). False when no proof
/// was asked for or none is due: the ordinary refusal applies.
pub fn sendLanProofRefusal(stream: *Conn, headers: []const u8) !bool {
    if (comptime builtin.os.tag == .windows) return false; // LAN is off on Windows
    const l = http_server.g_lan orelse return false;
    const key = http_server.g_api_key orelse return false;
    if (!l.sharing()) return false;
    const nonce = findHeaderValueCI(headers, "x-mlx-lan-challenge") orelse return false;
    var sa: std.posix.sockaddr.storage = undefined;
    var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.storage);
    if (std.c.getsockname(stream.stream.socket.handle, @ptrCast(&sa), &len) != 0) return false;
    const ip4: [4]u8, const port: u16 = switch (sa.family) {
        std.posix.AF.INET => blk: {
            const in: *const std.posix.sockaddr.in = @ptrCast(&sa);
            break :blk .{ @bitCast(in.addr), std.mem.bigToNative(u16, in.port) };
        },
        std.posix.AF.INET6 => blk: { // `--host ::` takes the IPv4 dial mapped
            const in6: *const std.posix.sockaddr.in6 = @ptrCast(&sa);
            if (!std.mem.startsWith(u8, &in6.addr, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff })) return false;
            break :blk .{ in6.addr[12..16].*, std.mem.bigToNative(u16, in6.port) };
        },
        else => return false,
    };
    var buf: [256]u8 = undefined;
    const head = try std.fmt.bufPrint(&buf, "HTTP/1.1 401 Unauthorized\r\nX-MLX-LAN-Proof: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{lan_mod.lanProof(key, nonce, ip4, port)});
    stream.length_framed = true;
    try stream.writeAll(head);
    return true;
}

/// How long a proxied request waits for discovery to converge before the
/// honest "peer offline" 404. Covers a local restart's cold peer table AND a
/// peer Mac mid-reboot/redeploy: the peer needs to boot, advertise, and be
/// re-fetched — seconds, not milliseconds. A genuinely dead peer costs the
/// client this long once; an unlisted model or discovery-off never waits.
const LAN_PEER_WAIT_MS: i64 = 15_000;

/// Proxy a request naming `<bare>@<peer>` to that peer (lan.tunnel). The
/// failure modes are deliberately distinct — the live bite was one instant
/// "peer offline" 404 covering all three:
///   • discovery off on THIS server → say so (a share-only boot can never
///     resolve a peer, and "offline" sent the user debugging the wrong Mac);
///   • peer known but model unlisted → fail fast, honestly;
///   • peer unknown → poke discovery and wait up to LAN_PEER_WAIT_MS
///     (client disconnect abandons the wait), then 404.
/// 502 when the peer resolves but stops accepting. Never a silent fallback
/// to the local default model.
/// `full_id` is canonical (`\/` collapsed) and `raw_model` the body's value as written: Swift/PHP
/// clients send `ddalcu\/gemma…@peer`, the peer table stores `ddalcu/gemma…`, and the canonical
/// bare id replaces the raw bytes, or the peer's own scanner would miss it and serve its default.
pub fn handleLanProxy(allocator: std.mem.Allocator, stream: *Conn, l: *lan_mod.Lan, method: []const u8, raw_path: []const u8, headers: []const u8, body: []const u8, raw_model: ?[]const u8, full_id: []const u8) !void {
    const rid = lan_mod.splitRemoteId(full_id).?;
    if (!l.discover) {
        try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "This id names a LAN peer's model, but LAN discovery is off on this server — start it with --lan-discover (app: Settings > LAN Sharing > Use models shared by other Macs)", 404);
        return;
    }
    const deadline = nowMsMonotonic(stream.io) + LAN_PEER_WAIT_MS;
    const remote: lan_mod.Remote = remote: while (true) {
        switch (l.lookupRemote(full_id)) {
            .found => |r| break :remote r,
            .model_unlisted => {
                try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "The LAN peer no longer shares this model", 404);
                return;
            },
            .peer_unknown => {
                if (nowMsMonotonic(stream.io) >= deadline) {
                    try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "LAN peer for this model is offline (waited 15 s for discovery)", 404);
                    return;
                }
                if (stream.peerClosed()) return; // client gave up while we waited
                l.pokeDiscovery();
                crt.sleepMs(250);
            },
        }
    };
    const rewritten = try proxiedBody(allocator, body, raw_model, rid.bare);
    defer allocator.free(rewritten);
    // A saved key is the host owner's: spent only at an address that proved it holds it, and for this
    // machine and callers the key gate let in, never for a keyless client on the network.
    const spend = remote.proven and (peerIsThisMachine(stream) or http_server.g_api_key != null);
    const key = if (spend) l.peerKey(allocator, rid.peer) else null;
    defer if (key) |k| allocator.free(k);
    log.info("[lan] proxy {s} {s} -> \"{s}\" @ {d}.{d}.{d}.{d}:{d}\n", .{ method, logSafePath(raw_path), rid.peer, remote.ip4[0], remote.ip4[1], remote.ip4[2], remote.ip4[3], remote.port });
    const content_type = findHeaderValueCI(headers, "content-type") orelse "";
    lan_mod.tunnel(remote, method, raw_path, content_type, rewritten, key, stream) catch {
        try sendErrorResponse(allocator, stream, "502 Bad Gateway", "lan_peer_unreachable", "LAN peer did not accept the connection", 502);
    };
}

/// Proxy `<bare>@<provider>` to the provider's /v1/chat/completions. Only that
/// surface exists upstream, so every other model-gated route is a named 400
/// rather than a request the provider would reject in its own words.
/// `body` to forward with its model value replaced by `bare`: `raw` is that value as the client
/// wrote it (a slice of `body`); a model named in the query string leaves the body as is.
fn proxiedBody(allocator: std.mem.Allocator, body: []const u8, raw: ?[]const u8, bare: []const u8) ![]u8 {
    const r = raw orelse return allocator.dupe(u8, body);
    const bare_json = try jsonEscape(allocator, bare); // canonical again, so a backslash is re-escaped
    defer allocator.free(bare_json);
    return lan_mod.rewriteModelValue(allocator, body, r, bare_json[1 .. bare_json.len - 1]);
}

pub fn handleProviderProxy(allocator: std.mem.Allocator, stream: *Conn, prov: *providers_mod.Providers, path: []const u8, body: []const u8, raw_model: ?[]const u8, full_id: []const u8) !void {
    // A provider is the owner's paid key: without --api-key only this machine may spend it.
    if (http_server.g_api_key == null and !peerIsThisMachine(stream)) {
        try sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "Provider models are host-local; other machines need --api-key on this server", 403);
        return;
    }
    if (!isRoute(path, "/v1/chat/completions")) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Provider models are served on /v1/chat/completions only", 400);
        return;
    }
    var up = prov.lookup(allocator, full_id) orelse {
        try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "No such provider", 404);
        return;
    };
    defer up.deinit(allocator);
    const rewritten = try proxiedBody(allocator, body, raw_model, up.bare);
    defer allocator.free(rewritten);
    log.info("[providers] proxy \"{s}\" -> {s}{s}\n", .{ up.bare, up.url, up.protocol.path() });
    providers_mod.proxyChat(allocator, stream.io, up, rewritten, stream) catch |err| switch (err) {
        error.UnsupportedChoices => try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Anthropic providers only support n=1", 400),
        error.UnsupportedFormat => try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Anthropic response_format requires text or json_schema with a schema", 400),
        error.ProviderConnectionRefused => {
            const message = try std.fmt.allocPrint(allocator, "Could not connect to {s}. Check that the provider is listening.", .{providers_mod.endpoint(up.url)});
            defer allocator.free(message);
            try sendErrorResponse(allocator, stream, "502 Bad Gateway", "provider_connection_refused", message, 502);
        },
        error.InvalidProviderRequest => try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Cannot convert messages or tools to Anthropic format", 400),
        error.InvalidProviderResponse => try sendErrorResponse(allocator, stream, "502 Bad Gateway", "invalid_provider_response", "Invalid Anthropic Messages response", 502),
        error.ProviderUnreachable => try sendErrorResponse(allocator, stream, "502 Bad Gateway", "provider_unreachable", "Provider did not answer", 502),
    };
}

pub fn handleProvidersReload(allocator: std.mem.Allocator, stream: *Conn) !void {
    const p = http_server.g_providers orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "providers_unavailable", "Providers are disabled on this server", 503);
        return;
    };
    const n = p.reload() catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "providers.json could not be read: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    };
    const body = try std.fmt.allocPrint(allocator, "{{\"providers\":{d}}}", .{n});
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

// ── tests ──

test "lanGateApplies: a client behind a same-host proxy is gated like any remote one" {
    const a = std.testing.allocator;
    var l = lan_mod.Lan{ .alloc = a, .port = 0, .discover = false, .peers = .init(a), .known = .init(a), .share = try lan_mod.SharedSet.parse(a, "m") };
    defer {
        l.share.?.deinit(a);
        l.peers.deinit();
        l.known.deinit();
    }
    const prev = .{ http_server.g_lan, http_server.g_api_key };
    defer {
        http_server.g_lan = prev[0];
        http_server.g_api_key = prev[1];
    }
    http_server.g_lan = &l;
    http_server.g_api_key = null;
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
    try std.testing.expect(!lanGateApplies(&conn));
    conn.forwarded = true;
    try std.testing.expect(lanGateApplies(&conn));
}

test "lanShareDenial: shared inference surface only, resolved like dispatch" {
    const a = std.testing.allocator;
    const reg = try ModelRegistry.init(a, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    const shared_entry = try reg.registerStub("gemma-4-e4b-it-4bit", "/m/g", 1);
    _ = try reg.registerStub("qwen3.6-27b", "/m/q", 1);
    reg.default_id = shared_entry.id;

    var l = lan_mod.Lan{
        .alloc = a,
        .port = 0,
        .discover = false,
        .peers = .init(a),
        .known = .init(a),
        .share = try lan_mod.SharedSet.parse(a, "gemma-4-e4b-it-4bit"),
    };
    defer {
        l.share.?.deinit(a);
        l.peers.deinit();
        l.known.deinit();
    }

    // Open routes pass with no model check; host-local ones are denied.
    try std.testing.expect(lanShareDenial(&l, reg, "GET", "/health", "", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "GET", "/v1/models", "", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "OPTIONS", "/v1/messages", "", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/load-model", "", false) != null);
    try std.testing.expect(lanShareDenial(&l, reg, "GET", "/metrics", "", false) != null);
    try std.testing.expect(lanShareDenial(&l, reg, "GET", "/", "", false) != null);

    // Shared model allowed; unshared denied — on chat AND media surfaces.
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "gemma-4-e4b-it-4bit", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "qwen3.6-27b", false) != null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/images/generations", "qwen3.6-27b", false) != null);

    // Omitted / unknown ids resolve to the default model exactly like
    // dispatch will — here the default is shared, so both pass.
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/messages", "gpt-4", false) == null);
    // A PATH names its own entry, never the default: the unshared model's dir is denied.
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "/m/q", false) != null);
    // A `+glp` id is its base model's: an unshared one stays denied, never read as an unknown name.
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "qwen3.6-27b+glp", false) != null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/chat/completions", "gemma-4-e4b-it-4bit+glp", false) == null);

    // @peer ids: a DIRECT client (not tunneled) may initiate the single hop —
    // the old blanket deny also 403'd the agent-sandbox guest, which reaches
    // this host over the VM NAT interface. A request that
    // ARRIVED through a peer's tunnel never hops again (the multi-hop bound).
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/messages", "x@peer", false) == null);
    try std.testing.expect(lanShareDenial(&l, reg, "POST", "/v1/messages", "x@peer", true) != null);
}

test "a provider model spends the owner's key for this machine or an --api-key client, never a keyless LAN one" {
    const a = std.testing.allocator;
    var threaded: std.Io.Threaded = .init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Nothing listens on port 1, so a request the server forwards answers 502.
    try tmp.dir.writeFile(io, .{ .sub_path = "providers.json", .data = "[{\"name\":\"cloud\",\"url\":\"http://127.0.0.1:1/v1\",\"api_key\":\"k\"}]" });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const prov = try a.create(providers_mod.Providers);
    prov.* = .{ .alloc = a, .io = io, .path = try std.fs.path.join(a, &.{ root[0..try tmp.dir.realPath(io, &root)], "providers.json" }) };
    defer prov.shutdown();
    _ = try prov.reload();

    const prev_key = http_server.g_api_key;
    defer http_server.g_api_key = prev_key;
    const lan: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 192, 168, 1, 5 }, .port = 0 } };
    const local: std.Io.net.IpAddress = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) };
    const Case = struct { key: ?[]const u8, peer: std.Io.net.IpAddress, forwarded: bool = false, status: []const u8 };
    for ([_]Case{
        .{ .key = null, .peer = lan, .status = "HTTP/1.1 403" },
        .{ .key = null, .peer = local, .status = "HTTP/1.1 502" },
        .{ .key = null, .peer = local, .forwarded = true, .status = "HTTP/1.1 403" },
        // With a key set, the router has already refused anyone who lacks it.
        .{ .key = "s", .peer = lan, .status = "HTTP/1.1 502" },
    }) |case| {
        http_server.g_api_key = case.key;
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = case.peer } }, io);
        conn.forwarded = case.forwarded;
        defer conn.close();
        defer _ = std.c.close(sv[1]);
        try handleProviderProxy(a, &conn, prov, "/v1/chat/completions", "{\"model\":\"gpt@cloud\"}", null, "gpt@cloud");
        try conn.flush();
        var buf: [1024]u8 = undefined;
        const n: usize = @intCast(@max(std.c.recv(sv[1], &buf, buf.len, std.c.MSG.DONTWAIT), 0));
        try std.testing.expectEqualStrings(case.status, buf[0..@min(n, case.status.len)]);
    }
}

test "isTunneledRequest keys on the lan.tunnel marker header, case-insensitive" {
    try std.testing.expect(isTunneledRequest("X-MLX-LAN: 1\r\n"));
    try std.testing.expect(isTunneledRequest("x-mlx-lan: 1\r\n"));
    try std.testing.expect(!isTunneledRequest("Content-Type: application/json\r\n"));
    try std.testing.expect(!isTunneledRequest(""));
}

/// A loopback peer that keeps the request it was sent.
const RecordingPeer = struct {
    listener: std.c.fd_t,
    port: u16,
    req: [4096]u8 = undefined,
    len: usize = 0,

    fn listen() !RecordingPeer {
        const lst = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        var sa: std.posix.sockaddr.in = .{ .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        var sa_len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
        if (lst < 0 or std.c.bind(lst, @ptrCast(&sa), sa_len) != 0 or std.c.listen(lst, 1) != 0 or
            std.c.getsockname(lst, @ptrCast(&sa), &sa_len) != 0) return error.Sock;
        return .{ .listener = lst, .port = std.mem.bigToNative(u16, sa.port) };
    }

    /// The next connection, or -1 when none comes: a failing test must not hang its join.
    fn accept(listener: std.c.fd_t) std.c.fd_t {
        var fds = [_]std.posix.pollfd{.{ .fd = listener, .events = std.posix.POLL.IN, .revents = 0 }};
        if ((std.posix.poll(&fds, 3000) catch 0) == 0) return -1;
        return std.c.accept(listener, null, null);
    }

    fn serve(self: *RecordingPeer) void {
        const c = accept(self.listener);
        if (c < 0) return;
        defer _ = std.c.close(c);
        while (self.len < self.req.len) {
            const n = std.c.read(c, self.req[self.len..].ptr, self.req.len - self.len);
            if (n <= 0) break;
            self.len += @intCast(n);
            if (std.mem.indexOf(u8, self.req[0..self.len], "END") != null) break;
        }
        const reply = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        _ = std.c.write(c, reply.ptr, reply.len);
    }
};

/// What a peer holding saved key `s3cret` receives when a client at `client_ip` asks for its model.
fn proxiedRequest(client_ip: [4]u8, headers: []const u8, out: []u8) ![]const u8 {
    const a = std.testing.allocator;
    var peer = try RecordingPeer.listen();
    defer _ = std.c.close(peer.listener);
    var path_buf: [96]u8 = undefined;
    const keys = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/mlx-serve-lan-keys-{d}-{d}", .{ std.c.getpid(), peer.port }, 0);
    const fd = std.c.open(keys, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    const json = "{\"Studio\":\"s3cret\"}";
    _ = std.c.write(fd, json.ptr, json.len);
    _ = std.c.close(fd);
    defer _ = std.c.unlink(keys);

    var l = lan_mod.Lan{ .alloc = a, .port = 0, .discover = true, .keys_path = keys, .peers = .init(a), .known = .init(a) };
    defer {
        var it = l.peers.valueIterator();
        while (it.next()) |p| p.deinit(a);
        l.peers.deinit();
        l.known.deinit();
    }
    const models = try a.alloc(lan_mod.PeerModel, 1);
    models[0] = .{ .id = try a.dupe(u8, "gemma"), .entry_json = try a.dupe(u8, "{}") };
    l.installPeer("Studio", .{ 127, 0, 0, 1 }, peer.port, models, .proven, .{});

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .{ .bytes = client_ip, .port = 5000 } } } }, std.testing.io);
    defer conn.close();
    conn.forwarded = @import("../http/auth.zig").isForwarded(headers); // the router's stamp
    const th = try std.Thread.spawn(.{}, RecordingPeer.serve, .{&peer});
    const body = "{\"model\":\"gemma@Studio\",\"prompt\":\"END\"}";
    const raw = body[10 .. 10 + "gemma@Studio".len];
    handleLanProxy(a, &conn, &l, "POST", "/v1/completions", headers, body, raw, "gemma@Studio") catch |err| {
        th.join();
        return err;
    };
    th.join();
    @memcpy(out[0..peer.len], peer.req[0..peer.len]);
    return out[0..peer.len];
}

test "lan proxy: a saved peer key is never spent for a keyless client on the network" {
    const prev = http_server.g_api_key;
    defer http_server.g_api_key = prev;
    var buf: [4096]u8 = undefined;
    const lan_client = [4]u8{ 192, 168, 1, 50 };

    http_server.g_api_key = null;
    const keyless = try proxiedRequest(lan_client, "", &buf);
    try std.testing.expect(std.mem.indexOf(u8, keyless, "POST /v1/completions") != null);
    try std.testing.expect(std.mem.indexOf(u8, keyless, "s3cret") == null);

    const local = try proxiedRequest(.{ 127, 0, 0, 1 }, "", &buf);
    try std.testing.expect(std.mem.indexOf(u8, local, "Authorization: Bearer s3cret") != null);

    // Through a reverse proxy on this machine the client is somewhere else.
    const proxied = try proxiedRequest(.{ 127, 0, 0, 1 }, "X-Forwarded-For: 203.0.113.9\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, proxied, "s3cret") == null);

    // With --api-key set, a network client only gets this far by presenting it.
    http_server.g_api_key = "serving";
    const keyed = try proxiedRequest(lan_client, "", &buf);
    try std.testing.expect(std.mem.indexOf(u8, keyed, "Authorization: Bearer s3cret") != null);
}

test "lan proxy: the client's Content-Type, boundary and all, reaches the peer" {
    var buf: [4096]u8 = undefined;
    const sent = try proxiedRequest(.{ 127, 0, 0, 1 }, "Content-Type: multipart/form-data; boundary=XyZ\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, sent, "\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, sent, "application/json") == null);
    // A bare line feed cannot smuggle a header into the peer's request.
    const hostile = try proxiedRequest(.{ 127, 0, 0, 1 }, "Content-Type: text/plain\nX-Injected: 1\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, hostile, "X-Injected") == null);
}

test "lan: a keyed sharer's discovery refusal proves the key, and the peer's saved key then lists its models" {
    const a = std.testing.allocator;
    var reg = try ModelRegistry.init(a, std.testing.io, null, 3, 0, null);
    defer reg.deinit();
    var sharer = lan_mod.Lan{ .alloc = a, .port = 0, .discover = false, .peers = .init(a), .known = .init(a), .share = try lan_mod.SharedSet.parse(a, "all") };
    defer {
        sharer.share.?.deinit(a);
        sharer.peers.deinit();
        sharer.known.deinit();
    }
    var sch: @import("../gpu_thread/scheduler.zig").Scheduler = undefined;
    const prev = .{ http_server.global_registry, http_server.launch().global_scheduler, http_server.g_lan, http_server.g_api_key, http_server.g_api_key_strict };
    defer {
        http_server.global_registry = prev[0];
        http_server.launch().global_scheduler = prev[1];
        http_server.g_lan = prev[2];
        http_server.g_api_key = prev[3];
        http_server.g_api_key_strict = prev[4];
    }
    http_server.global_registry = reg;
    http_server.launch().global_scheduler = &sch;
    http_server.g_lan = &sharer;
    http_server.g_api_key = "s3cret";
    http_server.g_api_key_strict = true;

    // Stretched before any clock starts: an unoptimized PBKDF2 outlasts the server's accept and the client's read.
    _ = lan_mod.lanProof("s3cret", "", .{ 127, 0, 0, 1 }, 0);
    const listener = try RecordingPeer.listen();
    defer _ = std.c.close(listener.listener);
    // The challenge, then the keyed request.
    const server = try std.Thread.spawn(.{}, struct {
        fn run(lst: std.c.fd_t) void {
            for (0..2) |_| {
                const fd = RecordingPeer.accept(lst);
                if (fd < 0) return;
                var conn: Conn = undefined;
                Conn.init(&conn, .{ .socket = .{ .handle = fd, .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
                @import("../http/router.zig").handleConnection(std.testing.allocator, &conn) catch {};
                conn.close();
            }
        }
    }.run, .{listener.listener});
    defer server.join();

    var proven = false;
    const models = try lan_mod.fetchPeerModels(a, .{ 127, 0, 0, 1 }, listener.port, "Studio", "another-process", "s3cret", &proven, null);
    lan_mod.freePeerModels(a, models);
    try std.testing.expect(proven);
}

test "proxiedBody: a Windows path id is spliced back escaped, so the forwarded body stays JSON" {
    const a = std.testing.allocator;
    const body = "{\"model\":\"C:\\\\m@local\"}";
    const raw = body[10 .. body.len - 2];
    const out = try proxiedBody(a, body, raw, "C:\\m");
    defer a.free(out);
    try std.testing.expectEqualStrings("{\"model\":\"C:\\\\m\"}", out);
}
