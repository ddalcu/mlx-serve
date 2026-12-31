//! loopback, api-key gate; constTimeEql, basic auth, cookie, login page + tests

const std = @import("std");
const http_server = @import("server.zig");
const log = @import("../../sdk/util/log.zig");
const ablation = @import("../api/ablation.zig");
const nowSecs = @import("../../sdk/util/io_util.zig").nowSecs;
const keyfile = @import("../keyfile.zig");

const Conn = @import("conn.zig").Conn;
const isRoute = @import("server_root").http_routes.isRoute;
const queryDecoded = @import("../api/request_model.zig").queryDecoded;
const pairValue = @import("../api/request_model.zig").pairValue;
const percentDecoded = @import("../api/request_model.zig").percentDecoded;
const logHttpResponse = @import("respond.zig").logHttpResponse;
const sendErrorResponse = @import("errors.zig").sendErrorResponse;
const UNAUTHORIZED_ALLOW_HEADERS = @import("respond.zig").UNAUTHORIZED_ALLOW_HEADERS;

/// True if the connection's peer is a loopback address (127.0.0.0/8, ::1, or an
/// IPv4-mapped-IPv6 loopback). Loopback is the local machine → trusted and
/// exempt from the API key, so the same-host app never needs credentials.
fn ipIsLoopback(addr: std.Io.net.IpAddress) bool {
    return switch (addr) {
        .ip4 => |a4| a4.bytes[0] == 127, // 127.0.0.0/8
        .ip6 => |a6| blk: {
            const b = a6.bytes; // big-endian 16 bytes
            const zeros10: [10]u8 = @splat(0);
            // ::1
            const zeros15: [15]u8 = @splat(0);
            if (std.mem.eql(u8, b[0..15], &zeros15) and b[15] == 1) break :blk true;
            // ::ffff:127.x.x.x  (IPv4-mapped loopback)
            if (std.mem.eql(u8, b[0..10], &zeros10) and b[10] == 0xff and b[11] == 0xff and b[12] == 127) break :blk true;
            break :blk false;
        },
    };
}

/// Whether the API-key auth gate covers this peer at all: a key must be set,
/// and the peer must be non-loopback — unless `--api-key-strict` removed the
/// loopback exemption. Pure so the truth table is hermetically testable.
pub fn apiKeyGateApplies(key_set: bool, strict: bool, peer_loopback: bool) bool {
    return key_set and (!peer_loopback or strict);
}

pub fn peerIsLoopback(conn: *const Conn) bool {
    return ipIsLoopback(conn.stream.socket.address);
}

/// A reverse proxy or tunnel on this machine connects from loopback for a client that is
/// somewhere else; the headers it adds say so.
pub fn isForwarded(raw_headers: []const u8) bool {
    for ([_][]const u8{ "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "cf-connecting-ip" }) |name|
        if (findHeaderValueCI(raw_headers, name) != null) return true;
    return false;
}

/// A client on this machine itself, which may act without the key.
pub fn peerIsThisMachine(conn: *const Conn) bool {
    return peerIsLoopback(conn) and !conn.forwarded;
}

/// Whether this connection is trusted to tag committed KV-cache entries with `X-Session-Key`.
pub fn sessionTagAllowed(conn: *const Conn) bool {
    return switch (http_server.g_cache_transfer) {
        .disabled => false,
        .loopback => peerIsThisMachine(conn),
        .key => !@import("../lan/http.zig").lanGateApplies(conn),
    };
}

/// Access policy for KV-cache transfer endpoints (`POST /v1/cache/export`, `POST /v1/cache/import`, `/v1/cache/rdma/*`).
pub const CacheTransferConfig = union(enum) {
    /// Default: cache transfer endpoints are disabled.
    disabled,
    /// `--cache-transfer`: enabled for loopback peers only (`127.0.0.0/8`, `::1`, `::ffff:127.0.0.0/104`).
    loopback,
    /// `--cache-transfer-key-file <path>`: enabled from any peer presenting `Authorization: Bearer <key>`
    /// matching this SHA-256 digest (0600 file, >= 32 bytes, distinct from `--api-key`, never loopback-exempt).
    key: [32]u8,

    pub fn enabled(self: CacheTransferConfig) bool {
        return self != .disabled;
    }
};

pub const CacheTransferVerdict = enum {
    allowed,
    disabled,
    forbidden_peer,
    unauthorized,
};

pub const CacheTransferLaunchError = error{
    CacheTransferKeyRefused,
    CacheTransferKeyIsServingKey,
};

/// Resolves `--cache-transfer` / `--cache-transfer-key-file` at launch. A key file follows the same
/// ownership and 0600 mode rules as `--ablation-key-file` and must not reuse `--api-key`.
pub fn launchCacheTransfer(
    gpa: std.mem.Allocator,
    loopback_flag: bool,
    key_file: ?[]const u8,
    serving_key: ?[]const u8,
) CacheTransferLaunchError!CacheTransferConfig {
    if (key_file) |path| {
        const digest = ablation.readKey(gpa, path) catch |e| {
            log.err("[cache-transfer] key file {s} refused: {s}\n", .{ path, switch (e) {
                error.TooShort => "the key must be at least 32 bytes",
                else => |k| keyfile.reason(k),
            } });
            return error.CacheTransferKeyRefused;
        };
        if (serving_key) |s| if (ablation.Set.digestMatches(digest, s)) {
            log.err("[cache-transfer] --cache-transfer-key-file holds the serving key; cache transfer needs a key of its own\n", .{});
            return error.CacheTransferKeyIsServingKey;
        };
        log.info("[cache-transfer] enabled: authenticated peers with key from {s}\n", .{path});
        return .{ .key = digest };
    }
    if (loopback_flag) {
        log.info("[cache-transfer] enabled: loopback peers only\n", .{});
        return .loopback;
    }
    return .disabled;
}

/// Evaluates whether a peer + request headers are allowed to invoke a cache-transfer operation.
pub fn checkCacheTransferAuth(
    cfg: CacheTransferConfig,
    peer: std.Io.net.IpAddress,
    raw_headers: []const u8,
    raw_path: []const u8,
) CacheTransferVerdict {
    switch (cfg) {
        .disabled => return .disabled,
        .loopback => {
            if (!ipIsLoopback(peer) or isForwarded(raw_headers)) return .forbidden_peer;
            if (apiKeyGateApplies(http_server.g_api_key != null, http_server.g_api_key_strict, true) and
                !apiKeyAuthorized(raw_headers, raw_path))
            {
                return .unauthorized;
            }
            return .allowed;
        },
        .key => |digest| {
            const auth_hdr = findHeaderValueCI(raw_headers, "authorization") orelse return .unauthorized;
            if (!std.mem.startsWith(u8, auth_hdr, "Bearer ")) return .unauthorized;
            const presented = std.mem.trim(u8, auth_hdr["Bearer ".len..], " \t");
            if (!ablation.Set.digestMatches(digest, presented)) return .unauthorized;
            return .allowed;
        },
    }
}

/// Sends the HTTP refusal for a non-`.allowed` `CacheTransferVerdict`. Every `/v1/cache/*` route is dedicated
/// to transfer, so a disabled server answers `404` as for an endpoint it does not serve.
pub fn sendCacheTransferDenial(
    allocator: std.mem.Allocator,
    stream: *Conn,
    verdict: CacheTransferVerdict,
) !void {
    switch (verdict) {
        .allowed => {},
        .disabled => {
            try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Cache transfer is disabled; pass --cache-transfer or --cache-transfer-key-file", 404);
        },
        .forbidden_peer => {
            try sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "Cache transfer requires loopback peer or --cache-transfer-key-file", 403);
        },
        .unauthorized => {
            if (http_server.g_cache_transfer == .key) {
                try sendErrorResponse(allocator, stream, "401 Unauthorized", "authentication_error", "missing or invalid cache transfer key", 401);
            } else {
                try sendUnauthorized(stream);
            }
        },
    }
}

/// What a request's `Origin` asks for. Only a browser sends one (every cross-origin request, POST
/// and WebSocket upgrade), so a client without it is served as before.
pub const BrowserVerdict = union(enum) {
    /// No `Origin` to answer.
    none,
    /// The origin that may read the reply.
    allowed: []const u8,
    refused,
};

/// A browser may call from a page on this machine, a page this server served under a local name,
/// or an origin in `allow` (`--allow-origins`).
pub fn browserVerdict(allow: []const u8, raw_headers: []const u8) BrowserVerdict {
    const host = findHeaderValueCI(raw_headers, "host") orelse "";
    const origin = findHeaderValueCI(raw_headers, "origin");
    var any = false;
    var listed = false;
    var host_listed = false;
    var it = std.mem.tokenizeAny(u8, allow, ", ");
    while (it.next()) |raw| {
        const entry = std.mem.trimEnd(u8, raw, "/");
        any = any or std.mem.eql(u8, entry, "*");
        if (origin) |o| listed = listed or std.ascii.eqlIgnoreCase(o, entry);
        if (originAuthority(entry)) |a| host_listed = host_listed or std.ascii.eqlIgnoreCase(a, host);
    }
    // A public DNS name can be rebound to this machine, so it is not "our own page" unless listed.
    const own_name = host_listed or isLocalName(host);
    const o = origin orelse {
        // A browser's same-origin GET carries no Origin: a rebound name shows only in Host.
        const agent = findHeaderValueCI(raw_headers, "user-agent") orelse "";
        return if (any or own_name or !std.mem.startsWith(u8, agent, "Mozilla/")) .none else .refused;
    };
    // It is echoed into a response header.
    if (std.mem.indexOfAny(u8, o, "\r\n") != null) return .refused;
    if (any or listed) return .{ .allowed = o };
    const authority = originAuthority(o) orelse return .refused;
    if (isLoopbackName(authority) or (own_name and std.ascii.eqlIgnoreCase(authority, host))) return .{ .allowed = o };
    return .refused;
}

/// `host[:port]` of `scheme://host[:port]`.
fn originAuthority(origin: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, origin, "://") orelse return null;
    return origin[at + 3 ..];
}

/// The host of `host[:port]`: an IPv6 address keeps its brackets, a trailing dot is dropped.
fn hostName(authority: []const u8) []const u8 {
    const end = if (std.mem.startsWith(u8, authority, "["))
        (std.mem.indexOfScalar(u8, authority, ']') orelse return authority) + 1
    else
        std.mem.indexOfScalar(u8, authority, ':') orelse authority.len;
    return std.mem.trimEnd(u8, authority[0..end], ".");
}

fn isLoopbackName(authority: []const u8) bool {
    const name = hostName(authority);
    if (std.ascii.eqlIgnoreCase(name, "localhost") or std.ascii.endsWithIgnoreCase(name, ".localhost") or std.mem.eql(u8, name, "[::1]")) return true;
    const v4 = std.Io.net.Ip4Address.parse(name, 0) catch return false;
    return v4.bytes[0] == 127;
}

/// A host no public DNS zone can point at us: an address, a single label (or no `Host` at all,
/// which no browser does), or a private-use suffix.
fn isLocalName(authority: []const u8) bool {
    const name = hostName(authority);
    if (std.mem.startsWith(u8, name, "[") or std.mem.indexOfScalar(u8, name, '.') == null) return true;
    for ([_][]const u8{ ".local", ".localhost", ".lan", ".localdomain", ".home.arpa", ".internal" }) |suffix|
        if (std.ascii.endsWithIgnoreCase(name, suffix)) return true;
    _ = std.Io.net.Ip4Address.parse(name, 0) catch return false;
    return true;
}

/// The browser gate on a request head. False when the page is refused (the 403 is sent).
pub fn admitBrowser(allocator: std.mem.Allocator, stream: *Conn, raw_headers: []const u8) !bool {
    switch (browserVerdict(http_server.g_allow_origins, raw_headers)) {
        .none => return true,
        .allowed => |origin| if (stream.allowOrigin(origin)) return true,
        .refused => {},
    }
    log.warn("[http] 403 browser page refused (Origin {s}, Host {s}); --allow-origins lists other origins\n", .{
        findHeaderValueCI(raw_headers, "origin") orelse "none",
        findHeaderValueCI(raw_headers, "host") orelse "none",
    });
    try sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "This server does not answer this web page; start it with --allow-origins <origin>", 403);
    return false;
}

/// Case-insensitive HTTP header lookup in the raw header block. `name_lower`
/// must be lowercase (e.g. "authorization"). Returns the trimmed value, or null.
pub fn findHeaderValueCI(headers: []const u8, name_lower: []const u8) ?[]const u8 {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    while (lines.next()) |line| {
        if (line.len <= name_lower.len + 1) continue;
        var match = true;
        for (0..name_lower.len) |j| {
            if (std.ascii.toLower(line[j]) != name_lower[j]) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        if (line[name_lower.len] != ':') continue;
        return std.mem.trim(u8, line[name_lower.len + 1 ..], " \t");
    }
    return null;
}

/// Constant-time equality — avoids a timing oracle on the API key.
fn constTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}

/// Extract a query-string parameter from the RAW (un-stripped) request path,
/// e.g. `queryParamValue("/metrics?api_key=abc", "api_key") == "abc"`.
pub fn queryParamValue(raw_path: []const u8, name: []const u8) ?[]const u8 {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return null;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (std.mem.eql(u8, pair[0..eq], name)) return pair[eq + 1 ..];
    }
    return null;
}

/// True if an `Authorization: Basic base64(user:pass)` value carries the key as
/// its password (browser index/metrics pages send this after the Basic prompt).
/// A user-only entry (no colon) matching the key is also accepted.
fn basicAuthMatches(enc: []const u8, key: []const u8) bool {
    var dbuf: [1024]u8 = undefined;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(enc) catch return false;
    if (dec_len > dbuf.len) return false;
    std.base64.standard.Decoder.decode(dbuf[0..dec_len], enc) catch return false;
    const creds = dbuf[0..dec_len];
    const pass = if (std.mem.indexOfScalar(u8, creds, ':')) |c| creds[c + 1 ..] else creds;
    return constTimeEql(pass, key);
}

/// True if the request is authorized for the configured `g_api_key` (or no key
/// is set). Accepts, in order: `Authorization: Bearer <key>`, HTTP Basic (key as
/// the password), `x-api-key: <key>` (Anthropic), and `?api_key=` / `?key=`.
pub fn apiKeyAuthorized(raw_headers: []const u8, raw_path: []const u8) bool {
    const key = http_server.g_api_key orelse return true;
    if (findHeaderValueCI(raw_headers, "authorization")) |auth| {
        if (std.mem.startsWith(u8, auth, "Bearer ")) {
            if (constTimeEql(std.mem.trim(u8, auth["Bearer ".len..], " \t"), key)) return true;
        } else if (std.mem.startsWith(u8, auth, "Basic ")) {
            if (basicAuthMatches(std.mem.trim(u8, auth["Basic ".len..], " \t"), key)) return true;
        }
    }
    if (findHeaderValueCI(raw_headers, "x-api-key")) |xk| {
        if (constTimeEql(xk, key)) return true;
    }
    if (findHeaderValueCI(raw_headers, "cookie")) |c| {
        if (pairValue(c, ';', LOGIN_COOKIE)) |v| if (loginPassValid(v, key, wallSecs())) return true;
    }
    var qbuf: [512]u8 = undefined;
    inline for (.{ "api_key", "key" }) |name| {
        if (queryDecoded(&qbuf, raw_path, name)) |q| if (constTimeEql(q, key)) return true;
    }
    return false;
}

/// The console's login cookie: a pass signed with the key, so the browser never stores the key, a
/// restart keeps the login and changing the key ends it. HttpOnly, so page scripts never read it.
/// SameSite=Lax: under Strict a browser withholds it when a link on another site opens the page.
const LOGIN_COOKIE = "mlx_serve_login";
const LOGIN_SECS = 30 * 24 * 60 * 60;
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;

fn wallSecs() i64 {
    return nowSecs(std.Io.Threaded.global_single_threaded.io());
}

fn loginPassTag(expires: []const u8, key: []const u8) [2 * Hmac.mac_length]u8 {
    var mac: [Hmac.mac_length]u8 = undefined;
    var h = Hmac.init(key);
    h.update("mlx-serve console login\n");
    h.update(expires);
    h.final(&mac);
    return std.fmt.bytesToHex(mac, .lower);
}

/// `<expiry, Unix seconds>.<HMAC-SHA256 of it under the key, hex>`.
fn loginPass(buf: []u8, key: []const u8, expires: i64) ![]const u8 {
    var num: [20]u8 = undefined;
    const e = try std.fmt.bufPrint(&num, "{d}", .{expires});
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ e, &loginPassTag(e, key) });
}

fn loginPassValid(pass: []const u8, key: []const u8, now: i64) bool {
    const dot = std.mem.indexOfScalar(u8, pass, '.') orelse return false;
    if (!constTimeEql(pass[dot + 1 ..], &loginPassTag(pass[0..dot], key))) return false;
    return (std.fmt.parseInt(i64, pass[0..dot], 10) catch return false) > now;
}

pub fn encodedKeyMatches(encoded: []const u8, key: []const u8) bool {
    var buf: [512]u8 = undefined;
    return constTimeEql(percentDecoded(&buf, encoded) orelse return false, key);
}

/// Form encoding's own alphabet: nothing that could end a header or a cookie.
pub fn cookieSafe(v: []const u8) bool {
    if (v.len == 0 or v.len > 512) return false;
    for (v) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "%+-._*~", c) == null) return false;
    return true;
}

/// Drops the form-encoded blanks a pasted key brings along at either end; one of only blanks stays, a wrong key.
fn trimEncodedBlanks(v: []const u8) []const u8 {
    const blanks = [_][]const u8{ "+", "%20", "%09", "%0D", "%0A", "%0d", "%0a" };
    var s = v;
    trim: while (true) {
        for (blanks) |b| {
            if (std.mem.startsWith(u8, s, b)) {
                s = s[b.len..];
                continue :trim;
            }
            if (std.mem.endsWith(u8, s, b)) {
                s = s[0 .. s.len - b.len];
                continue :trim;
            }
        }
        return if (s.len == 0) v else s;
    }
}

/// The still-encoded `api_key` of the login form's POST, or null when this is not that POST.
pub fn loginFormKey(method: []const u8, path: []const u8, content_type: []const u8, body: []const u8) ?[]const u8 {
    if (!std.mem.eql(u8, method, "POST") or !isRoute(path, "/")) return null;
    if (!std.mem.startsWith(u8, content_type, "application/x-www-form-urlencoded")) return null;
    const v = trimEncodedBlanks(pairValue(body, '&', "api_key") orelse return null);
    return if (cookieSafe(v)) v else null;
}

/// Trade an accepted key for the cookie and send the browser to the bare page, so the key
/// never sits in the URL (`./` keeps a reverse proxy's path prefix). Drops the old cookie that held the key.
pub fn sendLoginCookie(stream: *Conn, key: []const u8) !void {
    logHttpResponse("303 See Other", "", "");
    var pass_buf: [128]u8 = undefined;
    const pass = try loginPass(&pass_buf, key, wallSecs() + LOGIN_SECS);
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 303 See Other\r\nLocation: ./\r\nSet-Cookie: " ++ LOGIN_COOKIE ++ "={s}; Path=/; Max-Age={d}; HttpOnly; SameSite=Lax\r\nSet-Cookie: mlx_serve_key=; Path=/; Max-Age=0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{ pass, LOGIN_SECS }) catch return error.Overflow;
    try stream.writeAll(hdr);
    stream.length_framed = true;
}

/// A browser opening the page (`GET /` that accepts HTML) without the key gets
/// the login form: a Basic prompt is easy to miss and never returns once cancelled.
pub fn wantsLoginPage(method: []const u8, path: []const u8, raw_headers: []const u8) bool {
    if (!std.mem.eql(u8, method, "GET") or !isRoute(path, "/")) return false;
    const accept = findHeaderValueCI(raw_headers, "accept") orelse return false;
    return std.mem.indexOf(u8, accept, "text/html") != null;
}

/// The login form, saying so when a key was offered and refused (a login that ended is not one). Script-free:
/// it POSTs the key back to `/` (`loginFormKey`), which answers with the cookie.
pub fn loginPage(raw_headers: []const u8, raw_path: []const u8) []const u8 {
    const tried = findHeaderValueCI(raw_headers, "authorization") != null or
        findHeaderValueCI(raw_headers, "x-api-key") != null or
        queryParamValue(raw_path, "api_key") != null or
        queryParamValue(raw_path, "key") != null;
    return if (tried) loginPageHtml("<p class=err>That key was not accepted. Try again.</p>") else loginPageHtml("");
}

pub fn loginPageHtml(comptime note: []const u8) []const u8 {
    return
    \\<!doctype html>
    \\<html lang="en"><head><meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width,initial-scale=1">
    \\<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'">
    \\<title>MLX Serve · API key required</title>
    \\<style>
    \\:root{color-scheme:light dark;font-family:system-ui,sans-serif}
    \\body{margin:0;min-height:100vh;display:grid;place-items:center;background:Canvas;color:CanvasText}
    \\main{width:min(22rem,calc(100vw - 2rem));padding:1.75rem;border:1px solid color-mix(in srgb,CanvasText 15%,transparent);border-radius:.75rem}
    \\h1{font-size:1.15rem;margin:0 0 .5rem}p{margin:0 0 1rem;font-size:.9rem;opacity:.8}
    \\.err{color:#d33;opacity:1}
    \\input,button{box-sizing:border-box;width:100%;font:inherit;padding:.6rem .7rem;border-radius:.5rem}
    \\input{border:1px solid color-mix(in srgb,CanvasText 30%,transparent);background:Canvas;color:CanvasText;margin-bottom:.75rem}
    \\button{border:0;background:#0a6cff;color:#fff;cursor:pointer}
    \\</style></head><body><main>
    \\<h1>API key required</h1>
    \\<p>This MLX Serve server requires an API key. Enter the key the server was started with.</p>
    \\
++ note ++
    \\<form method="post">
    \\<input type="password" name="api_key" placeholder="API key" autocomplete="current-password" required autofocus>
    \\<button type="submit">Continue</button>
    \\</form>
    \\</main></body></html>
    \\
    ;
}

/// Send a 401 with a Basic-auth challenge so browsers prompt for the key on the
/// index + metrics pages; API clients read the JSON error body.
pub fn sendUnauthorized(stream: *Conn) !void {
    const body = "{\"error\":{\"message\":\"missing or invalid API key\",\"type\":\"authentication_error\"}}";
    logHttpResponse("401 Unauthorized", "application/json", body);
    if (stream.ws_mode) |bridge| {
        if (body.len > 0) try bridge.sendText(body);
        return;
    }
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nWWW-Authenticate: Basic realm=\"mlx-serve\"\r\nConnection: close\r\nAccess-Control-Allow-Headers: " ++ UNAUTHORIZED_ALLOW_HEADERS ++ "\r\n\r\n", .{body.len}) catch return error.Overflow;
    try stream.writeAll(hdr);
    stream.length_framed = true;
    try stream.writeAll(body);
}

// ── tests ──

test "apiKeyGateApplies: strict removes exactly the loopback exemption" {
    // No key: fully open regardless of strictness or peer.
    try std.testing.expect(!apiKeyGateApplies(false, false, true));
    try std.testing.expect(!apiKeyGateApplies(false, true, false));
    // Key, default: loopback exempt, network gated.
    try std.testing.expect(!apiKeyGateApplies(true, false, true));
    try std.testing.expect(apiKeyGateApplies(true, false, false));
    // Key, strict: everyone gated.
    try std.testing.expect(apiKeyGateApplies(true, true, true));
    try std.testing.expect(apiKeyGateApplies(true, true, false));
}

test "apiKeyAuthorized accepts Bearer, x-api-key, Basic, and query param" {
    const prev = http_server.g_api_key;
    defer http_server.g_api_key = prev;
    http_server.g_api_key = "s3cret";

    // Bearer
    try std.testing.expect(apiKeyAuthorized("Authorization: Bearer s3cret\r\n", "/v1/chat/completions"));
    // x-api-key (Anthropic)
    try std.testing.expect(apiKeyAuthorized("x-api-key: s3cret\r\n", "/v1/messages"));
    // Basic — base64("user:s3cret") = "dXNlcjpzM2NyZXQ="
    try std.testing.expect(apiKeyAuthorized("Authorization: Basic dXNlcjpzM2NyZXQ=\r\n", "/"));
    // Query param (browser fallback)
    try std.testing.expect(apiKeyAuthorized("", "/metrics.json?api_key=s3cret"));
    try std.testing.expect(apiKeyAuthorized("", "/metrics?key=s3cret"));

    // Wrong / missing key is rejected
    try std.testing.expect(!apiKeyAuthorized("Authorization: Bearer wrong\r\n", "/"));
    try std.testing.expect(!apiKeyAuthorized("x-api-key: nope\r\n", "/"));
    try std.testing.expect(!apiKeyAuthorized("", "/v1/models"));

    // The login form percent-encodes the key it sends back (a base64 key has + / =).
    http_server.g_api_key = "a+b/c=";
    try std.testing.expect(apiKeyAuthorized("", "/?api_key=a%2Bb%2Fc%3D"));
    try std.testing.expect(!apiKeyAuthorized("", "/?api_key=a%2Bb"));

    // No key configured ⇒ always authorized (open mode)
    http_server.g_api_key = null;
    try std.testing.expect(apiKeyAuthorized("", "/v1/chat/completions"));
}

test "a browser opening the page without the key gets a login form; API clients do not" {
    const html = "Accept: text/html,application/xhtml+xml,*/*;q=0.8\r\n";
    try std.testing.expect(wantsLoginPage("GET", "/", html));
    try std.testing.expect(!wantsLoginPage("GET", "/", "Accept: */*\r\n"));
    try std.testing.expect(!wantsLoginPage("GET", "/v1/models", html));
    try std.testing.expect(!wantsLoginPage("POST", "/", html));

    const first = loginPage("", "/");
    try std.testing.expect(std.mem.indexOf(u8, first, "name=\"api_key\"") != null);
    // POST, so the key never lands in the URL, history or a Referer (#887).
    try std.testing.expect(std.mem.indexOf(u8, first, "method=\"post\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, first, "<script") == null);
    try std.testing.expect(std.mem.indexOf(u8, first, "not accepted") == null);
    // A key that was tried and failed says so, whichever way it came.
    try std.testing.expect(std.mem.indexOf(u8, loginPage("", "/?api_key=bad"), "not accepted") != null);
    try std.testing.expect(std.mem.indexOf(u8, loginPage("Authorization: Basic dTpi\r\n", "/"), "not accepted") != null);
}

test "the login form's key is read from its own POST only (#887)" {
    // The form body is percent-encoded.
    try std.testing.expectEqualStrings("a%2Bb%2Fc%3D", loginFormKey("POST", "/", "application/x-www-form-urlencoded", "api_key=a%2Bb%2Fc%3D").?);
    try std.testing.expect(loginFormKey("GET", "/", "application/x-www-form-urlencoded", "api_key=x") == null);
    try std.testing.expect(loginFormKey("POST", "/v1/models", "application/x-www-form-urlencoded", "api_key=x") == null);
    try std.testing.expect(loginFormKey("POST", "/", "application/json", "{}") == null);
    // Blanks around a pasted key go; the key's own encoded `+` stays.
    try std.testing.expectEqualStrings("%2Bb%2B", loginFormKey("POST", "/", "application/x-www-form-urlencoded", "api_key=+%20%09%2Bb%2B%0D%0A+").?);
    try std.testing.expectEqualStrings("++", loginFormKey("POST", "/", "application/x-www-form-urlencoded", "api_key=++").?);
    // What the router compares it with.
    try std.testing.expect(encodedKeyMatches("a%2Bb%2Fc%3D", "a+b/c="));
    try std.testing.expect(!encodedKeyMatches("a%2Bb", "a+b/c="));
}

test "a console login lasts 30 days, never holds the key, and ends with its date or its key" {
    const prev = http_server.g_api_key;
    defer http_server.g_api_key = prev;
    http_server.g_api_key = "a+b/c=";

    // What the browser is handed.
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    const io = std.Io.Threaded.global_single_threaded.io();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } } } }, io);
    try sendLoginCookie(&conn, "a+b/c=");
    _ = std.c.close(sv[0]);
    var buf: [1024]u8 = undefined;
    const n = std.c.read(sv[1], &buf, buf.len);
    try std.testing.expect(n > 0);
    const head = buf[0..@intCast(n)];
    const set = findHeaderValueCI(head, "set-cookie").?;
    try std.testing.expect(std.mem.indexOf(u8, set, "; Path=/; Max-Age=2592000; HttpOnly; SameSite=Lax") != null);
    try std.testing.expect(std.mem.indexOf(u8, head, "a+b/c=") == null and std.mem.indexOf(u8, head, "a%2Bb%2Fc%3D") == null);

    try std.testing.expect(std.mem.indexOf(u8, head, "\r\nSet-Cookie: mlx_serve_key=; Path=/; Max-Age=0\r\n") != null);

    // Sent back beside another cookie it authorizes; under another name, or as the key itself, it does not.
    const pass = pairValue(set, ';', LOGIN_COOKIE).?;
    var line: [256]u8 = undefined;
    try std.testing.expect(apiKeyAuthorized(try std.fmt.bufPrint(&line, "Cookie: theme=dark; " ++ LOGIN_COOKIE ++ "={s}\r\n", .{pass}), "/v1/models"));
    try std.testing.expect(!apiKeyAuthorized(try std.fmt.bufPrint(&line, "Cookie: x" ++ LOGIN_COOKIE ++ "={s}\r\n", .{pass}), "/"));
    try std.testing.expect(!apiKeyAuthorized("Cookie: " ++ LOGIN_COOKIE ++ "=a%2Bb%2Fc%3D\r\n", "/"));
    try std.testing.expect(!apiKeyAuthorized("Cookie: mlx_serve_key=a%2Bb%2Fc%3D\r\n", "/"));
    // The signed date is the 30 days the browser was told, and the gate holds the cookie to it.
    try std.testing.expect(loginPassValid(pass, "a+b/c=", wallSecs() + LOGIN_SECS - 60));
    try std.testing.expect(!loginPassValid(pass, "a+b/c=", wallSecs() + LOGIN_SECS));
    var pbuf: [128]u8 = undefined;
    const ended = try loginPass(&pbuf, "a+b/c=", wallSecs());
    try std.testing.expect(!apiKeyAuthorized(try std.fmt.bufPrint(&line, "Cookie: " ++ LOGIN_COOKIE ++ "={s}\r\n", .{ended}), "/"));
    // A login that ended is asked for again, not called a wrong key.
    try std.testing.expect(std.mem.indexOf(u8, loginPage("Cookie: " ++ LOGIN_COOKIE ++ "=1.00\r\n", "/"), "not accepted") == null);

    const p = try loginPass(&pbuf, "k", 1000);
    try std.testing.expect(loginPassValid(p, "k", 999));
    try std.testing.expect(!loginPassValid(p, "k", 1000)); // its date has come
    try std.testing.expect(!loginPassValid(p, "other", 999)); // the key was changed
    var forged: [128]u8 = undefined;
    try std.testing.expect(!loginPassValid(try std.fmt.bufPrint(&forged, "9{s}", .{p}), "k", 999)); // a later date
    for ([_][]const u8{ "", ".", "1000", "1000.", p[0 .. p.len - 1] }) |bad| try std.testing.expect(!loginPassValid(bad, "k", 999));
}

test "sessionTagAllowed: loopback cache transfer does not extend to a client behind a same-host proxy" {
    const prev = http_server.g_cache_transfer;
    defer http_server.g_cache_transfer = prev;
    http_server.g_cache_transfer = .loopback;
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
    try std.testing.expect(sessionTagAllowed(&conn));
    conn.forwarded = true;
    try std.testing.expect(!sessionTagAllowed(&conn));
}

test "ipIsLoopback exempts local addresses only" {
    // IPv4 loopback (whole 127.0.0.0/8) is exempt; a LAN address is not.
    try std.testing.expect(ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } }));
    try std.testing.expect(ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 127, 3, 2, 1 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 192, 168, 1, 42 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 10, 0, 0, 5 }, .port = 0 } }));
    // IPv6 ::1 is exempt; a routable v6 address is not.
    try std.testing.expect(ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = 0 } }));
    // IPv4-mapped loopback ::ffff:127.0.0.1
    try std.testing.expect(ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127, 0, 0, 1 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = 0 } }));
}

test "checkCacheTransferAuth: disabled, loopback-only, and key-file policies" {
    const prev_key = http_server.g_api_key;
    const prev_strict = http_server.g_api_key_strict;
    defer {
        http_server.g_api_key = prev_key;
        http_server.g_api_key_strict = prev_strict;
    }
    http_server.g_api_key = null;
    http_server.g_api_key_strict = false;

    const lo4: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
    const lo6: std.Io.net.IpAddress = .{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = 0 } };
    const lan: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 192, 168, 1, 10 }, .port = 0 } };
    const private10: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 198, 51, 100, 2 }, .port = 0 } };

    // Disabled rejects every peer.
    try std.testing.expectEqual(CacheTransferVerdict.disabled, checkCacheTransferAuth(.disabled, lo4, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.disabled, checkCacheTransferAuth(.disabled, lan, "", "/v1/cache/import"));

    // Loopback mode admits only loopback peers (no private-subnet exemption).
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(.loopback, lo4, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(.loopback, lo6, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.forbidden_peer, checkCacheTransferAuth(.loopback, lan, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.forbidden_peer, checkCacheTransferAuth(.loopback, private10, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.forbidden_peer, checkCacheTransferAuth(.loopback, lo4, "X-Forwarded-For: 203.0.113.7\r\n", "/v1/cache/import"));

    // Loopback mode respects --api-key-strict when --api-key is set.
    http_server.g_api_key = "serving-secret";
    http_server.g_api_key_strict = false;
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(.loopback, lo4, "", "/v1/cache/import"));
    http_server.g_api_key_strict = true;
    try std.testing.expectEqual(CacheTransferVerdict.unauthorized, checkCacheTransferAuth(.loopback, lo4, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(.loopback, lo4, "Authorization: Bearer serving-secret\r\n", "/v1/cache/import"));

    // Key mode requires Bearer matching its own SHA-256 digest from any IP (including loopback) and rejects the serving key.
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("transfer-secret-0123456789abcdef0123", &digest, .{});
    const keyed: CacheTransferConfig = .{ .key = digest };
    try std.testing.expectEqual(CacheTransferVerdict.unauthorized, checkCacheTransferAuth(keyed, lo4, "", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.unauthorized, checkCacheTransferAuth(keyed, lan, "Authorization: Bearer serving-secret\r\n", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.unauthorized, checkCacheTransferAuth(keyed, lan, "x-api-key: transfer-secret-0123456789abcdef0123\r\n", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(keyed, lo4, "Authorization: Bearer transfer-secret-0123456789abcdef0123\r\n", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(keyed, lan, "Authorization: Bearer transfer-secret-0123456789abcdef0123\r\n", "/v1/cache/import"));
    try std.testing.expectEqual(CacheTransferVerdict.allowed, checkCacheTransferAuth(keyed, private10, "Authorization: Bearer transfer-secret-0123456789abcdef0123\r\n", "/v1/cache/import"));
}

test "launchCacheTransfer rejects a key file that reuses --api-key and accepts a distinct 0600 key file" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(std.testing.io, &root_buf)];
    const a = std.testing.allocator;
    const path = try std.fs.path.join(a, &.{ root, "transfer.key" });
    defer a.free(path);
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);
    const key = "cache-transfer-key-0123456789-0123456789";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "transfer.key", .data = key ++ "\n" });
    _ = std.c.chmod(path_z, 0o600);

    try std.testing.expectEqual(CacheTransferConfig.disabled, try launchCacheTransfer(a, false, null, null));
    try std.testing.expectEqual(CacheTransferConfig.loopback, try launchCacheTransfer(a, true, null, null));
    try std.testing.expectError(error.CacheTransferKeyIsServingKey, launchCacheTransfer(a, false, path, key));

    const cfg = try launchCacheTransfer(a, false, path, "different-serving-key");
    try std.testing.expect(cfg == .key);
    try std.testing.expect(ablation.Set.digestMatches(cfg.key, key));
}
