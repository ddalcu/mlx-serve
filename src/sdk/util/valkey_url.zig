//! Endpoint and namespace parser for `--prefix-cache-valkey` and `--prefix-cache-valkey-namespace`.

const std = @import("std");

pub const default_port: u16 = 6379;
pub const default_namespace = "mlx-serve";

pub const ParseError = error{
    EmptyEndpoint,
    ControlCharacter,
    UnsupportedScheme,
    EmptyPassword,
    EmptyHost,
    InvalidHost,
    InvalidPort,
    InvalidQuery,
    InvalidNamespace,
};

pub const Endpoint = struct {
    host: []const u8,
    port: u16 = default_port,
    user: ?[]const u8 = null,
    password: ?[]const u8 = null,
    ttl_secs: u32 = 0,
};

pub fn validateNamespace(raw: []const u8) ParseError![]const u8 {
    if (raw.len == 0 or raw.len > 64 or raw[0] == ':' or raw[raw.len - 1] == ':') {
        return error.InvalidNamespace;
    }
    for (raw, 0..) |c, i| {
        if (c == ':') {
            if (i > 0 and raw[i - 1] == ':') return error.InvalidNamespace;
        } else if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_' and c != '-') {
            return error.InvalidNamespace;
        }
    }
    return raw;
}

pub fn parse(raw: []const u8) ParseError!?Endpoint {
    if (raw.len == 0) return error.EmptyEndpoint;
    for (raw) |c| {
        if (c <= 0x20 or c >= 0x7f) return error.ControlCharacter;
    }
    if (std.ascii.eqlIgnoreCase(raw, "off") or std.mem.eql(u8, raw, "0")) {
        return null;
    }

    var rest = raw;
    if (std.mem.indexOf(u8, rest, "://")) |idx| {
        const scheme = rest[0..idx];
        if (!std.ascii.eqlIgnoreCase(scheme, "valkey") and !std.ascii.eqlIgnoreCase(scheme, "redis")) {
            return error.UnsupportedScheme;
        }
        rest = rest[idx + 3 ..];
    }

    var out: Endpoint = .{ .host = "" };
    if (std.mem.indexOfScalar(u8, rest, '?')) |q_idx| {
        const query = rest[q_idx + 1 ..];
        rest = rest[0..q_idx];
        if (!std.mem.startsWith(u8, query, "ttl=")) return error.InvalidQuery;
        out.ttl_secs = std.fmt.parseInt(u32, query["ttl=".len..], 10) catch return error.InvalidQuery;
    }

    if (std.mem.lastIndexOfScalar(u8, rest, '@')) |at| {
        const auth = rest[0..at];
        rest = rest[at + 1 ..];
        if (auth.len == 0) return error.EmptyPassword;
        if (std.mem.indexOfScalar(u8, auth, ':')) |c| {
            if (auth[c + 1 ..].len == 0) return error.EmptyPassword;
            out.user = if (c > 0) auth[0..c] else null;
            out.password = auth[c + 1 ..];
        } else {
            out.user = auth;
        }
    }

    if (rest.len == 0) return error.EmptyHost;
    if (rest[0] == '[') {
        const close = std.mem.indexOfScalar(u8, rest, ']') orelse return error.InvalidHost;
        if (close <= 1) return error.EmptyHost;
        out.host = rest[1..close];
        const tail = rest[close + 1 ..];
        if (tail.len > 0) {
            if (tail[0] != ':') return error.InvalidPort;
            out.port = std.fmt.parseInt(u16, tail[1..], 10) catch return error.InvalidPort;
            if (out.port == 0) return error.InvalidPort;
        }
    } else if (std.mem.indexOfScalar(u8, rest, ':')) |c| {
        if (c == 0 or std.mem.indexOfScalarPos(u8, rest, c + 1, ':') != null) {
            return error.InvalidHost;
        }
        out.host = rest[0..c];
        out.port = std.fmt.parseInt(u16, rest[c + 1 ..], 10) catch return error.InvalidPort;
        if (out.port == 0) return error.InvalidPort;
    } else {
        out.host = rest;
    }

    if (std.mem.indexOfAny(u8, out.host, "[]/@") != null) return error.InvalidHost;
    return out;
}

test "valkey_url: host, IPv6, schemes, auth, ttl, validation and off" {
    try std.testing.expect((try parse("off")) == null);
    try std.testing.expect((try parse("0")) == null);

    const bare = (try parse("10.0.6.10")).?;
    try std.testing.expectEqualStrings("10.0.6.10", bare.host);
    try std.testing.expectEqual(@as(u16, 6379), bare.port);

    const v6 = (try parse("[::1]:6381")).?;
    try std.testing.expectEqualStrings("::1", v6.host);
    try std.testing.expectEqual(@as(u16, 6381), v6.port);

    const full = (try parse("valkey://alice:s3cr3t@10.0.6.10:6379?ttl=3600")).?;
    try std.testing.expectEqualStrings("alice", full.user.?);
    try std.testing.expectEqualStrings("s3cr3t", full.password.?);
    try std.testing.expectEqual(@as(u32, 3600), full.ttl_secs);

    const cpw = (try parse("redis://:onlypass@127.0.0.1")).?;
    try std.testing.expect(cpw.user == null);
    try std.testing.expectEqualStrings("onlypass", cpw.password.?);

    for ([_][]const u8{ "", "10.0.6.10\r\n", "rediss://10.0.6.10", "valkey://:@10.0.6.10", ":6379", "10.0.6.10:0", "::1:6379", "valkey://10.0.6.10/2", "valkey://10.0.6.10?ns=foo" }) |bad| {
        if (parse(bad)) |_| return error.TestUnexpectedResult else |_| {}
    }

    for ([_][]const u8{ "", ":leading", "trailing:", "double::colon", "glob*char" }) |bad| {
        try std.testing.expectError(error.InvalidNamespace, validateNamespace(bad));
    }
    try std.testing.expectEqualStrings("mlx-serve_1.prod:a", try validateNamespace("mlx-serve_1.prod:a"));
}
