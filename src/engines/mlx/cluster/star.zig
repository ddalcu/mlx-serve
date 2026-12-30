const std = @import("std");

pub const Coordinator = struct { ip4: [4]u8, port: u16 };

pub fn parseCoordinator(text: []const u8) !Coordinator {
    const colon = std.mem.lastIndexOfScalar(u8, text, ':') orelse return error.DistBadCoordinator;
    var out: Coordinator = .{ .ip4 = undefined, .port = std.fmt.parseInt(u16, text[colon + 1 ..], 10) catch return error.DistBadCoordinator };
    var it = std.mem.splitScalar(u8, text[0..colon], '.');
    for (&out.ip4) |*b| b.* = std.fmt.parseInt(u8, it.next() orelse return error.DistBadCoordinator, 10) catch return error.DistBadCoordinator;
    if (it.next() != null) return error.DistBadCoordinator;
    return out;
}

pub const Cable = struct { coordinator: []const u8, device: []const u8 };

/// Two coordinator addresses select two ordinary pair workers. Their RDMA and bell
/// listeners must be distinguishable even when one binds all addresses.
pub fn parse(rank: u32, size: u32, addresses: []const u8, devices: []const u8) !?[2]Cable {
    if (std.mem.indexOfScalar(u8, addresses, ',') == null) return null;
    if (rank != 0 or size != 3) return error.InvalidArgs;
    var coords = std.mem.splitScalar(u8, addresses, ',');
    var ports = std.mem.splitScalar(u8, devices, ',');
    if (!std.mem.eql(u8, ports.next().?, "-")) return error.DistDeviceList;
    var result: [2]Cable = undefined;
    var parsed: [2]Coordinator = undefined;
    for (&result, &parsed) |*cable, *addr| {
        const coord = std.mem.trim(u8, coords.next() orelse return error.DistBadCoordinator, " ");
        addr.* = try parseCoordinator(coord);
        if (addr.port == 0 or addr.port == 65535) return error.DistBadCoordinator;
        const dev = std.mem.trim(u8, ports.next() orelse return error.DistDeviceList, " ");
        if (!std.mem.startsWith(u8, dev, "rdma_en") or dev.len == 7) return error.DistDeviceList;
        for (dev[7..]) |c| if (!std.ascii.isDigit(c)) return error.DistDeviceList;
        cable.* = .{ .coordinator = coord, .device = dev };
    }
    if (coords.next() != null) return error.DistBadCoordinator;
    if (ports.next() != null or std.mem.eql(u8, result[0].device, result[1].device)) return error.DistDeviceList;
    const a, const b = parsed;
    const any_ip = [4]u8{ 0, 0, 0, 0 };
    if ((std.meta.eql(a.ip4, b.ip4) or std.meta.eql(a.ip4, any_ip) or std.meta.eql(b.ip4, any_ip)) and
        @max(a.port, b.port) - @min(a.port, b.port) <= 1) return error.DistBadCoordinator;
    return result;
}

/// The first stage always returns its result, even when the last one only fills caches.
pub fn traverse(comptime T: type, context: anytype, input: T, want_output: bool, comptime step: anytype, comptime release: fn (T) void) !T {
    const middle = try step(context, 1, input, true);
    defer release(middle);
    return step(context, 2, middle, want_output);
}

test "star: two independent pair endpoints in worker order" {
    const pair = (try parse(0, 3, "10.254.77.1:32323,10.254.78.1:32323", "-,rdma_en6,rdma_en1")).?;
    try std.testing.expectEqualStrings("rdma_en6", pair[0].device);
    try std.testing.expectEqualStrings("10.254.78.1:32323", pair[1].coordinator);
    try std.testing.expectEqualStrings("rdma_en1", pair[1].device);
    try std.testing.expect(try parse(0, 3, "10.254.77.1:32323", "-,a,b") == null);
    for ([_][]const u8{ "10.0.0.1:10,10.0.0.1:11", "0.0.0.0:10,10.0.0.2:10", "10.0.0.1:65535,10.0.0.2:10", "bad,10.0.0.1:10" }) |addresses|
        try std.testing.expectError(error.DistBadCoordinator, parse(0, 3, addresses, "-,rdma_en1,rdma_en2"));
    for ([_][]const u8{ "-,rdma_en1,rdma_en1", "-,rdma_en1", "-,rdma_en1,-", "-,rdma_en1+rdma_en2,rdma_en3" }) |devices|
        try std.testing.expectError(error.DistDeviceList, parse(0, 3, "10.0.0.1:10,10.0.0.2:10", devices));
    try std.testing.expectError(error.InvalidArgs, parse(1, 3, "a,b", "-,a,b"));
}

test "star: each worker receives the previous stage output, including cache-only prefill" {
    const Fake = struct {
        seen: [2]i32 = .{ 0, 0 },
        returned: [2]bool = .{ false, false },
        fn release(_: i32) void {}
        fn step(self: *@This(), worker: u32, input: i32, want_output: bool) !i32 {
            self.seen[worker - 1] = input;
            self.returned[worker - 1] = want_output;
            return input * 10 + @as(i32, @intCast(worker));
        }
    };
    for ([_]bool{ true, false }) |want_output| {
        var f: Fake = .{};
        try std.testing.expectEqual(@as(i32, 712), try traverse(i32, &f, 7, want_output, Fake.step, Fake.release));
        try std.testing.expectEqual([2]i32{ 7, 71 }, f.seen);
        try std.testing.expectEqual([2]bool{ true, want_output }, f.returned);
    }
}
