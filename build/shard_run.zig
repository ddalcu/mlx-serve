//! Runs `shards` copies of a Zig test binary concurrently on N OS threads via `--listen=-`,
//! bypassing Zig's `Io.Threaded` `async_limit = cpu_count - 1` cap that serializes shards on 3-vCPU CI runners.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const process = std.process;

const ShardResult = struct {
    total: u32 = 0,
    skip: u32 = 0,
    fail: u32 = 0,
    crash: u32 = 0,
    leak: u32 = 0,
    log_err: u32 = 0,
    runner_err: ?[]const u8 = null,
    errors: []const u8 = "",
    elapsed_ms: i64 = 0,

    fn ok(self: ShardResult) bool {
        return self.runner_err == null and self.fail == 0 and self.crash == 0 and self.leak == 0 and self.log_err == 0;
    }
};

fn formatShardVar(buf: []u8, k: u32, n: u32) []const u8 {
    return std.fmt.bufPrint(buf, "{d}/{d}", .{ k, n }) catch unreachable;
}

const Metadata = struct {
    names: []const u32,
    expected_panic_msgs: []const u32,
    string_bytes: []const u8,
    next_index: u32 = 0,

    fn testName(self: Metadata, index: u32) []const u8 {
        return std.mem.sliceTo(self.string_bytes[self.names[index]..], 0);
    }
};

fn requestNext(client: *std.zig.Client, md: *Metadata) !void {
    while (md.next_index < md.names.len) {
        const i = md.next_index;
        md.next_index += 1;
        if (md.expected_panic_msgs[i] != 0) continue;
        try client.serveRunTest(i);
        return;
    }
    md.next_index = std.math.maxInt(u32);
    try client.serveBodylessMessage(.exit);
}

fn runShard(
    gpa: Allocator,
    io: Io,
    base_env: *const process.Environ,
    bin_path: []const u8,
    k: u32,
    n: u32,
    out: *ShardResult,
) void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const start_ts = Io.Clock.Timestamp.now(io, .awake);
    defer out.elapsed_ms = @intCast(@divTrunc(start_ts.untilNow(io).raw.nanoseconds, std.time.ns_per_ms));

    var env_map = base_env.createMap(arena) catch |err| {
        out.runner_err = @errorName(err);
        return;
    };
    var shard_buf: [32]u8 = undefined;
    env_map.put("MLX_SERVE_TEST_SHARD", formatShardVar(&shard_buf, k, n)) catch |err| {
        out.runner_err = @errorName(err);
        return;
    };

    var err_log: std.ArrayList(u8) = .empty;
    var md: ?Metadata = null;
    const argv = [_][]const u8{ bin_path, "--listen=-" };

    while (true) {
        var child = process.spawn(io, .{
            .argv = &argv,
            .environ_map = &env_map,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
        }) catch |err| {
            out.runner_err = @errorName(err);
            return;
        };

        var multi_buf: Io.File.MultiReader.Buffer(2) = undefined;
        var multi_reader: Io.File.MultiReader = undefined;
        multi_reader.init(gpa, io, multi_buf.toStreams(), &.{ child.stdout.?, child.stderr.? });
        var child_killed = false;
        defer if (!child_killed) {
            child.kill(io);
            multi_reader.deinit();
        };

        const stdout = multi_reader.reader(0);
        const stderr = multi_reader.reader(1);
        var stdin_writer = child.stdin.?.writerStreaming(io, &.{});
        var client: std.zig.Client = .{ .in = stdout, .out = &stdin_writer.interface };

        if (md) |*m| {
            requestNext(&client, m) catch |err| {
                out.runner_err = @errorName(err);
                return;
            };
        } else {
            client.serveBodylessMessage(.query_test_metadata) catch |err| {
                out.runner_err = @errorName(err);
                return;
            };
        }

        var active_index: ?u32 = null;
        var eof = false;
        while (true) {
            const header = client.receiveMessageWithMultiReader(&multi_reader, .none) catch |err| switch (err) {
                error.EndOfStream => {
                    eof = true;
                    break;
                },
                else => {
                    out.runner_err = @errorName(err);
                    return;
                },
            };
            const body = client.in.take(header.bytes_len) catch unreachable;
            var body_r: Io.Reader = .fixed(body);
            switch (header.tag) {
                else => {},
                .test_metadata => {
                    const tm_hdr = body_r.takeStruct(std.zig.Server.Message.TestMetadata, .little) catch unreachable;
                    out.total = tm_hdr.tests_len;
                    const names = arena.alloc(u32, tm_hdr.tests_len) catch |err| {
                        out.runner_err = @errorName(err);
                        return;
                    };
                    for (names) |*dest| dest.* = body_r.takeInt(u32, .little) catch unreachable;
                    const expected_panic_msgs = arena.alloc(u32, tm_hdr.tests_len) catch |err| {
                        out.runner_err = @errorName(err);
                        return;
                    };
                    for (expected_panic_msgs) |*dest| dest.* = body_r.takeInt(u32, .little) catch unreachable;
                    const string_bytes = arena.dupe(u8, body_r.take(tm_hdr.string_bytes_len) catch unreachable) catch |err| {
                        out.runner_err = @errorName(err);
                        return;
                    };
                    md = .{ .names = names, .expected_panic_msgs = expected_panic_msgs, .string_bytes = string_bytes };
                    active_index = null;
                    requestNext(&client, &md.?) catch |err| {
                        out.runner_err = @errorName(err);
                        return;
                    };
                },
                .test_started => {
                    active_index = md.?.next_index - 1;
                },
                .test_results => {
                    const tr = body_r.takeStruct(std.zig.Server.Message.TestResults, .little) catch unreachable;
                    switch (tr.flags.status) {
                        .pass => {},
                        .skip => out.skip +|= 1,
                        .fail => out.fail +|= 1,
                    }
                    out.leak +|= tr.flags.leak_count;
                    out.log_err +|= tr.flags.log_err_count;
                    if (tr.flags.status == .fail or tr.flags.leak_count > 0 or tr.flags.log_err_count > 0) {
                        const name = md.?.testName(tr.index);
                        const err_text = std.mem.trim(u8, stderr.buffered(), "\n");
                        stderr.tossBuffered();
                        const why = if (tr.flags.status == .fail) "failed" else if (tr.flags.leak_count > 0) "leaked" else "logged errors";
                        err_log.print(gpa, "[shard {d}/{d}] '{s}' {s}:\n{s}\n", .{ k, n, name, why, err_text }) catch {};
                    } else {
                        stderr.tossBuffered();
                    }
                    active_index = null;
                    requestNext(&client, &md.?) catch |err| {
                        out.runner_err = @errorName(err);
                        return;
                    };
                },
            }
        }

        const stderr_owned = multi_reader.toOwnedSlice(1) catch "";
        defer gpa.free(stderr_owned);
        child.stdin.?.close(io);
        child.stdin = null;
        multi_reader.deinit();
        child_killed = true;
        const term = child.wait(io) catch |err| {
            out.runner_err = @errorName(err);
            break;
        };

        if (eof and active_index != null) {
            out.crash +|= 1;
            const name = md.?.testName(active_index.?);
            const trimmed = std.mem.trim(u8, stderr_owned, "\n");
            err_log.print(gpa, "[shard {d}/{d}] '{s}' crashed ({any}):\n{s}\n", .{ k, n, name, term, trimmed }) catch {};
            continue;
        }

        const done = md != null and md.?.next_index == std.math.maxInt(u32);
        const exited_ok = switch (term) {
            .exited => |c| c == 0,
            else => false,
        };
        if (!done or !exited_ok) {
            const trimmed = std.mem.trim(u8, stderr_owned, "\n");
            err_log.print(gpa, "[shard {d}/{d}] test process exited unexpectedly ({any}):\n{s}\n", .{ k, n, term, trimmed }) catch {};
            out.runner_err = "unexpected test runner exit";
        }
        break;
    }

    out.errors = err_log.toOwnedSlice(gpa) catch "";
}

pub fn main(init: process.Init) !void {
    const gpa = std.heap.page_allocator;
    const args = try init.minimal.args.toSlice(gpa);
    if (args.len != 3) {
        std.debug.print("usage: shard_run <shards> <test-binary>\n", .{});
        process.exit(2);
    }
    const shards = try std.fmt.parseUnsigned(u32, args[1], 10);
    if (shards == 0) process.exit(2);
    const bin_path = args[2];

    const results = try gpa.alloc(ShardResult, shards);
    @memset(results, .{});
    const threads = try gpa.alloc(std.Thread, shards);

    for (0..shards) |i| {
        threads[i] = try std.Thread.spawn(.{}, runShard, .{
            gpa,
            init.io,
            &init.minimal.environ,
            bin_path,
            @as(u32, @intCast(i)),
            shards,
            &results[i],
        });
    }
    for (threads) |t| t.join();

    var any_fail = false;
    var total: u32 = 0;
    var skip: u32 = 0;
    for (results, 0..) |r, i| {
        total +|= r.total;
        skip +|= r.skip;
        if (!r.ok()) {
            any_fail = true;
            if (r.errors.len > 0) std.debug.print("{s}", .{r.errors});
            if (r.runner_err) |e| std.debug.print("[shard {d}/{d}] runner error: {s}\n", .{ i, shards, e });
        }
    }
    if (any_fail) process.exit(1);

    var stdout_buf: [256]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(init.io, &stdout_buf);
    w.interface.print("{d}/{d} tests passed ({d} skipped) across {d} parallel shards\n", .{
        total -| skip,
        total,
        skip,
        shards,
    }) catch {};
    w.interface.flush() catch {};
}

test "formatShardVar formats k/n" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("0/4", formatShardVar(&buf, 0, 4));
    try std.testing.expectEqualStrings("2/3", formatShardVar(&buf, 2, 3));
}
