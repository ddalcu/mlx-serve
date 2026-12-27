//! GenJob runners; handleGen

const std = @import("std");
const builtin = @import("builtin");
const log = @import("../../sdk/util/log.zig");
const scheduler_mod = @import("../gpu_thread/requests.zig");
const model_registry_mod = @import("../registry/registry.zig");
const media_mod = @import("gen.zig");
const sse_mod = @import("sse.zig");
const plugin_http = @import("plugin/http.zig");
const PluginEngine = @import("plugin/engine.zig").Engine;
const http_server = @import("../http/server.zig");

const Conn = @import("../http/conn.zig").Conn;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const sendWrongModel = @import("../http/errors.zig").sendWrongModel;

/// Media-generation job payload. Carries the connection + body + resolved
/// model into the inference thread, where `genJobRun` runs the actual
/// generation (mlx + SSE writes) on the GPU-stream-owning thread.
const GenJob = struct {
    allocator: std.mem.Allocator,
    conn: *Conn,
    body: []const u8,
    lm: *model_registry_mod.LoadedModel,
    route: media_mod.GenRoute,
    live: ?plugin_http.Live = null,
};

/// Inference-thread entry point for a gen job. Dispatches on the engine slot
/// and writes the full HTTP/SSE response to the (parked) connection; what the
/// client does not take at once the connection thread sends (`Conn.holdWrites`).
fn genJobRun(ctx: *anyopaque) void {
    const job: *GenJob = @ptrCast(@alignCast(ctx));
    if (job.route == .decisions) return genJobRunMany(&.{ctx});
    const p = job.lm.media_plugin orelse return;
    job.conn.holdWrites(true);
    defer job.conn.holdWrites(false);
    plugin_http.advance(job.allocator, job.conn, job.body, p, job.route, job.lm.id, if (job.live) |*l| l else null) catch |err| {
        if (err == error.OutOfMemory) {
            if (job.conn.sse_headers_sent) {
                sse_mod.sendTypedError(job.conn, "out_of_memory", "out of memory");
            } else {
                media_mod.sendTypedError(job.conn, 503, "out_of_memory", "out of memory") catch {};
            }
        }
        log.warn("[gen] {s} job failed: {s}\n", .{ @tagName(job.route), @errorName(err) });
    };
}

/// Inference-thread entry point for mergeable jobs queued back to back for one
/// model (`GenRequest.merge`): they are answered in one pass.
fn genJobRunMany(ctxs: []const *anyopaque) void {
    const first: *GenJob = @ptrCast(@alignCast(ctxs[0]));
    const p = first.lm.media_plugin orelse return;
    var queued: [scheduler_mod.MAX_MERGED_WEIGHT]plugin_http.Queued = undefined;
    for (ctxs, queued[0..ctxs.len]) |c, *q| {
        const job: *GenJob = @ptrCast(@alignCast(c));
        job.conn.holdWrites(true);
        q.* = .{ .allocator = job.allocator, .conn = job.conn, .body = job.body, .live = if (job.live) |*l| l else null };
    }
    defer for (queued[0..ctxs.len]) |q| q.conn.holdWrites(false);
    if (first.route == .speech) return plugin_http.handleSpeakers(p, first.lm.id, queued[0..ctxs.len]);
    plugin_http.handleMany(p, first.lm.id, queued[0..ctxs.len]);
}

/// Dispatch a media-generation request to the inference thread. `lm` is the
/// already-resolved + refcounted model (so it can't be evicted mid-gen). The
/// generation runs on the scheduler's inference thread (the sole mlx caller);
/// the body writes its own response. A wrong-modality target gets a clear 400.
pub fn handleGen(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *model_registry_mod.LoadedModel, route: media_mod.GenRoute) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    if (!PluginEngine.serves(lm.media_plugin, route.modality())) {
        try sendWrongModel(allocator, stream, "Target model does not support this modality. Load the matching image/audio/video/3D/decision model and target it by id.", 400);
        return;
    }
    var job = GenJob{ .allocator = allocator, .conn = stream, .body = body, .lm = lm, .route = route };
    var req = scheduler_mod.GenRequest{ .ctx = &job, .run = genJobRun, .model = lm, .decision = route == .decisions };
    if (lm.media_plugin) |p| {
        req.peak_bytes = p.requestPeak(body);
        if (route == .speech) {
            req.join_bytes = plugin_http.speechJoinBytes(allocator, body, p);
            if (req.join_bytes != 0 or plugin_http.canTick(allocator, body, p)) {
                job.live = .{};
                req.stream_slot = &job.live.?.state;
                if (req.join_bytes != 0) req.merge = .{ .run_many = genJobRunMany, .weight = 1 };
            }
        }
    }
    if (route == .decisions) if (lm.media_plugin) |p| {
        req.merge = .{ .run_many = genJobRunMany, .weight = plugin_http.questionCount(body), .window_us = p.batch_window_us };
    };
    scheduler.runGeneration(&req) catch |err| switch (err) {
        error.Shutdown => {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
            return;
        },
        else => return err,
    };
    // The job body wrote the full HTTP/SSE response on the inference thread.
}

/// An image engine over a stub table: one step, then `payload` as the PNG.
const StubMedia = struct {
    const testing = std.testing;
    const abi = @import("../../abi/media.zig");
    const mlx = @import("../../mlx/ffi.zig");

    var handle_byte: u8 = 0;
    var arm_oom: ?*testing.FailingAllocator = null;
    var payload: []const u8 = "PNGDATA";

    fn claims(_: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
        return .no;
    }
    fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
        out.* = .{};
    }
    fn billLoad(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
        return 1;
    }
    fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
        return 0;
    }
    fn load(_: *const abi.LoadCtx, _: *abi.Verdict) callconv(.c) ?*anyopaque {
        return &handle_byte;
    }
    fn unload(_: *anyopaque) callconv(.c) void {}
    fn step(_: *anyopaque, _: *const abi.Request, p: *const abi.Progress) callconv(.c) abi.Verdict {
        p.report(p.ctx, .of("denoise"), 0, 1);
        if (arm_oom) |fa| fa.fail_index = fa.alloc_index;
        return .ok;
    }
    fn encode(_: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
        out.* = .of(payload);
        return .ok;
    }

    const table = abi.MediaTable{
        .name = .of("stub"),
        .claims = claims,
        .required_file = .of("x"),
        .modality = .image,
        .caps = caps,
        .bill_load = billLoad,
        .bill_request = billRequest,
        .load = load,
        .unload = unload,
        .step = step,
        .encode = encode,
    };

    fn engine(tmp: std.testing.TmpDir) !*PluginEngine {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const path = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
        return PluginEngine.load(testing.io, testing.allocator, path, &table, mlx.mlx_default_cpu_stream_new());
    }

    /// Runs `body` through `genJobRun` as the inference thread does.
    fn run(conn: *Conn, job_alloc: std.mem.Allocator, body: []const u8, eng: *PluginEngine) !void {
        var lm = model_registry_mod.LoadedModel{
            .allocator = testing.allocator,
            .id = "img",
            .path = "",
            .bytes_on_disk = null,
            .arch_hint = "",
            .config = null,
            .weights = null,
            .transformer = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .media_plugin = eng,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .ready,
            .error_name = null,
        };
        var job = GenJob{ .allocator = job_alloc, .conn = conn, .body = body, .lm = &lm, .route = .image };
        genJobRun(&job);
    }
};

test "genJobRun: a client that is not reading does not hold the inference thread" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing = std.testing;
    const png = try testing.allocator.alloc(u8, 3 * 1024 * 1024);
    defer testing.allocator.free(png);
    @memset(png, 'a');
    StubMedia.payload = png;
    defer StubMedia.payload = "PNGDATA";
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const eng = try StubMedia.engine(tmp);
    defer eng.deinit();

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    var peer_open = true;
    defer if (peer_open) {
        _ = std.c.close(sv[1]);
    };
    var conn: Conn = undefined;
    conn.init(.{ .socket = .{ .handle = sv[0], .address = @import("plugin/test_conn.zig").loopback } }, testing.io);
    var conn_open = true;
    defer if (conn_open) conn.close();

    var done = std.atomic.Value(bool).init(false);
    const job = try std.Thread.spawn(.{}, struct {
        fn f(c: *Conn, e: *PluginEngine, d: *std.atomic.Value(bool)) void {
            StubMedia.run(c, testing.allocator, "{}", e) catch {};
            d.store(true, .release);
        }
    }.f, .{ &conn, eng, &done });
    var waited: u32 = 0;
    while (!done.load(.acquire) and waited < 5000) : (waited += 10) {
        std.Io.sleep(testing.io, .fromMilliseconds(10), .real) catch {};
    }
    const returned = done.load(.acquire);
    // Unblocks a stuck write, so a failure fails instead of hanging.
    if (!returned) {
        _ = std.c.close(sv[1]);
        peer_open = false;
    }
    job.join();
    try testing.expect(returned);

    // What the client did not read in time arrives when the connection thread closes.
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(testing.allocator);
    const drain = try std.Thread.spawn(.{}, struct {
        fn f(fd: std.posix.fd_t, out: *std.ArrayList(u8)) void {
            var buf: [1 << 16]u8 = undefined;
            while (true) {
                const n = std.c.recv(fd, &buf, buf.len, 0);
                if (n <= 0) return;
                out.appendSlice(testing.allocator, buf[0..@intCast(n)]) catch return;
            }
        }
    }.f, .{ sv[1], &got });
    conn.close();
    conn_open = false;
    drain.join();
    const body_at = std.mem.indexOf(u8, got.items, "\r\n\r\n").? + 4;
    const length = @import("../http/request.zig").findHeaderValue(got.items[0..body_at], "content-length").?;
    try testing.expectEqual(try std.fmt.parseInt(usize, length, 10), got.items.len - body_at);
    try testing.expect(std.mem.endsWith(u8, got.items, "\"}]}"));
}

test "genJobRun: stream OOM after SSE headers emits SSE error event, non-stream OOM emits HTTP 503" {
    const testing = std.testing;
    const test_conn = @import("plugin/test_conn.zig");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const eng = try StubMedia.engine(tmp);
    defer eng.deinit();

    // Streaming: Sink.begin sends SSE headers during step, then sendB64Result hits OOM.
    // Must emit an SSE error event and never append a second HTTP status line.
    var fail_stream = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    StubMedia.arm_oom = &fail_stream;
    defer StubMedia.arm_oom = null;
    const sse_resp = try test_conn.capture(testing.allocator, StubMedia.run, .{ fail_stream.allocator(), "{\"stream\":true}", eng });
    defer testing.allocator.free(sse_resp);
    try testing.expect(std.mem.startsWith(u8, sse_resp, "HTTP/1.1 200 OK\r\n"));
    try testing.expect(std.mem.indexOf(u8, sse_resp, "Content-Type: text/event-stream") != null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "HTTP/1.1 503") == null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "\"type\":\"error\",\"code\":\"out_of_memory\"") != null);

    // Non-streaming: no SSE headers were sent, so OOM answers HTTP 503 JSON.
    var fail_http = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    StubMedia.arm_oom = &fail_http;
    const http_resp = try test_conn.capture(testing.allocator, StubMedia.run, .{ fail_http.allocator(), "{}", eng });
    defer testing.allocator.free(http_resp);
    try testing.expect(std.mem.startsWith(u8, http_resp, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, http_resp, "\"type\":\"out_of_memory\"") != null);
}
