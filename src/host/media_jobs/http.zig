//! GenJob runners; handleGen

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const scheduler_mod = @import("../gpu_thread/requests.zig");
const model_registry_mod = @import("../registry/registry.zig");
const media_mod = @import("gen.zig");
const sse_mod = @import("sse.zig");
const plugin_http = @import("plugin/http.zig");
const PluginEngine = @import("plugin/engine.zig").Engine;
const http_server = @import("../http/server.zig");
const multipart = @import("../http/multipart.zig");
const mlx_engine = @import("../engines/mlx.zig");
const admission = @import("../api/admission.zig");
const decisions_api = @import("../api/decisions.zig");
const trunk_decisions = @import("trunk_decisions.zig");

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
};

/// Inference-thread entry point for a gen job. Dispatches on the engine slot
/// and writes the full HTTP/SSE response to the (parked) connection.
fn genJobRun(ctx: *anyopaque) void {
    const job: *GenJob = @ptrCast(@alignCast(ctx));
    if (job.route == .decisions) return genJobRunMany(&.{ctx});
    const p = job.lm.media_plugin orelse return;
    plugin_http.handle(job.allocator, job.conn, job.body, p, job.route, job.lm.id) catch |err| {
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

/// Inference-thread entry point for decision jobs queued back to back for one
/// model (`GenRequest.merge`): they are answered in one pass.
fn genJobRunMany(ctxs: []const *anyopaque) void {
    const first: *GenJob = @ptrCast(@alignCast(ctxs[0]));
    const p = first.lm.media_plugin orelse return;
    var queued: [scheduler_mod.MAX_MERGED_WEIGHT]plugin_http.Queued = undefined;
    for (ctxs, queued[0..ctxs.len]) |c, *q| {
        const job: *GenJob = @ptrCast(@alignCast(c));
        q.* = .{ .allocator = job.allocator, .conn = job.conn, .body = job.body };
    }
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
    if (lm.media_plugin) |p| req.peak_bytes = p.requestPeak(body);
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

/// `/v1/decisions`, `/v1/systemone` and `/predict`: a decision plugin answers on its own path; a chat model that
/// scores decisions on its own trunk (`mlx.Facts.decisions`) answers through `trunk_decisions`, merged with the
/// decision requests queued beside it; any other model gets the wrong-modality 400.
pub fn handleDecision(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *model_registry_mod.LoadedModel, route: decisions_api.Route) !void {
    const on_trunk = lm.transformer != null and mlx_engine.facts(lm).decisions;
    if (route == .decisions and (PluginEngine.serves(lm.media_plugin, media_mod.GenRoute.decisions.modality()) or !on_trunk)) return handleGen(allocator, stream, body, lm, .decisions);
    if (!on_trunk) {
        try sendWrongModel(allocator, stream, "Target model does not answer /predict. Load a decision model or a chat model that scores decisions on its own weights, and target it by id.", 400);
        return;
    }
    return trunkDecision(allocator, stream, body, lm, route, &.{});
}

/// `/v1/systemone/image`: a decision as `multipart/form-data`, its JSON body in the `request` part and its images as
/// `image` parts (`image[...]` too), in form order. The trunk decodes the parts as sent; a decision plugin reads them
/// as base64 in the body's `images`.
pub fn handleDecisionImage(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, content_type: []const u8, lm: *model_registry_mod.LoadedModel) !void {
    const bad_form = "the body must be multipart/form-data with a boundary";
    const boundary = multipart.boundaryFromContentType(content_type) orelse return refuseForm(allocator, stream, bad_form);
    var it = multipart.Iterator.init(body, boundary) catch return refuseForm(allocator, stream, bad_form);
    var images: [decisions_api.MAX_IMAGES][]const u8 = undefined;
    var n: usize = 0;
    var json: []const u8 = "";
    while (it.next()) |part| {
        if (std.mem.eql(u8, part.name, "request")) {
            json = part.data;
        } else if (std.mem.eql(u8, part.name, "image") or std.mem.startsWith(u8, part.name, "image[")) {
            if (part.data.len == 0) return refuseForm(allocator, stream, "an 'image' part is empty");
            if (n == images.len) return refuseForm(allocator, stream, std.fmt.comptimePrint("a request takes at most {d} images", .{decisions_api.MAX_IMAGES}));
            images[n] = part.data;
            n += 1;
        }
    }
    if (json.len == 0) return refuseForm(allocator, stream, "the 'request' part, the decision as JSON, is required");
    if (n == 0) return refuseForm(allocator, stream, "an 'image' part is required");
    const on_trunk = lm.transformer != null and mlx_engine.facts(lm).decisions;
    const plugin = PluginEngine.serves(lm.media_plugin, media_mod.GenRoute.decisions.modality());
    if (plugin or !on_trunk) {
        const merged = if (plugin) try withImages(allocator, json, images[0..n]) else null;
        defer if (merged) |m| allocator.free(m);
        return handleGen(allocator, stream, merged orelse json, lm, .decisions);
    }
    return trunkDecision(allocator, stream, json, lm, .decisions, images[0..n]);
}

fn refuseForm(allocator: std.mem.Allocator, stream: *Conn, msg: []const u8) !void {
    try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
}

/// `json` with `raw` appended to its `images` as base64, or null when it is not a JSON object (the plugin refuses it).
fn withImages(a: std.mem.Allocator, json: []const u8, raw: []const []const u8) !?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, a, json, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const arena = parsed.arena.allocator();
    const had = parsed.value.object.get("images");
    var list: std.json.Array = if (had != null and had.? == .array) had.?.array else .init(arena);
    const enc = std.base64.standard.Encoder;
    for (raw) |bytes| {
        const b64 = try arena.alloc(u8, enc.calcSize(bytes.len));
        try list.append(.{ .string = enc.encode(b64, bytes) });
    }
    try parsed.value.object.put(arena, "images", .{ .array = list });
    return try std.json.Stringify.valueAlloc(a, parsed.value, .{});
}

/// A decision on a chat model's own trunk, merged with the decision requests queued beside it; `raw_images` are a
/// form's image files.
fn trunkDecision(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *model_registry_mod.LoadedModel, route: decisions_api.Route, raw_images: []const []const u8) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    var job = (try trunk_decisions.prepare(allocator, stream, lm, body, route, raw_images, admission.getEffectiveContextLength(lm.config.?))) orelse return;
    defer job.deinit();
    var req = scheduler_mod.GenRequest{
        .ctx = &job,
        .run = trunk_decisions.run,
        .model = lm,
        .decision = true,
        .peak_bytes = job.peakBytes(),
        // A merged pass bills its first job's peak, so a job with images runs alone (it scores alone anyway).
        .merge = if (job.media_hash != 0) null else .{ .run_many = trunk_decisions.runMany, .weight = job.req.weight(), .window_us = trunk_decisions.batchWindowUs() },
    };
    scheduler.runGeneration(&req) catch |err| switch (err) {
        error.Shutdown => {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
            return;
        },
        else => return err,
    };
}

test "genJobRun: stream OOM after SSE headers emits SSE error event, non-stream OOM emits HTTP 503" {
    const testing = std.testing;
    const abi = @import("../../abi/media.zig");
    const mlx = @import("../../mlx/ffi.zig");
    const test_conn = @import("plugin/test_conn.zig");

    const Stub = struct {
        var handle_byte: u8 = 0;
        var arm_oom: ?*testing.FailingAllocator = null;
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
            out.* = .of("PNGDATA");
            return .ok;
        }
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

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const table = abi.MediaTable{
        .name = .of("stub"),
        .claims = Stub.claims,
        .required_file = .of("x"),
        .modality = .image,
        .caps = Stub.caps,
        .bill_load = Stub.billLoad,
        .bill_request = Stub.billRequest,
        .load = Stub.load,
        .unload = Stub.unload,
        .step = Stub.step,
        .encode = Stub.encode,
    };
    const eng = try PluginEngine.load(testing.io, testing.allocator, path, &table, mlx.mlx_default_cpu_stream_new());
    defer eng.deinit();

    // Streaming: Sink.begin sends SSE headers during step, then sendB64Result hits OOM.
    // Must emit an SSE error event and never append a second HTTP status line.
    var fail_stream = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    Stub.arm_oom = &fail_stream;
    defer Stub.arm_oom = null;
    const sse_resp = try test_conn.capture(testing.allocator, Stub.run, .{ fail_stream.allocator(), "{\"stream\":true}", eng });
    defer testing.allocator.free(sse_resp);
    try testing.expect(std.mem.startsWith(u8, sse_resp, "HTTP/1.1 200 OK\r\n"));
    try testing.expect(std.mem.indexOf(u8, sse_resp, "Content-Type: text/event-stream") != null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "HTTP/1.1 503") == null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "\"type\":\"error\",\"code\":\"out_of_memory\"") != null);

    // Non-streaming: no SSE headers were sent, so OOM answers HTTP 503 JSON.
    var fail_http = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    Stub.arm_oom = &fail_http;
    const http_resp = try test_conn.capture(testing.allocator, Stub.run, .{ fail_http.allocator(), "{}", eng });
    defer testing.allocator.free(http_resp);
    try testing.expect(std.mem.startsWith(u8, http_resp, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, http_resp, "\"type\":\"out_of_memory\"") != null);
}
