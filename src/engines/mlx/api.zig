//! The MLX engine's side of `host/engines/mlx.zig`: the table of calls the host makes, exported as
//! `mlx_serve_mlx_api`. Every call that can fail returns its error's name (null = success).

const std = @import("std");
const local = @import("../../sdk/util/io_util.zig").local;
const mlx = @import("../../mlx/ffi.zig");
const abi_plugin = @import("../../abi/plugin.zig");
const host = @import("../../host/engines/mlx.zig");
const params = @import("../../host/gpu_thread/params.zig");
const requests = @import("../../host/gpu_thread/requests.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const LoadedModel = @import("../../host/registry/registry.zig").LoadedModel;
const scheduler = @import("scheduler.zig");
const verdict = @import("batching/verdict.zig");
const model_state = @import("runtime/model_state.zig");
const distributed = @import("cluster/distributed.zig");
const request_policy = @import("request_policy.zig");
const configure_mod = @import("configure.zig");
const recall_mod = @import("spec/recall.zig");
const peer_transfer = @import("cache/peer_transfer.zig");
const Scheduler = scheduler.Scheduler;
const Slot = scheduler.Slot;

pub const table: host.Api = .{
    .admission = &@import("engine_admission.zig").table,
    .start = start,
    .stop = scheduler.deinit,
    .cancel_all = scheduler.cancelAllInFlight,
    .has_company = scheduler.hasCompany,
    .submit = submit,
    .complete = complete,
    .cancel = cancel,
    .ensure_loaded = ensureLoaded,
    .release = scheduler.release,
    .release_status = scheduler.releaseStatus,
    .load_error_name = scheduler.loadErrorName,
    .unload = unload,
    .unload_if_idle = unloadIfIdle,
    .free_model_state = model_state.freeMlx,
    .unload_resident = model_state.unloadResident,
    .holds_pair = distributed.holds,
    .hot_cache_bytes = hotCacheBytes,
    .run_generation = runGeneration,
    .decision_score = decisionScore,
    .compute_embeddings = computeEmbeddings,
    .encode_vision = encodeVision,
    .export_cache = exportCache,
    .import_cache = importCache,
    .timestamp_classes = timestampClasses,
    .plugin_word_times = pluginWordTimes,
    .plugin_diarize = pluginDiarize,
    .batches_decode = verdict.configBatchesDecode,
    .facts = facts,
    .draft_stages = request_policy.dsv4DraftStages,
    .supports_video = supportsVideo,
    .pair_fields = pairFields,
    .settings = configure_mod.settings,
    .model_props = configure_mod.modelProps,
    .model_props_json = configure_mod.modelPropsJson,
    .cluster_json = configure_mod.clusterJson,
    .cluster_active = distributed.isActive,
    .plugin_stub = pluginStub,
    .gauges = configure_mod.gauges,
    .run_offline = @import("offline.zig").run,
    .cluster_worker = clusterWorker,
    .cluster_probe = clusterProbe,
    .cluster_connect = clusterConnect,
    .configure = configure_mod.apply,
    .recall_rows = recall_mod.recallRowsAbi,
    .recall_empty = recall_mod.recallEmptyAbi,
    .recall_exempts = recall_mod.recallExemptsAbi,
    .recall_lane = recall_mod.recallLaneAbi,
    .install_admission_hooks = @import("admission/admit.zig").installSchedulerHooks,
    .set_gen_yield = setGenYield,
};

fn addr() callconv(.c) *const anyopaque {
    return &table;
}

comptime {
    @export(&addr, .{ .name = "mlx_serve_mlx_api" });
}

fn pluginStub(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8) ?@import("plugin/config.zig").Stub {
    return @import("plugin/config.zig").stubOf(local(io), a, model_dir, raw_json);
}

fn clusterWorker(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8) ?[]const u8 {
    @import("modules/call.zig").call("cluster_worker", .{ local(io), gpa, args }) catch |e| return @errorName(e);
    return null;
}

fn clusterProbe(io: std.Io, args: []const []const u8) ?[]const u8 {
    distributed.cmdProbe(local(io), args) catch |e| return @errorName(e);
    return null;
}

fn clusterConnect(io: std.Io, gpa: std.mem.Allocator, coordinator: []const u8, device: []const u8, mode: u8, model: []const u8, split: ?u32, size: u32, join_timeout_s: ?u32) ?[]const u8 {
    distributed.connect(local(io), gpa, .{ .rank = 0, .size = size, .coordinator = coordinator, .device = device }, @enumFromInt(mode), model, split, join_timeout_s) catch |e| return @errorName(e);
    return null;
}

fn setGenYield(on: bool) void {
    scheduler.gen_yield_enabled = on;
}

fn start(gpa: std.mem.Allocator, io: std.Io, p: *const params.LoadParams, max_concurrent: u32, out: *?*Scheduler) ?[]const u8 {
    out.* = scheduler.init(gpa, local(io), p.*, max_concurrent) catch |e| return @errorName(e);
    return null;
}

fn submit(sch: *Scheduler, p: *const params.SubmitParams, out: *?*Slot) ?[]const u8 {
    out.* = scheduler.submit(sch, p.*) catch |e| return @errorName(e);
    return null;
}

fn complete(sch: *Scheduler, slot: *Slot) void {
    scheduler.complete(sch, slot);
}

fn cancel(slot: *Slot) void {
    slot.cancel();
}

fn ensureLoaded(sch: *Scheduler, id: []const u8, out: *?*LoadedModel) ?[]const u8 {
    out.* = scheduler.ensureLoaded(sch, id) catch |e| return @errorName(e);
    return null;
}

fn unload(sch: *Scheduler, id: []const u8, window_ms: ?i64) ?[]const u8 {
    scheduler.unloadModelIfIdle(sch, id, window_ms) catch |e| return @errorName(e);
    return null;
}

fn unloadIfIdle(sch: *Scheduler, id: []const u8) ?[]const u8 {
    scheduler.unloadModelOnlyIfIdle(sch, id) catch |e| return @errorName(e);
    return null;
}

fn hotCacheBytes(lm: *const LoadedModel) u64 {
    return if (lm.prefix_cache) |hc| hc.residentBytes() else 0;
}

fn runGeneration(sch: *Scheduler, req: *requests.GenRequest) ?[]const u8 {
    scheduler.runGeneration(sch, req) catch |e| return @errorName(e);
    return null;
}

/// The trunk a decision pass runs on: one whose forward this Mac serves alone (a Thunderbolt pair runs it apart).
fn decisionTrunk(lm: *const LoadedModel) ?*@import("../../plugins/qwen4_exp/trunk.zig").Trunk {
    const t = (lm.transformer orelse return null).qwen4Trunk() orelse return null;
    return if (t.dist_peer == null and t.dist_tp == null) t else null;
}

fn decisionScore(lm: *LoadedModel, prefix: []const u32, suffixes: []const []const u32, cand_ids: []const u32, out: []f32, vision: ?*const host.DecisionVision, cached: *u64) ?[]const u8 {
    const t = decisionTrunk(lm) orelse return "Unsupported";
    var emb: mlx.mlx_array = .{ .ctx = null };
    defer if (emb.ctx != null) {
        _ = mlx.mlx_array_free(emb);
    };
    var pos: ?[]const i32 = null;
    var delta: i32 = 0;
    var hash: u64 = 0;
    if (vision) |v| {
        // The prefix's images are encoded here, on the inference thread, right before its pass.
        emb = @import("media_encode.zig").encodeVisionItemsSync(lm.allocator, lm, v.items, v.item_keys) catch |e| return @errorName(e);
        pos = v.mrope_pos;
        delta = v.mrope_delta;
        hash = v.media_hash;
    }
    cached.* = @import("modules/call.zig").call("qwen4_decision_score", .{ t, prefix, suffixes, cand_ids, out, emb, pos, delta, hash }) catch |e| return @errorName(e);
    return null;
}

fn computeEmbeddings(sch: *Scheduler, req: *requests.EmbedRequest, out: *[][]f32) ?[]const u8 {
    out.* = scheduler.computeEmbeddings(sch, req) catch |e| return @errorName(e);
    return null;
}

fn encodeVision(sch: *Scheduler, req: *requests.VisionEncodeRequest, out: *mlx.mlx_array) ?[]const u8 {
    out.* = scheduler.encodeVision(sch, req) catch |e| return @errorName(e);
    return null;
}

fn exportCache(sch: *Scheduler, req: *requests.CacheExportRequest) ?[]const u8 {
    peer_transfer.exportCache(sch, req) catch |e| return @errorName(e);
    return null;
}

fn importCache(sch: *Scheduler, req: *requests.CacheImportRequest) ?[]const u8 {
    peer_transfer.importCache(sch, req) catch |e| return @errorName(e);
    return null;
}

fn timestampClasses(gpa: std.mem.Allocator, lm: *LoadedModel, ids: []const u32, rows: mlx.mlx_array, timestamp_token: u32, out: *[]u32) ?[]const u8 {
    const xfm = lm.transformer orelse return "NotLoaded";
    out.* = @import("../../plugins/qwen3_asr/forced_align.zig").timestampClasses(gpa, xfm, ids, rows, timestamp_token) catch |e| return @errorName(e);
    return null;
}

fn pluginHooks(lm: *LoadedModel) ?struct { hooks: *const abi_plugin.MediaHooks, model: *anyopaque } {
    const pm = (lm.vision_encoder orelse return null).plugin_media orelse return null;
    return .{ .hooks = pm.hooks, .model = pm.model };
}

fn pluginWordTimes(gpa: std.mem.Allocator, lm: *LoadedModel, pcm: []const f32, units: []const []const u8, activity: []const f32, speakers: u32, out: *[]u32) ?[]const u8 {
    const p = pluginHooks(lm) orelse return "NotLoaded";
    const run = p.hooks.word_times orelse return "Unsupported";
    const strs = gpa.alloc(abi_plugin.Str, units.len) catch return "OutOfMemory";
    defer gpa.free(strs);
    for (units, strs) |u, *s| s.* = abi_plugin.Str.of(u);
    var got: abi_plugin.Span(u32) = .{};
    const v = run(p.model, .of(pcm), .of(strs), .of(activity), speakers, &got);
    if (!v.isOk()) return v.why.slice();
    out.* = gpa.dupe(u32, got.slice()) catch return "OutOfMemory";
    return null;
}

fn pluginDiarize(gpa: std.mem.Allocator, lm: *LoadedModel, pcm: []const f32, speakers: *u32, out: *[]f32) ?[]const u8 {
    const p = pluginHooks(lm) orelse return "NotLoaded";
    const run = p.hooks.diarize orelse return "Unsupported";
    var got: abi_plugin.Span(f32) = .{};
    const v = run(p.model, .of(pcm), speakers, &got);
    if (!v.isOk()) return v.why.slice();
    out.* = gpa.dupe(f32, got.slice()) catch return "OutOfMemory";
    return null;
}

fn pairFields(gpa: std.mem.Allocator) ?[]u8 {
    return distributed.pairFields(gpa) catch null;
}

fn supportsVideo(lm: *const LoadedModel) bool {
    const ve = lm.vision_encoder orelse return false;
    if (ve.plugin_media) |p| return p.parsed.caps.video;
    if (ve.radio) |radio| return radio.video_w.ctx != null;
    const c = lm.config orelse return false;
    return ve.supportsImages() and c.video_token_id != 0;
}

fn facts(lm: *const LoadedModel, out: *host.Facts) void {
    const trunk = if (lm.transformer) |xfm| xfm.qwen4Trunk() else null;
    out.* = .{
        .qwen4_w8a8 = if (trunk) |t| t.w8a8.mode else null,
        .has_mtp = lm.mtp != null,
        .has_transformer = lm.transformer != null,
        .decisions = decisionTrunk(lm) != null,
        .module_owned = if (lm.transformer) |t| t.ownsModuleDecodeState() else false,
        .images = if (lm.vision_encoder) |ve| ve.supportsImages() else false,
        .audio = if (lm.vision_encoder) |ve| ve.supportsAudio() else false,
        // Transcription: Qwen3-ASR's tower, or a speech model's own (its card's ASR recipe, `handleTranscriptions`).
        .hears = if (lm.vision_encoder) |ve| ve.qwen_audio != null or (ve.supportsAudio() and (lm.config.?.speech() != null or lm.config.?.isNemoSpeech())) else false,
        .video = supportsVideo(lm),
        .batches_decode = if (lm.config) |c| verdict.configBatchesDecode(c) else false,
        .hot_cache_bytes = hotCacheBytes(lm),
        .suppress_cjk = if (lm.transformer) |t| t.suppress_mask_cjk != null and !t.ownsModuleDecodeState() else false,
    };
}

// ── tests ──

const testing = std.testing;

test "RADIO video availability follows loaded embedder weights" {
    var radio: @import("../../plugins/nemotron_h/radio_vision.zig").RadioVision = undefined;
    radio.video_w = .{ .ctx = null };
    var encoder: @import("vision_encoder.zig").VisionEncoder = undefined;
    encoder.radio = radio;
    encoder.qwen_audio = null;
    encoder.plugin_media = null;
    var entry: LoadedModel = undefined;
    entry.vision_encoder = &encoder;
    var config = ModelConfig{ .radio_vision = true };
    entry.config = &config;
    try testing.expect(encoder.supportsImages());
    try testing.expect(!supportsVideo(&entry));
    encoder.radio.?.video_w.ctx = @ptrCast(&radio);
    try testing.expect(supportsVideo(&entry));
    encoder.radio = null;
    config.radio_vision = false;
    config.video_token_id = 7;
    try testing.expect(supportsVideo(&entry));
    config.video_token_id = 0;
    try testing.expect(!supportsVideo(&entry));
    entry.vision_encoder = null;
    try testing.expect(!supportsVideo(&entry));
}
