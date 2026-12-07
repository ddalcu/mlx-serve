//! Null-object `host_mlx.Api` for test roots that do not link the MLX engine (`tests_media.zig`).
//! Only the read-only metadata hooks needed to render `/v1/models` rows are live; every other call panics.

const std = @import("std");
const mlx = @import("../mlx/ffi.zig");
const abi_engine = @import("../abi/engine.zig");
const host_mlx = @import("../host/engines/mlx.zig");
const params = @import("../host/gpu_thread/params.zig");
const requests = @import("../host/gpu_thread/requests.zig");
const Scheduler = @import("../host/gpu_thread/scheduler.zig").Scheduler;
const LoadedModel = @import("../host/registry/registry.zig").LoadedModel;
const ModelConfig = @import("../sdk/config/model.zig").ModelConfig;

fn unreached() noreturn {
    @panic("mlx_serve_mlx_api is not linked in this test root");
}

/// Media flip goldens compare `/v1/models` `context_length` against the stub config's 4096 cap.
fn stubContext(model: *const anyopaque) callconv(.c) u32 {
    const cfg: *const ModelConfig = @ptrCast(@alignCast(model));
    if (cfg.served) |r| return r.tokens;
    return cfg.contextCap();
}

const admission: abi_engine.Admission = .{
    .context = stubContext,
    .pin_context = struct {
        fn call(_: *anyopaque, _: bool) callconv(.c) u32 {
            unreached();
        }
    }.call,
    .max_safe_context = struct {
        fn call(_: *const anyopaque) callconv(.c) u32 {
            unreached();
        }
    }.call,
    .cache_budget = struct {
        fn call() callconv(.c) u64 {
            unreached();
        }
    }.call,
    .admit = struct {
        fn call(_: *const anyopaque, _: abi_engine.Str, _: abi_engine.Span(u32), _: u32, _: u8, _: bool, _: u64, _: *abi_engine.Bill) callconv(.c) bool {
            unreached();
        }
    }.call,
};

fn stubFacts(_: *const LoadedModel, out: *host_mlx.Facts) void {
    out.* = .{};
}

fn stubFalseModel(_: *const LoadedModel) bool {
    return false;
}

fn stubTrueConfig(_: *const ModelConfig) bool {
    return true;
}

fn stubPairFields(gpa: std.mem.Allocator) ?[]u8 {
    return gpa.dupe(u8, "") catch null;
}

pub const api: host_mlx.Api = .{
    .admission = &admission,
    .start = struct {
        fn call(_: std.mem.Allocator, _: std.Io, _: *const params.LoadParams, _: u32, _: *?*Scheduler) host_mlx.Err {
            unreached();
        }
    }.call,
    .stop = struct {
        fn call(_: *Scheduler) void {
            unreached();
        }
    }.call,
    .cancel_all = struct {
        fn call(_: *Scheduler) void {
            unreached();
        }
    }.call,
    .has_company = struct {
        fn call(_: *Scheduler) bool {
            unreached();
        }
    }.call,
    .submit = struct {
        fn call(_: *Scheduler, _: *const params.SubmitParams, _: *?*host_mlx.Slot) host_mlx.Err {
            unreached();
        }
    }.call,
    .export_cache = struct {
        fn call(_: *Scheduler, _: *requests.CacheExportRequest) host_mlx.Err {
            unreached();
        }
    }.call,
    .import_cache = struct {
        fn call(_: *Scheduler, _: *requests.CacheImportRequest) host_mlx.Err {
            unreached();
        }
    }.call,
    .cluster_active = struct {
        fn call() bool {
            return false;
        }
    }.call,
    .complete = struct {
        fn call(_: *Scheduler, _: *host_mlx.Slot) void {
            unreached();
        }
    }.call,
    .cancel = struct {
        fn call(_: *host_mlx.Slot) void {
            unreached();
        }
    }.call,
    .ensure_loaded = struct {
        fn call(_: *Scheduler, _: []const u8, _: *?*LoadedModel) host_mlx.Err {
            unreached();
        }
    }.call,
    .release = struct {
        fn call(_: *Scheduler, _: *LoadedModel) void {
            unreached();
        }
    }.call,
    .release_status = struct {
        fn call(_: *Scheduler, _: *LoadedModel) void {
            unreached();
        }
    }.call,
    .load_error_name = struct {
        fn call(_: *Scheduler, _: std.mem.Allocator, _: []const u8) ?[]u8 {
            unreached();
        }
    }.call,
    .unload = struct {
        fn call(_: *Scheduler, _: []const u8, _: ?i64) host_mlx.Err {
            unreached();
        }
    }.call,
    .free_model_state = struct {
        fn call(_: *LoadedModel) void {
            unreached();
        }
    }.call,
    .unload_resident = struct {
        fn call(_: *LoadedModel) void {
            unreached();
        }
    }.call,
    .holds_pair = struct {
        fn call(_: []const u8) bool {
            unreached();
        }
    }.call,
    .hot_cache_bytes = struct {
        fn call(_: *const LoadedModel) u64 {
            unreached();
        }
    }.call,
    .run_generation = struct {
        fn call(_: *Scheduler, _: *requests.GenRequest) host_mlx.Err {
            unreached();
        }
    }.call,
    .compute_embeddings = struct {
        fn call(_: *Scheduler, _: *requests.EmbedRequest, _: *[][]f32) host_mlx.Err {
            unreached();
        }
    }.call,
    .encode_vision = struct {
        fn call(_: *Scheduler, _: *requests.VisionEncodeRequest, _: *mlx.mlx_array) host_mlx.Err {
            unreached();
        }
    }.call,
    .timestamp_classes = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const u32, _: mlx.mlx_array, _: u32, _: *[]u32) host_mlx.Err {
            unreached();
        }
    }.call,
    .plugin_word_times = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const f32, _: []const []const u8, _: []const f32, _: u32, _: *[]u32) host_mlx.Err {
            unreached();
        }
    }.call,
    .plugin_diarize = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const f32, _: *u32, _: *[]f32) host_mlx.Err {
            unreached();
        }
    }.call,
    .batches_decode = stubTrueConfig,
    .facts = stubFacts,
    .draft_stages = stubFalseModel,
    .supports_video = stubFalseModel,
    .pair_fields = stubPairFields,
    .settings = struct {
        fn call(_: *host_mlx.Settings) void {
            unreached();
        }
    }.call,
    .model_props = struct {
        fn call(_: *const LoadedModel, _: *host_mlx.ModelProps) void {
            unreached();
        }
    }.call,
    .model_props_json = struct {
        fn call(_: *const LoadedModel, _: std.mem.Allocator) ?[]u8 {
            unreached();
        }
    }.call,
    .cluster_json = struct {
        fn call(_: std.mem.Allocator) ?[]u8 {
            unreached();
        }
    }.call,
    .plugin_stub = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const u8, _: []const u8) ?host_mlx.PluginStub {
            unreached();
        }
    }.call,
    .gauges = struct {
        fn call(_: *host_mlx.Gauges) void {
            unreached();
        }
    }.call,
    .cluster_worker = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const []const u8) host_mlx.Err {
            unreached();
        }
    }.call,
    .cluster_probe = struct {
        fn call(_: std.Io, _: []const []const u8) host_mlx.Err {
            unreached();
        }
    }.call,
    .cluster_connect = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const u8, _: []const u8, _: u8, _: []const u8, _: ?u32, _: u32, _: ?u32) host_mlx.Err {
            unreached();
        }
    }.call,
    .run_offline = struct {
        fn call(_: *const host_mlx.Offline) host_mlx.Err {
            unreached();
        }
    }.call,
    .configure = struct {
        fn call(_: *const host_mlx.Flags) void {
            unreached();
        }
    }.call,
    .recall_rows = struct {
        fn call(_: std.mem.Allocator, _: *?[]host_mlx.RecallStats, _: *bool) host_mlx.Err {
            unreached();
        }
    }.call,
    .recall_empty = struct {
        fn call(_: std.mem.Allocator, _: *?[]host_mlx.RecallEmptyRow, _: *bool) host_mlx.Err {
            unreached();
        }
    }.call,
    .recall_exempts = struct {
        fn call(_: *const @import("../sdk/tokenizer/tokenizer.zig").Tokenizer, _: []const u32, _: bool) bool {
            unreached();
        }
    }.call,
    .recall_lane = struct {
        fn call(_: bool) bool {
            unreached();
        }
    }.call,
    .install_admission_hooks = struct {
        fn call(_: bool) void {
            unreached();
        }
    }.call,
    .set_gen_yield = struct {
        fn call(_: bool) void {
            unreached();
        }
    }.call,
    .slide_learn_offline = struct {
        fn call(_: *const host_mlx.SlideLearnReq, _: *host_mlx.SlideLearnOut) host_mlx.Err {
            unreached();
        }
    }.call,
    .slide_learn_loaded = struct {
        fn call(_: *LoadedModel, _: *const host_mlx.SlideLearnReq, _: *host_mlx.SlideLearnOut) host_mlx.Err {
            unreached();
        }
    }.call,
    .slide_delete_fact = struct {
        fn call(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8, _: u32, _: *bool) host_mlx.Err {
            unreached();
        }
    }.call,
};

pub fn ptr() *const anyopaque {
    return &api;
}
