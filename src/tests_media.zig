//! Split unit-test root: pure-SDK media/3D/audio/image/video plugins, sdk/media and sdk/mesh.

// pub: Sushi's EXL3 module (src/sdk/quant/exl3/sushi) reaches these through its host root.
pub const mlx = @import("mlx/ffi.zig");
pub const io_util = @import("sdk/util/io_util.zig");
pub const log = @import("sdk/util/log.zig");
pub const env = @import("env.zig");
const std = @import("std");
const abi_engine = @import("abi/engine.zig");
const host_mlx = @import("host/engines/mlx.zig");
const params = @import("host/gpu_thread/params.zig");
const requests = @import("host/gpu_thread/requests.zig");
const Scheduler = @import("host/gpu_thread/scheduler.zig").Scheduler;
const http_server = @import("host/http/server.zig");
const LoadedModel = @import("host/registry/registry.zig").LoadedModel;
const served_context = @import("host/registry/served_context.zig");
const ModelConfig = @import("sdk/config/model.zig").ModelConfig;

comptime {
    _ = @import("plugins/registry_test_media.zig");
    @import("plugin_host_check.zig").reexports(@This());
}

fn stubUnreached() noreturn {
    @panic("mlx_serve_mlx_api is not linked in test-media");
}

fn stubContext(model: *const anyopaque) callconv(.c) u32 {
    const cfg: *const ModelConfig = @ptrCast(@alignCast(model));
    if (cfg.served) |r| return r.tokens;
    return served_context.decide(.{
        .model_max = cfg.contextCap(),
        .model_ctx = cfg.ctx_override,
        .launch_ctx = http_server.serverState().server_config.max_context_size,
        .memory_limit = 0,
    }).tokens;
}

const stub_admission: abi_engine.Admission = .{
    .context = stubContext,
    .pin_context = struct {
        fn call(_: *anyopaque, _: bool) callconv(.c) u32 {
            stubUnreached();
        }
    }.call,
    .max_safe_context = struct {
        fn call(_: *const anyopaque) callconv(.c) u32 {
            stubUnreached();
        }
    }.call,
    .cache_budget = struct {
        fn call() callconv(.c) u64 {
            stubUnreached();
        }
    }.call,
    .admit = struct {
        fn call(_: *const anyopaque, _: abi_engine.Str, _: abi_engine.Span(u32), _: u32, _: u8, _: bool, _: u64, _: *abi_engine.Bill) callconv(.c) bool {
            stubUnreached();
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

const stub_api: host_mlx.Api = .{
    .admission = &stub_admission,
    .start = struct {
        fn call(_: std.mem.Allocator, _: std.Io, _: *const params.LoadParams, _: u32, _: *?*Scheduler) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .stop = struct {
        fn call(_: *Scheduler) void {
            stubUnreached();
        }
    }.call,
    .cancel_all = struct {
        fn call(_: *Scheduler) void {
            stubUnreached();
        }
    }.call,
    .has_company = struct {
        fn call(_: *Scheduler) bool {
            stubUnreached();
        }
    }.call,
    .submit = struct {
        fn call(_: *Scheduler, _: *const params.SubmitParams, _: *?*host_mlx.Slot) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .complete = struct {
        fn call(_: *Scheduler, _: *host_mlx.Slot) void {
            stubUnreached();
        }
    }.call,
    .cancel = struct {
        fn call(_: *host_mlx.Slot) void {
            stubUnreached();
        }
    }.call,
    .ensure_loaded = struct {
        fn call(_: *Scheduler, _: []const u8, _: *?*LoadedModel) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .release = struct {
        fn call(_: *Scheduler, _: *LoadedModel) void {
            stubUnreached();
        }
    }.call,
    .release_status = struct {
        fn call(_: *Scheduler, _: *LoadedModel) void {
            stubUnreached();
        }
    }.call,
    .load_error_name = struct {
        fn call(_: *Scheduler, _: std.mem.Allocator, _: []const u8) ?[]u8 {
            stubUnreached();
        }
    }.call,
    .unload = struct {
        fn call(_: *Scheduler, _: []const u8, _: ?i64) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .free_model_state = struct {
        fn call(_: *LoadedModel) void {
            stubUnreached();
        }
    }.call,
    .unload_resident = struct {
        fn call(_: *LoadedModel) void {
            stubUnreached();
        }
    }.call,
    .holds_pair = struct {
        fn call(_: []const u8) bool {
            stubUnreached();
        }
    }.call,
    .hot_cache_bytes = struct {
        fn call(_: *const LoadedModel) u64 {
            stubUnreached();
        }
    }.call,
    .run_generation = struct {
        fn call(_: *Scheduler, _: *requests.GenRequest) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .compute_embeddings = struct {
        fn call(_: *Scheduler, _: *requests.EmbedRequest, _: *[][]f32) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .encode_vision = struct {
        fn call(_: *Scheduler, _: *requests.VisionEncodeRequest, _: *mlx.mlx_array) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .timestamp_classes = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const u32, _: mlx.mlx_array, _: u32, _: *[]u32) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .plugin_word_times = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const f32, _: []const []const u8, _: []const f32, _: u32, _: *[]u32) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .plugin_diarize = struct {
        fn call(_: std.mem.Allocator, _: *LoadedModel, _: []const f32, _: *u32, _: *[]f32) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .batches_decode = stubTrueConfig,
    .facts = stubFacts,
    .draft_stages = stubFalseModel,
    .supports_video = stubFalseModel,
    .pair_fields = stubPairFields,
    .settings = struct {
        fn call(_: *host_mlx.Settings) void {
            stubUnreached();
        }
    }.call,
    .model_props = struct {
        fn call(_: *const LoadedModel, _: *host_mlx.ModelProps) void {
            stubUnreached();
        }
    }.call,
    .model_props_json = struct {
        fn call(_: *const LoadedModel, _: std.mem.Allocator) ?[]u8 {
            stubUnreached();
        }
    }.call,
    .cluster_json = struct {
        fn call(_: std.mem.Allocator) ?[]u8 {
            stubUnreached();
        }
    }.call,
    .plugin_stub = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const u8, _: []const u8) ?host_mlx.PluginStub {
            stubUnreached();
        }
    }.call,
    .gauges = struct {
        fn call(_: *host_mlx.Gauges) void {
            stubUnreached();
        }
    }.call,
    .cluster_worker = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const []const u8) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .cluster_probe = struct {
        fn call(_: std.Io, _: []const []const u8) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .cluster_connect = struct {
        fn call(_: std.Io, _: std.mem.Allocator, _: []const u8, _: []const u8, _: u8, _: []const u8, _: ?u32, _: u32, _: ?u32) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .run_offline = struct {
        fn call(_: *const host_mlx.Offline) host_mlx.Err {
            stubUnreached();
        }
    }.call,
    .configure = struct {
        fn call(_: *const host_mlx.Flags) void {
            stubUnreached();
        }
    }.call,
    .install_admission_hooks = struct {
        fn call(_: bool) void {
            stubUnreached();
        }
    }.call,
    .set_gen_yield = struct {
        fn call(_: bool) void {
            stubUnreached();
        }
    }.call,
};

export fn mlx_serve_mlx_api() callconv(.c) *const anyopaque {
    return &stub_api;
}

/// The test process caps MLX's buffer pool as the server's `main` does; `build/test_runner.zig` calls it first.
export fn msv_test_process_init() void {
    // MLX v0.33 routes a large affine qmm to an int8 MMA path; the kernel contract's `replaced` baselines
    // are byte-equal to the fp NAX qmm, so pin MLX to the fp path for the whole test process.
    env.set(.MLX_ENABLE_INT8_QMM, "0");
    @import("mlx/state.zig").applyMlxCacheLimit();
}

test {
    _ = @import("plugins/stable_audio3/plugin.zig");
    _ = @import("host/media_jobs/plugin/flip_test.zig");
    _ = @import("host/media_jobs/plugin/flip_image_test.zig");
    _ = @import("plugins/nemotron_diarization/diarization.zig");
    _ = @import("plugins/kokoro/kokoro.zig");
    _ = @import("plugins/laya/laya.zig");
    _ = @import("plugins/kev/kev.zig");
    _ = @import("plugins/d1/d1.zig");
    _ = @import("plugins/kokoro/g2p.zig");
    _ = @import("sdk/media/wav.zig");
    _ = @import("sdk/media/bill.zig");
    _ = @import("sdk/media/video_out.zig");
    _ = @import("sdk/media/image_pixels.zig");
    _ = @import("sdk/media/config_fields.zig");
    _ = @import("sdk/media/pack_bytes.zig");
    _ = @import("sdk/media/lora_set.zig");
    _ = @import("sdk/media/istft.zig");
    _ = @import("sdk/media/number_words.zig");
    _ = @import("sdk/media/job.zig");
    _ = @import("sdk/media/image_request.zig");
    _ = @import("sdk/media/mesh_request.zig");
    _ = @import("sdk/media/pack_claims.zig");
    _ = @import("sdk/media/graph_call.zig");
    _ = @import("plugins/qwen3_tts/tts.zig");
    _ = @import("plugins/flux2/flux.zig");
    _ = @import("plugins/krea/krea.zig");
    _ = @import("plugins/mage_flow/mage_flow.zig");
    _ = @import("plugins/qwen_image/qwen_image.zig");
    _ = @import("plugins/qwen_image/edit.zig");
    _ = @import("plugins/moss_image/moss_image.zig");
    _ = @import("plugins/ltx/video.zig");
    _ = @import("plugins/ltx/diffvae.zig");
    _ = @import("plugins/ltx/diffvae_kernel.zig");
    _ = @import("plugins/ltx/diffvae_forward.zig");
    _ = @import("plugins/ltx/audio.zig");
    _ = @import("plugins/minimax_h3/h3.zig");
    _ = @import("plugins/minimax_h3/vsa.zig");
    _ = @import("plugins/minimax_h3/cluster.zig");
    _ = @import("plugins/minimax_h3/vision.zig");
    _ = @import("plugins/minimax_h3/vae.zig");
    _ = @import("plugins/minimax_h3/audio.zig");
    _ = @import("sdk/media/png.zig");
    _ = @import("sdk/media/jpeg.zig");
    _ = @import("sdk/media/preview.zig");
    _ = @import("sdk/mesh/marching_cubes.zig");
    _ = @import("sdk/mesh/glb.zig");
    _ = @import("plugins/hunyuan3d/hunyuan3d.zig");
    _ = @import("plugins/acestep/acestep.zig");
    _ = @import("plugins/music3/music3.zig");
    _ = @import("plugins/stable_audio3/stable_audio.zig");
    _ = @import("plugins/yue2/yue2.zig");
    _ = @import("sdk/bases/dit.zig");
    _ = @import("plugins/trellis2/sparse.zig");
    _ = @import("plugins/trellis2/trellis2.zig");
    _ = @import("sdk/vision/dinov3.zig");
    _ = @import("plugins/trellis2/mesh.zig");
    _ = @import("plugins/trellis2/remesh.zig");
    _ = @import("plugins/trellis2/pipeline.zig");
    _ = @import("plugins/pixal3d/naf.zig");
    _ = @import("plugins/pixal3d/pixal3d.zig");
    _ = @import("sdk/mesh/uvwrap.zig");
    _ = @import("sdk/mesh/mesh_simplify.zig");
    _ = @import("plugins/hunyuan3d/paint.zig");
    _ = @import("plugins/hunyuan3d/paint_unet.zig");
    _ = @import("sdk/mesh/rasterize.zig");
    _ = @import("sdk/mesh/texinpaint.zig");
    _ = @import("sdk/mesh/bake.zig");
}
