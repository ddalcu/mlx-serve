//! Split unit-test root: pure-SDK media/3D/audio/image/video/decision plugins, sdk/media, sdk/mesh and sdk/decision.

pub const mlx = @import("mlx/ffi.zig");
pub const io_util = @import("sdk/util/io_util.zig");
pub const log = @import("sdk/util/log.zig");
pub const http_routes = @import("host/http/router.zig");
pub const mlx_scheduler = @import("engines/mlx/scheduler.zig");
pub const env = @import("env.zig");
const stub_mlx_api = @import("testing/stub_mlx_api.zig");

comptime {
    _ = @import("plugins/registry_test_media.zig");
    @import("plugin_host_check.zig").reexports(@This());
}

export fn mlx_serve_mlx_api() callconv(.c) *const anyopaque {
    return stub_mlx_api.ptr();
}

/// The test process's setup (`test_process.zig`); `build/test_runner.zig` calls it first.
export fn msv_test_process_init() void {
    @import("test_process.zig").init();
}

test {
    _ = @import("plugins/gnm/crop.zig");
    _ = @import("plugins/gnm/rotation.zig");
    _ = @import("test_process.zig");
    _ = @import("plugins/stable_audio3/plugin.zig");
    _ = @import("host/media_jobs/plugin/flip_test.zig");
    _ = @import("host/media_jobs/plugin/flip_image_test.zig");
    _ = @import("plugins/nemotron_diarization/diarization.zig");
    _ = @import("plugins/kokoro/kokoro.zig");
    _ = @import("plugins/d1/d1.zig");
    _ = @import("sdk/decision/json.zig");
    _ = @import("sdk/decision/job.zig");
    _ = @import("sdk/decision/trunk.zig");
    _ = @import("plugins/kokoro/g2p.zig");
    _ = @import("sdk/media/wav.zig");
    _ = @import("sdk/media/bill.zig");
    _ = @import("sdk/media/pool.zig");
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
    _ = @import("sdk/media/preview_mlx.zig");
    _ = @import("sdk/mesh/marching_cubes.zig");
    _ = @import("sdk/mesh/glb.zig");
    _ = @import("plugins/hunyuan3d/hunyuan3d.zig");
    _ = @import("plugins/acestep/acestep.zig");
    _ = @import("plugins/acemusic/stages.zig");
    _ = @import("plugins/acemusic/output.zig");
    _ = @import("plugins/acemusic/decoder.zig");
    _ = @import("plugins/acemusic/dit.zig");
    _ = @import("plugins/acemusic/lm.zig");
    _ = @import("plugins/acemusic/qwen35.zig");
    _ = @import("plugins/music3/music3.zig");
    _ = @import("plugins/stable_audio3/stable_audio.zig");
    _ = @import("plugins/yue2/yue2.zig");
    _ = @import("sdk/bases/dit.zig");
    _ = @import("sdk/mesh/sparse.zig");
    _ = @import("sdk/mesh/ss_decoder.zig");
    _ = @import("plugins/trellis2/trellis2.zig");
    _ = @import("sdk/vision/dinov2.zig");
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
    _ = @import("plugins/stella_gnm_motion/frontend.zig");
    _ = @import("plugins/stella_gnm_motion/wavlm.zig");
    _ = @import("plugins/stella_gnm_motion/flow.zig");
    _ = @import("plugins/stella_gnm_motion/stream.zig");
    _ = @import("plugins/stella_gnm_motion/noise.zig");
    _ = @import("plugins/stella_gnm_motion/ane.zig");
}
