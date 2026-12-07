// Test root — imports all modules to run their embedded tests.
// Run with: zig build test

pub const mlx = @import("mlx/ffi.zig");
pub const io_util = @import("sdk/util/io_util.zig");
pub const log = @import("sdk/util/log.zig");
pub const env = @import("env.zig");
comptime {
    // Every plugin compiled in, exporting the tables `plugins/registry.zig` takes by name under `-Dunits`.
    _ = @import("plugins/registry_full.zig");
    // The plugins' host surface: plugin_host.zig's list, every name re-exported here.
    @import("plugin_host_check.zig").reexports(@This());
}

/// The test process's setup (`test_process.zig`); `build/test_runner.zig` calls it first.
export fn msv_test_process_init() void {
    @import("test_process.zig").init();
    // Every `Shared` cell, which the kit-built dylibs the tests load bind to.
    @import("shared_all.zig").keep();
}

test {
    _ = @import("engines/mlx/spec/recall.zig");
    _ = @import("test_process.zig");
    _ = @import("sdk/blocks/hc/hc_cuda_test.zig");
    _ = @import("plugins/stable_audio3/plugin.zig");
    _ = @import("host/media_jobs/plugin/served.zig");
    _ = @import("host/media_jobs/plugin/engine.zig");
    _ = @import("host/media_jobs/plugin/flip_test.zig");
    _ = @import("host/media_jobs/plugin/clef_flip_test.zig");
    _ = @import("host/media_jobs/plugin/flip_image_test.zig");
    _ = @import("plugins/gemma4/gelu_ple_test.zig");
    _ = @import("sdk/quant/gguf/claim_test.zig");
    _ = @import("sdk/vision/qwen_vision_test.zig");
    _ = @import("sdk/blocks/attention/batched_test.zig");
    _ = @import("sdk/blocks/attention/kv_quant_attn_test.zig");
    _ = @import("sdk/blocks/attention/sdpa_test.zig");
    _ = @import("sdk/blocks/gdn/decode_fused_test.zig");
    _ = @import("sdk/blocks/ssm/mamba2_decode.zig");
    _ = @import("sdk/blocks/hc/hc_decode2_test.zig");
    _ = @import("sdk/blocks/linear/qmatmul_test.zig");
    _ = @import("sdk/blocks/linear/qmv_rows_test.zig");
    _ = @import("sdk/blocks/linear/verify_projection_test.zig");
    _ = @import("sdk/blocks/linear/verify_qmm_test.zig");
    _ = @import("sdk/blocks/mlp/activations.zig");
    _ = @import("sdk/blocks/mlp/fused_activations_test.zig");
    _ = @import("sdk/blocks/moe/decode_test.zig");
    _ = @import("sdk/blocks/moe/verify_kernels_test.zig");
    _ = @import("sdk/blocks/moe/gqmv_fp4_test.zig");
    _ = @import("sdk/quant/block_test.zig");
    _ = @import("sdk/quant/fp4.zig");
    _ = @import("sdk/quant/hadamard/format_test.zig");
    _ = @import("sdk/vision/splice_test.zig");
    _ = @import("sdk/blocks/kda/gate_test.zig");
    _ = @import("sdk/blocks/attention/attn256_test.zig");
    _ = @import("plugins/spark2_5/proof_test.zig");
    _ = @import("plugins/spark2_5/bases_test.zig");
    _ = @import("plugins/laguna/proof_test.zig");
    _ = @import("plugins/embedding_gemma/proof_test.zig");
    _ = @import("plugins/gpt_oss/proof_test.zig");
    _ = @import("plugins/qwen3_next/proof_test.zig");
    _ = @import("plugins/gemma3/proof_test.zig");
    _ = @import("plugins/inkling2/proof_test.zig");
    _ = @import("plugins/inkling2/bill_test.zig");
    _ = @import("plugins/inkling2/served_test.zig");
    _ = @import("plugins/nemotron_h/proof_test.zig");
    _ = @import("plugins/nemotron_h/mtp_head_test.zig");
    _ = @import("plugins/gemma4/proof_test.zig");
    _ = @import("plugins/k2_horizon/proof_test.zig");
    _ = @import("plugins/embedding_gemma2/proof_test.zig");
    _ = @import("plugins/lfm2/proof_test.zig");
    _ = @import("plugins/lfm3/proof_test.zig");
    _ = @import("plugins/lfm3/served_test.zig");
    _ = @import("plugins/nemotron_transcribe/proof_test.zig");
    _ = @import("plugins/qwen3/proof_test.zig");
    _ = @import("plugins/prism_hadamard_qwen35/proof_test.zig");
    _ = @import("plugins/bert/proof_test.zig");
    _ = @import("plugins/deepseek_v4/proof_test.zig");
    _ = @import("plugins/deepseek_v4/served_test.zig");
    _ = @import("plugins/deepseek_v41/proof_test.zig");
    _ = @import("plugins/deepseek_v41/draft_test.zig");
    _ = @import("plugins/deepseek_v41/peer_fetch_test.zig");
    _ = @import("plugins/muse_glimmer/proof_test.zig");
    _ = @import("plugins/qwen3_asr/proof_test.zig");
    _ = @import("plugins/qwen3_5/proof_test.zig");
    _ = @import("plugins/qwen3_5/served_test.zig");
    _ = @import("plugins/qwen3_5/bidirectional_test.zig");
    _ = @import("plugins/qwen3_5/mtp_test.zig");
    _ = @import("plugins/qwen3_5/ane_test.zig");
    _ = @import("plugins/qwen3_5/streamed_test.zig");
    _ = @import("plugins/flint/proof_test.zig");
    _ = @import("plugins/llama/proof_test.zig");
    _ = @import("engines/mlx/kv/cache_ops.zig");
    _ = @import("engines/ds4/engine.zig");
    _ = @import("plugins/registry.zig");
    _ = @import("host/plugins/loader.zig");
    _ = @import("sdk/util/log.zig");
    _ = @import("host/plugin_host_impl.zig");
    _ = @import("host/plugin_ane.zig");
    _ = @import("sdk/util/os_mutex.zig");
    _ = @import("sdk/util/crt.zig");
    _ = @import("sdk/util/large_page_allocator.zig");
    _ = @import("sdk/util/rtfmt.zig");
    _ = @import("env.zig");
    _ = @import("sdk/util/win_io.zig");
    _ = @import("sdk/quant/gguf/claim.zig");
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/io.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/policy.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/routes.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/usage.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/tally.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stream.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/bank_pool.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stage.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stage_votes.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stage_trim.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/la_wide.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/io_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/event_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/policy_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stream_of_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/seed_free_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/stage_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/direct_parts_test.zig"); // its C side is built on macOS only
    if (comptime @import("builtin").os.tag == .macos) _ = @import("sdk/weights/streamed/expert/demand_first_test.zig"); // its C side is built on macOS only
    _ = @import("sdk/weights/streamed/mlx_pack_test.zig");
    _ = @import("plugins/deepseek_v41/streamed_test.zig");
    _ = @import("version.zig");
    _ = @import("mlx/ops.zig");
    _ = @import("mlx/kernels.zig");
    _ = @import("mlx/pool.zig");
    _ = @import("sdk/bases/bases.zig");
    _ = @import("engines/mlx/plugin/proof.zig");
    _ = @import("plugins/qwen3_5/load_join_test.zig");
    _ = @import("plugins/glm5_next/load_join_test.zig");
    _ = @import("engines/mlx/plugin/audit.zig");
    _ = @import("plugins/qwen3/plugin.zig");
    _ = @import("plugins/qwen3_5/plugin.zig");
    _ = @import("plugins/qwen3_next/plugin.zig");
    _ = @import("plugins/qwen3_asr/plugin.zig");
    _ = @import("sdk/testing/kernel_contract/registry.zig");
    _ = @import("host/chat/chat.zig");
    _ = @import("engines/llama/engine.zig");
    _ = @import("host/engines/served.zig");
    _ = @import("engines/mlx/runtime/offload.zig");
    _ = @import("host/engines/stream.zig");
    _ = @import("host/engines/refusal.zig");
    _ = @import("host/engines/mlx.zig");
    _ = @import("engines/mlx/api.zig");
    _ = @import("engines/mlx/configure.zig");
    _ = @import("engines/mlx/request_policy.zig");
    _ = @import("engines/mlx/runtime/model_state.zig");
    _ = @import("host/gpu_thread/scheduler.zig");
    _ = @import("host/gpu_thread/params.zig");
    _ = @import("host/gpu_thread/requests.zig");
    _ = @import("host/api/ablation.zig");
    _ = @import("host/api/request_options.zig");
    _ = @import("host/api/schema_check.zig");
    _ = @import("sdk/util/err_name.zig");
    _ = @import("sdk/util/startup_work.zig");
    _ = @import("sdk/request/request.zig");
    _ = @import("sdk/spec/dflash_contract.zig");
    _ = @import("host/engines/prompt.zig");
    _ = @import("engines/mlx/runtime/engine_load.zig");
    _ = @import("host/chat/format_corpus_test.zig");
    _ = @import("host/chat/jinja_conformance_test.zig");
    _ = @import("host/chat/tool_traffic_replay_test.zig");
    _ = @import("engines/mlx/spec/mtp_replay_test.zig");
    _ = @import("engines/mlx/spec/mtp_lookup.zig");
    _ = @import("host/http/server.zig");
    _ = @import("host/api/cache_rdma.zig");
    _ = @import("engines/mlx/admission/admit.zig");
    _ = @import("engines/mlx/admission/bills.zig");
    _ = @import("engines/mlx/admission/bills_test.zig");
    _ = @import("engines/mlx/admission/context.zig");
    _ = @import("engines/mlx/admission/pending.zig");
    _ = @import("engines/mlx/admission/glm5_bill.zig");
    _ = @import("engines/mlx/admission/hot_cache_plan.zig");
    _ = @import("engines/mlx/admission/prefill_chunk.zig");
    _ = @import("engines/mlx/admission/port.zig");
    _ = @import("engines/mlx/admission/policy_main.zig");
    _ = @import("engines/mlx/admission/policy_memv4.zig");
    _ = @import("engines/mlx/admission/port_test.zig");
    _ = @import("engines/mlx/admission/lifecycle.zig");
    _ = @import("engines/mlx/admission/engine_hooks.zig");
    _ = @import("engines/mlx/admission/accounts.zig");
    _ = @import("engines/mlx/admission/recorder_mlx.zig");
    _ = @import("engines/mlx/admission/ledger.zig");
    _ = @import("mlx/accounts_test.zig");
    _ = @import("sdk/kv/media_span.zig");
    _ = @import("host/api/generation_settings.zig");
    _ = @import("sdk/config/model.zig");
    _ = @import("engines/mlx/generate.zig");
    _ = @import("engines/mlx/transformer.zig");
    _ = @import("engines/mlx/vision_encoder.zig");
    _ = @import("sdk/vision/qwen_vision.zig");
    _ = @import("plugins/nemotron_h/radio_vision.zig");
    _ = @import("plugins/muse_glimmer/vision.zig");
    _ = @import("plugins/lfm2/vision.zig");
    _ = @import("plugins/glm5_next/vision.zig");
    _ = @import("plugins/deepseek_v41/vision.zig");
    _ = @import("plugins/qwen3_5/minicpm_vision.zig");
    _ = @import("plugins/qwen3_5/minicpm_canvas.zig");
    _ = @import("plugins/qwen3_asr/audio_tower.zig");
    _ = @import("plugins/qwen3_asr/forced_align.zig");
    _ = @import("plugins/nemotron_diarization/diarization.zig");
    _ = @import("host/api/audio/transcription.zig");
    _ = @import("host/api/speech.zig");
    _ = @import("sdk/vision/mrope.zig");
    _ = @import("engines/ane/engine.zig");
    _ = @import("sdk/quant/hadamard/rht.zig");
    _ = @import("sdk/blocks/qmm/qmv2.zig");
    _ = @import("sdk/blocks/qmm/qmv_cuda.zig");
    _ = @import("sdk/blocks/moe/moe_gather_ubench.zig");
    _ = @import("sdk/blocks/moe/moe_affine4.zig");
    _ = @import("sdk/blocks/hc/hc_decode2.zig");
    _ = @import("sdk/blocks/hc/hc_cuda.zig");
    _ = @import("sdk/blocks/hc/hc_prefill.zig");
    _ = @import("sdk/blocks/moe/moe_cuda.zig");
    _ = @import("sdk/blocks/moe/moe_prefill_cuda.zig");
    _ = @import("sdk/blocks/attention/sparse_block/block_test.zig");
    _ = @import("sdk/blocks/attention/sparse_block/contract.zig");
    _ = @import("sdk/blocks/attention/sparse_block/decode.zig");
    _ = @import("sdk/blocks/attention/sparse_block/decode_cuda.zig");
    _ = @import("sdk/blocks/attention/sparse_block/mask.zig");
    _ = @import("sdk/blocks/attention/sparse_block/params.zig");
    _ = @import("sdk/blocks/attention/sparse_block/reference.zig");
    _ = @import("sdk/blocks/attention/sparse_block/row_mask.zig");
    _ = @import("sdk/blocks/attention/sparse_block/score.zig");
    _ = @import("sdk/blocks/attention/sparse_block/select.zig");
    _ = @import("sdk/blocks/qmm/rowqmv.zig");
    _ = @import("sdk/blocks/qmm/simd_qmm.zig");
    _ = @import("sdk/blocks/qmm/lane_qmm.zig");
    _ = @import("sdk/blocks/attention/lane_attn.zig");
    _ = @import("sdk/blocks/norms/add_norm.zig");
    _ = @import("sdk/blocks/moe/moe_fp4.zig");
    _ = @import("sdk/quant/fp8_rows.zig");
    _ = @import("sdk/quant/outside_model.zig");
    _ = @import("sdk/quant/bank_fit_key.zig");
    _ = @import("engines/mlx/plugin/fit_key.zig");
    _ = @import("engines/mlx/load/glm_adapt.zig");
    _ = @import("sdk/quant/nvfp4/modelopt_pack.zig");
    _ = @import("sdk/quant/formats.zig");
    _ = @import("sdk/blocks/qmm/mxfp8_qmv.zig");
    _ = @import("sdk/blocks/attention/dec_attn.zig");
    _ = @import("sdk/blocks/conv/gated_conv_step.zig");
    _ = @import("sdk/blocks/attention/nax_attention.zig");
    _ = @import("plugins/glm5_next/glm5_next.zig");
    _ = @import("plugins/glm5_next/dsa_nax.zig");
    _ = @import("sdk/blocks/kda/recurrence.zig");
    _ = @import("sdk/blocks/gdn/decode.zig");
    _ = @import("sdk/blocks/attention/row_attn.zig");
    _ = @import("engines/mlx/sampling/keyed_sample.zig");
    _ = @import("sdk/blocks/qmm/qmv_nax2.zig");
    _ = @import("sdk/blocks/moe/gather_qmm_nax.zig");
    _ = @import("sdk/blocks/qmm/qmm_int8.zig");
    _ = @import("sdk/blocks/dit/w8a8.zig");
    _ = @import("sdk/blocks/dit/int8_attn.zig");
    _ = @import("plugins/prism_hadamard_qwen35/mtp_graft.zig");
    _ = @import("sdk/tokenizer/regex.zig");
    _ = @import("sdk/grammar/json_schema.zig");
    _ = @import("sdk/grammar/json_grammar.zig");
    _ = @import("sdk/grammar/token_mask.zig");
    _ = @import("host/api/responses/model.zig");
    _ = @import("host/http/ws.zig");
    _ = @import("sdk/spec/pld_index.zig");
    _ = @import("sdk/spec/rounds.zig");
    _ = @import("sdk/blocks/attention/kv_quant.zig");
    _ = @import("host/registry/model_settings.zig");
    _ = @import("host/registry/load_progress.zig");
    _ = @import("plugins/gemma4/assistant_drafter.zig");
    _ = @import("engines/mlx/spec/dflash/dflash.zig");
    _ = @import("engines/mlx/spec/dflash/lilicorr.zig");
    _ = @import("engines/mlx/spec/dflash/policy.zig");
    _ = @import("sdk/spec/mtp/mtp.zig");
    _ = @import("engines/mlx/spec/mtp_test.zig");
    _ = @import("engines/mlx/spec/round_cost.zig");
    _ = @import("engines/mlx/repro.zig");
    _ = @import("engines/mlx/spec/mtp_group_planner.zig");
    _ = @import("plugins/deepseek_v4/deepseek_v4.zig");
    _ = @import("plugins/deepseek_v4/model_config.zig");
    _ = @import("plugins/glm5_next/model_config.zig");
    _ = @import("plugins/glm5_next/proof_test.zig");
    _ = @import("plugins/glm5_next/served_test.zig");
    _ = @import("sdk/bases/kda_hybrid/cuts_test.zig");
    _ = @import("sdk/bases/kda_hybrid/host.zig");
    _ = @import("plugins/bailing_hybrid/bill_test.zig");
    _ = @import("engines/mlx/plugin/deepseek_test.zig");
    _ = @import("plugins/deepseek_v41/engram.zig");
    _ = @import("plugins/deepseek_v41/numerics.zig");
    _ = @import("sdk/weights/nocache_reader.zig");
    _ = @import("plugins/deepseek_v41/deepseek_v41.zig");
    _ = @import("plugins/qwen4_exp/qwen4_exp.zig");
    _ = @import("plugins/qwen4_exp/ple_gpu.zig");
    _ = @import("plugins/kokoro/kokoro.zig");
    _ = @import("plugins/d1/d1.zig");
    _ = @import("sdk/decision/json.zig");
    _ = @import("sdk/decision/job.zig");
    _ = @import("sdk/decision/trunk.zig");
    _ = @import("plugins/clef/clef.zig");
    _ = @import("plugins/clef/http_test.zig");
    _ = @import("plugins/kokoro/g2p.zig");
    _ = @import("sdk/tokenizer/tokenizer.zig");
    _ = @import("engines/mlx/cache/prefix_cache.zig");
    _ = @import("engines/mlx/cache/restore_dump.zig");
    _ = @import("engines/mlx/cache/peer_wire.zig");
    _ = @import("engines/mlx/cache/peer_transfer.zig");
    _ = @import("engines/mlx/cache/peer_kv.zig");
    _ = @import("engines/mlx/cache/pack_identity.zig");
    _ = @import("host/metrics/metrics.zig");
    _ = @import("sdk/util/system.zig");
    _ = @import("engines/mlx/runtime/sleep_inhibit.zig");
    _ = @import("engines/mlx/cache/ssd/disk_tier.zig");
    _ = @import("engines/mlx/cache/ssd/writer.zig");
    _ = @import("engines/mlx/cache/ssd/session_index.zig");
    _ = @import("engines/mlx/cache/boundary.zig");
    _ = @import("host/registry/discovery.zig");
    _ = @import("host/registry/stub_cache.zig");
    _ = @import("host/registry/served_context.zig");
    _ = @import("host/registry/served_stub.zig");
    _ = @import("host/registry/pack_dir.zig");
    _ = @import("sdk/quant/gguf/engine_pick.zig");
    _ = @import("host/registry/registry.zig");
    _ = @import("engines/mlx/scheduler.zig");
    if (@import("build_options").ds4_engine) {
        _ = @import("engines/ds4/ffi.zig");
        _ = @import("engines/ds4/bridge.zig");
    }
    if (@import("build_options").llama_engine) {
        _ = @import("engines/llama/ffi.zig");
        _ = @import("engines/llama/bridge.zig");
    }
    _ = @import("sdk/media/wav.zig");
    _ = @import("sdk/media/bill.zig");
    _ = @import("sdk/media/pool.zig");
    _ = @import("sdk/media/video_out.zig");
    _ = @import("sdk/media/image_pixels.zig");
    _ = @import("sdk/media/config_fields.zig");
    _ = @import("sdk/media/pack_bytes.zig");
    _ = @import("sdk/media/image_pixels.zig");
    _ = @import("sdk/media/lora_set.zig");
    _ = @import("sdk/media/istft.zig");
    _ = @import("sdk/media/number_words.zig");
    _ = @import("sdk/blocks/dit/w8a8_bill.zig");
    _ = @import("sdk/media/job.zig");
    _ = @import("sdk/media/image_request.zig");
    _ = @import("sdk/media/image_pixels.zig");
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
    _ = @import("sdk/weights/lora.zig");
    _ = @import("sdk/weights/load.zig");
    _ = @import("sdk/ane/offload.zig");
    _ = @import("engines/ane/dflash.zig");
    _ = @import("engines/ane/lm.zig");
    _ = @import("sdk/ane/mil.zig");
    _ = @import("engines/ane/pack.zig");
    _ = @import("engines/ane/prefix.zig");
    _ = @import("engines/ane/qwen35.zig");
    _ = @import("engines/ane/rt.zig");
    _ = @import("plugins/ltx/video.zig");
    _ = @import("plugins/ltx/diffvae.zig");
    _ = @import("plugins/ltx/diffvae_kernel.zig");
    _ = @import("plugins/ltx/diffvae_forward.zig");
    _ = @import("plugins/ltx/audio.zig");
    _ = @import("plugins/minimax_h3/h3.zig");
    _ = @import("plugins/minimax_h3/vsa.zig");
    _ = @import("plugins/minimax_h3/cluster.zig");
    _ = @import("engines/mlx/cluster/distributed.zig");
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
    _ = @import("host/media_jobs/plugin/http.zig");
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
    _ = @import("host/http/multipart.zig");
    _ = @import("host/media_jobs/gen.zig");
    _ = @import("host/media_jobs/sse.zig");
    _ = @import("host/api/ollama/translate.zig");
    _ = @import("host/cli/cli.zig");
    _ = @import("host/launch/launch.zig");
    _ = @import("host/lan/lan.zig");
    _ = @import("host/api/providers.zig");
    _ = @import("host/launch/budget.zig");
    _ = @import("host/registry/modality.zig");
    _ = @import("host/api/model_row_facts.zig");
    _ = @import("mlx/ffi.zig");
    _ = @import("testing/fake_engine.zig"); // the engine contract suite against the fake engines
    _ = @import("kit_header.zig"); // the C names a released header had
    _ = @import("abi/exactness_test.zig"); // the exactness contracts (run on the fakes from fake_engine.zig)
}
