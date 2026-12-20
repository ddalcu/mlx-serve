//! The server's `Shared` / `SharedThreadLocal` cells: each name and the file that declares it (a path under `src/`).
//! An image that binds to the server's cells may declare only these names, each only in its own file (`shared.zig`).
//! `src/shared_all.zig` makes the server export exactly these.

const std = @import("std");

pub const cells = [_]struct { []const u8, []const u8 }{
    .{ "ane_offload", "sdk/ane/offload.zig" },
    .{ "buffer_split", "sdk/host.zig" },
    .{ "cluster_relay", "engines/mlx/cluster/overlap.zig" },
    .{ "cluster_state", "engines/mlx/cluster/distributed.zig" },
    .{ "decode_attn_quant_cli", "sdk/blocks/attention/decode_attn_quant.zig" },
    .{ "decode_profile", "engines/mlx/diag/profile.zig" },
    .{ "dit_row_split_share", "sdk/blocks/dit/row_split.zig" },
    .{ "dsv41_cluster", "plugins/deepseek_v41/deepseek_v41.zig" },
    .{ "dsv41_engram_decode", "plugins/deepseek_v41/decode/engram_decode.zig" },
    .{ "dsv41_engram_direct", "plugins/deepseek_v41/prompt/engram_direct.zig" },
    .{ "dsv41_flash_attn", "plugins/deepseek_v41/prompt/flash_attn.zig" },
    .{ "dsv41_scratch", "plugins/deepseek_v41/prompt/scratch.zig" },
    .{ "dsv41_scratch_attn", "plugins/deepseek_v41/prompt/scratch_attn.zig" },
    .{ "dsv41_scratch_x1", "plugins/deepseek_v41/prompt/scratch_x1.zig" },
    .{ "dsv41_transient_keep", "plugins/deepseek_v41/prompt/transient_keep.zig" },
    .{ "engine_refused", "host/engines/refusal.zig" },
    .{ "err_name_last", "sdk/util/err_name.zig" },
    .{ "gen_yield", "sdk/media/progress.zig" },
    .{ "gguf_claim", "sdk/quant/gguf/claim.zig" },
    .{ "glp_launch", "sdk/weights/glp.zig" },
    .{ "h3_cluster", "plugins/minimax_h3/cluster.zig" },
    .{ "h3_residents", "plugins/minimax_h3/h3.zig" },
    .{ "hot_cache_mem_resolved", "engines/mlx/admission/hot_cache_plan.zig" },
    .{ "lane_qmm_int8_owners", "sdk/blocks/qmm/lane_qmm.zig" },
    .{ "launch", "host/http/server.zig" },
    .{ "log_state", "sdk/util/log.zig" },
    .{ "lora_launch", "sdk/weights/lora.zig" },
    .{ "lora_props", "sdk/weights/lora.zig" },
    .{ "mem_return_lag", "sdk/util/system.zig" },
    .{ "memory_overrides", "sdk/util/system.zig" },
    .{ "mlx_error_latch", "mlx/ffi.zig" },
    .{ "mlx_fault_chunk", "mlx/ffi.zig" },
    .{ "mlx_fault_step", "mlx/ffi.zig" },
    .{ "mlx_pool_cap", "mlx/pool.zig" },
    .{ "mlx_wired_limit", "mlx/ffi.zig" },
    .{ "mlx_wired_line", "mlx/ffi.zig" },
    .{ "model_cli", "sdk/config/model.zig" },
    .{ "moe_rows_stats", "sdk/blocks/moe/gather_qmv_rows.zig" },
    .{ "nax_attention_cli", "sdk/blocks/attention/nax_attention.zig" },
    .{ "os_reserve_override", "sdk/util/system.zig" },
    .{ "outside_plugins", "host/plugins/loader.zig" },
    .{ "sushi_engine", "host/engines/sushi.zig" },
    .{ "outside_quant_tables", "sdk/quant/outside.zig" },
    .{ "ple_gpu", "plugins/qwen4_exp/ple_gpu.zig" },
    .{ "plugin_host_published", "sdk/host_process.zig" },
    .{ "plugin_host_table", "sdk/host_process.zig" },
    .{ "prefill_cli", "engines/mlx/generate.zig" },
    .{ "qsa_batched_slots_probe", "plugins/qwen4_exp/qsa/batched_slots.zig" },
    .{ "qsa_nax_probe", "plugins/qwen4_exp/qsa/gather.zig" },
    .{ "qsa_nax_range_failed", "plugins/qwen4_exp/qsa/gather.zig" },
    .{ "qsa_score_probe", "sdk/blocks/attention/sparse_block/score.zig" },
    .{ "qwen4_engine_batch", "plugins/qwen4_exp/plugin.zig" },
    .{ "qwen4_engine_ctx", "plugins/qwen4_exp/plugin.zig" },
    .{ "qwen4_warm", "plugins/qwen4_exp/qwen4_exp.zig" },
    .{ "recall", "engines/mlx/spec/recall.zig" },
    .{ "recall_worker", "engines/mlx/spec/recall.zig" },
    .{ "registry_generations", "host/registry/registry.zig" },
    .{ "server_config", "host/http/server.zig" },
    .{ "ssm_group", "engines/mlx/ssm/group.zig" },
    .{ "startup_work", "sdk/util/startup_work.zig" },
    .{ "stream_keepalive", "sdk/media/progress.zig" },
    .{ "streamed_expert", "sdk/weights/streamed/expert.zig" },
    .{ "transformer_cli", "engines/mlx/transformer.zig" },
    .{ "w8a8", "sdk/blocks/dit/w8a8.zig" },
};

/// The file that declares the server cell `name`, or null when the server has none.
pub fn file(comptime name: []const u8) ?[]const u8 {
    @setEvalBranchQuota(20_000);
    inline for (cells) |c| if (comptime std.mem.eql(u8, c[0], name)) return c[1];
    return null;
}
