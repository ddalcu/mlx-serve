//! Every `Shared` the process holds, referenced so the unit that owns their storage under `-Dunits` (the host,
//! `src/host_unit.zig`) exports each one even when its own code never reads it; the engine and plugin units link to
//! those exports (`sdk/util/shared.zig`). A new `Shared` goes on this list.

comptime {
    _ = @import("sdk/util/err_name.zig").last_tls;
    _ = @import("sdk/weights/streamed/expert.zig").expertState_shared;
    _ = @import("host/plugins/loader.zig").process;
    _ = @import("sdk/quant/outside.zig").tables;
    _ = @import("sdk/accel/outside.zig").tables;
    _ = @import("plugins/deepseek_v41/decode/engram_decode.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/engram_direct.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/flash_attn.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/scratch.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/scratch_attn.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/scratch_x1.zig").shared_state;
    _ = @import("plugins/deepseek_v41/prompt/transient_keep.zig").shared_state;
    _ = @import("host/plugin_host_impl.zig").process_shared;
    _ = @import("host/host_table.zig").published;
    _ = @import("host/http/server.zig").serverState_shared;
    _ = @import("host/http/server.zig").launch_shared;
    _ = @import("host/registry/memory_ceiling.zig").overrides_shared;
    _ = @import("sdk/util/system.zig").return_lag_shared;
    _ = @import("sdk/blocks/qmm/lane_qmm.zig").int8_owners_shared;
    _ = @import("sdk/util/system.zig").os_reserve_shared;
    _ = @import("host/registry/registry.zig").generations_shared;
    _ = @import("host/engines/refusal.zig").refused_tls;
    _ = @import("plugins/minimax_h3/cluster.zig").hooks_shared;
    _ = @import("plugins/minimax_h3/h3.zig").residents_shared;
    _ = @import("plugins/deepseek_v41/deepseek_v41.zig").clusterHooks_shared;
    _ = @import("plugins/qwen4_exp/ple_gpu.zig").pleGpu_shared;
    _ = @import("plugins/qwen4_exp/plugin.zig").EngineCtx;
    _ = @import("plugins/qwen4_exp/plugin.zig").EngineBatch;
    _ = @import("plugins/qwen4_exp/qwen4_exp.zig").warm_shared;
    _ = @import("plugins/inkling2/plugin.zig").q8_tensors;
    _ = @import("plugins/inkling2/pf_int8.zig").trunk_plant;
    _ = @import("plugins/inkling2/pf_int8.zig").fused_off;
    _ = @import("plugins/inkling2/pf_int8.zig").twin_refused;
    _ = @import("plugins/inkling2/experts_i8.zig").twin_refused;
    _ = @import("plugins/inkling2/dflash2.zig").conv_norm_refused;
    _ = @import("sdk/blocks/attention/nax_attention.zig").naxCli_shared;
    _ = @import("sdk/blocks/attention/decode_attn_quant.zig").cli_shared;
    _ = @import("sdk/blocks/dit/w8a8.zig").w8a8State_shared;
    _ = @import("sdk/blocks/moe/gather_qmv_rows.zig").moeStats_shared;
    _ = @import("sdk/quant/gguf/claim.zig").claimState_shared;
    _ = @import("sdk/util/log.zig").sinks_shared;
    _ = @import("sdk/config/model.zig").modelCli_shared;
    _ = @import("sdk/ane/offload.zig").aneState_shared;
    _ = @import("sdk/media/progress.zig").GenYield;
    _ = @import("sdk/media/progress.zig").StreamKeepalive;
    _ = @import("engines/mlx/admission/hot_cache_plan.zig").hotCacheMem_shared;
    _ = @import("sdk/weights/lora.zig").launch_shared;
    _ = @import("sdk/weights/lora.zig").props_shared;
    _ = @import("engines/mlx/transformer.zig").cli_shared;
    _ = @import("engines/mlx/generate.zig").prefillCli_shared;
    _ = @import("engines/mlx/cluster/distributed.zig").cluster_shared;
    _ = @import("engines/mlx/diag/profile.zig").profileState_shared;
    _ = @import("engines/mlx/ssm/group.zig").ssmGroup_shared;
    _ = @import("mlx/ffi.zig").latch_shared;
    _ = @import("mlx/ffi.zig").fault_chunk;
    _ = @import("mlx/ffi.zig").fault_step;
}
