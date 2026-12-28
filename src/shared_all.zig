//! Every `Shared` the server holds. An image that can load a plugin (the server's `main`, the test process that loads
//! kit dylibs) calls `keep`, so it defines and exports every cell, which `-Dunits` objects and outside plugin dylibs bind
//! to by name (`sdk/util/shared.zig`). A new `Shared` goes on this list, and in `sdk/util/shared_cells.zig` with the
//! file that declares it.

const std = @import("std");

pub const cells = .{
    @import("sdk/util/err_name.zig").last_tls,
    @import("engines/mlx/spec/recall.zig").shared_state,
    @import("engines/mlx/spec/recall.zig").worker_state,
    @import("sdk/weights/streamed/expert.zig").expertState_shared,
    @import("host/plugins/loader.zig").process,
    @import("host/engines/sushi.zig").process,
    @import("engines/splash/families.zig").process,
    @import("sdk/quant/outside.zig").tables,
    @import("plugins/deepseek_v41/decode/engram_decode.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/engram_direct.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/flash_attn.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/scratch.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/scratch_attn.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/scratch_x1.zig").shared_state,
    @import("plugins/deepseek_v41/prompt/transient_keep.zig").shared_state,
    @import("sdk/host_process.zig").process_shared,
    @import("sdk/host_process.zig").published,
    @import("sdk/host.zig").buffer_split_shared,
    @import("host/http/server.zig").serverState_shared,
    @import("host/http/server.zig").launch_shared,
    @import("sdk/util/system.zig").memory_overrides_shared,
    @import("sdk/util/system.zig").return_lag_shared,
    @import("sdk/blocks/qmm/lane_qmm.zig").int8_owners_shared,
    @import("sdk/util/system.zig").os_reserve_shared,
    @import("host/registry/registry.zig").generations_shared,
    @import("host/engines/refusal.zig").refused_tls,
    @import("plugins/minimax_h3/cluster.zig").hooks_shared,
    @import("plugins/minimax_h3/h3.zig").residents_shared,
    @import("plugins/deepseek_v41/deepseek_v41.zig").clusterHooks_shared,
    @import("plugins/qwen4_exp/ple_gpu.zig").pleGpu_shared,
    @import("plugins/qwen4_exp/qsa/gather.zig").qsa_nax_range_shared,
    @import("plugins/qwen4_exp/plugin.zig").EngineCtx,
    @import("plugins/qwen4_exp/plugin.zig").EngineBatch,
    @import("plugins/qwen4_exp/qwen4_exp.zig").warm_shared,
    @import("plugins/qwen4_exp/qsa/batched_slots.zig").probe_shared,
    @import("plugins/qwen4_exp/qsa/gather.zig").qsa_nax_probe_shared,
    @import("sdk/blocks/attention/nax_attention.zig").naxCli_shared,
    @import("sdk/blocks/attention/decode_attn_quant.zig").cli_shared,
    @import("sdk/blocks/attention/sparse_block/score.zig").qsa_score_probe_shared,
    @import("sdk/blocks/dit/row_split.zig").share_shared,
    @import("sdk/blocks/dit/w8a8.zig").w8a8State_shared,
    @import("sdk/blocks/moe/gather_qmv_rows.zig").moeStats_shared,
    @import("sdk/quant/gguf/claim.zig").claimState_shared,
    @import("sdk/util/log.zig").sinks_shared,
    @import("sdk/util/log.zig").scope_tls,
    @import("sdk/util/startup_work.zig").shared,
    @import("sdk/config/model.zig").modelCli_shared,
    @import("sdk/ane/offload.zig").aneState_shared,
    @import("sdk/media/progress.zig").GenYield,
    @import("sdk/media/progress.zig").StreamKeepalive,
    @import("engines/mlx/admission/hot_cache_plan.zig").hotCacheMem_shared,
    @import("sdk/weights/lora.zig").launch_shared,
    @import("sdk/weights/glp.zig").launch_shared,
    @import("sdk/weights/lora.zig").props_shared,
    @import("engines/mlx/transformer.zig").cli_shared,
    @import("engines/mlx/generate.zig").prefillCli_shared,
    @import("engines/mlx/scheduler.zig").globals_shared,
    @import("engines/mlx/cluster/distributed.zig").cluster_shared,
    @import("engines/mlx/cluster/overlap.zig").relay_tls,
    @import("engines/mlx/diag/profile.zig").profileState_shared,
    @import("engines/mlx/ssm/group.zig").ssmGroup_shared,
    @import("mlx/pool.zig").poolCap_shared,
    @import("mlx/ffi.zig").wired_limit_shared,
    @import("mlx/ffi.zig").wired_line_shared,
    @import("mlx/ffi.zig").cuda_graphs_shared,
    @import("mlx/ffi.zig").latch_shared,
    @import("mlx/ffi.zig").fault_chunk,
    @import("mlx/ffi.zig").fault_step,
};

/// References each cell's exported address function, and the kernel loader's exported `resolve` a plugin binds to too:
/// a release link strips an export the image itself never references.
pub fn keep() void {
    inline for (cells) |c| std.mem.doNotOptimizeAway(&c.addr);
    std.mem.doNotOptimizeAway(&@import("mlx/kernels.zig").resolveHere);
}
