//! The server's `Shared` / `SharedThreadLocal` cells by name: the only names an image that binds to the server's cells
//! may declare (`shared.zig`). `src/shared_all.zig` makes the server export exactly these.

const std = @import("std");

pub const names = [_][]const u8{
    "admission_ledger",     "admission_model_mark",    "admission_port",        "ane_offload",
    "cluster_state",        "decode_attn_quant_cli",   "decode_profile",        "dsv41_cluster",
    "dsv41_engram_decode",  "dsv41_engram_direct",     "dsv41_flash_attn",      "dsv41_scratch",
    "dsv41_scratch_attn",   "dsv41_scratch_x1",        "dsv41_transient_keep",  "engine_refused",
    "err_name_last",        "gen_yield",               "gguf_claim",            "h3_cluster",
    "h3_residents",         "hot_cache_mem_resolved",  "lane_qmm_int8_owners",  "launch",
    "log_state",            "lora_launch",             "lora_props",            "mem_return_lag",
    "memory_overrides",     "mlx_accounts",            "mlx_error_latch",       "mlx_fault_chunk",
    "mlx_fault_step",       "mlx_wired_limit",         "model_cli",             "moe_rows_stats",
    "nax_attention_cli",    "os_reserve_override",     "outside_plugins",       "outside_quant_tables",
    "ple_gpu",              "plugin_host_model_scope", "plugin_host_published", "plugin_host_table",
    "prefill_cli",          "qwen4_engine_batch",      "qwen4_engine_ctx",      "qwen4_warm",
    "registry_generations", "server_config",           "ssm_group",             "stream_keepalive",
    "streamed_expert",      "transformer_cli",         "w8a8",
};

pub fn has(comptime name: []const u8) bool {
    inline for (names) |n| if (comptime std.mem.eql(u8, n, name)) return true;
    return false;
}
