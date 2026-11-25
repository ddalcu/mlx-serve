//! Scheduler launch and submit parameters and the prefill chunk hooks.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const generate_mod = @import("../generate.zig");
const drafter_mod = @import("../../../plugins/gemma4/assistant_drafter.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const chat_mod = @import("../../../host/chat/chat.zig");
const prefix_cache_mod = @import("../cache/prefix_cache.zig");
const metrics_mod = @import("../../../host/metrics/metrics.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const SamplingParams = generate_mod.SamplingParams;
const DrafterModel = drafter_mod.DrafterModel;
const dflash_mod = @import("../spec/dflash/dflash.zig");
const DflashModel = dflash_mod.DflashModel;
const ChatConfig = chat_mod.ChatConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const testing = std.testing;

const BudgetRevise = @import("../cache/budget.zig").BudgetRevise;
const scheduler_mod = @import("../scheduler.zig");

pub const LlamaSettings = @import("../../../sdk/quant/gguf/llama_settings.zig").Settings;
const GgufRoute = @import("../runtime/thread.zig").GgufRoute;

pub const LoadParams = @import("../../../host/gpu_thread/params.zig").LoadParams;
pub const SubmitParams = @import("../../../host/gpu_thread/params.zig").SubmitParams;

/// What `Generator.InitOptions.adaptive_chunk_width` gets for a slot.
pub fn adaptiveChunkWidthFor(cfg: ?*const model_mod.ModelConfig) bool {
    const c = cfg orelse return false;
    const enabled = scheduler_mod.prefill_chunk_adaptive_enabled orelse return false;
    return enabled(c);
}
