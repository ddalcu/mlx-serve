//! The plugin kit's one Zig module (`mlx_serve`): the ABI tables and the MLX-free SDK an outside plugin builds
//! against. Its import closure is the kit's source (`zig build kit` copies exactly that and refuses one that reaches
//! the engine or the host); MLX itself reaches a plugin as the kit's `mlx_c` module (mlx-c's headers).

pub const abi = struct {
    pub const common = @import("abi/common.zig");
    pub const plugin = @import("abi/plugin.zig");
    pub const media = @import("abi/media.zig");
    pub const quant = @import("abi/quant.zig");
    pub const host = @import("abi/host.zig");
    pub const dylib = @import("abi/dylib.zig");
    pub const engine = @import("abi/engine.zig");
};

/// `sdk.Plugin`, `claimsByType`, `fixture`, `tensors`, `byte_tokenizer`, as built-in plugins see them.
pub const sdk = @import("sdk/root.zig");
/// The `Host` table's plugin-side accessor (`Host.of(ctx.host)`).
pub const host = @import("sdk/host.zig");
/// `exportManifest`: what the kit's build calls on the plugin root.
pub const dylib = @import("sdk/dylib.zig");
/// `generation_config.json` into `Shell.gen`.
pub const generation = @import("sdk/config/generation.zig");
/// A config.json read the way the engine reads it: fields, the quant block, the eos ids and the pack's activation dtype
/// (`actDtype`, amendment A4).
pub const json = @import("sdk/config/json.zig");
/// WAV encoding for audio backends.
pub const wav = @import("sdk/media/wav.zig");
/// The Neural Engine's MIL builder: its text and weight blob are what `Host.ane().program_create` compiles.
pub const ane = struct {
    pub const mil = @import("sdk/ane/mil.zig");
};

/// The MLX bindings `blocks` are written on: their `mlx_array` and `mlx_stream` are `{ ctx }` like mlx-c's, so a
/// plugin converts at the call (`.{ .ctx = x.ctx }`).
pub const mlx = @import("mlx/ffi.zig");
/// The `Graph` the blocks build their layers in (it owns every array it makes until it ends; `call` runs any mlx-c op),
/// and the array helpers beside it (`materializedOwnedCopy`, the axis views and concatenations).
pub const mlx_ops = @import("mlx/ops.zig");
pub const mlx_array = @import("mlx/array.zig");
/// The server's leveled log: a plugin's lines go to stderr and the server's log file like the blocks' own.
pub const log = @import("sdk/util/log.zig");
/// The op scope over mlx-c (`mlx/scope.zig`): a forward's intermediates kept in the scope and freed together.
pub const mlx_scope = @import("mlx/scope.zig");
/// What the machine has and how loaded it is (`sdk/util/system.zig`): memory, memory pressure, CPU and GPU load, GPU
/// cores.
pub const system = @import("sdk/util/system.zig");
/// What the GPU is (`mlx/device.zig`): its generation, whether the NAX matrix units serve (`naxAvailable`) and
/// whether a matmul runs in TF32 (`tf32Matmul`), as the server's own kernels choose their paths.
pub const mlx_device = @import("mlx/device.zig");
/// The expert stream (`sdk/weights/streamed.zig`): routed experts read from SSD into slot rows, its residency policy and
/// read pool, for a plugin's own bank format (`expert.stream.StreamOf` over the plugin's bank) or an MLX pack's experts
/// as downloaded (`Streamed.openPack`). macOS only. The read pool is C a plugin compiles in (`build.zig`
/// `streamSources`); its MLX internals reach the server through the `HostGpu` table (the plugin's own C shims over it).
pub const streamed = @import("sdk/weights/streamed.zig");

/// Register a quant layout of your own (`foreign.register`) so the blocks' `qmatmul` and expert matmul read it.
pub const foreign = @import("sdk/quant/foreign.zig");

/// The language-model bases' blocks a model plugin's own forward composes (`sdk/bases/blocks/`: the routed MLP, the
/// gated-delta layer and its conv and state, the compiled-graph helpers), the bases' eval cadence (`run`), and the
/// KDA-hybrid base (`kda_hybrid`: GLM-5.3-Flash's and Ling 3.0's trunk, KDA layer, slots and table glue).
pub const bases = struct {
    pub const run = @import("sdk/bases/run.zig");
    pub const kda_hybrid = @import("sdk/bases/kda_hybrid/kda_hybrid.zig");
    pub const blocks = struct {
        pub const compiled = @import("sdk/bases/blocks/compiled.zig");
        pub const conv1d = @import("sdk/bases/blocks/conv1d.zig");
        pub const gdn = @import("sdk/bases/blocks/gdn.zig");
        pub const moe = @import("sdk/bases/blocks/moe.zig");
        pub const state = @import("sdk/bases/blocks/state.zig");
    };
};
/// The prompt pass's memory bill a model plugin reports in `Bill.prefill_bytes`, and MLX's allocation size of one buffer.
pub const bill = struct {
    pub const prefill = @import("sdk/bill/prefill.zig");
    /// MLX's allocation size of one buffer (`mlxAllocBytes`): every per-buffer byte count a Bill gives goes through it.
    pub const alloc = @import("sdk/bill/alloc.zig");
    pub const mlxAllocBytes = alloc.mlxAllocBytes;
    /// A layer's own K and V buffers at a capacity, and the rate a row adds to them, from the layout's geometry.
    pub const kvLayerBytes = alloc.kvLayerBytes;
    pub const kvLayerRowBytes = alloc.kvLayerRowBytes;
    /// The KV store at a width for a pack's activation dtype, and that dtype's element bytes (amendment A4).
    pub const KvStore = alloc.KvStore;
    pub const actBytes = alloc.actBytes;
    /// A load's resident bytes from its pack's safetensors headers, each kept tensor at MLX's allocation size: what a
    /// plugin's `WeightHooks.resident_bytes_on` builds on (`readPackHeaders`, `residentTensorBytes`).
    pub const resident = @import("sdk/bill/resident.zig");
    pub const residentTensorBytes = resident.residentTensorBytes;
};
/// The engine's KV cache and its capacity rule (`KVCache.capacityFor`, `nextCapacity`): a priced plugin that keeps its
/// own KV grows it by this rule to the rows the engine asks for (`AuxHooks.reserve`).
pub const kv_cache = @import("sdk/kv/cache.zig");
/// A model plugin's side of an outside quant plugin's pack: its stored projections, resident experts and the bank's fit.
pub const outside_model = @import("sdk/quant/outside_model.zig");
/// The kernel contract (`sdk/testing/kernel_contract/REGISTERING.md`): a plugin registers its own kernels' specs and runs
/// the gates in its own test step.
pub const testing = struct {
    pub const kernel_contract = @import("sdk/testing/kernel_contract/root.zig");
};

/// Layer blocks the server's own plugins are built from, for a plugin that would rather call them than write the layer
/// on mlx-c. They are versioned with the kit: build against one kit version and pin it, a newer kit may rename or
/// change them. They run on the same MLX the server loads (the plugin's mlx-c calls resolve against it at load).
pub const blocks = struct {
    pub const norms = struct {
        pub const add_norm = @import("sdk/blocks/norms/add_norm.zig");
        pub const group_norm = @import("sdk/blocks/norms/group_norm.zig");
        pub const grouped_rms = @import("sdk/blocks/norms/grouped_rms.zig");
        pub const layer_norm_f32 = @import("sdk/blocks/norms/layer_norm_f32.zig");
        pub const residual_norm = @import("sdk/blocks/norms/residual_norm.zig");
    };
    pub const conv = struct {
        pub const depthwise = @import("sdk/blocks/conv/depthwise.zig");
        pub const gated_conv_step = @import("sdk/blocks/conv/gated_conv_step.zig");
    };
    pub const ssm = struct {
        pub const mamba2_decode = @import("sdk/blocks/ssm/mamba2_decode.zig");
    };
    pub const schedulers = struct {
        pub const flow_match = @import("sdk/blocks/schedulers/flow_match.zig");
    };
    pub const vae = struct {
        pub const conv = @import("sdk/blocks/vae/conv.zig");
        pub const qwen_image_vae = @import("sdk/blocks/vae/qwen_image_vae.zig");
        pub const resnet = @import("sdk/blocks/vae/resnet.zig");
        pub const snake = @import("sdk/blocks/vae/snake.zig");
    };
    pub const dit = struct {
        pub const modulate = @import("sdk/blocks/dit/modulate.zig");
        pub const timestep = @import("sdk/blocks/dit/timestep.zig");
        pub const rope = @import("sdk/blocks/dit/rope.zig");
        pub const linear = @import("sdk/blocks/dit/linear.zig");
        pub const mixed_linear = @import("sdk/blocks/dit/mixed_linear.zig");
        pub const dit_kernels = @import("sdk/blocks/dit/dit_kernels.zig");
        pub const int8_attn = @import("sdk/blocks/dit/int8_attn.zig");
        pub const w8a8 = @import("sdk/blocks/dit/w8a8.zig");
        pub const w8a8_bill = @import("sdk/blocks/dit/w8a8_bill.zig");
    };
    pub const embedding = @import("sdk/blocks/embedding.zig");
    pub const linear = struct {
        pub const fused_rows = @import("sdk/blocks/linear/fused_rows.zig");
        pub const prefill_dq_gemm = @import("sdk/blocks/linear/prefill_dq_gemm.zig");
        pub const qmatmul = @import("sdk/blocks/linear/qmatmul.zig");
        pub const qmv_rows = @import("sdk/blocks/linear/qmv_rows.zig");
        pub const verify_projection = @import("sdk/blocks/linear/verify_projection.zig");
        pub const verify_qmm = @import("sdk/blocks/linear/verify_qmm.zig");
        pub const verify_qmm_nax = @import("sdk/blocks/linear/verify_qmm_nax.zig");
    };
    pub const qmm = struct {
        pub const lane_qmm = @import("sdk/blocks/qmm/lane_qmm.zig");
        pub const mxfp8_qmv = @import("sdk/blocks/qmm/mxfp8_qmv.zig");
        pub const qmm_int8 = @import("sdk/blocks/qmm/qmm_int8.zig");
        pub const qmv2 = @import("sdk/blocks/qmm/qmv2.zig");
        pub const qmv_nax2 = @import("sdk/blocks/qmm/qmv_nax2.zig");
        pub const rowqmv = @import("sdk/blocks/qmm/rowqmv.zig");
        pub const simd_qmm = @import("sdk/blocks/qmm/simd_qmm.zig");
    };
    pub const mlp = struct {
        pub const activations = @import("sdk/blocks/mlp/activations.zig");
        pub const dense = @import("sdk/blocks/mlp/dense.zig");
        pub const fused_activations = @import("sdk/blocks/mlp/fused_activations.zig");
        pub const gelu = @import("sdk/blocks/mlp/gelu.zig");
    };
    pub const rope = struct {
        pub const mrope = @import("sdk/blocks/rope/mrope.zig");
        pub const qk_norm_rope = @import("sdk/blocks/rope/qk_norm_rope.zig");
        pub const rope = @import("sdk/blocks/rope/rope.zig");
        pub const scaled = @import("sdk/blocks/rope/scaled.zig");
        pub const yarn = @import("sdk/blocks/rope/yarn.zig");
    };
    pub const attention = struct {
        pub const attn256 = @import("sdk/blocks/attention/attn256.zig");
        pub const batched = @import("sdk/blocks/attention/batched.zig");
        pub const dec_attn = @import("sdk/blocks/attention/dec_attn.zig");
        pub const decode_attn_quant = @import("sdk/blocks/attention/decode_attn_quant.zig");
        pub const gates = @import("sdk/blocks/attention/gates.zig");
        pub const kv_quant = @import("sdk/blocks/attention/kv_quant.zig");
        pub const kv_quant_attn = @import("sdk/blocks/attention/kv_quant_attn.zig");
        pub const kv_view = @import("sdk/blocks/attention/kv_view.zig");
        pub const lane_attn = @import("sdk/blocks/attention/lane_attn.zig");
        pub const masks = @import("sdk/blocks/attention/masks.zig");
        pub const nax_attention = @import("sdk/blocks/attention/nax_attention.zig");
        pub const row_attn = @import("sdk/blocks/attention/row_attn.zig");
        pub const sdpa = @import("sdk/blocks/attention/sdpa.zig");
    };
    pub const moe = struct {
        pub const decode = @import("sdk/blocks/moe/decode.zig");
        pub const down_reduce = @import("sdk/blocks/moe/down_reduce.zig");
        pub const experts = @import("sdk/blocks/moe/experts.zig");
        pub const gather_qmm_nax = @import("sdk/blocks/moe/gather_qmm_nax.zig");
        pub const gather_qmv = @import("sdk/blocks/moe/gather_qmv.zig");
        pub const gather_qmv_rows = @import("sdk/blocks/moe/gather_qmv_rows.zig");
        pub const moe_affine4 = @import("sdk/blocks/moe/moe_affine4.zig");
        pub const moe_fp4 = @import("sdk/blocks/moe/moe_fp4.zig");
        pub const router_kernel = @import("sdk/blocks/moe/router_kernel.zig");
        pub const routing = @import("sdk/blocks/moe/routing.zig");
        pub const verify_kernels = @import("sdk/blocks/moe/verify_kernels.zig");
        pub const weights = @import("sdk/blocks/moe/weights.zig");
    };
    pub const hc = struct {
        pub const hc_decode2 = @import("sdk/blocks/hc/hc_decode2.zig");
        pub const hc_prefill = @import("sdk/blocks/hc/hc_prefill.zig");
    };
    pub const gdn = struct {
        pub const decode = @import("sdk/blocks/gdn/decode.zig");
        pub const decode_fused = @import("sdk/blocks/gdn/decode_fused.zig");
        pub const gate = @import("sdk/blocks/gdn/gate.zig");
        pub const gated_delta_net = @import("sdk/blocks/gdn/gated_delta_net.zig");
        pub const kernels = @import("sdk/blocks/gdn/kernels.zig");
    };
    pub const kda = struct {
        pub const gate = @import("sdk/blocks/kda/gate.zig");
        pub const recurrence = @import("sdk/blocks/kda/recurrence.zig");
    };
};

test {
    _ = abi.dylib;
    _ = dylib;
}
