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
/// WAV encoding for audio backends.
pub const wav = @import("sdk/media/wav.zig");
/// The Neural Engine's MIL builder: its text and weight blob are what `Host.ane().program_create` compiles.
pub const ane = struct {
    pub const mil = @import("sdk/ane/mil.zig");
    /// The machine as the Neural Engine offload reads it (`chipBrand`, `totalMemBytes`).
    pub const offload = @import("sdk/ane/offload.zig");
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
/// Start-up work a plugin runs after its load (a background warm): `begin` before it, `end` once it stops, and
/// `/health` answers `warming` in between (`sdk/util/startup_work.zig`).
pub const startup_work = @import("sdk/util/startup_work.zig");
/// The op scope over mlx-c (`mlx/scope.zig`): a forward's intermediates kept in the scope and freed together.
pub const mlx_scope = @import("mlx/scope.zig");
/// Compiled kernels kept by config (`mlx/kernel_cache.zig`): one build per shape a plugin's own kernel serves.
pub const mlx_kernel_cache = @import("mlx/kernel_cache.zig");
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

/// The rotated-basis (Hadamard) runtime for packs whose codes live in a rotated basis (Prism-style): the
/// `hadamard_block` Metal butterfly (`transform`), the per-weight signs `Registry`, and `kernelBlock`.
/// A pack ships `<linear>.signs` beside the weight; the plugin rotates linear inputs with `transform`
/// (one launch per shared input) and quantizes rotated rows offline. Exported here, not via `sdk`,
/// because the transform is MLX-backed and `sdk/root.zig` must stay MLX-free for `config.zig` imports.
pub const hadamard = @import("sdk/quant/hadamard/rht.zig");

/// The language-model bases' blocks a model plugin's own forward composes (`sdk/bases/blocks/`: the routed MLP, the
/// gated-delta layer and its conv and state, the compiled-graph helpers), the bases' eval cadence (`run`), and the
/// KDA-hybrid base (`kda_hybrid`: GLM-5.3-Flash's and Ling 3.0's trunk, KDA layer, slots and table glue).
pub const bases = struct {
    pub const run = @import("sdk/bases/run.zig");
    pub const block = @import("sdk/bases/block.zig");
    pub const kv = @import("sdk/bases/kv.zig");
    /// Another model plugin's trunk run by this plugin (`Trunk.parseVia`: the host's table for the pack).
    pub const trunk = @import("sdk/bases/trunk.zig");
    pub const kda_hybrid = @import("sdk/bases/kda_hybrid/kda_hybrid.zig");
    /// A tensor rank's cuts and the sums that join them (`Tp.fromLoadCtx`).
    pub const tp = @import("sdk/bases/tp.zig");
    pub const blocks = struct {
        pub const compiled = @import("sdk/bases/blocks/compiled.zig");
        pub const conv1d = @import("sdk/bases/blocks/conv1d.zig");
        pub const gdn = @import("sdk/bases/blocks/gdn.zig");
        pub const moe = @import("sdk/bases/blocks/moe.zig");
        pub const state = @import("sdk/bases/blocks/state.zig");
        pub const decoder_attention = @import("sdk/bases/blocks/decoder_attention.zig");
        pub const embed = @import("sdk/bases/blocks/embed.zig");
        pub const head = @import("sdk/bases/blocks/head.zig");
        pub const linear = @import("sdk/bases/blocks/linear.zig");
        pub const row_exact = @import("sdk/bases/blocks/row_exact.zig");
        pub const sliding = @import("sdk/bases/blocks/sliding.zig");
    };
};
/// Media load estimates and the prompt pass's memory bill a model plugin reports in `Bill.prefill_bytes`.
pub const bill = struct {
    pub const media = @import("sdk/media/bill.zig");
    pub const prefill = @import("sdk/bill/prefill.zig");
};
/// A model plugin's side of an outside quant plugin's pack: its stored projections, resident experts and the bank's fit.
pub const outside_model = @import("sdk/quant/outside_model.zig");

/// The rest of the SDK a model runner that left the tree still calls (CommunityServe's inkling2_fast, Inkling 2's
/// runner, and nvfp4_ds41, DeepSeek-V4.1's runner): the kernel texts and MLX's process state, the util, quant, weight,
/// config, tokenizer, spec and vision modules the in-tree runners import. Each is the server's own file, so a fix lands
/// once; none reaches the engine or the host. A pack's quant format is the host's (`Host.format_claimant`), in the
/// server and in a plugin's own test executable alike.
pub const mlx_kernels = @import("mlx/kernels.zig");
pub const mlx_state = @import("mlx/state.zig");
pub const util = struct {
    pub const shared = @import("sdk/util/shared.zig");
    pub const io_util = @import("sdk/util/io_util.zig");
    pub const crt = @import("sdk/util/crt.zig");
    pub const err_name = @import("sdk/util/err_name.zig");
};
pub const quant = struct {
    pub const params = @import("sdk/quant/params.zig");
    /// The weight layouts (`Weight.layout`).
    pub const layout = @import("sdk/quant/layout.zig");
    pub const fp4 = @import("sdk/quant/fp4.zig");
    pub const outside = @import("sdk/quant/outside.zig");
    pub const gguf = struct {
        pub const root = @import("sdk/quant/gguf/root.zig");
        pub const kernels = @import("sdk/quant/gguf/kernels.zig");
        pub const quants = @import("sdk/quant/gguf/quants.zig");
        pub const claim = @import("sdk/quant/gguf/claim.zig");
        pub const contract = @import("sdk/quant/gguf/contract.zig");
        pub const deepseek41 = @import("sdk/quant/gguf/arch/deepseek41.zig");
    };
};
pub const weights = struct {
    pub const pack_index = @import("sdk/weights/pack_index.zig");
    pub const resident = @import("sdk/weights/resident.zig");
    pub const load = @import("sdk/weights/load.zig");
    pub const lora = @import("sdk/weights/lora.zig");
    pub const shard = @import("sdk/weights/shard.zig");
};
/// A pack's config.json readers.
pub const config = struct {
    pub const json = @import("sdk/config/json.zig");
    pub const quantization_config = @import("sdk/config/quantization_config.zig");
    pub const rope_scaling = @import("sdk/config/rope_scaling.zig");
    pub const sliding_ring = @import("sdk/config/sliding_ring.zig");
};
pub const decision = struct {
    pub const json = @import("sdk/decision/json.zig");
    pub const trunk = @import("sdk/decision/trunk.zig");
};
pub const tokenizer = @import("sdk/tokenizer/tokenizer.zig");
pub const spec = struct {
    pub const mtp_acceptance = @import("sdk/spec/mtp_acceptance.zig");
    /// A drafter's round widths (`Calibration`, `chooseRows`, `Costs`): a native drafter that cuts its own block.
    pub const rounds = @import("sdk/spec/rounds.zig");
};
/// Rows a chat's states hold together, for a plugin that keeps its own decode state (`AuxHooks`, `held_bytes`).
pub const shared_rows = @import("sdk/kv/shared_rows.zig");
pub const vision = struct {
    pub const mrope = @import("sdk/vision/mrope.zig");
    pub const qwen_vision = @import("sdk/vision/qwen_vision.zig");
    pub const splice = @import("sdk/vision/splice.zig");
};
/// The kernel contract (`sdk/testing/kernel_contract/REGISTERING.md`): a plugin registers its own kernels' specs and runs
/// the gates in its own test step.
pub const testing = struct {
    pub const kernel_contract = @import("sdk/testing/kernel_contract/root.zig");
    /// The reference comparisons the blocks' and plugins' parity tests share.
    pub const parity = @import("sdk/testing/parity.zig");
    /// Every rank of a tensor group in one process (`MockGroup`), for a plugin that cuts its model across one.
    pub const tensor_group = @import("sdk/bases/tp_test.zig");
    /// A pack staged and loaded through a plugin's own table (`Loaded`, `Pack`), and the caches a test hands it.
    pub const conformance = @import("sdk/testing/conformance.zig");
    pub const cache_ops = @import("sdk/kv/cache_ops.zig");
    pub const kv_cache = @import("sdk/kv/cache.zig");
    /// A pack's `config.json` through a plugin's own parse, for a test that runs a module on a pack from disk.
    pub const pack_config = @import("sdk/testing/pack_config.zig");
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
        pub const oobleck = @import("sdk/blocks/vae/oobleck.zig");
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
        pub const row_split = @import("sdk/blocks/dit/row_split.zig");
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
        pub const kv_quant_sym8_attn = @import("sdk/blocks/attention/kv_quant_sym8_attn.zig");
        pub const kv_view = @import("sdk/blocks/attention/kv_view.zig");
        pub const lane_attn = @import("sdk/blocks/attention/lane_attn.zig");
        pub const masks = @import("sdk/blocks/attention/masks.zig");
        pub const nax_attention = @import("sdk/blocks/attention/nax_attention.zig");
        pub const row_attn = @import("sdk/blocks/attention/row_attn.zig");
        pub const sdpa = @import("sdk/blocks/attention/sdpa.zig");
        /// The attention kernels' contract helpers, for a plugin that registers its own attention kernels.
        pub const contract = @import("sdk/blocks/attention/contract.zig");
    };
    pub const moe = struct {
        pub const decode = @import("sdk/blocks/moe/decode.zig");
        pub const down_reduce = @import("sdk/blocks/moe/down_reduce.zig");
        pub const expert_sum = @import("sdk/blocks/moe/expert_sum.zig");
        pub const experts = @import("sdk/blocks/moe/experts.zig");
        pub const gather_qmm_int8_nax = @import("sdk/blocks/moe/gather_qmm_int8_nax.zig");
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
