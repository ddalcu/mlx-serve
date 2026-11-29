//! What TurboNAX (the NAX kernel library, pinned in build.zig.zon) takes from mlx-serve beyond `mlx`, `mlx_device` and
//! `log`. TurboNAX's module imports a consumer module as `sdk`; mlx-serve creates it over each root module
//! (`build/libs.zig` `addTurboNaxModule`), and each root, the kit's included, exports this file as `nax_host`.

/// The one e2m1 / e4m3 / e8m0 decode every fp4 and fp8 kernel reads (MLX's reads): the gathers prefix it.
pub const fp4_scale_header = @import("quant/fp4.zig").SCALE_HEADER;

/// The bf16 sigmoid table the paired gather's SwiGLU epilogue reads (MLX's sigmoid at every bf16 bit pattern).
pub const sigmoidTable = @import("blocks/hc/hc_prefill.zig").sigmoidTable;

/// MLX's steel NAX headers (defines, type_traits, integral_constant, nax), which TurboNAX's MLX-order GEMM inlines.
pub const steel = @import("mlx_steel_sources");

/// The lane GEMM's host state (its int8 prefill's owners).
pub const lane_int8_owners = @import("blocks/qmm/lane_qmm_state.zig").int8_owners_shared;

/// The NAX attention's host state (the `--int8-qk` switch), the op scope it composes with, and the NAX probe it gates on.
pub const NaxCliState = @import("blocks/attention/nax_attention_state.zig").NaxCliState;
pub const nax_attention_cli = @import("blocks/attention/nax_attention_state.zig").naxCli_shared;
pub const Scope = @import("../mlx/scope.zig").Scope;
pub const verifyQmmNaxAvailable = @import("blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;

/// The W8A8 linears' NAX gate (`nax()`, its test seam) and error measure, which the DiT int8 attention shares.
pub const w8a8 = @import("blocks/dit/w8a8.zig");

/// The row attention whose row cap and tree the lane attention shares.
pub const row_attn = @import("blocks/attention/row_attn.zig");

/// The randomized Hadamard transform (the int8 Prism prefill's rotation test reference).
pub const rht = @import("quant/hadamard/rht.zig");

/// The unfused SwiGLU references of the gathers' tests.
pub const clampedSwiGLU = @import("blocks/mlp/activations.zig").clampedSwiGLU;
pub const fusedSwiGLU = @import("blocks/mlp/fused_activations.zig").fusedSwiGLU;

/// Whether the tests that need tens of GB of Metal memory run (`zig build test -Dslow-tests`).
pub const slow_tests = @import("build_options").slow_tests;
