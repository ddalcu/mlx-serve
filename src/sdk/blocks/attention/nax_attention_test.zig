//! TurboNAX's `nax_attention` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "nax attention q/k 192 (MiMo) or 128 (Flint), v 128: causal, windowed and sunk prefill track fp32 attention" {
    try tnx.nax_attention.suite.testTracksFp32();
}

test "nax attention 192/128: key-range passes reproduce one dispatch bit for bit" {
    try tnx.nax_attention.suite.testPassesBits();
}

test "nax attention: a long causal prefill splits into ~8k-key passes, a window never does" {
    try tnx.nax_attention.suite.testPassSplit();
}

test "nax attention 256 int8 QK: causal prefill tracks fp32 attention, tails and offset keys included" {
    try tnx.nax_attention.suite.testInt8QkTracksFp32();
}

test "nax attention 256 int8 QK: verify widths decline" {
    try tnx.nax_attention.suite.testInt8QkVerifyDeclines();
}

test "int8 Q/K quantizers: codes and scales of both attention kernels are pinned bit for bit" {
    try tnx.nax_attention.suite.testQuantizersPinned();
}
