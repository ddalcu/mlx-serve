//! TurboNAX's `decoded_gather` tests (the NAX gathers' bodies, through a minimal row decoder, against float64) in
//! mlx-serve's test binary; the composed GGUF kernels keep their contract here (contract.zig).

const tnx = @import("turbonax");

test "decoded_gather: the NAX gathered GEMM over a row decoder and its fused gate+up (with and without the clip) match float64 on ragged expert runs; shifted experts, late rows and a dropped clip fail" {
    try tnx.decoded_gather.suite.testFloat64();
}
