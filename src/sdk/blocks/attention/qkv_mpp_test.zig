//! TurboNAX's `qkv_mpp` tests (the packed-KV matmul2d attention against float64) in mlx-serve's test binary.

const tnx = @import("turbonax");

test "qkv_mpp: the packed-KV matmul2d attention matches float64 at kv8 and kv4 (t_q 1, 4, 8; 2 to 11 splits; a short cache); the next head, a dropped page and no causal limit fail" {
    try tnx.qkv_mpp.suite.testFloat64();
}
