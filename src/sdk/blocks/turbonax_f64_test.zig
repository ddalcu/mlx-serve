//! TurboNAX's float64 references (each moved GEMM and attention against a float64 host product, with planted controls
//! it must reject) in mlx-serve's test binary.

const tnx = @import("turbonax");

test "lane_qmm_f64: the lane GEMM matches float64 at 4, 5, 6 and 8 bits (1, 5, 33, 128 rows; COOP and NARROW; tiled in place, lane and PREFILL calls); the next column, a late row and a dropped group fail" {
    try tnx.lane_qmm_f64.suite.testFloat64();
}

test "vqmm_nax_f64: the NAX m16 verify tile matches float64 at 4, 5, 6 and 8 bits (groups 32, 64, 128); the next column, a late row and a dropped K-chunk partial fail" {
    try tnx.vqmm_nax_f64.suite.testFloat64();
}

test "mlx_gemm_f64: MLX's fused NAX GEMM matches float64 at deepseek_v41's router (f32 and bf16 MMA, single and blocked sums) and wo_a group shapes; the next column, a late row and a dropped K block fail" {
    try tnx.mlx_gemm_f64.suite.testFloat64();
}

test "narrow_f64: the 32-column GEMM matches float64 at K 5,120 and 1,024 (f32 and bf16 out, a partial row tile); the next head, a late row and a dropped K step fail" {
    try tnx.narrow_f64.suite.testFloat64();
}

test "lane_attn_f64: the lane decode attention matches float64 on chains (600 keys through strided views, 24 keys) and a tree (150 and 10 committed keys); the next kv head, a row without its newest key and a node without its own row fail" {
    try tnx.lane_attn_f64.suite.testFloat64();
}

test "nax_attention_f64: the NAX prefill attention matches float64 at 192/128 and 128/128 (causal with a cached prefix, a band of 8 with sinks, a band of 128 with sinks at GQA 4); the next kv head, a band one key wider and dropped sinks fail" {
    try tnx.nax_attention_f64.suite.testFloat64();
}

test "int8_attn_f64: the int8 attention matches float64 over its own Q/K codes and V's per-channel codes, within P's int8 rounding (GQA 4 with a ragged block, MHA over whole blocks); the next kv head and keys shifted by one against the values fail" {
    try tnx.int8_attn_f64.suite.testFloat64();
}

test "gather_fp4_f64: the routed gate+up (seg/db and staged) and the row-mapped gather match float64 at DeepSeek-V4.1's served shapes in NVFP4 (per-expert scales) and MXFP4; shifted experts, the next pair's weight and a late row map fail" {
    try tnx.gather_fp4_f64.suite.testServedGateUp();
}

test "gather_fp4_f64: the down (seg/db, staged, PF_DOWN_BK32 tile) and the down scattered to token order match float64 at DeepSeek-V4.1's served shapes in NVFP4 and MXFP4; shifted experts and the sorted-order read of a scatter fail" {
    try tnx.gather_fp4_f64.suite.testServedDown();
}

test "gather_fp4_f64: the weighted paired SwiGLU (two banks and a fused bank, limit 0 and 1) matches float64 in NVFP4 and MXFP4; shifted experts and the next row's weight fail" {
    try tnx.gather_fp4_f64.suite.testWeightedPaired();
}
