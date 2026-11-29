//! TurboNAX's correctness tests in mlx-serve's test binary (Zig runs only the root module's tests, so each is named
//! here): the gathers' bit-for-bit tests against MLX and the composed projections, their float64 references with planted
//! controls, the w8a8 int8 tile against the library's int8 GEMM, and the library GEMMs. Each skips without NAX.

const tnx = @import("turbonax");

test "staged NAX gate/up: DeepSeek-V4.1's one-pass and 8192-row calls take the seg 128 schedule, narrower calls the staged one" {
    try tnx.gather.suite.testStagedGateUpSchedule();
}

test "segmented NAX sorted gather: a failed canary keeps an earlier op's latch and drops its own" {
    try tnx.gather.suite.testCanaryLatch();
}

test "segmented NAX sorted gather planner selects measured shape classes" {
    try tnx.gather.suite.testPlanner();
}

test "segmented NAX sorted gather matches MLX on ragged expert runs" {
    try tnx.gather.suite.testRaggedRuns();
}

test "segmented NAX sorted gather matches stock across Flash Next and quantization shapes" {
    try tnx.gather.suite.testMatchesStock();
}

test "segmented NAX sorted gather matches stock bit for bit on FP4 banks (MXFP4 MiMo shapes, NVFP4 Flash Next shapes)" {
    try tnx.gather.suite.testMatchesStockFp4();
}

test "segmented NAX sorted gather row map and paired SwiGLU match composed projections" {
    try tnx.gather.suite.testRowMapAndPaired();
}

test "segmented NAX sorted gather: a gate/up bank fused along its rows gives the paired kernel's bits" {
    try tnx.gather.suite.testFusedGateUpBank();
}

test "segmented NAX paired SwiGLU with per-expert scales matches the split path (NVFP4 GLM-5.3 Pro and Flash Next shapes, MXFP4)" {
    try tnx.gather.suite.testPairedExpertScales();
}

test "segmented NAX gathers on every fp4 code: all 16 e2m1 codes, every e4m3 / e8m0 scale code (NaNs, subnormals, 2^-127..2^127), NaN rows, the clamp on NaN" {
    try tnx.gather.suite.testEveryFp4Code();
}

test "segmented NAX paired SwiGLU refuses scales it cannot bind" {
    try tnx.gather.suite.testPairedRefusesScales();
}

test "segmented NAX sorted gather: weighted paired SwiGLU matches unweighted times row_wt bit for bit" {
    try tnx.gather.suite.testWeightedPaired();
}

test "staged NAX sorted gather is the seg/db kernels' words at DeepSeek-V4.1's routed experts (NVFP4 and MXFP4, every staged tile, odd prompt rows)" {
    try tnx.gather.suite.testStagedMatchesSegDb();
}

test "staged NAX sorted gather: tiles cut taller than the kernel's tile (a planted plan mismatch) lose rows and differ" {
    try tnx.gather.suite.testStagedPlantedMismatch();
}

test "segmented NAX sorted and row-mapped gathers match float64 on every format; shifted experts and a late row map fail" {
    try tnx.gather_f64.testFloat64Gathers();
}

test "segmented NAX paired SwiGLU matches float64 on every format and with NVFP4 per-expert scales; shifted experts and a dropped scale fail" {
    try tnx.gather_f64.testFloat64Paired();
}

test "TurboNAX gemm int8 correct" {
    try tnx.suite.correctness(.int8);
}

test "TurboNAX gemm bf16 correct" {
    try tnx.suite.correctness(.bf16);
}

test "TurboNAX w8a8 tile is the bits of its int8 GEMM" {
    try tnx.suite.w8a8MatchesGemmI8();
}
