//! TurboNAX's `qmv_nax2` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "qmv_nax2.formFor: routes 6..16 narrow and declines everything else" {
    try tnx.qmv_nax2.suite.testFormFor();
}

test "qmv_nax2: a CPU-stream call declines" {
    try tnx.qmv_nax2.suite.testCpuStreamDeclines();
}

test "qmv_nax2: every real Bonsai projection shape routes at verify width" {
    try tnx.qmv_nax2.suite.testBonsaiShapesRoute();
}

test "qmv_nax2 narrow: no worse than stock quantized_matmul against f32 truth (M 6..16)" {
    try tnx.qmv_nax2.suite.testNarrowVsStock();
}

test "qmv_nax2 narrow: row tiling holds across and past a 16-row block" {
    try tnx.qmv_nax2.suite.testNarrowRowTiling();
}

test "qmv_nax2 narrow: the half dequant is bit-identical to the f32 dequant" {
    try tnx.qmv_nax2.suite.testHalfDequantBits();
}
