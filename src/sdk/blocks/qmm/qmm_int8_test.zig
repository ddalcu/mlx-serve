//! TurboNAX's `qmm_int8` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "qmm_int8: error stays within a small multiple of stock at prompt width" {
    try tnx.qmm_int8.suite.testErrorVsStock();
}

test "qmm_int8: a failing kernel test leaves no latch for the next test" {
    try tnx.qmm_int8.suite.testNoLatchLeft();
}

test "qmm_int8: a width that is not a whole tile keeps the bar (GDN b/a projections)" {
    try tnx.qmm_int8.suite.testWidthEdge();
}

test "qmm_int8: a row count that is not a whole tile keeps the bar" {
    try tnx.qmm_int8.suite.testRowsEdge();
}

test "qmm_int8: sibling projections of one activation quantize it once" {
    try tnx.qmm_int8.suite.testQuantizeOnce();
}

test "qmm_int8: a CPU-stream call declines" {
    try tnx.qmm_int8.suite.testCpuStreamDeclines();
}

test "qmm_int8: declines below its row floor" {
    try tnx.qmm_int8.suite.testRowFloor();
}

test "qmm_int8: the fused rotation equals rotating first, bit for bit" {
    try tnx.qmm_int8.suite.testFusedRotationBits();
}

test "qmm_int8: a fresh cache derives its own constants for a reused weight handle" {
    try tnx.qmm_int8.suite.testFreshCacheConstants();
}
