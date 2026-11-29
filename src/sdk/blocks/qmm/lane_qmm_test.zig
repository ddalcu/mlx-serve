//! TurboNAX's `lane_qmm` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "lane_qmm: prompt-width calls on a tiled weight leave the plan caches at their lane-width size" {
    try tnx.lane_qmm.suite.testPromptWidthPlanCaches();
}

test "lane_qmm: every row of an R-row call equals its one-row call bit for bit up to 128 rows, at 4, 5, 6 and 8 bits, tiled in place or not, and the product is the fp32 one" {
    try tnx.lane_qmm.suite.testRowsEqualOneRow();
}

test "lane_qmm: past 128 rows a weight tiled in place gives MLX's qmm bits at 4, 5, 6 and 8 bits, whole and for every row view" {
    try tnx.lane_qmm.suite.testPrefillMlxBits();
}

test "lane_qmm: int8 prefill on a tiled weight is the int8 activation's fp32 product at 4, 6 and 8 bits and both column tiles, whole and for every row view; 5 bits keeps the fp prefill's bits" {
    try tnx.lane_qmm.suite.testInt8Prefill();
}

test "lane_qmm: releasing one model's tiled weights keeps another's" {
    try tnx.lane_qmm.suite.testReleaseKeepsOthers();
}
