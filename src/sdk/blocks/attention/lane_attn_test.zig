//! TurboNAX's `lane_attn` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "lane_attn: every window row equals the one-row step at its position, and matches MLX's sdpa" {
    try tnx.lane_attn.suite.testWindowRowsEqualOneRow();
}

test "lane_attn: a tree node equals the one-row step over its own path's keys" {
    try tnx.lane_attn.suite.testTreeNodeEqualsPath();
}
