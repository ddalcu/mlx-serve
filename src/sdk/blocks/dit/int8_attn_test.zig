//! TurboNAX's `int8_attn` tests (its moved correctness tests) in mlx-serve's test binary, under their old names.

const tnx = @import("turbonax");

test "int8 attention equals sdpa within quantization error (GQA, ragged length)" {
    try tnx.int8_attn.suite.testGqaRagged();
}

test "int8 attention equals sdpa within quantization error (MHA, whole blocks)" {
    try tnx.int8_attn.suite.testMhaWholeBlocks();
}

test "int8 attention equals sdpa within quantization error (fewer queries than keys)" {
    try tnx.int8_attn.suite.testFewerQueries();
}

test "int8 attention reads a v wider than q (a LoRA-adapted v_proj comes out f32) as the same values" {
    try tnx.int8_attn.suite.testWideV();
}

test "int8 attention heads: a batch of f16 rows equals sdpa row for row, in sdpa's layout and dtype" {
    try tnx.int8_attn.suite.testHeadsBatch();
}

test "int8 attention declines where the matrix unit is absent, so a default-on machine without NAX keeps sdpa" {
    try tnx.int8_attn.suite.testDeclinesWithoutNax();
}
