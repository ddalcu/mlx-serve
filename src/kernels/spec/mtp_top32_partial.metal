constexpr uint REAL_COUNT = (uint)RC;
constexpr uint TG_SIZE    = 256;
constexpr uint STRIDE     = 64u * 256u;
constexpr uint PER_THREAD = (REAL_COUNT + STRIDE - 1u) / STRIDE;
constexpr uint TOPK       = (uint)KV;

static_assert(TOPK >= 1u && TOPK <= 32u, "TOPK out of range");

uint tile = threadgroup_position_in_grid.x;
uint row  = threadgroup_position_in_grid.y;
uint tid  = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg   = simdgroup_index_in_threadgroup;

size_t row_off  = size_t(row) * REAL_COUNT;
size_t cand_off = size_t(row) * (64u * TOPK);

uint ord[PER_THREAD];
#pragma unroll
for (uint t = 0; t < PER_THREAD; ++t) {
    uint i = tile * TG_SIZE + tid + t * STRIDE;
    // Zero marks an empty slot. Masked values keep their index tie-break below every finite score.
    uint score = 0;
    if (i < REAL_COUNT) {
        float v = float(logits[row_off + i]);
        score = SKIP_NAN ? max(1u, msv_top32_ordinal_nonan(v)) : msv_top32_ordinal(v);
    }
    ord[t] = score;
}

uint2 a = uint2(0);
for (uint r = 0; r < TOPK; ++r) {
    uint best = 0;
    #pragma unroll
    for (uint t = 0; t < PER_THREAD; ++t) best = max(best, ord[t]);
    uint mo = simd_max(best);
    // Greedy argmax prefers the first occurrence. Shortlists prefer later ids.
    constexpr bool FIRST = TOPK == 1 && !SKIP_NAN;
    uint pos = 0;
    #pragma unroll
    for (uint t = 0; t < PER_THREAD; ++t) {
        uint idx = FIRST ? PER_THREAD - 1u - t : t;
        if (ord[idx] == mo) pos = idx;
    }
    uint id = tile * TG_SIZE + tid + pos * STRIDE;
    uint mi = simd_max(best == mo ? (FIRST ? ~id : id) : 0u);
    #pragma unroll
    for (uint t = 0; t < PER_THREAD; ++t) if (TOPK > 1 && mi == tile * TG_SIZE + tid + t * STRIDE) ord[t] = 0;
    if (lane == r) a = uint2(mo == 1 ? 0u : mo, mi);
}
threadgroup uint2 lists[256];
a = msv_top_finish<TOPK>(a, lists, sg, lane);
if (sg == 0 && lane < TOPK) {
    cand_ord[cand_off + tile * TOPK + lane] = a.x;
    cand_idx[cand_off + tile * TOPK + lane] = a.y;
}
