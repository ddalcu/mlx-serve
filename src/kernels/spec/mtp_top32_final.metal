constexpr uint TOPK = uint(KV);
uint row = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
size_t offset = size_t(row) * 64 * TOPK + sg * TOPK + lane;

uint2 a = uint2(0);
for (uint i = 0; i < 8; ++i) {
    size_t p = offset + i * 8 * TOPK;
    uint2 b = lane < TOPK ? uint2(cand_ord[p], cand_idx[p]) : uint2(0);
    a = i == 0 ? b : msv_top_merge<TOPK>(a, b, lane);
}
threadgroup uint2 lists[256];
a = msv_top_finish<TOPK>(a, lists, sg, lane);
if (sg == 0 && lane < TOPK) { TOP32_EMIT(row, lane, a.x, a.y); }
