// Each (32-row block, expert) run has a unique key: block + sorted expert id.
// The gaps cost only a binary search; no CPU readback or padded activation buffer.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x * 64u;
const uint rows = uint(ids_shape[0]);
uint lo = 0, hi = rows;
while (lo < hi) {
    const uint mid = (lo + hi) / 2u;
    if (mid / 32u + ids[mid] < tile) lo = mid + 1u;
    else hi = mid;
}
if (lo == rows || lo / 32u + ids[lo] != tile) return;
const uint expert = ids[lo];
// Align tiles to the expert start so only the final tile of each run has inactive rows.
uint first = 0, last = lo;
while (first < last) {
    const uint mid = (first + last) / 2u;
    if (ids[mid] < expert) first = mid + 1u;
    else last = mid;
}
lo = first + (lo / 32u - first / 32u) * 32u;
if (lo >= rows || ids[lo] != expert) return;
const uint row = tid / 4u;
const uint r = lo + row;
const bool live = r < rows && ids[r] == expert;
const uint xr = live ? (MAPPED ? rowmap[r] : r) : 0u;
// Sorted expert runs are contiguous; only the first row in a simdgroup needs checking.
const uint start = lo + sg * 8u;
const bool sg_live = start < rows && ids[start] == expert;
const size_t tile_base = (size_t(expert) * N + col) * K;
const uint wk = (tid & 7u) * 8u;
const uint xk = (tid & 3u) * 16u;
threadgroup T a[32][64];
threadgroup T b[64][64];
simdgroup_float8x8 acc[8];
#pragma clang loop unroll(full)
for (uint j = 0; j < 8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (uint kb = 0; kb < uint(K); kb += 64u) {
    const device T* src = x + size_t(xr) * K + kb + xk;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i += 4)
        *(threadgroup vec<T,4>*)(&a[row][xk+i]) = *(const device vec<T,4>*)(src+i);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint c = tid / 8u + j * 16u;
        const uint off = c * K + kb + wk;
        const uint q = w[tile_base / 8u + off / 8u];
        const uint e = scales[tile_base / 32u + off / 32u];
        const float scale = as_type<float>(e == 0u ? 0x400000u : e == 255u ? 0x7fc00000u : e << 23);
        // Decode eight E2M1 values in parallel. Undo the half exponent bias exactly
        // before applying the E8M0 scale in float (including its special values).
        const uint even = ((q & 0x07070707u) << 1) | ((q & 0x08080808u) << 4);
        const uint odd = ((q & 0x70707070u) >> 3) | (q & 0x80808080u);
        const uint2 lo4 = uint2(even << 8, even) & 0xff00ff00u;
        const uint2 hi4 = uint2(odd << 8, odd) & 0xff00ff00u;
        const vec<T,4> ev = vec<T,4>(float4(as_type<half4>(lo4) * half(16384.0f)) * scale);
        const vec<T,4> od = vec<T,4>(float4(as_type<half4>(hi4) * half(16384.0f)) * scale);
        *(threadgroup vec<T,4>*)(&b[c][wk]) = vec<T,4>(ev.x, od.x, ev.z, od.z);
        *(threadgroup vec<T,4>*)(&b[c][wk+4]) = vec<T,4>(ev.y, od.y, ev.w, od.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_live) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 64; i += 8) {
            simdgroup_matrix<T,8,8> lhs, rhs;
            simdgroup_load(lhs, &a[sg*8][i], 64);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                simdgroup_load(rhs, &b[j*8][i], 64, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[j], lhs, rhs, acc[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float* buf = (threadgroup float*)(&b[0][0]);
#pragma clang loop unroll(full)
for (uint j = 0; j < 8; ++j) simdgroup_store(acc[j], buf + sg*512 + j*8, 64);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (live) {
    const uint c = (tid & 3u) * 16u;
    for (uint i = 0; i < 16; ++i) y[size_t(r)*N + col+c+i] = T(buf[row*64+c+i]);
}
