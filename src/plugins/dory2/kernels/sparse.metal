// Read four weights only when their ReLU² inputs contain a nonzero value.
// One group handles 32 outputs. The scratch transpose restores the exact
// per-output SIMD reduction of the row-major affine matvec.
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y*32 + lane;
// Group outputs in tiles of 128 to keep consecutive active columns nearby.
const uint col = (row/128)*3072*128 + row%128;
const uint meta = (row/128)*192*128 + row%128;
const uint part = simdgroup_index_in_threadgroup;
const device bfloat4* vec = (const device bfloat4*)x;
threadgroup float scratch[32*33];
float total = 0;
#pragma unroll 2
for (uint j = part*8; j < 12288; j += 256) {
    float sum = 0, a = 0;
    bfloat4 lo = vec[j/4], hi = vec[j/4+1];
    bool nz0 = any(as_type<uint2>(lo) != 0), nz1 = any(as_type<uint2>(hi) != 0);
    if (!nz0 && !nz1) continue;
    if (nz0) {
        uchar4 code = as_type<uchar4>(w[j/4*128+col]);
        for (uint i = 0; i < 4; ++i) { sum += float(lo[i]); a += float(lo[i])*code[i]; }
    }
    if (nz1) {
        uchar4 code = as_type<uchar4>(w[(j/4+1)*128+col]);
        for (uint i = 0; i < 4; ++i) { sum += float(hi[i]); a += float(hi[i])*code[i]; }
    }
    float2 pair = float2(((device const bfloat2*)sb)[(j/64)*128+meta]);
    total += pair.x*a + pair.y*sum;
}
scratch[33*lane+part] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
float v = simd_sum(scratch[33*part+lane]);
if (lane == 0) y[threadgroup_position_in_grid.y*32+part] = bfloat(v);
