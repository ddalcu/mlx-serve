// A conditioned layer's residual is also the input of the next RMSNorm.
// Round each operation as in the separate BF16 kernels, including the
// unweighted RMSNorm value. A threadgroup reduces one 3072-wide row.
const uint c = thread_position_in_threadgroup.x * 4;
const uint base = thread_position_in_grid.y * 3072 + c;
const uint lane = thread_index_in_simdgroup;
threadgroup float partial[24];
float x[4], sum = 0;
for (uint j = 0; j < 4; ++j) {
    #ifdef PLAIN
    bfloat step = update[base+j];
    #else
    bfloat step = gate[c+j] * update[base+j];
    #endif
    bfloat value = residual[base+j] + step;
    next_residual[base+j] = value;
    x[j] = float(value);
    sum += x[j] * x[j];
}
sum = simd_sum(sum);
if (lane == 0) partial[simdgroup_index_in_threadgroup] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = simd_sum(lane < 24 ? partial[lane] : 0.0f);
float inv = metal::precise::rsqrt(total / 3072.0f + 1e-5f);
for (uint j = 0; j < 4; ++j) {
    bfloat v = norm[c+j] * bfloat(x[j] * inv);
    #ifdef PLAIN
    conditioned[base+j] = v;
    #else
    bfloat scaled = scale[c+j] * v;
    conditioned[base+j] = scaled + shift[c+j];
    #endif
}
