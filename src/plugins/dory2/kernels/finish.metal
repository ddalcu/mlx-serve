// Dory gates before grouped RMSNorm. One group of 384 channels per threadgroup.
const uint t = thread_position_in_grid.y;
const uint h = threadgroup_position_in_grid.x;
const uint c = h*384 + thread_position_in_threadgroup.x*4;
const uint lane = thread_index_in_simdgroup;
threadgroup float sums[3];
float a[4], sum = 0;
for (uint j = 0; j < 4; ++j) {
    float z = float(packed[t*14720+11264+c+j]);
    float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    float silu = z * (z < 0 ? p : 1.0f-p);
    a[j] = float(result[t*3072+c+j])*silu;
    sum += a[j]*a[j];
}
sum = simd_sum(sum);
if (lane == 0) sums[simdgroup_index_in_threadgroup] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = simd_sum(lane < 3 ? sums[lane] : 0.0f);
float inv = metal::precise::rsqrt(total / 384.0f + 1e-5f);
for (uint j = 0; j < 4; ++j)
    output_data[t*3072+c+j] = bfloat((a[j]*inv)*float(norm[c+j]));
