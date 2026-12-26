// Rows from a single projection: V[3,96,32], K[3,8,64], Q[8,64], Z[3072], A[96], B[3,96].
// Each SIMD group convolves two 64-wide heads. Four adjacent channels
// per lane preserve the reduction order of MLX RMSNorm.
constexpr uint C = 11264, W = 14720;
const uint start = thread_position_in_grid.y * TILE;
const uint lane = thread_index_in_simdgroup;
const uint block = thread_position_in_grid.x / 32;
const uint channel = block * 128 + lane * 4;
const uint n = packed_shape[1];
// Slide the four convolution taps over the tile. Each following token
// needs just one new input, and the weights stay in registers.
float4 wt[4];
for (uint i = 0; i < 4; ++i) wt[i] = float4(((const device bfloat4*)weights)[channel+i]);
bfloat4 ring[4];
for (uint i = 0; i < 3; ++i) {
    uint r = start+i;
    ring[i] = r < 3 ? ((device const bfloat4*)history)[(r*C+channel)/4]
                    : ((device const bfloat4*)packed)[((r-3)*W+channel)/4];
}
#pragma unroll
for (uint j0 = 0; j0 < TILE; ++j0) {
    uint t = start+j0;
    if (t >= n) break;
    bfloat activated[4];
    float sum = 0;
    ring[3] = ((device const bfloat4*)packed)[(t*W+channel)/4];
    float4 acc = float4(0);
    for (uint k = 0; k < 4; ++k)
        for (uint j = 0; j < 4; ++j) acc[j] += float(ring[k][j])*wt[j][k];
    for (uint k = 0; k < 3; ++k) ring[k] = ring[k+1];
    for (uint j = 0; j < 4; ++j) {
        uint c = channel + j;
        bfloat u = bfloat(acc[j]);
        activated[j] = u * sigtab[as_type<ushort>(u)];
        sum += float(activated[j]) * float(activated[j]);
        if (t + 3 >= n) next_history[(t+3-n)*C+c] = packed[t*W+c];
        if (t == 0 && n < 3) {
            for (uint r = 0; r < 3-n; ++r) next_history[r*C+c] = history[(n+r)*C+c];
        }
    }
    if (block >= 72) {
        // The two half-warps represent independent heads. Reduce each 16-lane dot.
        float lo = simd_sum(lane < 16 ? sum : 0.0f);
        float hi = simd_sum(lane >= 16 ? sum : 0.0f);
        float inv = metal::precise::rsqrt((lane < 16 ? lo : hi) / 64.0f + 1e-6f / 64.0f);
        bfloat scale = block < 84 ? bfloat(0.125f) : bfloat(0.015625f);
        for (uint j = 0; j < 4; ++j) activated[j] = bfloat(float(activated[j])*inv)*scale;
    }
    for (uint j = 0; j < 4; ++j) vkq[t*C+channel+j] = activated[j];
    const uint h = thread_position_in_grid.x;
    if (h < 96) {
        float x = float(packed[t*W+14336+h]) + float(dt[h]);
        float e = metal::exp(-metal::abs(x));
        float plus = 1.0f + e;
        float sp = metal::max(x,0.0f) + (plus == 1.0f ? e : e * (metal::log(plus) / (plus-1.0f)));
        gates[t*384+h] = metal::precise::exp(-metal::precise::exp(float(log_a[h])) * sp);
    }
    if (h < 288) gates[t*384+96+h] = float(sigtab[as_type<ushort>(packed[t*W+14432+h])]);
}
