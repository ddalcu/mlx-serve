// A SIMD group produces one channel for up to eight consecutive tokens.
// Share the uint2 load, without changing the serial matvec's dot order.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.y;
const uint n = w_shape[0];
const uint rows = x_shape[1];
const uint start = threadgroup_position_in_grid.x * B;
float totals[B] = {};
for (uint j = lane*8; j < K; j += 256) {
    uint2 raw = ((const device uint2*)w)[(row*K+j)/8];
    uchar4 lo = as_type<uchar4>(raw.x), hi = as_type<uchar4>(raw.y);
    float sc = float(scales[(row*K+j)/64]), bi = float(biases[(row*K+j)/64]);
    #pragma unroll
    for (uint b = 0; b < B; ++b) {
        const uint t = min(start+b,rows-1);
        const device bfloat4* p = (const device bfloat4*)(x+t*K+j);
        float4 a = float4(p[0]), c = float4(p[1]);
        float sum = 0, acc = 0;
        for (uint i = 0; i < 4; ++i) { sum += a[i]; acc += a[i]*lo[i]; }
        for (uint i = 0; i < 4; ++i) { sum += c[i]; acc += c[i]*hi[i]; }
        totals[b] += sc*acc + sum*bi;
    }
}
for (uint b = 0; b < B; ++b) {
    float val = simd_sum(totals[b]);
    if (lane == 0 && start+b < rows) {
        const uint index = (start+b)*n+row;
        bfloat value = bfloat(val);
        if constexpr (OP == 1) value *= side[row];
        if constexpr (OP == 2) value += side[index];
        if constexpr (OP == 3) value = value > 0 ? value * value : bfloat(0);
        y[index] = value;
    }
}
