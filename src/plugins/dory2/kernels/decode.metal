// One value head owns 32 state rows. The first 88 threads convolve its
// K0/K1/K2/Q and V0/V1/V2. Twelve heads share K/Q, with one history writer.
constexpr uint C = 11264;
const uint head = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.y * 32 + lane;
threadgroup bfloat4 taps[88];
threadgroup float factors[4];
if (tid < 88) {
    const uint channel = tid < 64 ? 9216 + (tid/16)*512 + (head/12)*64 + (tid%16)*4
                                 : ((tid-64)/8)*3072 + head*32 + (tid%8)*4;
    const uint c = channel/4;
    const device bfloat4 *prev = (const device bfloat4*)history;
    bfloat4 input = ((const device bfloat4*)packed)[c];
    float4 acc = float4(0);
    for (uint k = 0; k < 4; ++k) {
        bfloat4 x = k < 3 ? prev[k*(C/4)+c] : input;
        for (uint j = 0; j < 4; ++j) acc[j] += float(x[j])*float(weights[4*(channel+j)+k]);
    }
    if (tid >= 64 || head%12 == 0) {
        device bfloat4 *hist = (device bfloat4*)next_history;
        hist[c] = prev[C/4+c];
        hist[C/4+c] = prev[C/2+c];
        hist[C/2+c] = input;
    }
    bfloat4 act;
    float sum = 0;
    for (uint j = 0; j < 4; ++j) {
        bfloat u = bfloat(acc[j]);
        act[j] = u * sigtab[as_type<ushort>(u)];
        sum += float(act[j])*float(act[j]);
    }
    if (tid < 64) {
        float lo = simd_sum(lane < 16 ? sum : 0.0f);
        float hi = simd_sum(lane >= 16 ? sum : 0.0f);
        float inv = metal::precise::rsqrt((lane < 16 ? lo : hi)/64.0f + 1e-6f/64.0f);
        act = bfloat4(float4(act)*inv) * (tid < 48 ? bfloat(0.125f) : bfloat(0.015625f));
    }
    taps[tid] = act;
}
if (tid == 0) {
    float x = float(packed[14336+head]) + float(dt[head]);
    float e = metal::exp(-metal::abs(x));
    float plus = 1.0f + e;
    float sp = metal::max(x,0.0f) + (plus == 1.0f ? e : e * (metal::log(plus)/(plus-1.0f)));
    factors[0] = metal::precise::exp(-metal::precise::exp(float(log_a[head])) * sp);
}
if (tid < 3) factors[tid+1] = float(sigtab[as_type<ushort>(packed[14432+tid*96+head])]);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint first = thread_position_in_threadgroup.y * ROWS;
const uint base = (head*32+first)*32+lane;
float2 s[ROWS];
for (uint i = 0; i < ROWS; ++i) s[i] = ((device const float2*)prior)[base+32*i]*factors[0];
const threadgroup bfloat2 *vec = (const threadgroup bfloat2*)taps;
const threadgroup bfloat *vals = (const threadgroup bfloat*)(taps+64);
#pragma unroll
for (uint u = 0; u < 3; ++u) {
    float2 kp = float2(vec[32*u+lane]);
    for (uint i = 0; i < ROWS; ++i) {
        float dot = s[i].x*kp.x;
        dot += s[i].y*kp.y;
        float delta = (float(vals[32*u+first+i])-simd_sum(dot))*factors[u+1];
        s[i] += kp*delta;
    }
}
float2 q = float2(vec[96+lane]);
for (uint i = 0; i < ROWS; ++i) {
    float y = s[i].x*q.x;
    y += s[i].y*q.y;
    y = simd_sum(y);
    if (lane == 0) result[head*32+first+i] = bfloat(y);
    ((device float2*)updated)[base+32*i] = s[i];
}
