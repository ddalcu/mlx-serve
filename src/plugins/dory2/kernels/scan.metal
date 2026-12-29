// Single-row scan for short inputs and rollback capture.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.y * ROWS;
const uint head = row / 32;
const uint key = (head / 12) * 32 + lane;
const uint base = row * 32 + lane;
const device bfloat2 *vec = (const device bfloat2*)vkq;
float2 s[ROWS];
for (uint i = 0; i < ROWS; ++i) s[i] = ((device const float2*)prior)[base + 32*i];
#pragma unroll 2
for (uint t = 0; t < uint(vkq_shape[1]); ++t) {
    const uint offset = t*11264;
    const uint g = t*384+head;
    for (uint i = 0; i < ROWS; ++i) s[i] *= gates[g];
    #pragma unroll
    for (uint u = 0; u < 3; ++u) {
        float2 kp = float2(vec[offset/2+4608+256*u+key]);
        for (uint i = 0; i < ROWS; ++i) {
            float dot = s[i].x*kp.x;
            dot += s[i].y*kp.y;
            float delta = (float(vkq[offset+3072*u+row+i])-simd_sum(dot))*gates[g+96+96*u];
            s[i] += kp*delta;
        }
    }
    float2 q = float2(vec[offset/2+5376+key]);
    for (uint i = 0; i < ROWS; ++i) {
        #ifdef CAPTURE
        ((device float2*)states)[t*98304 + base + 32*i] = s[i];
        #endif
        float y = s[i].x*q.x;
        y += s[i].y*q.y;
        y = simd_sum(y);
        if (lane == 0) result[t*3072+row+i] = bfloat(y);
    }
}
for (uint i = 0; i < ROWS; ++i) ((device float2*)updated)[base + 32*i] = s[i];
