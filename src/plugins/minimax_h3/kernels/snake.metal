#pragma clang fp contract(off)
// Each pair (2j-1, 2j) of the stride-two transpose convolution shares six
// input samples. Keep 32 pairs and the five needed by the low-pass halo.
threadgroup float2 pairs[37 * 8];
const int L = x_shape[1], C = x_shape[2];
const int lane = int(thread_index_in_threadgroup);
const int t = int(threadgroup_position_in_grid.x) * 32;
const int ch = int(threadgroup_position_in_grid.y) * 8 + lane % 8;
const int base = int(threadgroup_position_in_grid.z) * L * C + ch;
const float a = metal::precise::exp(alpha[ch]);
const float inv = 1.0f / (metal::precise::exp(beta[ch]) + 1.0e-9f);
for (int p = lane; p < 37 * 8; p += 256) {
    const int j = clamp(t + p / 8 - 2, 0, L);
    float2 v = 0;
    for (int i = 0; i < 6; ++i) {
        float sample = x[base + clamp(j + 2 - i, 0, L - 1) * C];
        v = fma(float2(sample), float2(up[2*i], up[2*i+1]), v);
    }
    v *= 2.0f;
    float2 sn = metal::precise::sin(v * a);
    float2 z = v + (sn * sn) * inv;
    pairs[p] = j == 0 ? z.yy : (j == L ? z.xx : z);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int out_t = t + lane / 8;
if (out_t >= L) return;
float sum = 0;
for (int i = 0; i < 6; ++i) {
    const float2 z = pairs[lane + 8 * i];
    sum = fma(z.x, down[2*i], sum);
    sum = fma(z.y, down[2*i+1], sum);
}
y[base + out_t * C] = sum;
