// CUDA twin of gdn_normgate.metal: rms_norm(y) * gate(z), one warp a (row, head), four channels a lane.
const unsigned lane = threadIdx.x;
const unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
const unsigned head = blockIdx.z;
const size_t base = ((size_t)row * HV + head) * DV + lane * 4;
float xs[4];
float sumsq = 0.0f;
#pragma unroll
for (unsigned i = 0; i < 4; ++i) {
    xs[i] = (float)y[base + i];
    sumsq += xs[i] * xs[i];
}
sumsq = gdn_warp_sum(sumsq);
const float inv = rsqrtf(sumsq / (float)DV + eps[0]);
const size_t zbase = (size_t)row * ZSTRIDE + ZOFF + head * DV + lane * 4;
#pragma unroll
for (unsigned i = 0; i < 4; ++i) {
    const float normed = gdn_r<T>((float)norm_w[lane * 4 + i] * gdn_r<T>(xs[i] * inv));
    const float zv = (float)z[zbase + i];
    const float sig = gdn_sigmoid<T>(zv);
    out[base + i] = (T)(SWISH ? gdn_r<T>(zv * sig) * normed : normed * sig);
}
