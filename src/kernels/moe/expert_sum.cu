// The MoE tail on CUDA: out = sum_k(down[k] * score[k]) (+ sigmoid(gate_logit) * shared) in one launch, where the
// op chain spends a multiply, a reduce, a sigmoid, a multiply and an add. Every step rounds to T as its op does;
// the sigmoid comes from `sigtab` (MLX's own, every 16-bit pattern). One thread per (row, column).
const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= (unsigned)NR * (unsigned)D) return;
const unsigned row = i / (unsigned)D;
float tot = 0.0f;
for (int k = 0; k < NK; ++k) {
    const float p = (float)(T)((float)down[((size_t)row * NK + k) * D + (i % (unsigned)D)] * (float)scores[(size_t)row * NK + k]);
    tot = (float)(T)(tot + p);
}
T es = (T)tot;
if (SHARED) {
    const T gl = glogit[row];
    unsigned short bits;
    memcpy(&bits, &gl, 2);
    const T gated = (T)((float)sigtab[bits] * (float)shared[i]);
    es = (T)((float)es + (float)gated);
}
out[i] = es;
