const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
const unsigned h = r_shape[3];
if (i >= r_shape[0] * r_shape[1] * h) return;
const unsigned row = i / h;
const float update = float(u[i]);
#pragma unroll
for (int s = 0; s < STREAMS; ++s) {
    const size_t j = i + (size_t(row) * (STREAMS - 1) + s) * h;
    // The ops chain stores both products in F32 before adding.
    out[j] = __fadd_rn(__fmul_rn(float(r[j]), ret[s]), __fmul_rn(update, weight[s]));
}
