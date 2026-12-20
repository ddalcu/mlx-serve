const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= x_shape[0] * x_shape[1] * (D / 2)) return;
const int row = i / (D / 2);
const int j = i % (D / 2);
const int p = row * D + j;
if (j < HALF) {
    // A wide reciprocal rounds j/HALF once to float, even for an odd factor
    // in the span, without a device division helper.
    constexpr double inv = 1.0 / HALF;
    const float d = __double2float_rn(double(j) * inv);
    const float theta = float(pos[row / x_shape[1]]) * exp2(-d * __int_as_float(LOG_BASE));
    const float c = cos(theta), s = sin(theta);
    const float a = float(x[p]), b = float(x[p + HALF]);
    // Match the two contractions of the CUDA scalar-offset rotation.
    out[p] = __fmaf_rn(a, c, -__fmul_rn(b, s));
    out[p + HALF] = __fmaf_rn(b, c, __fmul_rn(a, s));
} else {
    out[p + HALF] = x[p + HALF];
    out[p + D / 2] = x[p + D / 2];
}
