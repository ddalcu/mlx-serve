// Rows rows[0]..rows[1] of SDPA's bf16 x [1, H, S, 128] as MXFP8 rows [L, K] with the heads merged.
const int i = blockIdx.x * 256 + threadIdx.x, B = K_ / 32, L = rows[1] - rows[0];
const int row = i / B, b = i % B;
if (row >= L) return;
const auto* src = x + ((size_t)(b / 4) * x_shape[2] + rows[0] + row) * 128 + b % 4 * 32;
__nv_bfloat16 v[32];
#pragma unroll
for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(v)[j] = reinterpret_cast<const uint4*>(src)[j];
unsigned u[8];
qs[i] = fp8g::quantize32(v, u);
auto* o = reinterpret_cast<uint4*>(q) + (size_t)i * 2;
o[0] = make_uint4(u[0], u[1], u[2], u[3]);
o[1] = make_uint4(u[4], u[5], u[6], u[7]);
