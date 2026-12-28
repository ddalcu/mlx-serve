// w * norm(x) + b of f32 or bf16 rows [L, K], straight to MXFP8: RMSNorm (eps RMS_ millionths) with RMS_, else LayerNorm (1e-6). One row per block; a thread owns whole 32-column scales.
// With MODS_ row r takes row mod[r] of w and b [MODS, K].
constexpr int B = K_ / 32, G = (B + 127) / 128;
const int t = threadIdx.x;
const auto* row = x + (size_t)blockIdx.x * K_;
const size_t m = MODS_ ? (size_t)mod[blockIdx.x] * K_ : 0;
__shared__ float part[4];
auto total = [&](float a) {
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (!(t & 31)) part[t >> 5] = a;
  __syncthreads();
  a = part[0] + part[1] + part[2] + part[3];
  __syncthreads();
  return a;
};
float v[G][32], sum = 0, sq = 0;
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    const int c = (g * 128 + t) * 8 + i / 4;
    const float4 f = c < K_ / 4 ? fp8g::load4(row + c * 4) : make_float4(0, 0, 0, 0);
    v[g][i] = f.x, v[g][i + 1] = f.y, v[g][i + 2] = f.z, v[g][i + 3] = f.w;
    sum += f.x + f.y + f.z + f.w;
  }
const float mean = RMS_ ? 0.0f : total(sum) / K_;
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[g][i] -= mean;
    if (g * 128 + t < B) sq += v[g][i] * v[g][i];
  }
const float inv = rsqrtf(total(sq) / K_ + (RMS_ ? RMS_ * 1e-6f : 1e-6f));
#pragma unroll
for (int g = 0; g < G; ++g) {
  const int s = g * 128 + t;
  if (s >= B) break;
#pragma unroll
  for (int i = 0; i < 32; ++i) v[g][i] = w[m + s * 32 + i] * (v[g][i] * inv) + b[m + s * 32 + i];
  unsigned u[8];
  qs[(size_t)blockIdx.x * B + s] = fp8g::quantize32(v[g], u);
  auto* o = reinterpret_cast<uint4*>(q + (size_t)blockIdx.x * K_ + s * 32);
  o[0] = make_uint4(u[0], u[1], u[2], u[3]);
  o[1] = make_uint4(u[4], u[5], u[6], u[7]);
}
