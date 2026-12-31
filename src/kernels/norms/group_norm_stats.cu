// group_norm_stats.metal on CUDA: blocks of 256 threads, each over PIX pixels of one image of X [B, H, W, C]; a thread
// owns 4 adjacent channels. Per group, the sums of x - PV and of its square go to OP [B, NCH, GROUPS, 2].
__shared__ float red[2][256];
const int C = X_shape[3];
const int HW = X_shape[1] * X_shape[2];
const int cg = C / GROUPS;
const int tpp = C / 4;
const int rows = 256 / tpp;
const int lid = threadIdx.x;
const int nch = (HW + PIX - 1) / PIX;
const int col = lid % tpp, r0 = lid / tpp;
const int chunk = blockIdx.x, b = blockIdx.y;
float s1 = 0.0f, s2 = 0.0f;
if (r0 < rows) {
  const auto* xb = X + (size_t)b * HW * C + col * 4;
  const float pivot = PV[b * GROUPS + col * 4 / cg];
  const int p1 = min(HW, (chunk + 1) * PIX);
  for (int p = chunk * PIX + r0; p < p1; p += rows) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = static_cast<float>(xb[(size_t)p * C + i]) - pivot;
      s1 += v;
      s2 += v * v;
    }
  }
}
red[0][lid] = s1;
red[1][lid] = s2;
__syncthreads();
if (lid < GROUPS) {
  float a = 0.0f, q = 0.0f;
  const int q4 = cg / 4;
  for (int rr = 0; rr < rows; ++rr)
    for (int cc = lid * q4; cc < (lid + 1) * q4; ++cc) {
      a += red[0][rr * tpp + cc];
      q += red[1][rr * tpp + cc];
    }
  const size_t at = (((size_t)b * nch + chunk) * GROUPS + lid) * 2;
  OP[at] = a;
  OP[at + 1] = q;
}
