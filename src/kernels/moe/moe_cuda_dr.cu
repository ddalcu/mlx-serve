using namespace mlx::core::cu;
constexpr int DPB = 32 / TOPK;
const int b = blockIdx.y;
__shared__ T part[32];
#ifdef MSV_AFFINE4
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
// Each warp handles four dots. Interleave them so a top-8 warp reuses one expert's activation.
#pragma unroll
for (int j = 0; j < 4; ++j) {
  const int grp = (threadIdx.x >> 5) + j * 8;
  const int d = blockIdx.x * DPB + grp / TOPK;
  if (grp < DPB * TOPK && d < D) {
    const int pair = b * TOPK + grp % TOPK;
    const int64_t row = (int64_t)inds[pair] * D + d;
    const T v = q4_dot<I, DG>(warp, act + (long)pair * I, dw, ds, db, row);
    if ((threadIdx.x & 31) == 0) part[grp] = Multiply{}(v, scores[pair]);
  }
}
#else
constexpr int BITS = FMT == 1 ? 8 : 4;
constexpr int GROUP = FMT == 3 ? 16 : 32;
constexpr int CH = I * BITS / 128;
const int grp = threadIdx.x >> 3;
const int l = threadIdx.x & 7;
const int dl = grp / TOPK;
const int k = grp % TOPK;
const int d = blockIdx.x * DPB + dl;
float acc = 0.f;
if (dl < DPB && d < D) {
  const uint32_t e = inds[b * TOPK + k];
  const long row = (long)e * D + d;
  const uint4* wp = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(dw) + row * (I * BITS / 8));
  row_dot_lane<FMT, 1>(wp, ds + row * (I / GROUP), act + (long)(b * TOPK + k) * I, 0, 1, CH, l, 8, &acc);
}
for (int off = 4; off > 0; off /= 2) acc += __shfl_xor_sync(0xffffffff, acc, off);
if (l == 0) part[grp] = Multiply{}(static_cast<T>(acc), scores[b * TOPK + k]);
#endif
__syncthreads();
const int dd = blockIdx.x * DPB + (int)threadIdx.x;
if ((int)threadIdx.x < DPB && dd < D) {
  // MLX reduces in router order, rounding each addition back to T.
  const T* terms = part + threadIdx.x * TOPK;
  T sum = TOPK == 1 ? terms[0] : T(0.f);
  #pragma unroll
  for (int j = TOPK == 1 ? 1 : 0; j < TOPK; ++j) sum = T(float(sum) + float(terms[j]));
  const long index = (long)b * D + dd;
#ifdef MSV_AFFINE4
  if (SHARED) {
    const T gated = Multiply{}(moe_sigmoid(logit[b], sigtab), sd[index]);
    sum = T(float(sum) + float(gated));
  }
#endif
  y[index] = sum;
}
