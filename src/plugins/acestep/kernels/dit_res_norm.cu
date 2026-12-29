// The CUDA twin of dit_res_norm.metal: h_out = h + x (* gate from gate_tbl + proj), y = rmsNorm(h_out) (+ AdaLN mod).
const int D = x_shape[2];
const int row = blockIdx.y;
const int tid = threadIdx.x;
const size_t row_off = (size_t)row * (size_t)D;
const size_t gt_off = (size_t)GATE_SLOT * (size_t)D;
float vals[MAX_IT][4];
float ss = 0.0f;
#pragma unroll
for (int it = 0; it < MAX_IT; ++it) {
  const int c = (tid + it * TG) * 4;
  if (c < D) {
    for (int i = 0; i < 4; ++i) {
      const size_t o = row_off + c + i;
      float xv = static_cast<float>(x[o]);
      if (HAS_GATE) {
        const float gate = static_cast<float>(static_cast<T>(static_cast<float>(gate_tbl[gt_off + c + i]) + static_cast<float>(proj[gt_off + c + i])));
        xv = static_cast<float>(static_cast<T>(xv * gate));
      }
      const T sv = static_cast<T>(static_cast<float>(h[o]) + xv);
      h_out[o] = sv;
      vals[it][i] = static_cast<float>(sv);
      ss += vals[it][i] * vals[it][i];
    }
  }
}
__shared__ float red[TG / 32];
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if ((tid & 31) == 0) red[tid >> 5] = ss;
__syncthreads();
float total = 0.0f;
for (int i = 0; i < TG / 32; ++i) total += red[i];
const float inv = rsqrtf(total / (float)D + eps[0]);
const size_t sh_off = (size_t)SHIFT_SLOT * (size_t)D;
const size_t sc_off = (size_t)SCALE_SLOT * (size_t)D;
#pragma unroll
for (int it = 0; it < MAX_IT; ++it) {
  const int c = (tid + it * TG) * 4;
  if (c < D) {
    for (int i = 0; i < 4; ++i) {
      float n = static_cast<float>(static_cast<T>(vals[it][i] * inv * static_cast<float>(norm_w[c + i])));
      if (HAS_MOD) {
        const float shift = static_cast<float>(static_cast<T>(static_cast<float>(mod_tbl[sh_off + c + i]) + static_cast<float>(proj[sh_off + c + i])));
        const float scale = static_cast<float>(static_cast<T>(static_cast<float>(mod_tbl[sc_off + c + i]) + static_cast<float>(proj[sc_off + c + i])));
        n = n * (1.0f + scale) + shift;
      }
      y[row_off + c + i] = static_cast<T>(n);
    }
  }
}
