// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) hc_prefill_nax.py `_UP_SOURCE` @ 94363f89, the mix taken from hc_prefill_mix.metal.
// Up projection over column tiles {s * H + h0 + j : s < 4, j < 16}: simdgroup column half 0 holds streams 0 and 1,
// half 1 streams 2 and 3. The epilogue is hc_prefill_mix per element, so only mixed [rows, H] is written.
constexpr int BKP = 64 + 16 / sizeof(T);
using L = HcnLoader<BITS>;
constexpr int KW = R * L::BPP / L::PF;
constexpr int KG = R / 64;
constexpr int WIDTH = 4 * H;
threadgroup T Ws[64 * BKP];
threadgroup T half01[64 * 16];
const int M = int(act_shape[0]);
const uint t = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);
const int y_row = int(threadgroup_position_in_grid.y) * 64;
const int h0 = int(threadgroup_position_in_grid.x) * 16;
const int bi = (L::NR * int(t)) / L::BCP;
const int bj = (L::NR * int(t)) % L::BCP;
const int wrow = (bi / 16) * H + h0 + (bi % 16);
const device uint8_t* wsrc = (const device uint8_t*)w + (size_t)wrow * KW + bj * L::BPP;
const device T* ssrc = scales + (size_t)wrow * KG;
const device T* bsrc = biases + (size_t)wrow * KG;
threadgroup T* wdst = Ws + bi * BKP + bj * L::PF;
const short tm = 32 * short(sg / 2);
const short tn = 32 * short(sg % 2);
const short2 fc = hcn_frag_coord(lane);
const int rows = M - (y_row + tm);
const device T* xa = act + (size_t)(y_row + tm) * R;
// This simdgroup's epilogue holds streams s0 and s0 + 1; their normed inputs are fetched before the K loop.
const int s0 = 2 * int(sg % 2);
vec<T, 4> xq[2][2][2];
for (short mm = 0; mm < 2; mm++) {
  for (short r = 0; r < 2; r++) {
    const int lr = mm * 16 + fc.y + r * 8;
    const int row = lr < rows ? y_row + tm + lr : 0;
    const device T* xr = xn + (size_t)row * WIDTH + h0 + fc.x;
    for (short nn = 0; nn < 2; nn++) xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);
  }
}
hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
if (y_row + 64 <= M) {
  hcn_gemm<T, BITS, BKP, true>(C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
} else {
  hcn_gemm<T, BITS, BKP, false>(C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
}
// MLX's sigmoid by table, the bf16 product and the streams' bf16 sum in stream order, then the bf16 mean.
float p[2][2][8];
for (short mm = 0; mm < 2; mm++) {
  for (short r = 0; r < 2; r++) {
    for (short nn = 0; nn < 2; nn++) {
      for (short c = 0; c < 4; c++) {
        const T up = static_cast<T>(C[mm][nn][r * 4 + c]);
        const T g = sigtab[as_type<ushort>(up)];
        p[mm][nn][r * 4 + c] = float(T(float(g) * float(xq[mm][r][nn][c])));
      }
    }
  }
}
if (s0 == 0) {
  for (short mm = 0; mm < 2; mm++) {
    for (short r = 0; r < 2; r++) {
      const int lr = mm * 16 + fc.y + r * 8;
      if (lr >= rows) continue;
      for (short c = 0; c < 4; c++) {
        const int e = r * 4 + c;
        half01[(tm + lr) * 16 + fc.x + c] = T(p[mm][0][e] + p[mm][1][e]);
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (s0 != 0) {
  for (short mm = 0; mm < 2; mm++) {
    for (short r = 0; r < 2; r++) {
      const int lr = mm * 16 + fc.y + r * 8;
      if (lr >= rows) continue;
      device T* op = mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x;
      for (short c = 0; c < 4; c++) {
        const int e = r * 4 + c;
        float acc = float(half01[(tm + lr) * 16 + fc.x + c]);
        acc = float(T(acc + p[mm][0][e]));
        acc = float(T(acc + p[mm][1][e]));
        op[c] = T(acc * 0.25f);
      }
    }
  }
}
