// msv_qmv_shr: affine qmv over a slice of R input rows that reads each weight
// pack once and folds it into every row's dot, where stock MLX (non-NAX
// `use_qmv_mma` below its row cutover, `quantized.cpp`) launches the per-row
// qmv kernels once per row. Per-row arithmetic is identical to stock: same
// prescales, same accumulate order, same scale/bias fold, so a joined call is
// bit-exact with the row each slot computes alone.
using U = float;
auto simd_lid = thread_position_in_threadgroup.x;
auto simd_gid = thread_position_in_threadgroup.y;
auto tg = threadgroup_position_in_grid;
const int in_vec_size = int(K_size);
const int out_vec_size = int(N_size);
constexpr int packs_per_thread = 2;
constexpr int pack_factor = (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constexpr int bytes_per_pack = (BITS == 3 || BITS == 6) ? 3 : (BITS == 5 ? 5 : 4);
constexpr int values_per_thread = pack_factor * packs_per_thread;
constexpr int block_size = values_per_thread * 32;
constexpr int scale_step_per_thread = GS / values_per_thread;
const device uint8_t* ws = (const device uint8_t*)w_q;
const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
const int in_vec_size_g = in_vec_size / GS;
const int out_row = int(tg.y) * 8 + int(simd_gid) * 4;
const int base_row = int(tg.z) * R;
ws += out_row * in_vec_size_w + int(simd_lid) * packs_per_thread * bytes_per_pack;
const device T* scales_p = scales + out_row * in_vec_size_g + int(simd_lid) / scale_step_per_thread;
const device T* biases_p = biases + out_row * in_vec_size_g + int(simd_lid) / scale_step_per_thread;
const device T* xp[R];
thread U x_thread[R][values_per_thread];
thread U xsum[R];
thread U result[R][4];
for (int r = 0; r < R; r++) {
  const bool live = base_row + r < ROWS;
  xp[r] = x + (live ? base_row + r : base_row) * in_vec_size + int(simd_lid) * values_per_thread;
  result[r][0] = 0;
  result[r][1] = 0;
  result[r][2] = 0;
  result[r][3] = 0;
}
for (int k = 0; k < in_vec_size; k += block_size) {
  for (int r = 0; r < R; r++) {
    const device T* xr = xp[r];
    U sum = 0;
    if (BITS == 3) {
      for (int i = 0; i < values_per_thread; i += 8) {
        sum += U(xr[i]) + U(xr[i + 1]) + U(xr[i + 2]) + U(xr[i + 3]) + U(xr[i + 4]) + U(xr[i + 5]) + U(xr[i + 6]) + U(xr[i + 7]);
        x_thread[r][i] = xr[i];
        x_thread[r][i + 1] = xr[i + 1] / 8.0f;
        x_thread[r][i + 2] = xr[i + 2] / 64.0f;
        x_thread[r][i + 3] = xr[i + 3] / 2.0f;
        x_thread[r][i + 4] = xr[i + 4] / 16.0f;
        x_thread[r][i + 5] = xr[i + 5] / 128.0f;
        x_thread[r][i + 6] = xr[i + 6] / 4.0f;
        x_thread[r][i + 7] = xr[i + 7] / 32.0f;
      }
    } else if (BITS == 4) {
      for (int i = 0; i < values_per_thread; i += 4) {
        sum += U(xr[i]) + U(xr[i + 1]) + U(xr[i + 2]) + U(xr[i + 3]);
        x_thread[r][i] = xr[i];
        x_thread[r][i + 1] = xr[i + 1] / 16.0f;
        x_thread[r][i + 2] = xr[i + 2] / 256.0f;
        x_thread[r][i + 3] = xr[i + 3] / 4096.0f;
      }
    } else if (BITS == 5) {
      for (int i = 0; i < values_per_thread; i += 8) {
        sum += U(xr[i]) + U(xr[i + 1]) + U(xr[i + 2]) + U(xr[i + 3]) + U(xr[i + 4]) + U(xr[i + 5]) + U(xr[i + 6]) + U(xr[i + 7]);
        x_thread[r][i] = xr[i];
        x_thread[r][i + 1] = xr[i + 1] / 32.0f;
        x_thread[r][i + 2] = xr[i + 2] / 4.0f;
        x_thread[r][i + 3] = xr[i + 3] / 128.0f;
        x_thread[r][i + 4] = xr[i + 4] / 16.0f;
        x_thread[r][i + 5] = xr[i + 5] / 2.0f;
        x_thread[r][i + 6] = xr[i + 6] / 64.0f;
        x_thread[r][i + 7] = xr[i + 7] / 8.0f;
      }
    } else if (BITS == 6) {
      for (int i = 0; i < values_per_thread; i += 4) {
        sum += U(xr[i]) + U(xr[i + 1]) + U(xr[i + 2]) + U(xr[i + 3]);
        x_thread[r][i] = xr[i];
        x_thread[r][i + 1] = xr[i + 1] / 64.0f;
        x_thread[r][i + 2] = xr[i + 2] / 16.0f;
        x_thread[r][i + 3] = xr[i + 3] / 4.0f;
      }
    } else {
      for (int i = 0; i < values_per_thread; i++) {
        sum += xr[i];
        x_thread[r][i] = xr[i];
      }
    }
    xsum[r] = sum;
    xp[r] += block_size;
  }
  for (int rr = 0; rr < 4; rr++) {
    const device uint8_t* wl = ws + rr * in_vec_size_w;
    U scv = scales_p[rr * in_vec_size_g];
    U biv = biases_p[rr * in_vec_size_g];
    U accum[R];
    for (int r = 0; r < R; r++) accum[r] = 0;
    if (BITS == 3) {
      for (int i = 0; i < values_per_thread / 8; i++) {
        const device uint8_t* w3 = wl + 3 * i;
        U m0 = w3[0] & 0x07;
        U m1 = w3[0] & 0x38;
        U m2 = w3[0] & 0xc0;
        U m3 = w3[1] & 0x01;
        U m4 = w3[1] & 0x0e;
        U m5 = w3[1] & 0x70;
        U m6 = w3[1] & 0x80;
        U m7 = w3[2] & 0x03;
        U m8 = w3[2] & 0x1c;
        U m9 = w3[2] & 0xe0;
        for (int r = 0; r < R; r++) {
          thread U* x3 = x_thread[r] + 8 * i;
          accum[r] += m0 * x3[0];
          accum[r] += m1 * x3[1];
          accum[r] += m2 * x3[2];
          accum[r] += m3 * (x3[2] * 256.0f);
          accum[r] += m4 * x3[3];
          accum[r] += m5 * x3[4];
          accum[r] += m6 * x3[5];
          accum[r] += m7 * (x3[5] * 256.0f);
          accum[r] += m8 * x3[6];
          accum[r] += m9 * x3[7];
        }
      }
    } else if (BITS == 5) {
      for (int i = 0; i < values_per_thread / 8; i++) {
        const device uint8_t* w5 = wl + 5 * i;
        U m0 = w5[0] & 0x1f;
        U m1 = w5[0] & 0xe0;
        U m2 = w5[1] & 0x3;
        U m3 = w5[1] & 0x7c;
        U m4 = w5[1] & 0x80;
        U m5 = w5[2] & 0xf;
        U m6 = w5[2] & 0xf0;
        U m7 = w5[3] & 0x1;
        U m8 = w5[3] & 0x3e;
        U m9 = w5[3] & 0xc0;
        U ma = w5[4] & 0x7;
        U mb = w5[4] & 0xf8;
        for (int r = 0; r < R; r++) {
          thread U* x5 = x_thread[r] + 8 * i;
          accum[r] += m0 * x5[0];
          accum[r] += m1 * x5[1];
          accum[r] += m2 * (x5[1] * 256.0f);
          accum[r] += m3 * x5[2];
          accum[r] += m4 * x5[3];
          accum[r] += m5 * (x5[3] * 256.0f);
          accum[r] += m6 * x5[4];
          accum[r] += m7 * (x5[4] * 256.0f);
          accum[r] += m8 * x5[5];
          accum[r] += m9 * x5[6];
          accum[r] += ma * (x5[6] * 256.0f);
          accum[r] += mb * x5[7];
        }
      }
    } else if (BITS == 6) {
      for (int i = 0; i < values_per_thread / 4; i++) {
        const device uint8_t* w6 = wl + 3 * i;
        U m0 = w6[0] & 0x3f;
        U m1 = w6[0] & 0xc0;
        U m2 = w6[1] & 0x0f;
        U m3 = w6[1] & 0xf0;
        U m4 = w6[2] & 0x03;
        U m5 = w6[2] & 0xfc;
        for (int r = 0; r < R; r++) {
          thread U* x6 = x_thread[r] + 4 * i;
          accum[r] += m0 * x6[0];
          accum[r] += m1 * x6[1];
          accum[r] += m2 * (x6[1] * 256.0f);
          accum[r] += m3 * x6[2];
          accum[r] += m4 * (x6[2] * 256.0f);
          accum[r] += m5 * x6[3];
        }
      }
    } else if (BITS == 4) {
      const device uint16_t* w16 = (const device uint16_t*)wl;
      for (int i = 0; i < (values_per_thread / 4); i++) {
        U m0 = w16[i] & 0x000f;
        U m1 = w16[i] & 0x00f0;
        U m2 = w16[i] & 0x0f00;
        U m3 = w16[i] & 0xf000;
        for (int r = 0; r < R; r++) {
          thread U* x4 = x_thread[r] + 4 * i;
          accum[r] += x4[0] * m0 + x4[1] * m1 + x4[2] * m2 + x4[3] * m3;
        }
      }
    } else {
      for (int i = 0; i < values_per_thread; i++) {
        U m = wl[i];
        for (int r = 0; r < R; r++) {
          accum[r] += x_thread[r][i] * m;
        }
      }
    }
    for (int r = 0; r < R; r++) {
      result[r][rr] += scv * accum[r] + xsum[r] * biv;
    }
  }
  ws += block_size * bytes_per_pack / pack_factor;
  scales_p += block_size / GS;
  biases_p += block_size / GS;
}
for (int r = 0; r < R; r++) {
  if (base_row + r >= ROWS) break;
  device T* yp = y + (base_row + r) * out_vec_size + out_row;
  for (int rr = 0; rr < 4; rr++) {
    result[r][rr] = simd_sum(result[r][rr]);
    if (simd_lid == 0) {
      yp[rr] = static_cast<T>(result[r][rr]);
    }
  }
}
