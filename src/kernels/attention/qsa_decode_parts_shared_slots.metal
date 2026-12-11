// Batched dense bf16 QSA decode over up to 11 slots sharing one immutable (pk, pv) prefix
// and owning separate private (tk_i, tv_i) tails. Feeds `msv_qsa_dec_merge` with grid z = slot.
const int split = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int bb = int(threadgroup_position_in_grid.z);
const ushort lane = ushort(thread_index_in_simdgroup);

const int Hq = meta[0];
const int pL = meta[2];
const long pCap = meta[3];
const int tL = meta[5 + 2 * bb];
const long tCap = meta[6 + 2 * bb];
const int kL = pL + tL;
const int head = bb * Hq + hk * GQA + int(simdgroup_index_in_threadgroup);

const int nb = kL / RATIO;
const int sel_len = metal::min(nb, KB) * RATIO;
const int tail_start = nb * RATIO;
const int L = sel_len + (kL - tail_start);
const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);
const float scale_log2e = scl[0] * 1.44269504088896340736f;

const device T* PKp = pk + (long)hk * (pCap * 256);
const device T* PVp = pv + (long)hk * (pCap * 256);
const device T* tk =
    bb == 1 ? tk1 : bb == 2 ? tk2 : bb == 3 ? tk3 : bb == 4 ? tk4 :
    bb == 5 ? tk5 : bb == 6 ? tk6 : bb == 7 ? tk7 : bb == 8 ? tk8 :
    bb == 9 ? tk9 : bb == 10 ? tk10 : tk0;
const device T* tv =
    bb == 1 ? tv1 : bb == 2 ? tv2 : bb == 3 ? tv3 : bb == 4 ? tv4 :
    bb == 5 ? tv5 : bb == 6 ? tv6 : bb == 7 ? tv7 : bb == 8 ? tv8 :
    bb == 9 ? tv9 : bb == 10 ? tv10 : tv0;
const device T* Kp = tk + (long)hk * (tCap * 256);
const device T* Vp = tv + (long)hk * (tCap * 256);
const device int* blk = blocks + (long)bb * KB;

int bp[CH / RATIO];
#pragma unroll
for (int i = 0; i < CH / RATIO; ++i) {
  const int b = j_lo / RATIO + i;
  bp[i] = (b * RATIO < sel_len) ? blk[b] * RATIO : 0;
}
float qf[8];
msv_unpack8(*((const device uint4*)(q + (long)head * 256) + lane), qf);
#pragma unroll
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;
float m = -3.0e38f, l = 0.0f, acc[8];
#pragma unroll
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

#pragma unroll
for (int bi = 0; bi < CH / 8; ++bi) {
  const int jb = j_lo + bi * 8;
  if (jb < j_hi) {
    uint4 kr[8], vr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int jj = bi * 8 + i;
      const int j = j_lo + jj;
      const int pos = (j >= j_hi) ? 0 : ((j < sel_len) ? bp[jj / RATIO] + jj % RATIO : tail_start + (j - sel_len));
      if (pos < pL) {
        kr[i] = *((const device uint4*)(PKp + (long)pos * 256) + lane);
        vr[i] = *((const device uint4*)(PVp + (long)pos * 256) + lane);
      } else {
        const long tpos = (long)(pos - pL);
        kr[i] = *((const device uint4*)(Kp + tpos * 256) + lane);
        vr[i] = *((const device uint4*)(Vp + tpos * 256) + lane);
      }
    }
    float part[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      msv_unpack8(kr[i], kf);
      float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
      a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
      a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
      a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
      part[i] = a0 + a1;
    }
    const float total = msv_reduce8(part, lane);
    const int kj = jb + int(lane >> 2);
    const float y = (kj < j_hi) ? total : -INFINITY;
    float bm = metal::max(y, simd_shuffle_xor(y, 4));
    bm = metal::max(bm, simd_shuffle_xor(bm, 8));
    bm = metal::max(bm, simd_shuffle_xor(bm, 16));
    const float m_new = metal::max(m, bm);
    const float factor = metal::exp2(m - m_new);
    const float p = metal::exp2(y - m_new);
    float lb = p + simd_shuffle_xor(p, 4);
    lb += simd_shuffle_xor(lb, 8);
    lb += simd_shuffle_xor(lb, 16);
    l = l * factor + lb;
    m = m_new;
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] *= factor;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float vf[8];
      msv_unpack8(vr[i], vf);
      const float pi = simd_shuffle(p, ushort(4 * i));
      #pragma unroll
      for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
    }
  }
}

const long row = (long)head * NS + split;
device float* pa = pacc + row * 256 + lane * 8;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  pml[row * 2] = m;
  pml[row * 2 + 1] = l;
}
