const int bb = int(threadgroup_position_in_grid.z);
const int split = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const ushort lane = ushort(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
const int Hq = meta[0];
const int KB_rt = meta[2];
const int kL = meta[3 + 2 * bb];
const long cap = meta[4 + 2 * bb];
const int head = hk * GQA + sg;

const int nb = kL / RATIO;
const int sel_len = metal::min(nb, KB) * RATIO;
const int tail_start = nb * RATIO;
const int L = sel_len + (kL - tail_start);
const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);

const long row = ((long)bb * Hq + head) * NS + split;
device float* pa = pacc + row * 256 + lane * 8;
if (j_lo >= j_hi) {
  *((device float4*)pa) = float4(0.0f);
  *((device float4*)(pa + 4)) = float4(0.0f);
  if (lane == 0) {
    pml[row * 2] = -3.0e38f;
    pml[row * 2 + 1] = 0.0f;
  }
  return;
}

const float scale_log2e = scl[0] * 1.44269504088896340736f;
const device T* Kbase =
    bb == 1 ? k1 : bb == 2 ? k2 : bb == 3 ? k3 :
    bb == 4 ? k4 : bb == 5 ? k5 : bb == 6 ? k6 : bb == 7 ? k7 :
    bb == 8 ? k8 : bb == 9 ? k9 : bb == 10 ? k10 : bb == 11 ? k11 : k0;
const device T* Vbase =
    bb == 1 ? v1 : bb == 2 ? v2 : bb == 3 ? v3 :
    bb == 4 ? v4 : bb == 5 ? v5 : bb == 6 ? v6 : bb == 7 ? v7 :
    bb == 8 ? v8 : bb == 9 ? v9 : bb == 10 ? v10 : bb == 11 ? v11 : v0;
const device T* Kp = Kbase + (long)hk * cap * 256;
const device T* Vp = Vbase + (long)hk * cap * 256;
const device int* blk = blocks + (long)bb * KB_rt;

threadgroup uint4 Ks[8][32];
threadgroup uint4 Vs[8][32];

float qf[8];
msv_unpack8(*((const device uint4*)(q + ((long)bb * Hq + head) * 256) + lane), qf);
#pragma unroll
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;
float m = -3.0e38f, l = 0.0f, acc[8];
#pragma unroll
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

for (int jb = j_lo; jb < j_hi; jb += 8) {
  for (int i = sg; i < 8; i += GQA) {
    const int j = jb + i;
    if (j < j_hi) {
      const int pos = msv_dec_pos(blk, j, sel_len, tail_start, RATIO);
      Ks[i][lane] = *((const device uint4*)(Kp + (long)pos * 256) + lane);
      Vs[i][lane] = *((const device uint4*)(Vp + (long)pos * 256) + lane);
    } else {
      Ks[i][lane] = uint4(0);
      Vs[i][lane] = uint4(0);
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float part[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float kf[8];
    msv_unpack8(Ks[i][lane], kf);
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
    msv_unpack8(Vs[i][lane], vf);
    const float pi = simd_shuffle(p, ushort(4 * i));
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  pml[row * 2] = m;
  pml[row * 2 + 1] = l;
}
