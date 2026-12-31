// Direct solo S=1 QSA split-K decode over sym8gs16 KV (D=256, GS=16): zero TG memory,
// zero barriers; each lane holds 8 contiguous dims within one GS=16 scale group (lane >> 1).
const int kL = kq_shape[2];
const int split = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const ushort lane = ushort(thread_index_in_simdgroup);
const int head = hk * GQA + int(simdgroup_index_in_threadgroup);
const int grp = int(lane >> 1);

const int le = PLACED ? place[0] : kL;
const int de = PLACED ? place[1] : kL;
const int nb = le / RATIO;
const int sel_len = metal::min(nb, KB) * RATIO;
const int tail_start = nb * RATIO;
const int L = sel_len + (kL - tail_start);
const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);
const float scale_log2e = scl[0] * 1.44269504088896340736f;

const device uint32_t* Kp = kq + (size_t)hk * (size_t)kq_strides[1];
const device half* Ksp = ksc + (size_t)hk * (size_t)ksc_strides[1];
const device uint32_t* Vp = vq + (size_t)hk * (size_t)vq_strides[1];
const device half* Vsp = vsc + (size_t)hk * (size_t)vsc_strides[1];
const size_t kq_r = (size_t)kq_strides[2];
const size_t ks_r = (size_t)ksc_strides[2];
const size_t vq_r = (size_t)vq_strides[2];
const size_t vs_r = (size_t)vsc_strides[2];

int bp[CH / RATIO];
#pragma unroll
for (int i = 0; i < CH / RATIO; ++i) {
  const int b = j_lo / RATIO + i;
  if (b * RATIO < sel_len) {
    const int raw_b = blocks[b];
    bp[i] = (raw_b >= 0 && raw_b < nb) ? (raw_b * RATIO) : -1;
  } else {
    bp[i] = 0;
  }
}
float qf[8];
msv_unpack8(*((const device uint4*)(q + (size_t)head * (size_t)q_strides[1]) + lane), qf);
#pragma unroll
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;
float m = -3.0e38f, l = 0.0f, acc[8];
#pragma unroll
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

#pragma unroll
for (int bi = 0; bi < CH / 8; ++bi) {
  const int jb = j_lo + bi * 8;
  if (jb < j_hi) {
    packed_uint2 kr[8], vr[8];
    float ks_v[8], vs_v[8];
    uint valid_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int jj = bi * 8 + i;
      const int j = j_lo + jj;
      int pos = -1;
      if (j < j_hi) {
        if (j < sel_len) {
          const int base = bp[jj / RATIO];
          if (base >= 0) pos = base + (jj % RATIO);
        } else {
          pos = tail_start + (j - sel_len);
        }
      }
      if (pos >= 0 && pos < kL) {
        valid_mask |= (1u << i);
        kr[i] = *((const device packed_uint2*)(Kp + (size_t)pos * kq_r + (size_t)lane * 2u));
        vr[i] = *((const device packed_uint2*)(Vp + (size_t)pos * vq_r + (size_t)lane * 2u));
        const float raw_ks = float(Ksp[(size_t)pos * ks_r + (size_t)grp]);
        const float raw_vs = float(Vsp[(size_t)pos * vs_r + (size_t)grp]);
        ks_v[i] = metal::isfinite(raw_ks) ? raw_ks : 0.0f;
        vs_v[i] = metal::isfinite(raw_vs) ? raw_vs : 0.0f;
      } else {
        kr[i] = packed_uint2(0u, 0u);
        vr[i] = packed_uint2(0u, 0u);
        ks_v[i] = 0.0f;
        vs_v[i] = 0.0f;
      }
    }
    float part[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      msv_sym8_unpack8(kr[i], ks_v[i], kf);
      float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
      a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
      a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
      a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
      part[i] = a0 + a1;
    }
    const float total = msv_reduce8(part, lane);
    const int ki = int(lane >> 2);
    const int kj = jb + ki;
    const int tpos = tail_start + (kj - sel_len);
    const bool dead = PLACED && (kj >= sel_len) && (tpos >= le) && (tpos < de);
    const bool ok = ((valid_mask >> ki) & 1u) != 0u && !dead;
    const float y = ok ? total : -INFINITY;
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
      msv_sym8_unpack8(vr[i], vs_v[i], vf);
      const float pi = simd_shuffle(p, ushort(4 * i));
      #pragma unroll
      for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
    }
  }
}

const size_t row = (size_t)head * (size_t)NS + (size_t)split;
device float* pa = pacc + row * 256u + (size_t)lane * 8u;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  pml[row * 2] = m;
  pml[row * 2 + 1] = l;
}
