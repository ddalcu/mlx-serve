const int T_len = q_shape[2];
const int q0 = int(threadgroup_position_in_grid.x) * 32;
const int h = int(threadgroup_position_in_grid.y);
if (q0 >= T_len || h >= H) return;

const int kvh = h / (H / KV);
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

// Apple simdgroup_matrix<T, 8, 8> lane coordinates: each lane holds (fm, fn) and (fm, fn+1).
const short qid = short(lane >> 2);
const short fm = (qid & 4) + short((lane >> 1) & 3);
const short fn = ((qid & 2) << 1) + short((lane & 1) << 1);

threadgroup T kv_s[32][136];

// Stage Q[h, q0..q0+32, 0..128] into kv_s and load each simdgroup's 8x128 slice into registers.
const device T* q_base = q + (size_t)h * (size_t)T_len * 128;
for (int it = 0; it < 8; ++it) {
  const int idx = int(tid) + it * 128; // 0..1023
  const int r = idx >> 5;              // 0..31
  const int c = (idx & 31) << 2;       // 0..124
  const int qr = q0 + r;
  const vec<T, 4> v = (qr < T_len) ? *(const device vec<T, 4>*)(q_base + (size_t)qr * 128 + c) : vec<T, 4>(0);
  *(threadgroup vec<T, 4>*)(&kv_s[r][c]) = v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_matrix<T, 8, 8> qm[16];
for (int d = 0; d < 16; ++d) {
  simdgroup_load(qm[d], &kv_s[sg * 8][d * 8], 136);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_matrix<float, 8, 8> om[16];
for (int d = 0; d < 16; ++d) om[d] = simdgroup_matrix<float, 8, 8>(0.0f);

float row_m = -INFINITY;
float row_l = 0.0f;
const int q_idx = q0 + int(sg) * 8 + int(fm);
const float sc = scale;

const device T* k_base = k + (size_t)kvh * (size_t)T_len * 128;
const device T* v_base = v + (size_t)kvh * (size_t)T_len * 128;

const int k_begin = max(0, q0 - WIN);
const int k_end = min(T_len, min(T_len, q0 + 32) + WIN);

for (int k0 = k_begin; k0 < k_end; k0 += 32) {
  // Load K[kvh, k0..k0+32, 0..128] into kv_s.
  for (int it = 0; it < 8; ++it) {
    const int idx = int(tid) + it * 128;
    const int r = idx >> 5;
    const int c = (idx & 31) << 2;
    const int kr = k0 + r;
    const vec<T, 4> kv = (kr < T_len) ? *(const device vec<T, 4>*)(k_base + (size_t)kr * 128 + c) : vec<T, 4>(0);
    *(threadgroup vec<T, 4>*)(&kv_s[r][c]) = kv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<float, 8, 8> sm[4];
  for (int j = 0; j < 4; ++j) sm[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (int d = 0; d < 16; ++d) {
    simdgroup_matrix<T, 8, 8> km[4];
    for (int j = 0; j < 4; ++j) simdgroup_load(km[j], &kv_s[j * 8][d * 8], 136, 0, true);
    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(sm[j], qm[d], km[j], sm[j]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load V[kvh, k0..k0+32, 0..128] into kv_s while S lives in registers.
  for (int it = 0; it < 8; ++it) {
    const int idx = int(tid) + it * 128;
    const int r = idx >> 5;
    const int c = (idx & 31) << 2;
    const int kr = k0 + r;
    const vec<T, 4> vv = (kr < T_len) ? *(const device vec<T, 4>*)(v_base + (size_t)kr * 128 + c) : vec<T, 4>(0);
    *(threadgroup vec<T, 4>*)(&kv_s[r][c]) = vv;
  }

  // Scale + sliding-window mask + online softmax completely in registers!
  float tile_m = -INFINITY;
  const bool interior = (k0 >= q0 + 31 - WIN) && (k0 + 31 <= q0 + WIN) && (k0 + 32 <= T_len);
  for (int j = 0; j < 4; ++j) {
    float s0 = sm[j].thread_elements()[0];
    float s1 = sm[j].thread_elements()[1];
    if (interior) {
      s0 *= sc;
      s1 *= sc;
    } else {
      const int k_i0 = k0 + j * 8 + int(fn);
      const int k_i1 = k_i0 + 1;
      s0 = (k_i0 < T_len && abs(q_idx - k_i0) <= WIN) ? (s0 * sc) : -INFINITY;
      s1 = (k_i1 < T_len && abs(q_idx - k_i1) <= WIN) ? (s1 * sc) : -INFINITY;
    }
    sm[j].thread_elements()[0] = s0;
    sm[j].thread_elements()[1] = s1;
    tile_m = max(tile_m, max(s0, s1));
  }
  tile_m = max(tile_m, simd_shuffle_xor(tile_m, 1));
  tile_m = max(tile_m, simd_shuffle_xor(tile_m, 8));

  const float m_new = max(row_m, tile_m);
  const float alpha = (row_m == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(row_m - m_new);

  simdgroup_matrix<T, 8, 8> pm[4];
  float tile_l = 0.0f;
  for (int j = 0; j < 4; ++j) {
    const float s0 = sm[j].thread_elements()[0];
    const float s1 = sm[j].thread_elements()[1];
    const float p0 = (s0 == -INFINITY) ? 0.0f : exp2(s0 - m_new);
    const float p1 = (s1 == -INFINITY) ? 0.0f : exp2(s1 - m_new);
    pm[j].thread_elements()[0] = T(p0);
    pm[j].thread_elements()[1] = T(p1);
    tile_l += p0 + p1;
  }
  tile_l += simd_shuffle_xor(tile_l, 1);
  tile_l += simd_shuffle_xor(tile_l, 8);

  if (alpha != 1.0f) {
    for (int d = 0; d < 16; ++d) {
      om[d].thread_elements()[0] *= alpha;
      om[d].thread_elements()[1] *= alpha;
    }
  }
  row_l = row_l * alpha + tile_l;
  row_m = m_new;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int d = 0; d < 16; ++d) {
    for (int j = 0; j < 4; ++j) {
      simdgroup_matrix<T, 8, 8> vm;
      simdgroup_load(vm, &kv_s[j * 8][d * 8], 136);
      simdgroup_multiply_accumulate(om[d], pm[j], vm, om[d]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Normalize and write directly to token-major [1, T, H*128] output.
if (q_idx < T_len) {
  const float inv_l = (row_l == 0.0f) ? 0.0f : (1.0f / row_l);
  device T* o_row = out + (size_t)q_idx * (size_t)(H * 128) + (size_t)h * 128;
  for (int d = 0; d < 16; ++d) {
    o_row[d * 8 + int(fn)] = T(om[d].thread_elements()[0] * inv_l);
    o_row[d * 8 + int(fn) + 1] = T(om[d].thread_elements()[1] * inv_l);
  }
}
