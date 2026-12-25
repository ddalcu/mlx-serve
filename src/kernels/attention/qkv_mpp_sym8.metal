using namespace mpp::tensor_ops;
constexpr int MR = GQA * TQ;
constexpr int M = MPAD;
constexpr int N = 32;
constexpr int D = DK;
constexpr int NG = DK / GS;
constexpr int G_WORDS = GS / 4;
constexpr float DEQUANT_LIM = metal::is_same<T, half>::value ? 65504.0f : (127.0f * 65504.0f);

const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.z;
const uint nsplit = threadgroups_per_grid.z;
const int Tk = tk[0];
const float scale = scl[0];
const int pages = (Tk + N - 1) / N;
const int per = (pages + int(nsplit) - 1) / int(nsplit);
const int pb = int(split) * per;
const int pe = min(pages, pb + per);

// Single sp[M * N] buffer (scores overwritten in-place by probs) keeps MPAD <= 64 under 26 KiB TG SRAM.
threadgroup T tile[N * D];
threadgroup float sp[M * N];
threadgroup float rmax[M];
threadgroup float rsum[M];
threadgroup float pscale[M];

if (tid < uint(M)) { rmax[tid] = -INFINITY; rsum[tid] = 0.0f; }
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroups<8>> qk;
matmul2d<pv_desc, execution_simdgroups<8>> pv;
auto qt = tensor((device T*)q + (size_t)hkv * (size_t)M * (size_t)D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
auto tt = tensor(tile, dextents<int, 2>{D, N}, array<int, 2>{1, D});
auto spt = tensor(sp, dextents<int, 2>{N, M}, array<int, 2>{1, N});
auto q0 = qt.template slice<D, M>(0, 0);
auto t0 = tt.template slice<D, N>(0, 0);
auto sp0 = spt.template slice<N, M>(0, 0);
auto running = pv.template get_destination_cooperative_tensor<decltype(sp0), decltype(t0), float>();
for (ushort i = 0; i < running.get_capacity(); ++i)
  if (running.is_valid_element(i)) running[i] = 0.0f;

const size_t kq_head = (size_t)hkv * (size_t)kq_strides[1];
const size_t ks_head = (size_t)hkv * (size_t)ksc_strides[1];
const size_t vq_head = (size_t)hkv * (size_t)vq_strides[1];
const size_t vs_head = (size_t)hkv * (size_t)vsc_strides[1];
const size_t kq_row = (size_t)kq_strides[2];
const size_t ks_row = (size_t)ksc_strides[2];
const size_t vq_row = (size_t)vq_strides[2];
const size_t vs_row = (size_t)vsc_strides[2];

for (int page = pb; page < pe; ++page) {
  const int tok0 = page * N;
  // K page -> tile: stride over all N * NG groups (handles NG = DK / GS = 16 with 256 threads).
  for (int idx = int(tid); idx < N * NG; idx += 256) {
    const int n = idx / NG;
    const int g = idx % NG;
    const size_t r = (size_t)min(tok0 + n, Tk - 1);
    const float sj_raw = float(ksc[ks_head + r * ks_row + (size_t)g]);
    const float sj = metal::isfinite(sj_raw) ? sj_raw : 0.0f;
    const size_t wb = kq_head + r * kq_row + (size_t)(g * G_WORDS);
    for (int wi = 0; wi < G_WORDS; ++wi) {
      const char4 q4 = as_type<char4>(uint(kq[wb + (size_t)wi]));
      const int base = n * D + g * GS + wi * 4;
      tile[base + 0] = T(metal::clamp(float(q4.x) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 1] = T(metal::clamp(float(q4.y) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 2] = T(metal::clamp(float(q4.z) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 3] = T(metal::clamp(float(q4.w) * sj, -DEQUANT_LIM, DEQUANT_LIM));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto page_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(t0), float>();
  qk.run(q0, t0, page_scores);
  page_scores.store(sp0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(M)) {
    const int m = int(tid);
    const int lim = m < MR ? Tk - TQ + 1 + (m % TQ) : Tk;
    float lmax = -INFINITY;
    for (int n = 0; n < N; ++n)
      if (tok0 + n < lim) lmax = max(lmax, sp[m * N + n] * scale);
    const float prev = rmax[m];
    const float next = max(prev, lmax);
    float lsum = 0.0f;
    for (int n = 0; n < N; ++n) {
      const float pr = (tok0 + n < lim) ? metal::exp(sp[m * N + n] * scale - next) : 0.0f;
      sp[m * N + n] = pr;
      lsum += pr;
    }
    const float sc = (next == -INFINITY || next == prev) ? 1.0f : metal::exp(prev - next);
    pscale[m] = sc;
    rsum[m] = rsum[m] * sc + lsum;
    rmax[m] = next;
  }
  // V page -> the same tile (disjoint from sp).
  for (int idx = int(tid); idx < N * NG; idx += 256) {
    const int n = idx / NG;
    const int g = idx % NG;
    const size_t r = (size_t)min(tok0 + n, Tk - 1);
    const float sj_raw = float(vsc[vs_head + r * vs_row + (size_t)g]);
    const float sj = metal::isfinite(sj_raw) ? sj_raw : 0.0f;
    const size_t wb = vq_head + r * vq_row + (size_t)(g * G_WORDS);
    for (int wi = 0; wi < G_WORDS; ++wi) {
      const char4 q4 = as_type<char4>(uint(vq[wb + (size_t)wi]));
      const int base = n * D + g * GS + wi * 4;
      tile[base + 0] = T(metal::clamp(float(q4.x) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 1] = T(metal::clamp(float(q4.y) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 2] = T(metal::clamp(float(q4.z) * sj, -DEQUANT_LIM, DEQUANT_LIM));
      tile[base + 3] = T(metal::clamp(float(q4.w) * sj, -DEQUANT_LIM, DEQUANT_LIM));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running.is_valid_element(i)) continue;
    const auto c = running.get_multidimensional_index(i);
    running[i] *= pscale[c[1]];
  }
  pv.run(sp0, t0, running);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const size_t slot = (size_t)hkv * (size_t)nsplit + (size_t)split;
auto target = tensor(o_out + slot * (size_t)M * (size_t)D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
running.store(target.template slice<D, M>(0, 0));
if (tid < uint(M)) {
  m_out[slot * (size_t)M + (size_t)tid] = max(rmax[tid], -1e30f);
  l_out[slot * (size_t)M + (size_t)tid] = rsum[tid];
}
