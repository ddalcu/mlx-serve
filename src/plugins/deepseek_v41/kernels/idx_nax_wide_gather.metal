using B8 = metal::vec<bfloat, 8>;
constexpr int KN = 32;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0], KB = blocks_shape[1], NC = KB * BS;
const int l = int(threadgroup_position_in_grid.y) * 8 + int(sg);
if (l >= L) return;

const int seen = (meta[0] + l + 1) / meta[1];
const int it_n = meta[2];
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
const ushort qid = lane >> 2;
const short fm = short((qid & 4u) | ((lane >> 1) & 3u));
const short fn = short(((qid & 2u) | (lane & 1u)) * 4u);
const short fcol = short(fn * 2);
const float sc_w = wsc[0];
const size_t wb = size_t(l) * 32;
const float w0 = float(w[wb + fm]) * sc_w;
const float w1 = float(w[wb + fm + 8]) * sc_w;
const float w2 = float(w[wb + fm + 16]) * sc_w;
const float w3 = float(w[wb + fm + 24]) * sc_w;

const device bfloat* qr = q + size_t(l) * 32 * 128 + int(fcol);
const device bfloat* qh0 = qr + size_t(fm) * 128;
const device bfloat* qh1 = qr + size_t(fm + 8) * 128;
const device bfloat* qh2 = qr + size_t(fm + 16) * 128;
const device bfloat* qh3 = qr + size_t(fm + 24) * 128;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;

for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= NC) break;
  const int n_lane = n0 + int(lane);
  int mykey = 0;
  bool vis = false;
  if (n_lane < NC) {
    const int blk = blocks[size_t(l) * KB + n_lane / BS];
    const int64_t raw_k = blk >= 0 ? int64_t(blk) * BS + (n_lane % BS) : -1;
    vis = raw_k >= 0 && raw_k < seen && raw_k < nb;
    mykey = vis ? int(raw_k) : 0;
  }
  const uint vis_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(vis)));
  if (vis_mask == 0u) {
    if (n_lane < NC) scores[size_t(l) * NC + n_lane] = -INFINITY;
    continue;
  }
  const int k0 = metal::simd_shuffle(mykey, ushort(fm));
  const int k1 = metal::simd_shuffle(mykey, ushort(fm + 8));
  const int k2 = metal::simd_shuffle(mykey, ushort(fm + 16));
  const int k3 = metal::simd_shuffle(mykey, ushort(fm + 24));
  const device bfloat* kp0 = keys + size_t(k0) * 128 + int(fcol);
  const device bfloat* kp1 = keys + size_t(k1) * 128 + int(fcol);
  const device bfloat* kp2 = keys + size_t(k2) * 128 + int(fcol);
  const device bfloat* kp3 = keys + size_t(k3) * 128 + int(fcol);
  auto c0 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
  auto c1 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) {
    c0[i] = 0.0f;
    c1[i] = 0.0f;
  }
  #pragma clang loop unroll(full)
  for (int g = 0; g < 4; ++g) {
    const B8 r0 = *(const device B8*)(kp0 + g * 32);
    const B8 r1 = *(const device B8*)(kp1 + g * 32);
    const B8 r2 = *(const device B8*)(kp2 + g * 32);
    const B8 r3 = *(const device B8*)(kp3 + g * 32);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      kb_ct[j] = r0[j];
      kb_ct[4 + j] = r1[j];
      kb_ct[8 + j] = r2[j];
      kb_ct[12 + j] = r3[j];
      kb_ct[16 + j] = r0[4 + j];
      kb_ct[20 + j] = r1[4 + j];
      kb_ct[24 + j] = r2[4 + j];
      kb_ct[28 + j] = r3[4 + j];
    }
    {
      const B8 v0 = *(const device B8*)(qh0 + g * 32);
      const B8 v1 = *(const device B8*)(qh1 + g * 32);
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        qa_ct[j] = v0[j];
        qa_ct[4 + j] = v1[j];
        qa_ct[8 + j] = v0[4 + j];
        qa_ct[12 + j] = v1[4 + j];
      }
      qk_op.run(qa_ct, kb_ct, c0);
    }
    {
      const B8 v0 = *(const device B8*)(qh2 + g * 32);
      const B8 v1 = *(const device B8*)(qh3 + g * 32);
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        qa_ct[j] = v0[j];
        qa_ct[4 + j] = v1[j];
        qa_ct[8 + j] = v0[4 + j];
        qa_ct[12 + j] = v1[4 + j];
      }
      qk_op.run(qa_ct, kb_ct, c1);
    }
  }
  #pragma clang loop unroll(full)
  for (int u = 0; u < 2; ++u) {
    float4 sv;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const float d0 = c0[u * 8 + j];
      const float d1 = c0[u * 8 + 4 + j];
      const float d2 = c1[u * 8 + j];
      const float d3 = c1[u * 8 + 4 + j];
      float acc = ((d0 < 0.0f) ? 0.0f : d0) * w0
                + ((d1 < 0.0f) ? 0.0f : d1) * w1
                + ((d2 < 0.0f) ? 0.0f : d2) * w2
                + ((d3 < 0.0f) ? 0.0f : d3) * w3;
      acc += metal::simd_shuffle_xor(acc, ushort(2));
      acc += metal::simd_shuffle_xor(acc, ushort(4));
      acc += metal::simd_shuffle_xor(acc, ushort(16));
      sv[j] = acc;
    }
    if (fm == 0) {
      const int base_n = n0 + u * 16 + int(fn);
      const uint nib = (vis_mask >> (u * 16 + int(fn))) & 15u;
      const size_t out_off = size_t(l) * NC + base_n;
      if (nib == 15u && base_n + 4 <= NC && (out_off & 3u) == 0u) {
        *(device float4*)(scores + out_off) = sv;
      } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const int n = base_n + j;
          if (n < NC) scores[size_t(l) * NC + n] = ((nib >> j) & 1u) ? sv[j] : -INFINITY;
        }
      }
    }
  }
}
