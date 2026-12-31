const uint tid = thread_position_in_grid.x;
const uint row_flat = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint g_global = tid >> 5;

const uint B = uint(src_k_shape[0]);
const uint H = uint(src_k_shape[1]);
const uint S = uint(src_k_shape[2]);
const uint k_dim = uint(src_k_shape[3]);
const uint v_dim = uint(src_v_shape[3]);
const uint k_groups = k_dim / uint(GS);
const uint v_groups = v_dim / uint(GS);

if (row_flat >= B * H * S) return;

const uint s_idx = row_flat % S;
const uint bh = row_flat / S;
const uint h_idx = bh % H;
const uint b_idx = bh / H;

const bool is_v = g_global >= k_groups;
const uint g = is_v ? (g_global - k_groups) : g_global;
const uint n_groups = is_v ? v_groups : k_groups;
const uint dim = is_v ? v_dim : k_dim;
if (g >= n_groups) return;

const size_t src_base = is_v
    ? (size_t(b_idx) * size_t(src_v_strides[0]) + size_t(h_idx) * size_t(src_v_strides[1]) + size_t(s_idx) * size_t(src_v_strides[2]))
    : (size_t(b_idx) * size_t(src_k_strides[0]) + size_t(h_idx) * size_t(src_k_strides[1]) + size_t(s_idx) * size_t(src_k_strides[2]));
const size_t src_s3 = is_v ? size_t(src_v_strides[3]) : size_t(src_k_strides[3]);
const device T* src_row = (is_v ? src_v : src_k) + src_base;

const bool active = (GS == 16) ? (lane < 16u) : true;
const int vpr = (GS == 16) ? 1 : (GS / 32);
const size_t in_off = size_t(g) * size_t(GS) + size_t(lane) * size_t(vpr);

float w_thread[4];
float peak = 0.0f;
if (active) {
  for (int i = 0; i < vpr; ++i) {
    const size_t idx = in_off + size_t(i);
    float val = float(src_row[src_s3 == 1u ? idx : idx * src_s3]);
    w_thread[i] = val;
    if (metal::isfinite(val)) peak = max(peak, abs(val));
  }
}
peak = simd_max(peak);

half sc_h = half(0.0f);
float sc = 0.0f;
if (peak > 0.0f) {
  const float raw = min(precise::divide(peak, 127.0f), 65504.0f);
  sc_h = static_cast<half>(raw);
  sc = float(sc_h);
  if (sc == 0.0f) {
    sc_h = as_type<half>(ushort(1u));
    sc = float(sc_h);
  }
}

const size_t dst_row_idx = size_t(row_flat);
if (lane == 0u) {
  device half* sc_dst = is_v ? v_sc : k_sc;
  sc_dst[dst_row_idx * size_t(n_groups) + size_t(g)] = sc_h;
}

uint8_t q_val[4] = { 0u, 0u, 0u, 0u };
if (active) {
  for (int i = 0; i < vpr; ++i) {
    const float v = w_thread[i];
    if (!metal::isfinite(v) || sc == 0.0f) {
      q_val[i] = 0u;
    } else {
      const int qi = static_cast<int>(metal::clamp(rint(precise::divide(v, sc)), -127.0f, 127.0f));
      q_val[i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
  }
}

const size_t row_words = size_t(dim) / 4;
const size_t g_words = size_t(GS) / 4;
device uint32_t* q_u32 = (is_v ? v_q : k_q) + dst_row_idx * row_words + size_t(g) * g_words;
if (GS == 16 || GS == 32) {
  uint32_t b0 = uint32_t(q_val[0]);
  uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
  uint32_t h1 = simd_shuffle_down(h0, 2);
  if (active && (lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
} else if (GS == 64) {
  uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8);
  uint32_t h1 = simd_shuffle_down(h0, 1);
  if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
} else {
  q_u32[lane] = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8) | (uint32_t(q_val[2]) << 16) | (uint32_t(q_val[3]) << 24);
}
