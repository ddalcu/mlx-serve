const int L = y_shape[1];
const int NT = y_shape[2];
const uint lane = thread_index_in_simdgroup;
const int slot = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
const int t = int(threadgroup_position_in_grid.y);
const int b = int(threadgroup_position_in_grid.z);
if (slot >= H + 2 * KV || t >= L) return;

const bool is_q = slot < H;
const bool is_k = !is_q && slot < H + KV;
const int head = is_q ? slot : (is_k ? slot - H : slot - H - KV);
const size_t src_off = ((size_t)b * (size_t)L + (size_t)t) * (size_t)NT + (size_t)(is_q ? head : (is_k ? H + head : H + KV + head)) * 128;
const size_t h_dim = (size_t)(is_q ? H : KV);
device T* dst = (is_q ? q : (is_k ? k : vo)) + ((((size_t)b * h_dim + (size_t)head) * (size_t)L) + (size_t)t) * 128;

const int d0 = int(lane) * 2;
const float2 lo = float2(float(y[src_off + d0]), float(y[src_off + d0 + 1]));
const float2 hi = float2(float(y[src_off + 64 + d0]), float(y[src_off + 64 + d0 + 1]));
if (!is_q && !is_k) {
  *(device vec<T, 2>*)(dst + d0) = vec<T, 2>(lo);
  *(device vec<T, 2>*)(dst + 64 + d0) = vec<T, 2>(hi);
  return;
}

const float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
const float inv = rsqrt(ss / 128.0f + eps);
const float2 nw_lo = is_q ? float2(float(qn[d0]), float(qn[d0 + 1])) : float2(float(kn[d0]), float(kn[d0 + 1]));
const float2 nw_hi = is_q ? float2(float(qn[64 + d0]), float(qn[64 + d0 + 1])) : float2(float(kn[64 + d0]), float(kn[64 + d0 + 1]));
const float2 nlo = float2(vec<T, 2>(lo * inv * nw_lo));
const float2 nhi = float2(vec<T, 2>(hi * inv * nw_hi));

const float2 freq = float2(inv_freq[d0], inv_freq[d0 + 1]);
const float2 ang = float(t + offsets[b]) * freq;
const float2 cs = cos(ang);
const float2 sn = sin(ang);
*(device vec<T, 2>*)(dst + d0) = vec<T, 2>(nlo * cs - nhi * sn);
*(device vec<T, 2>*)(dst + 64 + d0) = vec<T, 2>(nhi * cs + nlo * sn);
