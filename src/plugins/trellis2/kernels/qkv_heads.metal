const int L = y_shape[0];
const int NT = y_shape[1];
const uint lane = thread_index_in_simdgroup;
const int slot = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
const int l = int(threadgroup_position_in_grid.y);
if (slot >= H + 2 * KV) return;
const bool is_q = slot < H;
const bool is_k = !is_q && slot < H + KV;
const int head = is_q ? slot : (is_k ? slot - H : slot - H - KV);
const int col = slot * 128 + int(lane) * 4;
const float4 v = float4(vec<T, 4>(float4(*(const device vec<T, 4>*)(y + (size_t)l * NT + col)) + float4(*(const device vec<T, 4>*)(bias + col))));
device T* dst = (is_q ? q : (is_k ? k : vo)) + ((size_t)head * L + l) * 128 + lane * 4;
if (!is_q && !is_k) { *(device vec<T, 4>*)dst = vec<T, 4>(v); return; }
const float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps);
const device W* g = (is_q ? gq : gk) + head * 128 + lane * 4;
float4 n = v * inv * float4(float(g[0]), float(g[1]), float(g[2]), float(g[3]));
if (ROPE) {
    const int t = l * 128 + int(lane) * 4;
    n = float4(n.x * cs[t] + n.y * sn[t], n.y * cs[t + 1] + n.x * sn[t + 1], n.z * cs[t + 2] + n.w * sn[t + 2], n.w * cs[t + 3] + n.z * sn[t + 3]);
}
*(device vec<T, 4>*)dst = vec<T, 4>(n);
