const int L = y_shape[1];
const int NT = y_shape[2];
const uint lane = thread_index_in_simdgroup;
const int head = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
const int t = int(threadgroup_position_in_grid.y);
if (head >= H || t >= L) return;

const size_t src_off = (size_t)t * (size_t)NT + (size_t)head * 128;
device T* dst = q + ((size_t)head * (size_t)L + (size_t)t) * 128;
const int d = int(lane) * 4;
const float4 v = float4(float(y[src_off + d]), float(y[src_off + d + 1]), float(y[src_off + d + 2]), float(y[src_off + d + 3]));
const float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps);
const float4 nw = float4(float(qn[d]), float(qn[d + 1]), float(qn[d + 2]), float(qn[d + 3]));
*(device vec<T, 4>*)(dst + d) = vec<T, 4>(v * inv * nw);
