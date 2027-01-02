// One group per (row, stream), with hc_decode2_nd's rounding and reduction order.
const uint t = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int s = int(threadgroup_position_in_grid.y);
const int row = int(threadgroup_position_in_grid.z);
const int stream = row * HC + s;
constexpr int PER = H / 256;
threadgroup float npart[8];
threadgroup float tgi[8 * HC];

float xv[PER], wv[PER];
T written[PER];
const float gate = WR ? float(wi_in[stream]) : 0.0f;
for (int i = 0; i < PER; ++i) {
  const int k = int(t) + 256 * i;
  T x = x_in[stream * H + k];
  if (WR) x = T(float(x) + float(T(float(wo_in[row * H + k]) * gate)));
  written[i] = x;
  xv[i] = float(x);
  wv[i] = float(nw[s * H + k]);
}
float a = 0.0f;
for (int i = 0; i < PER; ++i) a += xv[i] * xv[i];
a = simd_sum(a);
if (lane == 0) npart[sg] = a;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = 0.0f;
for (int q = 0; q < 8; ++q) tot += npart[q];
const float rsh = rsqrt(tot / float(H) + eps[0]);

T xnv[PER];
float ip[HC] = {};
for (int i = 0; i < PER; ++i) {
  xnv[i] = T(float(T(xv[i] * rsh)) * wv[i]);
  const int k = s * H + int(t) + 256 * i;
  for (int c = 0; c < HC; ++c) ip[c] += float(xnv[i]) * float(iw[k * HC + c]);
}
for (int c = 0; c < HC; ++c) {
  const float pa = simd_sum(ip[c]);
  if (lane == 0) tgi[sg * HC + c] = pa;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t < uint(HC)) {
  float tt = 0.0f;
  for (int q = 0; q < 8; ++q) tt += tgi[q * HC + t];
  parts_out[stream * HC + t] = tt;
}
for (int i = 0; i < PER; ++i) {
  const int k = stream * H + int(t) + 256 * i;
  xn_out[k] = xnv[i];
  if (WR) xs_out[k] = written[i];
}
