// Vectorized combine for SLC-sliced range-split QSA NAX prefill: merges NSPLIT unnormalized
// f32 partial accumulators + (max, sum) pairs into [B, H, S, 256] bfloat16, 4 rows per 128-thread TG.
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint row  = threadgroup_position_in_grid.x * 4u + sg;
if (row >= uint(NROWS)) return;

const size_t base_ml = (size_t)row * NSPLIT * 2;
float m_max = -INFINITY;
bool any_nan = false;
for (int s = 0; s < NSPLIT; ++s) {
  const float ms = pml[base_ml + s * 2];
  const float ls = pml[base_ml + s * 2 + 1];
  if (metal::isnan(ms) || metal::isnan(ls)) any_nan = true;
  else m_max = metal::max(m_max, ms);
}
float sc[NSPLIT];
float tot = 0.0f;
for (int s = 0; s < NSPLIT; ++s) {
  const float ms = pml[base_ml + s * 2];
  const float ls = pml[base_ml + s * 2 + 1];
  const float f = (ls > 0.0f) ? fast::exp2(ms - m_max) : 0.0f;
  sc[s] = f;
  tot += ls * f;
}
const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
float4 acc0 = any_nan ? float4(NAN) : float4(0.0f);
float4 acc1 = any_nan ? float4(NAN) : float4(0.0f);
const device float4* pin = (const device float4*)pacc + ((size_t)row * NSPLIT) * 64 + lane * 2;
if (!any_nan) {
  for (int s = 0; s < NSPLIT; ++s) {
    const float f = sc[s];
    if (f != 0.0f) {
      acc0 += f * pin[s * 64];
      acc1 += f * pin[s * 64 + 1];
    }
  }
  acc0 *= inv;
  acc1 *= inv;
}
vec<bfloat, 8> o;
o[0] = bfloat(acc0.x); o[1] = bfloat(acc0.y); o[2] = bfloat(acc0.z); o[3] = bfloat(acc0.w);
o[4] = bfloat(acc1.x); o[5] = bfloat(acc1.y); o[6] = bfloat(acc1.z); o[7] = bfloat(acc1.w);
*((device vec<bfloat, 8>*)out + (size_t)row * 32 + lane) = o;
