// Vectorized 4-column MoE combine + shared residual reading GPU and AMX routed partitions in place via redirect bit 31.
const uint tid = thread_position_in_grid.x;
const uint rows = uint(params[0]);
const int use_redir = params[1];
const uint d_cols = uint(params[2]);
const uint k_top = uint(params[3]);
const uint d4 = d_cols >> 2;
const uint row = tid / d4;
if (row >= rows) return;
const uint c = (tid % d4) << 2;

float4 acc = float4(0.0f);
for (uint j = 0; j < k_top; ++j) {
  const uint p = inv[row * k_top + j];
  float4 v;
  if (use_redir != 0) {
    const uint r = redirect[p];
    if ((r & 0x80000000u) != 0u) {
      const size_t off = size_t(r & 0x7FFFFFFFu) * size_t(d_cols) + c;
      v = float4(float(dn_tail[off]), float(dn_tail[off + 1]), float(dn_tail[off + 2]), float(dn_tail[off + 3]));
    } else {
      const size_t off = size_t(r) * size_t(d_cols) + c;
      v = float4(float(dn_gpu[off]), float(dn_gpu[off + 1]), float(dn_gpu[off + 2]), float(dn_gpu[off + 3]));
    }
  } else {
    const size_t off = size_t(p) * size_t(d_cols) + c;
    v = float4(float(dn_gpu[off]), float(dn_gpu[off + 1]), float(dn_gpu[off + 2]), float(dn_gpu[off + 3]));
  }
  acc += v;
}
const size_t out_off = size_t(row) * size_t(d_cols) + c;
const float4 sv = float4(float(sh[out_off]), float(sh[out_off + 1]), float(sh[out_off + 2]), float(sh[out_off + 3]));
const float4 tot = acc + sv;
*(device metal::vec<bfloat, 4>*)(y + out_off) = metal::vec<bfloat, 4>(
    bfloat(tot.x), bfloat(tot.y), bfloat(tot.z), bfloat(tot.w));
