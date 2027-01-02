#pragma clang fp contract(off)
const uint tid = thread_position_in_grid.x;
const uint rows = uint(params[0]);
const uint hc = uint(params[1]);
const uint d_cols = uint(params[2]);
const uint d4 = d_cols >> 2;
const uint hd4 = hc * d4;
const uint l = tid / hd4;
if (l >= rows) return;
const uint rem = tid % hd4;
const uint j = rem / d4;
const uint c0 = (rem % d4) << 2;

const size_t g_stride = size_t(2 * hc + d_cols);
const device bfloat* gv_row = gv + size_t(l) * g_stride;
const float g = ((const device float*)gv_row)[j];
const metal::vec<bfloat, 4> vv = *(const device metal::vec<bfloat, 4>*)(gv_row + size_t(2 * hc) + c0);
const size_t xo = (size_t(l) * size_t(hc) + size_t(j)) * size_t(d_cols) + c0;
const metal::vec<bfloat, 4> xv = *(const device metal::vec<bfloat, 4>*)(x + xo);
metal::vec<bfloat, 4> ov;
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
  ov[i] = bfloat(float(xv[i]) + g * float(vv[i]));
}
*(device metal::vec<bfloat, 4>*)(y + xo) = ov;
