// M3+ simdgroup_matrix sorted-gather MXFP4 fused gate+up+SwiGLU+weight prefill kernel (BK=32, BKP=40, BN=32, 128 threads).
constexpr int BKP = 40;
constexpr int BN = 32;
constexpr int MT = BM / 16;
threadgroup bfloat Xs[BM * BKP];
threadgroup bfloat Ws[64 * BKP];

const int inter = params[0];
const int K = params[1];
const uint t = threadgroup_position_in_grid.y;
if (t >= tile_count[0]) return;
const int y_col = int(threadgroup_position_in_grid.x) * BN;
if (y_col >= inter) return;
const uint4 desc = *((const device uint4*)tiles + t);
const int row_start = int(desc.x);
const uint32_t expert = desc.y;
const int tile_rows = int(desc.z);
if (tile_rows <= 0) return;
const int out_start = (desc.w != 0u) ? int(desc.w & 0x7FFFFFFFu) : row_start;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;

const int sg_m = int(sg >> 1);
const int sg_n = int(sg & 1u);
const int sg_row0 = sg_m * (BM / 2);
const int sg_col0 = sg_n * 16;
const bool sg_active = sg_row0 < tile_rows;

metal::simdgroup_matrix<float, 8, 8> g_acc[MT][2];
metal::simdgroup_matrix<float, 8, 8> u_acc[MT][2];
#pragma clang loop unroll(full)
for (int m = 0; m < MT; ++m) {
#pragma clang loop unroll(full)
  for (int n = 0; n < 2; ++n) {
    g_acc[m][n] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    u_acc[m][n] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
}

const int xr = (BM == 32) ? int(tid >> 2) : int(tid >> 1);
const int xc = (BM == 32) ? (int(tid & 3u) * 8) : (int(tid & 1u) * 16);
const bool x_live = (xr < BM) && (xr < tile_rows);
const uint tok = x_live ? rmap[row_start + xr] : 0u;
const device bfloat* x_row = x + size_t(tok) * size_t(K) + xc;

const int wr = int(tid >> 1);
const int wsub = int(tid & 1u);
const int wc = wsub * 16;
const bool is_up = wr >= 32;
const int local_n = is_up ? (wr - 32) : wr;
const bool w_live = (y_col + local_n) < inter;
const size_t w_row_idx = size_t(expert) * size_t(2 * inter) + size_t(is_up ? (inter + y_col + local_n) : (y_col + local_n));
const device uint32_t* w_row = w + w_row_idx * size_t(K / 8) + (wsub * 2);
const device uint8_t* s_row = scales + w_row_idx * size_t(K / 32);

const int n_groups = K / 32;
for (int g = 0; g < n_groups; ++g) {
  const int k0 = g * 32;
  if (xr < BM) {
    *(threadgroup uint4*)(Xs + xr * BKP + xc) = x_live ? *(const device uint4*)(x_row + k0) : uint4(0);
    if constexpr (BM >= 48) {
      *(threadgroup uint4*)(Xs + xr * BKP + xc + 8) = x_live ? *(const device uint4*)(x_row + k0 + 8) : uint4(0);
    }
  }

  metal::vec<bfloat, 8> v0 = metal::vec<bfloat, 8>(bfloat(0));
  metal::vec<bfloat, 8> v1 = metal::vec<bfloat, 8>(bfloat(0));
  if (w_live) {
    const uint2 raw = *(const device uint2*)(w_row + g * 4);
    const float sc = mlxserve_fp4_scale_of<32>(uint(s_row[g]));
    half2 a0, a1, a2, a3, b0, b1, b2, b3;
    mlxserve_unpack_fp4_x8(raw.x, a0, a1, a2, a3);
    mlxserve_unpack_fp4_x8(raw.y, b0, b1, b2, b3);
    v0 = metal::vec<bfloat, 8>(
        bfloat(float(a0.x) * sc), bfloat(float(a1.x) * sc), bfloat(float(a2.x) * sc), bfloat(float(a3.x) * sc),
        bfloat(float(a0.y) * sc), bfloat(float(a1.y) * sc), bfloat(float(a2.y) * sc), bfloat(float(a3.y) * sc));
    v1 = metal::vec<bfloat, 8>(
        bfloat(float(b0.x) * sc), bfloat(float(b1.x) * sc), bfloat(float(b2.x) * sc), bfloat(float(b3.x) * sc),
        bfloat(float(b0.y) * sc), bfloat(float(b1.y) * sc), bfloat(float(b2.y) * sc), bfloat(float(b3.y) * sc));
  }
  *(threadgroup metal::vec<bfloat, 8>*)(Ws + wr * BKP + wc) = v0;
  *(threadgroup metal::vec<bfloat, 8>*)(Ws + wr * BKP + wc + 8) = v1;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg_active) {
#pragma clang loop unroll(full)
    for (int kk = 0; kk < 32; kk += 8) {
      metal::simdgroup_matrix<bfloat, 8, 8> af[MT];
#pragma clang loop unroll(full)
      for (int m = 0; m < MT; ++m)
        metal::simdgroup_load(af[m], Xs + (sg_row0 + m * 8) * BKP + kk, ulong(BKP));
#pragma clang loop unroll(full)
      for (int n = 0; n < 2; ++n) {
        metal::simdgroup_matrix<bfloat, 8, 8> bg, bu;
        metal::simdgroup_load(bg, Ws + (sg_col0 + n * 8) * BKP + kk, ulong(BKP), ulong2(0, 0), true);
        metal::simdgroup_load(bu, Ws + (32 + sg_col0 + n * 8) * BKP + kk, ulong(BKP), ulong2(0, 0), true);
#pragma clang loop unroll(full)
        for (int m = 0; m < MT; ++m) {
          metal::simdgroup_multiply_accumulate(g_acc[m][n], af[m], bg, g_acc[m][n]);
          metal::simdgroup_multiply_accumulate(u_acc[m][n], af[m], bu, u_acc[m][n]);
        }
      }
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

if (!sg_active) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short fn8 = short(((qid & 2) | (lane & 1)) * 2);

#pragma clang loop unroll(full)
for (int m = 0; m < MT; ++m) {
  const int r = sg_row0 + m * 8 + int(fm);
  if (r < tile_rows) {
    const float wt = row_wt[row_start + r];
    device bfloat* y_row = y + size_t(out_start + r) * size_t(inter) + y_col + sg_col0;
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
      const int col = n * 8 + int(fn8);
      if (y_col + sg_col0 + col < inter) {
        metal::vec<bfloat, 2> out_pair;
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
          bfloat gv = bfloat(g_acc[m][n].thread_elements()[j]);
          bfloat uv = bfloat(u_acc[m][n].thread_elements()[j]);
          if constexpr (LIMIT > 0) {
            const bfloat lim = bfloat(LIMIT);
            const bfloat nlim = bfloat(-LIMIT);
            gv = gv > lim ? lim : gv;
            uv = uv < nlim ? nlim : uv;
            uv = uv > lim ? lim : uv;
          }
          const bfloat a = bfloat(gv * sigtab[as_type<ushort>(gv)]);
          out_pair[j] = bfloat(float(bfloat(a * uv)) * wt);
        }
        *(device metal::vec<bfloat, 2>*)(y_row + col) = out_pair;
      }
    }
  }
}
