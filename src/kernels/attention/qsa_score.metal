constexpr uint NSG = (uint)NSGVAL;
constexpr uint SLAB = (uint)SLABVAL;
constexpr uint USEH4 = (uint)USEH4VAL;
constexpr uint R_TG = (USEH4 != 0u) ? (NSG * 16u) : (NSG * 4u);
static_assert(SLAB == 64u);

// Cooperative multi-simdgroup MPP matmul2d reading Q and POOL directly via
// tensor views (zero threadgroup memory, zero barriers, zero register spill).
// K stays 8 ascending 16-deep `op.run` calls to preserve exact bit-identity
// with the stock tf32 GEMM (`qsaScoreSheetComposed`).
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    (int)R_TG, (int)SLAB, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<NSG>> op;

const uint nb   = (uint)POOL_shape[1];
const uint rows = (uint)Q_shape[2];
const uint rg   = threadgroup_position_in_grid.y;
const uint gsh  = threadgroup_position_in_grid.x;
const uint NSH  = (uint)threadgroups_per_grid.x;
const uint nslab = (nb + SLAB - 1u) / SLAB;
const uint qrow0 = rg * R_TG;

auto tp   = metal::tensor((device bfloat*)POOL, metal::dextents<int, 2>(128, (int)nb));
auto tq0  = metal::tensor((device bfloat*)Q,    metal::dextents<int, 2>(128, (int)rows));
auto tout = metal::tensor(OUT, metal::dextents<int, 2>((int)nb, (int)rows));
auto ct_c   = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();
auto ct_acc = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();

for (uint sl = gsh; sl < nslab; sl += NSH) {
  const uint n0 = sl * SLAB;
  const bool full_tile = (qrow0 + R_TG <= rows) && (n0 + SLAB <= nb);
  #pragma unroll
  for (ushort e = 0; e < ct_acc.get_capacity(); e++) ct_acc[e] = 0.0f;
  #pragma unroll
  for (short h = 0; h < 4; h++) {
    auto tqh = metal::tensor(
        (device bfloat*)(Q + (ulong)h * (ulong)rows * 128ul),
        metal::dextents<int, 2>(128, (int)rows));
    #pragma unroll
    for (ushort e = 0; e < ct_c.get_capacity(); e++) ct_c[e] = 0.0f;
    if (full_tile) {
      #pragma unroll
      for (int ks = 0; ks < 8; ks++) {
        auto sa = tqh.template slice<16, (int)R_TG>(ks * 16, (int)qrow0);
        auto sb = tp.template slice<16, (int)SLAB>(ks * 16, (int)n0);
        op.run(sa, sb, ct_c);
      }
    } else {
      #pragma unroll
      for (int ks = 0; ks < 8; ks++) {
        auto sa = tqh.slice(ks * 16, (int)qrow0);
        auto sb = tp.slice(ks * 16, (int)n0);
        op.run(sa, sb, ct_c);
      }
    }
    #pragma unroll
    for (ushort e = 0; e < ct_acc.get_capacity(); e++) {
      ct_acc[e] += metal::max(ct_c[e], 0.0f);
    }
  }
  if (full_tile) {
    auto sout = tout.template slice<(int)SLAB, (int)R_TG>((int)n0, (int)qrow0);
    ct_acc.store(sout);
  } else {
    auto sout = tout.slice((int)n0, (int)qrow0);
    ct_acc.store(sout);
  }
}
