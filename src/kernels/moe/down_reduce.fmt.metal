auto lane = thread_index_in_simdgroup;
uint slot = simdgroup_index_in_threadgroup;   // top-K slot
uint tile = threadgroup_position_in_grid.x;   // block of ROWS output rows
// grid.y: the batch row; ONE_ROW (the single-row decode) has one.
uint row = ONE_ROW ? 0u : threadgroup_position_in_grid.y;

int K = int(K_size);
int N = int(N_size);
constexpr int VPW = mlxserve_vpw<BITS>();
int K_by_w = K * BITS / 32;
int K_by_gs = K / GS;
uint mask = (1u << BITS) - 1u;

uint eid = inds[(size_t)row * (size_t)TOPK + slot];
size_t xoff = ((size_t)row * (size_t)TOPK + (size_t)slot) * (size_t)K;
threadgroup T slot_vals[uint(TOPK) * uint(ROWS)];
uint r = lane / uint(LPR);
uint sub = lane % uint(LPR);
uint n = tile * uint(ROWS) + r;
if (eid == 0xffffffffu) {{
  // Dead slot (adaptive top-k remap): the slot product is 0; the bank read is skipped.
  if (sub == 0u) slot_vals[slot * uint(ROWS) + r] = T(0);
}} else {{
size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
constexpr int IT = (KP + LPR - 1) / LPR;
mlxserve_pack_t<BITS> pw[IT];
for (int i = 0; i < IT; ++i) {{
  int pack = int(sub) + LPR * i;
  pw[i] = (pack < KP) ? mlxserve_qpack<BITS>(w_q, wbase, pack) : 0u;
}}
for (int i = 0; i < IT; ++i) {{
  int pack = int(sub) + LPR * i;
  if (pack >= KP) break;
  mlxserve_pack_t<BITS> packed = pw[i];
  int k_base = pack * VPW;
  int gi = k_base / GS;
{s}
}}
float acc = (a0 + a1) + (a2 + a3);
for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
if (sub == 0u) {{
  slot_vals[slot * uint(ROWS) + r] = T(acc);
}}
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
// Composed-pair replica: T-rounded per-slot product, ascending T sum.
if (slot == 0 && lane < uint(ROWS)) {{
  T total = T(0.0f);
  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {{
    T p = slot_vals[s2 * uint(ROWS) + lane] * scores[(size_t)row * (size_t)TOPK + s2];
    total = total + p;
  }}
  size_t out_idx = (size_t)row * (size_t)N + (size_t)tile * (size_t)ROWS + (size_t)lane;
  if (SHARED) {{
    // Join the gated shared expert in the exact rounding order of MLX's Sigmoid + Multiply + Add.
    const T gl = glog[row];
    auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
    const T sig = (gl < 0) ? sy : 1 - sy;
    const T gated = T(float(sig) * float(sdown[out_idx]));
    total = T(float(total) + float(gated));
  }}
  y[out_idx] = total;
}}
