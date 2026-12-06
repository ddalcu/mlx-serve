constexpr uint REAL_COUNT = (uint)RC;
constexpr uint TG_SIZE    = 256;
constexpr uint STRIDE     = 64u * 256u;
constexpr uint PER_THREAD = (REAL_COUNT + STRIDE - 1u) / STRIDE;
constexpr uint TOPK       = (uint)KV;
constexpr uint SIMD_SIZE  = 32;
constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
constexpr uint PB         = (NSIMD * TOPK + SIMD_SIZE - 1u) / SIMD_SIZE;
static_assert(TOPK >= 1u && TOPK <= 32u, "TOPK out of range");
static_assert(PER_THREAD <= 32, "PER_THREAD exceeds taken-bitmask width");
static_assert(PB <= 32, "PB exceeds tk2-bitmask width");

uint tile = threadgroup_position_in_grid.x;
uint row  = threadgroup_position_in_grid.y;
uint tid  = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg   = simdgroup_index_in_threadgroup;

size_t row_off  = size_t(row) * REAL_COUNT;
size_t cand_off = size_t(row) * (64u * TOPK);

uint ord[PER_THREAD];
uint idx[PER_THREAD];
for (uint t = 0; t < PER_THREAD; ++t) { ord[t] = 0u; idx[t] = 0u; }
uint n = 0;
for (uint i = tile * TG_SIZE + tid; i < REAL_COUNT; i += STRIDE) {
    ord[n] = (SKIP_NAN != 0) ? msv_top32_ordinal_nonan(float(logits[row_off + i]))
                             : msv_top32_ordinal(float(logits[row_off + i]));
    idx[n] = i;
    n++;
}

threadgroup uint sc_ord[NSIMD * TOPK];
threadgroup uint sc_idx[NSIMD * TOPK];

uint taken = 0u;
uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
for (uint t = 0; t < PER_THREAD; ++t) {
    if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
        bo = ord[t]; bi = idx[t]; bs = t;
    }
}
for (uint r = 0; r < TOPK; ++r) {
    uint mo = simd_max(bo);
    uint mi = simd_max((bo == mo) ? bi : 0u);
    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
        taken |= (1u << bs);
        bo = 0u; bi = 0u; bs = 0xFFFFFFFFu;
        for (uint t = 0; t < PER_THREAD; ++t) {
            if ((taken & (1u << t)) != 0u) { continue; }
            if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
                bo = ord[t]; bi = idx[t]; bs = t;
            }
        }
    }
    if (lane == 0) {
        sc_ord[sg * TOPK + r] = mo;
        sc_idx[sg * TOPK + r] = mi;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    uint o2[PB];
    uint i2[PB];
    for (uint t = 0; t < PB; ++t) {
        uint p = t * SIMD_SIZE + lane;
        o2[t] = (p < NSIMD * TOPK) ? sc_ord[p] : 0u;
        i2[t] = (p < NSIMD * TOPK) ? sc_idx[p] : 0u;
    }
    uint tk2 = 0u;
    uint bo2 = 0u, bi2 = 0u, bs2 = 0xFFFFFFFFu;
    for (uint t = 0; t < PB; ++t) {
        if (o2[t] > bo2 || (o2[t] == bo2 && i2[t] > bi2)) {
            bo2 = o2[t]; bi2 = i2[t]; bs2 = t;
        }
    }
    for (uint r = 0; r < TOPK; ++r) {
        uint mo = simd_max(bo2);
        uint mi = simd_max((bo2 == mo) ? bi2 : 0u);
        if (bs2 != 0xFFFFFFFFu && bo2 == mo && bi2 == mi) {
            tk2 |= (1u << bs2);
            bo2 = 0u; bi2 = 0u; bs2 = 0xFFFFFFFFu;
            for (uint t = 0; t < PB; ++t) {
                if ((tk2 & (1u << t)) != 0u) { continue; }
                if (o2[t] > bo2 || (o2[t] == bo2 && i2[t] > bi2)) {
                    bo2 = o2[t]; bi2 = i2[t]; bs2 = t;
                }
            }
        }
        if (lane == 0) {
            cand_ord[cand_off + tile * TOPK + r] = mo;
            cand_idx[cand_off + tile * TOPK + r] = mi;
        }
    }
}
