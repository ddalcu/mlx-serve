// Inkling 2: certified single-pass GPU sampling + multi-child sparse-16 rejection sampling from shard top-K candidates.
// Resolves >=99% of sampled steps with ZERO vocab DRAM reads; emits SELECTED_FAST[row] = -1 if the distribution is
// wider than the certified top-K candidate floor, delegating those rows to the exact full-vocab fallback kernels.
// grid (256, B * W, 1), threadgroup (256, 1, 1).
// Outputs: SELECTED_FAST [B * W] i32, RSTATS [B * W, 4] f32 = { rmax, rsum, float(radm), as_type<float>(rargmax) }.
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint b = row / uint(W);

const float temp = LPARAMS[b * 4u + 0u];
const uint top_k = uint(LPARAMS[b * 4u + 1u]);
const float top_p = LPARAMS[b * 4u + 2u];
const float min_p = LPARAMS[b * 4u + 3u];
const bool sampled = temp > 0.0f;

threadgroup float sh_max;
threadgroup float sh_sum;
threadgroup uint sh_adm;
threadgroup int sh_argmax;
threadgroup float sh_gfloor;

if (tid == 0u) {
    float gmx = -INFINITY;
    int gid = 0;
    uint gadm = 0u;
    float gfl = -INFINITY;
    for (uint s = 0u; s < uint(SHARDS); ++s) {
        const size_t at = (size_t(row) * uint(SHARDS) + s) * 5u;
        const float sm = PMASS[at + 0u];
        const int si = as_type<int>(PMASS[at + 3u]);
        gadm += uint(PMASS[at + 2u]);
        gfl = max(gfl, PMASS[at + 4u]);
        if (sm > gmx || (sm == gmx && si < gid)) { gmx = sm; gid = si; }
    }
    float gsum = 0.0f;
    if (sampled && gmx > -INFINITY) {
        for (uint s = 0u; s < uint(SHARDS); ++s) {
            const size_t at = (size_t(row) * uint(SHARDS) + s) * 5u;
            const float sm = PMASS[at + 0u];
            if (sm > -INFINITY) gsum += PMASS[at + 1u] * metal::exp(sm - gmx);
        }
    }
    sh_max = gmx;
    sh_sum = gsum;
    sh_adm = gadm;
    sh_argmax = gid;
    sh_gfloor = gfl;
    const size_t ro = size_t(row) * 4u;
    RSTATS[ro + 0u] = gmx;
    RSTATS[ro + 1u] = gsum;
    RSTATS[ro + 2u] = float(gadm);
    RSTATS[ro + 3u] = as_type<float>(gid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float rmax = sh_max;
const float rsum = sh_sum;
const uint radm = sh_adm;
const int rargmax = sh_argmax;
const float gfloor = sh_gfloor;

if (!sampled || top_k == 1u || radm <= 1u || !(rsum > 0.0f)) {
    if (tid == 0u) SELECTED_FAST[row] = rargmax;
    return;
}

const float min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : -INFINITY;
const bool has_k = (top_k > 0u && top_k < radm);
const bool has_p = (top_p > 0.0f && top_p < 1.0f);

// Gather all shard candidates strictly above gfloor and >= min_p_cut.
constexpr uint MAX_M = 512u;
threadgroup float tg_val[MAX_M];
threadgroup int tg_id[MAX_M];
threadgroup atomic_uint tg_n;
if (tid == 0u) atomic_store_explicit(&tg_n, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint total_cands = uint(SHARDS) * uint(TOPK_CAP);
const size_t cbase = size_t(row) * size_t(total_cands);
for (uint i = tid; i < total_cands; i += 256u) {
    const float v = PCAND_VAL[cbase + i];
    const int cid = PCAND_ID[cbase + i];
    if (v > gfloor && v >= min_p_cut && cid < int(V)) {
        const uint pos = atomic_fetch_add_explicit(&tg_n, 1u, memory_order_relaxed);
        if (pos < MAX_M) {
            tg_val[pos] = v;
            tg_id[pos] = cid;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint cn = atomic_load_explicit(&tg_n, memory_order_relaxed);
if (cn == 0u || cn > MAX_M) {
    if (tid == 0u) SELECTED_FAST[row] = -1;
    return;
}

uint n_pow2 = 1u;
while (n_pow2 < cn) n_pow2 <<= 1;
for (uint i = cn + tid; i < n_pow2; i += 256u) {
    tg_val[i] = -INFINITY;
    tg_id[i] = int(V);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Parallel bitonic sort of n_pow2 <= 512 elements descending by (val, -id).
for (uint k_sz = 2u; k_sz <= n_pow2; k_sz <<= 1) {
    for (uint j = k_sz >> 1; j > 0u; j >>= 1) {
        for (uint idx = tid; idx < n_pow2; idx += 256u) {
            const uint ixj = idx ^ j;
            if (ixj > idx) {
                const bool asc = ((idx & k_sz) == 0u);
                const float va = tg_val[idx];
                const int ia = tg_id[idx];
                const float vb = tg_val[ixj];
                const int ib = tg_id[ixj];
                const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_before_b : a_before_b) {
                    tg_val[idx] = vb;
                    tg_id[idx] = ib;
                    tg_val[ixj] = va;
                    tg_id[ixj] = ia;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

if (tid != 0u) return;

uint keep_n = 0u;
float cm = 0.0f;
bool certified = false;
if (!has_k && !has_p) {
    if ((min_p > 0.0f && min_p_cut > gfloor) || gfloor == -INFINITY) {
        certified = true;
        keep_n = cn;
        for (uint i = 0u; i < cn; ++i) cm += metal::exp(tg_val[i] - rmax);
    }
} else {
    const uint k_lim = has_k ? top_k : radm;
    const float p_lim_sum = has_p ? (top_p * rsum) : (rsum * 2.0f);
    uint cc = 0u;
    for (uint i = 0u; i < cn; ++i) {
        cm += metal::exp(tg_val[i] - rmax);
        ++cc;
        keep_n = i + 1u;
        if (cc >= k_lim || cm >= p_lim_sum) {
            certified = true;
            break;
        }
    }
    if (!certified && gfloor == -INFINITY) {
        certified = true;
    }
}

if (!certified || keep_n == 0u || !(cm > 0.0f)) {
    SELECTED_FAST[row] = -1;
    return;
}

const float kept_mass = cm;
const int cut_id = tg_id[keep_n - 1u];

auto admitted_prob = [&](int cid) -> float {
    if (cid < 0 || cid >= int(V)) return 0.0f;
    for (uint i = 0u; i < keep_n; ++i) {
        if (tg_id[i] == cid) return metal::exp(tg_val[i] - rmax) / kept_mass;
    }
    return 0.0f;
};

auto mix64 = [](ulong v) -> ulong {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebul;
    return v ^ (v >> 31);
};
auto uniform01 = [&](ulong seed, uint tag) -> float {
    const ulong h = mix64(seed ^ (0x9e3779b97f4a7c15ul * ulong(row * 8u + tag + 1u)));
    return (float(h >> 41) + 0.5f) * 0x1p-23f;
};

const ulong seed = (ulong(SEEDS[b * 2u + 1u]) << 32) | ulong(SEEDS[b * 2u + 0u]);
const uint depth = uint(TMETA[size_t(row) * 2u + 0u]);
const size_t draw_off = size_t(row) * 4u;
const bool has_draw = (TREE != 0) && (depth < uint(R)) && (DRAWS[draw_off + 0u] < uint(K));

if (!has_draw) {
    const float target = uniform01(seed, 5u) * kept_mass;
    float acc = 0.0f;
    int hit = tg_id[keep_n - 1u];
    for (uint i = 0u; i < keep_n; ++i) {
        acc += metal::exp(tg_val[i] - rmax);
        if (acc >= target) { hit = tg_id[i]; break; }
    }
    SELECTED_FAST[row] = hit;
    return;
}

const size_t cand_off = (size_t(b) * uint(R) + depth) * uint(K);
const size_t q_off = size_t(row) * uint(K);
int sh_cands[K];
float p_rem[K];
float q_rem[K];
float p_cand_sum = 0.0f;
for (uint i = 0u; i < uint(K); ++i) {
    const int cid = CANDS[cand_off + i];
    sh_cands[i] = cid;
    p_rem[i] = admitted_prob(cid);
    p_cand_sum += p_rem[i];
    q_rem[i] = NEXT_Q[q_off + i];
}
float outside_mass = max(0.0f, 1.0f - p_cand_sum);
float outside_scale = 1.0f;
float q_mass = 1.0f;
bool accepted = false;
int picked_tok = cut_id;

for (uint ch = 0u; ch < 4u; ++ch) {
    const uint di = uint(DRAWS[draw_off + ch]);
    if (di >= uint(K)) break;
    const float qc = (q_mass > 0.0f) ? (q_rem[di] / q_mass) : 0.0f;
    const float ap = (qc > 0.0f) ? min(1.0f, p_rem[di] / qc) : 0.0f;
    const float u = uniform01(seed, ch);
    if (u < ap) {
        picked_tok = sh_cands[di];
        accepted = true;
        break;
    }
    float z = outside_mass * outside_scale;
    float next_p[K];
    for (uint i = 0u; i < uint(K); ++i) {
        const float qi = (q_mass > 0.0f) ? (q_rem[i] / q_mass) : 0.0f;
        next_p[i] = max(0.0f, p_rem[i] - qi);
        z += next_p[i];
    }
    if (z <= 1e-12f) break;
    for (uint i = 0u; i < uint(K); ++i) p_rem[i] = next_p[i] / z;
    outside_scale /= z;
    q_mass = max(0.0f, q_mass - q_rem[di]);
    q_rem[di] = 0.0f;
}

if (accepted) {
    SELECTED_FAST[row] = picked_tok;
    return;
}

float cand_res = 0.0f;
for (uint i = 0u; i < uint(K); ++i) cand_res += p_rem[i];
const float u_res = uniform01(seed, 5u);
if (u_res < cand_res || !(outside_mass * outside_scale > 1e-12f)) {
    float acc = 0.0f;
    const float target = (u_res < cand_res) ? u_res : (u_res * cand_res);
    int last_pos = cut_id;
    int chosen = -1;
    for (uint i = 0u; i < uint(K); ++i) {
        const float pr = p_rem[i];
        if (pr > 0.0f) {
            last_pos = sh_cands[i];
            acc += pr;
            if (acc >= target) { chosen = sh_cands[i]; break; }
        }
    }
    if (chosen < 0) chosen = last_pos;
    SELECTED_FAST[row] = chosen;
    return;
}

// Residual draw outside the K candidates — directly over the certified kept set (ZERO vocab DRAM reads).
const float target = ((u_res - cand_res) / outside_scale) * kept_mass;
float acc = 0.0f;
int last_out = cut_id;
int hit = -1;
for (uint i = 0u; i < keep_n; ++i) {
    const int cid = tg_id[i];
    bool excl = false;
    for (uint j = 0u; j < uint(K); ++j) {
        if (cid == sh_cands[j]) { excl = true; break; }
    }
    if (excl) continue;
    last_out = cid;
    acc += metal::exp(tg_val[i] - rmax);
    if (acc >= target) { hit = cid; break; }
}
SELECTED_FAST[row] = (hit >= 0) ? hit : last_out;
