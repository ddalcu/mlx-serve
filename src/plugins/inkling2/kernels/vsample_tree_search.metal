// Inkling 2: fallback exact top-k / top-p / min-p filter cutoff with inline softcap for rows not resolved by fast_draw.
// Immediately returns in 1 load when SELECTED_FAST[row] >= 0.
// grid (256, B * W, 1), threadgroup (256, 1, 1).
// VROW [B * W, 4] f32 = { row_max, cut_logit, as_type<float>(cut_last_id), kept_mass }.
const uint row = threadgroup_position_in_grid.y;
if (SELECTED_FAST[row] >= 0) return;

const uint tid = thread_position_in_threadgroup.x;
const uint b = row / uint(W);
const float temp = LPARAMS[b * 4u + 0u];
const uint top_k = uint(LPARAMS[b * 4u + 1u]);
const float top_p = LPARAMS[b * 4u + 2u];
const float min_p = LPARAMS[b * 4u + 3u];
const bool sampled = temp > 0.0f;
const float inv_t = sampled ? (1.0f / temp) : 1.0f;
const float sc_cap = SC_PARAM[0];
const float sc_inv = SC_PARAM[1];

const size_t ro = size_t(row) * 4u;
const float rmax = RSTATS[ro + 0u];
const float rsum = RSTATS[ro + 1u];
const uint radm = uint(RSTATS[ro + 2u]);
const int rargmax = as_type<int>(RSTATS[ro + 3u]);

if (!sampled || top_k == 1u || radm <= 1u || !(rsum > 0.0f)) {
    if (tid == 0u) {
        VROW[ro + 0u] = rmax;
        VROW[ro + 1u] = rmax;
        VROW[ro + 2u] = as_type<float>(rargmax);
        VROW[ro + 3u] = 1.0f;
    }
    return;
}

const float min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : -INFINITY;
const bool has_k = (top_k > 0u && top_k < radm);
const bool has_p = (top_p > 0.0f && top_p < 1.0f);
const device T* src = LOGITS + size_t(row) * size_t(STRIDE);

auto read_scaled = [&](uint col, thread bool& ok) -> float {
    if constexpr (MASK != 0) if (SUPPRESS[col]) { ok = false; return 0.0f; }
    float raw = float(src[col]);
    if (isnan(raw) || raw == -INFINITY) { ok = false; return 0.0f; }
    if constexpr (SCAP != 0) raw = sc_cap * metal::precise::tanh(raw * sc_inv);
    ok = true;
    return raw * inv_t;
};

if (!has_k && !has_p) {
    float km = rsum;
    if (min_p > 0.0f) {
        float loc = 0.0f;
        for (uint col = tid; col < uint(V); col += 256u) {
            bool ok;
            const float v = read_scaled(col, ok);
            if (ok && v >= min_p_cut) loc += metal::exp(v - rmax);
        }
        loc = simd_sum(loc);
        threadgroup float ps[8];
        if (thread_index_in_simdgroup == 0u) ps[simdgroup_index_in_threadgroup] = loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            km = 0.0f;
            for (uint s = 0u; s < 8u; ++s) km += ps[s];
        }
    }
    if (tid == 0u) {
        VROW[ro + 0u] = rmax;
        VROW[ro + 1u] = min_p_cut;
        VROW[ro + 2u] = as_type<float>(int(V));
        VROW[ro + 3u] = (km > 0.0f) ? km : 1.0f;
    }
    return;
}

constexpr uint NBINS = 512;
constexpr float SPAN = 20.0f;
constexpr float INV_STEP = float(NBINS - 2) / SPAN;
threadgroup atomic_uint bin_cnt[NBINS];
threadgroup atomic_uint bin_mass[NBINS];
for (uint i = tid; i < NBINS; i += 256u) {
    atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&bin_mass[i], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float mscale = 536870912.0f / rsum;
for (uint col = tid; col < uint(V); col += 256u) {
    bool ok;
    const float v = read_scaled(col, ok);
    if (!ok || v < min_p_cut) continue;
    const float diff = rmax - v;
    uint bin;
    if (diff <= 0.0f) bin = 0u;
    else if (diff >= SPAN) bin = NBINS - 1u;
    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
    atomic_fetch_add_explicit(&bin_cnt[bin], 1u, memory_order_relaxed);
    const uint mq = uint(metal::exp(-diff) * mscale + 0.5f);
    if (mq > 0u) atomic_fetch_add_explicit(&bin_mass[bin], mq, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup uint cut_bin;
threadgroup uint prev_cnt;
threadgroup float bin_hi;
threadgroup float bin_lo;
if (tid == 0u) {
    const uint k_lim = has_k ? top_k : radm;
    const float p_lim = has_p ? top_p : 2.0f;
    uint cc = 0u;
    float cm = 0.0f;
    uint cb = NBINS - 1u;
    for (uint i = 0u; i < NBINS; ++i) {
        const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
        const float bm = float(atomic_load_explicit(&bin_mass[i], memory_order_relaxed)) / 536870912.0f;
        if (bc > 0u && (cc + bc >= k_lim || cm + bm >= p_lim)) {
            cb = i;
            break;
        }
        cc += bc;
        cm += bm;
    }
    cut_bin = cb;
    prev_cnt = cc;
    if (cb == 0u) { bin_hi = rmax; bin_lo = rmax; }
    else if (cb == NBINS - 1u) { bin_hi = rmax - SPAN; bin_lo = -INFINITY; }
    else {
        bin_hi = rmax - float(cb - 1u) / INV_STEP;
        bin_lo = rmax - float(cb) / INV_STEP;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr uint BCAP = 512;
threadgroup float b_val[BCAP];
threadgroup int b_id[BCAP];
threadgroup atomic_uint b_n;
if (tid == 0u) atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint cb = cut_bin;
float loc_above = 0.0f;
float loc_in_bin = 0.0f;
float loc_min_above = INFINITY;
float loc_min_in_bin = INFINITY;
for (uint col = tid; col < uint(V); col += 256u) {
    bool ok;
    const float v = read_scaled(col, ok);
    if (!ok || v < min_p_cut) continue;
    const float diff = rmax - v;
    uint bin;
    if (diff <= 0.0f) bin = 0u;
    else if (diff >= SPAN) bin = NBINS - 1u;
    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
    if (bin < cb) {
        loc_above += metal::exp(v - rmax);
        loc_min_above = min(loc_min_above, v);
    } else if (bin == cb) {
        loc_in_bin += metal::exp(v - rmax);
        loc_min_in_bin = min(loc_min_in_bin, v);
        const uint pos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
        if (pos < BCAP) {
            b_val[pos] = v;
            b_id[pos] = int(col);
        }
    }
}
loc_above = simd_sum(loc_above);
loc_in_bin = simd_sum(loc_in_bin);
loc_min_above = simd_min(loc_min_above);
loc_min_in_bin = simd_min(loc_min_in_bin);
threadgroup float sg_above[8];
threadgroup float sg_in_bin[8];
threadgroup float sg_min_above[8];
threadgroup float sg_min_in_bin[8];
if (thread_index_in_simdgroup == 0u) {
    sg_above[simdgroup_index_in_threadgroup] = loc_above;
    sg_in_bin[simdgroup_index_in_threadgroup] = loc_in_bin;
    sg_min_above[simdgroup_index_in_threadgroup] = loc_min_above;
    sg_min_in_bin[simdgroup_index_in_threadgroup] = loc_min_in_bin;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float exact_above = 0.0f;
    float exact_in_bin = 0.0f;
    float min_above = INFINITY;
    float min_in_bin = INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        exact_above += sg_above[s];
        exact_in_bin += sg_in_bin[s];
        min_above = min(min_above, sg_min_above[s]);
        min_in_bin = min(min_in_bin, sg_min_in_bin[s]);
    }
    const uint bn = atomic_load_explicit(&b_n, memory_order_relaxed);
    const uint k_lim = has_k ? top_k : radm;
    const float p_lim_sum = has_p ? (top_p * rsum) : (rsum * 2.0f);
    if (bn == 0u || bn > BCAP) {
        VROW[ro + 0u] = rmax;
        if (exact_above > 0.0f && (prev_cnt >= k_lim || exact_above >= p_lim_sum)) {
            VROW[ro + 1u] = (min_above < INFINITY) ? min_above : bin_hi;
            VROW[ro + 2u] = as_type<float>(int(V));
            VROW[ro + 3u] = exact_above;
        } else {
            const float min_le = min(min_above, min_in_bin);
            const float exact_le = exact_above + exact_in_bin;
            VROW[ro + 1u] = (min_le < INFINITY) ? min_le : max(bin_lo, min_p_cut);
            VROW[ro + 2u] = as_type<float>(int(V));
            VROW[ro + 3u] = (exact_le > 0.0f) ? exact_le : rsum;
        }
        return;
    }
    for (uint i = 1u; i < bn; ++i) {
        const float vv = b_val[i];
        const int ii = b_id[i];
        int j = int(i) - 1;
        while (j >= 0 && (vv > b_val[j] || (vv == b_val[j] && ii < b_id[j]))) {
            b_val[j + 1] = b_val[j];
            b_id[j + 1] = b_id[j];
            --j;
        }
        b_val[j + 1] = vv;
        b_id[j + 1] = ii;
    }
    uint cc = prev_cnt;
    float cm = exact_above;
    float cl = b_val[0];
    int cid = b_id[0];
    for (uint i = 0u; i < bn; ++i) {
        cm += metal::exp(b_val[i] - rmax);
        ++cc;
        cl = b_val[i];
        cid = b_id[i];
        if (cc >= k_lim || cm >= p_lim_sum) break;
    }
    VROW[ro + 0u] = rmax;
    VROW[ro + 1u] = cl;
    VROW[ro + 2u] = as_type<float>(cid);
    VROW[ro + 3u] = (cm > 0.0f) ? cm : 1.0f;
}
