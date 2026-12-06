// Inkling 2: sharded max / exp-mass / argmax (+ optional certified top-K collector) over [B * W, STRIDE] verify logits.
// Supports inline softcap (SCAP != 0), fast greedy (GREEDY != 0), and certified top-K output (FAST != 0).
// grid (SHARDS * 256, B * W, 1), threadgroup (256, 1, 1).
// LPARAMS [B, 4] f32 = { temp, float(top_k), top_p, min_p }; SC_PARAM [2] f32 = { softcap, 1.0f / softcap }.
// PMASS [B * W, SHARDS, FAST ? 5 : 4] f32 = { max_scaled_logit, sum_exp, float(admitted), as_type<float>(argmax_id)[, shard_floor] }.
const uint row = threadgroup_position_in_grid.y;
const uint shard = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint b = row / uint(W);
const float temp = LPARAMS[b * 4u + 0u];
const uint top_k_p = uint(LPARAMS[b * 4u + 1u]);
const bool sampled = (GREEDY == 0) && (temp > 0.0f) && (FAST == 0 || top_k_p != 1u);
const float inv_t = sampled ? (1.0f / temp) : 1.0f;
const float sc_cap = (SCAP != 0) ? SC_PARAM[0] : 1.0f;
const float sc_inv = (SCAP != 0) ? SC_PARAM[1] : 1.0f;

// Round chunk up to a multiple of 4 so `lo` is always 4-element aligned for vec<T, 4> loads.
const uint chunk = (((uint(V) + uint(SHARDS) - 1u) / uint(SHARDS)) + 3u) & ~3u;
const uint lo = shard * chunk;
const uint hi = min(uint(V), lo + chunk);
const device T* src = LOGITS + size_t(row) * size_t(STRIDE);

if constexpr (GREEDY != 0) {
    float mx = -INFINITY;
    int best_id = int(V);
    uint adm = 0u;
    auto proc_g = [&](uint col, float raw) {
        if constexpr (MASK != 0) {
            if (SUPPRESS[col]) return;
        }
        if (isnan(raw) || raw == -INFINITY) return;
        ++adm;
        if (raw > mx || (raw == mx && int(col) < best_id)) {
            mx = raw;
            best_id = int(col);
        }
    };
    if constexpr ((STRIDE % 4) == 0) {
        const uint vec_hi = (hi > lo) ? (lo + ((hi - lo) & ~3u)) : lo;
        for (uint col = lo + tid * 4u; col < vec_hi; col += 1024u) {
            const vec<T, 4> q4 = *(const device vec<T, 4>*)(src + col);
            proc_g(col + 0u, float(q4.x));
            proc_g(col + 1u, float(q4.y));
            proc_g(col + 2u, float(q4.z));
            proc_g(col + 3u, float(q4.w));
        }
        if (vec_hi + tid < hi) {
            proc_g(vec_hi + tid, float(src[vec_hi + tid]));
        }
    } else {
        for (uint col = lo + tid; col < hi; col += 256u) {
            proc_g(col, float(src[col]));
        }
    }
    float smx = mx;
    int sbi = best_id;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float om = simd_shuffle_xor(smx, off);
        const int oi = simd_shuffle_xor(sbi, off);
        if (om > smx || (om == smx && oi < sbi)) { smx = om; sbi = oi; }
    }
    const uint sadm = simd_sum(adm);
    threadgroup float tg_mx[8];
    threadgroup int tg_id[8];
    threadgroup uint tg_adm[8];
    if (lane == 0u) {
        tg_mx[sg] = smx;
        tg_id[sg] = sbi;
        tg_adm[sg] = sadm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gmx = tg_mx[0];
        int gid = tg_id[0];
        uint gadm = tg_adm[0];
        for (uint s = 1u; s < 8u; ++s) {
            gadm += tg_adm[s];
            if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                gmx = tg_mx[s];
                gid = tg_id[s];
            }
        }
        if constexpr (SCAP != 0) {
            if (isfinite(gmx)) gmx = sc_cap * metal::precise::tanh(gmx * sc_inv);
        }
        constexpr uint pstride = (FAST != 0) ? 5u : 4u;
        const size_t out = (size_t(row) * uint(SHARDS) + shard) * pstride;
        PMASS[out + 0u] = gmx;
        PMASS[out + 1u] = 0.0f;
        PMASS[out + 2u] = float(gadm);
        PMASS[out + 3u] = as_type<float>(gid);
        if constexpr (FAST != 0) PMASS[out + 4u] = -INFINITY;
    }
} else {
    float mx = -INFINITY;
    int best_id = int(V);
    float sum = 0.0f;
    uint adm = 0u;

    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int ti0 = int(V), ti1 = int(V), ti2 = int(V), ti3 = int(V);
    float drop_max = -INFINITY;

    auto process = [&](uint col, float raw_in) {
        if constexpr (MASK != 0) {
            if (SUPPRESS[col]) return;
        }
        if (isnan(raw_in) || raw_in == -INFINITY) return;
        float raw = raw_in;
        if constexpr (SCAP != 0) {
            raw = sc_cap * metal::precise::tanh(raw * sc_inv);
        }
        const float v = raw * inv_t;
        ++adm;
        if (v > mx || (v == mx && int(col) < best_id)) {
            if (sampled && mx > -INFINITY && v > mx) sum *= metal::exp(mx - v);
            mx = v;
            best_id = int(col);
        }
        if (sampled) {
            sum += metal::exp(v - mx);
            if constexpr (FAST != 0) {
                const int ic = int(col);
                if (v > tv3 || (v == tv3 && ic < ti3)) {
                    if (tv3 > drop_max) drop_max = tv3;
                    if (v > tv0 || (v == tv0 && ic < ti0)) {
                        tv3 = tv2; ti3 = ti2;
                        tv2 = tv1; ti2 = ti1;
                        tv1 = tv0; ti1 = ti0;
                        tv0 = v; ti0 = ic;
                    } else if (v > tv1 || (v == tv1 && ic < ti1)) {
                        tv3 = tv2; ti3 = ti2;
                        tv2 = tv1; ti2 = ti1;
                        tv1 = v; ti1 = ic;
                    } else if (v > tv2 || (v == tv2 && ic < ti2)) {
                        tv3 = tv2; ti3 = ti2;
                        tv2 = v; ti2 = ic;
                    } else {
                        tv3 = v; ti3 = ic;
                    }
                } else {
                    if (v > drop_max) drop_max = v;
                }
            }
        }
    };

    if constexpr ((STRIDE % 4) == 0) {
        const uint vec_hi = (hi > lo) ? (lo + ((hi - lo) & ~3u)) : lo;
        for (uint col = lo + tid * 4u; col < vec_hi; col += 1024u) {
            const vec<T, 4> q4 = *(const device vec<T, 4>*)(src + col);
            process(col + 0u, float(q4.x));
            process(col + 1u, float(q4.y));
            process(col + 2u, float(q4.z));
            process(col + 3u, float(q4.w));
        }
        if (vec_hi + tid < hi) {
            process(vec_hi + tid, float(src[vec_hi + tid]));
        }
    } else {
        for (uint col = lo + tid; col < hi; col += 256u) {
            process(col, float(src[col]));
        }
    }

    float smx = mx;
    int sbi = best_id;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float om = simd_shuffle_xor(smx, off);
        const int oi = simd_shuffle_xor(sbi, off);
        if (om > smx || (om == smx && oi < sbi)) { smx = om; sbi = oi; }
    }
    float ssum = sampled && mx > -INFINITY ? (sum * metal::exp(mx - smx)) : 0.0f;
    if (sampled) ssum = simd_sum(ssum);
    uint sadm = simd_sum(adm);

    threadgroup float tg_mx[8];
    threadgroup int tg_id[8];
    threadgroup float tg_sum[8];
    threadgroup uint tg_adm[8];
    if (lane == 0u) {
        tg_mx[sg] = smx;
        tg_id[sg] = sbi;
        tg_sum[sg] = ssum;
        tg_adm[sg] = sadm;
    }

    if constexpr (FAST == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gmx = tg_mx[0];
            int gid = tg_id[0];
            uint gadm = tg_adm[0];
            for (uint s = 1u; s < 8u; ++s) {
                gadm += tg_adm[s];
                if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                    gmx = tg_mx[s];
                    gid = tg_id[s];
                }
            }
            float gsum = 0.0f;
            if (sampled && gmx > -INFINITY) {
                for (uint s = 0u; s < 8u; ++s) {
                    if (tg_mx[s] > -INFINITY) gsum += tg_sum[s] * metal::exp(tg_mx[s] - gmx);
                }
            }
            const size_t out = (size_t(row) * uint(SHARDS) + shard) * 4u;
            PMASS[out + 0u] = gmx;
            PMASS[out + 1u] = gsum;
            PMASS[out + 2u] = float(gadm);
            PMASS[out + 3u] = as_type<float>(gid);
        }
    } else {
        const float sdrop = sampled ? simd_max(drop_max) : -INFINITY;
        threadgroup float tg_drop[8];
        if (lane == 0u) tg_drop[sg] = sdrop;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float sh_floor;
        threadgroup float sh_gmx;
        threadgroup int sh_gid;
        threadgroup float sh_gsum;
        threadgroup uint sh_gadm;
        if (tid == 0u) {
            float gmx = tg_mx[0];
            int gid = tg_id[0];
            uint gadm = tg_adm[0];
            float gdrop = tg_drop[0];
            for (uint s = 1u; s < 8u; ++s) {
                gadm += tg_adm[s];
                gdrop = max(gdrop, tg_drop[s]);
                if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                    gmx = tg_mx[s];
                    gid = tg_id[s];
                }
            }
            float gsum = 0.0f;
            if (sampled && gmx > -INFINITY) {
                for (uint s = 0u; s < 8u; ++s) {
                    if (tg_mx[s] > -INFINITY) gsum += tg_sum[s] * metal::exp(tg_mx[s] - gmx);
                }
            }
            sh_gmx = gmx;
            sh_gid = gid;
            sh_gsum = gsum;
            sh_gadm = gadm;
            sh_floor = gdrop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tight threshold search over the 256*4 register candidates so count(v > eff_floor) <= TOPK_CAP.
        threadgroup uint tg_cnt_sg[8];
        threadgroup uint tg_total_cnt;
        auto count_gt = [&](float thr) -> uint {
            const uint lc = (tv0 > thr ? 1u : 0u) + (tv1 > thr ? 1u : 0u) + (tv2 > thr ? 1u : 0u) + (tv3 > thr ? 1u : 0u);
            const uint sc = simd_sum(lc);
            if (lane == 0u) tg_cnt_sg[sg] = sc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint tot = 0u;
                for (uint s = 0u; s < 8u; ++s) tot += tg_cnt_sg[s];
                tg_total_cnt = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return tg_total_cnt;
        };

        float eff_floor = sh_floor;
        if (sampled && isfinite(sh_gmx) && sh_gmx > sh_floor) {
            const uint tot_all = count_gt(eff_floor);
            if (tot_all > uint(TOPK_CAP)) {
                float lo_t = isfinite(eff_floor) ? max(eff_floor, sh_gmx - 64.0f) : (sh_gmx - 64.0f);
                float hi_t = sh_gmx;
                if (count_gt(lo_t) <= uint(TOPK_CAP)) {
                    hi_t = lo_t;
                } else {
                    for (uint it = 0u; it < 10u; ++it) {
                        const float mid = 0.5f * lo_t + 0.5f * hi_t;
                        if (count_gt(mid) > uint(TOPK_CAP)) lo_t = mid;
                        else hi_t = mid;
                    }
                }
                eff_floor = max(sh_floor, hi_t);
            }
        }

        constexpr uint KCAP = (TOPK_CAP > 0) ? uint(TOPK_CAP) : 1u;
        threadgroup float tg_cv[KCAP];
        threadgroup int tg_ci[KCAP];
        threadgroup atomic_uint tg_cn;
        if (tid == 0u) atomic_store_explicit(&tg_cn, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sampled) {
            const float fl = eff_floor;
            auto push = [&](float vv, int ii) {
                if (vv > fl) {
                    const uint pos = atomic_fetch_add_explicit(&tg_cn, 1u, memory_order_relaxed);
                    if (pos < uint(TOPK_CAP)) {
                        tg_cv[pos] = vv;
                        tg_ci[pos] = ii;
                    }
                }
            };
            push(tv0, ti0);
            push(tv1, ti1);
            push(tv2, ti2);
            push(tv3, ti3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float final_floor = eff_floor;
            const size_t cbase = (size_t(row) * uint(SHARDS) + shard) * uint(TOPK_CAP);
            if (!sampled) {
                for (uint i = 0u; i < uint(TOPK_CAP); ++i) {
                    PCAND_VAL[cbase + i] = -INFINITY;
                    PCAND_ID[cbase + i] = int(V);
                }
                final_floor = -INFINITY;
            } else {
                const uint cn = atomic_load_explicit(&tg_cn, memory_order_relaxed);
                if (cn > uint(TOPK_CAP)) {
                    final_floor = sh_gmx;
                    for (uint i = 0u; i < uint(TOPK_CAP); ++i) {
                        PCAND_VAL[cbase + i] = -INFINITY;
                        PCAND_ID[cbase + i] = int(V);
                    }
                } else {
                    for (uint i = 1u; i < cn; ++i) {
                        const float vv = tg_cv[i];
                        const int ii = tg_ci[i];
                        int j = int(i) - 1;
                        while (j >= 0 && (vv > tg_cv[j] || (vv == tg_cv[j] && ii < tg_ci[j]))) {
                            tg_cv[j + 1] = tg_cv[j];
                            tg_ci[j + 1] = tg_ci[j];
                            --j;
                        }
                        tg_cv[j + 1] = vv;
                        tg_ci[j + 1] = ii;
                    }
                    for (uint i = 0u; i < cn; ++i) {
                        PCAND_VAL[cbase + i] = tg_cv[i];
                        PCAND_ID[cbase + i] = tg_ci[i];
                    }
                    for (uint i = cn; i < uint(TOPK_CAP); ++i) {
                        PCAND_VAL[cbase + i] = -INFINITY;
                        PCAND_ID[cbase + i] = int(V);
                    }
                }
            }
            const size_t out = (size_t(row) * uint(SHARDS) + shard) * 5u;
            PMASS[out + 0u] = sh_gmx;
            PMASS[out + 1u] = sh_gsum;
            PMASS[out + 2u] = float(sh_gadm);
            PMASS[out + 3u] = as_type<float>(sh_gid);
            PMASS[out + 4u] = final_floor;
        }
    }
}
