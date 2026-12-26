const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid & 31u;
const uint sg = tid >> 5;
const int q_pos = dims[0];
const int P = dims[1];
threadgroup atomic_uint hist[256];
threadgroup uint st[3];
threadgroup uint part_g[32];
threadgroup uint part_e[32];
uint prefix = 0u, pmask = 0u, need = uint(SEL_K);
const int P_round = (P + 31) & ~31;
for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - 8 * pass);
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pass == 0) {
        for (int i = int(tid); i < P_round; i += 1024) {
            const bool in = i < P;
            const uint bin = in ? (msv_score_key(scores[i]) >> 24) : 256u;
            const uint mm = uint(metal::simd_vote::vote_t(metal::simd_ballot(in)));
            if (mm != 0u) {
                const ushort fl = ushort(ctz(mm));
                const uint b0 = metal::simd_shuffle(bin, fl);
                const uint m0 = uint(metal::simd_vote::vote_t(metal::simd_ballot(in && bin == b0)));
                if (in) {
                    if (bin == b0) {
                        if (lane == fl) atomic_fetch_add_explicit(&hist[b0], popcount(m0), memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
            }
        }
    } else {
        for (int i = int(tid); i < P; i += 1024) {
            const uint k = msv_score_key(scores[i]);
            if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint hi = 255u - lane * 8u;
        uint tot = 0u;
        for (uint j = 0u; j < 8u; ++j) tot += atomic_load_explicit(&hist[hi - j], memory_order_relaxed);
        const uint before = metal::simd_prefix_exclusive_sum(tot);
        if (before < need && before + tot >= need) {
            uint acc = before;
            uint j = 0u;
            for (; j < 8u; ++j) {
                const uint c = atomic_load_explicit(&hist[hi - j], memory_order_relaxed);
                if (acc + c >= need) break;
                acc += c;
            }
            st[0] = prefix | ((hi - j) << shift);
            st[1] = pmask | (255u << shift);
            st[2] = need - acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = st[0];
    pmask = st[1];
    need = st[2];
}
const uint thr = prefix;
const int c_sg = ((P + 31) / 32 + 31) & ~31;
const int s0 = int(sg) * c_sg;
const int s1 = metal::min(P, s0 + c_sg);
uint sg_g = 0u, sg_e = 0u;
for (int base = s0; base < s1; base += 32) {
    const int i = base + int(lane);
    const bool in = i < s1;
    const uint k = in ? msv_score_key(scores[i]) : 0u;
    sg_g += popcount(uint(metal::simd_vote::vote_t(metal::simd_ballot(in && k > thr))));
    sg_e += popcount(uint(metal::simd_vote::vote_t(metal::simd_ballot(in && k == thr))));
}
if (lane == 0u) { part_g[sg] = sg_g; part_e[sg] = sg_e; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    const uint gv = part_g[lane];
    const uint ev = part_e[lane];
    const uint eb = metal::simd_prefix_exclusive_sum(ev);
    const uint tk = eb >= need ? 0u : metal::min(ev, need - eb);
    part_g[lane] = metal::simd_prefix_exclusive_sum(gv + tk);
    part_e[lane] = tk;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint pos = part_g[sg];
const uint take = part_e[sg];
uint taken = 0u;
const uint lmask = (1u << lane) - 1u;
for (int base = s0; base < s1; base += 32) {
    const int i = base + int(lane);
    const bool in = i < s1;
    const uint k = in ? msv_score_key(scores[i]) : 0u;
    const bool is_g = in && k > thr;
    const bool is_e = in && k == thr;
    const uint em = uint(metal::simd_vote::vote_t(metal::simd_ballot(is_e)));
    const uint er = taken + popcount(em & lmask);
    const bool keep = is_g || (is_e && er < take);
    const uint km = uint(metal::simd_vote::vote_t(metal::simd_ballot(keep)));
    if (keep) {
        const uint dst = pos + popcount(km & lmask);
        const bool valid = (i + 1) * KPOOL - 1 <= q_pos;
        for (int c = 0; c < KPOOL; ++c) out[int(dst) * KPOOL + c] = valid ? i * KPOOL + c : -1;
    }
    pos += popcount(km);
    taken += popcount(em);
}
for (int col = SEL_K * KPOOL + int(tid); col < OUT_W; col += 1024) {
    int v = -1;
    if (col >= TOPK_W && col < TOPK_W + TAIL_W) {
        const int t = col - TOPK_W;
        const int tail_count = (q_pos + 1) % KPOOL;
        if (t < tail_count) v = q_pos + 1 - tail_count + t;
    }
    out[col] = v;
}
