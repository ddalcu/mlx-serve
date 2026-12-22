// Inkling 2 verify/batched MoE: fused topK router selection + BM=16 expert tile grouping in one launch
// (bit-identical to topk.metal + group.metal with BM=16, supporting S <= 128, N = S * KSEL <= 1024).
// grid (TG, 1, 1), threadgroup (TG, 1, 1) with TG = RPAR * E.
// Outputs: IDX [1, S, KSEL] u32, WTS [1, S, KSEL] f32, TEXP [MAX_TILES] u32, TCNT [MAX_TILES] u32, TPICK [MAX_TILES * 16] u32.
constexpr uint NSG = TG / 32;
constexpr uint RPAR = TG / E;
threadgroup float key[RPAR * E];
threadgroup float raw[RPAR * KRANK];
threadgroup uint sel_r[RPAR * KRANK];
threadgroup uint idx_s[MAXN];
threadgroup uint sg_sums[NSG];
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint S = SC_shape[0];
const uint N = S * uint(KSEL);
const uint MAX_TILES = min(N, uint(E) + (N - 1u) / 16u);
const uint slot_r = tid / uint(E);
const uint e = tid % uint(E);
const float rb_e = RB[e];

for (uint r0 = 0; r0 < S; r0 += RPAR) {
    const uint r = r0 + slot_r;
    float sig = 0.0f;
    if (r < S) {
        sig = 1.0f / (1.0f + exp(-SC[r * uint(E) + e]));
        key[slot_r * uint(E) + e] = sig + rb_e;
        if (e < uint(KRANK)) {
            sel_r[slot_r * uint(KRANK) + e] = e;
            raw[slot_r * uint(KRANK) + e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < S) {
        const float mine = key[slot_r * uint(E) + e];
        uint rank = 0;
        const uint kb = slot_r * uint(E);
        for (uint f = 0; f < uint(E); ++f) {
            rank += (key[kb + f] > mine || (key[kb + f] == mine && f < e)) ? 1u : 0u;
        }
        if (rank < uint(KRANK) && mine == mine) {
            sel_r[slot_r * uint(KRANK) + rank] = e;
            raw[slot_r * uint(KRANK) + rank] = sig;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < S && e < uint(KSEL)) {
        float tot = 0.0f;
        for (uint k = 0; k < uint(KNORM); ++k) tot += raw[slot_r * uint(KRANK) + k];
        const uint ex = sel_r[slot_r * uint(KRANK) + e];
        idx_s[r * uint(KSEL) + e] = ex;
        IDX[r * uint(KSEL) + e] = ex;
        WTS[r * uint(KSEL) + e] = raw[slot_r * uint(KRANK) + e] / (tot + 1e-20f) * PR[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

uint cnt = 0;
if (tid < uint(E)) {
    for (uint p = 0; p < N; ++p) cnt += (idx_s[p] == tid) ? 1u : 0u;
}
const uint my_tiles = (cnt + 15u) >> 4;
const uint sg_off = simd_prefix_exclusive_sum(my_tiles);
const uint sg_tot = simd_sum(my_tiles);
if (lane == 0u) sg_sums[sg] = sg_tot;
threadgroup_barrier(mem_flags::mem_threadgroup);

uint sg_base = 0, tot = 0;
for (uint s = 0; s < NSG; ++s) {
    if (s < sg) sg_base += sg_sums[s];
    tot += sg_sums[s];
}

if (tid < uint(E) && cnt > 0u) {
    const uint base = sg_base + sg_off;
    for (uint t = 0; t < my_tiles; ++t) {
        TEXP[base + t] = tid;
        TCNT[base + t] = min(16u, cnt - (t << 4));
    }
    uint k = 0;
    for (uint p = 0; p < N; ++p) {
        if (idx_s[p] == tid) {
            TPICK[((base + (k >> 4)) << 4) + (k & 15u)] = p;
            ++k;
        }
    }
}
for (uint t = tot + tid; t < MAX_TILES; t += TG) {
    TEXP[t] = 0xFFFFFFFFu;
    TCNT[t] = 0u;
}
