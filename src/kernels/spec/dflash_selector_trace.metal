// DFlash2 greedy selector edge dot + path trace over rescored top-K candidates.
// Supports dense float codebooks (CB_BITS == 0) and affine-quantized uint32 codebooks (CB_BITS > 0).
// 1 threadgroup of min(K, 16) * 32 threads (max 512 threads so K == 32 never hits the 1024-thread TG limit).
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
constexpr uint NSG = (K < 16u) ? K : 16u;
threadgroup float sh_scores[32];
threadgroup int shared_prev;
constexpr uint CB_WORDS = (CB_BITS > 0) ? ((RANK * CB_BITS) / 32u) : 0u;
constexpr uint CB_NGRP = (CB_BITS > 0) ? (RANK / CB_GS) : 0u;

for (uint t = 0; t < M; ++t) {
    int prev = (t == 0) ? anchor[0] : shared_prev;
    const device T* hpt = hp + (size_t)t * RANK;
    for (uint j = sg; j < K; j += NSG) {
        int cand = top_ids[t * K + j];
        float e_acc = 0.0f;
        for (uint d = lane; d < RANK; d += 32) {
            float pv = msv_cb_read<T>(pred_w, pred_s, pred_b, (size_t)prev, d, RANK, CB_WORDS, CB_NGRP, CB_BITS, CB_GS);
            float sv = msv_cb_read<T>(succ_w, succ_s, succ_b, (size_t)cand, d, RANK, CB_WORDS, CB_NGRP, CB_BITS, CB_GS);
            e_acc += pv * float(hpt[d]) * sv;
        }
        float edge = simd_sum(e_acc);
        if (lane == 0) sh_scores[j] = top_unary[t * K + j] + edge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        uint win = 0;
        bool has_valid = false;
        float best = -INFINITY;
        for (uint j = 0; j < K; ++j) {
            float v = sh_scores[j];
            if (!isnan(v) && (!has_valid || v > best)) {
                best = v;
                win = j;
                has_valid = true;
            }
        }
        int tok = top_ids[t * K + win];
        out_ids[t] = tok;
        shared_prev = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
