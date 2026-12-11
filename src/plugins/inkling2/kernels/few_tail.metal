// Inkling 2, a few rows: reduce grouped DN [S * KSEL, 1, D] (T) into the MLP short conv + residual RES -> HOUT
// [1, S, D] (T), and either write verify conv windows WIN [NSLOT, KT - 1 + RPS, SW] f32 (OPEN) or write the updated
// conv state WIN [NSLOT, KT - 1, SW] f32 directly (STATE): the S rows are NSLOT slots of RPS rows, each behind ST.
// PAR == 0: legacy 2-pass across e < D via XM.
// PAR == 1 (NAX): slots parallelized across e < NSLOT * D with an in-register conv window (no XM unless TREE && RPS > 16).
const uint e = thread_position_in_grid.x;
const uint S = RES_shape[1];
const uint NSLOT = ST_shape[0];
const uint RPS = S / NSLOT;
const uint D = RES_shape[2];
const uint SW = ST_shape[2];
const uint OFF = SW - D;
const uint nd = PAR ? (NSLOT * D) : D;
if (e < nd) {
    if constexpr (!PAR) {
        const uint c = e;
        for (uint s = 0; s < S; ++s) {
            float x = 0.0f;
            for (uint k = 0; k < KSEL; ++k) {
                const uint at = s * KSEL + k;
                x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[at];
            }
            const T xm = T(x);
            XM[s * D + c] = xm;
            if constexpr (OPEN) {
                WIN[((s / RPS) * (KT - 1 + RPS) + KT - 1 + s % RPS) * SW + OFF + c] = float(xm);
            }
        }
        float mw[KT];
        for (uint j = 0; j < KT; ++j) mw[j] = float(MW[c * KT + j]);
        for (uint s = 0; s < S; ++s) {
            const uint slot = s / RPS;
            const uint pos = s % RPS;
            float y = 0.0f;
            float last_x = 0.0f;
            for (uint j = 0; j < KT; ++j) {
                int p;
                if constexpr (TREE) {
                    p = int(pos);
                    for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + uint(p)] : (p - 1);
                } else {
                    p = int(pos) + int(j) - int(KT - 1);
                }
                float wv;
                if (p < 0) wv = ST[(slot * (KT - 1) + uint(int(KT - 1) + p)) * SW + OFF + c];
                else wv = float(XM[(slot * RPS + uint(p)) * D + c]);
                y += wv * mw[j];
                if (j + 1 == KT) last_x = wv;
            }
            y = float(WT(y));
            HOUT[s * D + c] = T(RES[s * D + c] + float(T((y + last_x) * PR[0])));
        }
        if constexpr (STATE) {
            for (uint slot = 0; slot < NSLOT; ++slot) {
                for (uint j = 0; j < KT - 1; ++j) {
                    const uint at = RPS + j;
                    float val;
                    if (at < KT - 1) val = ST[(slot * (KT - 1) + at) * SW + OFF + c];
                    else val = float(XM[(slot * RPS + at - (KT - 1)) * D + c]);
                    WIN[(slot * (KT - 1) + j) * SW + OFF + c] = val;
                }
            }
        }
    } else {
        const uint slot = e / D;
        const uint c = e % D;
        float mw[KT];
        for (uint j = 0; j < KT; ++j) mw[j] = float(MW[c * KT + j]);
        if constexpr (!TREE) {
            float hist[KT];
            for (uint j = 0; j + 1 < KT; ++j) hist[j] = ST[(slot * (KT - 1) + j) * SW + OFF + c];
            for (uint pos = 0; pos < RPS; ++pos) {
                const uint s = slot * RPS + pos;
                float x = 0.0f;
                for (uint k = 0; k < KSEL; ++k) {
                    const uint at = s * KSEL + k;
                    x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[at];
                }
                const float xmf = float(T(x));
                hist[KT - 1] = xmf;
                if constexpr (OPEN) {
                    WIN[(slot * (KT - 1 + RPS) + KT - 1 + pos) * SW + OFF + c] = xmf;
                }
                float y = 0.0f;
                for (uint j = 0; j < KT; ++j) y += hist[j] * mw[j];
                y = float(WT(y));
                HOUT[s * D + c] = T(RES[s * D + c] + float(T((y + xmf) * PR[0])));
                for (uint j = 0; j + 1 < KT; ++j) hist[j] = hist[j + 1];
            }
            if constexpr (STATE) {
                for (uint j = 0; j + 1 < KT; ++j) {
                    WIN[(slot * (KT - 1) + j) * SW + OFF + c] = hist[j];
                }
            }
        } else {
            constexpr uint MAX_TREE = 16;
            float xm_loc[MAX_TREE];
            for (uint pos = 0; pos < RPS; ++pos) {
                const uint s = slot * RPS + pos;
                float x = 0.0f;
                for (uint k = 0; k < KSEL; ++k) {
                    const uint at = s * KSEL + k;
                    x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[at];
                }
                const T xm = T(x);
                const float xmf = float(xm);
                if (RPS <= MAX_TREE) xm_loc[pos] = xmf;
                else XM[s * D + c] = xm;
                if constexpr (OPEN) {
                    WIN[(slot * (KT - 1 + RPS) + KT - 1 + pos) * SW + OFF + c] = xmf;
                }
            }
            for (uint pos = 0; pos < RPS; ++pos) {
                const uint s = slot * RPS + pos;
                float y = 0.0f;
                float last_x = 0.0f;
                for (uint j = 0; j < KT; ++j) {
                    int p = int(pos);
                    for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + uint(p)] : (p - 1);
                    float wv;
                    if (p < 0) {
                        wv = ST[(slot * (KT - 1) + uint(int(KT - 1) + p)) * SW + OFF + c];
                    } else if (RPS <= MAX_TREE) {
                        wv = xm_loc[uint(p)];
                    } else {
                        wv = float(XM[(slot * RPS + uint(p)) * D + c]);
                    }
                    y += wv * mw[j];
                    if (j + 1 == KT) last_x = wv;
                }
                y = float(WT(y));
                HOUT[s * D + c] = T(RES[s * D + c] + float(T((y + last_x) * PR[0])));
            }
            if constexpr (STATE) {
                for (uint j = 0; j + 1 < KT; ++j) {
                    const uint at = RPS + j;
                    float val;
                    if (at < KT - 1) val = ST[(slot * (KT - 1) + at) * SW + OFF + c];
                    else if (RPS <= MAX_TREE) val = xm_loc[at - (KT - 1)];
                    else val = float(XM[(slot * RPS + at - (KT - 1)) * D + c]);
                    WIN[(slot * (KT - 1) + j) * SW + OFF + c] = val;
                }
            }
        }
    }
    return;
}
if constexpr (OPEN) {
    const uint we = e - nd;
    const uint st_elems = NSLOT * (KT - 1) * SW;
    if (we < st_elems) {
        const uint slot = we / ((KT - 1) * SW);
        WIN[slot * (KT - 1 + RPS) * SW + we % ((KT - 1) * SW)] = ST[we];
        return;
    }
    const uint re = we - st_elems;
    const uint r = re / OFF;
    const uint col = re % OFF;
    const uint C = KP_shape[2];
    float val;
    if (col < C) val = float(KP[size_t(r) * KP_strides[1] + col]);
    else if (col < 2 * C) val = float(VP[size_t(r) * VP_strides[1] + col - C]);
    else val = float(OP[r * D + col - 2 * C]);
    WIN[((r / RPS) * (KT - 1 + RPS) + KT - 1 + r % RPS) * SW + col] = val;
} else if constexpr (STATE) {
    const uint we = e - nd;
    if (we >= NSLOT * (KT - 1) * OFF) return;
    const uint col = we % OFF;
    const uint slot = we / ((KT - 1) * OFF);
    const uint j = (we / OFF) % (KT - 1);
    const uint at = RPS + j;
    float val;
    if (at < KT - 1) {
        val = ST[(slot * (KT - 1) + at) * SW + col];
    } else {
        const uint r = slot * RPS + at - (KT - 1);
        const uint C = KP_shape[2];
        if (col < C) val = float(KP[size_t(r) * KP_strides[1] + col]);
        else if (col < 2 * C) val = float(VP[size_t(r) * VP_strides[1] + col - C]);
        else val = float(OP[r * D + col - 2 * C]);
    }
    WIN[(slot * (KT - 1) + j) * SW + col] = val;
}
