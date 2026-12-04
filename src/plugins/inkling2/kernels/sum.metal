// Inkling 2, a prompt's S rows: the picked experts' outputs back to their rows, the MLP's short conv and the final
// add. DN [N, 1, D] (T) are the (row, pick) pairs' down projections in expert order, IDX [N] u32 their experts and
// INV [N] the place of pair (row, pick) in that order. STRIP processes consecutive strips of PR[1] rows per thread with
// a sliding window so DN is read once per row instead of KT times. STATE writes the updated conv state NST directly
// (reading KP/VP via strides) and skips XM.
static_assert(!STRIP || (VEC4 && !TREE), "STRIP requires VEC4 and !TREE");
const uint e = thread_position_in_grid.x;
const uint D = DN_shape[2];
const uint S = RES_shape[1];
const uint NSLOT = ST_shape[0];
const uint SW = ST_shape[2];
const uint RPS = S / NSLOT;
const uint OFF = SW - D;
const uint ts = STRIP ? uint(PR[1]) : 1u;
const uint nstrips = STRIP ? ((RPS + ts - 1u) / ts) : RPS;
const uint n_comp = NSLOT * nstrips * (VEC4 ? (D / 4u) : D);

if constexpr (STATE != 0) {
    if (e >= n_comp) {
        const uint we = e - n_comp;
        if (we >= NSLOT * (KT - 1u) * OFF) return;
        const uint col = we % OFF;
        const uint slot = we / ((KT - 1u) * OFF);
        const uint j = (we / OFF) % (KT - 1u);
        const uint at = RPS + j;
        float val;
        if (at < KT - 1u) {
            val = ST[(slot * (KT - 1u) + at) * SW + col];
        } else {
            const uint r = slot * RPS + at - (KT - 1u);
            const uint C = KP_shape[2];
            if (col < C) val = float(KP[size_t(r) * KP_strides[1] + col]);
            else if (col < 2u * C) val = float(VP[size_t(r) * VP_strides[1] + col - C]);
            else val = float(OP[size_t(r) * D + col - 2u * C]);
        }
        NST[(slot * (KT - 1u) + j) * SW + col] = val;
        return;
    }
}

if constexpr (STRIP != 0) {
    const uint d4 = D / 4u;
    const uint c = (e % d4) * 4u;
    const uint tmp = e / d4;
    const uint st_i = tmp % nstrips;
    const uint slot = tmp / nstrips;
    const uint r0 = st_i * ts;
    const uint r1 = min(RPS, r0 + ts);
    float4 mw[KT];
    for (uint j = 0; j < KT; j++) {
        mw[j] = float4(float(MW[(c + 0) * KT + j]), float(MW[(c + 1) * KT + j]),
                       float(MW[(c + 2) * KT + j]), float(MW[(c + 3) * KT + j]));
    }
    auto sum_dn4 = [&](uint r) -> float4 {
        float4 x = float4(0.0f);
        for (uint k = 0; k < K; k++) {
            const uint at = uint(INV[r * K + k]);
            const float sc = SCALED ? SC[IDX[at]] : 1.0f;
            const float wt = WTS[r * K + k];
            const float4 dn = float4(*((const device vec<T, 4>*)(DN + size_t(at) * D + c)));
            x += (dn * sc) * wt;
        }
        return float4(vec<T, 4>(x));
    };
    float4 win[KT];
    for (uint j = 0; j + 1 < KT; j++) {
        const int p = int(r0) + int(j) - int(KT - 1u);
        if (p < 0) {
            win[j] = *((const device float4*)(ST + (slot * (KT - 1u) + uint(int(KT - 1u) + p)) * SW + OFF + c));
        } else {
            win[j] = sum_dn4(slot * RPS + uint(p));
        }
    }
    for (uint pos = r0; pos < r1; ++pos) {
        const uint s = slot * RPS + pos;
        const float4 cur = sum_dn4(s);
        win[KT - 1u] = cur;
        const size_t base = size_t(s) * D + c;
        if constexpr (STATE == 0) {
            *((device vec<T, 4>*)(XM + base)) = vec<T, 4>(cur);
        } else if (pos + (KT - 1u) >= RPS) {
            const uint jn = pos + (KT - 1u) - RPS;
            const size_t nbase = (size_t(slot) * (KT - 1u) + jn) * SW + OFF + c;
            NST[nbase + 0] = cur.x; NST[nbase + 1] = cur.y; NST[nbase + 2] = cur.z; NST[nbase + 3] = cur.w;
        }
        float4 y = float4(0.0f);
        for (uint j = 0; j < KT; j++) y += win[j] * mw[j];
        y = float4(vec<WT, 4>(y));
        const float4 res = *((const device float4*)(RES + base));
        *((device vec<T, 4>*)(HOUT + base)) = vec<T, 4>(res + float4(vec<T, 4>((y + cur) * PR[0])));
        for (uint j = 0; j + 1 < KT; j++) win[j] = win[j + 1];
    }
    return;
}

const uint s = VEC4 ? (e / (D / 4u)) : (e / D);
const uint c = VEC4 ? ((e % (D / 4u)) * 4u) : (e % D);
const uint slot = s / RPS;
const uint pos = s % RPS;
int row_src[KT];
if constexpr (TREE) {
    int cur = int(pos);
    int need = int(KT) - 1;
    row_src[need] = cur;
    while (need > 0 && cur >= 0) {
        cur = PARENT[slot * RPS + uint(cur)];
        --need;
        if (cur >= 0) row_src[need] = cur;
        else {
            for (int z = need; z >= 0; --z) row_src[z] = -(need - z + 1);
            break;
        }
    }
} else {
    for (uint j = 0; j < KT; ++j) row_src[j] = int(pos) + int(j) - (int(KT) - 1);
}
if constexpr (VEC4) {
    float4 win[KT];
    for (uint j = 0; j < KT; j++) {
        if (row_src[j] < 0) {
            const uint st_row = uint(int(KT) - 1 + row_src[j]);
            win[j] = *((const device float4*)(ST + (slot * (KT - 1) + st_row) * SW + OFF + c));
            continue;
        }
        const uint r = slot * RPS + uint(row_src[j]);
        float4 x = float4(0.0f);
        for (uint k = 0; k < K; k++) {
            const uint at = uint(INV[r * K + k]);
            const float sc = SCALED ? SC[IDX[at]] : 1.0f;
            const float wt = WTS[r * K + k];
            const float4 dn = float4(*((const device vec<T, 4>*)(DN + size_t(at) * D + c)));
            x += (dn * sc) * wt;
        }
        win[j] = float4(vec<T, 4>(x));
    }
    const size_t base = size_t(s) * D + c;
    const float4 cur = win[KT - 1];
    if constexpr (STATE == 0) {
        *((device vec<T, 4>*)(XM + base)) = vec<T, 4>(cur);
    } else {
        if (pos + (KT - 1u) >= RPS) {
            const uint jn = pos + (KT - 1u) - RPS;
            const size_t nbase = (size_t(slot) * (KT - 1u) + jn) * SW + OFF + c;
            NST[nbase + 0] = cur.x; NST[nbase + 1] = cur.y; NST[nbase + 2] = cur.z; NST[nbase + 3] = cur.w;
        }
        if (pos == 0u && RPS < KT - 1u) {
            for (uint j = 0u; j + RPS < KT - 1u; ++j) {
                const size_t sb = (size_t(slot) * (KT - 1u) + RPS + j) * SW + OFF + c;
                const size_t nb = (size_t(slot) * (KT - 1u) + j) * SW + OFF + c;
                NST[nb + 0] = ST[sb + 0]; NST[nb + 1] = ST[sb + 1]; NST[nb + 2] = ST[sb + 2]; NST[nb + 3] = ST[sb + 3];
            }
        }
    }
    float4 y = float4(0.0f);
    for (uint j = 0; j < KT; j++) {
        const float4 mw = float4(float(MW[(c + 0) * KT + j]), float(MW[(c + 1) * KT + j]),
                                 float(MW[(c + 2) * KT + j]), float(MW[(c + 3) * KT + j]));
        y += win[j] * mw;
    }
    y = float4(vec<WT, 4>(y));
    const float4 res = *((const device float4*)(RES + base));
    *((device vec<T, 4>*)(HOUT + base)) = vec<T, 4>(res + float4(vec<T, 4>((y + cur) * PR[0])));
} else {
    float win[KT];
    for (uint j = 0; j < KT; j++) {
        if (row_src[j] < 0) {
            const uint st_row = uint(int(KT) - 1 + row_src[j]);
            win[j] = ST[(slot * (KT - 1) + st_row) * SW + OFF + c];
            continue;
        }
        const uint r = slot * RPS + uint(row_src[j]);
        float x = 0.0f;
        for (uint k = 0; k < K; k++) {
            const uint at = uint(INV[r * K + k]);
            x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[r * K + k];
        }
        win[j] = float(T(x));
    }
    const float cur = win[KT - 1];
    if constexpr (STATE == 0) {
        XM[e] = T(cur);
    } else {
        if (pos + (KT - 1u) >= RPS) {
            NST[(size_t(slot) * (KT - 1u) + (pos + (KT - 1u) - RPS)) * SW + OFF + c] = cur;
        }
        if (pos == 0u && RPS < KT - 1u) {
            for (uint j = 0u; j + RPS < KT - 1u; ++j) {
                NST[(size_t(slot) * (KT - 1u) + j) * SW + OFF + c] = ST[(size_t(slot) * (KT - 1u) + RPS + j) * SW + OFF + c];
            }
        }
    }
    float y = 0.0f;
    for (uint j = 0; j < KT; j++) y += win[j] * float(MW[c * KT + j]);
    y = float(WT(y));
    HOUT[e] = T(RES[e] + float(T((y + cur) * PR[0])));
}
