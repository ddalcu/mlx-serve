constexpr uint HD = 128;
constexpr uint half_rd = uint(RD) / 2;
uint row = threadgroup_position_in_grid.x;
uint lane = thread_position_in_threadgroup.x;
uint q_rows = uint(HQ) * uint(S);
bool is_q = row < q_rows;
uint local_row = is_q ? row : row - q_rows;
uint head = local_row / uint(S);
uint seq = local_row % uint(S);
// Inputs are row-contiguous [1, S, H, 128]; outputs head-major [1, H, S, 128].
const device T* src = is_q ? (q + (seq * uint(HQ) + head) * HD) : (k + (seq * uint(HK) + head) * HD);
const device T* w = is_q ? qw : kw;
device T* dst = is_q ? (oq + local_row * HD) : (ok + local_row * HD);
uint base = lane * 4;
float acc = 0.0f;
for (uint i = 0; i < 4; ++i) {
    float v = float(src[base + i]);
    acc += v * v;
}
acc = simd_sum(acc);
float inv = metal::precise::rsqrt(acc / float(HD) + float(eps));
T nrm[4];
for (uint i = 0; i < 4; ++i) {
    nrm[i] = w[base + i] * T(float(src[base + i]) * inv);
}
float partner[4];
for (uint i = 0; i < 4; ++i) {
    partner[i] = simd_shuffle(float(nrm[i]), lane ^ (half_rd / 4));
}
const device float* arow = angles + seq * uint(RD);
for (uint i = 0; i < 4; ++i) {
    uint j = base + i;
    T r;
    if (j < half_rd) {
        r = T(float(nrm[i]) * arow[j] - partner[i] * arow[half_rd + j]);
    } else if (j < uint(RD)) {
        r = T(partner[i] * arow[j] + float(nrm[i]) * arow[j - half_rd]);
    } else {
        r = nrm[i];
    }
    if (SCALED != 0) {
        r = r * ms[j];
    }
    dst[j] = r;
}
