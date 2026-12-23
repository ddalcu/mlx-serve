constexpr uint HD = VAE ? 64 : 128;
const uint slot = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_position_in_threadgroup.x;
const uint which = slot / uint(H);
const uint head = slot - which * uint(H);
const uint seq = uint(COS_shape[0]);
const uint input_slot = VAE ? head * 3 + which : slot;
const device T* src = QKV + size_t(row) * (3 * uint(H) * HD) + size_t(input_slot) * HD;
const size_t o = (size_t(head) * seq + row) * HD;
const uint base = lane * 4;
if (which == 2) {
    if (VAE && base >= HD) return;
    for (uint i = 0; i < 4; ++i) OV[o + base + i] = src[base + i];
    return;
}
float acc = 0.0f;
for (uint i = 0; i < 4; ++i) {
    float v = !VAE || base < HD ? float(src[base + i]) : 0.0f;
    acc += v * v;
}
acc = simd_sum(acc);
if (VAE && base >= HD) return;
const float inv = metal::precise::rsqrt(acc / float(HD) + eps);
const device T* w = which == 0 ? QW : KW;
T nrm[4];
for (uint i = 0; i < 4; ++i) nrm[i] = VAE ? T(float(src[base + i]) * inv) : w[base + i] * T(float(src[base + i]) * inv);
if (STREAMING && which == 1) {
    for (uint i = 0; i < 4; ++i) OK[o + base + i] = nrm[i];
    return;
}
constexpr uint QL = uint(HALF) / 4;
const uint pl = lane < QL ? lane + QL : (lane < 2 * QL ? lane - QL : lane);
device T* dst = which == 0 ? OQ : OK;
const size_t tab = size_t(row) * uint(HALF);
for (uint i = 0; i < 4; ++i) {
    const uint j = base + i;
    const float pv = simd_shuffle(float(nrm[i]), pl);
    T res;
    if (j < uint(HALF)) {
        const T a1 = T(float(nrm[i]) * float(COS[tab + j]));
        const T a2 = T(pv * float(SIN[tab + j]));
        res = T(float(a1) - float(a2));
    } else if (j < 2 * uint(HALF)) {
        const uint jj = j - uint(HALF);
        const T b1 = T(pv * float(SIN[tab + jj]));
        const T b2 = T(float(nrm[i]) * float(COS[tab + jj]));
        res = T(float(b1) + float(b2));
    } else {
        res = nrm[i];
    }
    dst[o + j] = res;
}
