// Inkling 2 DFlash2: the rows P [R, NH * 128] (T) of a joined projection as heads, bit for bit the draft's op chain
// (reshape, MLX's rms_norm per head, its rope, the copies): heads [0, NQ) normed by QN, [NQ, NQ + NK) by KN (T [128],
// eps PR[0]), both rotated by their row's cos | sin ANG [R, 128] (f32: MLX's own rope over a ones | zeros probe), the
// rest copied. Row r is lane r / S, place r % S, out [lanes, heads, S, 128] (T): with NQ > 0 the q, k and v heads in
// OQ, OK and OV; with NQ == 0 every head in OQ. grid (32 NH, R), threadgroup (32, 1, 1): one SIMD group a head row.
// SEQ is S, the rows a lane holds (a launch names it: MLX gives a kernel no output shapes).
// The norm and the rotation are kernels/rope/qk_norm_rope.metal's (bit-equal to MLX's rms_single_row and rope).
constexpr uint HD = 128;
constexpr uint HALF = HD / 2;
const uint head = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_position_in_threadgroup.x;
const uint S = uint(SEQ);
const uint nl = row / S;
const uint at = row % S;
const uint base = lane * 4;
const device T* src = P + size_t(row) * (uint(NH) * HD) + head * HD;
device T* dst = OQ + ((size_t(nl) * uint(NH) + head) * S + at) * HD;
if (NQ > 0) {
    if (head < uint(NQ)) {
        dst = OQ + ((size_t(nl) * uint(NQ) + head) * S + at) * HD;
    } else if (head < uint(NQ + NK)) {
        dst = OK + ((size_t(nl) * uint(NK) + (head - uint(NQ))) * S + at) * HD;
    } else {
        dst = OV + ((size_t(nl) * uint(NH - NQ - NK) + (head - uint(NQ + NK))) * S + at) * HD;
    }
}
if (head >= uint(NQ + NK)) {
    for (uint i = 0; i < 4; ++i) dst[base + i] = src[base + i];
    return;
}
const device T* w = head < uint(NQ) ? QN : KN;
float acc = 0.0f;
for (uint i = 0; i < 4; ++i) {
    float v = float(src[base + i]);
    acc += v * v;
}
acc = simd_sum(acc);
float inv = metal::precise::rsqrt(acc / float(HD) + PR[0]);
T nrm[4];
for (uint i = 0; i < 4; ++i) {
    nrm[i] = w[base + i] * T(float(src[base + i]) * inv);
}
float partner[4];
for (uint i = 0; i < 4; ++i) {
    partner[i] = simd_shuffle(float(nrm[i]), lane ^ (HALF / 4));
}
const device float* ang = ANG + size_t(row) * HD;
for (uint i = 0; i < 4; ++i) {
    uint j = base + i;
    T r;
    if (j < HALF) {
        r = T(float(nrm[i]) * ang[j] - partner[i] * ang[HALF + j]);
    } else {
        r = T(partner[i] * ang[j] + float(nrm[i]) * ang[j - HALF]);
    }
    dst[j] = r;
}
