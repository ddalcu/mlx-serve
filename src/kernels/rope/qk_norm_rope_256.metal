constexpr uint HD = 256;
constexpr uint half_rd = uint(RD) / 2;
uint row = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint simd_lane = thread_index_in_simdgroup;
uint simd_group = simdgroup_index_in_threadgroup;
uint q_rows = uint(HQ) * uint(S);
uint k_rows = uint(HK) * uint(S);
bool is_q = row < q_rows;
bool is_k = !is_q && row < q_rows + k_rows;
bool is_v = !is_q && !is_k;   // v rows (HV > 0): norm only, no rotation
uint local_row = is_q ? row : (is_k ? row - q_rows : row - q_rows - k_rows);
uint head = local_row / uint(S);
uint seq = local_row % uint(S);
// Inputs are [B, S, H, 256] (possibly strided, e.g. split q|gate or sliced q|k|v); outputs contiguous head-major [B, H, S, 256].
uint bs = b * uint(S) + seq;
const size_t q_off = size_t(b) * q_strides[0] + size_t(seq) * q_strides[1] + size_t(head) * q_strides[2];
const size_t k_off = size_t(b) * k_strides[0] + size_t(seq) * k_strides[1] + size_t(head) * k_strides[2];
const size_t v_off = size_t(b) * v_strides[0] + size_t(seq) * v_strides[1] + size_t(head) * v_strides[2];
const device T* src = is_q ? (q + q_off) : (is_k ? (k + k_off) : (v + v_off));
const size_t d_stride = is_q ? q_strides[3] : (is_k ? k_strides[3] : v_strides[3]);
const device T* w = is_q ? qw : (is_k ? kw : vw);
device T* dst = is_q ? (oq + (b * q_rows + local_row) * HD)
              : (is_k ? (ok + (b * k_rows + local_row) * HD)
                      : (ov + (b * uint(HV) * uint(S) + local_row) * HD));
uint base = tid * 4;
threadgroup float local_sums[32];
threadgroup float local_inv[1];
threadgroup T nrm[HD];
float acc = 0.0f;
for (uint i = 0; i < 4; ++i) {
    float v = float(src[(base + i) * d_stride]);
    acc += v * v;
}
acc = simd_sum(acc);
if (simd_group == 0) {
    local_sums[simd_lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_lane == 0) {
    local_sums[simd_group] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group == 0) {
    acc = simd_sum(local_sums[simd_lane]);
    if (simd_lane == 0) {
        local_inv[0] = metal::precise::rsqrt(acc / float(HD) + float(eps));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = local_inv[0];
for (uint i = 0; i < 4; ++i) {
    T sv = src[(base + i) * d_stride];
    nrm[base + i] = NORM ? T(w[base + i] * T(float(sv) * inv)) : sv;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const device float* arow = angles + bs * uint(RD);
for (uint i = 0; i < 4; ++i) {
    uint j = base + i;
    T r;
    if (is_v || j >= uint(RD)) {
        r = nrm[j];
    } else if (j < half_rd) {
        r = T(float(nrm[j]) * arow[j] - float(nrm[j + half_rd]) * arow[half_rd + j]);
    } else {
        r = T(float(nrm[j - half_rd]) * arow[j] + float(nrm[j]) * arow[j - half_rd]);
    }
    dst[j] = r;
}