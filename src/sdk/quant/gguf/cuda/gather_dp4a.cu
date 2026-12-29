// MoE decode over an IQ2/IQ3 expert bank against q8_1 activations, the dot through `__dp4a` (llama.cpp's mmvq arithmetic, mote's
// integer decoders: `dp4a_iq.cuh`). LOSSY like every dp4a arm, gated by `MLX_SERVE_GGUF_INT8_ACT`. One (token, expert) pair per
// z; a warp takes RPT rows. Rows of K/32 slices (32 weights, the unit of q8_1): LANES lanes share a row, so a warp covers
// RPW = 32 / LANES rows at once where a row has under 32 slices. PAIR 1: `wg` / `wu` are a SwiGLU's two banks, each
// projection rounded to T as the plain gather writes it, then MLX's chain g * sigmoid(g) * v (`sigtab`, as gather_swiglu.cu).
// Activations: record i of row r is the 36 bytes at (r * K/32 + i) * 36: half d, half d * sum(q), 32 int8.
constexpr unsigned NS = K / 32;
constexpr unsigned LANES = NS >= 32 ? 32 : NS;
constexpr unsigned RPW = 32 / LANES;
constexpr unsigned SPB = BE / 32;
constexpr unsigned NQ = (RPT + RPW - 1) / RPW;

__shared__ DP_GRID_T dp_grid[DP_GRID_LEN];
for (unsigned i = threadIdx.y * blockDim.x + threadIdx.x; i < DP_GRID_LEN; i += blockDim.x * blockDim.y) DP_GRID_LOAD(i);
__syncthreads();

const unsigned lid = threadIdx.x;
const unsigned sub = lid % LANES, rsel = lid / LANES;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned z = blockIdx.z;
#if PAIR
const uint8_t *wg_z = (const uint8_t *)wg + (size_t)ids[z] * N * ROWB;
const uint8_t *wu_z = (const uint8_t *)wu + (size_t)ids[z] * N * ROWB;
#else
const uint8_t *wg_z = (const uint8_t *)w + (size_t)ids[z] * N * ROWB;
#endif
const uint8_t *xr = (const uint8_t *)xq + (size_t)(z / XDIV) * NS * 36;

float ag[NQ];
#if PAIR
float au[NQ];
#endif
#pragma unroll
for (unsigned q = 0; q < NQ; q++) {
    ag[q] = 0.0f;
#if PAIR
    au[q] = 0.0f;
#endif
}

for (unsigned sl = sub; sl < NS; sl += LANES) {
    const uint8_t *rec = xr + (size_t)sl * 36;
    const float xd = __half2float(__ushort_as_half((unsigned short)(rec[0] | (rec[1] << 8))));
    int xv[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++) xv[i] = *(const int *)(rec + 4 + 4 * i);
    const unsigned blk = sl / SPB, un = sl % SPB;
#pragma unroll
    for (unsigned q = 0; q < NQ; q++) {
        const unsigned row = r0 + q * RPW + rsel;
        if (row < N && q * RPW + rsel < RPT) {
            ag[q] += dp_slice(wg_z + ((size_t)row * NB + blk) * BB, un, xv, xd, dp_grid);
#if PAIR
            au[q] += dp_slice(wu_z + ((size_t)row * NB + blk) * BB, un, xv, xd, dp_grid);
#endif
        }
    }
}

#pragma unroll
for (unsigned q = 0; q < NQ; q++) {
#pragma unroll
    for (unsigned o = LANES / 2; o > 0; o >>= 1) {
        ag[q] += __shfl_xor_sync(0xffffffffu, ag[q], o);
#if PAIR
        au[q] += __shfl_xor_sync(0xffffffffu, au[q], o);
#endif
    }
    const unsigned row = r0 + q * RPW + rsel;
    if (sub == 0 && row < N && q * RPW + rsel < RPT) {
#if PAIR
        const T g = (T)ag[q];
        const T v = (T)au[q];
        unsigned short bits;
        memcpy(&bits, &g, 2);
        const T act = (T)((float)g * (float)sigtab[bits]);
        out[(size_t)z * N + row] = (T)((float)act * (float)v);
#else
        out[(size_t)z * N + row] = (T)ag[q];
#endif
    }
}
