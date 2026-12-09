// Int8 TENSOR-CORE GEMM for prefill: a quantized weight against q8_1 activations through
// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, the shape llama.cpp's MMQ uses on Turing+.
// Measured on this box: dp4a issues 21.6 T MAC/s and the bf16 GEMM this replaces achieves 23.7, so
// NO dp4a GEMM can beat it; int8 mma issues 258.5, which is the whole reason this kernel exists.
// One m16n8k32 covers exactly K=32 = one Q8_0 group, so each instruction's int32 result is a
// complete group dot product and its two scales fold straight into the float accumulator. The int32
// accumulator is therefore NOT chained across K, and does not need to be.
// BOTH operands are staged in shared memory, which is the point: read straight from global, a warp's
// fragment load scatters over 8 rows (the lane mapping fixes which row each lane wants), so one load
// becomes 8 transactions and the kernel runs at the dp4a kernel's speed with 12x the arithmetic
// available. Staged, the global reads are contiguous -- a Q8_0 row's payloads and a row's scales are
// both contiguous runs -- and the scattered reads happen in shared memory, where they are free.
// A = activations (16 tokens x 32, row major), B = weights (8 rows x 32, col major, which is what a
// contiguous weight row already is), D = 16 tokens x 8 rows. Fragment lane mapping, PTX ISA
// m16n8k32, with gid = lane/4 and tig = lane%4:
//   A: a0,a2 -> token gid; a1,a3 -> token gid+8; a0,a1 -> k tig*4..+3; a2,a3 -> k 16+tig*4..+3
//   B: b0 -> row gid, k tig*4..+3; b1 -> row gid, k 16+tig*4..+3
//   D: d0 -> (gid, tig*2); d1 -> (gid, tig*2+1); d2 -> (gid+8, tig*2); d3 -> (gid+8, tig*2+1)
// The WEIGHT TYPE enters through two macros its prelude defines, so one body serves every type and
// the unpacking happens in the staging loop -- which is what llama.cpp's `load_tiles_*` are:
//   GG_BWORD(base, u, wi)        -> int of 4 int8 weights, group u, word wi of the row at `base`
//   GG_BSCALE(base, u, sc, mn)   -> sc = the group's multiplicative scale, mn = its offset
// With an offset (`GG_HAS_MIN`, the k-quants) a weight is sc*q - mn, so the dot needs a second term:
//   sum_k w_k x_k = sc * dx * <mma> - mn * sum_k x_k
// and sum_k x_k over the group is ALREADY in the q8_1 block's `s` field (d * sum of the quantized
// values) -- that is what that field is for. q8_0 has no offset and compiles the term out.
// q8_1 block: half d, half s, 32 int8. LOSSY in the activation (`MLX_SERVE_GGUF_INT8_ACT`).
// Past ~128 tokens this kernel is memory-bound and LOSES to materialize + cuBLAS, so it is capped
// (`MMQ_MAX_ROWS`). The tile is 64x64 because 128x128, which halves the bytes a GEMM moves in total,
// measured WORSE at every width: it drops to 1-2 blocks per SM and the staging barrier then has
// nothing to overlap with. Fixing that needs double buffering, not a bigger tile.
#define GG_THREADS 128      // 4 warps
#define GG_MT 64            // tokens per block (4 warps x 16)
#define GG_NT 64            // weight rows per block
#define GG_KC 4             // 32-weight groups staged per pass
#define GG_NJ (GG_NT / 8)   // mma tiles per warp along the row dimension
#define GG_KW (GG_KC * 8)   // staged words per row
// Stride GG_KW + 4, not GG_KW: a warp reads word (gid * stride + tig), so a stride of 4 mod 32
// spreads its 32 lanes over all 32 banks, while the bare power of two puts them on 4.
#define GG_SW (GG_KW + 4)

__shared__ int sa[GG_MT][GG_SW];
__shared__ int sb[GG_NT][GG_SW];
__shared__ float sad[GG_MT][GG_KC + 1];
__shared__ float sbd[GG_NT][GG_KC + 1];
#if GG_HAS_MIN
__shared__ float sbm[GG_NT][GG_KC + 1];  // the weight offset per group
__shared__ float sas[GG_MT][GG_KC + 1];  // sum of the activations per group, from q8_1's `s`
#endif

const unsigned tid = threadIdx.x;
const unsigned lane = tid % 32;
const unsigned warp = tid / 32;
const unsigned gid = lane / 4;
const unsigned tig = lane % 4;
const unsigned nu = K / 32;
const unsigned m0 = blockIdx.y * GG_MT;
const unsigned n0 = blockIdx.z * GG_NT;

float acc[GG_NJ][4];
#pragma unroll
for (unsigned j = 0; j < GG_NJ; j++)
#pragma unroll
    for (unsigned i = 0; i < 4; i++) acc[j][i] = 0.0f;

for (unsigned u0 = 0; u0 < nu; u0 += GG_KC) {
    // A Q8_0 row's GG_KC payloads are one contiguous run of GG_KW words, so 32 consecutive threads
    // read 128 consecutive bytes. The q8_1 side has a 4-byte header per group, so it reads GG_KC
    // runs of 32 B instead of one of 128.
    for (unsigned idx = tid; idx < GG_NT * GG_KW; idx += GG_THREADS) {
        const unsigned r = idx / GG_KW, ww = idx % GG_KW;
        const unsigned row = n0 + r;
        sb[r][ww] = (row < (unsigned)N && u0 + ww / 8 < nu)
            ? GG_BWORD(w + (size_t)row * ROWB, u0 + ww / 8, ww % 8) : 0;
    }
    for (unsigned idx = tid; idx < GG_MT * GG_KW; idx += GG_THREADS) {
        const unsigned t = idx / GG_KW, ww = idx % GG_KW;
        const unsigned tok = m0 + t;
        sa[t][ww] = (tok < (unsigned)MROWS && u0 + ww / 8 < nu)
            ? *(const int *)(xq + ((size_t)tok * nu + u0 + ww / 8) * 36 + 4 + (ww % 8) * 4) : 0;
    }
    for (unsigned idx = tid; idx < GG_NT * GG_KC; idx += GG_THREADS) {
        const unsigned r = idx / GG_KC, g = idx % GG_KC;
        const unsigned row = n0 + r;
        float sc = 0.0f, mn = 0.0f;
        if (row < (unsigned)N && u0 + g < nu) GG_BSCALE(w + (size_t)row * ROWB, u0 + g, sc, mn);
        sbd[r][g] = sc;
#if GG_HAS_MIN
        sbm[r][g] = mn;
#endif
    }
    for (unsigned idx = tid; idx < GG_MT * GG_KC; idx += GG_THREADS) {
        const unsigned t = idx / GG_KC, g = idx % GG_KC;
        const unsigned tok = m0 + t;
        const bool ok = tok < (unsigned)MROWS && u0 + g < nu;
        sad[t][g] = ok ? gg_half(xq + ((size_t)tok * nu + u0 + g) * 36, 0) : 0.0f;
#if GG_HAS_MIN
        sas[t][g] = ok ? gg_half(xq + ((size_t)tok * nu + u0 + g) * 36, 2) : 0.0f;
#endif
    }
    __syncthreads();

#pragma unroll
    for (unsigned g = 0; g < GG_KC; g++) {
        const unsigned ra = warp * 16 + gid, rb_a = ra + 8;
        const int a0 = sa[ra][g * 8 + tig], a2 = sa[ra][g * 8 + 4 + tig];
        const int a1 = sa[rb_a][g * 8 + tig], a3 = sa[rb_a][g * 8 + 4 + tig];
        const float dxa = sad[ra][g], dxb = sad[rb_a][g];
#pragma unroll
        for (unsigned j = 0; j < GG_NJ; j++) {
            const int b0 = sb[j * 8 + gid][g * 8 + tig], b1 = sb[j * 8 + gid][g * 8 + 4 + tig];
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float dw0 = sbd[j * 8 + tig * 2][g], dw1 = sbd[j * 8 + tig * 2 + 1][g];
            acc[j][0] += dxa * dw0 * (float)d0;
            acc[j][1] += dxa * dw1 * (float)d1;
            acc[j][2] += dxb * dw0 * (float)d2;
            acc[j][3] += dxb * dw1 * (float)d3;
#if GG_HAS_MIN
            const float dm0 = sbm[j * 8 + tig * 2][g], dm1 = sbm[j * 8 + tig * 2 + 1][g];
            const float sxa = sas[ra][g], sxb = sas[rb_a][g];
            acc[j][0] -= dm0 * sxa;
            acc[j][1] -= dm1 * sxa;
            acc[j][2] -= dm0 * sxb;
            acc[j][3] -= dm1 * sxb;
#endif
        }
    }
    __syncthreads();
}

const unsigned ta = m0 + warp * 16 + gid, tb = ta + 8;
const bool oka = ta < (unsigned)MROWS, okb = tb < (unsigned)MROWS;
#pragma unroll
for (unsigned j = 0; j < GG_NJ; j++) {
    const unsigned rc = n0 + j * 8 + tig * 2;
    if (rc < (unsigned)N) {
        if (oka) out[(size_t)ta * N + rc] = (T)acc[j][0];
        if (okb) out[(size_t)tb * N + rc] = (T)acc[j][2];
    }
    if (rc + 1 < (unsigned)N) {
        if (oka) out[(size_t)ta * N + rc + 1] = (T)acc[j][1];
        if (okb) out[(size_t)tb * N + rc + 1] = (T)acc[j][3];
    }
}
