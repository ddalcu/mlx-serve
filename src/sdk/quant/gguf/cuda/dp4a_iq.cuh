// Integer decode of the IQ expert types for `__dp4a`: a 32-weight slice of a block comes out as 8 words of 4 int8 plus the
// scales that bring its integer sums back to floats, ready to meet the q8_1 activations (`quant_q8_1.cu`). The layouts
// and arithmetic are those of mote's `kernels/cuda/dp4a.cuh` (same author), against llama.cpp's `vec_dot_*_q8_1`.
// Needs `TY` (the ggml type id) defined first; the codebook arrives as a pointer, staged in shared memory by the kernel.

// The codebook, copied by the kernel into shared memory (`dp_grid`) from the table the block decoders already carry: the
// data-dependent lookups of a decode run at the speed of shared memory's banks, not constant memory's serialised reads.
#if TY == 16
#define DP_GRID_T uint2
#define DP_GRID_LEN 256
#define DP_GRID_LOAD(i) { const uint64_t e_ = iq2xxs_grid[i]; dp_grid[i] = make_uint2(uint32_t(e_), uint32_t(e_ >> 32)); }
#elif TY == 17
#define DP_GRID_T uint2
#define DP_GRID_LEN 512
#define DP_GRID_LOAD(i) { const uint64_t e_ = iq2xs_grid[i]; dp_grid[i] = make_uint2(uint32_t(e_), uint32_t(e_ >> 32)); }
#elif TY == 22
#define DP_GRID_T uint2
#define DP_GRID_LEN 1024
#define DP_GRID_LOAD(i) { const uint64_t e_ = iq2s_grid[i]; dp_grid[i] = make_uint2(uint32_t(e_), uint32_t(e_ >> 32)); }
#elif TY == 18
#define DP_GRID_T uint32_t
#define DP_GRID_LEN 256
#define DP_GRID_LOAD(i) dp_grid[i] = iq3xxs_grid[i];
#elif TY == 21
#define DP_GRID_T uint32_t
#define DP_GRID_LEN 512
#define DP_GRID_LOAD(i) dp_grid[i] = iq3s_grid[i];
#else
#error "dp4a_iq.cuh: TY is not an IQ2/IQ3 type"
#endif

#if TY == 17 || TY == 22
#define DP_SPLIT 1
#else
#define DP_SPLIT 0
#endif

// The four bytes of `grid` negated where the 4 bits `neg` say.
__device__ __forceinline__ int dp_negate(int grid, uint neg) {
    const int m = __vcmpne4(((neg & 3) << 7) | ((neg & 12) << 21), 0);
    return __vsub4(grid ^ m, m);
}

__device__ __forceinline__ float dp_half(unsigned short h) { return __half2float(__ushort_as_half(h)); }

struct DpUnit {
    int q[8];
    float sc0, sc1;
};

__device__ __forceinline__ void dp_unit(const uint8_t *b, uint u, DpUnit &r, const DP_GRID_T *dp_grid) {
    const ushort *h = (const ushort *)b;
    r.sc1 = 0.0f;
#if TY == 16
    const uint aux0 = uint(h[1 + 4 * u]) | (uint(h[2 + 4 * u]) << 16), aux1 = uint(h[3 + 4 * u]) | (uint(h[4 + 4 * u]) << 16);
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint2 g = dp_grid[(aux0 >> (8 * l)) & 0xFF];
        const uint sb = gg_ksigns((aux1 >> (7 * l)) & 127);
        r.q[2 * l] = dp_negate(int(g.x), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(g.y), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * (0.5f + float(aux1 >> 28)) * 0.25f;
#elif TY == 17 || TY == 22
    // Two scales a slice, a nibble each, over its first two and last two groups of 8.
    const uint qs = TY == 22 ? uint(h[1 + 2 * u]) | (uint(h[2 + 2 * u]) << 16) : 0, sg = TY == 22 ? uint(h[17 + 2 * u]) | (uint(h[18 + 2 * u]) << 16) : 0;
    const uint scales = b[TY == 22 ? 74 + u : 66 + u], qh = TY == 22 ? b[66 + u] : 0;
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        uint2 g;
        uint sb;
        if (TY == 22) {
            g = dp_grid[((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
            sb = (sg >> (8 * l)) & 0xFF;
        } else {
            const uint q = h[1 + 4 * u + l];
            g = dp_grid[q & 511];
            sb = gg_ksigns(q >> 9);
        }
        r.q[2 * l] = dp_negate(int(g.x), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(g.y), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * 0.25f * (0.5f + float(scales & 15));
    r.sc1 = dp_half(h[0]) * 0.25f * (0.5f + float(scales >> 4));
#elif TY == 18
    const uint aux = uint(h[33 + 2 * u]) | (uint(h[34 + 2 * u]) << 16);
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint q2 = h[1 + 4 * u + l];
        const uint sb = gg_ksigns((aux >> (7 * l)) & 127);
        r.q[2 * l] = dp_negate(int(dp_grid[q2 & 0xFF]), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(dp_grid[q2 >> 8]), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * (0.5f + float(aux >> 28)) * 0.5f;
#elif TY == 21
    const uint qh = b[66 + u], nib = (u & 1) ? (b[106 + u / 2] >> 4) : (b[106 + u / 2] & 0xF);
    const uint sg0 = h[37 + 2 * u], sg1 = h[38 + 2 * u];
    const uint sgn[4] = {sg0 & 0xFFu, sg0 >> 8, sg1 & 0xFFu, sg1 >> 8};
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint q2 = h[1 + 4 * u + l];
        r.q[2 * l] = dp_negate(int(dp_grid[(q2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)]), sgn[l] & 15);
        r.q[2 * l + 1] = dp_negate(int(dp_grid[(q2 >> 8) | ((qh << (7 - 2 * l)) & 256u)]), sgn[l] >> 4);
    }
    r.sc0 = dp_half(h[0]) * float(1 + 2 * nib);
#endif
}

// Weights [32 u, 32 u + 32) of block `b` against the 8 words of activations `x`, their scale xd: that slice's part of a
// row's dot product. (The IQ types carry no minimum, so the activations' sum is not needed.)
__device__ __forceinline__ float dp_slice(const uint8_t *b, uint u, const int *x, float xd, const DP_GRID_T *dp_grid) {
    DpUnit w;
    dp_unit(b, u, w, dp_grid);
    int s0 = 0, s1 = 0;
#pragma unroll
    for (uint i = 0; i < 4; i++) s0 = __dp4a(w.q[i], x[i], s0);
#pragma unroll
    for (uint i = 4; i < 8; i++) (DP_SPLIT ? s1 : s0) = __dp4a(w.q[i], x[i], DP_SPLIT ? s1 : s0);
    return xd * (w.sc0 * float(s0) + (DP_SPLIT ? w.sc1 * float(s1) : 0.0f));
}
