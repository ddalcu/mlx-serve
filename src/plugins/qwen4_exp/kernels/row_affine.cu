// Each warp reuses one packed column across TILE independent single-token matvecs.
using Pair = __nv_bfloat162;
constexpr int pack = BITS == 4 ? 16 : 8;
constexpr int mask = (1 << BITS) - 1;
const int lane = threadIdx.x % 32;
const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
const int first = blockIdx.y * TILE;
const int active = min(TILE, x_shape[0] - first);
if (col >= weight_shape[0]) return;
Pair narrow[TILE][pack / 2] = {};
float2 wide[TILE][pack / 2] = {};
#pragma unroll 1
for (int k = lane * pack; k < K; k += pack * 32) {
    const size_t i = size_t(col) * K + k;
    const Pair s = __bfloat162bfloat162(scales[i / GROUP]);
    const Pair b = __bfloat162bfloat162(bias[i / GROUP]);
    unsigned long long codes;
    if constexpr (BITS == 6) {
        const auto* u = reinterpret_cast<const unsigned short*>(weight) + 3 * (i / 8);
        codes = u[0] + (u[1] * 65536ull) + (u[2] * 4294967296ull);
    } else {
        codes = reinterpret_cast<const unsigned long long*>(weight)[i / pack];
    }
    uint4 tile[TILE][pack / 8];
    #pragma unroll
    for (int r = 0; r < TILE; ++r) {
        const auto* a = x + (first + min(r, active - 1)) * K + k;
        #pragma unroll
        for (int v = 0; v < pack / 8; ++v) tile[r][v] = reinterpret_cast<const uint4*>(a)[v];
    }
    #pragma unroll
    for (int j = 0; j < pack / 2; ++j) {
        const unsigned int u = codes >> (2 * BITS * j);
        const Pair q = __floats2bfloat162_rn(u & mask, (u >> BITS) & mask);
        const Pair w = __hfma2(q, s, b);
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            const Pair a = reinterpret_cast<const Pair*>(tile[r])[j];
            if constexpr (BITS == 8) {
                const float2 v = __bfloat1622float2(a), f = __bfloat1622float2(w);
                wide[r][j].x = fmaf(v.x, f.x, wide[r][j].x);
                wide[r][j].y = fmaf(v.y, f.y, wide[r][j].y);
            } else narrow[r][j] = __hfma2(a, w, narrow[r][j]);
        }
    }
}
#pragma unroll
for (int r = 0; r < TILE; ++r) {
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < pack / 2; ++j) {
        const float2 f = BITS == 8 ? wide[r][j] : __bfloat1622float2(narrow[r][j]);
        dot = (dot + f.x) + f.y;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
    if (lane == 0 && r < active) out[(first + r) * weight_shape[0] + col] = dot;
}
