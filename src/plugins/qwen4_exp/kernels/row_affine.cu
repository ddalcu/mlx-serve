// Reuse each weight across TILE rows, keeping the solo matvec's lane accumulators.
using Pair = __nv_bfloat162;
constexpr int pack = BITS == 4 ? 16 : 8;
constexpr int mask = (1 << BITS) - 1;
const int lane = threadIdx.x % 32;
const int n = EXPERT_N ? EXPERT_N : weight_shape[0];
const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * COLS;
// Group the sorted assignments by expert without changing their order.
__shared__ int bounds[2];
if constexpr (GROUPED) msv_expert_range(ids, x_shape[0], blockIdx.y, bounds);
if (col >= n) return;
const int start = GROUPED ? bounds[0] : blockIdx.y * TILE;
const int end = GROUPED ? bounds[1] : min(start + TILE, x_shape[0]);
for (int first = start; first < end;) {
    int active = min(TILE, end - first);
    const int expert = GROUPED ? blockIdx.y : (EXPERT_N ? ids[first] : 0);
    if constexpr (EXPERT_N && !GROUPED)
        while (ids[first + active - 1] != expert) --active;
    Pair narrow[COLS][TILE][pack / 2] = {};
    float2 wide[TILE][pack / 2] = {};
    #pragma unroll 1
    for (int k = lane * pack; k < K; k += pack * 32) {
        uint4 tile[TILE][pack / 8];
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            const auto* a = x + (first + min(r, active - 1)) * K + k;
            #pragma unroll
            for (int v = 0; v < pack / 8; ++v) tile[r][v] = reinterpret_cast<const uint4*>(a)[v];
        }
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const size_t i = (size_t(expert) * n + col + c) * K + k;
            const Pair s = __bfloat162bfloat162(scales[i / GROUP]);
            const Pair b = __bfloat162bfloat162(bias[i / GROUP]);
            unsigned long long codes;
            if constexpr (BITS == 6) {
                const auto* u = reinterpret_cast<const unsigned short*>(weight) + 3 * (i / 8);
                codes = u[0] + (u[1] * 65536ull) + (u[2] * 4294967296ull);
            } else {
                codes = reinterpret_cast<const unsigned long long*>(weight)[i / pack];
            }
            #pragma unroll
            for (int j = 0; j < pack / 2; ++j) {
                const unsigned int u = codes >> (2 * BITS * j);
                Pair q;
                if constexpr (BITS == 4) {
                    const unsigned digits = 0x43004300u + (u & 15) + ((u & 240) << 12);
                    q = __hsub2(*reinterpret_cast<const Pair*>(&digits), __float2bfloat162_rn(128.f));
                } else q = __floats2bfloat162_rn(u & mask, (u >> BITS) & mask);
                const Pair w = __hfma2(q, s, b);
                #pragma unroll
                for (int r = 0; r < TILE; ++r) {
                    const Pair a = reinterpret_cast<const Pair*>(tile[r])[j];
                    if constexpr (BITS == 8) {
                        const float2 v = __bfloat1622float2(a), f = __bfloat1622float2(w);
                        wide[r][j].x = fmaf(v.x, f.x, wide[r][j].x);
                        wide[r][j].y = fmaf(v.y, f.y, wide[r][j].y);
                    } else narrow[c][r][j] = __hfma2(a, w, narrow[c][r][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < pack / 2; ++j) {
                const float2 f = BITS == 8 ? wide[r][j] : __bfloat1622float2(narrow[c][r][j]);
                dot = (dot + f.x) + f.y;
            }
            #pragma unroll
            for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (lane == 0 && r < active) out[(first + r) * n + col + c] = dot;
        }
    }
    first += active;
}
