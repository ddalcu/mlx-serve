#include <cooperative_groups/reduce.h>
using EgT = __nv_bfloat16;

struct alignas(16) EgVec { EgT v[8]; };
__device__ inline EgVec eg_read(const EgT* p) {
    if (!(reinterpret_cast<size_t>(p) & 15)) return *reinterpret_cast<const EgVec*>(p);
    EgVec r;
    #pragma unroll
    for (int j = 0; j < 8; ++j) r.v[j] = p[j];
    return r;
}

// MLX's rms_norm_small uses 64 threads with 8 values each. One warp can sum
// the two halves separately and add their totals in the same order.
template<int D, typename Warp>
__device__ inline void eg_norm(Warp warp, const EgT* x, const EgT* w, float eps, EgVec* z) {
    namespace cg = cooperative_groups;
    float total = 0;
    #pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        z[i] = eg_read(x + 256 * i);
        float ss = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = float(z[i].v[j]);
            ss += a * a;
        }
        total += cg::reduce(warp, ss, cg::plus<float>());
    }
    const float inv = rsqrt(total / D + eps);
    #pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        EgVec weight = eg_read(w + 256 * i);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            z[i].v[j] = weight.v[j] * EgT(float(z[i].v[j]) * inv);
    }
}
