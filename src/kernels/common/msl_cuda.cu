// MSL's spelling of a kernel body, for MLX's CUDA backend: a body written for `metal_kernel` compiles as a
// `cuda_kernel` behind this header when it keeps to what is here. A threadgroup is a block and a SIMD group a warp
// (32 lanes on both), so a launch takes the same grid and threadgroup. The body opens with MSL_KERNEL.
// CUDA rounds a grid up to whole blocks where Metal dispatches the exact grid: the launch hands the grid over as a
// last input, MSL_GRID [3] i32, and a thread past it leaves at once. A body that sums over a SIMD group keeps its
// grid to whole warps, as it keeps it to whole SIMD groups on Metal.
// Of MSL's vectors only what the packed-bank readers load and decode through: uint2, uint4, half2 and float2, as
// macro names because CUDA declares its own float2 and uint4 first.

typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long long msl_ulong;
typedef __half half;
#define ulong msl_ulong
#define device
#define thread

struct msl_uint3 {
    uint x, y, z;
};
struct msl_uint2 {
    uint x, y;
};
struct msl_uint4 {
    uint x, y, z, w;
};
struct msl_half2 {
    half x, y;
};
struct msl_float2 {
    float x, y;
    msl_float2() {}
    msl_float2(float a, float b) : x(a), y(b) {}
    explicit msl_float2(msl_half2 h) : x(__half2float(h.x)), y(__half2float(h.y)) {}
};
#define uint2 msl_uint2
#define uint4 msl_uint4
#define half2 msl_half2
#define float2 msl_float2

template <typename To, typename From>
inline To as_type(From v) {
    To o;
    memcpy(&o, &v, sizeof(To));
    return o;
}

#define MSL_KERNEL                                                                                                    \
    const msl_uint3 thread_position_in_grid = {blockIdx.x * blockDim.x + threadIdx.x,                                 \
                                               blockIdx.y * blockDim.y + threadIdx.y,                                 \
                                               blockIdx.z * blockDim.z + threadIdx.z};                                \
    const msl_uint3 thread_position_in_threadgroup = {threadIdx.x, threadIdx.y, threadIdx.z};                         \
    const msl_uint3 threadgroup_position_in_grid = {blockIdx.x, blockIdx.y, blockIdx.z};                              \
    const uint thread_index_in_simdgroup = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31u; \
    if (thread_position_in_grid.x >= uint(MSL_GRID[0]) || thread_position_in_grid.y >= uint(MSL_GRID[1]) ||         \
        thread_position_in_grid.z >= uint(MSL_GRID[2]))                                                               \
        return;

#define threadgroup __shared__
#define threadgroup_barrier(flags) __syncthreads()

// Every lane of the warp must reach these together, as every lane of a SIMD group does in MSL.
template <typename V>
__device__ inline V simd_shuffle_xor(V v, uint mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}

__device__ inline float simd_sum(float v) {
    for (uint o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

namespace metal {
namespace precise {
__device__ inline float rsqrt(float x) { return 1.0f / sqrtf(x); }
__device__ inline float tanh(float x) { return tanhf(x); }
__device__ inline float exp(float x) { return expf(x); }
} // namespace precise
__device__ inline float exp(float x) { return expf(x); }
__device__ inline float abs(float x) { return fabsf(x); }
} // namespace metal
namespace precise = metal::precise;
