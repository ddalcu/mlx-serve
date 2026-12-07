// The CUDA half of the GGUF block decoders: MSL's spelling of vectors, address spaces and the few
// builtins the decoders use, so every per-type decoder and codebook under `metal/` (the bulk of the
// port, and the part that is easy to get subtly wrong) compiles for both backends from ONE source.
// Only the dialect lives here. Emitters: GgOut, what `dequant` writes through.
// CUDA's own float4/uint4 are already declared by the time this lands, so ours are macro names.

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned short ushort;
typedef unsigned int uint32_t;
typedef unsigned int uint;

#define device
#define thread
#define threadgroup
#define constant __device__ const

struct gg_uc4 {
    unsigned char x, y, z, w;
};
struct gg_c4 {
    signed char x, y, z, w;
};
struct gg_b4 {
    bool x, y, z, w;
};

template <typename T>
struct gg_v4 {
    T x, y, z, w;
    __device__ gg_v4() {}
    __device__ gg_v4(T a) : x(a), y(a), z(a), w(a) {}
    __device__ gg_v4(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    template <typename U>
    __device__ gg_v4(gg_v4<U> o) : x((T)o.x), y((T)o.y), z((T)o.z), w((T)o.w) {}
    __device__ gg_v4(gg_uc4 o) : x((T)o.x), y((T)o.y), z((T)o.z), w((T)o.w) {}
    __device__ gg_v4(gg_c4 o) : x((T)o.x), y((T)o.y), z((T)o.z), w((T)o.w) {}
};

// Component-wise arithmetic. MSL has it on its vector types; CUDA's have none, and the decoders
// lean on it everywhere. A scalar operand is spelled per type so (vec, vec) stays unambiguous.
#define GG_OP_VV(OP)                                                                                       \
    template <typename T>                                                                                  \
    __device__ inline gg_v4<T> operator OP(gg_v4<T> a, gg_v4<T> b) {                                       \
        return gg_v4<T>(T(a.x OP b.x), T(a.y OP b.y), T(a.z OP b.z), T(a.w OP b.w));                       \
    }
#define GG_OP_VS(OP, S)                                                                                    \
    template <typename T>                                                                                  \
    __device__ inline gg_v4<T> operator OP(gg_v4<T> a, S b) {                                               \
        return gg_v4<T>(T(a.x OP b), T(a.y OP b), T(a.z OP b), T(a.w OP b));                               \
    }
#define GG_OP_SV(OP, S)                                                                                    \
    template <typename T>                                                                                  \
    __device__ inline gg_v4<T> operator OP(S a, gg_v4<T> b) {                                               \
        return gg_v4<T>(T(a OP b.x), T(a OP b.y), T(a OP b.z), T(a OP b.w));                               \
    }
#define GG_OPS_S(S) GG_OP_VS(+, S) GG_OP_VS(-, S) GG_OP_VS(*, S) GG_OP_VS(|, S) GG_OP_VS(&, S) GG_OP_VS(^, S) GG_OP_VS(>>, S) GG_OP_VS(<<, S)

GG_OP_VV(+)
GG_OP_VV(-)
GG_OP_VV(*)
GG_OP_VV(|)
GG_OP_VV(&)
GG_OP_VV(^)
GG_OP_VV(>>)
GG_OP_VV(<<)
GG_OPS_S(int)
GG_OPS_S(unsigned)
GG_OPS_S(float)
GG_OP_SV(*, float)
GG_OP_SV(-, float)

template <typename T>
__device__ inline gg_v4<T> &operator+=(gg_v4<T> &a, gg_v4<T> b) {
    a = a + b;
    return a;
}

template <typename T>
__device__ inline gg_b4 operator!=(gg_v4<T> a, int b) {
    return gg_b4{a.x != (T)b, a.y != (T)b, a.z != (T)b, a.w != (T)b};
}

// MSL's bit-cast, the spelling the mxfp4 scale uses.
template <typename T>
__device__ inline T as_type(unsigned v);
template <>
__device__ inline float as_type<float>(unsigned v) {
    return __uint_as_float(v);
}
template <>
__device__ inline half as_type<half>(unsigned v) {
    return __ushort_as_half((unsigned short)v);
}

// kernels/common/fp4_scale.metal's e8m0 read (MLX's fp8_e8m0: 0x00 is 2^-127, 0xff NaN), which the Metal side
// puts in front of mxfp4.h; that header is Metal-only, so the shim spells the one read mxfp4.h calls.
__device__ inline float mlxserve_fp4_e8m0(uint b) {
    return as_type<float>(b == 0u ? 0x400000u : (b == 0xFFu ? 0x7FC00000u : (b << 23)));
}

__device__ inline gg_v4<float> gg_select(gg_v4<float> a, gg_v4<float> b, gg_b4 c) {
    return gg_v4<float>(c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z, c.w ? b.w : a.w);
}

#define float4 gg_v4<float>
#define uint4 gg_v4<unsigned>
#define int4 gg_v4<int>
#define uchar4 gg_uc4
#define char4 gg_c4
#define half4 gg_v4<half>
#define select gg_select
#define popcount __popc

// MSL reads these four bytes through an alignment-1 packed vector type. CUDA has no such load, and
// one byte at a time is four instructions for data a single 32-bit load covers. Block sizes and row
// strides are multiples of 4 for every ggml type, so the address usually IS 4-byte aligned; the test
// is warp-uniform in that case, and the byte path stays for the rest.
__device__ inline gg_v4<unsigned> gg_u4_load(const uint8_t *p) {
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        const unsigned w = *(const unsigned *)p;
        return gg_v4<unsigned>(w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, w >> 24);
    }
    return gg_v4<unsigned>(unsigned(p[0]), unsigned(p[1]), unsigned(p[2]), unsigned(p[3]));
}

__device__ inline gg_v4<int> gg_i4_load(const uint8_t *p) {
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        const unsigned w = *(const unsigned *)p;
        return gg_v4<int>(int(int8_t(w & 0xFF)), int(int8_t((w >> 8) & 0xFF)), int(int8_t((w >> 16) & 0xFF)), int(int8_t(w >> 24)));
    }
    return gg_v4<int>(int(int8_t(p[0])), int(int8_t(p[1])), int(int8_t(p[2])), int(int8_t(p[3])));
}

#define GG_U4(p) gg_u4_load((const uint8_t *)(p))
#define GG_I4(p) gg_i4_load((const uint8_t *)(p))

__device__ inline uint4 gg_bytes(unsigned w) {
    return uint4(w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, w >> 24);
}

__device__ inline float gg_half(const uint8_t *b, uint off) {
    return __half2float(__ushort_as_half((unsigned short)(uint16_t(b[off]) | (uint16_t(b[off + 1]) << 8))));
}

__device__ inline uint32_t gg_u32(const uint8_t *b, uint off) {
    return uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) | (uint32_t(b[off + 2]) << 16) | (uint32_t(b[off + 3]) << 24);
}

// +-1 per weight from a sign byte, bit j set = weight j negative. `hi` picks bits 4..7.
__device__ inline float4 gg_signs(uint bits, bool hi) {
    const uint4 mask = hi ? uint4(16u, 32u, 64u, 128u) : uint4(1u, 2u, 4u, 8u);
    return select(float4(1.0f), float4(-1.0f), (uint4(bits) & mask) != 0);
}

// ggml's ksigns_iq2xs[i]: 7 sign bits plus an eighth that makes the count of minus signs even.
__device__ inline uint gg_ksigns(uint i) {
    return i | ((popcount(i) & 1) << 7);
}

// The 4 magnitudes packed in one 32-bit grid word, low byte first.
__device__ inline float4 gg_grid4(uint32_t word) {
    return float4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
}

// A warp's sum, MSL's simd_sum. All 32 lanes reach it: a lane that ran out of units still carries its acc.
__device__ inline float gg_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// Small-K matvecs: a row has fewer units than the warp has lanes, so the warp splits into G groups of LPR
// lanes that each own different rows (RPT / G per group) instead of leaving lanes idle. G = 1 is the whole
// warp on every row. nu and rpt are powers of two or the grouping is off.
constexpr unsigned gg_row_groups(unsigned nu, unsigned rpt) {
    const unsigned g = (nu < 32 && 32 % nu == 0) ? 32 / nu : 1;
    return g < rpt ? g : rpt;
}

// The sum over a group of `lpr` aligned lanes, landing in the group's first lane.
__device__ inline float gg_group_sum(float v, unsigned lpr) {
    for (unsigned o = lpr / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One unit against M activation rows of K values each (`x` = the unit's first value in row 0): a verify step or a
// decode batch pays for the weight read once. M is a constant so the loop unrolls into M vector registers.
template <typename T, unsigned M, unsigned K>
struct GgDot {
    const T *x;
    gg_v4<float> acc[M];
    __device__ GgDot(const T *x_) : x(x_) {
#pragma unroll
        for (unsigned m = 0; m < M; m++) acc[m] = gg_v4<float>(0.0f);
    }
    __device__ void emit(uint i, gg_v4<float> v) {
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            const T *xm = x + m * K + 4 * i;
            acc[m] += v * gg_v4<float>((float)xm[0], (float)xm[1], (float)xm[2], (float)xm[3]);
        }
    }
};

// llama.cpp's `get_int_from_table_16` (ggml-cuda/vecdotq.cuh, MIT — see NOTICE): the 8 nibbles of
// `q4` indexed into a 16-entry int8 codebook, returned as two packed int8x4 — `.x` the EVEN nibble
// indices (the low nibbles, weights j..j+3) and `.y` the odd ones (the high nibbles, weights
// 16+j..). CUDA has no 4-bit byte select, so __byte_perm does it with 3-bit indices twice and a
// third call picks between the table's halves on the fourth bit.
__device__ inline int2 gg_table16(const int q4, const int8_t *table) {
    const unsigned *table32 = (const unsigned *)table;
    unsigned tmp[2];
    const unsigned low_high = (0x32103210u | ((q4 & 0x88888888u) >> 1));
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned shift = 16 * i;
        const unsigned low = __byte_perm(table32[0], table32[1], (unsigned)q4 >> shift);
        const unsigned high = __byte_perm(table32[2], table32[3], (unsigned)q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// One decoded group of 4 weights straight to the output row.
template <typename T>
struct GgOut {
    T *out;
    __device__ void emit(uint i, float4 v) {
        out[4 * i] = (T)v.x;
        out[4 * i + 1] = (T)v.y;
        out[4 * i + 2] = (T)v.z;
        out[4 * i + 3] = (T)v.w;
    }
};

/// Eight consecutive activations as floats through 16-byte loads (the caller's pointer is 16-byte aligned).
template <typename T> __device__ __forceinline__ void gg_ldx8(const T *p, float *o) {
    constexpr int NV = sizeof(T) * 8 / 16;
    uint4 v[NV];
#pragma unroll
    for (int i = 0; i < NV; i++) v[i] = ((const uint4 *)p)[i];
    const T *t = (const T *)v;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = (float)t[i];
}
