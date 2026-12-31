// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#ifndef MSV_QSA_SYM8_NAX_HEADER
#define MSV_QSA_SYM8_NAX_HEADER
#define MSV_QSA_SYM8_UNROLL _Pragma("clang loop unroll(full)")

// Large BF16 groups can have finite FP16 scales whose products exceed half range;
// sanitize non-finite FP16 scales to 0.0h to match `dequantizeSymI8`.
inline half4 msv_qsa_sym8_unpack(uint raw, half scale) {
    const half s = metal::isfinite(scale) ? scale : 0.0h;
    return clamp(half4(as_type<char4>(raw)) * s, half4(-65504.0h), half4(65504.0h));
}

inline int msv_qsa_sym8_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
    if (vi < sel_len) {
        const int b = blk[vi / ratio];
        return (b >= 0 && b < tail_start / ratio) ? (b * ratio + (vi % ratio)) : -1;
    }
    return tail_start + (vi - sel_len);
}
#endif
