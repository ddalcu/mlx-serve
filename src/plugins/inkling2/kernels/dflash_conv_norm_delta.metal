// Inkling 2 DFlash2: `delta` of kernels/norms/add_norm.fmt.metal (residual H) for row r, channel c: the draft's
// grouped convolution, second stage, of X [B, L, D] (T) by BASE [2, KT, D] (BT) and DYN [B, L, 2, KT, D / GS] (T),
// rounded to T, in dflash_conv.metal's arithmetic (STAGE 1). The launch is `finishAdd`, then the next RMS norm.
{
    const uint len = uint(X_shape[1]);
    const uint l = uint(r) % len;
    const uint b = uint(r) / len;
    float cv = 0.0f;
    for (uint tap = 0; tap < uint(KT); ++tap) {
        if (l < tap) continue;
        const float v = float(X[(size_t(b) * len + (l - tap)) * D + c]);
        const float bk = float(T(BASE[(size_t(1) * KT + tap) * D + c]));
        const float dk = float(DYN[(((size_t(b) * len + l) * 2u + 1u) * KT + tap) * (D / GS) + uint(c) / GS]);
        cv += bk * v + dk * v;
    }
    delta = float(T(cv));
}
