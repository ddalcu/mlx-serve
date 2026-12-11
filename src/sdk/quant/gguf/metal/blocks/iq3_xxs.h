// Block is 98 bytes (2-byte aligned): d, qs (8 bytes), and aux (4 bytes) load as ushorts.
template <typename O, typename G = constant uint32_t *>
inline void deq_iq3_xxs(const device uint8_t *b, uint ib, thread O &o, G grid_tab = iq3xxs_grid) {
    const device ushort *h = (const device ushort *)b;
    const uint aux = uint(h[33 + 2 * ib]) | (uint(h[34 + 2 * ib]) << 16);
    const float db = float(as_type<half>(h[0])) * (0.5f + float(aux >> 28)) * 0.5f;
    for (uint l = 0; l < 4; l++) {
        const uint qp = uint(h[1 + 4 * ib + l]);
        const uint signs = gg_ksigns((aux >> (7 * l)) & 127);
        o.emit(2 * l, db * gg_grid4(grid_tab[qp & 0xFF]) * gg_signs(signs, false));
        o.emit(2 * l + 1, db * gg_grid4(grid_tab[qp >> 8]) * gg_signs(signs, true));
    }
}

// The same against the grid staged as one half4 an entry (`stagedGrid`).
template <typename O>
inline void deq_iq3_xxs_h(const device uint8_t *b, uint ib, thread O &o, threadgroup const half4 *gh) {
    const device ushort *h = (const device ushort *)b;
    const uint aux = uint(h[33 + 2 * ib]) | (uint(h[34 + 2 * ib]) << 16);
    const float db = float(as_type<half>(h[0])) * (0.5f + float(aux >> 28)) * 0.5f;
    for (uint l = 0; l < 4; l++) {
        const uint qp = uint(h[1 + 4 * ib + l]);
        const uint signs = gg_ksigns((aux >> (7 * l)) & 127);
        o.emit(2 * l, db * float4(gh[qp & 0xFF]) * gg_signs(signs, false));
        o.emit(2 * l + 1, db * float4(gh[qp >> 8]) * gg_signs(signs, true));
    }
}
