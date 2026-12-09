// Block is 110 bytes (2-byte aligned): d, qs (8 bytes), and signs (4 bytes) load as ushorts.
template <typename O, typename G = constant uint32_t *>
inline void deq_iq3_s(const device uint8_t *b, uint ib, thread O &o, G grid_tab = iq3s_grid) {
    const device ushort *h = (const device ushort *)b;
    const uint qh = b[66 + ib];
    const uint signs = uint(h[37 + 2 * ib]) | (uint(h[38 + 2 * ib]) << 16);
    const uint8_t scales = b[106 + ib / 2];
    const uint nib = (ib % 2 == 0) ? (scales & 0xF) : (scales >> 4);
    const float db = float(as_type<half>(h[0])) * float(1 + 2 * nib);
    for (uint l = 0; l < 4; l++) {
        const uint qp = uint(h[1 + 4 * ib + l]);
        const uint s = (signs >> (8 * l)) & 0xFF;
        o.emit(2 * l, db * gg_grid4(grid_tab[(qp & 0xFF) | ((qh << (8 - 2 * l)) & 256)]) * gg_signs(s, false));
        o.emit(2 * l + 1, db * gg_grid4(grid_tab[(qp >> 8) | ((qh << (7 - 2 * l)) & 256)]) * gg_signs(s, true));
    }
}

// The same against the grid staged as one half4 an entry (`stagedGrid`).
template <typename O>
inline void deq_iq3_s_h(const device uint8_t *b, uint ib, thread O &o, threadgroup const half4 *gh) {
    const device ushort *h = (const device ushort *)b;
    const uint qh = b[66 + ib];
    const uint signs = uint(h[37 + 2 * ib]) | (uint(h[38 + 2 * ib]) << 16);
    const uint8_t scales = b[106 + ib / 2];
    const uint nib = (ib % 2 == 0) ? (scales & 0xF) : (scales >> 4);
    const float db = float(as_type<half>(h[0])) * float(1 + 2 * nib);
    for (uint l = 0; l < 4; l++) {
        const uint qp = uint(h[1 + 4 * ib + l]);
        const uint s = (signs >> (8 * l)) & 0xFF;
        o.emit(2 * l, db * float4(gh[(qp & 0xFF) | ((qh << (8 - 2 * l)) & 256)]) * gg_signs(s, false));
        o.emit(2 * l + 1, db * float4(gh[(qp >> 8) | ((qh << (7 - 2 * l)) & 256)]) * gg_signs(s, true));
    }
}
