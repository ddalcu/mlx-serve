// Block is 82 bytes (2-byte aligned): d, qs (4 bytes), and signs (4 bytes) load as ushorts.
template <typename O, typename G = constant uint64_t *>
inline void deq_iq2_s(const device uint8_t *b, uint ib, thread O &o, G grid_tab = iq2s_grid) {
    const device ushort *h = (const device ushort *)b;
    const float d = float(as_type<half>(h[0]));
    const uint qs = uint(h[1 + 2 * ib]) | (uint(h[2 + 2 * ib]) << 16);
    const uint signs = uint(h[17 + 2 * ib]) | (uint(h[18 + 2 * ib]) << 16);
    const uint qh = b[66 + ib];
    const uint8_t scales = b[74 + ib];
    const float db[2] = {
        d * (0.5f + float(scales & 0xF)) * 0.25f,
        d * (0.5f + float(scales >> 4)) * 0.25f,
    };
    for (uint l = 0; l < 4; l++) {
        const uint q = (qs >> (8 * l)) & 0xFF;
        const uint s = (signs >> (8 * l)) & 0xFF;
        const uint64_t grid = grid_tab[q | ((qh << (8 - 2 * l)) & 0x300)];
        o.emit(2 * l, db[l / 2] * gg_grid4(uint32_t(grid)) * gg_signs(s, false));
        o.emit(2 * l + 1, db[l / 2] * gg_grid4(uint32_t(grid >> 32)) * gg_signs(s, true));
    }
}
