template <typename T>
static inline float msv_cb_read(
    const device T* w,
    const device T*,
    const device T*,
    size_t row,
    uint d,
    uint rank,
    uint,
    uint,
    uint,
    uint
) {
    return float(w[row * rank + d]);
}

template <typename T>
static inline float msv_cb_read(
    const device uint* w,
    const device T* sc,
    const device T* bi,
    size_t row,
    uint d,
    uint,
    uint w_words,
    uint n_grp,
    uint bits,
    uint gs
) {
    const uint mask = (1u << bits) - 1u;
    const uint bit = d * bits;
    const uint wi = bit >> 5;
    const uint off = bit & 31u;
    const device uint* rw = w + row * w_words;
    const uint w0 = rw[wi];
    const uint q = (off + bits <= 32u ? (w0 >> off) : ((w0 >> off) | (rw[wi + 1] << (32u - off)))) & mask;
    const uint g = d / gs;
    return float(sc[row * n_grp + g]) * float(q) + float(bi[row * n_grp + g]);
}
