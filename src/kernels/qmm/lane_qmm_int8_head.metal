// MLX's `QuantizedBlockLoaderInt` (quantized_nax.h, MIT) over a tiled weight
// (`lane_qmm.tileInPlace`): column c's group g is GB bytes at
// (c / NT_) * KG_ * NT_ * GB + g * NT_ * GB + (c % NT_) * GB, and its (s, b)
// pair sits group-major in ST (the first KG_ / 2 groups) or BT (the rest). It
// stores the codes as q - 2^(BITS-1) in MLX's K order, the scale as MLX does,
// and the bias at the same slot.
template <short BITS_, int NT_, int KG_, int NTOT_>
struct LaneInt8Loader {
  static constant constexpr const short pack_factor = BITS_ == 6 ? 4 : 8 / BITS_;
  static constant constexpr const short bytes_per_pack = BITS_ == 6 ? 3 : 1;
  static constant constexpr const short BCOLS_PACKED = 64 / pack_factor;
  static constant constexpr const short n_reads = (BCOLS_PACKED * 64) / 128;
  static constant constexpr const short n_words = n_reads * bytes_per_pack / 4;
  static constant constexpr const int GB = 8 * BITS_;
  static constant constexpr const int offset = 1 << (BITS_ - 1);
  static_assert(BITS_ == 4 || BITS_ == 6 || BITS_ == 8, "4, 6 and 8 bits");
  static_assert(n_reads * pack_factor == 32, "A thread's values are one 32-value block of one group");

  const short bi;
  const short bj;
  const int nrow;
  const device uint8_t* src;
  const device bfloat* st;
  const device bfloat* bt;
  uint32_t raw[n_words];
  bfloat scale;
  bfloat bias;

  LaneInt8Loader(const device uint32_t* w, const device bfloat* st_, const device bfloat* bt_, int col0, ushort simd_group_id, ushort simd_lane_id) thread
      : bi(n_reads * (simd_group_id * 32 + simd_lane_id) / BCOLS_PACKED),
        bj((n_reads * (simd_group_id * 32 + simd_lane_id)) % BCOLS_PACKED),
        nrow(col0 + bi),
        src((const device uint8_t*)w + (int64_t)(nrow / NT_) * KG_ * (NT_ * GB) + (nrow % NT_) * GB + bj * bytes_per_pack),
        st(st_),
        bt(bt_) {}

  // k: first column of the step (one 64-value group)
  void fetch(const int k) thread {
    const int g = k / 64;
    auto p = (const device uint32_t*)(src + (int64_t)g * (NT_ * GB));
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = p[i];
    }
    const device bfloat* sb = (g < KG_ / 2 ? st : bt) + (size_t(g % (KG_ / 2)) * NTOT_ + nrow) * 2;
    scale = sb[0];
    bias = sb[1];
  }

  void store(threadgroup int8_t* dst, threadgroup bfloat* sb, threadgroup bfloat* fb) const thread {
    dst += bi * (64 + 16) + bj * pack_factor;
    uint q[8];
    if constexpr (BITS_ == 4) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const uint u = raw[i];
        q[2 * i] = ((u & 0x0f0f0f0f) + 0x78787878) ^ 0x80808080;
        q[2 * i + 1] = (((u >> 4) & 0x0f0f0f0f) + 0x78787878) ^ 0x80808080;
      }
    } else if constexpr (BITS_ == 6) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        const uint w0 = raw[3 * i];
        const uint w1 = raw[3 * i + 1];
        const uint w2 = raw[3 * i + 2];
        const uint seg[4] = {w0 & 0xffffff, (w0 >> 24) | ((w1 & 0xffff) << 8), (w1 >> 16) | ((w2 & 0xff) << 16), w2 >> 8};
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          const uint v = seg[j];
          const uint b = (v & 0x3f) | ((v << 2) & 0x3f00) | ((v << 4) & 0x3f0000) | ((v << 6) & 0x3f000000);
          q[4 * i + j] = (b + 0x60606060) ^ 0x80808080;
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 8; i++) {
        q[i] = raw[i] ^ 0x80808080;
      }
    }
    *(threadgroup uint4*)dst = uint4(q[0], q[2], q[4], q[6]);
    *(threadgroup uint4*)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
    if (bj == 0) {
      const short slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
      sb[slot] = scale;
      fb[slot] = bias;
    }
  }
};
