// 3D grid (DIM, NH, B*S), threadgroup (min(DIM, 256), 1, 1): every thread in a simdgroup shares
// (h, t_flat), so lane 0 hashes the n-gram once and broadcasts the table row across all 32 lanes.
const uint i = thread_position_in_grid.x;
const uint h = thread_position_in_grid.y;
const uint t_flat = thread_position_in_grid.z;
const uint DIM = uint(params[5]);
const uint NH = uint(params[1]);
const uint S = uint(params[0]);
const uint B = uint(params[87]);
if (i >= DIM || h >= NH || t_flat >= B * S) return;

ulong row = 0;
if (thread_index_in_simdgroup == 0) {
  const uint ctx = uint(params[3] - 1);
  const uint eos = uint(params[4]);
  const uint b = t_flat / S;
  const uint c = (t_flat % S) + ctx;
  const long prev_off = long(b) * long(ctx);
  const long ids_off = long(b) * long(S);

  // NgramHash.rowIds: a shifted token reads as eos once the shift crosses an eos.
  ulong mixed = ulong(ple_tok_at(prev, prev_off, ids, ids_off, long(ctx), long(c))) * ulong(params[13]);
  bool cut = false;
  const uint order = 2u + h / uint(params[2]);
  for (uint pos = 1; pos < order; pos++) {
    const uint tok = ple_tok_at(prev, prev_off, ids, ids_off, long(ctx), long(c) - long(pos));
    cut = cut || tok == eos;
    mixed ^= ulong(cut ? eos : tok) * ulong(params[13 + pos]);
  }
  const long vocab = params[21 + h];
  long r = long(mixed) % vocab;
  if (r < 0) r += vocab;
  row = ulong(r + params[53 + h]);
}
const uint row_lo = simd_broadcast_first(uint(row));
const uint row_hi = simd_broadcast_first(uint(row >> 32));
row = (ulong(row_hi) << 32) | ulong(row_lo);

const uint bits = uint(params[6]);
ushort q16;
if (params[86] == 1) {
  // NVFP4: e2m1 code (low nibble first) times its e4m3 group scale times the global scale, in
  // NgramTable.dequantNvfp4Row's order, the codes read as MLX reads them (fp4_scale.metal).
  const uint b = uint(table[ulong(params[10]) + row * ulong(params[8]) * 4 + ulong(i >> 1)]);
  const uint c = (b >> ((i & 1u) * 4u)) & 0xFu;
  const float e2m1 = mlxserve_fp4_e2m1_value(c);
  const uint sb = uint(table[ulong(params[11]) + row * ulong(params[9]) + ulong(i >> 4)]);
  const float e4m3 = mlxserve_fp4_e4m3(sb);
  const float sc = e4m3 * as_type<float>(uint(params[85]));
  const uint u = as_type<uint>(e2m1 * sc);
  q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
} else if (params[88] != 0) {
  // F8_E4M3: one byte an element times the global scale, in NgramTable.dequantRow's order.
  const uint b = uint(table[ulong(params[10]) + row * ulong(params[8]) * 4 + ulong(i)]);
  const uint u = as_type<uint>(mlxserve_fp4_e4m3(b) * as_type<float>(uint(params[85])));
  q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
} else if (bits == 16) {
  q16 = ple_u16(table, ulong(params[10]) + (row * ulong(DIM) + ulong(i)) * 2);
} else {
  const uint off = i * bits;
  const ulong word = ulong(params[10]) + row * ulong(params[8]) * 4 + ulong((off >> 5) << 2);
  const uint bit_in_word = off & 31u;
  const ulong v = ple_word(table, word, bit_in_word + bits > 32u ? 8 : 4);
  const uint q = uint(v >> bit_in_word) & ((1u << bits) - 1u);
  const ulong g = row * ulong(params[9]) + ulong(i / uint(params[7]));
  const ushort raw_s = ple_u16(table, ulong(params[11]) + g * 2);
  const ushort raw_b = ple_u16(table, ulong(params[12]) + g * 2);
  const float scale = (params[86] == 2) ? float(as_type<half>(raw_s)) : as_type<float>(uint(raw_s) << 16);
  const float bias = (params[86] == 2) ? float(as_type<half>(raw_b)) : as_type<float>(uint(raw_b) << 16);
  // q < 2^8 times an 8-bit (bf16) or 11-bit (f16) mantissa scale is exact in f32 (<= 19 bits),
  // so FMA contraction cannot move a bit. The global weight scale applies after, as in NgramTable.dequantRow.
  const float ws = as_type<float>(uint(params[85]));
  const uint u = as_type<uint>((float(q) * scale + bias) * ws);
  q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
const ulong idx = (ulong(t_flat) * ulong(NH) + ulong(h)) * ulong(DIM) + ulong(i);
out[idx] = as_type<bfloat16_t>(q16);
