// One thread per output element (token t, head h, column i). `params` layout: see ple_gpu.zig.
const ulong idx = thread_position_in_grid.x;
const long S = params[0];
const long NH = params[1];
const long DIM = params[5];
const long B = params[87];
if (long(idx) >= B * S * NH * DIM) return;
const long i = long(idx) % DIM;
const long h = (long(idx) / DIM) % NH;
const long ctx = params[3] - 1;
const uint eos = uint(params[4]);
const long t_flat = long(idx) / (DIM * NH);
const long b = t_flat / S;
const long c = (t_flat % S) + ctx;
const long prev_off = b * ctx;
const long ids_off = b * S;

// NgramHash.rowIds: a shifted token reads as eos once the shift crosses an eos.
ulong mixed = ulong(ple_tok_at(prev, prev_off, ids, ids_off, ctx, c)) * ulong(params[13]);
bool cut = false;
const long order = 2 + h / params[2];
for (long pos = 1; pos < order; pos++) {
  const uint tok = ple_tok_at(prev, prev_off, ids, ids_off, ctx, c - pos);
  cut = cut || tok == eos;
  mixed ^= ulong(cut ? eos : tok) * ulong(params[13 + pos]);
}
const long vocab = params[21 + h];
long r = long(mixed) % vocab;
if (r < 0) r += vocab;
const ulong row = ulong(r + params[53 + h]);

const long bits = params[6];
ushort q16;
if (params[86] == 1) {
  // NVFP4: e2m1 code (low nibble first) times its e4m3 group scale times the global scale, in
  // NgramTable.dequantNvfp4Row's order, the codes read as MLX reads them (fp4_scale.metal).
  const uint b = uint(table[ulong(params[10]) + row * ulong(params[8]) * 4 + ulong(i / 2)]);
  const uint c = (b >> uint((i % 2) * 4)) & 0xFu;
  const float e2m1 = mlxserve_fp4_e2m1_value(c);
  const uint sb = uint(table[ulong(params[11]) + row * ulong(params[9]) + ulong(i / 16)]);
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
  const ulong off = ulong(i * bits);
  const ulong word = ulong(params[10]) + row * ulong(params[8]) * 4 + (off / 32) * 4;
  const ulong v = ple_word(table, word, off % 32 + ulong(bits) > 32 ? 8 : 4);
  const uint q = uint(v >> (off % 32)) & ((1u << uint(bits)) - 1u);
  const ulong g = row * ulong(params[9]) + ulong(i / params[7]);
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
out[idx] = as_type<bfloat16_t>(q16);
