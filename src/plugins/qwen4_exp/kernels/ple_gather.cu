// One thread per output element (token t, head h, column i), the Metal twin's hash and bf16 rounding over an
// iq4_nl n-gram table in pinned host memory (zero-copy: params[P_PTR] is the buffer's address). `params`: ple_gpu.zig.
const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
const long long S = params[0];
const long long NH = params[1];
const long long DIM = params[5];
const long long B = params[87];
if (idx >= B * S * NH * DIM) return;
const long long i = idx % DIM;
const long long h = (idx / DIM) % NH;
const long long ctx = params[3] - 1;
const unsigned eos = (unsigned)params[4];
const long long t_flat = idx / (DIM * NH);
const long long b = t_flat / S;
const long long c = (t_flat % S) + ctx;
const long long prev_off = b * ctx;
const long long ids_off = b * S;
#define PLE_TOK(p) ((p) < ctx ? (unsigned)prev[prev_off + (p)] : (unsigned)ids[ids_off + (p) - ctx])

// NgramHash.rowIds: a shifted token reads as eos once the shift crosses an eos.
unsigned long long mixed = (unsigned long long)PLE_TOK(c) * (unsigned long long)params[13];
bool cut = false;
const long long order = 2 + h / params[2];
for (long long pos = 1; pos < order; pos++) {
    const unsigned tok = PLE_TOK(c - pos);
    cut = cut || tok == eos;
    mixed ^= (unsigned long long)(cut ? eos : tok) * (unsigned long long)params[13 + pos];
}
const long long vocab = params[21 + h];
long long r = (long long)mixed % vocab;
if (r < 0) r += vocab;
const unsigned long long row = (unsigned long long)(r + params[53 + h]);

// iq4_nl: 18-byte blocks of 32 (f16 d, 16 bytes of nibbles: the low ones are weights 0..15, the high ones 16..31).
const unsigned char *blk = (const unsigned char *)(unsigned long long)params[90] + row * (unsigned long long)params[89] + (i / 32) * 18;
const unsigned j = (unsigned)(i % 32);
const unsigned q = blk[2 + (j & 15)];
const int nib = (int)(j < 16 ? q & 0xF : q >> 4);
const signed char kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
const float d = __half2float(__ushort_as_half((unsigned short)(blk[0] | (blk[1] << 8))));
const unsigned u = __float_as_uint(d * (float)kv[nib]);
((unsigned short *)out)[idx] = (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
