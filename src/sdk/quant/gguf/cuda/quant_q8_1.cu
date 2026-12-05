// Activations to q8_1, byte-for-byte llama.cpp's `quantize_q8_1` (ggml-cuda/quantize.cu): per 32
// values d = amax/127, q = round(x/d) (0 when amax is 0), and ds = (d, d * sum of the QUANTIZED q).
// Block layout is theirs too: half d, half s, then 32 int8 — 36 bytes. One thread per block.
// LOSSY: this is the activation quantization that lets `__dp4a` do four MACs at once, and it is what
// llama.cpp's decode of a quantized model does by default.
const unsigned ib = blockIdx.x * blockDim.x + threadIdx.x;
if (ib >= (unsigned)NBLK) return;
const unsigned row = ib / (unsigned)(K / 32);
const unsigned blk = ib % (unsigned)(K / 32);
const T *xp = x + (size_t)row * K + (size_t)blk * 32;

float amax = 0.0f;
#pragma unroll
for (unsigned j = 0; j < 32; j++) amax = fmaxf(amax, fabsf((float)xp[j]));
const float d = amax / 127.0f;

signed char q[32];
int sum = 0;
#pragma unroll
for (unsigned j = 0; j < 32; j++) {
    const signed char qq = amax == 0.0f ? (signed char)0 : (signed char)roundf((float)xp[j] / d);
    q[j] = qq;
    sum += (int)qq;
}

uint8_t *o = out + (size_t)ib * 36;
const unsigned short dh = __half_as_ushort(__float2half(d));
const unsigned short sh = __half_as_ushort(__float2half(d * (float)sum));
o[0] = (uint8_t)(dh & 0xFF);
o[1] = (uint8_t)(dh >> 8);
o[2] = (uint8_t)(sh & 0xFF);
o[3] = (uint8_t)(sh >> 8);
#pragma unroll
for (unsigned j = 0; j < 32; j++) o[4 + j] = (uint8_t)q[j];
