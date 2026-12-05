// MoE prefill straight off the compressed bank: y[i] = x[i] . W[e(i)]^T for rows sorted by expert, no bf16 copy of the
// bank. One CTA = one (BN output columns, BM-row tile of one expert's run): the weight tile [BN, BK] is decoded into
// shared memory by DEQ_AT (bf16, as `dequant` writes it) and multiplied on the tensor cores (mma.sync m16n8k16,
// fp32 accumulate) against the x tile. `offs` [E+1] are the run starts, `tiles` [E+1] the first tile of each run;
// CTAs past tiles[E] (the grid is sized for the worst case) return at once.
constexpr int BM = 16, BN = 64, BK = 64, LD = BK + 8;
__shared__ __nv_bfloat16 xs[BM * LD];
__shared__ __nv_bfloat16 ws[BN * LD];
const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
const int g = lane / 4, tq = lane % 4;
const int t = blockIdx.y;
if (t >= tiles[E]) return;
int lo = 0, hi = E;
while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (tiles[mid] <= t) lo = mid; else hi = mid;
}
const int e = lo;
const int start = offs[e] + (t - tiles[e]) * BM;
const int count = min(BM, offs[e + 1] - start);
const int n0 = blockIdx.x * BN;
const uint8_t *wb = (const uint8_t *)w + (size_t)e * N * ROWB;

float acc[2][4];
#pragma unroll
for (int j = 0; j < 2; j++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[j][i] = 0.0f;

for (int s = 0; s < K / BK; s++) {
    for (int q = tid; q < BN * (BK / UNIT); q += 128) {
        const int r = q / (BK / UNIT), j = q % (BK / UNIT);
        __nv_bfloat16 *dst = ws + r * LD + j * UNIT;
        if (n0 + r < N) {
            const int uu = s * (BK / UNIT) + j;
            GgOut<T> o = {dst};
            DEQ_AT(wb, n0 + r, uu / UPB, uu % UPB, o);
        } else {
            for (int i = 0; i < UNIT; i++) dst[i] = __float2bfloat16(0.0f);
        }
    }
    for (int q = tid; q < BM * (BK / 8); q += 128) {
        const int r = q / (BK / 8), c = q % (BK / 8);
        unsigned long long v0 = 0, v1 = 0;
        if (r < count) {
            const unsigned long long *src = (const unsigned long long *)(x + (size_t)(start + r) * K + s * BK + c * 8);
            v0 = src[0];
            v1 = src[1];
        }
        unsigned long long *dst = (unsigned long long *)(xs + r * LD + c * 8);
        dst[0] = v0;
        dst[1] = v1;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
        const unsigned a0 = *(const unsigned *)&xs[g * LD + kk * 16 + 2 * tq];
        const unsigned a1 = *(const unsigned *)&xs[(g + 8) * LD + kk * 16 + 2 * tq];
        const unsigned a2 = *(const unsigned *)&xs[g * LD + kk * 16 + 2 * tq + 8];
        const unsigned a3 = *(const unsigned *)&xs[(g + 8) * LD + kk * 16 + 2 * tq + 8];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int n = warp * 16 + j * 8 + g;
            const unsigned b0 = *(const unsigned *)&ws[n * LD + kk * 16 + 2 * tq];
            const unsigned b1 = *(const unsigned *)&ws[n * LD + kk * 16 + 2 * tq + 8];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();
}
#pragma unroll
for (int j = 0; j < 2; j++) {
    const int col = n0 + warp * 16 + j * 8 + 2 * tq;
    if (col >= N) continue;
    if (g < count) {
        out[(size_t)(start + g) * N + col] = (T)acc[j][0];
        out[(size_t)(start + g) * N + col + 1] = (T)acc[j][1];
    }
    if (g + 8 < count) {
        out[(size_t)(start + g + 8) * N + col] = (T)acc[j][2];
        out[(size_t)(start + g + 8) * N + col + 1] = (T)acc[j][3];
    }
}
