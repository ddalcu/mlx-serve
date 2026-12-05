// MoE prefill straight off the compressed bank: y[i] = x[i] . W[e(i)]^T for rows sorted by expert, no bf16 copy of the
// bank. One CTA = one (BN output columns, BM-row tile of one expert's run; BM = 16, 32 or 64, a template int): the weight tile [BN, BK] is decoded into
// shared memory by DEQ_AT (bf16, as `dequant` writes it) and multiplied on the tensor cores (mma.sync m16n8k16,
// fp32 accumulate) against the x tile. `offs` [E+1] are the run starts, `tiles` [E+1] the first tile of each run;
// CTAs past tiles[E] (the grid is sized for the worst case) return at once. With LHS the sorted row i reads x row lhs[i]
// (the gather the caller would otherwise materialize), else x row i.
constexpr int MT = BM / 16, BN = 64, BK = 64, LD = BK + 8;
// `GgOut` for the weight tile: 4 weights as two packed bf16 pairs in one 8-byte shared store.
struct GgSmemOut {
    __nv_bfloat16 *out;
    __device__ void emit(uint i, float4 v) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        *(uint2 *)(out + 4 * i) = make_uint2(*(const unsigned *)&a, *(const unsigned *)&b);
    }
};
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

float acc[MT][2][4];
#pragma unroll
for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[m][j][i] = 0.0f;

for (int s = 0; s < K / BK; s++) {
    for (int q = tid; q < BN * (BK / UNIT); q += 128) {
        const int r = q / (BK / UNIT), j = q % (BK / UNIT);
        __nv_bfloat16 *dst = ws + r * LD + j * UNIT;
        if (n0 + r < N) {
            const int uu = s * (BK / UNIT) + j;
            GgSmemOut o = {dst};
            DEQ_AT(wb, n0 + r, uu / UPB, uu % UPB, o);
        } else {
            for (int i = 0; i < UNIT; i++) dst[i] = __float2bfloat16(0.0f);
        }
    }
    for (int q = tid; q < BM * (BK / 8); q += 128) {
        const int r = q / (BK / 8), c = q % (BK / 8);
        unsigned long long v0 = 0, v1 = 0;
        if (r < count) {
            const size_t xr = LHS ? (size_t)lhs[start + r] : (size_t)(start + r);
            const unsigned long long *src = (const unsigned long long *)(x + xr * K + s * BK + c * 8);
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
        // B fragments of both 8-column halves of the warp's 16 columns: matrices (j0, k0-7), (j0, k8-15), (j1, k0-7), (j1, k8-15).
        unsigned b0[2], b1[2];
        {
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&ws[(warp * 16 + (lane / 16) * 8 + lane % 8) * LD + kk * 16 + ((lane / 8) & 1) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0[0]), "=r"(b1[0]), "=r"(b0[1]), "=r"(b1[1]) : "r"(sa));
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
            unsigned a0, a1, a2, a3;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&xs[(m * 16 + (lane / 8 & 1) * 8 + lane % 8) * LD + kk * 16 + (lane / 16) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
#pragma unroll
            for (int j = 0; j < 2; j++) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[m][j][0]), "+f"(acc[m][j][1]), "+f"(acc[m][j][2]), "+f"(acc[m][j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
            }
        }
    }
    __syncthreads();
}
#pragma unroll
for (int m = 0; m < MT; m++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int col = n0 + warp * 16 + j * 8 + 2 * tq;
        if (col >= N) continue;
        const int r0 = m * 16 + g, r1 = r0 + 8;
        if (r0 < count) {
            out[(size_t)(start + r0) * N + col] = (T)acc[m][j][0];
            out[(size_t)(start + r0) * N + col + 1] = (T)acc[m][j][1];
        }
        if (r1 < count) {
            out[(size_t)(start + r1) * N + col] = (T)acc[m][j][2];
            out[(size_t)(start + r1) * N + col + 1] = (T)acc[m][j][3];
        }
    }
}
