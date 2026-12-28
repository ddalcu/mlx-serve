// A SIMD group multiplies W by X transposed. Each lane holds two
// adjacent columns of an 8x8 fragment, i.e. one byte of 4-bit codes.
const uint t = threadgroup_position_in_grid.z;
if (t >= tile_count[0]) return;
const uint4 tile = ((device const uint4*)tiles)[t];
const uint row = tile.x, expert = tile.y, rows = tile.z;
const uint col = threadgroup_position_in_grid.y * 32 + simdgroup_index_in_threadgroup * 16;
const uint lane = thread_index_in_simdgroup;
const uint r = (lane & 16) / 4 + (lane / 2) % 4;
const uint c = (lane & 8) / 2 + 2 * (lane % 2);

using Mat = simdgroup_matrix<float, 8, 8>;
auto run = [&](auto height) {
    constexpr int TM = decltype(height)::value;
    constexpr int TN = GU ? 2 : 4;
    Mat acc[4][TM];
    uint act[TM][2], off[TN];
    #pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < 4; ++j) acc[j][i] = Mat(0.0f);
        for (int l = 0; l < 2; ++l) {
            const uint ix = row + min(8 * i + c + l, rows - 1);
            act[i][l] = (GU ? rmap[ix] : ix) * K + r;
        }
    }
    for (int j = 0; j < TN; ++j) off[j] = (expert * N + col + 8 * j + r) * K;

    for (uint p = 0; p < K; p += 64) {
        float sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint q = (off[j % TN] + p) / 64;
            sc[j] = float((j < TN ? scales : up_scales)[q]);
            bi[j] = float((j < TN ? biases : up_biases)[q]);
        }
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 64; d += 8) {
            Mat a[4], b[TM];
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint q = (off[j % TN] + p + d + c) / 2;
                const uint code = ((device const uchar*)(j < TN ? w : up_w))[q];
                const float2 v = float2(float(code & 15), float(code >> 4));
                const bfloat2 wt = bfloat2(v * sc[j] + bi[j]);
                a[j].thread_elements()[0] = float(wt[0]);
                a[j].thread_elements()[1] = float(wt[1]);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
                b[i].thread_elements()[0] = float(x[act[i][0] + p + d]);
                b[i].thread_elements()[1] = float(x[act[i][1] + p + d]);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[j][i], a[j], b[i], acc[j][i]);
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i) {
        for (int l = 0; l < 2; ++l) {
            const uint ix = 8 * i + c + l;
            if (ix >= rows) continue;
            for (int j = 0; j < TN; ++j) {
                bfloat value = bfloat(acc[j][i].thread_elements()[l]);
                if constexpr (GU) {
                    const bfloat silu = value * sig[as_type<ushort>(value)];
                    value = silu * bfloat(acc[j + TN][i].thread_elements()[l]);
                }
                y[(row + ix) * N + col + 8 * j + r] = value;
            }
        }
    }
};
if (rows <= 8) run(metal::integral_constant<int, 1>{});
else if (rows <= 16) run(metal::integral_constant<int, 2>{});
else if (rows <= 24) run(metal::integral_constant<int, 3>{});
else run(metal::integral_constant<int, 4>{});
