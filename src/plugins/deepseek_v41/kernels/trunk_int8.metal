// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int SM = 16;
constexpr int BK_padded = 80;
constexpr int tile_size = BN * BK_padded;
threadgroup int8_t Ws[2 * tile_size];
threadgroup bfloat Sb[2 * BN] __attribute__((aligned(16)));
threadgroup bfloat Fb[2 * BN] __attribute__((aligned(16)));
const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;
const int M = M_size;
const int K = xq_shape[1];
const int N = w_shape[0];
const int y_row = int(threadgroup_position_in_grid.y) * BM;
const int y_col = int(threadgroup_position_in_grid.x) * BN;
const int rows = min(SM, M - y_row - SM * int(simd_gid));
affine_int8_nax_gemm_tile<bfloat>(
    xq, xs, w, scales, biases, y, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, Fb, BITS);
