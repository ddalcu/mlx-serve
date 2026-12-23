#ifdef GDP_FUSED
const int pitch = 1, start = 0;
#else
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int head = blockIdx.z, tokens = q_shape[1], heads = q_shape[2];
const int pitch = heads, start = head;
#endif
// MLX GEMV assigns adjacent keys to a lane. A warp keeps ROWS
// complete value rows resident through all tokens and terms.
constexpr int keys = DK / 32;
const int col = threadIdx.x * keys;
const int first = (blockIdx.y * blockDim.y + threadIdx.y) * ROWS;
const int base = (head * DV + first) * DK + col;
float state[ROWS][keys];
for (int r = 0; r < ROWS; ++r)
    for (int j = 0; j < keys; ++j)
        state[r][j] = initial[base + r * DK + j];

auto dot = [&](int r, const float *vec) {
    float partial = 0.f;
    for (int j = 0; j < keys; ++j)
        partial = fmaf(state[r][j], vec[j], partial);
    return cg::reduce(warp, partial, cg::plus<float>());
};
for (int t = 0; t < tokens; ++t) {
    const size_t slot = size_t(t) * pitch + start;
    float query[keys];
    for (int j = 0; j < keys; ++j) query[j] = q[slot * DK + col + j];
    for (int r = 0; r < ROWS; ++r)
        for (int j = 0; j < keys; ++j)
            state[r][j] *= decay[slot];

    for (int term = 0; term < TERMS; ++term) {
        const size_t i = slot * TERMS + term;
        float key[keys], value[ROWS];
        for (int j = 0; j < keys; ++j) key[j] = k[i * DK + col + j];
        for (int r = 0; r < ROWS; ++r) value[r] = v[i * DV + first + r];
        for (int r = 0; r < ROWS; ++r) {
            const float delta = (value[r] - dot(r, key)) * beta[i];
            // MLX materializes the outer product before adding it.
            for (int j = 0; j < keys; ++j) {
                const float change = __fmul_rn(delta, key[j]);
                state[r][j] = __fadd_rn(state[r][j], change);
            }
        }
    }

    for (int r = 0; r < ROWS; ++r) {
        const float read = dot(r, query);
        if (col == 0) y[slot * DV + first + r] = read;
#ifdef GDP_CAPTURE
        const size_t dst = size_t(t) * heads * DV * DK + base + r * DK;
        for (int j = 0; j < keys; ++j) seq[dst + j] = state[r][j];
#endif
    }
}
for (int r = 0; r < ROWS; ++r)
    for (int j = 0; j < keys; ++j)
        last[base + r * DK + j] = state[r][j];
