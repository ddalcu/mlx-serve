// One output per SIMD group for adapters, GDP and the MLP up projection.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.y;
float acc[1];
rq_rowdot<K, 64, 1, 8>((const device uint8_t*)w + row * K,
    scales + row * (K/64), biases + row * (K/64), x, lane, acc);
if (lane == 0) {
    bfloat value = bfloat(acc[0]);
    if constexpr (OP == 1) value *= side[row];
    if constexpr (OP == 2) value += side[row];
    if constexpr (OP == 3) value = value > 0 ? value * value : bfloat(0);
    y[row] = value;
}
