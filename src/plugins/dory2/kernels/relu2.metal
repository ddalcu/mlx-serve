// ReLU squared with one read and write per element.
const uint base = thread_position_in_grid.y * 12288 + thread_position_in_grid.x * 4;
for (uint i = 0; i < 4; ++i) {
    bfloat v = metal::max(activation[base+i], bfloat(0));
    output_data[base+i] = v * v;
}
