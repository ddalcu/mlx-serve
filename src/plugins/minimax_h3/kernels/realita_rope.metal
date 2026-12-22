const uint lane = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint head = thread_position_in_grid.z;
const size_t start = (size_t(head) * X_shape[2] + row) * 128;
if (lane >= 24) {
    const size_t tail = start + lane * 4;
    for (uint j = 0; j < 4; ++j) OUT[tail + j] = X[tail + j];
    return;
}
for (uint j = 0; j < 2; ++j) {
    const uint d = lane * 2 + j;
    const size_t i = start + d;
    const size_t r = size_t(row) * 48 + d;
    const float a = float(X[i]), b = float(X[i + 48]);
    const float c = float(COS[r]), s = float(SIN[r]);
    OUT[i] = bfloat(float(bfloat(a * c)) - float(bfloat(b * s)));
    OUT[i + 48] = bfloat(float(bfloat(b * c)) + float(bfloat(a * s)));
}
