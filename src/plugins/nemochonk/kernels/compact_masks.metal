const uint wi = thread_position_in_grid.x, e = thread_position_in_grid.y;
auto col = w + size_t(e) * L * (I / 8) + wi;
uint acc = 0u;
for (uint r = 0; r < L; ++r) acc |= col[size_t(r) * (I / 8)] & 0x77777777u;
const uint nz = (acc | (acc >> 1) | (acc >> 2)) & 0x11111111u;
uint m = 0u;
for (uint j = 0; j < 8; ++j) m |= ((nz >> (4 * j)) & 1u) << j;
out[size_t(e) * (I / 8) + wi] = m;
