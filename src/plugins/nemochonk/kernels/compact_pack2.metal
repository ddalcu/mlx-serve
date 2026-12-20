const uint wi = thread_position_in_grid.x, r = thread_position_in_grid.y, e = thread_position_in_grid.z;
const int base = off[e];
const uint words = uint(off[e + 1] - base) >> 3;
if (wi >= words) return;
auto row = w + (size_t(e) * L + r) * (I / 8);
uint word = 0u;
for (uint j = 0; j < 8; ++j) {
    const int c = src[base + 8 * wi + j];
    if (c >= 0) word |= ((row[c >> 3] >> ((c & 7) * 4)) & 0xfu) << (4 * j);
}
out[size_t(base) * (L / 8) + size_t(r) * words + wi] = word;
