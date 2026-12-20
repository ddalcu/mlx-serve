const uint wi = thread_position_in_grid.x, r = thread_position_in_grid.y, e = thread_position_in_grid.z;
if (need[e] == 0) return;
const uint span = seg[size_t(e) * (I / 16) + (wi >> 1)], half8 = (wi & 1u) * 8u;
const uint mask = (span >> 16) >> half8;
uint rank = (span & 0xffffu) + popcount((span >> 16) & ((1u << half8) - 1u));
const int base = off[e];
const uint words = uint(off[e + 1] - base) >> 3;
auto row = w2 + size_t(base) * (L / 8) + size_t(r) * words;
uint word = 0u;
for (uint j = 0; j < 8; ++j) {
    if (((mask >> j) & 1u) == 0u) continue;
    word |= ((row[rank >> 3] >> ((rank & 7u) * 4u)) & 0xfu) << (4 * j);
    ++rank;
}
out[(size_t(e) * L + r) * (I / 8) + wi] = word;
