const uint wi = thread_position_in_grid.x, c = thread_position_in_grid.y, e = thread_position_in_grid.z;
if (need[e] == 0) return;
const uint span = seg[size_t(e) * (I / 16) + (c >> 4)], bit = c & 15u;
const bool live = ((span >> 16) >> bit) & 1u;
const uint rank = live ? (span & 0xffffu) + popcount((span >> 16) & ((1u << bit) - 1u)) : 0u;
const size_t row = size_t(off[e]) + rank, dst = size_t(e) * I + c;
out_w[dst * (L / 8) + wi] = w1[row * (L / 8) + wi];
if (wi < L / 32) out_s[dst * (L / 32) + wi] = s1[row * (L / 32) + wi];
