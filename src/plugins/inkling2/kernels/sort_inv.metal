// Inkling 2: invert argsort order and derive sorted expert ids + token rmap in one pass.
const uint i = thread_position_in_grid.x;
const uint N = uint(ORDER_shape[0]);
if (i >= N) return;
const uint o = uint(ORDER[i]);
SEL[i] = FLAT[o];
RMAP[i] = o / uint(KSEL);
INV[o] = i;
