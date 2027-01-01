const uint i = thread_position_in_grid.x;
if (i >= uint(N)) return;
const uint src = order[i];
inv[src] = i;
rows[i] = src / uint(K);
sidx[i] = flat[src];
w_sorted[i] = wts[src];
