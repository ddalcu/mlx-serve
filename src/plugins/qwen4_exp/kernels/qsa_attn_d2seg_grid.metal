const int qL = q_shape[2];
const int pL = pk_shape[2];
const int kL = pL + kq_shape[2];
const int Hq = q_shape[1];
const int Hk = kq_shape[1];
const int gqa = Hq / Hk;
const int KB = blocks_shape[2];

const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int bb = 0;
const int jsp = int(threadgroup_position_in_grid.z);
