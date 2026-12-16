const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int qL = q_shape[2];
const int Hq = meta[0];
const int Hk = meta[1];
const int gqa = Hq / Hk;
const int KB = meta[2];
const int kL = meta[3 + 2 * bb];
const long cap = meta[4 + 2 * bb];
const device auto* kq =
    bb == 1 ? kq1 : bb == 2 ? kq2 : bb == 3 ? kq3 :
    bb == 4 ? kq4 : bb == 5 ? kq5 : bb == 6 ? kq6 : bb == 7 ? kq7 :
    bb == 8 ? kq8 : bb == 9 ? kq9 : bb == 10 ? kq10 : bb == 11 ? kq11 : kq0;
const device auto* vq =
    bb == 1 ? vq1 : bb == 2 ? vq2 : bb == 3 ? vq3 :
    bb == 4 ? vq4 : bb == 5 ? vq5 : bb == 6 ? vq6 : bb == 7 ? vq7 :
    bb == 8 ? vq8 : bb == 9 ? vq9 : bb == 10 ? vq10 : bb == 11 ? vq11 : vq0;
const long qS[4] = {(long)Hq * qL * BD, (long)qL * BD, BD, 1};
const long blS[3] = {(long)qL * KB, KB, 1};
const long kqS[4] = {0, cap * BD, BD, 1};
const long vqS[4] = {0, cap * BD, BD, 1};
pacc += (long)bb * Hq * qL * NSPLIT * BD;
pml += (long)bb * Hq * qL * NSPLIT * 2;
