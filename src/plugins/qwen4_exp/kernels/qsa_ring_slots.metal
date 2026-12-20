// Batched QSA raw-key ring shift-and-append for up to 24 slots (S=1..8, RING=32, D=128, bf16).
// Each threadgroup z=bb shifts slot bb's 32-row ring left by S and appends KNEW[bb, 0..S-1, :] at rows 32-S..31.
const int bb = int(threadgroup_position_in_grid.z);
const int tid = int(thread_position_in_threadgroup.x);
const device vec<bfloat, 4>* K4 = (const device vec<bfloat, 4>*)KNEW + (long)bb * (S * 32);
const device vec<bfloat, 4>* R4 = (const device vec<bfloat, 4>*)(
    bb == 1 ? R1 : bb == 2 ? R2 : bb == 3 ? R3 :
    bb == 4 ? R4_in : bb == 5 ? R5 : bb == 6 ? R6 : bb == 7 ? R7 :
    bb == 8 ? R8 : bb == 9 ? R9 : bb == 10 ? R10 : bb == 11 ? R11 :
    bb == 12 ? R12 : bb == 13 ? R13 : bb == 14 ? R14 : bb == 15 ? R15 :
    bb == 16 ? R16 : bb == 17 ? R17 : bb == 18 ? R18 : bb == 19 ? R19 :
    bb == 20 ? R20 : bb == 21 ? R21 : bb == 22 ? R22 : bb == 23 ? R23 : R0);
device vec<bfloat, 4>* O4 = (device vec<bfloat, 4>*)OUT + (long)bb * 1024;
for (int i = tid; i < 1024; i += 256) {
  const int row = i >> 5;
  const int col = i & 31;
  O4[i] = (row < 32 - S) ? R4[(row + S) * 32 + col] : K4[(row - (32 - S)) * 32 + col];
}
