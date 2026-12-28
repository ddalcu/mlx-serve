uint n = thread_position_in_grid.y * 32 + thread_position_in_grid.x;
uint row = thread_position_in_grid.z;
T total = T(0.0f);
for (uint i = 0; i < 8; ++i) {
  const uint index = row * 8 + i;
  T p = act[index * 2048 + n] * scores[index];
  total = total + p;
}
uint out_idx = row * 2048 + n;
if (SHARED) {
  const T gl = glog[row];
  auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
  const T sig = (gl < 0) ? sy : 1 - sy;
  const T gated = T(float(sig) * float(sdown[out_idx]));
  total = T(float(total) + float(gated));
}
y[out_idx] = total;
