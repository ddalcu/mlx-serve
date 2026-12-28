// Two query heads share a KV read. Preserve MLX sdpa_vector's order within each slot.
const uint slot = threadgroup_position_in_grid.z;
const uint block = threadgroup_position_in_grid.x;
const device int* row = meta + 1 + slot * 4;
const uint length = row[0], stride = row[1], start = row[2], splits = row[3];
if (block >= splits) return;
const uint group = threadgroup_position_in_grid.y;
const uint h = group * 8 + simdgroup_index_in_threadgroup * 2;
const uint lane = thread_index_in_simdgroup;
const device bfloat *keys, *vals;
switch (slot) {
  case 0: keys = k0; vals = v0; break;
  case 1: keys = k1; vals = v1; break;
  case 2: keys = k2; vals = v2; break;
  case 3: keys = k3; vals = v3; break;
  case 4: keys = k4; vals = v4; break;
  case 5: keys = k5; vals = v5; break;
  case 6: keys = k6; vals = v6; break;
  default: keys = k7; vals = v7; break;
}
keys += group * stride + lane * 8;
vals += group * stride + lane * 8;
const float scale = as_type<float>(meta[0]);
float query[2][8], num[2][8] = {};
float peak[2], norm[2] = {};
for (int t = 0; t < 2; ++t) {
  const auto base = slot * q_strides[0] + (h + t) * q_strides[1];
  for (uint i = 0; i < 8; ++i) query[t][i] = float(q[base + (lane * 8 + i) * q_strides[3]]) * scale;
  peak[t] = -metal::numeric_limits<float>::max();
}
for (uint pos = block; pos < length; pos += splits) {
  float k[8], v[8];
  for (uint j = 0; j < 8; ++j) {
    k[j] = float(keys[pos * 256 + j]);
    v[j] = float(vals[pos * 256 + j]);
  }
  for (int t = 0; t < 2; ++t) {
    float dot = 0;
    for (uint j = 0; j < 8; ++j) dot += query[t][j] * k[j];
    dot = simd_sum(dot);
    const float next = max(peak[t], dot);
    const float old = fast::exp(peak[t] - next), w = fast::exp(dot - next);
    peak[t] = next;
    norm[t] = norm[t] * old + w;
    for (uint j = 0; j < 8; ++j) num[t][j] = num[t][j] * old + w * v[j];
  }
}
for (int t = 0; t < 2; ++t) {
  const uint i = start * 16 + (h + t) * splits + block;
  if (lane == 0) {
    weight[i * 2] = peak[t];
    weight[i * 2 + 1] = norm[t];
  }
  // Only the two-pass MLX path rounds partial values to the activation type.
  for (int j = 0; j < 8; ++j)
    vals_out[i * 256 + lane * 8 + j] = splits == 32 ? U(num[t][j]) : U(bfloat(num[t][j]));
}
