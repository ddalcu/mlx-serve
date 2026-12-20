// Each group holds G gates then G up values. G divides the row width, so groups
// can be indexed across rows. The sigmoid table preserves MLX's rounding.
constexpr unsigned V = G == 8 ? 8 : 1;
const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * V;
if (blockIdx.x + 1 == gridDim.x) {
  unsigned n = 1;
  for (int d = 0; d < both_ndim; ++d) n *= both_shape[d];
  if (i >= n / 2) return;
}
const T* gate = both + (i / G) * (2 * G) + i % G;
struct alignas(V * sizeof(T)) Pack { T v[V]; };
const auto load = [](const T* p) {
  // A contiguous slice may start off a 16-byte boundary.
  if (reinterpret_cast<size_t>(p) % alignof(Pack) == 0) return *reinterpret_cast<const Pack*>(p);
  Pack value;
  memcpy(&value, p, sizeof(value));
  return value;
};
const Pack g = load(gate), up = load(gate + G);
Pack out;
#pragma unroll
for (int j = 0; j < V; ++j) {
  const T act = g.v[j] * sigtab[*reinterpret_cast<const unsigned short*>(&g.v[j])];
  out.v[j] = act * up.v[j];
}
*reinterpret_cast<Pack*>(y + i) = out;
