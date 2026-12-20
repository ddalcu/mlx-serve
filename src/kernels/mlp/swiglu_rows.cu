// One 16-byte vector from each half of a gate/up block.
const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= (size_t)both_shape[0] * (F / 8)) return;
constexpr int V = 8;
const T *gp = both + idx * 2 * V;
// An input at a nonzero offset (MLX passes a row-contiguous one without a copy) may start off a 16-byte boundary:
// then it is read element by element, the same values.
const bool vec = (reinterpret_cast<size_t>(both) & 15) == 0;
uint4 gv, uv;
if (vec) {
  gv = *reinterpret_cast<const uint4*>(gp);
  uv = *reinterpret_cast<const uint4*>(gp + V);
} else {
  T* gq = reinterpret_cast<T*>(&gv);
  T* uq = reinterpret_cast<T*>(&uv);
#pragma unroll
  for (int i = 0; i < V; ++i) {
    gq[i] = gp[i];
    uq[i] = gp[V + i];
  }
}
const auto* bits = reinterpret_cast<const unsigned short*>(&gv);
const T* u = reinterpret_cast<const T*>(&uv);
uint4 ov;
T* o = reinterpret_cast<T*>(&ov);
#pragma unroll
for (int i = 0; i < V; ++i) o[i] = silu[bits[i]] * u[i];
*reinterpret_cast<uint4*>(y + idx * V) = ov;
