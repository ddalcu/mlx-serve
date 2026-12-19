// The joined projection stores two halves or alternating blocks of eight. Each output row skips PAD columns.
constexpr int V = 8;
const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
const long per_row = F / V;
const long rows = both_shape[0];
if (idx >= rows * per_row) return;
const long r = idx / per_row;
const long c = (idx - r * per_row) * V;
const long gc = IL8 ? 2 * c : c;
const T* gp = both + r * (2L * F) + gc;
// An input at a nonzero offset (MLX passes a row-contiguous one without a copy) may start off a 16-byte boundary:
// then it is read element by element, the same values.
const bool vec = (reinterpret_cast<size_t>(both) & 15) == 0;
uint4 gv, uv;
if (vec) {
  gv = *reinterpret_cast<const uint4*>(gp);
  uv = *reinterpret_cast<const uint4*>(gp + (IL8 ? V : F));
} else {
  T* gq = reinterpret_cast<T*>(&gv);
  T* uq = reinterpret_cast<T*>(&uv);
#pragma unroll
  for (int i = 0; i < V; ++i) {
    gq[i] = gp[i];
    uq[i] = gp[(IL8 ? V : F) + i];
  }
}
const auto* bits = reinterpret_cast<const unsigned short*>(&gv);
const T* u = reinterpret_cast<const T*>(&uv);
uint4 ov;
T* o = reinterpret_cast<T*>(&ov);
#pragma unroll
for (int i = 0; i < V; ++i) o[i] = silu[bits[i]] * u[i];
*reinterpret_cast<uint4*>(y + r * (long)(F + PAD) + c) = ov;
