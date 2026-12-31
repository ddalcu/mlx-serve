// silu(gate) * up, the CUDA twin of swiglu.metal: the sigmoid comes from the table MLX's own op chain filled, so the
// result is bit-equal to that chain. The length comes from the shape: one module serves every token count.
const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
if (blockIdx.x + 1 == gridDim.x) {
  unsigned n = 1;
  for (int d = 0; d < gate_ndim; ++d) n *= gate_shape[d];
  if (i >= n) return;
}
const T g = gate[i];
const T sig = sigtab[*(const unsigned short *)&g];
const T act = g * sig;
y[i] = act * up[i];
