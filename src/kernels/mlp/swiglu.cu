// silu(gate) * up, the CUDA twin of swiglu.metal: the sigmoid comes from the table MLX's own op chain filled, so the
// result is bit-equal to that chain. NSZ rides in as a template int.
const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= (unsigned)NSZ) return;
const T g = gate[i];
const T sig = sigtab[*(const unsigned short *)&g];
const T act = g * sig;
y[i] = act * up[i];
