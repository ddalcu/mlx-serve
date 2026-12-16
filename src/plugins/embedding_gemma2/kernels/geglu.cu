// The per-layer input is a slice of [batch, tokens, layers, width]. Read it in place.
const int x = blockIdx.x * blockDim.x + threadIdx.x;
const int t = blockIdx.y, b = blockIdx.z;
const auto v = gate[b * gate_strides[0] + t * gate_strides[1] + x * gate_strides[2]];
const auto u = up[b * up_strides[0] + t * up_strides[1] + x * up_strides[2]];
y[((int64_t)b * gate_shape[1] + t) * gate_shape[2] + x] = lut[__bfloat16_as_ushort(v)] * u;
