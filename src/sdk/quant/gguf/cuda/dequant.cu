// One thread per unit, as the Metal twin, but the block's decoded values go out COOPERATIVELY.
// A thread owns a whole unit, so writing it directly puts the warp's stores UNIT*sizeof(T) apart and
// every store instruction touches one sector per lane (23.4 MB of q8_0 cost 1.01 ms that way, ~66
// GB/s of traffic). Staging the block's units in shared memory and then streaming them out with
// consecutive lanes on consecutive addresses makes the write coalesced.
// CUDA rounds the grid up to whole blocks, so the tail threads have no unit to decode.
extern __shared__ char gg_stage[];
T *buf = (T *)gg_stage;
const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
if (u < NU) {
    GgOut<T> o = {buf + (size_t)threadIdx.x * UNIT};
    DEQ_AT(w, u / (UPB * NB), (u / UPB) % NB, u % UPB, o);
}
__syncthreads();
const size_t base = (size_t)blockIdx.x * blockDim.x * UNIT;
const size_t total = (size_t)NU * UNIT;
const size_t span = base + (size_t)blockDim.x * UNIT <= total ? (size_t)blockDim.x * UNIT : total - base;
for (size_t i = threadIdx.x; i < span; i += blockDim.x) out[base + i] = buf[i];
