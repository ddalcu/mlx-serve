// Adaptive top-k slot remap: one simdgroup per row. A routed slot whose weight
// is under TAU x the row's top weight — or already non-positive — is dead: its
// id is remapped to 0xffffffff (the sentinel the decode gather kernels skip)
// and its weight zeroed. The survivors are rescaled to the row's original mass
// so the weighted expert sum keeps its scale; when nothing dies that scale is
// f32 1.0, an exact pass-through in T. The argmax can never die (TAU < 1).
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
const size_t base = (size_t)row * uint(NK);
const bool in = lane < uint(NK);
const float w = in ? float(scores[base + lane]) : 0.0f;
const float wmax = simd_max(w);
const float floor_w = wmax * float(tau_v[0]);
const bool dead = !(w > floor_w);
const float orig = simd_sum(w);
const float kept = simd_sum(dead ? 0.0f : w);
const float scale = kept > 0.0f ? orig / kept : 1.0f;
if (in) {
    rinds[base + lane] = dead ? 0xffffffffu : inds[base + lane];
    rscores[base + lane] = T(dead ? 0.0f : w * scale);
}
