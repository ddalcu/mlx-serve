// Sorted expert ids [n] (uint32) -> offs [E + 1] and tiles [E + 1] (int32).
// One 256-thread group binary-searches each expert's lower bound in O(log n), avoiding an [n, E] bool matrix.
const uint tid = thread_index_in_threadgroup;
const uint n = uint(ids_shape[0]);
for (uint e = tid; e <= E; e += threads_per_threadgroup.x) {
    uint lo = 0, hi = n;
    if (e == E) {
        lo = n;
    } else {
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if (ids[mid] < e) lo = mid + 1;
            else hi = mid;
        }
    }
    offs[e] = int(lo);
}
threadgroup_barrier(mem_flags::mem_device);
if (tid == 0) {
    int t = 0;
    tiles[0] = 0;
    for (uint e = 0; e < E; e++) {
        const int c = offs[e + 1] - offs[e];
        t += (c + PER - 1) / PER;
        tiles[e + 1] = t;
    }
}
