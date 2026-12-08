// Each group scatters consecutive histogram blocks. Prefixes count earlier experts,
// then earlier blocks of the same expert, then earlier lanes in this block.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint group = threadgroup_position_in_grid.x;
const uint groups = threadgroups_per_grid.x;
const uint blocks = counts_shape[0] / E;
const uint first = group * blocks / groups;
const uint end = (group + 1) * blocks / groups;
const uint n = ids_shape[0];
threadgroup uint offsets[E];
threadgroup uint keys[256];
threadgroup uint3 sums[8];

uint3 total(0);
for (uint base = 0; base < E; base += 256) {
    const uint e = base + tid;
    uint size = 0, before = 0;
    if (e < E) {
        for (uint b = 0; b < blocks; ++b) {
            const uint c = counts[b * E + e];
            size += c;
            before += b < first ? c : 0;
        }
    }
    const uint gate = (size + GU - 1) / GU, down = (size + DN - 1) / DN;
    const uint3 prefix(simd_prefix_exclusive_sum(size), simd_prefix_exclusive_sum(gate), simd_prefix_exclusive_sum(down));
    const uint3 sum(simd_sum(size), simd_sum(gate), simd_sum(down));
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint3 start = total + prefix;
    for (uint j = 0; j < 8; ++j) {
        if (j < sg) start += sums[j];
        total += sums[j];
    }
    if (e < E) {
        offsets[e] = start.x + before;
        if (e % groups == group) {
            for (uint j = 0; j < gate; ++j)
                ((device uint4*)gate_tiles)[start.y + j] = uint4(start.x + j * GU, e, min(uint(GU), size - j * GU), 0);
            for (uint j = 0; j < down; ++j)
                ((device uint4*)down_tiles)[start.z + j] = uint4(start.x + j * DN, e, min(uint(DN), size - j * DN), 0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (group == 0) {
    if (tid == 0) { gate_count[0] = total.y; down_count[0] = total.z; }
    for (uint j = total.y + tid; j < (n + GU - 1) / GU + min(uint(E), n); j += 256)
        ((device uint4*)gate_tiles)[j] = uint4(0);
    for (uint j = total.z + tid; j < (n + DN - 1) / DN + min(uint(E), n); j += 256)
        ((device uint4*)down_tiles)[j] = uint4(0);
}

for (uint b = first; b < end; ++b) {
    const uint i = b * 256 + tid;
    const uint key = i < n ? ids[i] : 0xffffffffu;
    keys[tid] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n && key < E) {
        uint pos = offsets[key];
        for (uint j = 0; j < tid; ++j) pos += uint(keys[j] == key);
        inverse[i] = pos;
        rows[pos] = i / TOPK;
        sorted[pos] = key;
        weight_words[pos] = weights[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < E; e += 256) offsets[e] += counts[b * E + e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#undef kernel
