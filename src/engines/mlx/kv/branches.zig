//! The engine's tests for `sdk/kv/branches.zig` (the CoW radix branch set).

const std = @import("std");
const sdk_branches = @import("../../../sdk/kv/branches.zig");
const engine_kv = @import("cache.zig");
const mlx = @import("../../../mlx/ffi.zig");

const testing = std.testing;
const KVCache = engine_kv.KVCache;
const Branches = sdk_branches.Branches;
const kvAppendPrefill = engine_kv.kvAppendPrefill;

fn expectViewEq(a: *KVCache, b: *KVCache, s: mlx.mlx_stream) !void {
    try testing.expectEqual(b.entries[0].offset, a.entries[0].offset);
    var av = try a.denseView(0, s);
    defer av.deinit();
    var bv = try b.denseView(0, s);
    defer bv.deinit();
    try testing.expectEqualSlices(c_int, mlx.getShape(bv.k), mlx.getShape(av.k));
    for ([_][2]mlx.mlx_array{ .{ av.k, bv.k }, .{ av.v, bv.v } }) |pair| {
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, pair[0], pair[1], false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}

test "branches: a 3-way fork freezes one spine, keeps tails private, reads equal private caches" {
    const s = mlx.gpuStream();

    // Donor prefills 300 tokens; three private references replay the same
    // prefix plus each branch's own 55-token tail.
    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    try kvAppendPrefill(&donor, 300, 101, s);
    donor.evalState();
    const donor_k_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(donor.entries[0].keys).?);
    const donor_v_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(donor.entries[0].values).?);

    var refs: [3]KVCache = undefined;
    for (&refs, 0..) |*r, i| {
        r.* = try KVCache.init(testing.allocator, 1);
        try kvAppendPrefill(r, 300, 101, s);
        try kvAppendPrefill(r, 55, 1000 + @as(u32, @intCast(i)) * 977, s);
    }
    defer for (&refs) |*r| r.deinit();
    var private_bytes: u64 = 0;
    for (&refs) |*r| private_bytes += r.residentBytes();

    var set = try Branches.fork(testing.allocator, &donor, 300, 3, 64, s);
    defer set.deinit();
    try testing.expectEqual(@as(usize, 300), set.fork_at);

    for (set.caches, 0..) |*b, i| {
        try testing.expect(b.willSplitSharedPrefix(300));
        try kvAppendPrefill(b, 55, 1000 + @as(u32, @intCast(i)) * 977, s);
        const e = b.entries[0];
        // The spine froze read-only: every branch's prefix is the donor's own buffer.
        try testing.expectEqual(@as(usize, 300), e.prefix_len);
        try testing.expectEqual(donor_k_ptr, @intFromPtr(mlx.mlx_array_data_bfloat16(e.prefix_keys).?));
        try testing.expectEqual(donor_v_ptr, @intFromPtr(mlx.mlx_array_data_bfloat16(e.prefix_values).?));
        try expectViewEq(b, &refs[i], s);
    }
    // One spine plus three tails bills under three whole private caches.
    try testing.expect(set.residentBytes() < private_bytes);
}

test "branches: a donor appending past the fork never touches the frozen prefix" {
    const s = mlx.gpuStream();

    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    donor.reserve(1024); // In-place append: the branches' spine IS this buffer.
    try kvAppendPrefill(&donor, 300, 101, s);
    donor.evalState();
    const donor_k_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(donor.entries[0].keys).?);

    var ref = try KVCache.init(testing.allocator, 1);
    defer ref.deinit();
    try kvAppendPrefill(&ref, 300, 101, s);
    try kvAppendPrefill(&ref, 40, 5001, s);

    var set = try Branches.fork(testing.allocator, &donor, 300, 3, 64, s);
    defer set.deinit();

    // The donor keeps generating on its own buffer while branches share it.
    // Its write detaches onto a fresh buffer; the spine snapshot still holds
    // the pre-fork one, so the branches' frozen prefix is untouched.
    try kvAppendPrefill(&donor, 10, 9001, s);
    donor.evalState();
    try testing.expect(donor_k_ptr != @intFromPtr(mlx.mlx_array_data_bfloat16(donor.entries[0].keys).?));
    try testing.expectEqual(donor_k_ptr, @intFromPtr(mlx.mlx_array_data_bfloat16(set.spine.entries[0].keys).?));
    try testing.expectEqual(@as(usize, 310), donor.entries[0].offset);

    // Each branch writes its own tail and still reads the spine intact.
    for (set.caches) |*b| {
        try kvAppendPrefill(b, 40, 5001, s);
        try expectViewEq(b, &ref, s);
    }
}

test "branches: a donor that restores before rewinding detaches instead of corrupting the spine" {
    const s = mlx.gpuStream();

    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    try kvAppendPrefill(&donor, 300, 101, s);
    donor.evalState();
    var dsnap = try donor.snapshot();
    defer dsnap.deinit();

    var ref = try KVCache.init(testing.allocator, 1);
    defer ref.deinit();
    try kvAppendPrefill(&ref, 300, 101, s);
    try kvAppendPrefill(&ref, 55, 7001, s);

    var set = try Branches.fork(testing.allocator, &donor, 300, 3, 64, s);
    defer set.deinit();
    for (set.caches) |*b| try kvAppendPrefill(b, 55, 7001, s);

    // The donor rewinds below the fork and rewrites — only after restoring
    // its own snapshot, so its write detaches copy-on-write.
    try donor.restore(&dsnap);
    try donor.truncate(100, s);
    try kvAppendPrefill(&donor, 50, 4242, s);

    for (set.caches) |*b| try expectViewEq(b, &ref, s);
}

test "branches: refork descends the radix onto a live sibling" {
    const s = mlx.gpuStream();

    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    try kvAppendPrefill(&donor, 300, 101, s);
    donor.evalState();
    const donor_k_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(donor.entries[0].keys).?);

    // Reference = spine 300 + sibling's 40 + the child's own 5.
    var ref = try KVCache.init(testing.allocator, 1);
    defer ref.deinit();
    try kvAppendPrefill(&ref, 300, 101, s);
    try kvAppendPrefill(&ref, 40, 3001, s);
    try kvAppendPrefill(&ref, 5, 8888, s);

    var set = try Branches.fork(testing.allocator, &donor, 300, 3, 64, s);
    defer set.deinit();
    try kvAppendPrefill(&set.caches[0], 40, 3001, s); // c+ wins the round at depth 340.

    try set.refork(1, &set.caches[0], 0, s);
    const e = set.caches[1].entries[0];
    try testing.expectEqual(@as(usize, 340), e.offset);
    // The child still rides the original spine — depth-1 radix node —
    // while the sibling's 40-row tail binds shared until the first write.
    try testing.expectEqual(@as(usize, 300), e.prefix_len);
    try testing.expectEqual(donor_k_ptr, @intFromPtr(mlx.mlx_array_data_bfloat16(e.prefix_keys).?));
    try testing.expect(e.shared_view);

    try kvAppendPrefill(&set.caches[1], 5, 8888, s);
    try expectViewEq(&set.caches[1], &ref, s);
    // The sibling keeps its own view through the refork.
    var ref_src = try KVCache.init(testing.allocator, 1);
    defer ref_src.deinit();
    try kvAppendPrefill(&ref_src, 300, 101, s);
    try kvAppendPrefill(&ref_src, 40, 3001, s);
    try expectViewEq(&set.caches[0], &ref_src, s);
}
