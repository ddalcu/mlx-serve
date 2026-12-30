//! Legal DeepSeek-V4.1 pipeline cuts and memory-weighted worker layer ranges.
const std = @import("std");

/// The highest set bit of `mask` at or below `l`, or -1.
fn latestBit(mask: u64, l: usize) i64 {
    var j: i64 = @intCast(l);
    while (j >= 0) : (j -= 1) if ((mask >> @intCast(j)) & 1 != 0) return j;
    return -1;
}

/// Whether a pair may cut the trunk before layer `x`: no compressed layer at or past it reads
/// compressed rows, index picks or candidate blocks made below it.
pub fn pairCutOk(c: anytype, x: usize) bool {
    const n = c.num_hidden_layers;
    if (x == 0 or x == n) return true;
    if (x > n) return false;
    const cand = c.dsv41_candidate_source;
    for (x..n) |l| {
        if (c.dsv4_compress_ratios[l] == 0) continue;
        if (latestBit(c.dsv41_kv_sources, l) < x or latestBit(c.dsv41_index_sources, l) < x) return false;
        if (cand >= 0 and x > cand and l > cand and (c.dsv41_index_sources >> @intCast(l)) & 1 != 0) return false;
    }
    return true;
}

pub fn engramIn(c: anytype, lo: usize, hi: usize) bool {
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers]) |l| if (l >= lo and l < hi) return true;
    return false;
}

/// The worker's layers: the longest valid run holding no Engram layer that stays within its
/// share of the two Macs' free memory (`mine`, `theirs`, any unit), else the shortest one.
pub fn pairRange(c: anytype, mine: u64, theirs: u64) ?[2]usize {
    const n = c.num_hidden_layers;
    const share = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(theirs)) / @as(f64, @floatFromInt(@max(mine + theirs, 1)));
    var best: ?[2]usize = null;
    for (0..n) |a| {
        if (!pairCutOk(c, a)) continue;
        for (a + 1..n + 1) |b| {
            if (!pairCutOk(c, b) or engramIn(c, a, b)) continue;
            const len: f64 = @floatFromInt(b - a);
            const cur = best orelse {
                best = .{ a, b };
                continue;
            };
            const cur_len: f64 = @floatFromInt(cur[1] - cur[0]);
            const fits = len <= share;
            const cur_fits = cur_len <= share;
            if ((fits and (!cur_fits or len > cur_len)) or (!fits and !cur_fits and len < cur_len)) best = .{ a, b };
        }
    }
    return best;
}

/// Choose two independent runs, minimizing the highest layers per free MiB. At equal
/// peaks prefer the more balanced split. Host-owned Engram layers can fall between runs.
pub fn twoWorkerRanges(c: anytype, free: [3]u64) ?[2][2]usize {
    for (free) |m| if (m == 0) return null;
    const n = c.num_hidden_layers;
    var cuts: [65]usize = undefined; // the KV and index source masks cover 64 layers
    if (n >= cuts.len) return null;
    var count: usize = 0;
    for (0..n + 1) |i| if (pairCutOk(c, i)) {
        cuts[count] = i;
        count += 1;
    };
    var best: ?[2][2]usize = null;
    var peak = std.math.inf(f64);
    var imbalance = std.math.inf(f64);
    for (cuts[0..count], 0..) |a, ai| {
        for (cuts[ai + 1 .. count], ai + 1..) |b, bi| {
            if (engramIn(c, a, b)) break;
            for (cuts[bi..count], bi..) |d, di| {
                for (cuts[di + 1 .. count]) |e| {
                    if (engramIn(c, d, e)) break;
                    const counts = [3]usize{ n - (b - a) - (e - d), b - a, e - d };
                    if (counts[0] == 0) continue;
                    var max_load: f64 = 0;
                    var squares: f64 = 0;
                    for (counts, free) |layers, mib_free| {
                        const load = @as(f64, @floatFromInt(layers)) / @as(f64, @floatFromInt(mib_free));
                        max_load = @max(max_load, load);
                        squares += load * load;
                    }
                    if (max_load < peak or (max_load == peak and squares < imbalance)) {
                        peak = max_load;
                        imbalance = squares;
                        best = .{ .{ a, b }, .{ d, e } };
                    }
                }
            }
        }
    }
    return best;
}

test "dsv41: two workers split the 1214 trunk only at independent cuts and leave Engram on the host" {
    var cfg: struct {
        num_hidden_layers: u32 = 40,
        dsv4_compress_ratios: [40]u8 = @splat(0),
        dsv41_engram_layers: [2]u8 = .{ 1, 14 },
        dsv41_n_engram_layers: usize = 2,
        dsv41_kv_sources: u64 = 0,
        dsv41_index_sources: u64 = 0,
        dsv41_candidate_source: i32 = 20,
    } = .{};
    for (2..40) |i| cfg.dsv4_compress_ratios[i] = if (i < 20) 2 else 1;
    cfg.dsv41_kv_sources = 1 << 2 | 1 << 8 | 1 << 14 | 1 << 20;
    cfg.dsv41_index_sources = cfg.dsv41_kv_sources | 1 << 24 | 1 << 28 | 1 << 32 | 1 << 36;
    try std.testing.expectEqual([2][2]usize{ .{ 2, 14 }, .{ 20, 40 } }, twoWorkerRanges(&cfg, .{ 128, 128, 128 }).?);
    try std.testing.expect(twoWorkerRanges(&cfg, .{ 128, 0, 128 }) == null);
}
