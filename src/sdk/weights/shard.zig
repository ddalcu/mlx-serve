//! Which tensors one cluster rank loads: a pipeline rank's layer span, a tensor-parallel rank's expert slice.

const std = @import("std");

pub const dsv41_text_prefix = "language_model.";

/// oMLX nests V4.1's text model, including its `mtp.` stages, under this prefix.
pub fn dsv41Name(key: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, key, dsv41_text_prefix)) key[dsv41_text_prefix.len..] else key;
}

pub const TensorCut = struct {
    pub const part_key = "mlx_serve.tensor_part";
    pub const cut_key = "mlx_serve.tensor_cut";
    pub const whole_key = "mlx_serve.tensor_whole";

    part: ?Shard = null,
    names: std.StringHashMapUnmanaged(void) = .empty,

    /// Names borrow the metadata. The reader checks them against the file before any filtering or renaming.
    pub fn parse(a: std.mem.Allocator, part: ?[]const u8, cut: ?[]const u8) !TensorCut {
        if (part == null and cut == null) return .{};
        const text = part orelse return error.InvalidTensorCut;
        const slash = std.mem.indexOfScalar(u8, text, '/') orelse return error.InvalidTensorCut;
        const rank = try decimal(u32, text[0..slash]);
        const size = try decimal(u32, text[slash + 1 ..]);
        if (size < 2 or rank >= size) return error.InvalidTensorCut;
        var result: TensorCut = .{ .part = .{ .rank = rank, .size = size } };
        errdefer result.names.deinit(a);
        var it = std.mem.splitScalar(u8, cut orelse return error.InvalidTensorCut, ',');
        while (it.next()) |name| {
            if (name.len == 0 or (try result.names.getOrPut(a, name)).found_existing) return error.InvalidTensorCut;
        }
        return result;
    }

    pub fn decimal(comptime T: type, text: []const u8) !T {
        for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidTensorCut;
        return std.fmt.parseUnsigned(T, text, 10) catch error.InvalidTensorCut;
    }
};

/// The trunk layers one pipeline rank holds: `[start, end)` of `total`. The rank
/// loads them renumbered from 0, so its config, caches and bills are those of a
/// short model; the hidden stream crosses ranks at `end`.
pub const LayerSpan = struct {
    start: u32,
    end: u32,
    total: u32,

    pub fn len(self: LayerSpan) u32 {
        return self.end - self.start;
    }

    /// Rank 0 embeds the tokens, projects the logits and runs the MTP head and vision
    /// tower; a later rank holds only its trunk layers.
    pub fn first(self: LayerSpan) bool {
        return self.start == 0;
    }

    /// The name tensor `key` loads under on this rank, or null when it belongs to
    /// another: `key` itself, or the renumbered trunk name written into `buf`.
    pub fn remap(self: LayerSpan, key: []const u8, buf: []u8) ?[]const u8 {
        if (headOnly(key)) return if (self.first()) key else null;
        const at = trunkLayerAt(key) orelse return key;
        const n = std.fmt.parseInt(u32, key[at.lo..at.hi], 10) catch return key;
        if (n < self.start or n >= self.end) return null;
        if (self.start == 0) return key;
        return std.fmt.bufPrint(buf, "{s}{d}{s}", .{ key[0..at.lo], n - self.start, key[at.hi..] }) catch null;
    }
};

/// Tensor-parallel rank: its slice of every MoE expert's intermediate width (gate/up
/// rows, down columns), the routed experts and the shared one alike; V4.1's attention heads too.
pub const Shard = struct {
    rank: u32,
    size: u32,
    /// DeepSeek-V4.1's DSpark stages (`mtp.`) split as the trunk's layers do, on every rank (`axisOf`).
    stages: bool = false,

    /// Which axis of `key` a rank cuts (null: every rank holds it whole): an expert's gate/up (V4.1: w1/w3) rows and
    /// down (w2) columns; V4.1's attention by heads: `wq_b` and `wo_a` rows (whole output groups), `wo_b` columns, the
    /// per-head `attn_sink`.
    pub fn axis(key: []const u8) ?Axis {
        if (headOnly(key)) return null;
        return cut(key);
    }

    /// `axis`, with the DSpark stages' tensors cut by the trunk's rules when `stages`.
    pub fn axisOf(self: Shard, key: []const u8) ?Axis {
        if (self.stages and stage(key)) return cut(key);
        return axis(key);
    }

    /// A tensor of DeepSeek-V4.1's DSpark stages.
    pub fn stage(key: []const u8) bool {
        return std.mem.startsWith(u8, key, "mtp.");
    }

    fn cut(key: []const u8) ?Axis {
        if (std.mem.endsWith(u8, key, ".attn.attn_sink")) return .vec;
        const tail = for ([_][]const u8{ ".weight", ".scales", ".biases" }) |sfx| {
            if (std.mem.endsWith(u8, key, sfx)) break key[0 .. key.len - sfx.len];
        } else return null;
        if (std.mem.endsWith(u8, tail, ".attn.wq_b") or std.mem.endsWith(u8, tail, ".attn.wo_a")) return .rows;
        if (std.mem.endsWith(u8, tail, ".attn.wo_b")) return .cols;
        const holds = for ([_][]const u8{ ".switch_mlp.", ".shared_expert.", ".ffn.experts.", ".ffn.shared_experts." }) |part| {
            if (std.mem.indexOf(u8, key, part) != null) break true;
        } else false;
        if (!holds) return null;
        for ([_][]const u8{ ".gate_proj", ".up_proj", ".w1", ".w3" }) |sfx| if (std.mem.endsWith(u8, tail, sfx)) return .rows;
        for ([_][]const u8{ ".down_proj", ".w2" }) |sfx| if (std.mem.endsWith(u8, tail, sfx)) return .cols;
        return null;
    }

    pub const Axis = enum {
        rows,
        cols,
        vec,

        /// This axis's index in a tensor of `rank` dims.
        pub fn of(a: Axis, rank: usize) usize {
            return switch (a) {
                .rows => rank - 2,
                .cols => rank - 1,
                .vec => 0,
            };
        }
    };

    /// Copies this rank's part of axis `mid` of a row-major `[outer, mid, inner]` buffer.
    pub fn slice(self: Shard, out: []u8, buf: []const u8, outer: usize, mid: usize, inner: usize) void {
        const part = mid / self.size;
        for (0..outer) |o| {
            const src = (o * mid + self.rank * part) * inner;
            @memcpy(out[o * part * inner ..][0 .. part * inner], buf[src..][0 .. part * inner]);
        }
    }
};

/// Tensors only rank 0 reads: the MTP head and the vision/audio towers.
pub fn headOnly(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "mtp.") or std.mem.indexOf(u8, key, ".mtp.") != null or
        std.mem.indexOf(u8, key, "visual") != null or std.mem.indexOf(u8, key, "vision") != null or
        std.mem.indexOf(u8, key, "audio") != null;
}

/// The digits of the first `layers.<N>.` in `key`.
fn trunkLayerAt(key: []const u8) ?struct { lo: usize, hi: usize } {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, key, from, "layers.")) |i| {
        from = i + 1;
        if (i > 0 and key[i - 1] != '.') continue;
        const lo = i + "layers.".len;
        var hi = lo;
        while (hi < key.len and std.ascii.isDigit(key[hi])) hi += 1;
        if (hi > lo and hi < key.len and key[hi] == '.') return .{ .lo = lo, .hi = hi };
    }
    return null;
}

test "Shard: with the stages split, DeepSeek-V4.1's DSpark stages cut as its trunk layers, their heads and routers whole" {
    const sh: Shard = .{ .rank = 1, .size = 4, .stages = true };
    try std.testing.expect(sh.axisOf("mtp.0.ffn.experts.w1.weight").? == .rows);
    try std.testing.expect(sh.axisOf("mtp.2.ffn.experts.7.w2.scales").? == .cols);
    try std.testing.expect(sh.axisOf("mtp.1.ffn.shared_experts.w3.weight").? == .rows);
    try std.testing.expect(sh.axisOf("mtp.0.attn.wq_b.weight").? == .rows);
    try std.testing.expect(sh.axisOf("mtp.0.attn.wo_a.weight").? == .rows);
    try std.testing.expect(sh.axisOf("mtp.0.attn.wo_b.weight").? == .cols);
    try std.testing.expect(sh.axisOf("mtp.0.attn.attn_sink").? == .vec);
    for ([_][]const u8{ "mtp.0.attn.wkv.weight", "mtp.0.attn.wq_a.weight", "mtp.0.ffn.gate.weight", "mtp.0.main_proj.weight", "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight", "vision.blocks.0.attn.wo_b.weight" }) |k| try std.testing.expect(sh.axisOf(k) == null);
    const off: Shard = .{ .rank = 1, .size = 4 };
    try std.testing.expect(off.axisOf("mtp.0.ffn.experts.w1.weight") == null);
    try std.testing.expect(off.axisOf("layers.3.ffn.experts.w1.weight").? == .rows);
}

test "tensor cut metadata requires both keys, a valid decimal rank/size and distinct stored names" {
    const t = std.testing;
    const a = t.allocator;
    try t.expect((try TensorCut.parse(a, null, null)).part == null);
    try t.expectError(error.InvalidTensorCut, TensorCut.parse(a, null, "w"));
    try t.expectError(error.InvalidTensorCut, TensorCut.parse(a, "1/2", null));
    for ([_][]const u8{ "", "0", "1/", "/2", "1/2/3", "0/1", "0/0", "2/2", "+0/2", "0/2_0", "-1/4", "0/4294967296" }) |bad| {
        try t.expectError(error.InvalidTensorCut, TensorCut.parse(a, bad, "w"));
    }
    for ([_][]const u8{ "", "a,", ",a", "a,,b", "a,a" }) |bad| {
        try t.expectError(error.InvalidTensorCut, TensorCut.parse(a, "0/2", bad));
    }
    var cut = try TensorCut.parse(a, "1/2", "language_model.mtp.0.attn.attn_sink,b");
    defer cut.names.deinit(a);
    try t.expectEqual(Shard{ .rank = 1, .size = 2 }, cut.part.?);
    try t.expect(cut.names.contains("language_model.mtp.0.attn.attn_sink") and cut.names.contains("b"));
}

test "tensor cuts use DeepSeek-V4.1 release names to identify prefixed stages" {
    const sh: Shard = .{ .rank = 0, .size = 2, .stages = true };
    const name = "mtp.0.attn.attn_sink";
    try std.testing.expectEqualStrings(name, dsv41Name(name));
    try std.testing.expectEqual(Shard.Axis.vec, sh.axisOf(dsv41Name("language_model." ++ name)).?);
}
