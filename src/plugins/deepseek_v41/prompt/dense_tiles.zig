//! Threadgroup schedules for the prompt's regular NAX GEMMs.
const std = @import("std");

pub const Op = enum { wo_a, q_kv, wq_b, wo_b, shared_gu, shared_down, logits };
pub const Plan = std.EnumArray(Op, ?Variant);
pub const off = Plan.initFill(null);
pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };

fn schedule(bm: u16, bn: u16, bk: u16, swz: u8) Tile {
    return .{ .bm = bm, .bn = bn, .bk = bk, .wm = @intCast(bm / 32), .wn = @intCast(bn / 32), .swz = swz };
}

pub const Variant = enum {
    woa4,
    qkv2,
    qkv3,
    wqb2,
    wqb3,
    wob2,
    wob5,
    shg1,
    shg2,
    shd1,
    shd2,
    route32,
    route64,

    pub fn op(v: Variant) Op {
        return switch (v) {
            .woa4 => .wo_a,
            .qkv2, .qkv3 => .q_kv,
            .wqb2, .wqb3 => .wq_b,
            .wob2, .wob5 => .wo_b,
            .shg1, .shg2 => .shared_gu,
            .shd1, .shd2 => .shared_down,
            .route32, .route64 => .logits,
        };
    }

    pub fn tile(v: Variant) ?Tile {
        return switch (v) {
            .woa4, .wob5 => null, // MLX batches independent output bands.
            .qkv2, .shg1 => schedule(128, 64, 512, 2),
            .qkv3, .shg2 => schedule(64, 256, 512, 0),
            .wqb2 => schedule(64, 128, 256, 0),
            .wqb3 => schedule(64, 256, 256, 1),
            .wob2 => schedule(64, 128, 512, 0),
            .shd1 => schedule(64, 128, 128, 0),
            .shd2 => schedule(64, 256, 128, 1),
            .route32 => schedule(32, 64, 512, 0),
            .route64 => schedule(64, 64, 256, 1),
        };
    }

    // BF16 projections at the pair's widths. Leave short, thin and split-K dispatches to MLX.
    pub fn serves(v: Variant, m: usize, n: usize, k: usize) bool {
        if (m < 1024 or !mlxRegular(@intCast(m), @intCast(n), @intCast(k))) return false;
        return switch (v) {
            .qkv2, .qkv3 => n == 1792 and k == 5120,
            .wqb2, .wqb3 => n == 16384 and k == 1280,
            .wob2, .wob5 => m == 1024 and n == 5120 and k == 4096,
            .shg1, .shg2 => n == 2304 and k == 5120,
            .shd1, .shd2 => n == 5120 and k == 1152,
            else => false,
        };
    }
};

/// MLX's regular NAX kernel vs its large-K split, for a single matrix.
pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}

pub fn parse(value: []const u8) Plan {
    var plans = off;
    var fields = std.mem.splitScalar(u8, value, ',');
    while (fields.next()) |field| {
        const v = std.meta.stringToEnum(Variant, std.mem.trim(u8, field, " \t")) orelse return off;
        plans.set(v.op(), v);
    }
    return plans;
}

test "dsv41 dense comma list selects one plan per projection" {
    const plans = parse("woa4,qkv2,wob2,shg1, route32,qkv3");
    try std.testing.expectEqual(Variant.woa4, plans.get(.wo_a).?);
    try std.testing.expectEqual(Variant.qkv3, plans.get(.q_kv).?);
    try std.testing.expectEqual(Variant.wob2, plans.get(.wo_b).?);
    try std.testing.expectEqual(Variant.shg1, plans.get(.shared_gu).?);
    try std.testing.expectEqual(Variant.route32, plans.get(.logits).?);
    try std.testing.expect(plans.get(.shared_down) == null);
    try std.testing.expectEqualDeep(off, parse("off"));
    try std.testing.expectEqualDeep(off, parse("qkv2,typo"));
}

test "dsv41 dense tile plans preserve each SIMD tile and admit only regular release GEMMs" {
    for (std.enums.values(Variant)) |variant| if (variant.tile()) |t| {
        try std.testing.expectEqual(@as(u16, 32), t.bm / t.wm);
        try std.testing.expectEqual(@as(u16, 32), t.bn / t.wn);
        try std.testing.expect(t.bk != 0 and t.bk % 32 == 0);
        try std.testing.expect(@as(u32, t.wm) * t.wn <= 32);
    };
    try std.testing.expect(Variant.qkv2.serves(4096, 1792, 5120));
    try std.testing.expect(!Variant.qkv2.serves(128, 1792, 5120));
    try std.testing.expect(!Variant.shg1.serves(8192, 1152, 5120));
    try std.testing.expect(Variant.shg1.serves(8192, 2304, 5120));
    try std.testing.expect(Variant.shd1.serves(8192, 5120, 1152));
    try std.testing.expect(Variant.wob5.serves(1024, 5120, 4096));
    try std.testing.expect(!Variant.wob5.serves(1025, 5120, 4096));
}
