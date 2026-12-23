//! A request's directional ablation (`abi.Ablation`), resolved by the host from a profile the server loaded at launch.

const std = @import("std");
const glp = @import("../weights/glp.zig");

/// The most rows a layered profile may have.
pub const max_rows = 256;

pub const Request = struct {
    /// The profile's unit direction `[hidden]`, or with `rows` its write rows `[rows, hidden]` as given (a row's norm
    /// scales its layer); f32, owned by the server's profile set, which outlives every request.
    direction: []const f32,
    /// In (0, 1]: a strength of 0 never reaches the engine (the request runs as a standard one).
    strength: f32,
    /// The profile's content hash with the strength folded in (`abi.Ablation.key`).
    key: u64,
    /// Layered profile: row 0 the embedding, row `l + 1` layer `l`; 0 = one direction for every write.
    rows: u32 = 0,
    /// With `rows`: the unit read directions `[rows, hidden]`.
    read: []const f32 = &.{},
    /// The writes it ablates (`abi.ablation_site_*` bits); 0 = every write.
    sites: u8 = 0,

    /// The model width the profile was made for.
    pub fn hidden(self: Request) usize {
        return if (self.rows == 0) self.direction.len else self.direction.len / self.rows;
    }
};

/// The prefix-cache variant a request runs under: its ablation's key, else its adapter's id, salted by `+glp` and the
/// cache group; 0 = plain rows. `of` is the request as its holder has it (`SubmitParams`, `Conn`), so a slot and a
/// cache export key by the same fields.
pub fn cacheVariant(of: anytype) u64 {
    const ablation: ?Request = of.ablation;
    const own: u64 = if (ablation) |a| a.key else of.adapter_id;
    return own ^ (if (of.glp) glp.cache_variant else 0) ^ of.cache_group;
}

/// The bytes a slot under `ablation` holds beyond its prompt's bill, on each rank: its write and read tables (f32), once
/// where the model keeps the slot's ablation and once in each forward's table (`abi.Ablation`). Admission adds them.
pub fn billBytes(ablation: ?Request) u64 {
    const a = ablation orelse return 0;
    return 2 * (@as(u64, a.direction.len) + a.read.len) * @sizeOf(f32);
}

test "ablation cache variant: the ablation's key or the adapter's id, salted by +glp and the cache group" {
    const Holder = struct { ablation: ?Request = null, adapter_id: u64 = 0, glp: bool = false, cache_group: u64 = 0 };
    const ablated: Request = .{ .direction = &.{ 1, 0 }, .strength = 1, .key = 9 };
    try std.testing.expectEqual(@as(u64, 0), cacheVariant(Holder{}));
    for ([_]?Request{ null, ablated }, [_]u64{ 5, 9 }) |ablation, own| {
        var r: Holder = .{ .ablation = ablation, .adapter_id = 5 };
        try std.testing.expectEqual(own, cacheVariant(r));
        r.glp = true;
        try std.testing.expectEqual(own ^ glp.cache_variant, cacheVariant(r));
        r.cache_group = 77;
        try std.testing.expectEqual(own ^ glp.cache_variant ^ 77, cacheVariant(&r));
    }
}
