//! A load's price from its pack's headers: the bytes it keeps, the largest projection join it makes beside them
//! (exact), and its other transient (estimated). The engine's preflight and the conformance suite read the same terms.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const bill_alloc = @import("alloc.zig");
const bill_resident = @import("resident.zig");

/// A load's claim, bare: the bytes it keeps, exact from the tensor headers (the tensor visitor's bytes at MLX's
/// allocation size, the drafter, the MTP sidecar, the coarse head, the n-gram table), the largest join it makes beside
/// them, exact, and its other transient, estimated. Its one figure is what RAM eviction, the registry gate, the host
/// preflight and the reserve compare (C1, LJ06, LJ07): no margin on exact bytes, 5/4 on the transient (D20). A refusal
/// quotes this figure, the bar it set, never a peak beside a different comparison.
pub const LoadClaim = struct {
    exact: u64 = 0,
    /// The largest single join's buffers (`PackTransient.join`), held beside `exact` while it runs.
    join: u64 = 0,
    transient: u64 = 0,

    pub fn figure(c: LoadClaim) u64 {
        return c.exact +| @max(c.join, c.transient +| c.transient / 4);
    }

    /// The claim the reserve holds: the larger of the join phase, exact, and the transient phase, with its margin.
    pub fn reserved(c: LoadClaim) struct { exact: u64, transient: u64 } {
        if (c.join >= c.transient +| c.transient / 4) return .{ .exact = c.exact +| c.join, .transient = 0 };
        return .{ .exact = c.exact, .transient = c.transient };
    }
};

/// What the loader holds beside the weights it keeps, read off the pack's headers (`packTransient`).
pub const PackTransient = struct {
    /// The largest single join a plugin makes at load (q|k|v, gate|up, the GDN projections, GLM's KDA q|k|v with its
    /// gate and beta stages; `sdk/blocks/linear/fused_rows.zig`), exact: each joined leaf at MLX's allocation size. A
    /// join frees its sources as it ends, so one join's buffers are held beside the kept bytes at a time.
    join: u64 = 0,
    /// The largest single tensor: a dtype cast at first evaluation (f16 to bf16, the Hadamard tables) and the lane
    /// tiling's contiguous copy hold one tensor's second copy at a time.
    largest: u64 = 0,
};

/// A load's estimated transient beside the weights and its joins (bare; the reserve puts the margin on it), phase by
/// phase. Each tensor is read straight into its own MLX buffer (`mlx_load_safetensors`, a lazy `Load` per tensor, no
/// staging buffer), so an unconverted tensor costs nothing beyond its kept bytes. The phases run one after another, so
/// the transient is the largest of:
///   - one tensor's second copy: a cast or a lane tile (`largest`, plus the tile's packed scales, a sixteenth);
///   - the coarse head's build: `coarse` kept bytes are built from 32,768-row bf16 chunks of the trunk head
///     (`sdk/spec/mtp/mtp.zig` `requantizeRows`), one chunk alive at a time, and the final concatenation holds its
///     parts and its output together (one more `coarse`);
///   - a drafter's conversion: a DFlash sidecar quantized at load keeps its bf16 buffers in MLX's pool until the load
///     clears it, a Gemma drafter dequantizes once; both up to its file bytes (`drafter_disk`).
pub fn loadTransientBytes(pack: PackTransient, coarse: u64, hidden: u64, drafter_disk: u64) u64 {
    const tile = pack.largest +| pack.largest / 16;
    const head: u64 = if (coarse > 0) coarse +| 32_768 * hidden * 2 else 0;
    return @max(tile, @max(head, drafter_disk));
}

/// A kept tensor's place in a load-time join: its group (`attn`: q|k|v, the GDN projections, GLM's KDA gate and beta
/// stages; `mlp`: gate|up) and its leaf (0 weight, 1 scales, 2 biases). Routed and shared experts never join; q, k and
/// v join at any dtype (the KDA concat), every other projection only quantized.
pub const JoinRole = struct {
    class: enum { attn, mlp },
    leaf: u2,
    /// GLM's KDA `b_proj` joins only beside `g_a_proj` (`g_a`), as the 4-way KDA join; Ling's stays alone.
    beta: bool = false,
    g_a: bool = false,
};

pub fn joinRole(name: []const u8, dtype: []const u8) ?JoinRole {
    if (std.mem.indexOf(u8, name, "expert") != null or std.mem.indexOf(u8, name, "switch_mlp") != null) return null;
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    const leaf_name = name[dot + 1 ..];
    const head = name[0..dot];
    const proj = head[(if (std.mem.lastIndexOfScalar(u8, head, '.')) |d| d + 1 else 0)..];
    const leaf: u2 = if (std.mem.eql(u8, leaf_name, "weight")) 0 else if (std.mem.eql(u8, leaf_name, "scales") or std.mem.eql(u8, leaf_name, "weight_scale_inv")) 1 else if (std.mem.eql(u8, leaf_name, "biases")) 2 else return null;
    const any_dtype = [_][]const u8{ "q_proj", "k_proj", "v_proj" };
    const attn = [_][]const u8{ "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "in_proj_ba", "in_proj_qkvz", "g_a_proj", "f_a_proj", "b_proj" };
    const mlp = [_][]const u8{ "gate_proj", "up_proj" };
    const is = struct {
        fn in(x: []const u8, set: []const []const u8) bool {
            for (set) |e| if (std.mem.eql(u8, x, e)) return true;
            return false;
        }
    }.in;
    // Only a quantized triple joins outside q, k and v: the packed weight is integer, its scales and biases come with it.
    const quantized = leaf != 0 or std.mem.startsWith(u8, dtype, "U");
    if (is(proj, &any_dtype)) return .{ .class = .attn, .leaf = leaf };
    if (!quantized) return null;
    if (is(proj, &attn)) return .{ .class = .attn, .leaf = leaf, .beta = std.mem.eql(u8, proj, "b_proj"), .g_a = std.mem.eql(u8, proj, "g_a_proj") };
    if (is(proj, &mlp)) return .{ .class = .mlp, .leaf = leaf };
    return null;
}

/// The join group a tensor of `role` belongs to: its layer (the name through `layers.<n>`, else its module) and class.
fn joinGroupKey(buf: []u8, name: []const u8, role: JoinRole) ?[]const u8 {
    var end: usize = name.len;
    if (std.mem.indexOf(u8, name, "layers.")) |at| {
        const num = at + "layers.".len;
        end = std.mem.indexOfScalarPos(u8, name, num, '.') orelse name.len;
    } else {
        const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
        end = std.mem.lastIndexOfScalar(u8, name[0..dot], '.') orelse return null;
    }
    return std.fmt.bufPrint(buf, "{s}|{s}", .{ name[0..end], @tagName(role.class) }) catch null;
}

/// The largest join of a set of tensors fed one at a time (`add`): per group, each leaf's joined bytes at MLX's
/// allocation size.
pub const Joins = struct {
    const Group = struct { main: [3]u64 = @splat(0), beta: [3]u64 = @splat(0), g_a: bool = false };
    groups: std.StringHashMapUnmanaged(Group) = .empty,
    gpa: std.mem.Allocator,

    pub fn add(j: *Joins, name: []const u8, dtype: []const u8, bytes: u64) !void {
        const role = joinRole(name, dtype) orelse return;
        var kb: [320]u8 = undefined;
        const key = joinGroupKey(&kb, name, role) orelse return;
        const gop = try j.groups.getOrPut(j.gpa, key);
        if (!gop.found_existing) {
            gop.key_ptr.* = j.gpa.dupe(u8, key) catch |e| {
                j.groups.removeByPtr(gop.key_ptr);
                return e;
            };
            gop.value_ptr.* = .{};
        }
        const g = gop.value_ptr;
        if (role.beta) g.beta[role.leaf] +|= bytes else g.main[role.leaf] +|= bytes;
        if (role.g_a) g.g_a = true;
    }

    pub fn largest(j: *const Joins) u64 {
                var out: u64 = 0;
        var it = j.groups.valueIterator();
        while (it.next()) |g| {
            var sum: u64 = 0;
            for (g.main, g.beta) |m, b| {
                const leaf = m +| (if (g.g_a) b else 0);
                if (leaf > 0) sum +|= bill_alloc.mlxAllocBytes(leaf);
            }
            out = @max(out, sum);
        }
        return out;
    }

    pub fn deinit(j: *Joins) void {
        var it = j.groups.keyIterator();
        while (it.next()) |k| j.gpa.free(k.*);
        j.groups.deinit(j.gpa);
    }
};

/// The pack's terms over the tensors `keep` names, each at its stored bytes. Zeros when the headers cannot be read.
pub fn packTransient(io: std.Io, gpa: std.mem.Allocator, model_dir: []const u8, keep: bill_resident.Keep) PackTransient {
    var pack = bill_resident.readPackHeaders(io, gpa, model_dir, &.{}, null) catch return .{};
    defer pack.deinit();
    const Walk = struct {
        largest: u64 = 0,
        joins: Joins,
        failed: bool = false,
        fn each(user: ?*anyopaque, t: *const abi.StoredTensor) callconv(.c) bool {
            const w: *@This() = @ptrCast(@alignCast(user.?));
            w.largest = @max(w.largest, t.bytes);
            w.joins.add(t.name.slice(), t.dtype.slice(), t.bytes) catch {
                w.failed = true;
                return false;
            };
            return true;
        }
    };
    var walk: Walk = .{ .joins = .{ .gpa = gpa } };
    defer walk.joins.deinit();
    bill_resident.forEachTensor(gpa, &pack, keep, &walk, &Walk.each) catch return .{};
    if (walk.failed) return .{};
    return .{ .join = walk.joins.largest(), .largest = walk.largest };
}

// ── tests ──

test "load transient: the largest of one tensor's second copy, the coarse head's build and a drafter's conversion" {
    const MB: u64 = 1024 * 1024;
    // A MoE pack: one 1.6 GB expert stack's tile copy, then the coarse head's build (its bytes plus one bf16 chunk).
    try std.testing.expectEqual(1700 * MB, loadTransientBytes(.{ .join = 300 * MB, .largest = 1600 * MB }, 0, 4096, 0));
    try std.testing.expectEqual(2400 * MB + 32_768 * 4096 * 2, loadTransientBytes(.{ .join = 300 * MB, .largest = 1600 * MB }, 2400 * MB, 4096, 0));
    // A drafter quantized at load: its file bytes stay in MLX's pool until the load clears it.
    try std.testing.expectEqual(3000 * MB, loadTransientBytes(.{ .join = 300 * MB, .largest = 100 * MB }, 0, 4096, 3000 * MB));
}

test "load claim: the largest join is exact beside the kept bytes; the reserve holds the larger phase" {
    const MB: u64 = 1024 * 1024;
    const c: LoadClaim = .{ .exact = 4000 * MB, .join = 900 * MB, .transient = 400 * MB };
    try std.testing.expectEqual(4900 * MB, c.figure());
    try std.testing.expectEqual(4900 * MB, c.reserved().exact);
    try std.testing.expectEqual(@as(u64, 0), c.reserved().transient);
    const t: LoadClaim = .{ .exact = 4000 * MB, .join = 400 * MB, .transient = 400 * MB };
    try std.testing.expectEqual(4500 * MB, t.figure());
    try std.testing.expectEqual(4000 * MB, t.reserved().exact);
    try std.testing.expectEqual(400 * MB, t.reserved().transient);
}

test "joinRole: whole name components; q, k and v at any dtype, the rest quantized; experts never" {
    const r = joinRole("model.layers.3.self_attn.q_proj.weight", "U32").?;
    try std.testing.expect(r.class == .attn and r.leaf == 0);
    try std.testing.expect(joinRole("model.layers.3.self_attn.k_proj.scales", "BF16").?.leaf == 1);
    try std.testing.expect(joinRole("model.layers.3.self_attn.v_proj.weight", "BF16") != null);
    try std.testing.expect(joinRole("model.layers.3.mlp.gate_proj.weight", "BF16") == null);
    try std.testing.expect(joinRole("model.layers.3.mlp.up_proj.biases", "BF16").?.class == .mlp);
    try std.testing.expect(joinRole("model.layers.3.mlp.experts.gate_proj.weight", "U32") == null);
    try std.testing.expect(joinRole("model.layers.3.mlp.shared_experts.up_proj.weight", "U32") == null);
    try std.testing.expect(joinRole("model.layers.3.self_attn.o_proj.weight", "U32") == null);
    // A suffix of another component is not the component: `kv_b_proj`, `q_b_proj`, `g_b_proj` never join.
    try std.testing.expect(joinRole("model.layers.3.self_attn.kv_b_proj.weight", "U32") == null);
    try std.testing.expect(joinRole("model.layers.3.self_attn.q_b_proj.weight", "U32") == null);
    try std.testing.expect(joinRole("model.layers.3.self_attn.g_b_proj.weight", "U32") == null);
    try std.testing.expect(joinRole("model.layers.3.self_attn.b_proj.weight", "U32").?.beta);
    try std.testing.expect(joinRole("model.layers.3.self_attn.g_a_proj.weight", "U32").?.g_a);
    try std.testing.expect(joinRole("model.layers.3.self_attn.f_a_proj.scales", "BF16") != null);
}

test "Joins: the largest single join at MLX's allocation size per joined leaf; b_proj only beside g_a_proj" {
    var j: Joins = .{ .gpa = std.testing.allocator };
    defer j.deinit();
    // One layer, K = 4096, 4-bit affine group 64: q 1024 rows, k and v 256, gate and up 3072 (2304 B a row).
    const Part = struct { proj: []const u8, rows: u64 };
    for ([_]Part{ .{ .proj = "self_attn.q_proj", .rows = 1024 }, .{ .proj = "self_attn.k_proj", .rows = 256 }, .{ .proj = "self_attn.v_proj", .rows = 256 }, .{ .proj = "mlp.gate_proj", .rows = 3072 }, .{ .proj = "mlp.up_proj", .rows = 3072 } }) |p| {
        var nb: [96]u8 = undefined;
        try j.add(try std.fmt.bufPrint(&nb, "model.layers.0.{s}.weight", .{p.proj}), "U32", p.rows * 2048);
        try j.add(try std.fmt.bufPrint(&nb, "model.layers.0.{s}.scales", .{p.proj}), "BF16", p.rows * 128);
        try j.add(try std.fmt.bufPrint(&nb, "model.layers.0.{s}.biases", .{p.proj}), "BF16", p.rows * 128);
    }
    try std.testing.expectEqual(@as(u64, 14_155_776), j.largest());
    // Ling's KDA: q|k|v joins, its b_proj does not; GLM's joins b_proj beside g_a_proj and f_a_proj.
    var l: Joins = .{ .gpa = std.testing.allocator };
    defer l.deinit();
    for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }) |x| {
        var nb: [96]u8 = undefined;
        try l.add(try std.fmt.bufPrint(&nb, "model.layers.1.attention.{s}.weight", .{x}), "U32", 32 * 1024);
    }
    try l.add("model.layers.1.attention.b_proj.weight", "U32", 32 * 1024);
    try std.testing.expectEqual(@as(u64, 96 * 1024), l.largest());
    try l.add("model.layers.1.attention.g_a_proj.weight", "U32", 16 * 1024);
    try l.add("model.layers.1.attention.forget_gate.f_a_proj.weight", "U32", 16 * 1024);
    try std.testing.expectEqual(@as(u64, 160 * 1024), l.largest());
}
