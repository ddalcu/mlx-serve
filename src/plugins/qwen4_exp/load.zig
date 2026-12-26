//! Loads one hyper-connection block (`loadHcWeights`, its 1/hc fold into the down and inject projections) and the
//! PLE layer's weights (`loadPleWeights`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const Weights = @import("../../sdk/config/model.zig").Weights;
const getLayerWeight = @import("../../engines/mlx/load/weights.zig").getLayerWeight;
const groupedNormView = @import("../../engines/mlx/load/weights.zig").groupedNormView;
const scaleTriple = @import("../../engines/mlx/load/weights.zig").scaleTriple;
const transposeBf16Weight = @import("../../engines/mlx/load/weights.zig").transposeBf16Weight;
const weightTriple = @import("../../engines/mlx/load/weights.zig").weightTriple;
const HcWeights = @import("weights.zig").HcWeights;
const PleWeights = @import("weights.zig").PleWeights;

pub fn loadHcWeights(weights: *const Weights, base: []const u8, with_inject: bool, hc: u32, hidden: u32, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !HcWeights {
    var nb: [160]u8 = undefined;
    const down = try weightTriple(weights, std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch unreachable, null, owned_bf16, allocator, s);
    const up = try weightTriple(weights, std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch unreachable, null, owned_bf16, allocator, s);
    var out: HcWeights = .{
        .norm_w = try groupedNormView(weights, std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}) catch unreachable, hc, hidden, owned_bf16, allocator, s),
        .down_w = down.w,
        .down_s = down.sc,
        .down_b = down.bi,
        .up_w = up.w,
        .up_s = up.sc,
        .up_b = up.bi,
    };
    // The reference divides the down and inject projections by hc_count;
    // fold that into the (de)quantization affine or the dense weight.
    const inv_hc = mlx.mlx_array_new_float(1.0 / @as(f32, @floatFromInt(hc)));
    defer _ = mlx.mlx_array_free(inv_hc);
    if (out.down_s.ctx == null and out.up_s.ctx == null) {
        const rows = struct {
            fn view(a: mlx.mlx_array, o: *std.ArrayList(mlx.mlx_array), al: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                var v = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_view(&v, a, .uint32, st));
                try mlx.check(mlx.mlx_array_eval(v));
                try o.append(al, v);
                return v;
            }
        };
        const down_src = weights.get(std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down.weight", .{base}) catch unreachable).?;
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_astype(&k, inv_hc, mlx.mlx_array_dtype(down_src), s));
        var scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&scaled, down_src, k, s));
        try mlx.check(mlx.mlx_array_eval(scaled));
        try owned_bf16.append(allocator, scaled);
        out.down_w = try transposeBf16Weight(scaled, s);
        try owned_bf16.append(allocator, out.down_w);
        const up_src = weights.get(std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up.weight", .{base}) catch unreachable).?;
        if (mlx.mlx_array_dtype(down_src) == .bfloat16 and mlx.mlx_array_dtype(up_src) == .bfloat16) {
            out.down_rows = try rows.view(scaled, owned_bf16, allocator, s);
            out.up_rows = try rows.view(up_src, owned_bf16, allocator, s);
        }
    } else try scaleTriple(&out.down_w, &out.down_s, &out.down_b, inv_hc, owned_bf16, allocator, s);
    if (with_inject) {
        const inj = try weightTriple(weights, std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base}) catch unreachable, hc * hidden, owned_bf16, allocator, s);
        out.inject_w = inj.w;
        out.inject_s = inj.sc;
        out.inject_b = inj.bi;
        try scaleTriple(&out.inject_w, &out.inject_s, &out.inject_b, inv_hc, owned_bf16, allocator, s);
        if (out.inject_s.ctx == null) {
            var flat = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&flat, out.inject_w, false, s));
            try mlx.check(mlx.mlx_array_eval(flat));
            try owned_bf16.append(allocator, flat);
            out.inject_flat = flat;
        }
    }
    return out;
}

pub fn loadPleWeights(weights: *const Weights, name_buf: *[256]u8, prefix: []const u8, li: u32, hc: u32, hidden: u32, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !PleWeights {
    var nb: [160]u8 = undefined;
    const key = try weightTriple(weights, std.fmt.bufPrint(&nb, "{s}.layers.{d}.ple.key_proj", .{ prefix, li }) catch unreachable, null, owned_bf16, allocator, s);
    const value = try weightTriple(weights, std.fmt.bufPrint(&nb, "{s}.layers.{d}.ple.value_proj", .{ prefix, li }) catch unreachable, null, owned_bf16, allocator, s);
    return .{
        .key_w = key.w,
        .key_s = key.sc,
        .key_b = key.bi,
        .value_w = value.w,
        .value_s = value.sc,
        .value_b = value.bi,
        .norm_key = try groupedNormView(weights, std.fmt.bufPrint(&nb, "{s}.layers.{d}.ple.norm_key.weight", .{ prefix, li }) catch unreachable, hc, hidden, owned_bf16, allocator, s),
        .norm_query = try groupedNormView(weights, std.fmt.bufPrint(&nb, "{s}.layers.{d}.ple.norm_query.weight", .{ prefix, li }) catch unreachable, hc, hidden, owned_bf16, allocator, s),
        .norm_conv = try groupedNormView(weights, std.fmt.bufPrint(&nb, "{s}.layers.{d}.ple.norm_conv.weight", .{ prefix, li }) catch unreachable, hc, hidden, owned_bf16, allocator, s),
        .conv_w = try getLayerWeight(weights, name_buf, prefix, li, "ple.conv1d.weight"),
    };
}

/// mlx-lm stacks each block's inject rows under its mix-down rows (`input_mix_weight_down` [lowrank + hc, in]);
/// split them back into the release's two projections. Rows are independent, so a quantized triple splits exactly.
pub fn splitMergedInject(weights: *Weights, lowrank: u32, hc: u32, s: mlx.mlx_stream) !void {
    const down_leaf = ".input_mix_weight_down.weight";
    var bases: std.ArrayList([]const u8) = .empty;
    defer {
        for (bases.items) |b| weights.allocator.free(b);
        bases.deinit(weights.allocator);
    }
    var it = weights.map.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (!std.mem.endsWith(u8, key, down_leaf)) continue;
        const shape = mlx.getShape(e.value_ptr.*);
        if (shape.len != 2 or shape[0] != lowrank + hc) continue;
        try bases.append(weights.allocator, try weights.allocator.dupe(u8, key[0 .. key.len - down_leaf.len]));
    }
    for (bases.items) |base| {
        var nb: [256]u8 = undefined;
        if (weights.get(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight.weight", .{base})) != null) return error.Qwen4InjectTwice;
        for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
            const merged = weights.get(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down.{s}", .{ base, part })) orelse continue;
            const shape = mlx.getShape(merged);
            if (shape.len != 2 or shape[0] != lowrank + hc) return error.Qwen4InjectRows;
            var halves: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
            errdefer for (halves) |h| {
                _ = mlx.mlx_array_free(h);
            };
            for (&halves, [_]c_int{ 0, @intCast(lowrank) }, [_]c_int{ @intCast(lowrank), @intCast(lowrank + hc) }) |*h, lo, hi| {
                var view = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(view);
                try mlx.check(mlx.mlx_slice(&view, merged, &[_]c_int{ lo, 0 }, 2, &[_]c_int{ hi, shape[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_contiguous(h, view, false, s));
                try mlx.check(mlx.mlx_array_eval(h.*));
            }
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight.{s}", .{ base, part }), halves[1]);
            halves[1] = mlx.mlx_array_new();
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down.{s}", .{ base, part }), halves[0]);
            halves[0] = mlx.mlx_array_new();
        }
    }
}

/// Qwen's release (transformers 5) packs each MoE layer's experts as `mlp.experts.gate_up_proj` [E, 2I, H], gate rows
/// first, and `mlp.experts.down_proj` [E, H, I]: the `switch_mlp` projections the trunk binds, renamed and split.
pub fn splitPackedExperts(weights: *Weights, s: mlx.mlx_stream) !void {
    const gu_leaf = ".experts.gate_up_proj";
    var bases: std.ArrayList([]const u8) = .empty;
    defer {
        for (bases.items) |b| weights.allocator.free(b);
        bases.deinit(weights.allocator);
    }
    var it = weights.map.keyIterator();
    while (it.next()) |k| if (std.mem.endsWith(u8, k.*, gu_leaf)) try bases.append(weights.allocator, try weights.allocator.dupe(u8, k.*[0 .. k.len - gu_leaf.len]));
    for (bases.items) |base| {
        var nb: [256]u8 = undefined;
        const gu = weights.get(try std.fmt.bufPrint(&nb, "{s}.experts.gate_up_proj", .{base})).?;
        const shape = mlx.getShape(gu);
        if (shape.len != 3 or @mod(shape[1], 2) != 0) return error.Qwen4ExpertBankShape;
        const half = @divExact(shape[1], 2);
        for ([_][]const u8{ "gate_proj", "up_proj" }, [_]c_int{ 0, half }) |name, lo| {
            var view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, gu, &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ shape[0], lo + half, shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var part = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_contiguous(&part, view, false, s));
            try mlx.check(mlx.mlx_array_eval(part));
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.switch_mlp.{s}.weight", .{ base, name }), part);
        }
        weights.remove(try std.fmt.bufPrint(&nb, "{s}.experts.gate_up_proj", .{base}));
        const down_key = try std.fmt.bufPrint(&nb, "{s}.experts.down_proj", .{base});
        const kv = weights.map.fetchRemove(down_key) orelse return error.Qwen4ExpertBankShape;
        weights.allocator.free(kv.key);
        errdefer _ = mlx.mlx_array_free(kv.value);
        try weights.put(try std.fmt.bufPrint(&nb, "{s}.switch_mlp.down_proj.weight", .{base}), kv.value);
    }
}

/// An oQh pack's `tq_words` and `tq_rscale` under the leaves the layer binder reads (`gate_up_proj` as both its
/// projections); the quant table (`sdk/quant/oqh`) finds the pack's own tensors by the same names. A tensor by which the
/// binders would take the matrix for MLX's, or for none, is refused here.
pub fn nameOqh(weights: *Weights) !void {
    const leaf = ".tq_words";
    var bases: std.ArrayList([]const u8) = .empty;
    defer {
        for (bases.items) |b| weights.allocator.free(b);
        bases.deinit(weights.allocator);
    }
    var it = weights.map.keyIterator();
    while (it.next()) |k| if (std.mem.endsWith(u8, k.*, leaf)) try bases.append(weights.allocator, try weights.allocator.dupe(u8, k.*[0 .. k.len - leaf.len]));
    for (bases.items) |base| {
        const dot = std.mem.lastIndexOfScalar(u8, base, '.') orelse return error.MissingWeight;
        const own = [_][]const u8{base[dot + 1 ..]};
        const names: []const []const u8 = if (std.mem.eql(u8, own[0], "gate_up_proj")) &.{ "gate_proj", "up_proj" } else &own;
        const bank = std.mem.endsWith(u8, base[0..dot], ".switch_mlp");
        const to: [2][]const u8 = if (bank) .{ "trellis", "suh" } else .{ "weight", "scales" };
        var nb: [256]u8 = undefined;
        var t: [4]mlx.mlx_array = undefined;
        for (&t, [_][]const u8{ "tq_words", "tq_rscale", "tq_isign", "tq_osign" }, 0..) |*x, own_leaf, i| {
            const name = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, own_leaf });
            x.* = weights.get(name) orelse .{ .ctx = null };
            if (x.ctx != null and mlx.mlx_array_dtype(x.*) == @as(mlx.mlx_dtype, if (i == 1) .float32 else .uint32) and
                (i != 1 or bank or mlx.mlx_array_ndim(x.*) == 1)) continue;
            log.err("[qwen4] {s} is missing, or not an oQh tensor's type or shape\n", .{name});
            return error.Qwen4OutsideWeightLayout;
        }
        for (names) |name| for (t[0..2], to) |held, as| {
            var h = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_set(&h, held));
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.{s}.{s}", .{ base[0..dot], name, as }), h);
        };
    }
}

/// Qwen's release stores its depthwise convs (GDN, PLE, the MTP head's) in torch's `[C, 1, K]`; `mlx_conv1d`
/// contracts `[C, K, 1]`. K == 1 is the one shape both layouts share.
pub fn transposeTorchConvs(weights: *Weights, s: mlx.mlx_stream) !void {
    var it = weights.map.iterator();
    while (it.next()) |e| {
        if (!std.mem.endsWith(u8, e.key_ptr.*, "conv1d.weight")) continue;
        const shape = mlx.getShape(e.value_ptr.*);
        if (shape.len != 3 or shape[1] != 1 or shape[2] == 1) continue;
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_swapaxes(&view, e.value_ptr.*, 1, 2, s));
        var w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_contiguous(&w, view, false, s));
        try mlx.check(mlx.mlx_array_eval(w));
        _ = mlx.mlx_array_free(e.value_ptr.*);
        e.value_ptr.* = w;
    }
}

test "an mlx-lm pack's mix-down with the inject rows stacked under it splits back into the release's two projections" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var weights = Weights.init(testing.allocator);
    defer weights.deinit();
    // lowrank 3, hc 2: rows 0..3 mix down, rows 3..5 inject; each row's values are its index.
    const merged = "model.layers.0.attn_hyper_connection";
    const kept = "model.layers.0.mlp_hyper_connection"; // ships its inject: untouched
    const mixer = "model.hyper_connection_mixer"; // lowrank rows only: no inject to split
    for ([_]struct { base: []const u8, rows: c_int }{ .{ .base = merged, .rows = 5 }, .{ .base = kept, .rows = 3 }, .{ .base = mixer, .rows = 3 } }) |b| {
        for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
            var vals: [10]f32 = undefined;
            for (&vals, 0..) |*v, i| v.* = @floatFromInt(i / 2);
            const shape = [_]c_int{ b.rows, 2 };
            var nb: [128]u8 = undefined;
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down.{s}", .{ b.base, part }), mlx.mlx_array_new_data(&vals, &shape, 2, .float32));
        }
    }
    const inj_vals = [_]f32{ 9, 9, 9, 9 };
    try weights.put(kept ++ ".block_inject_weight.weight", mlx.mlx_array_new_data(&inj_vals, &[_]c_int{ 2, 2 }, 2, .float32));

    try splitMergedInject(&weights, 3, 2, s);

    for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
        var nb: [128]u8 = undefined;
        const down = weights.get(try std.fmt.bufPrint(&nb, merged ++ ".input_mix_weight_down.{s}", .{part})).?;
        const inj = weights.get(try std.fmt.bufPrint(&nb, merged ++ ".block_inject_weight.{s}", .{part})).?;
        try testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(down));
        try testing.expectEqualSlices(c_int, &.{ 2, 2 }, mlx.getShape(inj));
        try mlx.check(mlx.mlx_array_eval(inj));
        try testing.expectEqualSlices(f32, &.{ 3, 3, 4, 4 }, mlx.mlx_array_data_float32(inj).?[0..4]);
        try testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(weights.get(try std.fmt.bufPrint(&nb, mixer ++ ".input_mix_weight_down.{s}", .{part})).?));
    }
    try testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(weights.get(kept ++ ".input_mix_weight_down.weight").?));
    try testing.expect(weights.get(mixer ++ ".block_inject_weight.weight") == null);
}

test "the release's packed expert banks become the switch_mlp projections, gate rows first" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var weights = Weights.init(testing.allocator);
    defer weights.deinit();
    // E 2, I 2, H 3: gate_up [2, 4, 3], down [2, 3, 2]; every value is its row index within the expert.
    var gu: [24]f32 = undefined;
    for (&gu, 0..) |*v, i| v.* = @floatFromInt((i / 3) % 4);
    var dn: [12]f32 = undefined;
    for (&dn, 0..) |*v, i| v.* = @floatFromInt(i);
    const base = "mtp.layers.0.mlp";
    try weights.put(base ++ ".experts.gate_up_proj", mlx.mlx_array_new_data(&gu, &[_]c_int{ 2, 4, 3 }, 3, .float32));
    try weights.put(base ++ ".experts.down_proj", mlx.mlx_array_new_data(&dn, &[_]c_int{ 2, 3, 2 }, 3, .float32));

    try splitPackedExperts(&weights, s);

    try testing.expect(weights.get(base ++ ".experts.gate_up_proj") == null);
    try testing.expect(weights.get(base ++ ".experts.down_proj") == null);
    for ([_][]const u8{ base ++ ".switch_mlp.gate_proj.weight", base ++ ".switch_mlp.up_proj.weight" }, [_]f32{ 0, 2 }) |name, first| {
        const w = weights.get(name).?;
        try testing.expectEqualSlices(c_int, &.{ 2, 2, 3 }, mlx.getShape(w));
        try mlx.check(mlx.mlx_array_eval(w));
        const d = mlx.mlx_array_data_float32(w).?;
        for (0..2) |e| for (0..2) |r| for (0..3) |c| try testing.expectEqual(first + @as(f32, @floatFromInt(r)), d[e * 6 + r * 3 + c]);
    }
    const down = weights.get(base ++ ".switch_mlp.down_proj.weight").?;
    try testing.expectEqualSlices(c_int, &.{ 2, 3, 2 }, mlx.getShape(down));
}

test "an oQh pack's matrix without one of its tensors, or with one of another type or rank, is refused by name" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const u = mlx.mlx_dtype.uint32;
    const f = mlx.mlx_dtype.float32;
    const Case = struct { bank: bool = false, types: [4]?mlx.mlx_dtype = .{ u, f, u, u }, column: bool = false, ok: bool = false };
    for ([_]Case{
        .{ .ok = true, .bank = true },
        .{ .column = true },
        .{ .types = .{ f, f, u, u } },
        .{ .types = .{ u, .float16, u, u } },
        .{ .types = .{ u, f, u, null } },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var weights = Weights.init(testing.allocator);
        defer weights.deinit();
        const base = if (c.bank) "m.mlp.switch_mlp.gate_up_proj" else "m.linear_attn.out_proj";
        for ([_][]const u8{ "tq_words", "tq_rscale", "tq_isign", "tq_osign" }, c.types, 0..) |leaf, dt, at| {
            const kind = dt orelse continue;
            var x = mlx.mlx_array_new();
            const rank: usize = if (at == 1 and !c.bank and !c.column) 1 else 2;
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 4, 1 }, rank, kind, s));
            var nb: [64]u8 = undefined;
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf }), x);
        }
        if (c.ok) try nameOqh(&weights) else try testing.expectError(error.Qwen4OutsideWeightLayout, nameOqh(&weights));
    }
}

test "the release's torch-layout depthwise convs ([C, 1, K]) load in MLX's [C, K, 1]; an MLX-layout one is untouched" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var weights = Weights.init(testing.allocator);
    defer weights.deinit();
    // C 2, K 3: channel c, tap k holds 10c + k in either layout.
    const torch_vals = [_]f32{ 0, 1, 2, 10, 11, 12 };
    const torch_names = [_][]const u8{ "model.language_model.layers.0.linear_attn.conv1d.weight", "model.language_model.layers.1.ple.conv1d.weight" };
    for (torch_names) |n| try weights.put(n, mlx.mlx_array_new_data(&torch_vals, &[_]c_int{ 2, 1, 3 }, 3, .float32));
    const mlx_name = "model.layers.2.linear_attn.conv1d.weight";
    try weights.put(mlx_name, mlx.mlx_array_new_data(&torch_vals, &[_]c_int{ 2, 3, 1 }, 3, .float32));

    try transposeTorchConvs(&weights, s);

    for (torch_names ++ [_][]const u8{mlx_name}) |n| {
        const w = weights.get(n).?;
        try testing.expectEqualSlices(c_int, &.{ 2, 3, 1 }, mlx.getShape(w));
        try mlx.check(mlx.mlx_array_eval(w));
        try testing.expectEqualSlices(f32, &torch_vals, mlx.mlx_array_data_float32(w).?[0..6]);
    }
}
