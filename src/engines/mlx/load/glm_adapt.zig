//! GLM-5.3-Flash packs that keep the release's tensor layout (NVIDIA's ModelOpt pack, the streaming packs): the moves
//! to where the loader reads them, once, right after load.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const Weights = @import("../../../sdk/weights/resident.zig").Weights;
const ModelConfig = model_mod.ModelConfig;

pub fn adapt(config: *const ModelConfig, weights: *Weights, s: mlx.mlx_stream) !void {
    if (!config.modelopt and !config.expert_bank) return;
    // A streaming pack keeps the NextN layer past the trunk under the release's names.
    if (config.isGlm5() and config.expert_bank) try renameGlmMtp(weights, "model.language_model", config.num_hidden_layers);
    if (config.isGlm5()) {
        try renameHyperConnections(weights);
        try splitKvB(weights, .{
            .heads = config.num_attention_heads,
            .nope = config.dsa_head_dim,
            .v = config.dsa_head_dim,
            .latent = config.dsa_kv_lora_rank,
        }, s);
    }
}

fn rename(weights: *Weights, from: []const u8, to: []const u8) !void {
    const kv = weights.map.fetchRemove(from) orelse return;
    weights.allocator.free(kv.key);
    try weights.map.put(try weights.allocator.dupe(u8, to), kv.value);
}

fn collectKeys(weights: *const Weights, a: std.mem.Allocator, comptime keep: fn ([]const u8) bool) !std.ArrayList([]u8) {
    var out: std.ArrayList([]u8) = .empty;
    errdefer freeKeys(&out, a);
    var it = weights.map.keyIterator();
    while (it.next()) |k| if (keep(k.*)) try out.append(a, try a.dupe(u8, k.*));
    return out;
}

fn freeKeys(list: *std.ArrayList([]u8), a: std.mem.Allocator) void {
    for (list.items) |k| a.free(k);
    list.deinit(a);
}

const hc_tags = [_]struct { src: []const u8, dst: []const u8 }{
    .{ .src = ".hc_attn_", .dst = ".attn_hc." },
    .{ .src = ".hc_ffn_", .dst = ".ffn_hc." },
};

fn isHcKey(key: []const u8) bool {
    inline for (hc_tags) |t| if (std.mem.indexOf(u8, key, t.src) != null) return true;
    return false;
}

/// `layers.N.hc_attn_fn` is `layers.N.attn_hc.fn` in the layout the loader reads.
pub fn renameHyperConnections(weights: *Weights) !void {
    const a = weights.allocator;
    var keys = try collectKeys(weights, a, isHcKey);
    defer freeKeys(&keys, a);
    for (keys.items) |key| {
        inline for (hc_tags) |t| if (std.mem.indexOf(u8, key, t.src)) |at| {
            const to = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ key[0..at], t.dst, key[at + t.src.len ..] });
            defer a.free(to);
            try rename(weights, key, to);
        };
    }
}

/// GLM's NextN layer past the trunk (`<prefix>.layers.<trunk_layers>`, as the release names it) under the head's names:
/// `eh_proj` / `enorm` / `hnorm` and `shared_head.norm` (as `norm`) at `<prefix>.mtp.0`, the rest under `.mtp.0.block`.
pub fn renameGlmMtp(weights: *Weights, prefix: []const u8, trunk_layers: u32) !void {
    const a = weights.allocator;
    var lb: [128]u8 = undefined;
    const layer = try std.fmt.bufPrint(&lb, "{s}.layers.{d}.", .{ prefix, trunk_layers });
    var keys: std.ArrayList([]u8) = .empty;
    defer freeKeys(&keys, a);
    var it = weights.map.keyIterator();
    while (it.next()) |k| if (std.mem.startsWith(u8, k.*, layer)) try keys.append(a, try a.dupe(u8, k.*));
    for (keys.items) |key| {
        var rest = key[layer.len..];
        var sub: []const u8 = ".block";
        for ([_][]const u8{ "eh_proj.", "enorm.", "hnorm.", "shared_head." }) |p| if (std.mem.startsWith(u8, rest, p)) {
            sub = "";
            if (p[0] == 's') rest = rest[p.len..];
        };
        const to = try std.fmt.allocPrint(a, "{s}.mtp.0{s}.{s}", .{ prefix, sub, rest });
        defer a.free(to);
        try rename(weights, key, to);
    }
}

const KvB = struct { heads: u32, nope: u32, v: u32, latent: u32 };

fn isKvBKey(key: []const u8) bool {
    return std.mem.endsWith(u8, key, ".self_attn.kv_b_proj.weight");
}

/// The pack stores the MLA expansion `kv_b_proj` whole; the loader reads its two halves per head:
/// `embed_q` [H, latent, nope] and `unembed_out` [H, v, latent], dense bf16 (dequantized once).
pub fn splitKvB(weights: *Weights, d: KvB, s: mlx.mlx_stream) !void {
    const a = weights.allocator;
    var keys = try collectKeys(weights, a, isKvBKey);
    defer freeKeys(&keys, a);
    for (keys.items) |key| {
        const base = key[0 .. key.len - ".kv_b_proj.weight".len];
        const w = weights.map.get(key).?;
        var sc_name: [256]u8 = undefined;
        var bi_name: [256]u8 = undefined;
        const sc = weights.get(std.fmt.bufPrint(&sc_name, "{s}.kv_b_proj.scales", .{base}) catch unreachable);
        const bi = weights.get(std.fmt.bufPrint(&bi_name, "{s}.kv_b_proj.biases", .{base}) catch unreachable);

        const rows: c_int = @intCast(d.heads * (d.nope + d.v));
        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        if (sc) |scales| {
            const sh = mlx.getShape(w);
            const ssh = mlx.getShape(scales);
            if (sh.len != 2 or ssh.len != 2 or sh[0] != rows or ssh[1] <= 0 or @mod(@as(c_int, @intCast(d.latent)), ssh[1]) != 0) return error.GlmKvBGeometry;
            const group: c_int = @divExact(@as(c_int, @intCast(d.latent)), ssh[1]);
            const bits: c_int = @divExact(sh[1] * 32, @as(c_int, @intCast(d.latent)));
            try mlx.check(mlx.mlx_dequantize(&dense, w, scales, bi orelse mlx.mlx_array{ .ctx = null }, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, .{ .value = mlx.mlx_array_dtype(scales), .has_value = true }, s));
        } else {
            try mlx.check(mlx.mlx_array_set(&dense, w));
        }
        const dsh = mlx.getShape(dense);
        if (dsh.len != 2 or dsh[0] != rows or dsh[1] != @as(c_int, @intCast(d.latent))) return error.GlmKvBGeometry;

        const h: c_int = @intCast(d.heads);
        const nope: c_int = @intCast(d.nope);
        const per_head = [_]c_int{ h, nope + @as(c_int, @intCast(d.v)), @intCast(d.latent) };
        var cube = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cube);
        try mlx.check(mlx.mlx_reshape(&cube, dense, &per_head, 3, s));

        var k_half = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_half);
        try mlx.check(mlx.mlx_slice(&k_half, cube, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ h, nope, per_head[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var k_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_t);
        try mlx.check(mlx.mlx_swapaxes(&k_t, k_half, 1, 2, s));
        var embed_q = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(embed_q);
        try mlx.check(mlx.mlx_contiguous(&embed_q, k_t, false, s));

        var v_half = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_half);
        try mlx.check(mlx.mlx_slice(&v_half, cube, &[_]c_int{ 0, nope, 0 }, 3, &[_]c_int{ h, per_head[1], per_head[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var unembed = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(unembed);
        try mlx.check(mlx.mlx_contiguous(&unembed, v_half, false, s));

        try mlx.check(mlx.mlx_array_eval(embed_q));
        try mlx.check(mlx.mlx_array_eval(unembed));

        var name: [256]u8 = undefined;
        try weights.map.put(try a.dupe(u8, std.fmt.bufPrint(&name, "{s}.embed_q.weight", .{base}) catch unreachable), embed_q);
        try weights.map.put(try a.dupe(u8, std.fmt.bufPrint(&name, "{s}.unembed_out.weight", .{base}) catch unreachable), unembed);
        for ([_][]const u8{ "weight", "scales", "biases" }) |leaf| {
            const old = std.fmt.bufPrint(&name, "{s}.kv_b_proj.{s}", .{ base, leaf }) catch unreachable;
            if (weights.map.fetchRemove(old)) |kv| {
                a.free(kv.key);
                _ = mlx.mlx_array_free(kv.value);
            }
        }
    }
}

const testing = std.testing;

fn putNew(weights: *Weights, name: []const u8, arr: mlx.mlx_array) !void {
    try weights.map.put(try weights.allocator.dupe(u8, name), arr);
}

fn cpuStream() mlx.mlx_stream {
    return mlx.mlx_default_cpu_stream_new();
}

test "glm adapt: hyper-connection tensors take the loader's names" {
    var w = Weights.init(testing.allocator);
    defer w.deinit();
    for ([_][]const u8{ "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "input_layernorm.weight" }) |leaf| {
        var buf: [96]u8 = undefined;
        try putNew(&w, try std.fmt.bufPrint(&buf, "model.language_model.layers.3.{s}", .{leaf}), mlx.mlx_array_new_float(1));
    }
    try renameHyperConnections(&w);
    try testing.expectEqual(@as(u32, 7), w.count());
    for ([_][]const u8{ "attn_hc.fn", "attn_hc.base", "attn_hc.scale", "ffn_hc.fn", "ffn_hc.base", "ffn_hc.scale", "input_layernorm.weight" }) |name| {
        var buf: [96]u8 = undefined;
        try testing.expect(w.get(try std.fmt.bufPrint(&buf, "model.language_model.layers.3.{s}", .{name})) != null);
    }
}

test "glm adapt: GLM's NextN layer takes the head's names; the trunk's layers keep theirs" {
    var w = Weights.init(testing.allocator);
    defer w.deinit();
    for ([_][]const u8{ "layers.2.eh_proj.weight", "layers.2.enorm.weight", "layers.2.shared_head.norm.weight", "layers.2.mlp.gate.weight", "layers.1.mlp.gate.weight" }) |leaf| {
        var buf: [96]u8 = undefined;
        try putNew(&w, try std.fmt.bufPrint(&buf, "model.language_model.{s}", .{leaf}), mlx.mlx_array_new_float(1));
    }
    try renameGlmMtp(&w, "model.language_model", 2);
    try testing.expectEqual(@as(u32, 5), w.count());
    for ([_][]const u8{ "mtp.0.eh_proj.weight", "mtp.0.enorm.weight", "mtp.0.norm.weight", "mtp.0.block.mlp.gate.weight", "layers.1.mlp.gate.weight" }) |name| {
        var buf: [96]u8 = undefined;
        try testing.expect(w.get(try std.fmt.bufPrint(&buf, "model.language_model.{s}", .{name})) != null);
    }
}

test "glm adapt: kv_b_proj splits into the per-head halves the loader reads" {
    const s = cpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const d: KvB = .{ .heads = 2, .nope = 8, .v = 8, .latent = 64 };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var dense_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense_f);
    try mlx.check(mlx.mlx_random_normal(&dense_f, &[_]c_int{ 32, 64 }, 2, .float32, 0, 1, key, s));
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_astype(&dense, dense_f, .bfloat16, s));

    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(6), "affine", .{}, s));
    var q = [3]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    for (&q, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, parts, i));

    // Both halves are the dequantized rows of the stored matrix, head by head.
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_dequantize(&ref, q[0], q[1], q[2], mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(6), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
    var cube = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cube);
    try mlx.check(mlx.mlx_reshape(&cube, ref, &[_]c_int{ 2, 16, 64 }, 3, s));
    var want_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want_v);
    try mlx.check(mlx.mlx_slice(&want_v, cube, &[_]c_int{ 0, 8, 0 }, 3, &[_]c_int{ 2, 16, 64 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var want_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want_k);
    try mlx.check(mlx.mlx_slice(&want_k, cube, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 2, 8, 64 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var w = Weights.init(testing.allocator);
    defer w.deinit();
    try putNew(&w, "m.layers.0.self_attn.kv_b_proj.weight", q[0]);
    try putNew(&w, "m.layers.0.self_attn.kv_b_proj.scales", q[1]);
    try putNew(&w, "m.layers.0.self_attn.kv_b_proj.biases", q[2]);
    try splitKvB(&w, d, s);

    try testing.expectEqual(@as(u32, 2), w.count());
    const eq = w.get("m.layers.0.self_attn.embed_q.weight").?;
    const un = w.get("m.layers.0.self_attn.unembed_out.weight").?;
    try testing.expectEqualSlices(c_int, &.{ 2, 64, 8 }, mlx.getShape(eq));
    try testing.expectEqualSlices(c_int, &.{ 2, 8, 64 }, mlx.getShape(un));
    // The two halves hold rows x latent x 2 bytes (bf16).
    try testing.expectEqual(@as(usize, d.heads * (d.nope + d.v) * d.latent * 2), (mlx.mlx_array_size(eq) + mlx.mlx_array_size(un)) * 2);

    var got_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_k);
    try mlx.check(mlx.mlx_swapaxes(&got_k, eq, 1, 2, s));
    try testing.expect(try allEqual(want_k, got_k, s));
    try testing.expect(try allEqual(want_v, un, s));
}

fn allEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_equal(&eq, a, b, s));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    var out = false;
    try mlx.check(mlx.mlx_array_item_bool(&out, all));
    return out;
}
