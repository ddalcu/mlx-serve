//! Safetensors index and header checks shared by the loader and plugins billing mapped n-gram rows.
const std = @import("std");

/// oMLX's affine shards and NVIDIA ModelOpt's NVFP4 shards (e2m1 codes, e4m3 scale per 16); `ggml` is a GGUF's
/// table read in place (whole ggml blocks per row, `NgramTable.openGguf`).
/// `trellis`: an `exl3_ngram_trellis` table file (`NgramTable.parseTrellis`), never embedded.
/// `bf16`: shards of plain BF16 rows, weights only (Qwen's release, mlx-lm's unquantized conversion).
/// `fp8`: F8_E4M3 `shard_N.weight` rows plus a BF16 or F32 `weight_scale`; read in place.
pub const Format = enum { affine, nvfp4, ggml, trellis, bf16, fp8 };
const Spelling = struct { layer_prefix: []const u8, shard_marker: []const u8, scale_marker: []const u8, alt_scale_marker: []const u8 = "", fmt: Format, per_head: bool = false };
pub const spellings = [_]Spelling{
    .{ .layer_prefix = "language_model.model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shards.", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine },
    // `shard_` under `model.language_model.` is NVFP4 (per-shard `weight_scale` + `weight_scale_2`),
    // community FP8 (`weight_scale`) or dense BF16: the weight tensor's dtype classifies it.
    .{ .layer_prefix = "model.language_model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shard_", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale_2", .alt_scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .nvfp4 },
    .{ .layer_prefix = "language_model.model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shard_", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine },
    // mlx-lm: one embedding per n-gram head, the head's unpadded vocabulary each.
    .{ .layer_prefix = "model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine, .per_head = true },
};
const Part = enum(u2) { weight, scales, biases };

const Key = struct { layer: u32, shard: u32, part: Part, fmt: Format, per_head: bool };

pub fn parseKey(name: []const u8) ?Key {
    for (spellings) |sp| if (parseKeyAs(name, sp)) |k| return k;
    return null;
}

const ScaleMatch = struct { layer_prefix: []const u8, marker: []const u8, fmt: Format, per_head: bool };

pub fn isScaleName(name: []const u8) ?ScaleMatch {
    for (spellings) |sp| {
        if (!std.mem.startsWith(u8, name, sp.layer_prefix)) continue;
        if (std.mem.endsWith(u8, name, sp.scale_marker)) return .{ .layer_prefix = sp.layer_prefix, .marker = sp.scale_marker, .fmt = sp.fmt, .per_head = sp.per_head };
        if (sp.alt_scale_marker.len != 0 and std.mem.endsWith(u8, name, sp.alt_scale_marker)) return .{ .layer_prefix = sp.layer_prefix, .marker = sp.alt_scale_marker, .fmt = sp.fmt, .per_head = sp.per_head };
    }
    return null;
}

/// A decimal index as a writer prints it: digits only, no sign, separator or leading zero.
fn canonicalIndex(text: []const u8) ?u32 {
    if (text.len == 0 or (text.len > 1 and text[0] == '0')) return null;
    for (text) |ch| if (!std.ascii.isDigit(ch)) return null;
    return std.fmt.parseInt(u32, text, 10) catch null;
}

fn parseKeyAs(name: []const u8, sp: Spelling) ?Key {
    const layer_prefix = sp.layer_prefix;
    const shard_marker = sp.shard_marker;
    if (!std.mem.startsWith(u8, name, layer_prefix)) return null;
    const tail = name[layer_prefix.len..];
    const marker = std.mem.indexOf(u8, tail, shard_marker) orelse return null;
    const layer = canonicalIndex(tail[0..marker]) orelse return null;
    const rest = tail[marker + shard_marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const shard = canonicalIndex(rest[0..dot]) orelse return null;
    const leaf = rest[dot + 1 ..];
    const part: Part = if (std.mem.eql(u8, leaf, "weight")) .weight else if (std.mem.eql(u8, leaf, if (sp.fmt == .nvfp4) "weight_scale" else "scales")) .scales else if (sp.fmt == .affine and std.mem.eql(u8, leaf, "biases")) .biases else return null;
    return .{ .layer = layer, .shard = shard, .part = part, .fmt = sp.fmt, .per_head = sp.per_head };
}

pub fn embeddedTensorName(name: []const u8) bool {
    return parseKey(name) != null or isScaleName(name) != null;
}

/// An external table may still have its global scale in the index.
pub fn hasEmbeddedShards(weights: std.json.ObjectMap) bool {
    for (weights.keys()) |name| if (parseKey(name) != null) return true;
    return false;
}

pub fn regionsOverlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) bool {
    return a_start < b_end and b_start < a_end;
}

pub const HeaderRegion = struct {
    rows: u64,
    cols: u64,
    start: u64,
    end: u64,

    pub fn overlaps(a: HeaderRegion, b: HeaderRegion) bool {
        return regionsOverlap(a.start, a.end, b.start, b.end);
    }
};

pub const RegionShape = enum { matrix, scalar };

pub fn headerRegion(obj: std.json.ObjectMap, name: []const u8, dtype: []const u8, elem: u64, map_len: usize, data_off: usize, shape_kind: RegionShape) !HeaderRegion {
    const v = obj.get(name) orelse return error.TensorHeader;
    if (v != .object) return error.TensorHeader;
    const dt = v.object.get("dtype") orelse return error.TensorHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.TensorDtype;
    const shape = v.object.get("shape") orelse return error.TensorHeader;
    const offsets = v.object.get("data_offsets") orelse return error.TensorHeader;
    if (shape != .array or offsets != .array or offsets.array.items.len != 2) return error.TensorHeader;
    const dims = shape.array.items;
    if (shape_kind == .matrix and dims.len != 2) return error.TensorHeader;
    if (shape_kind == .scalar and dims.len != 0 and dims.len != 1) return error.TensorHeader;
    const o = offsets.array.items;
    for (o) |x| if (x != .integer) return error.TensorHeader;
    for (dims) |x| if (x != .integer) return error.TensorHeader;
    const rows_i: i64 = if (shape_kind != .matrix) 1 else dims[0].integer;
    const cols_i: i64 = if (shape_kind == .scalar and dims.len == 0) 1 else if (shape_kind != .matrix) dims[0].integer else dims[1].integer;
    if (rows_i <= 0 or cols_i <= 0 or o[0].integer < 0 or o[1].integer < o[0].integer) return error.TensorRegion;
    if (shape_kind == .scalar and cols_i != 1) return error.TensorRegion;
    const r: HeaderRegion = .{ .rows = @intCast(rows_i), .cols = @intCast(cols_i), .start = @intCast(o[0].integer), .end = @intCast(o[1].integer) };
    const need = std.math.mul(u64, std.math.mul(u64, r.rows, r.cols) catch return error.TensorRegion, elem) catch return error.TensorRegion;
    if (r.end - r.start != need) return error.TensorRegion;
    const abs_end = std.math.add(u64, data_off, r.end) catch return error.TensorTruncated;
    if (abs_end > map_len) return error.TensorTruncated;
    return r;
}

/// The mapped part of one indexed tensor, checked against its own shard before admission.
pub fn embeddedRegion(obj: std.json.ObjectMap, name: []const u8, size: usize, data_off: usize) !HeaderRegion {
    const dt = try tensorDtype(obj, name);
    const width = std.StaticStringMap(u64).initComptime(.{
        .{ "BF16", 2 }, .{ "F16", 2 }, .{ "U32", 4 }, .{ "F32", 4 }, .{ "U8", 1 }, .{ "F8_E4M3", 1 },
    }).get(dt) orelse return error.TensorDtype;
    return headerRegion(obj, name, dt, width, size, data_off, if (isScaleName(name) != null) .scalar else .matrix);
}

/// A shard the index names: a relative path, a subdirectory allowed (NVIDIA's `tensors/`).
pub fn validFileName(name: []const u8) bool {
    return name.len > 0 and std.mem.endsWith(u8, name, ".safetensors") and name[0] != '/' and std.mem.indexOfScalar(u8, name, '\\') == null and std.mem.indexOf(u8, name, "..") == null;
}

pub fn tensorDtype(obj: std.json.ObjectMap, name: []const u8) ![]const u8 {
    const v = obj.get(name) orelse return error.EmbeddedPleHeader;
    if (v != .object) return error.EmbeddedPleHeader;
    const dt = v.object.get("dtype") orelse return error.EmbeddedPleHeader;
    if (dt != .string) return error.EmbeddedPleHeader;
    return dt.string;
}

pub fn weightMap(a: std.mem.Allocator, index: []const u8) !std.json.ObjectMap {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, index, .{}) catch return error.EmbeddedPleIndex;
    if (parsed != .object) return error.EmbeddedPleIndex;
    const weights = parsed.object.get("weight_map") orelse return error.EmbeddedPleIndex;
    if (weights != .object) return error.EmbeddedPleIndex;
    return weights.object;
}

test "embedded PLE names: each spelling's shard keys, never a non-canonical number or the trunk's own PLE weights" {
    try std.testing.expect(embeddedTensorName("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"));
    try std.testing.expect(parseKey("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_01.weight") == null);
    try std.testing.expect(embeddedTensorName("model.layers.1.ple.ple_embedding.ngram_embedding.127.scales"));
    try std.testing.expect(parseKey("model.layers.1.ple.ple_embedding.ngram_embedding.07.weight") == null);
    try std.testing.expect(!embeddedTensorName("model.layers.1.ple.key_proj.weight"));
    var buf: [256]u8 = undefined;
    for (spellings) |sp| {
        for ([_][]const u8{ "+3", "1_0", "-0", "+03", "", "4294967296", "3x" }) |bad| {
            const as_shard = try std.fmt.bufPrint(&buf, "{s}1{s}{s}.weight", .{ sp.layer_prefix, sp.shard_marker, bad });
            try std.testing.expect(parseKeyAs(as_shard, sp) == null);
            const as_layer = try std.fmt.bufPrint(&buf, "{s}{s}{s}3.weight", .{ sp.layer_prefix, bad, sp.shard_marker });
            try std.testing.expect(parseKeyAs(as_layer, sp) == null);
        }
    }
}

test "pack index: only the indexed n-gram region of a relative shard can be paged" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    try t.expectError(error.EmbeddedPleIndex, weightMap(a, "{\"weight_map\":[]}"));
    const weights = try weightMap(a, "{\"weight_map\":{\"" ++ key ++ "\":\"tables/part.safetensors\"}}");
    try t.expect(validFileName(weights.get(key).?.string));
    try t.expect(!validFileName("../part.safetensors"));
    try t.expect(embeddedTensorName(key));
    try t.expect(hasEmbeddedShards(weights));
    try t.expect(!hasEmbeddedShards(try weightMap(a, "{\"weight_map\":{\"lm_head.weight\":\"part.safetensors\"}}")));
    const header = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"" ++ key ++ "\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[4,12]}}", .{});
    const region = try embeddedRegion(header.object, key, 112, 100);
    try t.expectEqual(8, region.end - region.start);
    try t.expectError(error.TensorTruncated, embeddedRegion(header.object, key, 111, 100));
}
