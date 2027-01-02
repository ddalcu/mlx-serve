//! A config's quantization blocks and the built-in formats' claims and validation, MLX-free (discovery and the
//! load preflight run them): which block a pack carries, which format serves it, the defaults it declares.

const std = @import("std");
const abi = @import("../../abi/quant.zig");
const common = @import("../../abi/common.zig");
const fp8_grid = @import("fp8_block128_gemv.zig");
const json_text = @import("../util/json_text.zig");
const packed_q4 = @import("../config/quantization_config.zig").packed_q4_method;
const oqh = @import("oqh/codes.zig");
const pack_dir_mod = @import("../util/pack_dir.zig");

const Str = abi.Str;
const Claim = abi.Claim;
const Verdict = abi.Verdict;
const Value = std.json.Value;

/// The config keys a quantization block sits under.
pub const keys = [_][]const u8{ "quantization", "quantization_config", "expert_quant" };

pub const Block = struct { key: []const u8, json: []const u8 };

/// The blocks of `config_json`, in `keys` order, each re-serialized into `a`; none when it does not parse.
pub fn blocksOf(a: std.mem.Allocator, config_json: []const u8) ![]Block {
    const root = parseObject(a, config_json) orelse return &.{};
    var out: std.ArrayList(Block) = .empty;
    for (keys) |k| {
        const v = root.get(k) orelse continue;
        if (v != .object) continue;
        try out.append(a, .{ .key = k, .json = try std.json.Stringify.valueAlloc(a, v, .{}) });
    }
    return out.items;
}

/// Outside plugins try quantization_config first, then quantization, and never expert_quant.
/// Keep the second block unencoded when the first one wins.
pub const OutsideBlocks = struct {
    config: std.json.ObjectMap,
    index: usize = 0,

    pub fn init(arena: std.mem.Allocator, config_json: []const u8) ?OutsideBlocks {
        return .{ .config = parseObject(arena, config_json) orelse return null };
    }

    pub fn next(self: *OutsideBlocks, a: std.mem.Allocator) !?[]u8 {
        const names = [_][]const u8{ "quantization_config", "quantization" };
        while (self.index < names.len) {
            const name = names[self.index];
            self.index += 1;
            const value = self.config.get(name) orelse continue;
            return try std.json.Stringify.valueAlloc(a, value, .{});
        }
        return null;
    }
};

/// The (bits, group size, mode) a block declares model-wide; each weight still resolves from its own geometry.
pub const Declared = struct { bits: u32 = 0, group_size: u32 = 64, mode: []const u8 = "affine" };

/// MLX's affine kernels: an already-quantized pack outside these dies at Metal kernel load.
pub fn affineBits(bits: u32) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

/// The MLX modes a block or a per-weight override may name.
pub fn mlxMode(mode: []const u8) bool {
    for ([_][]const u8{ "affine", "nvfp4", "mxfp4", "mxfp8" }) |m| if (std.mem.eql(u8, mode, m)) return true;
    return false;
}

/// What the block declares; a ModelOpt block is NVFP4 g16 (its MXFP8 linears resolve per weight), a packed
/// fractional_q4 one the affine triples its load repacks into (`fractional_q4.zig`).
pub fn declared(a: std.mem.Allocator, block_json: []const u8) Declared {
    const o = parseObject(a, block_json) orelse return .{};
    if (eqlField(o, "quant_method", "modelopt")) return .{ .bits = 4, .group_size = 16, .mode = "nvfp4" };
    if (eqlField(o, "quant_method", packed_q4)) return .{ .bits = 4, .group_size = 128 };
    var d: Declared = .{};
    if (uintField(o, "bits")) |b| d.bits = b;
    if (uintField(o, "group_size")) |g| d.group_size = g;
    if (o.get("mode")) |m| if (m == .string) {
        d.mode = m.string;
    };
    return d;
}

/// An NVIDIA ModelOpt block (`quant_method: modelopt`).
pub fn isModelOpt(block_json: []const u8) bool {
    return methodIs(.of(block_json), "modelopt");
}

/// The Hadamard block every listed module rotates by (Prism's `modules[].block`); null when there is no such list
/// or the modules disagree.
pub fn hadamardBlock(a: std.mem.Allocator, config_json: []const u8) ?u32 {
    const root = parseObject(a, config_json) orelse return null;
    const mods = root.get("modules") orelse return null;
    if (mods != .array) return null;
    var block: u32 = 0;
    for (mods.array.items) |m| {
        if (m != .object) return null;
        const b = uintField(m.object, "block") orelse return null;
        if (b == 0 or (block != 0 and b != block)) return null;
        block = b;
    }
    return if (block == 0) null else block;
}

fn hasModules(a: std.mem.Allocator, config_json: []const u8) bool {
    const root = parseObject(a, config_json) orelse return false;
    const mods = root.get("modules") orelse return false;
    return mods == .array;
}

// ── the built-in formats' claims and validation ──

pub const ClaimsFn = *const fn (Str, Str) callconv(.c) Claim;
pub const ValidateFn = *const fn (Str, Str, *const abi.PackDir) callconv(.c) Verdict;

pub const Builtin = struct { name: []const u8, claims: ClaimsFn, validate: ValidateFn };

/// The built-in formats, in the order `formats.zig` lists their tables.
pub const builtins = [_]Builtin{
    .{ .name = "affine", .claims = &claimsAffine, .validate = &validateMlx },
    .{ .name = "fp8", .claims = &claimsFp8, .validate = &validateFp8 },
    .{ .name = "mxfp8", .claims = &claimsMxfp8, .validate = &validateMlx },
    .{ .name = "nvfp4", .claims = &claimsNvfp4, .validate = &validateMlx },
    .{ .name = "hadamard", .claims = &claimsHadamard, .validate = &validateHadamard },
    .{ .name = "gguf", .claims = &claimsGguf, .validate = &validateGguf },
    .{ .name = "oqh", .claims = &oqh.claims, .validate = &oqh.validate },
};

/// The built-in format serving `block_json`: the highest claim wins, two at that rank are ambiguous.
pub fn claimant(block_json: []const u8, config_json: []const u8) error{Ambiguous}!?usize {
    var got: [builtins.len]Claim = undefined;
    for (builtins, &got) |b, *c| c.* = b.claims(.of(block_json), .of(config_json));
    return common.pick(&got);
}

/// A scratch arena for one call: the C-ABI members take no allocator.
const Scratch = struct {
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    fn a(self: *Scratch) std.mem.Allocator {
        return self.arena.allocator();
    }
};

/// The built-in slice for loaders that serve affine quantization only (drafter sidecars).
pub const affine_builtins = builtins[0..1];

/// An unsupported quantization block named for logs and errors (`name` owned by caller).
pub const Refusal = struct {
    name: []u8,
    kind: Kind = .mode,

    pub const Kind = enum { mode, bits };
};

/// Refuses any `quantization`, `quantization_config` or `omlx_oqh` block in `config_json` that neither `outside_tables` nor
/// `allowed_builtins` claims and validates, returning the offending format name and kind, or null when served/absent.
pub fn refusal(
    a: std.mem.Allocator,
    config_json: []const u8,
    outside_tables: []const *const abi.QuantTable,
    allowed_builtins: []const Builtin,
    dir: ?*const abi.PackDir,
) !?Refusal {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const clean = json_text.quoteNonFiniteIfNeeded(aa, config_json) catch return null;
    const root = parseObject(aa, clean) orelse return null;
    const pd = dir orelse &pack_dir_mod.none;
    const affine_only = allowed_builtins.len == 1 and std.mem.eql(u8, allowed_builtins[0].name, "affine");
    for ([_][]const u8{ "quantization", "quantization_config", "omlx_oqh" }) |key| {
        const v = root.get(key) orelse continue;
        if (v != .object) continue;
        const o = v.object;
        const b_json = try std.json.Stringify.valueAlloc(aa, v, .{});
        if (outside_tables.len > 0) {
            var out_claims: [16]Claim = undefined;
            const n = @min(outside_tables.len, out_claims.len);
            for (outside_tables[0..n], out_claims[0..n]) |t, *c| c.* = t.claims(.of(b_json), .of(clean));
            if (common.pick(out_claims[0..n]) catch null) |idx| {
                const verdict = outside_tables[idx].validate(.of(b_json), .of(clean), pd);
                if (verdict.isOk()) continue;
                return try describeBlock(a, o, outside_tables[idx].name.slice(), false);
            }
        }
        var got: [builtins.len]Claim = undefined;
        const bn = @min(allowed_builtins.len, got.len);
        for (allowed_builtins[0..bn], got[0..bn]) |b, *c| c.* = b.claims(.of(b_json), .of(clean));
        const picked = common.pick(got[0..bn]) catch return try describeBlock(a, o, "ambiguous", affine_only);
        if (picked) |idx| {
            const verdict = allowed_builtins[idx].validate(.of(b_json), .of(clean), pd);
            if (verdict.isOk()) {
                if (affine_only) if (try describeBlock(a, o, null, true)) |r| return r;
                continue;
            }
            return try describeBlock(a, o, verdict.why.slice(), affine_only);
        }
        if (try describeBlock(a, o, null, affine_only)) |r| return r;
    }
    return null;
}

fn describeBlock(a: std.mem.Allocator, o: std.json.ObjectMap, fallback: ?[]const u8, affine_only: bool) !?Refusal {
    if (o.get("quant_method")) |m| switch (m) {
        .null => {},
        .string => |s| if (s.len > 0) return .{ .name = try a.dupe(u8, s) } else return .{ .name = try std.json.Stringify.valueAlloc(a, m, .{}) },
        else => return .{ .name = try std.json.Stringify.valueAlloc(a, m, .{}) },
    };
    if (o.get("mode")) |m| switch (m) {
        .null => {},
        .string => |s| {
            const ok = if (affine_only) std.mem.eql(u8, s, "affine") else (mlxMode(s) or std.mem.eql(u8, s, "gguf"));
            if (!ok) return .{ .name = try a.dupe(u8, s) };
        },
        else => return .{ .name = try std.json.Stringify.valueAlloc(a, m, .{}) },
    };
    var it = o.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .object) continue;
        const sub = kv.value_ptr.object;
        if (sub.get("mode")) |m| switch (m) {
            .null => {},
            .string => |s| {
                const ok = if (affine_only) std.mem.eql(u8, s, "affine") else (mlxMode(s) or fp8_grid.isEntry(sub));
                if (!ok) return .{ .name = try a.dupe(u8, s) };
            },
            else => return .{ .name = try std.json.Stringify.valueAlloc(a, m, .{}) },
        };
        if (affine_only) if (sub.get("bits")) |b| if (b != .null) {
            if (uintField(sub, "bits")) |bits| {
                if (bits != 0 and !affineBits(bits)) return .{ .name = try std.fmt.allocPrint(a, "{d}-bit affine", .{bits}), .kind = .bits };
            } else return .{ .name = try std.json.Stringify.valueAlloc(a, b, .{}), .kind = .bits };
        };
    }
    const mode: []const u8 = if (o.get("mode")) |m| (if (m == .string) m.string else "affine") else "affine";
    if (std.mem.eql(u8, mode, "affine")) if (o.get("bits")) |b| if (b != .null) {
        if (uintField(o, "bits")) |bits| {
            if (bits != 0 and !affineBits(bits)) return .{ .name = try std.fmt.allocPrint(a, "{d}-bit affine", .{bits}), .kind = .bits };
        } else return .{ .name = try std.json.Stringify.valueAlloc(a, b, .{}), .kind = .bits };
    };
    if (fallback) |f| return .{ .name = try a.dupe(u8, f) };
    return null;
}

/// An MLX-style block (`bits`, `group_size`, `mode`; no `quant_method`) whose mode is one of `modes`. Without
/// `bits` the pack loads dense.
fn mlxBlockOf(block_json: Str, comptime modes: []const []const u8) bool {
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    const o = parseObject(sc.a(), block_json.slice()) orelse return false;
    if (o.get("quant_method")) |m| if (m != .null) return false;
    if (uintField(o, "bits") == null) return false;
    const mode: []const u8 = if (o.get("mode")) |m| switch (m) {
        .null => "affine",
        .string => |s| s,
        else => return false,
    } else "affine";
    for (modes) |m| if (std.mem.eql(u8, mode, m)) return true;
    return false;
}

fn methodIs(block_json: Str, method: []const u8) bool {
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    const o = parseObject(sc.a(), block_json.slice()) orelse return false;
    return eqlField(o, "quant_method", method);
}

fn claimsAffine(block_json: Str, _: Str) callconv(.c) Claim {
    return if (mlxBlockOf(block_json, &.{"affine"}) or methodIs(block_json, packed_q4)) .by_type else .no;
}

fn claimsMxfp8(block_json: Str, _: Str) callconv(.c) Claim {
    return if (mlxBlockOf(block_json, &.{"mxfp8"})) .by_type else .no;
}

/// The e2m1 nibble modes (NVFP4 g16, MXFP4 g32) and NVIDIA ModelOpt packs.
fn claimsNvfp4(block_json: Str, _: Str) callconv(.c) Claim {
    return if (mlxBlockOf(block_json, &.{ "nvfp4", "mxfp4" }) or methodIs(block_json, "modelopt")) .by_type else .no;
}

/// Row-scaled e4m3 (`quant_method: fp8`).
fn claimsFp8(block_json: Str, _: Str) callconv(.c) Claim {
    return if (methodIs(block_json, "fp8")) .by_type else .no;
}

/// An affine block beside Prism's `modules` list: the rotations outrank the block's own mode.
fn claimsHadamard(block_json: Str, config_json: Str) callconv(.c) Claim {
    if (claimsAffine(block_json, config_json) == .no) return .no;
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    return if (hasModules(sc.a(), config_json.slice())) .by_marker else .no;
}

fn validateMlx(block_json: Str, _: Str, _: *const abi.PackDir) callconv(.c) Verdict {
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    const o = parseObject(sc.a(), block_json.slice()) orelse return Verdict.refuse(.failed, "quantization block does not parse");
    if (eqlField(o, "quant_method", "modelopt")) return .ok;
    const d = declared(sc.a(), block_json.slice());
    if (!mlxMode(d.mode)) return Verdict.refuse(.unsupported, "quantization mode other than affine, nvfp4, mxfp4, mxfp8");
    var it = o.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .object) continue;
        const m = kv.value_ptr.object.get("mode") orelse continue;
        if (m == .string and !mlxMode(m.string) and !fp8_grid.isEntry(kv.value_ptr.object)) return Verdict.refuse(.unsupported, "a per-weight quantization mode other than affine, nvfp4, mxfp4, mxfp8, fp8_block128");
    }
    if (std.mem.eql(u8, d.mode, "affine") and d.bits != 0 and !affineBits(d.bits))
        return Verdict.refuse(.unsupported, "affine quantization outside 2, 3, 4, 5, 6, 8 bits");
    return .ok;
}

/// e4m3 in 128x128 tiles only.
fn validateFp8(block_json: Str, _: Str, _: *const abi.PackDir) callconv(.c) Verdict {
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    const o = parseObject(sc.a(), block_json.slice()) orelse return Verdict.refuse(.failed, "quantization block does not parse");
    const ok = if (o.get("weight_block_size")) |v| v == .array and v.array.items.len == 2 and
        isUint(v.array.items[0], 128) and isUint(v.array.items[1], 128) else false;
    return if (ok) .ok else Verdict.refuse(.unsupported, "fp8: weight_block_size other than [128, 128]");
}

fn validateHadamard(block_json: Str, config_json: Str, dir: *const abi.PackDir) callconv(.c) Verdict {
    const v = validateMlx(block_json, config_json, dir);
    if (!v.isOk()) return v;
    var sc: Scratch = .{};
    defer sc.arena.deinit();
    return if (hadamardBlock(sc.a(), config_json.slice()) != null) .ok else Verdict.refuse(.unsupported, "hadamard: modules without one shared rotation block");
}

/// A GGUF file's rebuilt config (`mode: gguf`); its tensor types were vetted when the file was found servable.
fn claimsGguf(block_json: Str, _: Str) callconv(.c) Claim {
    return if (mlxBlockOf(block_json, &.{"gguf"})) .by_type else .no;
}

fn validateGguf(_: Str, _: Str, _: *const abi.PackDir) callconv(.c) Verdict {
    return .ok;
}

// ── JSON readers ──

fn parseObject(a: std.mem.Allocator, json: []const u8) ?std.json.ObjectMap {
    const clean = json_text.quoteNonFiniteIfNeeded(a, json) catch return null;
    const v = std.json.parseFromSliceLeaky(Value, a, clean, .{}) catch return null;
    return if (v == .object) v.object else null;
}

fn uintField(o: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = o.get(key) orelse return null;
    if (v != .integer) return null;
    return std.math.cast(u32, v.integer);
}

fn eqlField(o: std.json.ObjectMap, key: []const u8, want: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .string and std.mem.eql(u8, v.string, want);
}

fn isUint(v: Value, want: i64) bool {
    return v == .integer and v.integer == want;
}
