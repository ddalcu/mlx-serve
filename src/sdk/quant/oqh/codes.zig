//! oMLX's oQh v2 packs, MLX-free: the marker (`omlx_oqh`), the trellis codes and what is refused by name.

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../../../abi/quant.zig");
const json_text = @import("../../util/json_text.zig");

const Str = abi.Str;
const Verdict = abi.Verdict;

/// A code's 16x16 tile: `words` u32, `step` trellis bits a four-value step, `fine` bits a value beside the trellis;
/// a value is `scale * coarse + delta * fine - center256 / 256`. Past `off_nax` rows a matrix is faster written out on
/// a GPU without NAX.
pub const Code = struct { name: []const u8, words: u32, step: u32, fine: u32 = 0, muls: u32 = 1, scale: u32 = 1, delta: u32 = 0, center256: u32, off_nax: u32 };

pub const codes = [_]Code{
    .{ .name = "t2", .words = 16, .step = 8, .center256 = 32347, .off_nax = 16 },
    .{ .name = "t2p5", .words = 20, .step = 10, .center256 = 32347, .off_nax = 16 },
    .{ .name = "t3", .words = 24, .step = 12, .center256 = 32347, .off_nax = 16 },
    .{ .name = "t3p5", .words = 28, .step = 6, .fine = 2, .muls = 2, .delta = 4, .center256 = 21 * 256, .off_nax = 12 },
    .{ .name = "t4", .words = 32, .step = 8, .fine = 2, .muls = 3, .delta = 4, .center256 = 57 * 128, .off_nax = 8 },
    .{ .name = "t5", .words = 40, .step = 8, .fine = 3, .muls = 3, .scale = 4, .delta = 7, .center256 = 229 * 128, .off_nax = 10 },
    .{ .name = "t6", .words = 48, .step = 8, .fine = 4, .muls = 3, .scale = 4, .delta = 3, .center256 = 225 * 128, .off_nax = 8 },
};

/// Rows a matrix multiplies straight from its codes on NAX, and the most off it.
pub const direct_rows = 16;

/// The least MLX's buffer pool holds by default (`mlxCacheLimitBytes`; `MLX_SERVE_CACHE_LIMIT` and media generation on a
/// small Mac go lower). A bank past it may be allocated anew every layer, which eats what writing it out from fewer rows
/// gains.
pub const pooled_bytes = 2 << 30;

/// Rows a matrix multiplies straight from its codes; past them it is written out for MLX's matmul, with its whole bank:
/// `written` bytes in f16.
pub fn directRows(off_nax: u32, written: u64, nax: bool) u32 {
    return if (nax or written > pooled_bytes) direct_rows else off_nax;
}

/// The fewest `off_nax` rows of any code.
const fewest_rows = blk: {
    var rows: u32 = direct_rows;
    for (codes) |c| rows = @min(rows, c.off_nax);
    break :blk rows;
};

/// The fewest `off_nax` rows among the codes of the pack's routed experts, 0 without the marker. A marker that names
/// none of them counts as `fewest_rows`: the prefill's bill reads this.
pub fn expertRows(root: std.json.ObjectMap) u32 {
    const marker = root.get("omlx_oqh") orelse return 0;
    if (marker == .null) return 0;
    var fewest: ?u32 = null;
    if (marker == .object) if (marker.object.get("tensors")) |tensors| if (tensors == .object) {
        for (tensors.object.keys(), tensors.object.values()) |path, t| {
            if (std.mem.indexOf(u8, path, ".switch_mlp.") == null or t != .object) continue;
            const name = t.object.get("code") orelse continue;
            for (codes) |c| if (name == .string and std.mem.eql(u8, c.name, name.string)) {
                fewest = @min(fewest orelse c.off_nax, c.off_nax);
            };
        }
    };
    return fewest orelse fewest_rows;
}

/// The routed experts a config declares.
const Experts = struct { num_experts: c_int = 0, hidden_size: c_int = 0, moe_intermediate_size: c_int = 0 };

pub fn experts(config_json: []const u8) !Experts {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const c = try std.json.parseFromSliceLeaky(struct { text_config: ?Experts = null }, arena.allocator(), config_json, .{ .ignore_unknown_fields = true });
    return c.text_config orelse std.json.parseFromSliceLeaky(Experts, arena.allocator(), config_json, .{ .ignore_unknown_fields = true });
}

pub fn claims(_: Str, config_json: Str) callconv(.c) abi.Claim {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const root = json_text.parseValue(arena.allocator(), config_json.slice()) catch return .no;
    return if (root == .object and root.object.contains("omlx_oqh")) .by_marker else .no;
}

threadlocal var why_buf: [256]u8 = undefined;

pub fn unsupported(comptime fmt: []const u8, args: anytype) Verdict {
    return .named(.unsupported, std.fmt.bufPrint(&why_buf, fmt, args) catch "an oQh pack this build does not read");
}

pub fn validate(_: Str, config_json: Str, _: *const abi.PackDir) callconv(.c) Verdict {
    if (!comptime builtin.os.tag.isDarwin()) return .refuse(.unsupported, "oQh, which needs Metal");
    const Config = struct {
        model_type: []const u8 = "",
        omlx_oqh: struct { version: u32 = 1, tensors: std.json.ArrayHashMap(struct { code: []const u8 = "" }) = .{} },
    };
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const c = std.json.parseFromSliceLeaky(Config, arena.allocator(), config_json.slice(), .{ .ignore_unknown_fields = true }) catch
        return .refuse(.failed, "oQh: the omlx_oqh block does not parse");
    if (c.omlx_oqh.version != 2) return unsupported("oQh version {d} (only version 2, trellis, loads)", .{c.omlx_oqh.version});
    if (!std.mem.startsWith(u8, c.model_type, "qwen4")) return unsupported("oQh on model type {s}", .{c.model_type});
    next: for (c.omlx_oqh.tensors.map.keys(), c.omlx_oqh.tensors.map.values()) |path, t| {
        for (codes) |known| if (std.mem.eql(u8, known.name, t.code)) continue :next;
        return unsupported("oQh code {s} at {s}", .{ t.code, path });
    }
    return .ok;
}
