//! Stable Audio 3's claims, caps, bills and request fields: MLX-free (discovery and admission run them with no
//! device). Minimal table for the media driver's first adopter; the backend's own port extends it.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const w8a8_bill = @import("../../sdk/blocks/dit/w8a8_bill.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "stable_audio3",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"stabilityai/stable-audio-3-small"},
};

pub const modality: abi.Modality = .audio;
pub const required_file = "t5gemma-b-b-ul2/model.safetensors";

pub const model_types = [_][]const u8{"stable_audio3"};

pub const DEFAULT_STEPS: u32 = 8;
pub const MAX_STEPS: u32 = 50;
/// The small models' longest generation (the paper's limit for Small).
pub const MAX_SECONDS: f32 = 120;

/// By type when a config.json names it; by marker for the repo as Stability publishes it (no config.json,
/// stable-audio-tools' `model_config.json` with a T5Gemma conditioner).
pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    if (std.mem.eql(u8, model_type.slice(), model_types[0])) return .by_type;
    if (model_type.len == 0 and isStabilityRepo(dir)) return .by_marker;
    return .no;
}

fn isStabilityRepo(dir: *const abi.PackDir) bool {
    var buf: [1 << 20]u8 = undefined;
    var why: abi.Verdict = .{};
    const bytes = dir.readFile("model_config.json", &buf, &why) orelse return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes, .{}) catch return false;
    if (v != .object) return false;
    const mt = v.object.get("model_type") orelse return false;
    if (mt != .string or !std.mem.eql(u8, mt.string, "diffusion_cond_inpaint")) return false;
    var cur = v;
    for ([_][]const u8{ "model", "conditioning", "configs" }) |k| {
        if (cur != .object) return false;
        cur = cur.object.get(k) orelse return false;
    }
    if (cur != .array) return false;
    for (cur.array.items) |c| {
        if (c != .object) continue;
        const t = c.object.get("type") orelse continue;
        if (t == .string and std.mem.eql(u8, t.string, "t5gemma")) return true;
    }
    return false;
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .sound = true } };
}

/// The DiT linears `--w8a8` converts, under `model.model.transformer.layers.N.` (the engine's `Lin` order).
pub const w8a8_linears = [_][]const u8{ "self_attn.to_qkv", "self_attn.to_out", "cross_attn.to_q", "cross_attn.to_out", "ff.ff.0.proj", "ff.ff.2" };
const dit_layers = "model.model.transformer.layers.";
const dit_shard = "model.safetensors";

fn isConverted(key: []const u8) bool {
    if (!std.mem.startsWith(u8, key, dit_layers)) return false;
    var rest = key[dit_layers.len..];
    const digits = std.mem.indexOfNone(u8, rest, "0123456789") orelse return false;
    if (digits == 0 or rest[digits] != '.') return false;
    rest = rest[digits + 1 ..];
    inline for (w8a8_linears) |lin| if (std.mem.eql(u8, rest, lin ++ ".weight")) return true;
    return false;
}

/// Bytes `--w8a8` takes off a shard (its JSON `header`): a converted linear [n, k] is int8 plus one f32 scale per row.
pub fn w8a8Saving(a: std.mem.Allocator, header: []const u8) u64 {
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return 0;
    if (h != .object) return 0;
    var saved: u64 = 0;
    var it = h.object.iterator();
    while (it.next()) |e| {
        if (!isConverted(e.key_ptr.*) or e.value_ptr.* != .object) continue;
        const o = e.value_ptr.object;
        const dt = o.get("dtype") orelse continue;
        const sh = o.get("shape") orelse continue;
        if (dt != .string or sh != .array or sh.array.items.len != 2) continue;
        const width: u64 = if (std.mem.eql(u8, dt.string, "F32")) 4 else if (std.mem.eql(u8, dt.string, "BF16") or std.mem.eql(u8, dt.string, "F16")) 2 else continue;
        if (sh.array.items[0] != .integer or sh.array.items[1] != .integer) continue;
        const n: u64 = @intCast(sh.array.items[0].integer);
        const k: u64 = @intCast(sh.array.items[1].integer);
        if (!w8a8_bill.shapeEligible(@intCast(k), @intCast(n))) continue;
        saved += n * k * width - (n * k + 4 * n);
    }
    return saved;
}

/// The safetensors at the root and one folder down, the DiT's linears at their int8 copies under `--w8a8`.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    const sum = bill.safetensorsIn(dir, "");
    if (!m.w8a8) return sum;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const hdr = arena.allocator().alloc(u8, 16 << 20) catch return sum;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(dit_shard), hdr.ptr, hdr.len, &len).isOk()) return sum;
    return sum -| w8a8Saving(arena.allocator(), hdr[0..len]);
}

/// A request holds no more than the load's working set.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = dir;
    _ = m;
    _ = body;
    return 0;
}

/// A job's fields: the prompt and the numbers, each bad one refused by name.
pub const Body = struct {
    prompt: []const u8,
    seconds: f32 = 10,
    steps: u32 = DEFAULT_STEPS,
    seed: u64 = 42,

    /// `a` owns the strings. The prompt is read the way the legacy endpoint read it (the first `"prompt"` string,
    /// unescaped by hand), the numbers as real JSON: a negative, fractional or quoted number is refused by name.
    pub fn parse(a: std.mem.Allocator, json: []const u8) union(enum) { ok: Body, bad: abi.Verdict } {
        const raw = rawString(json, "prompt") orelse return .{ .bad = bad("missing 'prompt' (a description of the sound)") };
        const prompt = unescape(a, raw) catch return .{ .bad = bad("invalid JSON body") };
        if (prompt.len == 0) return .{ .bad = bad("empty 'prompt'") };
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return .{ .bad = bad("invalid JSON body") };
        if (v != .object) return .{ .bad = bad("invalid JSON body") };
        const o = v.object;
        var b = Body{ .prompt = prompt };
        if (o.get("duration_seconds")) |x| {
            const d: f64 = switch (x) {
                .integer => |i| @floatFromInt(i),
                .float => |f| f,
                else => return .{ .bad = bad_seconds },
            };
            if (!(d > 0 and d <= MAX_SECONDS)) return .{ .bad = bad_seconds };
            b.seconds = @floatCast(d);
        }
        if (o.get("steps")) |x| {
            const n = wholeNumber(x) orelse return .{ .bad = bad_steps };
            if (n < 1 or n > MAX_STEPS) return .{ .bad = bad_steps };
            b.steps = @intCast(n);
        }
        if (o.get("seed")) |x| {
            const n = wholeNumber(x) orelse return .{ .bad = bad_seed };
            if (n < 0) return .{ .bad = bad_seed };
            b.seed = @intCast(n);
        }
        return .{ .ok = b };
    }

    fn bad(comptime why: []const u8) abi.Verdict {
        return abi.Verdict.refuse(.unsupported, why);
    }
    const bad_seconds = bad("'duration_seconds' must be a number in (0,120]");
    const bad_steps = bad("'steps' must be an integer in [1,50]");
    const bad_seed = bad("'seed' must be a non-negative integer");
};

/// The raw (still escaped) value of the first `"key": "..."` in `body`.
fn rawString(body: []const u8, key: []const u8) ?[]const u8 {
    var pat_buf: [64]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\"", .{key}) catch return null;
    var i = (std.mem.indexOf(u8, body, pat) orelse return null) + pat.len;
    while (i < body.len and (body[i] == ' ' or body[i] == ':' or body[i] == '\t')) i += 1;
    if (i >= body.len or body[i] != '"') return null;
    i += 1;
    const start = i;
    while (i < body.len) : (i += 1) {
        if (body[i] == '\\') {
            i += 1;
            continue;
        }
        if (body[i] == '"') return body[start..i];
    }
    return null;
}

/// JSON string escapes, one `\uXXXX` at a time (the legacy endpoint's reading).
fn unescape(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] != '\\') {
            try out.append(a, raw[i]);
            continue;
        }
        i += 1;
        if (i >= raw.len) break;
        switch (raw[i]) {
            'n' => try out.append(a, '\n'),
            't' => try out.append(a, '\t'),
            'r' => try out.append(a, '\r'),
            'u' => if (i + 4 < raw.len) {
                const cp = std.fmt.parseInt(u21, raw[i + 1 .. i + 5], 16) catch 0;
                var bb: [4]u8 = undefined;
                try out.appendSlice(a, bb[0 .. std.unicode.utf8Encode(cp, &bb) catch 0]);
                i += 4;
            },
            else => try out.append(a, raw[i]),
        }
    }
    return out.items;
}

/// An integer, or a float with no fractional part; null for anything else.
fn wholeNumber(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (@trunc(f) == f and @abs(f) < 9e18) @intFromFloat(f) else null,
        else => null,
    };
}

// ── tests ──

const testing = std.testing;

test "stable_audio3 body: defaults, real JSON numbers, and every bad field refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = Body.parse(a, "{\"prompt\":\"rain\"}").ok;
    try testing.expectEqualStrings("rain", d.prompt);
    try testing.expect(d.seconds == 10 and d.steps == DEFAULT_STEPS and d.seed == 42);
    const n = Body.parse(a, "{\"prompt\":\"r\",\"duration_seconds\":1.5e1,\"steps\":8.0,\"seed\":7}").ok;
    try testing.expect(n.seconds == 15 and n.steps == 8 and n.seed == 7);
    const cases = [_][2][]const u8{
        .{ "{}", "missing 'prompt'" },                                             .{ "not json", "missing 'prompt'" },
        .{ "{\"prompt\":", "missing 'prompt'" },                                   .{ "{\"prompt\":\"r\",}", "JSON" },
        .{ "{\"prompt\":\"\"}", "empty 'prompt'" },                                .{ "{\"prompt\":\"r\",\"duration_seconds\":0}", "duration_seconds" },
        .{ "{\"prompt\":\"r\",\"duration_seconds\":\"10\"}", "duration_seconds" }, .{ "{\"prompt\":\"r\",\"steps\":51}", "steps" },
        .{ "{\"prompt\":\"r\",\"steps\":4.9}", "steps" },                          .{ "{\"prompt\":\"r\",\"seed\":-1}", "seed" },
    };
    for (cases) |c| {
        const v = Body.parse(a, c[0]).bad;
        try testing.expect(v.code == .unsupported and std.mem.indexOf(u8, v.why.slice(), c[1]) != null);
    }
}

test "stable_audio3 bill: --w8a8 takes the converted DiT linears from f32 to int8 plus a scale per row, nothing else" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const hdr =
        \\{"model.model.transformer.layers.3.self_attn.to_qkv.weight":{"dtype":"F32","shape":[3072,1024],"data_offsets":[0,1]},
        \\"model.model.transformer.layers.12.ff.ff.2.weight":{"dtype":"BF16","shape":[1024,4096],"data_offsets":[0,1]},
        \\"model.model.transformer.layers.3.cross_attn.to_kv.weight":{"dtype":"F32","shape":[2048,1024],"data_offsets":[0,1]},
        \\"model.model.transformer.layers.3.ff.ff.0.proj.bias":{"dtype":"F32","shape":[8192],"data_offsets":[0,1]},
        \\"model.model.transformer.layers.3.cross_attn.to_q.weight":{"dtype":"F32","shape":[1000,1024],"data_offsets":[0,1]},
        \\"pretransform.model.decoder.layers.3.transformers.0.self_attn.to_qkv.weight":{"dtype":"F32","shape":[3840,768],"data_offsets":[0,1]}}
    ;
    const want = (3072 * 1024 * 4 - (3072 * 1024 + 4 * 3072)) + (1024 * 4096 * 2 - (1024 * 4096 + 4 * 1024));
    try testing.expectEqual(@as(u64, want), w8a8Saving(arena.allocator(), hdr));
}
