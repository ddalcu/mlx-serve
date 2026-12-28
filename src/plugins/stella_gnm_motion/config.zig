//! Stella GNM motion's claims, bills, pack numbers and request fields, MLX-free: a `stella_gnm_motion` config.json
//! beside the flow weights (`model.safetensors`) and its ears (`wavlm.safetensors` or `qwen.safetensors`).

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "stella_gnm_motion",
    .kind = .media,
    .claims = &model_types,
};

pub const modality: abi.Modality = .motion;
pub const required_file = "model.safetensors";
pub const model_types = [_][]const u8{"stella_gnm_motion"};
pub const claims = sdk.mediaClaimsByType(&model_types);

/// A frame: head rotation (3), gaze (2), the pack's expression subset, then what the pack has of head translation
/// (tx, ty, tz) and body channels.
pub const head_dims = 5;
pub const trans_dims = 3;
pub const body_dims = 20;
/// Rate of the frontend's mel rows: a frame holds `mel_hz / fps` of them.
pub const mel_hz = 60;
pub const max_layers = 16;
const default_dilations = [max_layers]u32{ 1, 2, 4, 1, 2, 4, 1, 2, 1, 2, 4, 8, 1, 2, 4, 8 };
/// What a pack hears words with; its weights are `<name>.safetensors`.
pub const Ears = enum {
    wavlm,
    qwen,

    pub fn file(e: Ears) []const u8 {
        return switch (e) {
            inline else => |kind| @tagName(kind) ++ ".safetensors",
        };
    }
};
/// Affect values a request may pass: mode_sing, smile, brow_furrow, brow_raise, expr_energy, head_energy.
pub const max_affect = 6;

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const files = bill.files(dir, &.{ required_file, Ears.wavlm.file(), Ears.qwen.file() });
    if (comptime !@import("builtin").os.tag.isDarwin()) return files;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const buf = a.alloc(u8, 1 << 20) catch return files;
    var why: abi.Verdict = .{};
    const pack = parsePack(a, dir.readFile("config.json", buf, &why) orelse return files) catch return files;
    // The Neural Engine keeps its own copy at half precision: the ears' file is that already, the flow's is f32.
    return files + if (pack.onNeuralEngine()) dir.fileBytes(pack.ears.file()) + dir.fileBytes(required_file) / 2 else 0;
}

/// A long clip's whole peak: the weights, and the larger of the ears over their longest piece and the flow's [T, T] masks
/// at 30 fps. A live chunk is never billed.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m };
    const Audio = struct { samples: u64 = 0, sample_rate: u64 = 16000 };
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const audio = std.json.parseFromSliceLeaky(Audio, fba.allocator(), body.slice(), .{ .ignore_unknown_fields = true }) catch Audio{};
    const frames = @min(audio.samples, 1 << 30) * 30 / @max(audio.sample_rate, 1);
    return (600 << 20) + @max(1700 << 20, 32 * frames * frames);
}

/// The causal One-Euro filter's cutoffs (Hz) and speed gains per part of a frame: head rotation, gaze, the eye and
/// brow expression channels, the lower face's.
pub const OneEuro = struct {
    head_fc: f32,
    head_beta: f32,
    gaze_fc: f32,
    gaze_beta: f32,
    eye_fc: f32,
    eye_beta: f32,
    lower_fc: f32,
    lower_beta: f32,
    d_cutoff: f32,
};

pub const Pack = struct {
    /// Motion frames a second: 15 or 30.
    fps: u32 = 15,
    /// Frames attention reaches back, itself included.
    attn_window: u32 = 96,
    /// Each block's conv dilation; the first `layers` count.
    dilations: [max_layers]u32 = default_dilations,
    /// Scale of the starting noise on the head and gaze channels, and on the expression channels.
    temp_head: f32 = 1,
    temp_expr: f32 = 1,
    /// Output filter; null = frames leave as sampled.
    one_euro: ?OneEuro = null,
    lookahead: u32,
    layers: u32,
    heads: u32,
    motion_dim: u32,
    has_translation: bool = false,
    has_body: bool = false,
    ears: Ears = .wavlm,
    /// Values a frame keeps of what the ears hear.
    wavlm_dim: u32,
    affect_dim: u32,
    rho_head: f32 = 0,
    rho_expr: f32 = 0,
    /// Per motion dimension, length `motion_dim`.
    y_mean: []const f32,
    y_std: []const f32,
    /// Self then partner prosody.
    p_mean: [8]f32,
    p_std: [8]f32,

    /// Whether the Neural Engine's programs serve it: they are one shape, the 30 fps packs' that hear with Qwen.
    pub fn onNeuralEngine(p: Pack) bool {
        return p.ears == .qwen and p.fps == 30;
    }

    pub fn extraDims(p: Pack) usize {
        return @as(usize, if (p.has_translation) trans_dims else 0) + @as(usize, if (p.has_body) body_dims else 0);
    }

    pub fn deinit(p: Pack, a: std.mem.Allocator) void {
        a.free(p.y_mean);
        a.free(p.y_std);
    }
};

/// The pack's config.json. The 60 Hz, 64-bin mel is fixed; `subframes` rows of it make one of `fps` frames.
pub fn parsePack(a: std.mem.Allocator, json: []const u8) !Pack {
    const Json = struct {
        fps: u32 = 15,
        subframes: u32 = 4,
        attn_window: u32 = 96,
        dilations: ?[]const u32 = null,
        temp_head: f32 = 1,
        temp_expr: f32 = 1,
        one_euro: ?OneEuro = null,
        n_mels: u32,
        lookahead: u32,
        width: u32,
        layers: u32,
        heads: u32,
        motion_dim: u32,
        has_translation: bool = false,
        has_body: bool = false,
        ears: Ears = .wavlm,
        wavlm_dim: u32,
        affect_dim: u32,
        rho_head: f32 = 0,
        rho_expr: f32 = 0,
        exp_indices: []const u32,
        y_mean: []const f32,
        y_std: []const f32,
        p_mean: []const f32,
        p_std: []const f32,
    };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const j = std.json.parseFromSliceLeaky(Json, arena.allocator(), json, .{ .ignore_unknown_fields = true }) catch return error.BadPackConfig;
    // The mel stem has a stride for two or for four rows a frame.
    if ((j.subframes != 2 and j.subframes != 4) or j.fps != mel_hz / j.subframes or j.n_mels != 64) return error.BadPackConfig;
    if (j.layers == 0 or j.layers > max_layers or j.heads == 0 or j.width == 0 or j.width % j.heads != 0) return error.BadPackConfig;
    var dilations = default_dilations;
    if (j.dilations) |d| {
        if (d.len != j.layers) return error.BadPackConfig;
        for (d, dilations[0..d.len]) |v, *out| out.* = if (v >= 1 and v <= 64) v else return error.BadPackConfig;
    }
    if (j.attn_window == 0 or j.attn_window > 1 << 16) return error.BadPackConfig;
    for ([_]f32{ j.temp_head, j.temp_expr }) |v| if (!(v >= 0 and v <= 10)) return error.BadPackConfig;
    if (j.one_euro) |e| inline for (@typeInfo(OneEuro).@"struct".field_names) |name| {
        const v = @field(e, name);
        // A cutoff of zero stops the filter for good.
        if (!(std.math.isFinite(v) and (if (comptime std.mem.endsWith(u8, name, "beta")) v >= 0 else v > 0))) return error.BadPackConfig;
    };
    if (j.lookahead > 8 or j.affect_dim > max_affect or j.wavlm_dim == 0 or j.wavlm_dim % 2 != 0) return error.BadPackConfig;
    const extra_dims: usize = @as(usize, if (j.has_translation) trans_dims else 0) + @as(usize, if (j.has_body) body_dims else 0);
    if (j.motion_dim != j.exp_indices.len + head_dims + extra_dims or j.y_mean.len != j.motion_dim or j.y_std.len != j.motion_dim) return error.BadPackConfig;
    if (j.p_mean.len != 8 or j.p_std.len != 8) return error.BadPackConfig;
    for (j.p_std) |v| if (!(v > 0)) return error.BadPackConfig;
    if (!(j.rho_head >= 0 and j.rho_head < 1 and j.rho_expr >= 0 and j.rho_expr < 1)) return error.BadPackConfig;
    const mean = try a.dupe(f32, j.y_mean);
    errdefer a.free(mean);
    return .{
        .fps = j.fps,
        .attn_window = j.attn_window,
        .dilations = dilations,
        .temp_head = j.temp_head,
        .temp_expr = j.temp_expr,
        .one_euro = j.one_euro,
        .lookahead = j.lookahead,
        .layers = j.layers,
        .heads = j.heads,
        .motion_dim = j.motion_dim,
        .has_translation = j.has_translation,
        .has_body = j.has_body,
        .ears = j.ears,
        .wavlm_dim = j.wavlm_dim,
        .affect_dim = j.affect_dim,
        .rho_head = j.rho_head,
        .rho_expr = j.rho_expr,
        .y_mean = mean,
        .y_std = try a.dupe(f32, j.y_std),
        .p_mean = j.p_mean[0..8].*,
        .p_std = j.p_std[0..8].*,
    };
}

pub const max_session_id = 64;

/// One request's fields. The host builds the JSON from the route's query; this is where each is checked.
pub const Params = struct {
    session_buf: [max_session_id]u8 = undefined,
    session_len: u8 = 0,
    reset: bool = false,
    /// Emit every frame the audio covers, the lookahead past its end replicated.
    final: bool = false,
    cfg: f32 = 2.0,
    /// The expressions' noise, in place of the pack's `temp_expr`.
    temperature: ?f32 = null,
    steps: u32 = 6,
    sample_rate: u32 = 16000,
    affect: [max_affect]f32 = @splat(0),

    pub fn session(p: *const Params) []const u8 {
        return p.session_buf[0..p.session_len];
    }
};

/// The request's parameters, or the refusal's text.
pub fn parseParams(json: []const u8, affect_dim: u32) union(enum) { ok: Params, bad: [:0]const u8 } {
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), json, .{}) catch return .{ .bad = "motion: the parameters are not a JSON object" };
    if (v != .object) return .{ .bad = "motion: the parameters are not a JSON object" };
    var p: Params = .{};
    const o = v.object;
    if (o.get("session")) |s| {
        if (s != .string or s.string.len > max_session_id) return .{ .bad = "motion: 'session' is a string of at most 64 bytes" };
        @memcpy(p.session_buf[0..s.string.len], s.string);
        p.session_len = @intCast(s.string.len);
    }
    inline for (.{ "reset", "final" }) |name| if (o.get(name)) |b| {
        if (b != .bool) return .{ .bad = "motion: '" ++ name ++ "' is a boolean" };
        @field(p, name) = b.bool;
    };
    if (o.get("cfg")) |c| {
        p.cfg = number(c) orelse return .{ .bad = "motion: 'cfg' is a number" };
        if (!(p.cfg >= 0 and p.cfg <= 10)) return .{ .bad = "motion: 'cfg' is between 0 and 10" };
    }
    if (o.get("temperature")) |t| {
        p.temperature = number(t) orelse return .{ .bad = "motion: 'temperature' is a number" };
        if (!(p.temperature.? >= 0 and p.temperature.? <= 10)) return .{ .bad = "motion: 'temperature' is between 0 and 10" };
    }
    if (o.get("steps")) |s| {
        if (s != .integer or s.integer < 1 or s.integer > 32) return .{ .bad = "motion: 'steps' is a whole number from 1 to 32" };
        p.steps = @intCast(s.integer);
    }
    if (o.get("sample_rate")) |s| {
        if (s != .integer or (s.integer != 16000 and s.integer != 24000)) return .{ .bad = "motion: 'sample_rate' is 16000 or 24000" };
        p.sample_rate = @intCast(s.integer);
    }
    if (o.get("affect")) |x| {
        if (x != .array or x.array.items.len != affect_dim) return .{ .bad = "motion: 'affect' is one number per affect dimension of the model" };
        for (x.array.items, p.affect[0..affect_dim]) |item, *out| out.* = number(item) orelse return .{ .bad = "motion: 'affect' holds numbers" };
    }
    return .{ .ok = p };
}

fn number(v: std.json.Value) ?f32 {
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    return if (std.math.isFinite(x) and @abs(x) < 1e6) @floatCast(x) else null;
}

// ── tests ──

const testing = std.testing;

test "stella config: a long clip is billed at least what it was measured to peak at" {
    const bill_of = struct {
        fn at(body: []const u8) u64 {
            return billRequest(undefined, undefined, .of(body));
        }
    }.at;
    const mib = 1 << 20;
    try testing.expect(bill_of("{\"samples\":320000}") >= 1954 * mib);
    try testing.expect(bill_of("{\"samples\":4800000}") >= 2913 * mib);
    try testing.expectEqual(bill_of("{\"samples\":4800000}"), bill_of("{\"samples\":7200000,\"sample_rate\":24000}"));
    // Fields the plugin will refuse still get a bill.
    try testing.expectEqual(bill_of("{}"), bill_of("{\"samples\":99,\"sample_rate\":\"x\"}"));
    try testing.expectEqual(bill_of("{}"), bill_of("{\"samples\":99,\"sample_rate\":0}"));
}

test "stella config: a load is billed its files, and the Neural Engine's own copy of a pack it serves" {
    const rest =
        \\"n_mels":64,"lookahead":2,"width":16,"layers":2,"heads":2,"motion_dim":6,"wavlm_dim":8,"affect_dim":6,
        \\"exp_indices":[3],"y_mean":[0,0,0,0,0,0],"y_std":[1,1,1,1,1,1],"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1]}
    ;
    const copy: u64 = if (@import("builtin").os.tag.isDarwin()) 100 + 40 / 2 else 0;
    for ([_]struct { []const u8, []const u8, u64 }{
        .{ "{\"fps\":15,\"subframes\":4," ++ rest, "wavlm.safetensors", 140 },
        .{ "{\"fps\":30,\"subframes\":2," ++ rest, "wavlm.safetensors", 140 },
        .{ "{\"ears\":\"qwen\",\"fps\":15,\"subframes\":4," ++ rest, "qwen.safetensors", 140 },
        .{ "{\"ears\":\"qwen\",\"fps\":30,\"subframes\":2," ++ rest, "qwen.safetensors", 140 + copy },
    }) |c| {
        const mem: sdk.fixture.MemDir = .{ .files = &.{
            .{ .name = "config.json", .bytes = c[0] },
            .{ .name = "model.safetensors", .bytes = &@as([40]u8, @splat(0)) },
            .{ .name = c[1], .bytes = &@as([100]u8, @splat(0)) },
        } };
        const dir = mem.packDir();
        try testing.expectEqual(c[2], billLoad(&dir, &.{}));
    }
}

test "stella config: a request reads its fields and refuses the rest by name" {
    const ok = parseParams("{\"session\":\"a1\",\"reset\":true,\"cfg\":3,\"temperature\":0.5,\"steps\":8,\"sample_rate\":24000,\"affect\":[1,0,0,0,0.5,2]}", 6).ok;
    try testing.expectEqualStrings("a1", ok.session());
    try testing.expect(ok.reset and !ok.final and ok.cfg == 3 and ok.temperature.? == 0.5 and ok.steps == 8 and ok.sample_rate == 24000);
    try testing.expectEqual(@as(f32, 0.5), ok.affect[4]);
    const d = parseParams("{}", 6).ok;
    try testing.expect(d.cfg == 2 and d.temperature == null and d.steps == 6 and d.sample_rate == 16000 and d.session_len == 0 and d.affect[0] == 0);
    for ([_][]const u8{
        "[]",                                                   "{\"steps\":0}",        "{\"steps\":33}", "{\"cfg\":-1}",
        "{\"sample_rate\":22050}",                              "{\"affect\":[1,2]}",   "{\"reset\":1}",  "{\"session\":5}",
        "{\"session\":\"" ++ @as([65]u8, @splat('x')) ++ "\"}", "{\"temperature\":11}",
    }) |bad| try testing.expect(parseParams(bad, 6) == .bad);
}

test "stella config: a pack's numbers, and a geometry this plugin does not serve is refused" {
    const good =
        \\{"fps":15,"subframes":4,"n_mels":64,"lookahead":2,"width":16,"layers":2,"heads":2,"motion_dim":6,
        \\"wavlm_dim":8,"affect_dim":6,"exp_indices":[3],"y_mean":[0,0,0,0,0,0],"y_std":[1,1,1,1,1,1],
        \\"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1]}
    ;
    const p = try parsePack(testing.allocator, good);
    defer p.deinit(testing.allocator);
    try testing.expect(p.motion_dim == 6 and p.rho_head == 0 and p.lookahead == 2);
    try testing.expect(p.fps == 15 and p.attn_window == 96 and p.temp_head == 1 and p.temp_expr == 1 and p.one_euro == null);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, p.dilations[0..p.layers]);
    try testing.expectError(error.BadPackConfig, parsePack(testing.allocator, "{}"));

    const euro = "\"one_euro\":{\"head_fc\":1,\"head_beta\":0.6,\"gaze_fc\":0.8,\"gaze_beta\":0.8,\"eye_fc\":2.5," ++
        "\"eye_beta\":0.4,\"lower_fc\":7.5,\"lower_beta\":1.2,\"d_cutoff\":1}";
    const fast = try std.mem.replaceOwned(u8, testing.allocator, good, "\"fps\":15,\"subframes\":4", "\"fps\":30,\"subframes\":2," ++
        "\"attn_window\":192,\"dilations\":[4,8],\"temp_head\":0.7,\"temp_expr\":0.9," ++ euro);
    defer testing.allocator.free(fast);
    const q = try parsePack(testing.allocator, fast);
    defer q.deinit(testing.allocator);
    try testing.expect(q.fps == 30 and q.attn_window == 192 and q.temp_head == 0.7 and q.temp_expr == 0.9);
    try testing.expectEqualSlices(u32, &.{ 4, 8 }, q.dilations[0..q.layers]);
    try testing.expect(q.one_euro.?.lower_fc == 7.5 and q.one_euro.?.d_cutoff == 1);

    // Channels past the expressions: 3 of head translation, 20 of body, as the pack declares them.
    for ([_]struct { []const u8, usize }{
        .{ "\"has_translation\":true", 3 },
        .{ "\"has_body\":true", 20 },
        .{ "\"has_translation\":true,\"has_body\":true", 23 },
    }) |case| {
        const stat: [29]f32 = @splat(1);
        for ([_]usize{ 6 + case[1], 7 + case[1] }) |dim| {
            const wide = try std.fmt.allocPrint(testing.allocator,
                \\{{"fps":15,"subframes":4,"n_mels":64,"lookahead":2,"width":16,"layers":2,"heads":2,"motion_dim":{d},{s},
                \\"wavlm_dim":8,"affect_dim":6,"exp_indices":[3],"y_mean":{f},"y_std":{f},
                \\"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1]}}
            , .{ dim, case[0], std.json.fmt(stat[0..@min(dim, 29)], .{}), std.json.fmt(stat[0..@min(dim, 29)], .{}) });
            defer testing.allocator.free(wide);
            if (dim != 6 + case[1]) {
                try testing.expectError(error.BadPackConfig, parsePack(testing.allocator, wide));
                continue;
            }
            const w = try parsePack(testing.allocator, wide);
            defer w.deinit(testing.allocator);
            try testing.expectEqual(case[1], w.extraDims());
        }
    }

    // A rate that is not 60 Hz mel, one dilation too few, a window of nothing, a filter that cannot run.
    for ([_][2][]const u8{
        .{ "\"fps\":30", "\"fps\":25" },
        .{ "\"subframes\":2", "\"subframes\":4" },
        .{ "\"dilations\":[4,8]", "\"dilations\":[4]" },
        .{ "\"attn_window\":192", "\"attn_window\":0" },
        .{ "\"affect_dim\":6", "\"affect_dim\":8" },
        .{ "\"temp_head\":0.7", "\"temp_head\":-1" },
        .{ "\"eye_fc\":2.5", "\"eye_fc\":0" },
    }) |edit| {
        const bad = try std.mem.replaceOwned(u8, testing.allocator, fast, edit[0], edit[1]);
        defer testing.allocator.free(bad);
        try testing.expectError(error.BadPackConfig, parsePack(testing.allocator, bad));
    }
}
