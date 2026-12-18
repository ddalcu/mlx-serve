//! The streamed weight source: routed experts read from SSD into slot rows, for a trunk whose MoE reads them through
//! `Routed`. The stream is `streamed/expert.zig` (slot pools, the residency policy, the read pool in `streamed/csrc/`);
//! the in-tree source is a standard MLX pack's affine or MXFP4 experts as downloaded (`openPack`,
//! `streamed/mlx_pack.zig`). A plugin's own bank format streams over the same stream (the kit ships it). macOS only:
//! elsewhere opening refuses by name.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const plugin_abi = @import("../../abi/plugin.zig");

/// The stream reads into Metal buffers and waits on MTLSharedEvents: built on macOS only.
pub const built = @import("builtin").os.tag == .macos;
/// The expert stream every source builds on: its contract, policy, read pool and slot rows.
pub const expert = @import("streamed/expert.zig");
const mlx_pack = @import("streamed/mlx_pack.zig");

const routed = @import("routed.zig");
pub const Proj = routed.Proj;
pub const Banks = routed.Banks;
pub const Fetched = routed.Fetched;
pub const max_call_ids = routed.max_call_ids;
pub const Routed = routed.Routed;

/// The prefill shed's bounds (`stream_shed`): `div` the shed divisor — a prompt pass's routed layers past the
/// pinned ones keep `ceil(rows / div)` slot rows (2 halves the cache, under 2 sheds nothing) — and `pin_layers`
/// the count of leading routed layers kept whole (1 keeps layer 0's experts resident through the prompt pass).
pub const Shed = mlx_pack.Shed;

/// The per-model `stream_experts` setting: on (a quarter of each routed layer's experts in slot rows), or the slot
/// rows per layer.
pub const Setting = union(enum) {
    on,
    rows: u32,

    /// `true` or a row count as JSON; null for anything else (`false` included).
    pub fn of(v: std.json.Value) ?Setting {
        return switch (v) {
            .bool => |b| if (b) .on else null,
            .integer => |n| if (n > 0 and n <= std.math.maxInt(u32)) .{ .rows = @intCast(n) } else null,
            else => null,
        };
    }

    /// The settings a load reads once (`stream_experts`, `stream_shed`); null when `stream_experts` is off or
    /// absent. `stream_shed` is a divisor (`2`) or `{ "div": N, "pin_layers": K }`.
    pub fn parse(settings_json: []const u8) ?Parsed {
        if (settings_json.len == 0) return null;
        const parsed = std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, settings_json, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        return .{
            .setting = of(parsed.value.object.get("stream_experts") orelse return null) orelse return null,
            .shed = shedOf(parsed.value.object.get("stream_shed")),
        };
    }

    /// `stream_shed` as JSON: a divisor (`2` pins layer 0, the default) or `{ "div": N, "pin_layers": K }`; `.{}`
    /// (the control) for anything else.
    fn shedOf(v: ?std.json.Value) Shed {
        const x = v orelse return .{};
        return switch (x) {
            .integer => |n| if (n > 0 and n <= std.math.maxInt(u32)) .{ .div = @intCast(n) } else .{},
            .object => |o| blk: {
                const d = switch (o.get("div") orelse break :blk .{}) {
                    .integer => |n| if (n > 0 and n <= std.math.maxInt(u32)) n else break :blk .{},
                    else => break :blk .{},
                };
                var s: Shed = .{ .div = @intCast(d) };
                if (o.get("pin_layers")) |pv| switch (pv) {
                    .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) {
                        s.pin_layers = @intCast(n);
                    },
                    else => {},
                };
                break :blk s;
            },
            else => .{},
        };
    }

    /// Slot rows per routed layer of `n_experts`.
    pub fn slotRows(s: Setting, n_experts: u32) u32 {
        return switch (s) {
            .on => @max(1, n_experts / 4),
            .rows => |n| @min(n, n_experts),
        };
    }
};

/// `Setting.parse`'s result: the stream's `stream_experts` mode and the `stream_shed` bounds (`.{}`: no shed).
pub const Parsed = struct {
    setting: Setting,
    shed: Shed = .{},
};

/// Whether pack tensor `key` is a routed expert's (a part `openPack` streams).
pub fn expertTensor(key: []const u8) bool {
    return mlx_pack.routedOf(key) != null;
}

pub const Streamed = struct {
    const Pack = if (built) mlx_pack.AnySource else void;

    src: Pack,

    /// The routed experts of the MLX pack in `dir` (`switch_mlp` stacked or one tensor per expert, affine or MXFP4),
    /// `rows` slot rows per layer (null: every expert), slot arrays on GPU stream `s` (a CPU stream would read slot
    /// rows before their reads land), `shed` the prefill shed's bounds (`stream_shed`; `.{}` is the control).
    pub fn openPack(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, rows: ?u32, shed: Shed) !Streamed {
        if (comptime !built) return error.StreamedWeightsUnsupported;
        if (!mlx.streamIsGpu(s)) return error.StreamedNeedsGpuStream;
        return .{ .src = try Pack.open(a, dir, s, rows, shed) };
    }

    /// The load's pack with its routed experts (`n_experts` a layer) streamed when its settings ask for it
    /// (`stream_experts`); null = they stay in memory. Each layer binds through `moe.bindStreamed`.
    pub fn forLoad(a: std.mem.Allocator, ctx: *const plugin_abi.LoadCtx, n_experts: u32, s: mlx.mlx_stream) !?Streamed {
        const st = Setting.parse(ctx.settings_json.slice()) orelse return null;
        return try openPack(a, ctx.model_dir.slice(), s, st.setting.slotRows(n_experts), st.shed);
    }

    /// What streaming the MLX pack in `dir` takes off its bill and puts on it: the routed experts' bytes in the pack,
    /// and the slot rows a stream with `rows` per layer (null: every expert) holds.
    /// The pack's routed expert bytes and what `s`'s slot rows hold, at the bank's own expert count (a plugin's
    /// adapted config may name none).
    pub fn packBytes(a: std.mem.Allocator, dir: []const u8, s: Setting) !struct { experts: u64, slots: u64 } {
        if (comptime !built) return error.StreamedWeightsUnsupported;
        var b = try mlx_pack.AnyBank.open(a, dir);
        defer b.deinit();
        return switch (b) {
            inline else => |x| .{ .experts = x.expert_bytes, .slots = x.slotBytes(s.slotRows(x.n_experts)) },
        };
    }

    pub fn close(self: *Streamed) void {
        if (comptime built) self.src.deinit();
    }

    /// The pack's routed layer whose tensors sit under `prefix` (`<...>.layers.<i>.mlp`); null when it has none.
    pub fn layerOf(self: *const Streamed, prefix: []const u8) ?u32 {
        if (comptime !built) return null;
        return self.src.layerOf(prefix);
    }

    pub fn routedSource(self: *Streamed) Routed {
        if (comptime !built) unreachable;
        return switch (self.src) {
            inline else => |x| routedOf(@TypeOf(x.*), x),
        };
    }

    fn routedOf(comptime P: type, source: *P) Routed {
        const C = struct {
            fn fetch(ctx: *anyopaque, layer: u32, ids: []const u16, _: []const f32) routed.Ret(Fetched) {
                return .of(fetchOf(ctx, layer, ids));
            }
            fn fetchOf(ctx: *anyopaque, layer: u32, ids: []const u16) !Fetched {
                const src: *P = @ptrCast(@alignCast(ctx));
                const got = try src.fetch(layer, ids);
                var banks: [3]?Banks = @splat(null);
                for (got.banks, &banks) |b, *o| if (b) |x| {
                    o.* = .{ .gate = proj(x.gate), .up = proj(x.up), .down = proj(x.down) };
                };
                return .{ .kind = got.kind, .row = got.row, .banks = banks };
            }
            fn proj(p: anytype) Proj {
                return .{ .w = p.w, .scales = p.scales, .biases = p.biases };
            }
            fn settle(ctx: *anyopaque) routed.Ret(void) {
                const src: *P = @ptrCast(@alignCast(ctx));
                return .of(src.settle());
            }
            fn phase(ctx: *anyopaque, prompt: bool) routed.Ret(void) {
                const src: *P = @ptrCast(@alignCast(ctx));
                return .of(src.phase(prompt));
            }
        };
        var r: Routed = .{ .ctx = source, .math = .{ .trunk = C.fetch }, .settle_fn = C.settle, .decode_ids = mlx_pack.max_route_ids };
        // The shed alone runs phase changes on this source: without it a bank keeps its decode layout through
        // prompts too, as before.
        if (source.stream.shed.div >= 2) r.phase_fn = C.phase;
        return r;
    }
};

// ── tests ──

test "streamed: the stream_experts setting is true or a row count, a quarter of the experts when true" {
    try std.testing.expectEqual(@as(Setting, .on), Setting.parse("{\"lm_head_mxfp8\":false,\"stream_experts\":true}").?.setting);
    try std.testing.expectEqual(@as(Setting, .{ .rows = 24 }), Setting.parse("{\"stream_experts\":24}").?.setting);
    for ([_][]const u8{ "", "{}", "{\"stream_experts\":false}", "{\"stream_experts\":0}", "{\"stream_experts\":\"yes\"}", "[1]" }) |j|
        try std.testing.expectEqual(@as(?Parsed, null), Setting.parse(j));
    try std.testing.expectEqual(@as(u32, 64), (Setting{ .on = {} }).slotRows(256));
    try std.testing.expectEqual(@as(u32, 1), (Setting{ .on = {} }).slotRows(2));
    try std.testing.expectEqual(@as(u32, 8), (Setting{ .rows = 300 }).slotRows(8));
    const div2 = Setting.parse("{\"stream_experts\":true,\"stream_shed\":2}").?;
    try std.testing.expectEqual(@as(u32, 2), div2.shed.div);
    try std.testing.expectEqual(@as(u32, 1), div2.shed.pin_layers);
    const obj = Setting.parse("{\"stream_experts\":true,\"stream_shed\":{\"div\":3,\"pin_layers\":2}}").?;
    try std.testing.expectEqual(@as(u32, 3), obj.shed.div);
    try std.testing.expectEqual(@as(u32, 2), obj.shed.pin_layers);
    try std.testing.expectEqual(Shed{}, Setting.parse("{\"stream_experts\":true}").?.shed);
    try std.testing.expectEqual(Shed{}, Setting.parse("{\"stream_experts\":true,\"stream_shed\":0}").?.shed);
    try std.testing.expectEqual(Shed{}, Setting.parse("{\"stream_experts\":true,\"stream_shed\":{\"pin_layers\":2}}").?.shed);
}
