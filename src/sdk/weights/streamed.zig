//! The streamed weight source: routed experts read from SSD into slot rows, for a trunk whose MoE reads them through
//! `Routed`. The stream is `streamed/expert.zig` (slot pools, the residency policy, the read pool in `streamed/csrc/`);
//! the in-tree source is a standard MLX pack's affine or MXFP4 experts as downloaded (`openPack`,
//! `streamed/mlx_pack.zig`). A plugin's own bank format streams over the same stream (the kit ships it). macOS only:
//! elsewhere opening refuses by name.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const bases_run = @import("../bases/run.zig");
const err_name = @import("../util/err_name.zig");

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

    /// The setting in a load's settings JSON (`stream_experts`); null when off or absent.
    pub fn parse(settings_json: []const u8) ?Setting {
        if (settings_json.len == 0) return null;
        const parsed = std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, settings_json, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        return of(parsed.value.object.get("stream_experts") orelse return null);
    }

    /// Slot rows per routed layer of `n_experts`.
    pub fn slotRows(s: Setting, n_experts: u32) u32 {
        return switch (s) {
            .on => @max(1, n_experts / 4),
            .rows => |n| @min(n, n_experts),
        };
    }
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
    /// rows before their reads land). `enable_lookahead` enables scatter next-layer lookahead for trunks that pass
    /// `next-layer router scores`. `double_buffer` allocates a second transient window on packs wider than
    /// `max_route_ids` so callers using `prefetch_fn` overlap next-group SSD reads behind GPU compute.
    pub fn openPack(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, rows: ?u32, enable_lookahead: bool, double_buffer: bool) !Streamed {
        if (comptime !built) return error.StreamedWeightsUnsupported;
        if (!mlx.streamIsGpu(s)) return error.StreamedNeedsGpuStream;
        return .{ .src = try Pack.open(a, dir, s, rows, enable_lookahead, double_buffer) };
    }

    pub fn forWorker(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, lo: u32, hi: u32, budget: u64) !?Streamed {
        if (comptime !built) return error.StreamedWeightsUnsupported;
        if (!mlx.streamIsGpu(s)) return error.StreamedNeedsGpuStream;
        return .{ .src = try Pack.openWorker(a, dir, s, lo, hi, budget) orelse return null };
    }

    pub fn workerBytes(self: *const Streamed) struct { experts: u64, cache: u64, rows: u32 } {
        if (comptime !built) unreachable;
        return switch (self.src) {
            inline else => |x| .{ .experts = x.bank.expert_bytes, .cache = x.bank.slotBytes(x.rows[0], false), .rows = x.rows[0] },
        };
    }

    /// The load's pack with its routed experts (`n_experts` a layer) streamed when its settings ask for it
    /// (`stream_experts`); null = they stay in memory. Each layer binds through `moe.bindStreamed`.
    pub fn forLoad(a: std.mem.Allocator, ctx: *const plugin_abi.LoadCtx, n_experts: u32, s: mlx.mlx_stream) !?Streamed {
        const st = Setting.parse(ctx.settings_json.slice()) orelse return null;
        return try openPack(a, ctx.model_dir.slice(), s, st.slotRows(n_experts), false, ctx.parsed.caps.experts_stream_prefetch);
    }

    /// What streaming the MLX pack in `dir` takes off its bill and puts on it: the routed experts' bytes in the pack,
    /// and the slot rows a stream with `rows` per layer (null: every expert) holds.
    /// The pack's routed expert bytes and what `s`'s slot rows hold, at the bank's own expert count (a plugin's
    /// adapted config may name none).
    pub fn packBytes(a: std.mem.Allocator, dir: []const u8, s: Setting, double_buffer: bool) !struct { experts: u64, slots: u64 } {
        if (comptime !built) return error.StreamedWeightsUnsupported;
        var b = try mlx_pack.AnyBank.open(a, dir);
        defer b.deinit();
        return switch (b) {
            inline else => |x| .{ .experts = x.expert_bytes, .slots = x.slotBytes(s.slotRows(x.n_experts), double_buffer) },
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
            fn fetch(ctx: *anyopaque, layer: u32, ids: []const u16, scores: []const f32) routed.Ret(Fetched) {
                return .of(fetchOf(ctx, layer, ids, scores));
            }
            fn fetchOf(ctx: *anyopaque, layer: u32, ids: []const u16, scores: []const f32) !Fetched {
                const src: *P = @ptrCast(@alignCast(ctx));
                const got = try src.fetch(layer, ids, scores);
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
            fn prefetch(ctx: *anyopaque, layer: u32, ids: []const u16) routed.Ret(void) {
                const src: *P = @ptrCast(@alignCast(ctx));
                return .of(src.prefetch(layer, ids));
            }
        };
        return .{
            .ctx = source,
            .math = .{ .trunk = C.fetch },
            .settle_fn = C.settle,
            .prefetch_fn = if (source.stream.wide_depth >= 2) C.prefetch else null,
            .decode_ids = mlx_pack.max_route_ids,
            .lookahead = source.stream.selector != null,
        };
    }
};

/// Materializes every non-null array in `groups` and settles `r` so the next `fetch()` cannot overwrite still-unevaluated slot buffers.
pub fn evalAndSettle(r: Routed, groups: []const []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (groups) |slice| for (slice) |a| if (a.ctx != null) {
        try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
        count += 1;
    };
    if (count > 0) try mlx.check(mlx.mlx_eval(vec));
    try r.settle();
}

/// Evaluates every live output in `out` and settles `r` so the next forward cannot overwrite still-unevaluated slot buffers.
pub fn settleOut(r: Routed, f: *const plugin_abi.Forward, out: *plugin_abi.ForwardOut) plugin_abi.Verdict {
    comptime std.debug.assert(@sizeOf(plugin_abi.Array) == @sizeOf(mlx.mlx_array) and @alignOf(plugin_abi.Array) == @alignOf(mlx.mlx_array) and @offsetOf(plugin_abi.Array, "ctx") == @offsetOf(mlx.mlx_array, "ctx"));
    const fixed = [_]mlx.mlx_array{ .{ .ctx = out.logits.ctx }, .{ .ctx = out.hidden.ctx } };
    const cap: []const mlx.mlx_array = if (out.captured) |c| @as([*]const mlx.mlx_array, @ptrCast(c))[0..f.capture_layers.len] else &.{};
    evalAndSettle(r, &.{ &fixed, cap }) catch |e| {
        bases_run.clearForwardOut(out, f.capture_layers.len);
        const last = err_name.last();
        return plugin_abi.Verdict.named(.failed, if (e == error.EngineFailed and last.len > 0) last else @errorName(e));
    };
    return .ok;
}

// ── tests ──

test "streamed: the stream_experts setting is true or a row count, a quarter of the experts when true" {
    try std.testing.expectEqual(@as(?Setting, .on), Setting.parse("{\"lm_head_mxfp8\":false,\"stream_experts\":true}"));
    try std.testing.expectEqual(@as(?Setting, .{ .rows = 24 }), Setting.parse("{\"stream_experts\":24}"));
    for ([_][]const u8{ "", "{}", "{\"stream_experts\":false}", "{\"stream_experts\":0}", "{\"stream_experts\":\"yes\"}", "[1]" }) |j|
        try std.testing.expectEqual(@as(?Setting, null), Setting.parse(j));
    try std.testing.expectEqual(@as(u32, 64), (Setting{ .on = {} }).slotRows(256));
    try std.testing.expectEqual(@as(u32, 1), (Setting{ .on = {} }).slotRows(2));
    try std.testing.expectEqual(@as(u32, 8), (Setting{ .rows = 300 }).slotRows(8));
}

test "streamed: settleOut evaluates outputs, settles routed slots, and clears ForwardOut on settle failure" {
    // Bar: lazy outputs are materialized before settle runs; a failing settle clears ForwardOut and surfaces the error name.
    const State = struct {
        var settled: usize = 0;
        var fail: bool = false;
        var eval_before_settle: bool = false;
        var watched: mlx.mlx_array = .{ .ctx = null };
        fn fetch(_: *anyopaque, _: u32, _: []const u16, _: []const f32) routed.Ret(Fetched) {
            return .of(error.StreamedLayerMissing);
        }
        fn settle(_: *anyopaque) routed.Ret(void) {
            settled += 1;
            eval_before_settle = watched.ctx != null and mlx.arrayIsAvailable(watched);
            return if (fail) .of(error.StreamedPackIo) else .of({});
        }
    };
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const a = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(a);
    const b = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(b);
    var lazy = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&lazy, a, b, cpu));
    var dummy: u8 = 0;
    const r: Routed = .{ .ctx = &dummy, .math = .{ .trunk = State.fetch }, .settle_fn = State.settle };
    const caps = [_]u32{0};
    const f: plugin_abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .{}, .capture_layers = .of(&caps) };
    var cap_buf: [1]plugin_abi.Array = .{.{ .ctx = mlx.mlx_array_new_float(3.0).ctx }};
    var out: plugin_abi.ForwardOut = .{ .logits = .{ .ctx = lazy.ctx }, .hidden = .{ .ctx = mlx.mlx_array_new_float(2.0).ctx }, .captured = &cap_buf };
    defer bases_run.clearForwardOut(&out, 1);
    try std.testing.expect(!mlx.arrayIsAvailable(lazy));
    State.settled = 0;
    State.fail = false;
    State.eval_before_settle = false;
    State.watched = lazy;
    try std.testing.expect(settleOut(r, &f, &out).isOk());
    try std.testing.expectEqual(@as(usize, 1), State.settled);
    try std.testing.expect(State.eval_before_settle);
    try std.testing.expect(out.logits.ctx != null and out.hidden.ctx != null and cap_buf[0].ctx != null);

    State.fail = true;
    const v = settleOut(r, &f, &out);
    try std.testing.expect(!v.isOk());
    try std.testing.expectEqualStrings("StreamedPackIo", v.why.slice());
    try std.testing.expect(out.logits.ctx == null and out.hidden.ctx == null and cap_buf[0].ctx == null);
}
