//! One four-frame patch by sway-scheduled Euler integration with CFG-Zero*.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/media.zig");
const weights = @import("weights.zig");
const config = @import("config.zig");
const Stack = @import("minicpm.zig").Stack;
const Projection = weights.Projection;
const Binder = weights.Binder;
const A = ops.Array;
const G = ops.Graph;
const prefix = "feat_decoder.estimator";
pub const max_steps = 32;

const TimeMLP = struct {
    first: Projection,
    last: Projection,

    fn bind(b: Binder, comptime name: []const u8, d: c_int) !TimeMLP {
        return .{
            .first = try b.proj(prefix ++ "." ++ name ++ ".linear_1", d, d, true),
            .last = try b.proj(prefix ++ "." ++ name ++ ".linear_2", d, d, true),
        };
    }

    fn apply(m: TimeMLP, g: *G, frequencies: A, t: A) !A {
        const angles = try g.mul(try g.mulScalar(t, 1000), frequencies);
        const embedding = try g.concat(&.{ try g.sin(angles), try g.cos(angles) }, 0);
        const batch = try g.broadcast(try g.astype(embedding, .bfloat16), &.{ 2, ops.shape(embedding)[0] });
        return m.last.apply(g, try g.silu(try m.first.apply(g, batch)));
    }
};

const Step = struct { time: A, dt: A };
pub const Schedule = struct {
    steps: [max_steps]Step = undefined,
    n: usize = 0,
};

pub const Flow = struct {
    d: c_int,
    decoder: Stack,
    x_proj: Projection,
    cond_proj: Projection,
    out_proj: Projection,
    time: TimeMLP,
    delta: TimeMLP,

    pub fn bind(b: Binder, c: config.Config) !Flow {
        const d: c_int = c.dit_config.hidden_dim;
        return .{
            .d = d,
            .decoder = try .bind(b, prefix ++ ".decoder", c.dit_config, c.lm_config.num_key_value_heads, true),
            .x_proj = try b.proj(prefix ++ ".in_proj", d, 64, true),
            .cond_proj = try b.proj(prefix ++ ".cond_proj", d, 64, true),
            .out_proj = try b.proj(prefix ++ ".out_proj", 64, d, true),
            .time = try .bind(b, "time_mlp", d),
            .delta = try .bind(b, "delta_time_mlp", d),
        };
    }

    // With mean_mode off the delta-time embedding always sees zero.
    pub fn schedule(self: *const Flow, parent: *G, n: usize) !Schedule {
        var g = parent.scope();
        defer g.deinit();
        const half: f64 = @floatFromInt(@divExact(self.d, 2));
        const freqs = try g.exp(try g.mulScalar(try g.arange(0, half, 1, .float32), @floatCast(-@log(@as(f64, 10000)) / (half - 1))));
        const zero = try self.delta.apply(&g, freqs, try g.scalar(0, .float32));
        var grid: [max_steps + 1]f32 = undefined;
        for (grid[0 .. n + 1], 0..) |*t, i| t.* = @floatCast(1 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n)));
        const x = try g.fromSlice(f32, grid[0 .. n + 1], &.{@intCast(n + 1)});
        const sway = try g.add(try g.addScalar(try g.cos(try g.mulScalar(x, std.math.pi / 2.0)), -1), x);
        const span = try g.astype(try g.add(x, sway), .bfloat16);
        var out: Schedule = .{};
        var t = try g.sliceAxis(span, 0, 0, 1);
        for (1..n + 1) |i| {
            const dt = try g.sub(t, try g.sliceAxis(span, 0, @intCast(i), @intCast(i + 1)));
            if (i > @max(1, (n + 1) / 25)) {
                const emb = try g.add(try self.time.apply(&g, freqs, t), zero);
                const time = try g.reshape(emb, &.{ 2, 1, self.d });
                out.steps[out.n] = .{ .time = try parent.keep(time), .dt = try parent.keep(dt) };
                out.n += 1;
            }
            t = try g.sub(t, dt);
        }
        return out;
    }

    fn step(self: *const Flow, parent: *G, x: A, mu: A, cond: A, s: Step) !A {
        var g = parent.scope();
        defer g.deinit();
        const batch = try g.concat(&.{ x, x }, 0);
        const x_proj = try self.x_proj.apply(&g, try g.transpose(batch, &.{ 0, 2, 1 }));
        const input = try g.concat(&.{ mu, s.time, cond, x_proj }, 1);
        const h = try self.decoder.forward(&g, input, null);
        const y = try self.out_proj.apply(&g, try g.sliceAxis(h, 1, 7, 11));
        const velocity = try g.transpose(y, &.{ 0, 2, 1 });
        const pos = try g.sliceAxis(velocity, 0, 0, 1);
        const neg = try g.sliceAxis(velocity, 0, 1, 2);
        // Flatten before multiplying to match BF16 reduction order in CFG-Zero*.
        const pos_flat = try g.reshape(pos, &.{ 1, -1 });
        const neg_flat = try g.reshape(neg, &.{ 1, -1 });
        const dot = try g.sum(try g.mul(pos_flat, neg_flat), 1, true);
        const norm = try g.sum(try g.call(mlx.mlx_power, .{ neg_flat, try g.scalarLike(neg, 2) }), 1, true);
        const scaled = try g.mul(neg, try g.div(dot, try g.addScalar(norm, 1e-8)));
        const guided = try g.add(scaled, try g.mulScalar(try g.sub(pos, scaled), 2));
        return parent.keep(try g.sub(x, try g.mul(s.dt, guided)));
    }

    pub fn sample(self: *const Flow, parent: *G, key: A, mu: A, previous: A, sched: *const Schedule, progress: ?*const abi.Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const noise = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 64, 4 }, 3, .float32, 0, 1, key });
        var x = try g.astype(noise, .bfloat16);
        const tokens = try g.reshape(try g.concat(&.{ mu, try g.zeros(ops.shape(mu), .bfloat16) }, 0), &.{ 2, 2, self.d });
        const cond = try self.cond_proj.apply(&g, try g.concat(&.{ previous, previous }, 0));
        for (sched.steps[0..sched.n], 0..) |s, i| {
            const next = try self.step(&g, x, tokens, cond, s);
            g.drop(x);
            x = next;
            if (i % 4 == 3) {
                try ops.eval(x);
                try @import("vae.zig").boundary(progress);
            }
        }
        return parent.keep(try g.transpose(x, &.{ 0, 2, 1 }));
    }
};
