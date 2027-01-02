//! Gates 1-4 over a registered kernel's hooks (gate 5, the limits, is limits.zig): each prints one line a kernel.
//! A planted control must fail its own gate; a control that passes fails the run.

const std = @import("std");
const cache = @import("reference_cache.zig");
const c = @import("spec.zig");
const metal = @import("metal.zig");
const device = @import("../../../mlx/device.zig");
const mlx = @import("../../../mlx/ffi.zig");

/// The kernel cannot run on this GPU as declared: it needs NAX, or the GPU caps its compiled pipeline below the
/// launch's threadgroup (M1/M2), where the engine's wrapper declines it too.
fn notOnThisGpu(err: anyerror) bool {
    return err == error.NaxOnly or err == error.ThreadgroupCap or mlx.takeErrorIf("maximum allowed threads per threadgroup");
}

pub const Gate = c.Gate;
pub const Fill = c.Fill;
pub const Order = c.Order;

/// Tests of the gates themselves set this, so a planted fault's FAIL line never reads as a real one.
pub var quiet = false;

pub const Verdict = enum { pass, fail, na };

/// A registered kernel: its spec, its test's hooks over the buffers it owns, and (a planted control) the gate it fails.
pub const Kernel = struct {
    spec: c.Spec,
    ctx: *anyopaque,
    vt: *const VTable,
    control: ?Gate = null,
    area: ?[]const u8 = null,
};

/// The hooks a kernel's test gives the harness; the harness owns no device memory.
pub const VTable = struct {
    /// Inputs for a shape filled as asked (seeded), outputs poisoned, inputs guarded; false when the kernel
    /// refuses the shape.
    prepare: *const fn (*anyopaque, c.Shape, Fill, u64) anyerror!bool,
    /// One launch on the prepared inputs.
    run: *const fn (*anyopaque) anyerror!void,
    /// The bytes the last run wrote (every output, in order), on the host.
    output: *const fn (*anyopaque) anyerror![]const u8,
    /// Every input's bytes now, on the host: a run must leave them as prepared.
    inputs: *const fn (*anyopaque) anyerror![]const u8,
    /// The guard bytes around every input still hold their pattern.
    intact: *const fn (*anyopaque) anyerror!bool,
    /// Output elements of the prepared call.
    count: *const fn (*anyopaque) usize,
    /// Float64 outputs of the prepared inputs, and each one's sums' term magnitude (the bound's mag).
    reference: *const fn (*anyopaque, []f64, []f64) anyerror!void,
    /// The outputs if every sum ran in an accumulator, in an order (gate 4); null: no sums to simulate.
    simulate: ?*const fn (*anyopaque, c.Accum, Order, []f64) anyerror!void = null,
    /// A stated NaN rule checks itself at a gate: null when it holds, else what failed.
    check: ?*const fn (*anyopaque, Gate) anyerror!?[]const u8 = null,
    /// A replacement's baseline: the replaced kernel's (or op chain's) bytes on the prepared inputs.
    replaced: ?*const fn (*anyopaque) anyerror![]const u8 = null,
    /// The test's Metal rig.
    rig: *const fn (*anyopaque) *metal.Rig,
    /// Its Metal launch and the dispatch it makes at a shape (null: refused), read by gate 5 with no device.
    launch: ?*const fn (*anyopaque) *const metal.Launch = null,
    geometry: ?*const fn (*anyopaque, c.Shape) ?metal.Geometry = null,
};

/// The VTable of a test type T: its prepare, run, count and reference, its `rig`'s bytes, and the optional hooks.
pub fn hooks(comptime T: type) VTable {
    const H = struct {
        fn of(ctx: *anyopaque) *T {
            return @ptrCast(@alignCast(ctx));
        }
        fn prepare(ctx: *anyopaque, shape: c.Shape, fill: Fill, seed: u64) anyerror!bool {
            return of(ctx).prepare(shape, fill, seed);
        }
        fn run(ctx: *anyopaque) anyerror!void {
            return of(ctx).run();
        }
        fn output(ctx: *anyopaque) anyerror![]const u8 {
            return of(ctx).rig.outputBytes();
        }
        fn inputs(ctx: *anyopaque) anyerror![]const u8 {
            return of(ctx).rig.inputBytes();
        }
        fn intact(ctx: *anyopaque) anyerror!bool {
            return of(ctx).rig.intact();
        }
        fn count(ctx: *anyopaque) usize {
            return of(ctx).count();
        }
        fn reference(ctx: *anyopaque, want: []f64, mag: []f64) anyerror!void {
            return of(ctx).reference(want, mag);
        }
        fn simulate(ctx: *anyopaque, acc: c.Accum, order: Order, out: []f64) anyerror!void {
            return of(ctx).simulate(acc, order, out);
        }
        fn check(ctx: *anyopaque, at: Gate) anyerror!?[]const u8 {
            return of(ctx).check(at);
        }
        fn replaced(ctx: *anyopaque) anyerror![]const u8 {
            return of(ctx).replaced();
        }
        fn rig(ctx: *anyopaque) *metal.Rig {
            return &of(ctx).rig;
        }
        fn launch(ctx: *anyopaque) *const metal.Launch {
            return of(ctx).launch;
        }
        fn geometry(ctx: *anyopaque, shape: c.Shape) ?metal.Geometry {
            return of(ctx).geometry(shape);
        }
    };
    return .{
        .prepare = H.prepare,
        .run = H.run,
        .output = H.output,
        .inputs = H.inputs,
        .intact = H.intact,
        .count = H.count,
        .reference = H.reference,
        .simulate = if (@hasDecl(T, "simulate")) H.simulate else null,
        .check = if (@hasDecl(T, "check")) H.check else null,
        .replaced = if (@hasDecl(T, "replaced")) H.replaced else null,
        .rig = H.rig,
        .launch = if (@hasField(T, "launch")) H.launch else null,
        .geometry = if (@hasDecl(T, "geometry")) H.geometry else null,
    };
}

fn say(v: Verdict, at: Gate, name: []const u8, comptime fmt: []const u8, args: anytype) Verdict {
    const word = switch (v) {
        .pass => "PASS",
        .fail => "FAIL",
        .na => "N/A ",
    };
    if (!quiet) std.debug.print("{s} {t} {s}: " ++ fmt ++ "\n", .{ word, at, name } ++ args);
    return v;
}

/// A shape for the single-shape gates: the first served one with `lo` to `hi` rows.
fn small(s: c.Spec, lo: usize, hi: usize) c.Shape {
    var x = s.served[0];
    x.rows = std.math.clamp(x.rows, lo, hi);
    return x;
}

/// Gate 1: NaN and both infinities at known inputs; every output's class equals the float64 reference's.
pub fn nonfinite(a: std.mem.Allocator, k: Kernel, seed: u64) !Verdict {
    const name = k.spec.name;
    const at = small(k.spec, 5, 8);
    if (!try k.vt.prepare(k.ctx, at, .nonfinite, seed)) return say(.fail, .nonfinite, name, "refused a served shape", .{});
    // Submit the first launch before computing the reference. MLX retains its pipeline for later gates.
    const rig = k.vt.rig(k.ctx);
    const overlap = k.vt.check == null and !k.spec.in_place and k.spec.replaces == null;
    if (overlap) rig.mode = .overlap;
    defer rig.mode = .sync;
    try k.vt.run(k.ctx);
    if (k.vt.check) |own| {
        if (try own(k.ctx, .nonfinite)) |why| return say(.fail, .nonfinite, name, "{s}", .{why});
        const rule = switch (k.spec.nan) {
            .stated => |text| text,
            .propagate => "outputs equal the float64 reference's classes",
        };
        return say(.pass, .nonfinite, name, "the stated rule holds: {s}", .{rule});
    }
    const n = k.vt.count(k.ctx);
    const want = try a.alloc(f64, 2 * n);
    defer a.free(want);
    try k.vt.reference(k.ctx, want[0..n], want[n..]);
    if (overlap) try rig.finish();
    const out = try k.vt.output(k.ctx);
    var planted: usize = 0;
    var differ: usize = 0;
    var first: usize = n;
    for (want[0..n], 0..) |w, i| {
        if (c.classOf(w) != .finite) planted += 1;
        if (c.classOf(c.readOut(k.spec, at, out, i).v) != c.classOf(w)) {
            differ += 1;
            if (first == n) first = i;
        }
    }
    if (planted == 0 or planted == n) return say(.fail, .nonfinite, name, "the planted values make {d} of {d} reference outputs non-finite: no proof", .{ planted, n });
    if (differ > 0) return say(.fail, .nonfinite, name, "{d} of {d} outputs differ in class; first at {d}: {t} where float64 gives {t}", .{ differ, n, first, c.classOf(c.readOut(k.spec, at, out, first).v), c.classOf(want[first]) });
    return say(.pass, .nonfinite, name, "{d} non-finite and {d} finite outputs match the float64 classes", .{ planted, n - planted });
}

// Single-output launches can share a wait. Keep small comparisons on the CPU.
fn repeatBatch(k: Kernel, rig: *metal.Rig, first: []const u8) !bool {
    const gpu = first.len >= 64 * 1024;
    var base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(base);
    try mlx.check(mlx.mlx_array_set(&base, rig.output(0)));
    var results: [4]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (results[0..n]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    rig.mode = .batch;
    defer rig.mode = .sync;
    for (&results) |*x| {
        try k.vt.run(k.ctx);
        if (gpu) {
            x.* = try metal.sameBits(base, rig.output(0), rig.stream());
        } else {
            x.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(x, rig.output(0)));
        }
        n += 1;
    }
    const all = mlx.mlx_vector_array_new_data(&results, results.len);
    defer _ = mlx.mlx_vector_array_free(all);
    try mlx.check(mlx.mlx_eval(all));
    try metal.latched();
    for (results) |x| {
        if (gpu) {
            var equal: bool = undefined;
            try mlx.check(mlx.mlx_array_item_bool(&equal, x));
            if (!equal) return false;
        } else if (!std.mem.eql(u8, first, try metal.bytes(x))) return false;
    }
    return true;
}

/// Gate 2: five runs give the same bytes and leave the inputs and their guards as prepared.
pub fn repeat(a: std.mem.Allocator, k: Kernel, seed: u64) !Verdict {
    const name = k.spec.name;
    if (!try k.vt.prepare(k.ctx, small(k.spec, 1, 64), .random, seed)) return say(.fail, .repeat, name, "refused a served shape", .{});
    const before = try a.dupe(u8, try k.vt.inputs(k.ctx));
    defer a.free(before);
    try k.vt.run(k.ctx);
    const first = try a.dupe(u8, try k.vt.output(k.ctx));
    defer a.free(first);
    const rig = k.vt.rig(k.ctx);
    if (k.vt.check == null and !k.spec.in_place and rig.outs.items.len == 1 and
        rig.unread == 0 and mlx.mlx_array_itemsize(rig.output(0)) <= 4)
    {
        if (!try repeatBatch(k, rig, first)) return say(.fail, .repeat, name, "a repeat differs from the first run's bytes", .{});
    } else {
        var differ: usize = 0;
        var at: usize = 0;
        for (1..5) |_| {
            try k.vt.run(k.ctx);
            const got = try k.vt.output(k.ctx);
            if (!std.mem.eql(u8, first, got)) {
                if (differ == 0) at = std.mem.indexOfDiff(u8, first, got).?;
                differ += 1;
            }
        }
        if (differ > 0) return say(.fail, .repeat, name, "{d} of 4 repeats differ from the first run's bytes, first at byte {d}", .{ differ, at });
    }
    // A bool output's poison reads as NaN: an element no run wrote, whatever its answer would be.
    var bools = k.spec.out == .bool;
    for (k.spec.outs) |p| bools = bools or p.elem == .bool;
    const shape = small(k.spec, 1, 64);
    if (bools) for (0..k.vt.count(k.ctx)) |i| {
        const o = c.readOut(k.spec, shape, first, i);
        if (o.elem == .bool and std.math.isNan(o.v)) return say(.fail, .repeat, name, "output {d} still holds the poison: never written", .{i});
    };
    if (!k.spec.in_place and !std.mem.eql(u8, before, try k.vt.inputs(k.ctx))) return say(.fail, .repeat, name, "a run changed its inputs and the spec does not declare in place", .{});
    if (!try k.vt.intact(k.ctx)) return say(.fail, .repeat, name, "a run wrote outside its buffers (guard bytes changed)", .{});
    return say(.pass, .repeat, name, "five runs byte-identical ({d} bytes), inputs and guards untouched", .{first.len});
}

/// Gate 3: the served shapes and their edges against float64 within the declared bound, or a replaced kernel's bits.
pub fn shapes(a: std.mem.Allocator, k: Kernel, seed: u64) !Verdict {
    const name = k.spec.name;
    const rig = k.vt.rig(k.ctx);
    const overlap = k.spec.replaces == null and k.vt.check == null and !k.spec.in_place;
    var scratch: std.ArrayList(f64) = .empty;
    defer scratch.deinit(a);
    const list = try c.shapes(a, k.spec);
    defer a.free(list);
    var worst: f64 = 0;
    var ran: usize = 0;
    var refused: usize = 0;
    for (list, 0..) |shape, si| {
        if (!try k.vt.prepare(k.ctx, shape, .random, seed + si)) {
            if (si < k.spec.served.len) return say(.fail, .shapes, name, "refused served shape {d}x{d}x{d}", .{ shape.rows, shape.n, shape.k });
            refused += 1;
            continue;
        }
        if (overlap) rig.mode = .overlap;
        defer rig.mode = .sync;
        try k.vt.run(k.ctx);
        if (overlap) {
            try scratch.resize(a, 2 * k.vt.count(k.ctx));
            try cache.reference(k, shape, seed + si, scratch.items);
            try rig.finish();
        }
        ran += 1;
        const out = try k.vt.output(k.ctx);
        if (k.spec.replaces) |what| {
            const base = k.vt.replaced orelse return say(.fail, .shapes, name, "replaces {s} but its test gives no baseline", .{what});
            const want = try base(k.ctx);
            if (!std.mem.eql(u8, out, want)) return say(.fail, .shapes, name, "at {d}x{d}x{d} its bytes differ from {s}'s from byte {d}", .{ shape.rows, shape.n, shape.k, what, std.mem.indexOfDiff(u8, out, want).? });
            continue;
        }
        if (k.vt.check) |own| {
            if (try own(k.ctx, .shapes)) |why| return say(.fail, .shapes, name, "at {d}x{d}x{d}: {s}", .{ shape.rows, shape.n, shape.k, why });
            continue;
        }
        const n = k.vt.count(k.ctx);
        if (!overlap) {
            try scratch.resize(a, 2 * n);
            try k.vt.reference(k.ctx, scratch.items[0..n], scratch.items[n..]);
        }
        const want = scratch.items[0..n];
        const mag = scratch.items[n..];
        for (want, mag, 0..) |w, m, i| {
            const o = c.readOut(k.spec, shape, out, i);
            const got = o.v;
            // A GPU that flushes f32 subnormals (M1-M4) reads a reference at or near the subnormal range as zero.
            const flushed = got == 0 and @abs(w) < 4 * std.math.floatMin(f32);
            const q = if (got == w or flushed) 0 else @abs(got - w) / c.bound(k.spec, o.elem, shape, w, m);
            if (!(q <= 1)) return say(.fail, .shapes, name, "at {d}x{d}x{d} output {d} is {e:.6} where float64 gives {e:.6}: {d:.2} of its bound", .{ shape.rows, shape.n, shape.k, i, got, w, q });
            worst = @max(worst, q);
        }
    }
    const how = if (k.spec.replaces != null) "bit-equal to the kernel it replaces" else if (k.vt.check != null) "exact by its own check" else "within the float64 bound";
    return say(.pass, .shapes, name, "{d} shapes {s} (worst {d:.3} of the bound), {d} edges refused by the kernel", .{ ran, how, worst, refused });
}

/// The worst |got - want| / allow over the outputs; a non-finite where float64 is finite counts as infinite.
fn misses(got: []const f64, want: []const f64, allow: []const f64) f64 {
    var most: f64 = 0;
    for (got, want, allow) |g, w, l| most = @max(most, if (g == w) 0 else if (std.math.isFinite(g) or !std.math.isFinite(w)) @abs(g - w) / l else std.math.inf(f64));
    return most;
}

/// Gate 4: sums built so fp32 is exact in any order; fp16 and bf16 sums proven to miss first, then the kernel run.
pub fn sums(a: std.mem.Allocator, k: Kernel, seed: u64) !Verdict {
    const s = k.spec;
    if (s.accum != .f32) return say(.na, .sums, s.name, "declares {t} sums", .{s.accum});
    const sim = k.vt.simulate orelse return say(.fail, .sums, s.name, "declares fp32 sums but its test simulates none", .{});
    var shape = s.served[0];
    for (s.served) |x| if (x.k > shape.k) {
        shape = x;
    };
    // Keep the served shape when a fixed-width launch cannot run the smaller stress case.
    if (shape.rows > 4) {
        var narrow = shape;
        narrow.rows = 4;
        if (k.vt.geometry == null or k.vt.geometry.?(k.ctx, narrow) != null) shape = narrow;
    }
    if (!try k.vt.prepare(k.ctx, shape, .stress, seed)) return say(.fail, .sums, s.name, "refused a served shape", .{});
    const n = k.vt.count(k.ctx);
    const buf = try a.alloc(f64, 4 * n);
    defer a.free(buf);
    const want = buf[0..n];
    const allow = buf[n .. 2 * n];
    const got = buf[2 * n .. 3 * n];
    const mag = buf[3 * n ..];
    try k.vt.run(k.ctx);
    const out = try a.dupe(u8, try k.vt.output(k.ctx));
    defer a.free(out);
    try k.vt.reference(k.ctx, want, mag);
    for (allow, want, mag, 0..) |*l, w, m, i| {
        const e = c.readOut(s, shape, out, i).elem;
        l.* = if (s.sums.exact) c.boundExact(s, e, w) else c.bound(s, e, shape, w, m);
    }
    var margin = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
    for ([_]Order{ .sequential, .pairwise, .strided }) |o| {
        try sim(k.ctx, .f32, o, got);
        if (!(misses(got, want, allow) <= 1)) return say(.fail, .sums, s.name, "fp32 sums of its stress inputs leave the bound ({t} order)", .{o});
        for ([_]c.Accum{ .f16, .bf16 }, &margin) |acc, *m| {
            try sim(k.ctx, acc, o, got);
            m.* = @min(m.*, misses(got, want, allow));
        }
    }
    const need = [2]f64{ s.sums.f16, s.sums.bf16 };
    for (margin, need, [_][]const u8{ "fp16", "bf16" }) |m, r, what| if (m < r)
        return say(.fail, .sums, s.name, "its stress inputs make {s} sums miss by only {d:.1}x (needs {d:.0}x)", .{ what, m, r });
    for (got, 0..) |*g, i| g.* = c.readOut(s, shape, out, i).v;
    const q = misses(got, want, allow);
    if (!(q <= 1)) return say(.fail, .sums, s.name, "{d:.1}x over its exact-sum bound at k {d}: not fp32 sums (fp16 would miss {d:.0}x, bf16 {d:.0}x)", .{ q, shape.k, margin[0], margin[1] });
    if (need[0] == 0 or need[1] == 0) return say(.pass, .sums, s.name, "within its bound at k {d}; fp16 sums would miss {d:.0}x, bf16 {d:.1}x ({s})", .{ shape.k, margin[0], margin[1], s.sums.why });
    return say(.pass, .sums, s.name, "exact sums at k {d}, where fp16 sums would miss by {d:.0}x and bf16 by {d:.0}x", .{ shape.k, margin[0], margin[1] });
}

pub fn one(a: std.mem.Allocator, which: Gate, k: Kernel, seed: u64) !Verdict {
    return switch (which) {
        .nonfinite => nonfinite(a, k, seed),
        .repeat => repeat(a, k, seed),
        .shapes => shapes(a, k, seed),
        .sums => sums(a, k, seed),
        .limits => .na,
    };
}

/// Kernels passing gates 1-4, kernels failing, known findings, controls red and controls that stayed green.
pub const Tally = struct {
    kernels: usize = 0,
    passed: usize = 0,
    cached: usize = 0,
    failed: usize = 0,
    controls: usize = 0,
    caught: usize = 0,
    missed: usize = 0,
    known: usize = 0,
    /// Kernels and controls not gated on this GPU (family, threadgroup cap or gate 1 off NAX).
    skipped: usize = 0,

    pub fn problems(t: Tally) usize {
        return t.failed + t.missed;
    }
};

const root = @import("root");
const memo = if (@hasDecl(root, "test_memo")) root.test_memo else void;

fn resultKey(k: Kernel, seed: u64) if (memo == void) ?void else ?memo.Stamp {
    if (comptime memo == void) return null;
    const area = k.area orelse return null;
    if (k.control != null or k.spec.known != null) return null;
    const owner = if (std.mem.cutPrefix(u8, area, "plugins.")) |rest|
        rest[0 .. std.mem.indexOfScalar(u8, rest, '.') orelse return null]
    else
        "";
    const launch = k.vt.launch orelse return null;
    const l = launch(k.ctx);
    // A custom check or a replacement may dispatch additional shaders.
    const key = memo.scope(owner, k.vt.check == null and k.spec.replaces == null) orelse return null;
    return memo.stamp(key, &.{ "kernel", area, k.spec.name, l.name, l.header, l.source, std.mem.asBytes(&seed) });
}

/// Gates 1-4 on each kernel, and each control at its own gate (which must fail).
pub fn runAll(a: std.mem.Allocator, kernels: []const Kernel, seed: u64, t: *Tally) !void {
    // NaN classes are pinned on the NAX GPUs the contract was calibrated on: an older GPU's math library drops a NaN
    // in more places (metal::max), so there gate 1 is reported, not counted, and its controls and the tensor-unit
    // kernels are not run.
    const nax_here = device.naxAvailable();
    for (kernels) |k| {
        if (k.spec.g16s and !device.device().isG16s()) {
            t.skipped += 1;
            if (!quiet) std.debug.print("SKIP {s}: G16S only\n", .{k.spec.name});
            continue;
        }
        if (!nax_here and (k.spec.nax or k.control == .nonfinite)) {
            t.skipped += 1;
            if (!quiet) std.debug.print("SKIP {s}: calibrated on NAX GPUs\n", .{k.spec.name});
            continue;
        }
        const rig = k.vt.rig(k.ctx);
        defer rig.staging.clearAndFree(rig.a);
        // Seeded by name, so a registration added elsewhere never reshuffles another kernel's inputs.
        const s = seed +% std.hash.Wyhash.hash(0, k.spec.name);
        if (k.control) |g| {
            if (g == .limits) continue; // gate 5's controls are checked by `limits.zig` with no device
            t.controls += 1;
            const v = one(a, g, k, s) catch |err| blk: {
                if (notOnThisGpu(err)) {
                    t.controls -= 1;
                    t.skipped += 1;
                    continue;
                }
                if (!quiet) std.debug.print("CONTROL ERROR {s}: {t} at {t}, so it proves nothing\n", .{ k.spec.name, err, g });
                break :blk .na;
            };
            if (v == .fail) {
                t.caught += 1;
                if (!quiet) std.debug.print("CONTROL {s}: red at {t}, as planted\n", .{ k.spec.name, g });
            } else {
                t.missed += 1;
                if (!quiet) std.debug.print("CONTROL MISSED {s}: {t} did not go red\n", .{ k.spec.name, g });
            }
            continue;
        }
        const entry = resultKey(k, s);
        if (comptime memo != void) {
            if (entry) |e| if (e.cached()) {
                t.cached += 1;
                t.kernels += 1;
                t.passed += 1;
                continue;
            };
        }
        var bad = false;
        const skip = for ([_]Gate{ .nonfinite, .repeat, .shapes, .sums }) |g| {
            const v = one(a, g, k, s) catch |err| blk: {
                if (notOnThisGpu(err)) break true;
                if (!quiet) std.debug.print("FAIL {t} {s}: {t}\n", .{ g, k.spec.name, err });
                break :blk .fail;
            };
            if (g == .nonfinite and !nax_here) {
                // `say` printed the verdict; a NaN class this GPU family differs in is a finding, not a failure.
                if (v == .fail and !quiet) std.debug.print("OFF-NAX nonfinite {s}: differs from the NAX GPUs' classes\n", .{k.spec.name});
                continue;
            }
            const known = if (k.spec.known) |kn| kn.gate == g else false;
            if (known and v == .fail) {
                t.known += 1;
                if (!quiet) std.debug.print("KNOWN {t} {s}: {s}\n", .{ g, k.spec.name, k.spec.known.?.finding });
            } else if (known) {
                bad = true;
                if (!quiet) std.debug.print("FAIL {t} {s}: passes now; drop its known finding\n", .{ g, k.spec.name });
            } else if (v == .fail) bad = true;
        } else false;
        if (skip) {
            t.skipped += 1;
            if (!quiet) std.debug.print("SKIP {s}: not runnable on this GPU (NAX or threadgroup cap)\n", .{k.spec.name});
            continue;
        }
        t.kernels += 1;
        if (bad) {
            t.failed += 1;
        } else {
            t.passed += 1;
            if (comptime memo != void) {
                if (entry) |e| try memo.deferPass(e);
            }
        }
    }
}
