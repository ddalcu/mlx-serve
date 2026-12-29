//! mlx/array.
//! Owns takeContig, materializedOwnedCopy, concatAxis0, axisView, concatAxis1, sliceLastDim, and 4 more.

const std = @import("std");
const mlx = @import("ffi.zig");
const testing = std.testing;
const mlxSettledActiveBytes = @import("../sdk/testing/parity.zig").mlxSettledActiveBytes;

/// take_axis + materialized copy: quantized kernels (dequantize included)
/// misread the strided view take hands back, so the gather-then-dequantize
/// path must own contiguous rows first. NOTE: not the `+0` trick — an
/// add-materialized take of packed rows still reads back wrong, so this uses
/// the canonical contiguous primitive.
pub fn takeContig(s: mlx.mlx_stream, src: mlx.mlx_array, idx: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    // One owner for `view`: an `errdefer` here plus a `defer` after the take double-freed it
    // when `mlx_contiguous` failed (reachable since #353 turned exit(-1) into an unwind).
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_take_axis(&view, src, idx, axis, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
    return out;
}

/// Force a REAL copy of `x` into a freshly allocated buffer. `mlx_copy` and
/// `mlx_contiguous` both take shared-buffer fast paths (Copy is a view op;
/// contiguous no-ops when the view's strides read as row-contiguous, which a
/// size-1-leading-dim slice does), so neither breaks the alias to a slice's
/// parent buffer. Adding a same-dtype scalar zero always runs a kernel with a
/// newly allocated output. Buffer donation can't alias either: the caller
/// still holds `x`, so its buffer is never donated.
pub fn materializedOwnedCopy(s: mlx.mlx_stream, x: mlx.mlx_array) !mlx.mlx_array {
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    const scalar_shape = [_]c_int{1};
    try mlx.check(mlx.mlx_zeros(&zero, &scalar_shape, 0, mlx.mlx_array_dtype(x), s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, x, zero, s));
    return out;
}

pub fn concatAxis0(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

/// Index `i` of `arr` along `axis` as an owned view handle (the axis keeps size 1).
pub fn axisView(s: mlx.mlx_stream, arr: mlx.mlx_array, axis: usize, i: usize) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    for (0..shape.len) |d| stop[d] = shape[d];
    start[axis] = @intCast(i);
    stop[axis] = @intCast(i + 1);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
    return out;
}

pub fn concatAxis1(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
    return out;
}

pub fn concatRows(parts: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// A 0-d scalar in `dt` (a bare f32 scalar array promotes bf16 operands).
pub fn scalarOf(val: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = mlx.mlx_array_new_float(val);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, raw, dt, s));
    return out;
}

pub fn bf16Scalar(val: f32, s: mlx.mlx_stream) mlx.mlx_array {
    const f32_arr = mlx.mlx_array_new_float(val);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf16_arr = mlx.mlx_array_new();
    _ = mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s);
    return bf16_arr;
}

/// Last-axis size of an array, as the input-dimension hint for
/// `quantParamsHinted`. Null for null-ctx handles or degenerate shapes.
pub inline fn lastDim(x: mlx.mlx_array) ?u32 {
    if (x.ctx == null) return null;
    const shape = mlx.getShape(x);
    if (shape.len == 0) return null;
    const d = shape[shape.len - 1];
    return if (d > 0) @as(u32, @intCast(d)) else null;
}

pub fn transposeBf16Weight(w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    // Swap the last two axes for any rank: 2D weights [out, in] → [in, out];
    // stacked MoE expert tensors [experts, out, in] → [experts, in, out].
    const ndim = mlx.getShape(w).len;
    var perm: [8]c_int = undefined; // mlx arrays never exceed 8 dims here
    for (0..ndim) |i| perm[i] = @intCast(i);
    perm[ndim - 2] = @intCast(ndim - 1);
    perm[ndim - 1] = @intCast(ndim - 2);
    var w_t = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&w_t, w, &perm, @intCast(ndim), s));
    return w_t;
}

pub fn splitPackedGateUp(arr: mlx.mlx_array, s: mlx.mlx_stream) !struct { gate: mlx.mlx_array, up: mlx.mlx_array } {
    const shape = mlx.getShape(arr);
    if (shape.len != 3) return error.BadPackedGateUpShape;
    const two_m = shape[1];
    const m = @divExact(two_m, 2);
    const strides = [_]c_int{ 1, 1, 1 };

    var gate_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_view);
    const g_start = [_]c_int{ 0, 0, 0 };
    const g_stop = [_]c_int{ shape[0], m, shape[2] };
    try mlx.check(mlx.mlx_slice(&gate_view, arr, &g_start, 3, &g_stop, 3, &strides, 3, s));

    var up_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_view);
    const u_start = [_]c_int{ 0, m, 0 };
    const u_stop = [_]c_int{ shape[0], two_m, shape[2] };
    try mlx.check(mlx.mlx_slice(&up_view, arr, &u_start, 3, &u_stop, 3, &strides, 3, s));

    // gather_qmm reads the expert weight buffers as ROW-CONTIGUOUS — a lazy
    // slice view has parent strides and silently produces zeros. Materialize
    // both halves (one-time cost at load).
    var gate = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_contiguous(&gate, gate_view, false, s));
    var up = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_contiguous(&up, up_view, false, s));

    return .{ .gate = gate, .up = up };
}

// ── tests ──

/// `arr[:, :, start..stop]` as a lazy view.
pub fn sliceLastDim(arr: mlx.mlx_array, start: c_int, stop: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    if (sh.len != 3) return error.BadShape;
    const st = [_]c_int{ 0, 0, start };
    const en = [_]c_int{ sh[0], sh[1], stop };
    const strides = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, arr, &st, 3, &en, 3, &strides, 3, s));
    return out;
}

test "a CPU f16 addmm reads nothing past its output: C ends flush against a PROT_NONE page" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const page = std.heap.pageSize();
    // y = C + x @ w^T, C the last 33 rows of a one-page [4096, 2] f16 buffer, donated to y.
    const rows = 4096;
    const m = 33;
    const n = 2;
    const k = 64;
    var ones: [m * k]f16 = undefined;
    @memset(&ones, 1);
    var zeros: [rows * n]f16 = undefined;
    @memset(&zeros, 0);
    const x = mlx.mlx_array_new_data(&ones, &[_]c_int{ m, k }, 2, .float16);
    defer _ = mlx.mlx_array_free(x);
    const w = mlx.mlx_array_new_data(&ones, &[_]c_int{ n, k }, 2, .float16);
    defer _ = mlx.mlx_array_free(w);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w, s));
    // A buffer whose next page is taken stays alive, so the next try gets another address.
    var taken: [64]mlx.mlx_array = undefined;
    var n_taken: usize = 0;
    defer for (taken[0..n_taken]) |t| {
        _ = mlx.mlx_array_free(t);
    };
    while (n_taken < taken.len) {
        const whole = mlx.mlx_array_new_data(&zeros, &[_]c_int{ rows, n }, 2, .float16);
        const end = @intFromPtr(mlx.mlx_array_data_float16(whole).?) + rows * n * 2;
        const hint: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(end);
        const guard = try std.posix.mmap(hint, page, .{}, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        defer std.posix.munmap(guard);
        if (guard.ptr != hint) {
            taken[n_taken] = whole;
            n_taken += 1;
            continue;
        }
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&c, whole, &[_]c_int{ rows - m, 0 }, 2, &[_]c_int{ rows, n }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_array_eval(c));
        _ = mlx.mlx_array_free(whole);
        const c_data = @intFromPtr(mlx.mlx_array_data_float16(c).?);
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_addmm(&y, c, x, wt, 1, 1, s));
        _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_array_eval(y));
        // y took C's buffer, so the GEMM accumulated in the rows that end at the guard.
        try testing.expectEqual(c_data, @intFromPtr(mlx.mlx_array_data_float16(y).?));
        try testing.expectEqual(@as(f16, k), mlx.mlx_array_data_float16(y).?[m * n - 1]);
        return;
    }
    return error.NoFreePageAfterC;
}

test "takeContig releases `view` exactly once on every faulted op (CPU stream, no GPU)" {
    // Driven with the fault injector at `mlx.check`: `arm(k)` fails the k-th checked call, so
    // the sweep walks every error path. On the pre-fix shape k = 2 double-frees and aborts.
    const s = mlx.mlx_default_cpu_stream_new();
    const rows = 8;
    const cols = 4;
    var host: [rows * cols]f32 = undefined;
    for (&host, 0..) |*v, n| v.* = @floatFromInt(n);
    const shape = [_]c_int{ rows, cols };
    const srcarr = mlx.mlx_array_new_data(&host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(srcarr);
    var idx_host = [_]u32{ 5, 0, 3, 3 };
    const ish = [_]c_int{idx_host.len};
    const idx = mlx.mlx_array_new_data(&idx_host, &ish, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);

    const c0 = mlx.op_count.load(.monotonic);
    const warm = try takeContig(s, srcarr, idx, 0);
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    try mlx.check(mlx.mlx_array_eval(warm));
    try testing.expectEqual(@as(c_int, idx_host.len), mlx.getShape(warm)[0]);
    _ = mlx.mlx_array_free(warm);
    try testing.expectEqual(@as(u64, 2), n_ops);

    var fired: usize = 0;
    var k: u64 = 1;
    while (k <= n_ops) : (k += 1) {
        mlx.fault.arm(k);
        const r = takeContig(s, srcarr, idx, 0);
        const did = mlx.fault.didFire();
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |err| {
            try testing.expectEqual(error.MlxError, err);
            try testing.expect(did);
            fired += 1;
        }
    }
    try testing.expectEqual(@as(usize, 2), fired);
}

test "mlx check fault injection: the ownership shape releases its array on every faulted op" {
    // The machinery behind the fixture-gated sweep below, exercised on a shape
    // that holds nothing but the ownership pattern of `qwen4MtpForward`'s `h`:
    // an array born from an op, guarded by ONE function-scope errdefer,
    // rebound through a BLOCK-scoped slice that frees its predecessor itself,
    // then handed to a further fallible op. Every array here is eval'd, so a
    // leaked handle holds real Metal bytes and the active-memory oracle can
    // see it. The `leaky` arm is the NEGATIVE CONTROL: the same shape minus
    // the one errdefer must trip the oracle, or a green sweep means nothing.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    const H = struct {
        fn guarded(st: mlx.mlx_stream, seed: mlx.mlx_array) !mlx.mlx_array {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&h, seed, seed, st));
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_eval(h));
            {
                var h_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_last);
                try mlx.check(mlx.mlx_add(&h_last, h, seed, st));
                try mlx.check(mlx.mlx_array_eval(h_last));
                _ = mlx.mlx_array_free(h);
                h = h_last;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_multiply(&out, h, seed, st));
            try mlx.check(mlx.mlx_array_eval(out));
            _ = mlx.mlx_array_free(h);
            return out;
        }
        /// Same shape, ONE errdefer short. `h` lives in the CALLER's frame, so
        /// the test can free whatever this function drops after measuring it —
        /// an mlx op OVERWRITES its destination handle, so a copy taken before
        /// the op is a stale pointer, not a rescue line.
        fn leaky(st: mlx.mlx_stream, seed: mlx.mlx_array, h: *mlx.mlx_array) !mlx.mlx_array {
            try mlx.check(mlx.mlx_multiply(h, seed, seed, st));
            try mlx.check(mlx.mlx_array_eval(h.*));
            {
                var h_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_last);
                try mlx.check(mlx.mlx_add(&h_last, h.*, seed, st));
                try mlx.check(mlx.mlx_array_eval(h_last));
                _ = mlx.mlx_array_free(h.*);
                h.* = h_last;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_multiply(&out, h.*, seed, st));
            try mlx.check(mlx.mlx_array_eval(out));
            _ = mlx.mlx_array_free(h.*);
            h.* = .{ .ctx = null };
            return out;
        }
    };

    const n_elem: usize = 1 << 20; // 4 MB per array: far above measurement noise
    const host = try allocator.alloc(f32, n_elem);
    defer allocator.free(host);
    @memset(host, 1.5);
    const shape = [_]c_int{@intCast(n_elem)};
    const seed = mlx.mlx_array_new_data(host.ptr, &shape, 1, .float32);
    defer _ = mlx.mlx_array_free(seed);
    try mlx.check(mlx.mlx_array_eval(seed));

    // One un-faulted run: warms the allocator and counts the checked ops the
    // shape issues, which is the sweep's upper bound. Its output is freed here.
    const c0 = mlx.op_count.load(.monotonic);
    const warm = try H.guarded(s, seed);
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    _ = mlx.mlx_array_free(warm);
    try testing.expect(n_ops >= 6);

    var fired: usize = 0;
    var k: u64 = 1;
    while (k <= n_ops) : (k += 1) {
        const base = mlxSettledActiveBytes(s);
        mlx.fault.arm(k);
        const r = H.guarded(s, seed);
        const did = mlx.fault.didFire();
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |err| {
            try testing.expectEqual(error.MlxError, err);
            try testing.expect(did);
            fired += 1;
        }
        // A DOUBLE free would abort this binary here rather than fail an
        // assertion — that abort is the other half of the proof.
        const after = mlxSettledActiveBytes(s);
        if (after != base) std.debug.print("[fault] guarded k={d}: base {d} after {d}\n", .{ k, base, after });
        try testing.expectEqual(base, after);
    }
    try testing.expectEqual(n_ops, fired);

    // Negative control: the same sweep without the errdefer must be CAUGHT.
    var caught: usize = 0;
    k = 1;
    while (k <= n_ops) : (k += 1) {
        var probe = mlx.mlx_array_new();
        const base = mlxSettledActiveBytes(s);
        mlx.fault.arm(k);
        const r = H.leaky(s, seed, &probe);
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |_| {}
        if (mlxSettledActiveBytes(s) > base + (n_elem * @sizeOf(f32)) / 2) caught += 1;
        if (probe.ctx != null) _ = mlx.mlx_array_free(probe);
        const after_ctl = mlxSettledActiveBytes(s);
        if (after_ctl != base) std.debug.print("[fault] leaky k={d}: base {d} after {d}\n", .{ k, base, after_ctl });
        try testing.expectEqual(base, after_ctl);
    }
    std.debug.print("[fault] ownership shape: {d} checked ops, {d} faulted cleanly, leak oracle caught {d}\n", .{ n_ops, fired, caught });
    try testing.expect(caught >= 1);
}

/// An in-memory file whose tensor reads (`read_at_offset`, what a lazy `Load` calls) take `delay_ms`.
pub const SlowReader = struct {
    bytes: []const u8,
    pos: usize = 0,
    delay_ms: u32,
    start_us: std.atomic.Value(i64) = .init(0),
    end_us: std.atomic.Value(i64) = .init(0),

    fn of(ctx: ?*anyopaque) *SlowReader {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn yes(_: ?*anyopaque) callconv(.c) bool {
        return true;
    }
    fn tell(ctx: ?*anyopaque) callconv(.c) usize {
        return of(ctx).pos;
    }
    fn seek(ctx: ?*anyopaque, off: i64, whence: c_int) callconv(.c) c_int {
        const r = of(ctx);
        const base: i64 = switch (whence) {
            0 => 0,
            1 => @intCast(r.pos),
            else => @intCast(r.bytes.len),
        };
        r.pos = @intCast(base + off);
        return 0;
    }
    fn read(ctx: ?*anyopaque, data: [*]u8, n: usize) callconv(.c) usize {
        const r = of(ctx);
        @memcpy(data[0..n], r.bytes[r.pos..][0..n]);
        r.pos += n;
        return n;
    }
    fn readAt(ctx: ?*anyopaque, data: [*]u8, n: usize, off: usize) callconv(.c) usize {
        const r = of(ctx);
        const now = @import("../sdk/util/io_util.zig").nowUsMonotonic;
        r.start_us.store(now(testing.io), .release);
        @import("../sdk/util/crt.zig").sleepMs(r.delay_ms);
        @memcpy(data[0..n], r.bytes[off..][0..n]);
        r.end_us.store(now(testing.io), .release);
        return n;
    }
    fn write(_: ?*anyopaque, _: [*]const u8, _: usize) callconv(.c) usize {
        return 0;
    }
    fn label(_: ?*anyopaque) callconv(.c) [*:0]const u8 {
        return "slow";
    }
    fn free(_: ?*anyopaque) callconv(.c) void {}

    pub const vtable: mlx.mlx_io_vtable = .{ .is_open = yes, .good = yes, .tell = tell, .seek = seek, .read = read, .read_at_offset = readAt, .write = write, .label = label, .free = free };
};

test "a GPU op on a tensor read slower than Metal's ~5 s watchdog waits for the read on the host" {
    if (!@import("build_options").slow_tests) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/w.safetensors", .{dir}, 0);
    defer testing.allocator.free(path);
    const n = 1 << 20;
    {
        const ones = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(ones);
        @memset(ones, 1);
        const arr = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{n}, 1, .float32);
        defer _ = mlx.mlx_array_free(arr);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        _ = mlx.mlx_map_string_to_array_insert(map, "w", arr);
        try mlx.check(mlx.mlx_save_safetensors(path.ptr, map, meta));
    }
    const bytes = try tmp.dir.readFileAlloc(io, "w.safetensors", testing.allocator, .unlimited);
    defer testing.allocator.free(bytes);
    var slow: SlowReader = .{ .bytes = bytes, .delay_ms = 6000 };
    const reader = mlx.mlx_io_reader_new(&slow, SlowReader.vtable);
    defer _ = mlx.mlx_io_reader_free(reader);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const gpu = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(gpu);
    var tensors = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensors);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_load_safetensors_reader(&tensors, &meta, reader, cpu));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_map_string_to_array_get(&w, tensors, "w"));
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum(&sum, w, false, gpu));
    try mlx.check(mlx.mlx_array_eval(sum));
    var got: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&got, sum));
    try testing.expectEqual(@as(f32, n), got);
}
