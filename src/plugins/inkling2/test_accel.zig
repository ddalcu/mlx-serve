//! A test build's accelerator (`abi/accel.zig`) for Inkling 2: it claims the model, bills and builds nothing, asks for
//! the prompt-tail schedule when `prompt_tail` is set, answers the attention read and the message gates with main's own
//! path (`kernels.naxRead`, the gates' projected arm), so a served request keeps main's bytes, and declines every other
//! site. `use` registers it (`sdk/accel/outside.zig`); the returned value's `restore` puts the registry back.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/accel.zig");
const outside = @import("../../sdk/accel/outside.zig");
const kernels = @import("kernels.zig");
const layers = @import("layers.zig");

const gpa = std.heap.c_allocator;

/// Whether the accelerator asks for the prompt-tail schedule.
pub var prompt_tail = false;
/// Site calls since `use`, by `abi.Site`.
pub var calls: std.EnumArray(abi.Site, u32) = .initFill(0);

const declines = abi.Verdict.refuse(.unsupported, "the test accelerator declines this site");

fn claims(model_type: abi.Str, _: abi.Str) callconv(.c) abi.Claim {
    return if (std.mem.eql(u8, model_type.slice(), "inkling2_loop")) .by_type else .no;
}

fn schedules(_: abi.Str) callconv(.c) abi.Schedules {
    return .{ .prompt_tail = prompt_tail };
}

fn bill(_: *const abi.Geometry, _: abi.Str, _: abi.Str) callconv(.c) u64 {
    return 0;
}

fn open(_: *abi.LoadCtx) callconv(.c) abi.Verdict {
    return .ok;
}

fn attach(_: *abi.LoadCtx) callconv(.c) abi.Verdict {
    return .ok;
}

fn close(_: *abi.LoadCtx) callconv(.c) void {}

fn arr(x: abi.Array) ops.Array {
    return .{ .ctx = x.ctx };
}

/// Main's tensor-unit read (`relattn_nax.metal`) of the site's inputs: the bias projection cut back out of the padding.
fn attnRead(_: ?*anyopaque, a: *const abi.AttnRead, s: abi.Stream, out: *abi.Array) callconv(.c) abi.Verdict {
    calls.getPtr(.attn_read).* += 1;
    const dt = ops.dtype(arr(a.q));
    if (dt != .bfloat16 and dt != .float16) return declines;
    var g = ops.Graph.init(gpa, .{ .ctx = s.ctx });
    defer g.deinit();
    const o = mainRead(&g, a) catch return abi.Verdict.refuse(.failed, "the test accelerator's read failed");
    out.* = .{ .ctx = g.escape(o).ctx };
    return .ok;
}

fn mainRead(g: *ops.Graph, a: *const abi.AttnRead) !ops.Array {
    const rproj = try g.contiguous(try g.transpose(try g.sliceAxis(arr(a.relp), 1, a.pad_before, a.pad_before + a.r), &.{ 1, 0 }));
    return kernels.naxRead(g, arr(a.q), arr(a.k), arr(a.v), try g.contiguous(arr(a.states)), rproj, arr(a.sinks), a.window);
}

/// Main's message gates (their projected arm, a step's load) over the site's inputs.
fn gates(_: ?*anyopaque, a: *const abi.Gates, s: abi.Stream, out: *abi.Array) callconv(.c) abi.Verdict {
    calls.getPtr(.gates).* += 1;
    var g = ops.Graph.init(gpa, .{ .ctx = s.ctx });
    defer g.deinit();
    const gs: layers.Gates = .{ .down = arr(a.forget), .forget = arr(a.forget), .message = arr(a.message) };
    const o = kernels.gateAt(&g, .step, &gs, arr(a.a), arr(a.ms), arr(a.st), 0, a.n) catch return abi.Verdict.refuse(.failed, "the test accelerator's gates failed");
    out.* = .{ .ctx = g.escape(o).ctx };
    return .ok;
}

fn project(_: ?*anyopaque, _: *abi.Project, _: abi.Stream) callconv(.c) abi.Verdict {
    calls.getPtr(.project).* += 1;
    return declines;
}

fn experts(_: ?*anyopaque, _: *const abi.Experts, _: abi.Stream, _: *abi.Array) callconv(.c) abi.Verdict {
    calls.getPtr(.experts).* += 1;
    return declines;
}

fn dense(_: ?*anyopaque, _: *const abi.Dense, _: abi.Stream, _: *abi.Weight) callconv(.c) abi.Verdict {
    calls.getPtr(.dense).* += 1;
    return declines;
}

fn markov(_: ?*anyopaque, _: *abi.Markov, _: abi.Stream) callconv(.c) abi.Verdict {
    calls.getPtr(.markov).* += 1;
    return declines;
}

pub const table = abi.AccelTable{
    .name = .of("inkling2_test_accel"),
    .claims = &claims,
    .schedules = &schedules,
    .bill = &bill,
    .open = &open,
    .attach = &attach,
    .close = &close,
    .attn_read = &attnRead,
    .gates = &gates,
    .project = &project,
    .experts = &experts,
    .dense = &dense,
    .markov = &markov,
};

const one = [_]*const abi.AccelTable{&table};

/// The registry as it was before `use`.
pub const Use = struct {
    saved: @TypeOf(outside.tables.get().*),

    pub fn restore(u: Use) void {
        outside.restoreForTest(u.saved);
        prompt_tail = false;
    }
};

/// Registers the test accelerator as the only one, asking for the prompt-tail schedule when `tail`; its call counts
/// start at 0.
pub fn use(tail: bool) Use {
    prompt_tail = tail;
    calls = .initFill(0);
    return .{ .saved = outside.swapForTest(&one) };
}
