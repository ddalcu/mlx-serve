//! `mlx-serve slide status|init`: inspect or widen MoE shared-expert pockets for Living Weights.

const std = @import("std");
const slide = @import("../../sdk/weights/slide.zig");
const log = @import("../../sdk/util/log.zig");

const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: mlx-serve slide status <model-dir>
    \\       mlx-serve slide init <model-dir> [--neurons N] [--dry-run]
    \\
    \\  status  Report shared-expert pocket state (width, learned neurons, quant, experts, shards).
    \\  init    Widen every MoE shared expert in <model-dir> by +N zero-initialized neurons
    \\          (default: 64) and stamp `mlx_learned_neurons` into config.json.
    \\          Always run on a copy (e.g. `cp -cRL` on APFS); symlinks and hardlinks are refused.
    \\
;

pub fn cmdSlide(gpa: Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len < 2) return fail("{s}", .{usage});
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const sub = args[0];
    const dir = args[1];

    if (std.mem.eql(u8, sub, "status")) {
        if (args.len > 2) return fail("slide status: unexpected argument '{s}'\n{s}", .{ args[2], usage });
        const st = slide.status(a, io, dir) catch |e| return fail("slide status: {s}\n", .{describeError(e)});
        try writeOut(io, "dir:             {s}\n", .{dir});
        try writeOut(io, "width_key:       {s}{s}{s}\n", .{ st.scope orelse "", if (st.scope != null) "." else "", st.width_key });
        try writeOut(io, "width:           {d}\n", .{st.width});
        if (st.learned_neurons) |n| {
            try writeOut(io, "learned_neurons: {d} (widened)\n", .{n});
        } else {
            try writeOut(io, "learned_neurons: 0 (unwidened)\n", .{});
        }
        try writeOut(io, "quant:           {d}-bit affine (group_size={d})\n", .{ st.quant.bits, st.quant.group });
        try writeOut(io, "shared_experts:  {d} across {d} shard(s)\n", .{ st.expert_count, st.shard_count });
        if (st.linked_file) |lf| try writeOut(io, "linked_file:     {s} (copy with cp -cRL before init)\n", .{lf});
        if (st.save_pending) try writeOut(io, "save_pending:    YES (interrupted widening)\n", .{});
    } else if (std.mem.eql(u8, sub, "init")) {
        var opts: slide.InitOpts = .{};
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--dry-run")) {
                opts.dry_run = true;
            } else if (std.mem.eql(u8, args[i], "--neurons")) {
                if (i + 1 >= args.len) return fail("slide init: --neurons requires a value\n{s}", .{usage});
                i += 1;
                opts.neurons = std.fmt.parseInt(usize, args[i], 10) catch return fail("slide init: invalid --neurons '{s}'\n", .{args[i]});
            } else {
                return fail("slide init: unknown argument '{s}'\n{s}", .{ args[i], usage });
            }
        }
        const rep = slide.init(gpa, io, dir, opts) catch |e| return fail("slide init: {s}\n", .{describeError(e)});
        if (rep.dry_run) {
            try writeOut(io, "[dry-run] would widen {d} shared expert(s) across {d} shard(s): {s} {d} -> {d} (+{d} neurons, +{d} bytes)\n", .{
                rep.experts_widened,
                rep.shards_rewritten,
                rep.width_key,
                rep.old_width,
                rep.new_width,
                rep.neurons,
                rep.bytes_added,
            });
        } else {
            try writeOut(io, "widened {d} shared expert(s) across {d} shard(s): {s} {d} -> {d} (+{d} neurons, +{d} bytes)\n", .{
                rep.experts_widened,
                rep.shards_rewritten,
                rep.width_key,
                rep.old_width,
                rep.new_width,
                rep.neurons,
                rep.bytes_added,
            });
        }
    } else {
        return fail("{s}", .{usage});
    }
}

fn describeError(e: anyerror) []const u8 {
    return switch (e) {
        error.AlreadyWidened => "checkpoint already widened (mlx_learned_neurons / tensorfold_learned_neurons already set)",
        error.LinkedFile => "checkpoint contains symlinks or hardlinks; copy it first (e.g. `cp -cRL <src> <dst>` on APFS)",
        error.CheckpointSaveUncertain => "interrupted widening marker (.mlx-slide-save-pending) present; restore from backup",
        error.BadPocketSize => "neuron count or shared-expert width is not divisible by quantization group_size",
        error.NoSharedExpertWidth => "config.json has no shared_expert_intermediate_size / moe_shared_expert_intermediate_size",
        error.NoSharedExperts => "no shared-expert projections found in checkpoint weights",
        error.NotAffineQuantized => "checkpoint is not affine-quantized",
        error.UnquantizedSharedExpert => "shared expert is marked unquantized in config.json",
        error.MixedExpertQuant => "shared-expert projections have mismatched quantization settings",
        error.UnexpectedShape => "shared-expert tensor shape does not match config width/quantization",
        error.UnsupportedDtype => "unsupported tensor dtype (expected U32 weights and BF16/F16 scales/biases)",
        else => @errorName(e),
    };
}

fn fail(comptime fmt: []const u8, args: anytype) error{SlideCliFailed} {
    log.err(fmt, args);
    return error.SlideCliFailed;
}

fn writeOut(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}
