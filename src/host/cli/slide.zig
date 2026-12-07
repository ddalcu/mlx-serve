//! `mlx-serve slide status|init|learn|rollback`: Living Weights checkpoint surgery, offline learning, and rollback.

const std = @import("std");
const slide = @import("../../sdk/weights/slide.zig");
const pocket_io = @import("../../sdk/living/pocket_io.zig");
const mlx_engine = @import("../engines/mlx.zig");
const log = @import("../../sdk/util/log.zig");

const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: mlx-serve slide status <model-dir>
    \\       mlx-serve slide init <model-dir> [--neurons N] [--dry-run]
    \\       mlx-serve slide learn <model-dir> --text <fact> [--question <q>]... [--neurons N] [--layers K] [--max-steps S] [--graph <path>]
    \\       mlx-serve slide audit <model-dir> [--graph <path>]
    \\       mlx-serve slide rollback <model-dir>
    \\
    \\  status    Report shared-expert pocket state (width, learned neurons, quant, experts, shards).
    \\  init      Widen every MoE shared expert in <model-dir> by +N zero-initialized neurons
    \\            (default: 64) and stamp `mlx_learned_neurons` into config.json.
    \\            Always run on a copy (e.g. `cp -cRL` on APFS); symlinks and hardlinks are refused.
    \\  learn     Teach <model-dir> one or more facts directly into its shared-expert pocket weights,
    \\            verify held-out recall and steady non-drift, and persist in place.
    \\  audit     Inspect per-layer pocket occupancy, active neuron counts, and fact placements.
    \\  rollback  Restore the original checkpoint files from `.mlx-slide-original/`.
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
        const lock = if (!opts.dry_run) (pocket_io.FolderLock.acquire(gpa, dir) catch |e| return fail("slide init: {s}\n", .{describeError(e)})) else null;
        defer if (lock) |l| l.release();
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
    } else if (std.mem.eql(u8, sub, "learn")) {
        var fact_text: ?[]const u8 = null;
        var graph_path: ?[]const u8 = null;
        var neurons: usize = slide.default_neurons;
        var per_fact: usize = 10;
        var max_steps: usize = 36;
        var qs: std.ArrayList([]const u8) = .empty;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--text") and i + 1 < args.len) {
                i += 1;
                fact_text = args[i];
            } else if (std.mem.eql(u8, args[i], "--question") and i + 1 < args.len) {
                i += 1;
                try qs.append(a, args[i]);
            } else if (std.mem.eql(u8, args[i], "--graph") and i + 1 < args.len) {
                i += 1;
                graph_path = args[i];
            } else if (std.mem.eql(u8, args[i], "--neurons") and i + 1 < args.len) {
                i += 1;
                neurons = std.fmt.parseInt(usize, args[i], 10) catch return fail("slide learn: invalid --neurons '{s}'\n", .{args[i]});
            } else if (std.mem.eql(u8, args[i], "--layers") and i + 1 < args.len) {
                i += 1;
                per_fact = std.fmt.parseInt(usize, args[i], 10) catch return fail("slide learn: invalid --layers '{s}'\n", .{args[i]});
            } else if (std.mem.eql(u8, args[i], "--max-steps") and i + 1 < args.len) {
                i += 1;
                max_steps = std.fmt.parseInt(usize, args[i], 10) catch return fail("slide learn: invalid --max-steps '{s}'\n", .{args[i]});
            } else {
                return fail("slide learn: unknown argument '{s}'\n{s}", .{ args[i], usage });
            }
        }
        const text = fact_text orelse return fail("slide learn: --text <fact> is required\n{s}", .{usage});
        const lock = pocket_io.FolderLock.acquire(gpa, dir) catch |e| return fail("slide learn: {s}\n", .{describeError(e)});
        defer lock.release();
        const req: mlx_engine.SlideLearnReq = .{
            .io = io,
            .allocator = gpa,
            .model_dir = dir,
            .fact_text = text,
            .questions = qs.items,
            .graph_path = graph_path,
            .neurons_on_init = neurons,
            .per_fact = per_fact,
            .max_steps = max_steps,
        };
        var out: mlx_engine.SlideLearnOut = .{};
        if (mlx_engine.api().slide_learn_offline(&req, &out)) |err_name| {
            return fail("slide learn: {s}\n", .{err_name});
        }
        defer {
            if (out.subject.len > 0) gpa.free(out.subject);
            if (out.expected_value.len > 0) gpa.free(out.expected_value);
            if (out.message.len > 0) gpa.free(out.message);
        }
        try writeOut(io, "recalled:  {} (saved: {}, fact_id: {d})\n", .{ out.recalled, out.saved, out.fact_id });
        try writeOut(io, "subject:   {s}  |  expected_value: {s}\n", .{ out.subject, out.expected_value });
        try writeOut(io, "checks:    held {d}/{d}, steady {d}/{d}, layers {d}, final_loss {d:.4}\n", .{
            out.held_passed, out.held_total, out.steady_passed, out.steady_total, out.layers_used, out.final_loss,
        });
        try writeOut(io, "timings:   read={d}ms fit={d}ms values={d}ms check={d}ms save={d}ms\n", .{
            out.read_ms, out.fit_ms, out.values_ms, out.check_ms, out.save_ms,
        });
        try writeOut(io, "message:   {s}\n", .{out.message});
        if (!out.recalled) return error.SlideCliFailed;
    } else if (std.mem.eql(u8, sub, "audit")) {
        var graph_path: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--graph") and i + 1 < args.len) {
                i += 1;
                graph_path = args[i];
            } else return fail("slide audit: unknown argument '{s}'\n{s}", .{ args[i], usage });
        }
        const st = slide.status(a, io, dir) catch |e| return fail("slide audit: {s}\n", .{describeError(e)});
        const gpath = graph_path orelse try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, pocket_io.default_graph_name });
        var graph = pocket_io.FactGraph.load(gpa, io, gpath) catch |e| return fail("slide audit: {s}\n", .{describeError(e)});
        defer graph.deinit(gpa);
        const pocket_n = st.learned_neurons orelse 0;
        var total_slots_used: usize = 0;
        const layer_counts = try a.alloc(usize, st.expert_count);
        @memset(layer_counts, 0);
        for (graph.facts.items) |f| {
            for (f.placements) |p| {
                total_slots_used += 1;
                if (p.layer < layer_counts.len) layer_counts[p.layer] += 1;
            }
        }
        try writeOut(io, "dir:           {s}\n", .{dir});
        try writeOut(io, "pocket_width:  {d} neurons/layer ({d} layers, {d} total slots)\n", .{ pocket_n, st.expert_count, pocket_n * st.expert_count });
        try writeOut(io, "facts:         {d} learned ({d} neuron slots occupied)\n", .{ graph.facts.items.len, total_slots_used });
        for (graph.facts.items) |f| {
            try writeOut(io, "  #{d} [{s}] -> '{s}' ({d} neurons, {d} replay qs)\n", .{ f.id, f.subject, f.expected_value, f.placements.len, f.questions.len });
        }
        try writeOut(io, "layer_occupancy:\n", .{});
        for (layer_counts, 0..) |cnt, l| {
            if (cnt > 0) try writeOut(io, "  layer {d:>2}: {d}/{d}\n", .{ l, cnt, pocket_n });
        }
    } else if (std.mem.eql(u8, sub, "rollback")) {
        if (args.len > 2) return fail("slide rollback: unexpected argument '{s}'\n{s}", .{ args[2], usage });
        const lock = pocket_io.FolderLock.acquire(gpa, dir) catch |e| return fail("slide rollback: {s}\n", .{describeError(e)});
        defer lock.release();
        const n = pocket_io.rollback(gpa, io, dir) catch |e| return fail("slide rollback: {s}\n", .{describeError(e)});
        try writeOut(io, "rolled back {d} original file(s) in {s}\n", .{ n, dir });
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
        error.NoSnapshot => "no .mlx-slide-original/ rollback snapshot found",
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
