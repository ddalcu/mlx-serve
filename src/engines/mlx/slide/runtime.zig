//! Living Weights engine runtime bridge:
//!   - Offline CLI runner (`slideLearnOfflineAbi`) for `mlx-serve slide learn <dir> --text "..."`
//!   - Live server-side learner & fact deletion (`deleteFactOnDisk`)

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const local = @import("../../../sdk/util/io_util.zig").local;
const host = @import("../../../host/engines/mlx.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const chat_mod = @import("../../../host/chat/chat.zig");
const plugin_driver = @import("../plugin/driver.zig");
const generate_mod = @import("../generate.zig");
const learner = @import("learner.zig");
const pocket_io = @import("../../../sdk/living/pocket_io.zig");
const slide_weights = @import("../../../sdk/weights/slide.zig");
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;

const max_facts_loaded: usize = 8;

pub fn slideLearnOfflineAbi(req: *const host.SlideLearnReq, out: *host.SlideLearnOut) ?[]const u8 {
    runOffline(req, out) catch |e| return @errorName(e);
    return null;
}

pub fn slideLearnLoadedAbi(lm: *LoadedModel, req: *const host.SlideLearnReq, out: *host.SlideLearnOut) ?[]const u8 {
    runOnLoaded(lm, req, out) catch |e| return @errorName(e);
    return null;
}

fn runOnLoaded(lm: *LoadedModel, req: *const host.SlideLearnReq, out: *host.SlideLearnOut) !void {
    const io = local(req.io);
    const gpa = req.allocator;
    const xfm = lm.transformer orelse return error.ModelNotLoaded;
    const tok = lm.tokenizer orelse return error.ModelNotLoaded;
    const chat_cfg = lm.chat_config orelse return error.ModelNotLoaded;
    const cfg = lm.config orelse return error.ModelNotLoaded;
    if (xfm.plugin == null) return error.PluginRequiredForSlide;

    var bridge: ProgressBridge = undefined;
    var p_ctx: ?*anyopaque = null;
    var p_fn: ?learner.ProgressFn = null;
    if (req.progress_fn) |pf| {
        bridge = .{ .ctx = req.progress_ctx, .fn_ptr = pf };
        p_ctx = &bridge;
        p_fn = ProgressBridge.forward;
    }

    var facts: std.ArrayList([]const u8) = .empty;
    defer facts.deinit(gpa);
    splitSentences(req.fact_text, gpa, &facts) catch {};
    if (facts.items.len == 0) try facts.append(gpa, req.fact_text);
    const n_facts = @min(facts.items.len, max_facts_loaded);

    var total_recalled: usize = 0;
    var total_saved: usize = 0;
    var last_res: learner.LearnOutcome = .{};
    for (facts.items[0..n_facts], 0..) |fact_str, fi| {
        const qs_for_fact = if (n_facts == 1) req.questions else &[_][]const u8{};
        var res = try learner.learnFact(gpa, io, xfm, tok, chat_cfg, req.model_dir, .{
            .fact_text = fact_str,
            .questions = qs_for_fact,
            .graph_path = req.graph_path,
            .neurons_on_init = req.neurons_on_init,
            .allow_auto_init = req.allow_auto_init,
            .per_fact = req.per_fact,
            .max_steps = req.max_steps,
            .progress_ctx = p_ctx,
            .progress_fn = p_fn,
        });
        if (res.recalled) total_recalled += 1;
        if (res.saved) {
            total_saved += 1;
            if (fi + 1 < n_facts) {
                xfm.deinit();
                xfm.* = try plugin_driver.loadWith(io, gpa, cfg, req.model_dir, mlx.gpuStream(), null);
                generate_mod.installSuppressMask(xfm, tok, chat_cfg.chat_template, cfg.eosTokenSlice());
            }
        }
        if (fi + 1 < n_facts) {
            res.deinit(gpa);
        } else {
            last_res = res;
        }
    }
    if (n_facts > 1) {
        if (last_res.message.len > 0) gpa.free(last_res.message);
        last_res.message = try std.fmt.allocPrint(gpa, "learned {d}/{d} facts from document ({d} saved)", .{
            total_recalled, n_facts, total_saved,
        });
        last_res.recalled = total_recalled > 0;
        last_res.saved = total_saved > 0;
    }
    out.* = .{
        .recalled = last_res.recalled,
        .saved = last_res.saved,
        .fact_id = last_res.fact_id,
        .subject = last_res.subject,
        .expected_value = last_res.expected_value,
        .held_passed = last_res.held_passed,
        .held_total = last_res.held_total,
        .steady_passed = last_res.steady_passed,
        .steady_total = last_res.steady_total,
        .layers_used = last_res.layers_used,
        .final_loss = last_res.final_loss,
        .read_ms = last_res.read_ms,
        .fit_ms = last_res.fit_ms,
        .values_ms = last_res.values_ms,
        .check_ms = last_res.check_ms,
        .save_ms = last_res.save_ms,
        .message = last_res.message,
    };
}

pub fn slideDeleteFactAbi(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, graph_path: []const u8, fact_id: u32, found: *bool) ?[]const u8 {
    found.* = deleteFactOnDisk(gpa, local(io), model_dir, graph_path, fact_id) catch |e| return @errorName(e);
    return null;
}

const ProgressBridge = struct {
    ctx: ?*anyopaque,
    fn_ptr: host.SlideProgressFn,

    fn forward(ctx_ptr: ?*anyopaque, ev: learner.ProgressEvent) void {
        const b: *const ProgressBridge = @ptrCast(@alignCast(ctx_ptr.?));
        b.fn_ptr(b.ctx, ev.phase, ev.at, ev.of, ev.detail);
    }
};

fn runOffline(req: *const host.SlideLearnReq, out: *host.SlideLearnOut) !void {
    const io = local(req.io);
    const gpa = req.allocator;

    var config = try model_mod.parseConfig(io, gpa, req.model_dir);
    defer config.deinit(gpa);
    if (config.plugin == null) return error.PluginRequiredForSlide;

    var tok = try tokenizer_mod.loadTokenizerAny(io, gpa, req.model_dir);
    defer tok.deinit();

    var chat_cfg = try chat_mod.loadChatConfig(io, gpa, req.model_dir);
    defer chat_cfg.deinit();
    config.applyTokenizer(&tok, chat_cfg.eos_token);

    log.info("[slide] loading model from {s}...\n", .{req.model_dir});
    var xfm = try plugin_driver.loadWith(io, gpa, &config, req.model_dir, mlx.gpuStream(), null);
    defer xfm.deinit();

    generate_mod.installSuppressMask(&xfm, &tok, chat_cfg.chat_template, config.eosTokenSlice());
    _ = mlx.applyWiredPolicy();

    var bridge: ProgressBridge = undefined;
    var p_ctx: ?*anyopaque = null;
    var p_fn: ?learner.ProgressFn = null;
    if (req.progress_fn) |pf| {
        bridge = .{ .ctx = req.progress_ctx, .fn_ptr = pf };
        p_ctx = &bridge;
        p_fn = ProgressBridge.forward;
    }

    var facts: std.ArrayList([]const u8) = .empty;
    defer facts.deinit(gpa);
    splitSentences(req.fact_text, gpa, &facts) catch {};
    if (facts.items.len == 0) try facts.append(gpa, req.fact_text);

    var total_recalled: usize = 0;
    var total_saved: usize = 0;
    var last_res: learner.LearnOutcome = .{};
    for (facts.items, 0..) |fact_str, fi| {
        const qs_for_fact = if (facts.items.len == 1) req.questions else &[_][]const u8{};
        var res = try learner.learnFact(gpa, io, &xfm, &tok, &chat_cfg, req.model_dir, .{
            .fact_text = fact_str,
            .questions = qs_for_fact,
            .graph_path = req.graph_path,
            .neurons_on_init = req.neurons_on_init,
            .per_fact = req.per_fact,
            .max_steps = req.max_steps,
            .progress_ctx = p_ctx,
            .progress_fn = p_fn,
        });
        if (res.recalled) total_recalled += 1;
        if (res.saved) {
            total_saved += 1;
            // Reload xfm from the updated shards before the next fact so prior-fact replay
            // reads and verifies against the live saved pocket weights on disk!
            if (fi + 1 < facts.items.len) {
                xfm.deinit();
                xfm = try plugin_driver.loadWith(io, gpa, &config, req.model_dir, mlx.gpuStream(), null);
                generate_mod.installSuppressMask(&xfm, &tok, chat_cfg.chat_template, config.eosTokenSlice());
            }
        }
        if (fi + 1 < facts.items.len) {
            res.deinit(gpa);
        } else {
            last_res = res;
        }
    }
    if (facts.items.len > 1) {
        if (last_res.message.len > 0) gpa.free(last_res.message);
        last_res.message = try std.fmt.allocPrint(gpa, "learned {d}/{d} facts from document ({d} saved)", .{
            total_recalled, facts.items.len, total_saved,
        });
        last_res.recalled = total_recalled > 0;
        last_res.saved = total_saved > 0;
    }
    out.* = .{
        .recalled = last_res.recalled,
        .saved = last_res.saved,
        .fact_id = last_res.fact_id,
        .subject = last_res.subject,
        .expected_value = last_res.expected_value,
        .held_passed = last_res.held_passed,
        .held_total = last_res.held_total,
        .steady_passed = last_res.steady_passed,
        .steady_total = last_res.steady_total,
        .layers_used = last_res.layers_used,
        .final_loss = last_res.final_loss,
        .read_ms = last_res.read_ms,
        .fit_ms = last_res.fit_ms,
        .values_ms = last_res.values_ms,
        .check_ms = last_res.check_ms,
        .save_ms = last_res.save_ms,
        .message = last_res.message,
    };
    last_res = .{};
}

fn splitSentences(text: []const u8, gpa: std.mem.Allocator, out: *std.ArrayList([]const u8)) !void {
    var start: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        const is_end = (c == '\n') or ((c == '.' or c == '!' or c == '?') and (i + 1 == text.len or std.ascii.isWhitespace(text[i + 1])));
        if (is_end) {
            const seg = std.mem.trim(u8, text[start .. i + 1], " \t\r\n");
            if (seg.len >= 8) try out.append(gpa, seg);
            start = i + 1;
        }
    }
    if (start < text.len) {
        const tail = std.mem.trim(u8, text[start..], " \t\r\n");
        if (tail.len >= 8) try out.append(gpa, tail);
    }
}

/// Deletes a learned fact's neurons from the widened shards on disk (zeroing those neuron slots
/// in-place) and removes it from the FactGraph JSON ledger.
pub fn deleteFactOnDisk(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, graph_path: []const u8, fact_id: u32) !bool {
    var graph = try pocket_io.FactGraph.load(gpa, io, graph_path);
    defer graph.deinit(gpa);

    const pls = graph.removeFact(gpa, fact_id) orelse return false;
    defer gpa.free(pls);

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const cfg = try slide_weights.inspectConfig(a, io, model_dir);
    const neurons = cfg.learned_neurons orelse return error.NotWidened;
    const disc = try slide_weights.discoverExperts(a, io, model_dir, cfg);
    if (disc.experts.len == 0) return error.NoSharedExperts;
    const swiglu = disc.experts[0].inputs.len >= 2;

    var config = try model_mod.parseConfig(io, gpa, model_dir);
    defer config.deinit(gpa);
    const hidden: usize = config.hidden_size;

    var layer_pockets: std.ArrayList(pocket_io.LayerPocket) = .empty;
    defer {
        for (layer_pockets.items) |lp| {
            if (lp.gate) |gb| gpa.free(gb);
            gpa.free(lp.up);
            gpa.free(lp.down);
        }
        layer_pockets.deinit(gpa);
    }

    for (pls) |pl| {
        const ex_idx = findExpertIdx(disc.experts, pl.layer) orelse pl.layer;
        const g_buf = if (swiglu) try gpa.alloc(f32, neurons * hidden) else null;
        const u_buf = try gpa.alloc(f32, neurons * hidden);
        const d_buf = try gpa.alloc(f32, neurons * hidden);
        try pocket_io.readLayerPocket(gpa, io, model_dir, ex_idx, hidden, g_buf, u_buf, d_buf);

        if (pl.neuron < neurons) {
            if (g_buf) |gb| @memset(gb[pl.neuron * hidden ..][0..hidden], 0);
            @memset(u_buf[pl.neuron * hidden ..][0..hidden], 0);
            @memset(d_buf[pl.neuron * hidden ..][0..hidden], 0);
        }
        try layer_pockets.append(gpa, .{ .expert_idx = ex_idx, .gate = g_buf, .up = u_buf, .down = d_buf });
    }

    _ = try pocket_io.writePocketsInPlace(gpa, io, model_dir, hidden, layer_pockets.items);
    try graph.save(gpa, io, graph_path);
    return true;
}

fn findExpertIdx(experts: []const slide_weights.ExpertSpec, layer: usize) ?usize {
    var buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&buf, ".layers.{d}.", .{layer}) catch return null;
    for (experts, 0..) |ex, i| {
        if (std.mem.indexOf(u8, ex.base, needle) != null) return i;
    }
    return null;
}
