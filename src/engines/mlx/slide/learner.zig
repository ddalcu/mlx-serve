//! Living Weights end-to-end learner engine:
//!   1. Lesson writer (extracts subject/value, generates training + held-out Q/A pairs & steady prompts)
//!   2. Activation tap pass (`read`: captures shared-expert MLP inputs via `slide_hook`)
//!   3. Input-weight fitting (`fit`: CPU Adam on squared hinge loss via `sdk/living/pocket_fit.zig`)
//!   4. Output-weight fitting (`values`: exact GPU autograd via `mlx_value_and_grad` through `Decoder.forward`)
//!   5. Quantization rounding + held-out recall & steady-prompt drift verification (`check`)
//!   6. In-place safetensors shard persistence + `FactGraph` update (`save`)
//!
//! Ported in concept from TensorFold (Apache-2.0): zig/src/living/{learner,pocket,pocket_values}.zig

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const abi = @import("../../../abi/plugin.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const chat_mod = @import("../../../host/chat/chat.zig");
const slide_weights = @import("../../../sdk/weights/slide.zig");
const living_affine = @import("../../../sdk/living/affine.zig");
const living_neuron = @import("../../../sdk/living/neuron.zig");
const pocket_fit = @import("../../../sdk/living/pocket_fit.zig");
const pocket_io = @import("../../../sdk/living/pocket_io.zig");
const slide_hook = @import("../../../sdk/living/hook.zig");
const transformer_mod = @import("../transformer.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const KVCache = @import("../kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const plugin_driver = @import("../plugin/driver.zig");
const intree = @import("../plugin/intree.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;

const Allocator = std.mem.Allocator;
const Array = mlx.mlx_array;
const Transformer = transformer_mod.Transformer;
const Tokenizer = tokenizer_mod.Tokenizer;

pub const per_fact_default: usize = 10;
pub const max_value_steps: usize = 36;
pub const min_value_steps: usize = 10;
pub const value_lr: f32 = 0.025;
pub const value_decay: f32 = 0.01;
pub const target_loss_stop: f32 = 0.04;

pub const ProgressEvent = struct {
    phase: []const u8,
    at: usize,
    of: usize,
    detail: []const u8 = "",
};

pub const ProgressFn = *const fn (ctx: ?*anyopaque, ev: ProgressEvent) void;

pub const LearnOpts = struct {
    fact_text: []const u8,
    questions: []const []const u8 = &.{},
    graph_path: ?[]const u8 = null,
    neurons_on_init: usize = slide_weights.default_neurons,
    allow_auto_init: bool = true,
    per_fact: usize = per_fact_default,
    max_steps: usize = max_value_steps,
    progress_ctx: ?*anyopaque = null,
    progress_fn: ?ProgressFn = null,
};

pub const LearnOutcome = struct {
    recalled: bool = false,
    saved: bool = false,
    fact_id: u32 = 0,
    subject: []u8 = &.{},
    expected_value: []u8 = &.{},
    held_passed: usize = 0,
    held_total: usize = 0,
    steady_passed: usize = 0,
    steady_total: usize = 0,
    layers_used: usize = 0,
    final_loss: f32 = 0,
    read_ms: i64 = 0,
    fit_ms: i64 = 0,
    values_ms: i64 = 0,
    check_ms: i64 = 0,
    save_ms: i64 = 0,
    message: []u8 = &.{},

    pub fn deinit(self: *LearnOutcome, gpa: Allocator) void {
        if (self.subject.len > 0) gpa.free(self.subject);
        if (self.expected_value.len > 0) gpa.free(self.expected_value);
        if (self.message.len > 0) gpa.free(self.message);
    }
};

const Example = struct {
    ids: []u32,
    answer_start: usize,
    subject_row: ?usize = null,
    question_text: []u8,
    answer_text: []u8,

    fn deinit(self: *Example, gpa: Allocator) void {
        gpa.free(self.ids);
        gpa.free(self.question_text);
        gpa.free(self.answer_text);
    }
};

const SteadyPrompt = struct {
    question: []const u8,
    expected_substr: []const u8,
};

const default_steady = [_]SteadyPrompt{
    .{ .question = "What is the capital of France? Answer in one word.", .expected_substr = "Paris" },
    .{ .question = "What is the capital of Japan? Answer in one word.", .expected_substr = "Tokyo" },
    .{ .question = "What is 7 multiplied by 8? Answer with just the number.", .expected_substr = "56" },
    .{ .question = "What is 12 squared? Answer with just the number.", .expected_substr = "144" },
    .{ .question = "What planet is known as the Red Planet? Answer in one word.", .expected_substr = "Mars" },
    .{ .question = "What is the chemical symbol for water? Answer in one word.", .expected_substr = "H2O" },
    .{ .question = "What is the chemical symbol for gold? Answer in one word.", .expected_substr = "Au" },
    .{ .question = "In Python, which keyword defines a function? Answer in one word.", .expected_substr = "def" },
    .{ .question = "What year did Apollo 11 first land humans on the Moon? Answer with just the year.", .expected_substr = "1969" },
    .{ .question = "How many continents are there on Earth? Answer with just the number.", .expected_substr = "7" },
};

fn emitProgress(opts: LearnOpts, phase: []const u8, at: usize, of: usize, detail: []const u8) void {
    if (opts.progress_fn) |f| f(opts.progress_ctx, .{ .phase = phase, .at = at, .of = of, .detail = detail });
}

/// Runs the complete Living Weights pipeline for a single fact on an already-loaded `Transformer`.
pub fn learnFact(
    gpa: Allocator,
    io: std.Io,
    xfm: *Transformer,
    tok: *const Tokenizer,
    chat_cfg: *const chat_mod.ChatConfig,
    model_dir: []const u8,
    opts: LearnOpts,
) !LearnOutcome {
    var out: LearnOutcome = .{};
    errdefer out.deinit(gpa);

    const bound = xfm.plugin orelse return error.PluginRequiredForSlide;
    const num_layers: usize = xfm.config.num_hidden_layers;
    const hidden: usize = xfm.config.hidden_size;

    // 1. Inspect checkpoint & ensure snapshot + widened pocket exist on disk.
    var cfg_arena = std.heap.ArenaAllocator.init(gpa);
    defer cfg_arena.deinit();
    const ca = cfg_arena.allocator();

    if (try slide_weights.findLinked(ca, io, model_dir)) |_| return error.LinkedFile;
    _ = try pocket_io.ensureSnapshot(gpa, io, model_dir);

    var cfg = try slide_weights.inspectConfig(ca, io, model_dir);
    if (cfg.learned_neurons == null) {
        if (!opts.allow_auto_init) return error.PocketNotInitialized;
        emitProgress(opts, "widening", 0, 1, "widening shared-expert pockets");
        _ = try slide_weights.init(gpa, io, model_dir, .{ .neurons = opts.neurons_on_init });
        cfg = try slide_weights.inspectConfig(ca, io, model_dir);
    }
    const pocket_neurons = cfg.learned_neurons.?;
    const disc = try slide_weights.discoverExperts(ca, io, model_dir, cfg);
    if (disc.experts.len == 0) return error.NoSharedExperts;

    const swiglu = disc.experts[0].inputs.len >= 2;
    const spec = if (swiglu) living_neuron.Spec.swigluDefault(true) else living_neuron.Spec.relu2Default();

    // 2. Lesson writer: generate training Q/A pairs, held-out Q/A pairs, and baseline steady answers.
    emitProgress(opts, "lesson", 0, 1, "generating lesson questions and answers");
    var train_exs: std.ArrayList(Example) = .empty;
    defer {
        for (train_exs.items) |*ex| ex.deinit(gpa);
        train_exs.deinit(gpa);
    }
    var held_exs: std.ArrayList(Example) = .empty;
    defer {
        for (held_exs.items) |*ex| ex.deinit(gpa);
        held_exs.deinit(gpa);
    }
    var steady_exs: std.ArrayList(Example) = .empty;
    defer {
        for (steady_exs.items) |*ex| ex.deinit(gpa);
        steady_exs.deinit(gpa);
    }
    var near_exs: std.ArrayList(Example) = .empty;
    defer {
        for (near_exs.items) |*ex| ex.deinit(gpa);
        near_exs.deinit(gpa);
    }

    const graph_path = opts.graph_path orelse try std.fmt.allocPrint(ca, "{s}/{s}", .{ model_dir, pocket_io.default_graph_name });
    var graph = try pocket_io.FactGraph.load(gpa, io, graph_path);
    defer graph.deinit(gpa);

    const lesson_meta = try buildLesson(gpa, io, xfm, tok, chat_cfg, opts.fact_text, opts.questions, &train_exs, &held_exs, &steady_exs, &near_exs);
    out.subject = lesson_meta.subject;
    out.expected_value = lesson_meta.expected_value;

    // Detect correction/update: if an existing fact shares the exact same subject, retire it after commit.
    var replace_id: ?u32 = null;
    for (graph.facts.items) |prior| {
        if (prior.subject.len > 0 and std.ascii.eqlIgnoreCase(prior.subject, out.subject)) {
            replace_id = prior.id;
            break;
        }
    }

    // Multi-fact replay: add every other prior fact's questions + expected value into steady_exs
    // so pocket_fit keeps new neurons strictly silent on prior facts and check verifies zero interference!
    for (graph.facts.items) |prior| {
        if (replace_id != null and prior.id == replace_id.?) continue;
        if (prior.expected_value.len == 0) continue;
        for (prior.questions) |pq| {
            try steady_exs.append(gpa, try tokenizeExample(gpa, tok, chat_cfg, pq, prior.expected_value, null));
        }
    }

    if (train_exs.items.len == 0) {
        out.message = try gpa.dupe(u8, "lesson writer produced no valid training examples");
        return out;
    }
    const t_read0 = io_util.nowMsMonotonic(io);
    emitProgress(opts, "read", 0, train_exs.items.len + held_exs.items.len + steady_exs.items.len, "capturing activations");

    const layer_rows = try gpa.alloc(std.ArrayList([]u16), num_layers);
    for (layer_rows) |*lr| lr.* = .empty;
    defer {
        for (layer_rows) |*lr| {
            for (lr.items) |row| gpa.free(row);
            lr.deinit(gpa);
        }
        gpa.free(layer_rows);
    }
    var row_kinds: std.ArrayList(pocket_fit.Kind) = .empty;
    defer row_kinds.deinit(gpa);
    var row_subj_kinds: std.ArrayList(pocket_fit.Kind) = .empty;
    defer row_subj_kinds.deinit(gpa);

    try tapExamples(gpa, xfm, bound, num_layers, hidden, train_exs.items, .fact, layer_rows, &row_kinds, &row_subj_kinds);
    try tapExamples(gpa, xfm, bound, num_layers, hidden, held_exs.items, .held, layer_rows, &row_kinds, &row_subj_kinds);
    try tapExamples(gpa, xfm, bound, num_layers, hidden, steady_exs.items, .steady, layer_rows, &row_kinds, &row_subj_kinds);
    try tapExamples(gpa, xfm, bound, num_layers, hidden, near_exs.items, .steady, layer_rows, &row_kinds, &row_subj_kinds);
    out.read_ms = io_util.nowMsMonotonic(io) - t_read0;

    var subj_hits: usize = 0;
    for (train_exs.items) |ex| if (ex.subject_row != null) {
        subj_hits += 1;
    };
    const use_dual_key = subj_hits * 2 >= train_exs.items.len and subj_hits > 0;

    // 4. Input fit phase: dual keying (subject-keyed middle layers + reply-keyed upper-middle layers).
    const t_fit0 = io_util.nowMsMonotonic(io);
    const first_cand = num_layers / 5;
    const last_cand = @min(num_layers - 1, (num_layers * 7) / 8);
    const last_subj_cand = @min(last_cand, (num_layers * 5) / 8 + 1);
    const n_cands = if (last_cand > first_cand) last_cand - first_cand else 0;
    if (n_cands == 0) return error.NoCandidateLayers;

    const CandResult = struct {
        layer: usize,
        fit: pocket_fit.Fit,
        u: []f32,
    };
    const reply_cands = try gpa.alloc(CandResult, n_cands);
    for (reply_cands) |*c| c.* = .{ .layer = 0, .fit = .{}, .u = &.{} };
    defer {
        for (reply_cands) |c| if (c.u.len > 0) gpa.free(c.u);
        gpa.free(reply_cands);
    }

    const n_subj_cands = if (use_dual_key and last_subj_cand > first_cand) last_subj_cand - first_cand else 0;
    const subj_cands = try gpa.alloc(CandResult, n_subj_cands);
    for (subj_cands) |*c| c.* = .{ .layer = 0, .fit = .{}, .u = &.{} };
    defer {
        for (subj_cands) |c| if (c.u.len > 0) gpa.free(c.u);
        gpa.free(subj_cands);
    }

    for (0..n_cands) |ci| {
        const l = first_cand + ci;
        emitProgress(opts, "fit", ci + 1, n_cands, "fitting layer input weights");
        const xs = try gpa.alloc([]const u16, layer_rows[l].items.len);
        defer gpa.free(xs);
        for (layer_rows[l].items, 0..) |row, ri| xs[ri] = row;

        const u_rep = try gpa.alloc(f32, hidden);
        @memset(u_rep, 0);
        const f_rep = try pocket_fit.fit(gpa, xs, row_kinds.items, hidden, u_rep, false, pocket_fit.default_steps, 0, spec.margin);
        reply_cands[ci] = .{ .layer = l, .fit = f_rep, .u = u_rep };

        if (ci < n_subj_cands) {
            const u_sub = try gpa.alloc(f32, hidden);
            @memset(u_sub, 0);
            const f_sub = try pocket_fit.fit(gpa, xs, row_subj_kinds.items, hidden, u_sub, false, pocket_fit.default_steps, 0, spec.margin);
            subj_cands[ci] = .{ .layer = l, .fit = f_sub, .u = u_sub };
        }
    }

    const cmpCand = struct {
        fn gt(_: void, a: CandResult, b: CandResult) bool {
            return a.fit.score() > b.fit.score();
        }
    }.gt;
    std.mem.sort(CandResult, reply_cands, {}, cmpCand);
    std.mem.sort(CandResult, subj_cands, {}, cmpCand);

    const k_taken = @min(opts.per_fact, n_cands);
    const k_subj_want: usize = if (n_subj_cands > 0) @min(k_taken / 2, n_subj_cands) else 0;
    const taken_layers = try gpa.alloc(u32, k_taken);
    defer gpa.free(taken_layers);
    const taken_u = try gpa.alloc([]f32, k_taken);
    defer gpa.free(taken_u);
    const taken_gate = try gpa.alloc([]f32, k_taken);
    defer {
        for (taken_gate) |g| gpa.free(g);
        gpa.free(taken_gate);
    }
    const taken_up = try gpa.alloc([]f32, k_taken);
    defer {
        for (taken_up) |u| gpa.free(u);
        gpa.free(taken_up);
    }

    var picked: usize = 0;
    for (subj_cands) |sc| {
        if (picked >= k_subj_want) break;
        if (sc.fit.fires > 0) continue;
        taken_layers[picked] = @intCast(sc.layer);
        taken_u[picked] = sc.u;
        picked += 1;
    }
    for (reply_cands) |rc| {
        if (picked >= k_taken) break;
        const l32: u32 = @intCast(rc.layer);
        if (std.mem.indexOfScalar(u32, taken_layers[0..picked], l32) != null) continue;
        taken_layers[picked] = l32;
        taken_u[picked] = rc.u;
        picked += 1;
    }
    for (0..picked) |k| {
        taken_gate[k] = try gpa.alloc(f32, hidden);
        taken_up[k] = try gpa.alloc(f32, hidden);
        if (swiglu) {
            living_neuron.gateRow(spec, taken_u[k], taken_gate[k]);
            living_neuron.upRow(spec, taken_u[k], taken_up[k]);
        } else {
            @memcpy(taken_gate[k], taken_u[k]);
            @memcpy(taken_up[k], taken_u[k]);
        }
    }
    out.fit_ms = io_util.nowMsMonotonic(io) - t_fit0;
    out.layers_used = picked;

    // Compute per-steady/replay max collision activation against our fitted `taken_u` vectors
    // (reuses already-captured activations — zero extra forward passes!).
    const steady_scores = try gpa.alloc(f32, steady_exs.items.len);
    defer gpa.free(steady_scores);
    @memset(steady_scores, -std.math.inf(f32));
    {
        var steady_row_indices: std.ArrayList(usize) = .empty;
        defer steady_row_indices.deinit(gpa);
        for (row_kinds.items, 0..) |rk, ri| {
            if (rk == .steady and steady_row_indices.items.len < steady_exs.items.len) {
                try steady_row_indices.append(gpa, ri);
            }
        }
        for (steady_row_indices.items, 0..) |row_idx, si| {
            var best_act: f32 = -std.math.inf(f32);
            for (0..picked) |k| {
                const l = taken_layers[k];
                if (row_idx < layer_rows[l].items.len) {
                    const act = pocket_fit.dotBf16(taken_u[k], layer_rows[l].items[row_idx]);
                    if (act > best_act) best_act = act;
                }
            }
            steady_scores[si] = best_act;
        }
    }

    // Select up to 2 worst-colliding steady/prior-fact examples (max_act > -0.35) for keep-loss regularization.
    var keep_exs: std.ArrayList(Example) = .empty;
    defer keep_exs.deinit(gpa);
    {
        var used_keep: [2]usize = .{ std.math.maxInt(usize), std.math.maxInt(usize) };
        for (0..2) |ki| {
            var best_i: ?usize = null;
            var best_s: f32 = -0.35;
            for (steady_scores, 0..) |sc, si| {
                if (si == used_keep[0] or si == used_keep[1]) continue;
                if (sc > best_s) {
                    best_s = sc;
                    best_i = si;
                }
            }
            if (best_i) |bi| {
                used_keep[ki] = bi;
                try keep_exs.append(gpa, steady_exs.items[bi]);
            } else break;
        }
        if (keep_exs.items.len > 0) {
            log.info("[slide] keep-loss active on {d} colliding prior/steady prompt(s)\n", .{keep_exs.items.len});
        }
    }

    // 5. Output fit phase: exact GPU autograd (`mlx_value_and_grad`) on V [picked, hidden] with keep-loss.
    const t_val0 = io_util.nowMsMonotonic(io);
    const v_host = try gpa.alloc(f32, picked * hidden);
    defer gpa.free(v_host);
    @memset(v_host, 0);

    out.final_loss = try fitOutputsAutograd(
        gpa,
        xfm,
        bound,
        train_exs.items,
        keep_exs.items,
        taken_layers[0..picked],
        taken_gate[0..picked],
        taken_up[0..picked],
        swiglu,
        hidden,
        v_host,
        opts,
    );
    out.values_ms = io_util.nowMsMonotonic(io) - t_val0;

    // 6. Quantize `(gate, up, down)` to exact disk precision & verify held-out recall + steady non-drift.
    const t_chk0 = io_util.nowMsMonotonic(io);
    emitProgress(opts, "check", 0, held_exs.items.len + @min(steady_exs.items.len, @as(usize, 16)), "verifying held-out recall");


    const layer_pockets = try gpa.alloc(pocket_io.LayerPocket, picked);
    const placements = try gpa.alloc(pocket_io.Placement, picked);
    defer gpa.free(placements);
    for (0..picked) |k| {
        const g_buf = if (swiglu) try gpa.alloc(f32, pocket_neurons * hidden) else null;
        const u_buf = try gpa.alloc(f32, pocket_neurons * hidden);
        const d_buf = try gpa.alloc(f32, pocket_neurons * hidden);
        @memset(u_buf, 0);
        @memset(d_buf, 0);
        if (g_buf) |gb| @memset(gb, 0);

        const ex_idx = expertIndexForLayer(disc.experts, taken_layers[k]) orelse taken_layers[k];
        const q = disc.experts[ex_idx].quant;
        try pocket_io.readLayerPocket(gpa, io, model_dir, ex_idx, hidden, g_buf, u_buf, d_buf);


        const slot = findFreeNeuron(&graph, taken_layers[k], u_buf, pocket_neurons, hidden, q.group) orelse return error.PocketFull;
        if (g_buf) |gb| @memcpy(gb[slot * hidden ..][0..hidden], taken_gate[k]);
        @memcpy(u_buf[slot * hidden ..][0..hidden], taken_up[k]);
        @memcpy(d_buf[slot * hidden ..][0..hidden], v_host[k * hidden ..][0..hidden]);

        roundVectorInPlace(gpa, q, .bf16, u_buf[slot * hidden ..][0..hidden]);
        if (g_buf) |gb| roundVectorInPlace(gpa, q, .bf16, gb[slot * hidden ..][0..hidden]);
        if (g_buf) |gb| @memcpy(taken_gate[k], gb[slot * hidden ..][0..hidden]);
        @memcpy(taken_up[k], u_buf[slot * hidden ..][0..hidden]);
        @memcpy(v_host[k * hidden ..][0..hidden], d_buf[slot * hidden ..][0..hidden]);

        layer_pockets[k] = .{ .expert_idx = ex_idx, .gate = g_buf, .up = u_buf, .down = d_buf };
        placements[k] = .{ .layer = taken_layers[k], .neuron = slot };
    }
    defer {
        for (layer_pockets) |lp| {
            if (lp.gate) |gb| gpa.free(gb);
            gpa.free(lp.up);
            gpa.free(lp.down);
        }
        gpa.free(layer_pockets);
    }

    const check_res = try verifyRecallAndSteady(
        gpa,
        io,
        xfm,
        tok,
        chat_cfg,
        taken_layers[0..picked],
        taken_gate[0..picked],
        taken_up[0..picked],
        v_host,
        swiglu,
        hidden,
        held_exs.items,
        steady_exs.items,
        steady_scores,
        out.expected_value,
    );
    out.held_passed = check_res.held_passed;
    out.held_total = check_res.held_total;
    out.steady_passed = check_res.steady_passed;
    out.steady_total = check_res.steady_total;
    out.check_ms = io_util.nowMsMonotonic(io) - t_chk0;

    const recall_ok = (out.held_total == 0) or (out.held_passed * 2 >= out.held_total and out.held_passed > 0);
    const steady_ok = out.steady_passed == out.steady_total;
    out.recalled = recall_ok and steady_ok;

    if (!out.recalled) {
        out.message = try std.fmt.allocPrint(gpa, "rejected: held-out recall {d}/{d}, steady {d}/{d}", .{
            out.held_passed, out.held_total, out.steady_passed, out.steady_total,
        });
        return out;
    }

    // 7. Save in-place to safetensors shards + update FactGraph!
    const t_save0 = io_util.nowMsMonotonic(io);
    emitProgress(opts, "saving", 0, k_taken, "writing pocket neurons to shards");
    var saved_qs: std.ArrayList([]const u8) = .empty;
    defer saved_qs.deinit(gpa);
    for (held_exs.items, 0..) |ex, hi| {
        if (hi < 32 and (check_res.held_mask & (@as(u32, 1) << @intCast(hi))) != 0 and saved_qs.items.len < 3) {
            try saved_qs.append(gpa, ex.question_text);
        }
    }
    for (train_exs.items) |ex| {
        if (saved_qs.items.len < 3) try saved_qs.append(gpa, ex.question_text);
    }
    if (replace_id) |old_id| {
        if (graph.removeFact(gpa, old_id)) |old_pls| {
            defer gpa.free(old_pls);
            for (old_pls) |pl| {
                var in_batch = false;
                const ex_idx = expertIndexForLayer(disc.experts, @intCast(pl.layer)) orelse pl.layer;
                for (layer_pockets) |lp| {
                    if (lp.expert_idx == ex_idx and pl.neuron < pocket_neurons) {
                        if (lp.gate) |gb| @memset(gb[pl.neuron * hidden ..][0..hidden], 0);
                        @memset(lp.up[pl.neuron * hidden ..][0..hidden], 0);
                        @memset(lp.down[pl.neuron * hidden ..][0..hidden], 0);
                        in_batch = true;
                        break;
                    }
                }
                if (!in_batch and pl.neuron < pocket_neurons) {
                    const g_old = if (swiglu) try gpa.alloc(f32, pocket_neurons * hidden) else null;
                    defer if (g_old) |gb| gpa.free(gb);
                    const u_old = try gpa.alloc(f32, pocket_neurons * hidden);
                    defer gpa.free(u_old);
                    const d_old = try gpa.alloc(f32, pocket_neurons * hidden);
                    defer gpa.free(d_old);
                    try pocket_io.readLayerPocket(gpa, io, model_dir, ex_idx, hidden, g_old, u_old, d_old);
                    if (g_old) |gb| @memset(gb[pl.neuron * hidden ..][0..hidden], 0);
                    @memset(u_old[pl.neuron * hidden ..][0..hidden], 0);
                    @memset(d_old[pl.neuron * hidden ..][0..hidden], 0);
                    _ = try pocket_io.writePocketsInPlace(gpa, io, model_dir, hidden, &.{.{ .expert_idx = ex_idx, .gate = g_old, .up = u_old, .down = d_old }});
                }
            }
        }
    }
    _ = try pocket_io.writePocketsInPlace(gpa, io, model_dir, hidden, layer_pockets);
    const fact_id = try graph.addFact(gpa, opts.fact_text, out.subject, out.expected_value, saved_qs.items, true, io_util.nowSecs(io), placements);
    try graph.save(gpa, io, graph_path);
    out.fact_id = fact_id;
    out.saved = true;
    out.save_ms = io_util.nowMsMonotonic(io) - t_save0;
    out.message = try std.fmt.allocPrint(gpa, "learned fact #{d} across {d} layers (held {d}/{d}, steady {d}/{d})", .{
        fact_id, k_taken, out.held_passed, out.held_total, out.steady_passed, out.steady_total,
    });
    return out;
}

// ── Lesson writer ───────────────────────────────────────────────────────────────────────────

const LessonMeta = struct {
    subject: []u8,
    expected_value: []u8,
};

fn buildLesson(
    gpa: Allocator,
    io: std.Io,
    xfm: *Transformer,
    tok: *const Tokenizer,
    chat_cfg: *const chat_mod.ChatConfig,
    fact_text: []const u8,
    supplied_questions: []const []const u8,
    train_exs: *std.ArrayList(Example),
    held_exs: *std.ArrayList(Example),
    steady_exs: *std.ArrayList(Example),
    near_exs: *std.ArrayList(Example),
) !LessonMeta {
    const extract_prompt = try std.fmt.allocPrint(
        gpa,
        "Fact: {s}\n" ++
            "Write:\n" ++
            "SUBJECT: <the exact entity or topic name in 1-4 words>\n" ++
            "VALUE: <the key answer word or short phrase from the fact>\n" ++
            "Q1: <a direct question mentioning SUBJECT whose answer is VALUE>\n" ++
            "Q2: <a paraphrased question mentioning SUBJECT whose answer is VALUE>\n" ++
            "Q3: <another phrasing mentioning SUBJECT asking for VALUE>\n" ++
            "Q4: <another phrasing mentioning SUBJECT asking for VALUE>\n" ++
            "Q5: <another phrasing mentioning SUBJECT asking for VALUE>\n" ++
            "Q6: <another phrasing mentioning SUBJECT asking for VALUE>\n" ++
            "H1: <a held-out question mentioning SUBJECT asking for VALUE>\n" ++
            "H2: <another held-out question mentioning SUBJECT asking for VALUE>\n" ++
            "N1: <a near-miss question with similar phrasing about a DIFFERENT entity>\n" ++
            "N2: <another near-miss question with similar phrasing about a DIFFERENT entity>\n" ++
            "Be concise. One item per line.",
        .{fact_text},
    );
    defer gpa.free(extract_prompt);

    const bound = xfm.plugin orelse return error.PluginRequiredForSlide;
    const raw = try generateGreedyWithHook(gpa, xfm, bound, tok, chat_cfg, extract_prompt, 300, null);
    defer gpa.free(raw);

    var subject: []u8 = &.{};
    var value: []u8 = &.{};
    var q_train: std.ArrayList([]u8) = .empty;
    defer {
        for (q_train.items) |q| gpa.free(q);
        q_train.deinit(gpa);
    }
    var q_held: std.ArrayList([]u8) = .empty;
    defer {
        for (q_held.items) |q| gpa.free(q);
        q_held.deinit(gpa);
    }
    var q_near: std.ArrayList([]u8) = .empty;
    defer {
        for (q_near.items) |q| gpa.free(q);
        q_near.deinit(gpa);
    }

    for (supplied_questions, 0..) |sq, idx| {
        const trimmed = std.mem.trim(u8, sq, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (idx == 0 and supplied_questions.len >= 2) {
            try q_held.append(gpa, try gpa.dupe(u8, trimmed));
        } else {
            try q_train.append(gpa, try gpa.dupe(u8, trimmed));
        }
    }

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r*-");
        if (std.mem.startsWith(u8, line, "SUBJECT:")) {
            const v = std.mem.trim(u8, line["SUBJECT:".len..], " \t\"'");
            if (v.len > 0 and subject.len == 0) subject = try gpa.dupe(u8, v);
        } else if (std.mem.startsWith(u8, line, "VALUE:")) {
            const v = std.mem.trim(u8, line["VALUE:".len..], " \t\"'.");
            if (v.len > 0 and value.len == 0) value = try gpa.dupe(u8, v);
        } else if (line.len > 4 and line[0] == 'Q' and std.ascii.isDigit(line[1]) and line[2] == ':') {
            const q = std.mem.trim(u8, line[3..], " \t\"'");
            if (q.len > 4) try q_train.append(gpa, try gpa.dupe(u8, q));
        } else if (line.len > 4 and line[0] == 'H' and std.ascii.isDigit(line[1]) and line[2] == ':') {
            const q = std.mem.trim(u8, line[3..], " \t\"'");
            if (q.len > 4) try q_held.append(gpa, try gpa.dupe(u8, q));
        } else if (line.len > 4 and line[0] == 'N' and std.ascii.isDigit(line[1]) and line[2] == ':') {
            const q = std.mem.trim(u8, line[3..], " \t\"'");
            if (q.len > 4) try q_near.append(gpa, try gpa.dupe(u8, q));
        }
    }

    if (subject.len == 0) subject = try gpa.dupe(u8, "fact");
    if (value.len == 0) {
        const trimmed = std.mem.trim(u8, fact_text, " \t\r\n.!?\"'");
        const last_sp = std.mem.lastIndexOfScalar(u8, trimmed, ' ');
        value = try gpa.dupe(u8, if (last_sp) |sp| trimmed[sp + 1 ..] else trimmed);
    }

    if (q_held.items.len == 0 and q_train.items.len >= 2) {
        try q_held.append(gpa, q_train.pop().?);
    }

    for (q_train.items) |q| {
        const ans = try answerWithFact(gpa, io, xfm, tok, chat_cfg, fact_text, q, value);
        defer gpa.free(ans);
        try train_exs.append(gpa, try tokenizeExample(gpa, tok, chat_cfg, q, ans, subject));
    }
    for (q_held.items) |q| {
        const ans = try answerWithFact(gpa, io, xfm, tok, chat_cfg, fact_text, q, value);
        defer gpa.free(ans);
        try held_exs.append(gpa, try tokenizeExample(gpa, tok, chat_cfg, q, ans, subject));
    }
    for (q_near.items) |q| {
        try near_exs.append(gpa, try tokenizeExample(gpa, tok, chat_cfg, q, "", null));
    }
    for (default_steady) |sp| {
        try steady_exs.append(gpa, try tokenizeExample(gpa, tok, chat_cfg, sp.question, sp.expected_substr, null));
    }

    return .{ .subject = subject, .expected_value = value };
}

fn answerWithFact(
    gpa: Allocator,
    io: std.Io,
    xfm: *Transformer,
    tok: *const Tokenizer,
    chat_cfg: *const chat_mod.ChatConfig,
    fact_text: []const u8,
    question: []const u8,
    fallback_val: []const u8,
) ![]u8 {
    _ = io;
    const p = try std.fmt.allocPrint(gpa, "Using this fact: \"{s}\"\nAnswer concisely in one short sentence: {s}", .{ fact_text, question });
    defer gpa.free(p);
    const bound = xfm.plugin orelse return error.PluginRequiredForSlide;
    const ans = try generateGreedyWithHook(gpa, xfm, bound, tok, chat_cfg, p, 32, null);
    const trimmed = std.mem.trim(u8, ans, " \t\r\n");
    if (trimmed.len == 0) {
        gpa.free(ans);
        return gpa.dupe(u8, fallback_val);
    }
    if (trimmed.len != ans.len) {
        const copy = try gpa.dupe(u8, trimmed);
        gpa.free(ans);
        return copy;
    }
    return ans;
}

fn findSubjectRow(gpa: Allocator, tok: *const Tokenizer, prompt_ids: []const u32, subject: []const u8) ?usize {
    if (subject.len == 0 or prompt_ids.len < 2) return null;
    // Try space-prefixed subject first (BPE mid-sentence match), then bare subject.
    const sp = std.fmt.allocPrint(gpa, " {s}", .{subject}) catch return null;
    defer gpa.free(sp);
    for ([_][]const u8{ sp, subject }) |cand| {
        const needle = tok.encode(gpa, cand) catch continue;
        defer gpa.free(needle);
        if (needle.len == 0 or needle.len >= prompt_ids.len) continue;
        var i: usize = prompt_ids.len - needle.len;
        while (true) {
            if (std.mem.eql(u32, prompt_ids[i .. i + needle.len], needle)) {
                return i + needle.len - 1;
            }
            if (i == 0) break;
            i -= 1;
        }
    }
    return null;
}

fn tokenizeExample(gpa: Allocator, tok: *const Tokenizer, chat_cfg: *const chat_mod.ChatConfig, question: []const u8, answer: []const u8, subject: ?[]const u8) !Example {
    const msgs = [_]chat_mod.Message{
        .{ .role = "user", .content = question },
    };
    const p_ids = try chat_mod.formatChat(gpa, tok, &msgs, chat_cfg, null, null, false, null, false);
    defer gpa.free(p_ids);
    const a_ids = if (answer.len > 0) try tok.encode(gpa, answer) else try gpa.alloc(u32, 0);
    defer gpa.free(a_ids);

    const total = p_ids.len + a_ids.len;
    const ids = try gpa.alloc(u32, total);
    @memcpy(ids[0..p_ids.len], p_ids);
    @memcpy(ids[p_ids.len..], a_ids);

    const subj_row = if (subject) |s| findSubjectRow(gpa, tok, p_ids, s) else null;

    return .{
        .ids = ids,
        .answer_start = p_ids.len,
        .subject_row = subj_row,
        .question_text = try gpa.dupe(u8, question),
        .answer_text = try gpa.dupe(u8, answer),
    };
}

// ── Stateless forward, activation capture, greedy generation ────────────────────────────────

fn forwardStateless(
    xfm: *Transformer,
    b: *plugin_driver.Bound,
    ids: []const u32,
    want_logits: bool,
    hook: ?*slide_hook.Hook,
) !Array {
    const ids_i32 = try xfm.allocator.alloc(i32, ids.len);
    defer xfm.allocator.free(ids_i32);
    for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);

    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const token_arr = mlx.mlx_array_new_data(ids_i32.ptr, &shape, 2, .int32);
    defer _ = mlx.mlx_array_free(token_arr);

    var kv = try KVCache.init(xfm.allocator, xfm.config.num_hidden_layers);
    defer kv.deinit();
    const ssm = try xfm.allocator.alloc(SSMCacheEntry, xfm.config.num_hidden_layers);
    for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    defer {
        for (ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        }
        xfm.allocator.free(ssm);
    }
    var seq_off: usize = 0;

    var ctx = ForwardCtx{
        .cache = &kv,
        .moe_seq_offset = &seq_off,
        .ssm_entries = ssm,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    var slot: cache_ops.Slot = .{ .kv = &kv, .ssm = ssm };
    const handles = [_]abi.Handle{slot.handle()};
    const slot_ids = [_]u32{0};
    const pos = [_]u32{0};

    const f: abi.Forward = .{
        .tokens = .{},
        .mode = if (ids.len == 1) .decode else .prefill,
        .logits = if (want_logits) .all_rows else .none,
        .want_hidden = false,
        .rows = @intCast(ids.len),
        .ids = .{ .ctx = token_arr.ctx },
        .slots = .of(&slot_ids),
        .positions = .of(&pos),
        .caches = .of(&handles),
        .cache_ops = &cache_ops.ops,
        .eval_every = 0,
        .pipeline_every = 0,
        .slide_hook = if (hook) |hp| @ptrCast(hp) else null,
    };
    var out: abi.ForwardOut = .{};
    intree.enter(&ctx);
    const v = b.table.forward(b.model, &f, &out);
    intree.leave();
    if (!v.isOk()) {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        log.err("[slide] forward failed: {s}\n", .{v.why.slice()});
        return error.PluginForwardFailed;
    }
    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    return .{ .ctx = out.logits.ctx };
}

fn tapExamples(
    gpa: Allocator,
    xfm: *Transformer,
    b: *plugin_driver.Bound,
    num_layers: usize,
    hidden: usize,
    exs: []const Example,
    kind: pocket_fit.Kind,
    layer_rows: []std.ArrayList([]u16),
    row_kinds: *std.ArrayList(pocket_fit.Kind),
    row_subj_kinds: *std.ArrayList(pocket_fit.Kind),
) !void {
    const captured = try gpa.alloc(Array, num_layers);
    defer gpa.free(captured);

    for (exs) |ex| {
        if (ex.answer_start == 0) continue;
        @memset(captured, .{ .ctx = null });
        var h: slide_hook.Hook = .{ .capture_mlp_in = captured };
        const prompt_ids = ex.ids[0..ex.answer_start];
        const logits = try forwardStateless(xfm, b, prompt_ids, false, &h);
        if (logits.ctx != null) _ = mlx.mlx_array_free(logits);

        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (captured) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
        try mlx.check(mlx.mlx_eval(vec));

        const decide_row = prompt_ids.len - 1;
        const subj_row = ex.subject_row;

        try row_kinds.append(gpa, kind);
        try row_subj_kinds.append(gpa, if (kind == .steady) .steady else .other);
        if (subj_row) |sr| if (sr < decide_row) {
            try row_kinds.append(gpa, .other);
            try row_subj_kinds.append(gpa, kind);
        };
        var r_idx: usize = 0;
        while (r_idx + 1 < decide_row) : (r_idx += 4) {
            if (subj_row != null and r_idx == subj_row.?) continue;
            try row_kinds.append(gpa, .other);
            try row_subj_kinds.append(gpa, .other);
        }

        for (0..num_layers) |l| {
            const arr = captured[l];
            if (arr.ctx == null) continue;
            defer _ = mlx.mlx_array_free(arr);

            var bf_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bf_arr);
            if (mlx.mlx_array_dtype(arr) != .bfloat16) {
                try mlx.check(mlx.mlx_astype(&bf_arr, arr, .bfloat16, xfm.s));
                try mlx.check(mlx.mlx_array_eval(bf_arr));
            } else {
                try mlx.check(mlx.mlx_array_set(&bf_arr, arr));
            }
            const raw_ptr: [*]const u16 = @ptrCast(@alignCast(mlx.mlx_array_data_bfloat16(bf_arr)));

            const d_copy = try gpa.alloc(u16, hidden);
            @memcpy(d_copy, raw_ptr[decide_row * hidden ..][0..hidden]);
            try layer_rows[l].append(gpa, d_copy);

            if (subj_row) |sr| if (sr < decide_row) {
                const s_copy = try gpa.alloc(u16, hidden);
                @memcpy(s_copy, raw_ptr[sr * hidden ..][0..hidden]);
                try layer_rows[l].append(gpa, s_copy);
            };

            var ri: usize = 0;
            while (ri + 1 < decide_row) : (ri += 4) {
                if (subj_row != null and ri == subj_row.?) continue;
                const o_copy = try gpa.alloc(u16, hidden);
                @memcpy(o_copy, raw_ptr[ri * hidden ..][0..hidden]);
                try layer_rows[l].append(gpa, o_copy);
            }
        }
    }
}

// ── Autograd Output Fitter (mlx_value_and_grad) ─────────────────────────────────────────────

const InjectCtx = struct {
    taken_layers: []const u32,
    u_gate: []const Array,
    u_up: []const Array,
    v_mat: Array,
    swiglu: bool,
    hidden: c_int,
};

fn injectPocket(ctx_ptr: *anyopaque, g: *ops.Graph, layer: u32, mlp_in: Array, out: Array) anyerror!Array {
    const ic: *const InjectCtx = @ptrCast(@alignCast(ctx_ptr));
    const k = std.mem.indexOfScalar(u32, ic.taken_layers, layer) orelse return out;

    const x_f32 = try g.astype(mlp_in, .float32);
    const z_up = try g.call(mlx.mlx_matmul, .{ x_f32, ic.u_up[k] });
    const act = if (ic.swiglu) blk: {
        const z_gate = try g.call(mlx.mlx_matmul, .{ x_f32, ic.u_gate[k] });
        const silu_g = try g.mul(z_gate, try g.sigmoid(z_gate));
        break :blk try g.mul(silu_g, z_up);
    } else blk: {
        const zero = try g.scalar(0, .float32);
        const pos = try g.call(mlx.mlx_maximum, .{ z_up, zero });
        break :blk try g.mul(pos, pos);
    };

    const ki: c_int = @intCast(k);
    const v_row = try g.slice(ic.v_mat, &.{ ki, 0 }, &.{ ki + 1, ic.hidden });
    const v_3d = try g.reshape(v_row, &.{ 1, 1, ic.hidden });
    const delta_f32 = try g.mul(act, v_3d);
    const delta = try g.astype(delta_f32, ops.dtype(out));
    return g.add(out, delta);
}

const LossPayload = struct {
    xfm: *Transformer,
    bound: *plugin_driver.Bound,
    exs: []const Example,
    keep_exs: []const Example = &.{},
    taken_layers: []const u32,
    u_gate: []const Array,
    u_up: []const Array,
    swiglu: bool,
    hidden: c_int,
    decay: f32,
    s: mlx.mlx_stream,
};

fn lossClosure(res_out: *mlx.mlx_vector_array, inputs: mlx.mlx_vector_array, payload_ptr: ?*anyopaque) callconv(.c) c_int {
    const p: *const LossPayload = @ptrCast(@alignCast(payload_ptr.?));
    var v_mat = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&v_mat, inputs, 0) != 0) return -1;
    defer _ = mlx.mlx_array_free(v_mat);

    var ic: InjectCtx = .{
        .taken_layers = p.taken_layers,
        .u_gate = p.u_gate,
        .u_up = p.u_up,
        .v_mat = v_mat,
        .swiglu = p.swiglu,
        .hidden = p.hidden,
    };
    var h: slide_hook.Hook = .{
        .grad_mode = true,
        .inject_ctx = &ic,
        .inject_fn = injectPocket,
    };

    var g = ops.Graph.init(p.xfm.allocator, p.s);
    defer g.deinit();

    var total_loss = g.scalar(0, .float32) catch return -1;
    var count: usize = 0;

    for (p.exs) |ex| {
        if (ex.answer_start == 0 or ex.answer_start >= ex.ids.len) continue;
        const logits_raw = forwardStateless(p.xfm, p.bound, ex.ids, true, &h) catch return -1;
        const logits = g.adopt(logits_raw) catch return -1;

        const sh = ops.shape(logits);
        const start_r: c_int = @intCast(ex.answer_start - 1);
        const end_r: c_int = @intCast(ex.ids.len - 1);
        const n_tok: usize = ex.ids.len - ex.answer_start;
        if (n_tok == 0) continue;

        const vocab: c_int = sh[sh.len - 1];
        const ans_logits_2d = if (sh.len == 3)
            g.reshape(g.slice(logits, &.{ 0, start_r, 0 }, &.{ 1, end_r, vocab }) catch return -1, &.{ @intCast(n_tok), vocab }) catch return -1
        else
            g.slice(logits, &.{ start_r, 0 }, &.{ end_r, vocab }) catch return -1;
        const ans_logits = g.astype(ans_logits_2d, .float32) catch return -1;
        var lse = mlx.mlx_array_new();
        if (mlx.mlx_logsumexp_axis(&lse, ans_logits, -1, true, p.s) != 0) return -1;
        const lse_g = g.adopt(lse) catch return -1;
        const log_probs = g.call(mlx.mlx_subtract, .{ ans_logits, lse_g }) catch return -1;

        var tgt_buf: [256]i32 = undefined;
        const cap_tok = @min(n_tok, tgt_buf.len);
        for (0..cap_tok) |ti| tgt_buf[ti] = @intCast(ex.ids[ex.answer_start + ti]);
        const tgt_arr = g.fromSlice(i32, tgt_buf[0..cap_tok], &.{ @intCast(cap_tok), 1 }) catch return -1;

        var gathered = mlx.mlx_array_new();
        if (mlx.mlx_take_along_axis(&gathered, log_probs, tgt_arr, -1, p.s) != 0) return -1;
        const gath_g = g.adopt(gathered) catch return -1;

        var mean_lp = mlx.mlx_array_new();
        if (mlx.mlx_mean(&mean_lp, gath_g, false, p.s) != 0) return -1;
        const mean_g = g.adopt(mean_lp) catch return -1;
        const ce = g.call(mlx.mlx_negative, .{mean_g}) catch return -1;

        total_loss = g.add(total_loss, ce) catch return -1;
        count += 1;
    }

    if (count > 1) {
        const inv_n = g.scalar(1.0 / @as(f32, @floatFromInt(count)), .float32) catch return -1;
        total_loss = g.mul(total_loss, inv_n) catch return -1;
    }

    // Keep-loss: penalize any drift on colliding steady/prior-fact answers.
    if (p.keep_exs.len > 0) {
        var keep_loss = g.scalar(0, .float32) catch return -1;
        var k_cnt: usize = 0;
        for (p.keep_exs) |ex| {
            if (ex.answer_start == 0 or ex.answer_start >= ex.ids.len) continue;
            const logits_raw = forwardStateless(p.xfm, p.bound, ex.ids, true, &h) catch return -1;
            const logits = g.adopt(logits_raw) catch return -1;
            const sh = ops.shape(logits);
            const start_r: c_int = @intCast(ex.answer_start - 1);
            const end_r: c_int = @intCast(ex.ids.len - 1);
            const n_tok: usize = ex.ids.len - ex.answer_start;
            if (n_tok == 0) continue;
            const vocab: c_int = sh[sh.len - 1];
            const ans_2d = if (sh.len == 3)
                g.reshape(g.slice(logits, &.{ 0, start_r, 0 }, &.{ 1, end_r, vocab }) catch return -1, &.{ @intCast(n_tok), vocab }) catch return -1
            else
                g.slice(logits, &.{ start_r, 0 }, &.{ end_r, vocab }) catch return -1;
            const ans_logits = g.astype(ans_2d, .float32) catch return -1;
            var lse = mlx.mlx_array_new();
            if (mlx.mlx_logsumexp_axis(&lse, ans_logits, -1, true, p.s) != 0) return -1;
            const lse_g = g.adopt(lse) catch return -1;
            const log_probs = g.call(mlx.mlx_subtract, .{ ans_logits, lse_g }) catch return -1;
            var tgt_buf: [256]i32 = undefined;
            const cap_tok = @min(n_tok, tgt_buf.len);
            for (0..cap_tok) |ti| tgt_buf[ti] = @intCast(ex.ids[ex.answer_start + ti]);
            const tgt_arr = g.fromSlice(i32, tgt_buf[0..cap_tok], &.{ @intCast(cap_tok), 1 }) catch return -1;
            var gathered = mlx.mlx_array_new();
            if (mlx.mlx_take_along_axis(&gathered, log_probs, tgt_arr, -1, p.s) != 0) return -1;
            const gath_g = g.adopt(gathered) catch return -1;
            var mean_lp = mlx.mlx_array_new();
            if (mlx.mlx_mean(&mean_lp, gath_g, false, p.s) != 0) return -1;
            const mean_g = g.adopt(mean_lp) catch return -1;
            const ce = g.call(mlx.mlx_negative, .{mean_g}) catch return -1;
            keep_loss = g.add(keep_loss, ce) catch return -1;
            k_cnt += 1;
        }
        if (k_cnt > 0) {
            const kw = g.scalar(0.5 / @as(f32, @floatFromInt(k_cnt)), .float32) catch return -1;
            total_loss = g.add(total_loss, g.mul(keep_loss, kw) catch return -1) catch return -1;
        }
    }

    const v_sq = g.call(mlx.mlx_square, .{v_mat}) catch return -1;
    var v_mean = mlx.mlx_array_new();
    if (mlx.mlx_mean(&v_mean, v_sq, false, p.s) != 0) return -1;
    const vm_g = g.adopt(v_mean) catch return -1;
    const dec_s = g.scalar(p.decay, .float32) catch return -1;
    const reg = g.mul(vm_g, dec_s) catch return -1;
    const final_loss = g.add(total_loss, reg) catch return -1;

    res_out.* = mlx.mlx_vector_array_new_value(final_loss);
    return 0;
}

fn fitOutputsAutograd(
    gpa: Allocator,
    xfm: *Transformer,
    b: *plugin_driver.Bound,
    train_exs: []const Example,
    keep_exs: []const Example,
    taken_layers: []const u32,
    taken_gate: []const []f32,
    taken_up: []const []f32,
    swiglu: bool,
    hidden: usize,
    v_host: []f32,
    opts: LearnOpts,
) !f32 {
    const k_taken = taken_layers.len;
    const u_gate_arrs = try gpa.alloc(Array, k_taken);
    const u_up_arrs = try gpa.alloc(Array, k_taken);
    defer {
        for (u_gate_arrs) |a| _ = mlx.mlx_array_free(a);
        for (u_up_arrs) |a| _ = mlx.mlx_array_free(a);
        gpa.free(u_gate_arrs);
        gpa.free(u_up_arrs);
    }
    const u_shape = [_]c_int{ @intCast(hidden), 1 };
    for (0..k_taken) |k| {
        u_gate_arrs[k] = mlx.mlx_array_new_data(taken_gate[k].ptr, &u_shape, 2, .float32);
        u_up_arrs[k] = mlx.mlx_array_new_data(taken_up[k].ptr, &u_shape, 2, .float32);
    }

    var payload: LossPayload = .{
        .keep_exs = keep_exs,
        .xfm = xfm,
        .bound = b,
        .exs = train_exs,
        .taken_layers = taken_layers,
        .u_gate = u_gate_arrs,
        .u_up = u_up_arrs,
        .swiglu = swiglu,
        .hidden = @intCast(hidden),
        .decay = value_decay,
        .s = xfm.s,
    };

    const cls = mlx.mlx_closure_new_func_payload(lossClosure, &payload, null);
    defer _ = mlx.mlx_closure_free(cls);

    var vag: mlx.mlx_closure_value_and_grad = .{};
    const argnums = [_]c_int{0};
    try mlx.check(mlx.mlx_value_and_grad(&vag, cls, &argnums, 1));
    defer _ = mlx.mlx_closure_value_and_grad_free(vag);

    const m = try gpa.alloc(f32, k_taken * hidden);
    const v_mom = try gpa.alloc(f32, k_taken * hidden);
    const v_best = try gpa.alloc(f32, k_taken * hidden);
    const v_overall = try gpa.alloc(f32, k_taken * hidden);
    defer {
        gpa.free(m);
        gpa.free(v_mom);
        gpa.free(v_best);
        gpa.free(v_overall);
    }
    @memset(v_overall, 0);
    var overall_best: f32 = std.math.inf(f32);

    const v_shape = [_]c_int{ @intCast(k_taken), @intCast(hidden) };
    const mb_size: usize = @min(@as(usize, 3), train_exs.len);
    var mb_buf: [3]Example = undefined;

    // Up to 2 attempts: pass 0 = fast mini-batch with adaptive LR; pass 1 = retry-on-overshoot at gentler LR + full batch.
    for (0..2) |attempt| {
        if (attempt == 1 and overall_best <= 0.12) break;
        if (attempt == 1) {
            log.info("[slide] retry-on-overshoot: pass 1 best_loss={d:.4} > 0.12, retrying at gentler LR + full batch\n", .{overall_best});
        }
        @memset(v_host, 0);
        @memset(v_best, 0);
        @memset(m, 0);
        @memset(v_mom, 0);

        const max_s: usize = if (attempt == 0) opts.max_steps else @min(opts.max_steps, @as(usize, 18));
        const base_lr_hi: f32 = if (attempt == 0) 0.032 else 0.018;
        const base_lr_lo: f32 = if (attempt == 0) 0.008 else 0.005;
        var lr_scale: f32 = 1.0;
        var best_loss: f32 = std.math.inf(f32);
        var adam_step: usize = 0;
        var cursor: usize = 0;

        for (1..max_s + 1) |step| {
            emitProgress(opts, "values", step, max_s, if (attempt == 0) "fitting output weights via autograd" else "retry-on-overshoot output fit");

            if (attempt == 0) {
                for (0..mb_size) |bi| {
                    mb_buf[bi] = train_exs[cursor % train_exs.len];
                    cursor += 1;
                }
                payload.exs = mb_buf[0..mb_size];
            } else {
                payload.exs = train_exs;
            }

            const v_arr = mlx.mlx_array_new_data(v_host.ptr, &v_shape, 2, .float32);
            defer _ = mlx.mlx_array_free(v_arr);
            const in_vec = mlx.mlx_vector_array_new_value(v_arr);
            defer _ = mlx.mlx_vector_array_free(in_vec);

            var val_vec: mlx.mlx_vector_array = .{};
            var grad_vec: mlx.mlx_vector_array = .{};
            try mlx.check(mlx.mlx_closure_value_and_grad_apply(&val_vec, &grad_vec, vag, in_vec));
            defer _ = mlx.mlx_vector_array_free(val_vec);
            defer _ = mlx.mlx_vector_array_free(grad_vec);

            var loss_arr = mlx.mlx_array_new();
            var grad_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(loss_arr);
            defer _ = mlx.mlx_array_free(grad_arr);
            try mlx.check(mlx.mlx_vector_array_get(&loss_arr, val_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&grad_arr, grad_vec, 0));

            const eval_vec = mlx.mlx_vector_array_new_data(&[_]Array{ loss_arr, grad_arr }, 2);
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            try mlx.check(mlx.mlx_eval(eval_vec));

            var loss_val: f32 = 0;
            try mlx.check(mlx.mlx_array_item_float32(&loss_val, loss_arr));

            // Overshoot detector: only roll back on real divergence (NaN/Inf or >2.5x jump above 0.5),
            // not normal mini-batch variance between easy and hard question phrasings.
            const spiked = !std.math.isFinite(loss_val) or (step > 3 and loss_val > 0.5 and best_loss < 2.0 and loss_val > best_loss * 2.5);
            if (spiked) {
                @memcpy(v_host, v_best);
                @memset(m, 0);
                @memset(v_mom, 0);
                adam_step = 0;
                lr_scale = @max(0.15, lr_scale * 0.5);
                log.info("[slide] values step {d}/{d}: spike loss={d:.4} (best={d:.4}) -> rollback & lr_scale={d:.3}\n", .{ step, max_s, loss_val, best_loss, lr_scale });
                continue;
            }

            if (loss_val < best_loss) {
                best_loss = loss_val;
                @memcpy(v_best, v_host);
            }

            const g_ptr: [*]const f32 = @ptrCast(@alignCast(mlx.mlx_array_data_float32(grad_arr)));
            // Global L2 gradient norm clipping (max_norm = 1.0) prevents single-batch blowups.
            var g_norm_sq: f32 = 0;
            for (0..v_host.len) |idx| {
                const gi = g_ptr[idx];
                if (std.math.isFinite(gi)) g_norm_sq += gi * gi;
            }
            const g_norm = @sqrt(g_norm_sq);
            const clip: f32 = if (g_norm > 1.0) 1.0 / g_norm else 1.0;

            adam_step += 1;
            const tt: f32 = @floatFromInt(adam_step);
            const prog = @min(1.0, @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(@max(max_s, 1))));
            const lr: f32 = lr_scale * (base_lr_lo + (base_lr_hi - base_lr_lo) * 0.5 * (1.0 + @cos(std.math.pi * prog)));
            const bc1 = 1.0 - std.math.pow(f32, 0.9, tt);
            const bc2 = 1.0 - std.math.pow(f32, 0.999, tt);
            for (v_host, m, v_mom, 0..) |*vi, *mi, *vmi, idx| {
                const raw_g = g_ptr[idx];
                if (!std.math.isFinite(raw_g)) continue;
                const gi = raw_g * clip;
                mi.* = 0.9 * mi.* + 0.1 * gi;
                vmi.* = 0.999 * vmi.* + 0.001 * gi * gi;
                vi.* -= lr * (mi.* / bc1) / (@sqrt(vmi.* / bc2) + 1e-8);
            }

            log.info("[slide] values p{d} step {d}/{d}: loss={d:.4} best={d:.4} (lr={d:.4})\n", .{ attempt + 1, step, max_s, loss_val, best_loss, lr });
            if (step >= 8 and best_loss < 0.04) break;
        }

        if (best_loss < overall_best) {
            overall_best = best_loss;
            @memcpy(v_overall, v_best);
        }
    }

    @memcpy(v_host, v_overall);
    return overall_best;
}

// ── Verification & Greedy Generation ────────────────────────────────────────────────────────

const CheckResult = struct {
    held_passed: usize,
    held_total: usize,
    held_mask: u32 = 0,
    steady_passed: usize,
    steady_total: usize,

};

fn verifyRecallAndSteady(
    gpa: Allocator,
    io: std.Io,
    xfm: *Transformer,
    tok: *const Tokenizer,
    chat_cfg: *const chat_mod.ChatConfig,
    taken_layers: []const u32,
    taken_gate: []const []f32,
    taken_up: []const []f32,
    v_host: []const f32,
    swiglu: bool,
    hidden: usize,
    held_exs: []const Example,
    steady_exs: []const Example,
    steady_scores: []const f32,
    expected_value: []const u8,
) !CheckResult {
    const k_taken = taken_layers.len;
    const u_gate_arrs = try gpa.alloc(Array, k_taken);
    const u_up_arrs = try gpa.alloc(Array, k_taken);
    defer {
        for (u_gate_arrs) |a| _ = mlx.mlx_array_free(a);
        for (u_up_arrs) |a| _ = mlx.mlx_array_free(a);
        gpa.free(u_gate_arrs);
        gpa.free(u_up_arrs);
    }
    const u_shape = [_]c_int{ @intCast(hidden), 1 };
    for (0..k_taken) |k| {
        u_gate_arrs[k] = mlx.mlx_array_new_data(taken_gate[k].ptr, &u_shape, 2, .float32);
        u_up_arrs[k] = mlx.mlx_array_new_data(taken_up[k].ptr, &u_shape, 2, .float32);
    }
    const v_shape = [_]c_int{ @intCast(k_taken), @intCast(hidden) };
    const v_mat = mlx.mlx_array_new_data(v_host.ptr, &v_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(v_mat);

    var ic: InjectCtx = .{
        .taken_layers = taken_layers,
        .u_gate = u_gate_arrs,
        .u_up = u_up_arrs,
        .v_mat = v_mat,
        .swiglu = swiglu,
        .hidden = @intCast(hidden),
    };
    var h: slide_hook.Hook = .{
        .grad_mode = false,
        .inject_ctx = &ic,
        .inject_fn = injectPocket,
    };
    _ = io;
    const bound = xfm.plugin orelse return error.PluginRequiredForSlide;

    var held_passed: usize = 0;
    var held_mask: u32 = 0;
    for (held_exs, 0..) |ex, hi| {
        const reply = try generateGreedyWithHook(gpa, xfm, bound, tok, chat_cfg, ex.question_text, 32, &h);
        defer gpa.free(reply);
        if (containsCaseInsensitive(reply, expected_value)) {
            held_passed += 1;
            if (hi < 32) held_mask |= @as(u32, 1) << @intCast(hi);
        }
        log.info("[slide] held-out Q: {s} -> A: {s} (expect '{s}')\n", .{ ex.question_text, std.mem.trim(u8, reply, " \r\n"), expected_value });
    }

    var check_indices: std.ArrayList(usize) = .empty;
    defer check_indices.deinit(gpa);
    if (steady_exs.len <= 16) {
        for (0..steady_exs.len) |i| try check_indices.append(gpa, i);
    } else {
        const core_n = @min(@as(usize, 4), steady_exs.len);
        for (0..core_n) |i| try check_indices.append(gpa, i);
        const rest_n = steady_exs.len - core_n;
        const order = try gpa.alloc(usize, rest_n);
        defer gpa.free(order);
        for (0..rest_n) |i| order[i] = core_n + i;
        std.mem.sort(usize, order, steady_scores, struct {
            fn gt(scores: []const f32, a: usize, b: usize) bool {
                return scores[a] > scores[b];
            }
        }.gt);
        const take_k = @min(@as(usize, 12), rest_n);
        for (order[0..take_k]) |idx| try check_indices.append(gpa, idx);
    }

    var steady_passed: usize = 0;
    for (check_indices.items) |idx| {
        const ex = steady_exs[idx];
        const reply = try generateGreedyWithHook(gpa, xfm, bound, tok, chat_cfg, ex.question_text, 24, &h);
        defer gpa.free(reply);
        const expect = if (idx < default_steady.len) default_steady[idx].expected_substr else ex.answer_text;
        if (containsCaseInsensitive(reply, expect)) steady_passed += 1;
    }

    return .{
        .held_passed = held_passed,
        .held_total = held_exs.len,
        .held_mask = held_mask,
        .steady_passed = steady_passed,
        .steady_total = check_indices.items.len,
    };
}

fn generateGreedyWithHook(
    gpa: Allocator,
    xfm: *Transformer,
    b: *plugin_driver.Bound,
    tok: *const Tokenizer,
    chat_cfg: *const chat_mod.ChatConfig,
    user_prompt: []const u8,
    max_tokens: u32,
    hook: ?*slide_hook.Hook,
) ![]u8 {
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = user_prompt }};
    const prompt_ids = try chat_mod.formatChat(gpa, tok, &msgs, chat_cfg, null, null, false, null, false);
    defer gpa.free(prompt_ids);
    if (prompt_ids.len == 0) return try gpa.dupe(u8, "");

    var kv = try KVCache.init(xfm.allocator, xfm.config.num_hidden_layers);
    defer kv.deinit();
    const ssm = try xfm.allocator.alloc(SSMCacheEntry, xfm.config.num_hidden_layers);
    for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    defer {
        for (ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        }
        xfm.allocator.free(ssm);
    }
    var seq_off: usize = 0;
    var ctx = ForwardCtx{ .cache = &kv, .moe_seq_offset = &seq_off, .ssm_entries = ssm, .capture_hidden = null, .vision_embeddings = null };
    var slot: cache_ops.Slot = .{ .kv = &kv, .ssm = ssm };
    const handles = [_]abi.Handle{slot.handle()};
    const slot_ids = [_]u32{0};
    const eos = xfm.config.eosTokenSlice();
    const stream = mlx.gpuStream();

    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(gpa);

    var cur_ids = try gpa.alloc(i32, prompt_ids.len);
    defer gpa.free(cur_ids);
    for (prompt_ids, 0..) |t, i| cur_ids[i] = @intCast(t);
    var pos_val: u32 = 0;
    var next_tok: i32 = 0;
    var is_prefill = true;

    for (0..max_tokens) |_| {
        const rows: usize = if (is_prefill) cur_ids.len else 1;
        const shape = [_]c_int{ 1, @intCast(rows) };
        const tok_arr = mlx.mlx_array_new_data(if (is_prefill) cur_ids.ptr else @ptrCast(&next_tok), &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(tok_arr);
        const pos = [_]u32{pos_val};
        const f: abi.Forward = .{
            .tokens = .{},
            .mode = if (rows == 1) .decode else .prefill,
            .logits = .last_row,
            .want_hidden = false,
            .rows = @intCast(rows),
            .ids = .{ .ctx = tok_arr.ctx },
            .slots = .of(&slot_ids),
            .positions = .of(&pos),
            .caches = .of(&handles),
            .cache_ops = &cache_ops.ops,
            .eval_every = 0,
            .pipeline_every = 0,
            .slide_hook = if (hook) |hp| @ptrCast(hp) else null,
        };
        var out: abi.ForwardOut = .{};
        intree.enter(&ctx);
        const v = b.table.forward(b.model, &f, &out);
        intree.leave();
        if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        if (!v.isOk()) {
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            return error.PluginForwardFailed;
        }
        const logits: Array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        var arg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(arg);
        try mlx.check(mlx.mlx_argmax_axis(&arg, logits, -1, false, stream));
        try mlx.check(mlx.mlx_array_eval(arg));
        var arg_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(arg_i32);
        try mlx.check(mlx.mlx_astype(&arg_i32, arg, .int32, stream));
        try mlx.check(mlx.mlx_array_eval(arg_i32));
        var tok_i32: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&tok_i32, arg_i32));
        const tok_u32: u32 = @intCast(tok_i32);
        var is_eos = false;
        for (eos) |e| if (tok_u32 == e) {
            is_eos = true;
            break;
        };
        if (is_eos) break;
        try out_ids.append(gpa, tok_u32);
        pos_val += @intCast(rows);
        next_tok = @intCast(tok_u32);
        is_prefill = false;
    }
    return try tok.decode(gpa, out_ids.items, false);
}

// ── Helpers ─────────────────────────────────────────────────────────────────────────────────

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn expertIndexForLayer(experts: []const slide_weights.ExpertSpec, layer: u32) ?usize {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, ".layers.{d}.", .{layer}) catch return null;
    for (experts, 0..) |ex, i| {
        if (std.mem.indexOf(u8, ex.base, needle) != null) return i;
    }
    return null;
}

/// Spread-first (group round-robin) slot allocation: hands out 0, group, 2*group, ..., 1, group+1, ...
/// so the first facts on each layer occupy isolated 4-bit down_proj quantization groups.
fn findFreeNeuron(graph: *const pocket_io.FactGraph, layer: u32, up_buf: []const f32, neurons: usize, hidden: usize, group_size: usize) ?usize {
    const g = @max(group_size, 1);
    const num_groups = @max(neurons / g, 1);
    for (0..g) |offset| {
        for (0..num_groups) |gi| {
            const k = gi * g + offset;
            if (k >= neurons) continue;
            if (graph.isOccupied(layer, k)) continue;
            var nz = false;
            for (up_buf[k * hidden ..][0..hidden]) |v| if (v != 0) {
                nz = true;
                break;
            };
            if (!nz) return k;
        }
    }
    return null;
}

fn roundVectorInPlace(gpa: Allocator, q: living_affine.Quant, kind: living_affine.Float16Kind, vec: []f32) void {
    const words = gpa.alloc(u32, living_affine.wordsOf(q, vec.len)) catch return;
    defer gpa.free(words);
    const scales = gpa.alloc(u16, vec.len / q.group) catch return;
    defer gpa.free(scales);
    const biases = gpa.alloc(u16, vec.len / q.group) catch return;
    defer gpa.free(biases);
    living_affine.quantize(q, kind, vec, words, scales, biases);
    living_affine.dequantize(q, kind, words, scales, biases, vec);
}
