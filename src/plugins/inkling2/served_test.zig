//! Inkling 2 served through the engine's plugin driver, on its tiny fixture and on its pack (`INKLING2_PACK`): a cold
//! prompt runs its tail inside its last chunk and files the backoff checkpoint from there, and a prompt restored from
//! the prefix cache's checkpoints, as the scheduler restores one, decodes from logits in its first run's order class.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("../../env.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const HotPrefixCache = @import("../../engines/mlx/cache/prefix_cache.zig").HotPrefixCache;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const TokenLogprob = @import("../../sdk/request/logprob.zig").TokenLogprob;
const abi = @import("../../abi/plugin.zig");
const plugin = @import("plugin.zig");
const kernels = @import("kernels.zig");
const parity = @import("../../sdk/testing/parity.zig");

const testing = std.testing;
const TOP = 20;
const Logprobs = [TOP]TokenLogprob;

/// The first token's top logprobs of `prompt[from..]` after `from` rows were restored, as the scheduler's generator
/// takes them (stride-128 checkpoints, greedy); with `hc`, the prompt's rows and checkpoints are committed to it.
fn firstLogprobs(xfm: *Transformer, prompt: []const u32, from: usize, hc: ?*HotPrefixCache) !Logprobs {
    const a = testing.allocator;
    var tok: Tokenizer = undefined;
    var gen = try Generator.initWithOptions(testing.io, a, xfm, &tok, prompt[from..], 1, .{ .temperature = 0.0 }, &.{}, .{ .ssm_checkpoint_stride = 128, .ssm_checkpoint_pos_offset = from, .logprobs_n = TOP });
    defer gen.deinit(a);
    var out: Logprobs = undefined;
    @memcpy(&out, gen.pending_logprob.?.top_logprobs[0..TOP]);
    if (hc) |c| {
        const cps = gen.takeSsmCheckpoints();
        _ = try c.commitWithSsm(&xfm.cache, prompt, false, if (cps.len > 0) cps else null, null, null);
    }
    return out;
}

/// `prompt` cold, from an empty cache; committed to `hc` when given.
fn cold(xfm: *Transformer, prompt: []const u32, hc: ?*HotPrefixCache) !Logprobs {
    try xfm.resetCache();
    return firstLogprobs(xfm, prompt, 0, hc);
}

/// `prompt` restored from `hc` (the rows its lookup matched), the rest forwarded, then committed back to `hc`.
fn warm(xfm: *Transformer, prompt: []const u32, hc: *HotPrefixCache, matched: *usize) !Logprobs {
    try xfm.resetCache();
    const hit = try hc.lookupAndRestore(&xfm.cache, &xfm.moe_seq_offset, xfm.ssm_entries, xfm.s, prompt, false, &.{}, null, null);
    try testing.expect(hit.matched > 0 and hit.matched < prompt.len);
    matched.* = hit.matched;
    return firstLogprobs(xfm, prompt, hit.matched, hc);
}

/// The largest move of `want`'s ten likeliest tokens' logprobs in `got` (infinite when one leaves its top 20).
fn maxMove(want: *const Logprobs, got: *const Logprobs) f32 {
    var most: f32 = 0;
    for (want[0..10]) |w| {
        const moved = for (got) |x| {
            if (x.token_id == w.token_id) break @abs(x.logprob - w.logprob);
        } else std.math.inf(f32);
        most = @max(most, moved);
    }
    return most;
}

/// `got` is in `want`'s order class: its logprobs move at most `bound`, and its top token is `want`'s wherever
/// `want`'s top-2 margin decides it (over 0.5).
fn expectOrderClass(what: []const u8, at: usize, want: *const Logprobs, got: *const Logprobs, bound: f32) !void {
    const moved = maxMove(want, got);
    const decided = want[0].logprob - want[1].logprob > 0.5;
    std.debug.print("[inkling2 served] {s} restored at {d}: logprobs move {d:.4} (bound {d:.4}), top token {s}\n", .{ what, at, moved, bound, if (want[0].token_id == got[0].token_id) "kept" else if (decided) "MOVED" else "moved at a near-tie" });
    try testing.expect(moved <= bound);
    if (decided) try testing.expectEqual(want[0].token_id, got[0].token_id);
}

/// The tiny looped fixture (`plugin.conformanceFixture`) served through `parseConfig` and `driver.load` on the CPU's
/// stream, which the Transformer owns from the load on (`Transformer.deinit` frees it).
const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    dir: []u8,
    cfg: model.ModelConfig,
    xfm: Transformer,

    fn open(t: *Tiny) !void {
        const a = testing.allocator;
        t.arena = .init(a);
        errdefer t.arena.deinit();
        const fx = try plugin.conformanceFixture(t.arena.allocator());
        t.tmp = testing.tmpDir(.{});
        errdefer t.tmp.cleanup();
        for (fx.files) |f| try t.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        var buf: [512]u8 = undefined;
        t.dir = try a.dupe(u8, buf[0..try t.tmp.dir.realPath(testing.io, &buf)]);
        errdefer a.free(t.dir);
        t.cfg = try model.parseConfig(testing.io, a, t.dir);
        errdefer t.cfg.deinit(a);
        const s = mlx.mlx_default_cpu_stream_new();
        t.xfm = driver.load(testing.io, a, &t.cfg, t.dir, s) catch |e| {
            _ = mlx.mlx_stream_free(s);
            return e;
        };
    }

    fn close(t: *Tiny) void {
        t.xfm.deinit();
        t.cfg.deinit(testing.allocator);
        testing.allocator.free(t.dir);
        t.tmp.cleanup();
        t.arena.deinit();
    }
};

/// The rows of each forward a table serves, in order.
const Rows = struct {
    var rows: [16]u32 = @splat(0);
    var n: usize = 0;

    fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        if (n < rows.len) rows[n] = f.rows;
        n += 1;
        return plugin.table.forward(m, f, out);
    }

    const table: abi.ModelTable = blk: {
        var t = plugin.table;
        t.forward = &forward;
        break :blk t;
    };
};

/// Each cache entry's live conv state after a cold prompt of `ids`, as new references in `out`; its count.
fn liveStates(t: *Tiny, ids: []const u32, out: []mlx.mlx_array) !usize {
    const a = testing.allocator;
    var tok: Tokenizer = undefined;
    try t.xfm.resetCache();
    var gen = try Generator.initWithOptions(testing.io, a, &t.xfm, &tok, ids, 1, .{ .temperature = 0.0 }, &.{}, .{ .ssm_checkpoint_stride = 128, .skip_lazy_preforward = true });
    defer gen.deinit(a);
    const ents = t.xfm.ssm_entries.?;
    for (ents, out[0..ents.len]) |e, *x| {
        x.* = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(x, e.conv_state);
    }
    return ents.len;
}

// Bar: on the CPU's stream, a cold 60-token prompt is one forward that files the backoff checkpoint (at 29) from
// inside it, every visit's conv state there the state a 29-token prompt leaves: within 1e-3 (the two forwards'
// widths round f32 apart) and ten times nearer it than the state one row later. Its repeat restores at that
// checkpoint, forwards its 31 rows as one span, and takes first logprobs within 1e-3 of the cold run's.
test "inkling2 served: a cold prompt files its backoff checkpoint from inside one forward, and its repeat restores there" {
    // A prompt's tail in its last chunk serves on NAX only.
    if (!@import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const ov = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, "0");
    defer ov.restore();
    const tail_on = env.override(.MLX_SERVE_INKLING2_PROMPT_TAIL, "1");
    defer tail_on.restore();
    var t: Tiny = undefined;
    try t.open();
    defer t.close();
    t.xfm.plugin.?.table = &Rows.table;
    var ids: [60]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast((i * 7 + 3) % 60);
    var tok: Tokenizer = undefined;
    const backoff_at = ids.len - 31;

    // The conv states prompts of the rows before the checkpoint, and of one row more, leave.
    var states: [2][plugin.config.max_visits]mlx.mlx_array = undefined;
    var n_states: [2]usize = .{ 0, 0 };
    defer for (&states, n_states) |*st, n| for (st[0..n]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    for (&states, &n_states, [_]usize{ backoff_at, backoff_at + 1 }) |*st, *n, rows| n.* = try liveStates(&t, ids[0..rows], st);

    var hc = HotPrefixCache.init(a, 4);
    defer hc.deinit();
    try t.xfm.resetCache();
    Rows.n = 0;
    var gen = try Generator.initWithOptions(testing.io, a, &t.xfm, &tok, &ids, 1, .{ .temperature = 0.0 }, &.{}, .{ .ssm_checkpoint_stride = 128, .logprobs_n = TOP, .skip_lazy_preforward = true });
    defer gen.deinit(a);
    var want: Logprobs = undefined;
    @memcpy(&want, gen.pending_logprob.?.top_logprobs[0..TOP]);
    const cps = gen.takeSsmCheckpoints();
    // Owned here until the commit takes them.
    var owned = true;
    defer if (owned) {
        for (cps) |*cp| cp.deinit(a);
        a.free(cps);
    };
    try testing.expectEqualSlices(u32, &.{ids.len}, Rows.rows[0..Rows.n]);
    try testing.expect(cps.len > 0 and cps[cps.len - 1].pos == backoff_at);
    const filed = cps[cps.len - 1].layers;
    try testing.expect(n_states[0] == filed.len and n_states[1] == filed.len);
    var d: [2]f32 = .{ 0, 0 };
    for (&d, states) |*most, st| for (filed, st[0..filed.len]) |snap, live| {
        most.* = @max(most.*, try parity.maxAbsDiffF32(snap.conv_state, live, t.xfm.s));
    };
    std.debug.print("[inkling2 served] filed conv state: max {e:.3} from the {d}-token prompt's, {e:.3} from one row later\n", .{ d[0], backoff_at, d[1] });
    try testing.expect(d[0] <= 1e-3 and 10 * d[0] < d[1]);
    owned = false;
    _ = try hc.commitWithSsm(&t.xfm.cache, &ids, false, cps, null, null);

    var at: usize = 0;
    Rows.n = 0;
    const got = try warm(&t.xfm, &ids, &hc, &at);
    try testing.expectEqual(backoff_at, at);
    try testing.expectEqual(@as(u32, 31), Rows.rows[0]);
    try expectOrderClass("the fixture's repeat", at, &want, &got, 1e-3);
}

/// A cold prompt of `ids` on the fixture opened under `MLX_SERVE_INKLING2_PROMPT_TAIL` = `v` (the head on main's
/// `Run.finish` when `main_head`): the rows of each forward, whether `prompt_tail` and `prompt_head` engaged, and its
/// first logprobs.
fn coldUnder(v: ?[*:0]const u8, ids: []const u32, main_head: bool) !struct { rows: [16]u32, n: usize, cut: bool, head: bool, lp: Logprobs } {
    const a = testing.allocator;
    const ov = env.override(.MLX_SERVE_INKLING2_PROMPT_TAIL, v);
    defer ov.restore();
    const pl = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, "0");
    defer pl.restore();
    var t: Tiny = undefined;
    try t.open();
    defer t.close();
    t.xfm.plugin.?.table = &Rows.table;
    const saved = kernels.test_main;
    defer kernels.test_main = saved;
    kernels.test_main.set(.prompt_head, main_head);
    kernels.resetEngaged(.prompt_tail);
    kernels.resetEngaged(.prompt_head);
    try t.xfm.resetCache();
    Rows.n = 0;
    var tok: Tokenizer = undefined;
    var gen = try Generator.initWithOptions(testing.io, a, &t.xfm, &tok, ids, 1, .{ .temperature = 0.0 }, &.{}, .{ .ssm_checkpoint_stride = 128, .logprobs_n = TOP, .skip_lazy_preforward = true });
    defer gen.deinit(a);
    var lp: Logprobs = undefined;
    @memcpy(&lp, gen.pending_logprob.?.top_logprobs[0..TOP]);
    const cps = gen.takeSsmCheckpoints();
    for (cps) |*cp| cp.deinit(a);
    a.free(cps);
    return .{ .rows = Rows.rows, .n = Rows.n, .cut = kernels.wasEngaged(.prompt_tail), .head = kernels.wasEngaged(.prompt_head), .lp = lp };
}

// Bar: with PROMPT_TAIL unset (the default) or 0, a cold 60-token prompt runs the engine's chunk and its 31-row tail
// span as two forwards, engages neither prompt_tail nor prompt_head, and its first logprobs are byte for byte those of
// the same prompt with the head forced to main's `Run.finish`; on NAX with PROMPT_TAIL=1 it is one forward that engages
// prompt_tail and prompt_head (control).
test "inkling2 served: by default a prompt's tail is main's span of its own; PROMPT_TAIL=1 folds it" {
    var ids: [60]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast((i * 7 + 3) % 60);
    const nax = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable();
    const main = try coldUnder(null, &ids, true);
    for ([_]?[*:0]const u8{ null, "0" }) |v| {
        const d = try coldUnder(v, &ids, false);
        try testing.expectEqualSlices(u32, &.{ 29, 31 }, d.rows[0..d.n]);
        try testing.expect(!d.cut and !d.head);
        try testing.expectEqualSlices(u8, std.mem.asBytes(&main.lp), std.mem.asBytes(&d.lp));
    }
    // A prompt's tail in its last chunk serves on NAX only.
    if (!nax) return;
    const on = try coldUnder("1", &ids, false);
    std.debug.print("[inkling2 served] PROMPT_TAIL default: forwards {any}; =1: forwards {any}, prompt_tail {}, prompt_head {}\n", .{ main.rows[0..main.n], on.rows[0..on.n], on.cut, on.head });
    try testing.expectEqualSlices(u32, &.{ids.len}, on.rows[0..on.n]);
    try testing.expect(on.cut and on.head);
}

// Bar: the engine config of a pack whose config.json names no `image_token_id` carries the plugin's image placeholder.
test "inkling2 served: the engine config names the media placeholder the plugin declares" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const config = @import("config.zig");
    const json = "{\"model_type\":\"inkling2_loop\",\"eos_token_id\":2,\"vision_config\":{\"native_patch_size\":20,\"adapter_merge_size\":2,\"hidden_size\":1024,\"num_attention_heads\":16}," ++ config.fixture_text ++ "}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = json });
    var buf: [512]u8 = undefined;
    var cfg = try model.parseConfig(testing.io, a, buf[0..try tmp.dir.realPath(testing.io, &buf)]);
    defer cfg.deinit(a);
    try testing.expectEqual(@as(u32, 200054), cfg.mediaPlaceholderIds()[0]);
}

// Bar: a request naming no effort thinks, as the release documents (its template's default is high, 0.9).
test "inkling2 served: a request that names no effort thinks, with or without tools" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const config = @import("config.zig");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = config.fixture_config });
    var buf: [512]u8 = undefined;
    var cfg = try model.parseConfig(testing.io, a, buf[0..try tmp.dir.realPath(testing.io, &buf)]);
    defer cfg.deinit(a);
    try testing.expect(cfg.defaultEnableThinking(false));
    try testing.expect(cfg.defaultEnableThinking(true));
}

// Bar: a cold prompt reads its last 31 rows inside its last chunk, a restore as a span of their own, so an exact
// repeat's first top-20 logprobs are in its cold run's order class: they move no more than twice what the cold run's
// move from today's (the tail as its own span, under main's head) plus 0.02, and the top token stays wherever the
// cold run's margin decides it. Cold prompts at two lengths, and a prompt that first restored from another's
// checkpoint inside their shared prefix. The float64 bar is the real-shape kernels test's.
test "inkling2 pack: a prompt restored from the prefix cache decodes from logits in its first run's order class (INKLING2_PACK)" {
    const dir = env.get(.INKLING2_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // A prompt's tail in its last chunk serves on NAX only.
    if (!@import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const tail_on = env.override(.MLX_SERVE_INKLING2_PROMPT_TAIL, "1");
    defer tail_on.restore();
    const a = testing.allocator;
    var cfg = try model.parseConfig(testing.io, a, std.mem.span(dir));
    defer cfg.deinit(a);
    @import("test_loads.zig").drop();
    var xfm = try driver.load(testing.io, a, &cfg, std.mem.span(dir), mlx.gpuStream());
    defer xfm.deinit();
    var ids: [1430]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 50000);
    var at: usize = 0;
    var yard: f32 = 0;
    for ([_]usize{ 300, ids.len }) |n| {
        const today = blk: {
            const saved = kernels.test_main;
            defer kernels.test_main = saved;
            kernels.test_main.set(.prompt_head, true);
            xfm.config.plugin.?.parsed.caps.folds_prompt_tail = false;
            defer xfm.config.plugin.?.parsed.caps.folds_prompt_tail = true;
            break :blk try cold(&xfm, ids[0..n], null);
        };
        var hc = HotPrefixCache.init(a, 4);
        defer hc.deinit();
        const c = try cold(&xfm, ids[0..n], &hc);
        yard = @max(yard, maxMove(&today, &c));
        std.debug.print("[inkling2 served] {d} tokens cold: logprobs move {d:.4} from today's\n", .{ n, maxMove(&today, &c) });
        const r = try warm(&xfm, ids[0..n], &hc, &at);
        // The restore reads the tail on today's few-row arms: how near today it lands says how much of the cold
        // run's move is the tail's arms.
        std.debug.print("[inkling2 served] {d} tokens restored: logprobs move {d:.4} from today's\n", .{ n, maxMove(&today, &r) });
        try expectOrderClass("an exact repeat", n, &c, &r, 2 * yard + 0.02);
    }

    // A 231-token prompt leaves its backoff checkpoint at 200; the second prompt shares its first 220 tokens, restores
    // there and forwards the rest, and its repeat restores at its own backoff.
    var other: [1430]u32 = undefined;
    @memcpy(other[0..220], ids[0..220]);
    for (other[220..], 220..) |*t, i| t.* = @intCast((i * 104729 + 7) % 50000);
    var hc = HotPrefixCache.init(a, 4);
    defer hc.deinit();
    _ = try cold(&xfm, ids[0..231], &hc);
    const shared = try warm(&xfm, &other, &hc, &at);
    try testing.expect(at <= 220);
    try expectOrderClass("a shared-prefix prompt's repeat", at, &shared, &try warm(&xfm, &other, &hc, &at), 2 * yard + 0.02);
}
