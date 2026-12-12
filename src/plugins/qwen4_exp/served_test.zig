//! The served path end to end: a tiny qwen4_exp pack with its MTP head loaded as the scheduler loads it, through the
//! plugin table behind the driver's shell (`parseConfig`, `driver.load`, the MTP head on the plugin's trunk through
//! `plugin/intree.zig`). Captured steps, the pipelined greedy decode (deferred n-gram PLE settled through
//! `forward_settle`), batched rows, a batched verify and MTP rounds (pinned and auto depth) emit the tokens, accepted
//! counts and logits the legacy path recorded on the tapes, with the host and the GPU n-gram gather.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const intree = @import("../../engines/mlx/plugin/intree.zig");
const depth_bounds = @import("../../engines/mlx/spec/mtp_depth_bounds.zig");
const lazyForward = @import("../../engines/mlx/generate/step.zig").lazyForward;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const test_clock = @import("../../sdk/testing/clock.zig");
const MtpHeadRef = @import("../../engines/mlx/spec/mtp_head_ref.zig").MtpHeadRef;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const qwen4 = @import("plugin.zig");
const ple_gpu = @import("ple_gpu.zig");
const fixture = @import("fixture.zig");
const Oracle = @import("oracle_test.zig").Oracle;

const testing = std.testing;
const Array = mlx.mlx_array;

/// The pack loaded as the scheduler loads it, with the steps the scheduler's load runs after the trunk.
const Pair = struct {
    tmp: testing.TmpDir,
    dir_buf: [std.fs.max_path_bytes]u8 = undefined,
    dir_len: usize = 0,
    scfg: model.ModelConfig,
    served: Transformer,

    fn open(precision: fixture.Precision, seed: u64) !*Pair {
        return openWith(precision, seed, .{});
    }

    fn openWith(precision: fixture.Precision, seed: u64, opts: fixture.Opts) !*Pair {
        const a = testing.allocator;
        const io = testing.io;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const files = try fixture.filesWith(arena.allocator(), seed, precision, opts);
        const p = try a.create(Pair);
        errdefer a.destroy(p);
        p.* = .{ .tmp = testing.tmpDir(.{}), .scfg = undefined, .served = undefined };
        errdefer p.tmp.cleanup();
        for (files) |f| try p.tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        p.dir_len = try p.tmp.dir.realPath(io, &p.dir_buf);
        p.scfg = try model.parseConfig(io, a, p.dir());
        if (p.scfg.plugin == null) return error.NotServed;
        errdefer p.scfg.deinit(a);
        p.served = try driver.load(io, a, &p.scfg, p.dir(), mlx.gpuStream());
        errdefer p.served.deinit();
        const x = intree.inner(&p.served) orelse return error.NoInnerTrunk;
        try x.qwen4MtpApplyKvQuant(.dense);
        _ = x.qwen4BuildDraftRerank();
        return p;
    }

    fn dir(p: *Pair) []const u8 {
        return p.dir_buf[0..p.dir_len];
    }

    fn close(p: *Pair) void {
        p.served.deinit();
        p.scfg.deinit(testing.allocator);
        p.tmp.cleanup();
        testing.allocator.destroy(p);
    }
};

/// A slot's engine caches and context.
const Slot = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    off: usize = 0,
    ctx: ForwardCtx = undefined,

    fn init(s: *Slot, layers: u32) !void {
        const ssm = try testing.allocator.alloc(SSMCacheEntry, layers);
        const gen = nextSsmMemberGen();
        for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
        s.* = .{ .kv = try KVCache.init(testing.allocator, layers), .ssm = ssm };
        s.ctx = .{ .cache = &s.kv, .moe_seq_offset = &s.off, .ssm_entries = s.ssm, .ssm_member_gen = gen, .capture_hidden = null, .vision_embeddings = null };
    }

    fn deinit(s: *Slot, x: *Transformer) void {
        x.discardDeferredPle(&s.ctx);
        @import("../../engines/mlx/plugin/settle.zig").release(x, &s.ctx);
        x.qwen4Trunk().?.ssmGroupDrop(s.ssm);
        for (s.ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(s.ssm);
        s.kv.deinit();
    }
};

fn tokens(g: *ops.Graph, ids: []const i32) !Array {
    return g.adopt(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32));
}

/// A request's emitted tokens and, with MTP, each round's accepted count.
const Run = struct { tokens: [24]u32 = @splat(0), n: usize = 0, accepted: std.ArrayList(u32) = .empty };

fn generate(x: *Transformer, head: ?MtpHeadRef, run: *Run) !void {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28, 40, 41, 3, 7 };
    const clock = test_clock.Frozen.init(testing.io);
    var gen = try Generator.initWithOptions(clock.io(), a, x, &tok, &prompt, run.tokens.len, .{ .temperature = 0.0 }, &.{}, .{
        .mtp_enabled = head != null,
        .mtp = head,
        .model_has_mtp = head != null,
    });
    defer gen.deinit(a);
    if (head == null) {
        while (run.n < run.tokens.len) : (run.n += 1) run.tokens[run.n] = (try gen.next(a)) orelse break;
        return;
    }
    while (try gen.nextMtp(a)) |res| {
        defer a.free(res.tokens);
        @memcpy(run.tokens[run.n..][0..res.tokens.len], res.tokens);
        run.n += res.tokens.len;
        try run.accepted.append(a, res.accepted_tokens);
    }
    try testing.expect(gen.mtp_attempted > 0);
}

/// Returns the drafts the plugin's rounds accepted.
fn expectSameRuns(p: *Pair, mtp: bool, oracle: *Oracle) !u32 {
    const head: ?MtpHeadRef = if (mtp) .{ .qwen4 = p.served.qwen4Trunk().? } else null;
    var run: Run = .{};
    defer run.accepted.deinit(testing.allocator);
    try generate(&p.served, head, &run);
    try testing.expect(run.n > 1);
    try oracle.checkIds(run.tokens[0..run.n], null);
    if (mtp) try oracle.checkIds(run.accepted.items, null);
    var sum: u32 = 0;
    for (run.accepted.items) |n| sum += n;
    return sum;
}

// ── tests ──

test "qwen4_exp served: the plugin claims the pack and the engine config is the legacy parse" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const p = try Pair.open(.q4, 31);
    defer p.close();
    var lcfg = try model.parseConfigLegacy(testing.io, testing.allocator, p.dir());
    defer lcfg.deinit(testing.allocator);
    // The load settles what the weights decide (the norm convention), on both configs.
    var w = try model.loadModelWeights(testing.io, testing.allocator, p.dir(), &lcfg, false);
    w.deinit();
    var cfg = p.scfg;
    cfg.plugin = null;
    try testing.expectEqualDeep(lcfg, cfg);
    try testing.expect(p.served.plugin != null and p.served.qwen4Trunk().?.qwen4_mtp != null);
    // load.zig compiles nothing on a served shell, and every test here forwards through shells like this one.
    const x = &p.served;
    try testing.expect(x.compiled_gdn_gate == null and x.compiled_moe_routing == null and x.compiled_gelu == null);
}

test "qwen4_exp served: captured steps and a pipelined greedy decode equal the legacy path bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    for ([_]fixture.Precision{ .bf16, .q4 }) |prec| {
        const p = try Pair.open(prec, 41);
        defer p.close();
        var oracle = try if (prec == .bf16) Oracle.open("served-steps-bf16") else Oracle.open("served-steps-q4");
        const x = &p.served;
        var slot: Slot = undefined;
        try slot.init(p.scfg.num_hidden_layers);
        defer slot.deinit(x);
        const steps = [_]struct { ids: []const i32, verify: bool = false }{
            .{ .ids = &.{ 3, 17, 42, 99, 7, 50, 1, 8, 66, 31 } },
            .{ .ids = &.{88} },
            .{ .ids = &.{ 5, 61, 100 }, .verify = true },
            .{ .ids = &.{ 9, 33, 77, 120, 2, 18, 19, 20, 21 } },
            .{ .ids = &.{64} },
        };
        for (steps) |st| {
            var g = ops.Graph.init(a, mlx.gpuStream());
            defer g.deinit();
            var last = mlx.mlx_array_new();
            var all = mlx.mlx_array_new();
            slot.ctx.capture_ssm_seq = st.verify;
            slot.ctx.spec_verify = st.verify;
            defer {
                slot.ctx.capture_ssm_seq = false;
                slot.ctx.spec_verify = false;
            }
            const l = try g.adopt(try x.forwardWithCaptureAll(&slot.ctx, try tokens(&g, st.ids), &last, &all));
            _ = try g.adopt(last);
            try oracle.check(l, null, false);
            try oracle.check(try g.adopt(all), null, false);
        }
        // The pipelined step: each next token a lazy argmax, the n-gram PLE deferred past the build.
        var toks: [6]u32 = undefined;
        {
            var g = ops.Graph.init(a, mlx.gpuStream());
            defer g.deinit();
            var logits = try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, &.{ 11, 12 })));
            for (&toks) |*t| {
                const sh = ops.shape(logits);
                const next = try g.argmax(try g.reshape(try g.sliceAxis(logits, 1, sh[1] - 1, sh[1]), &.{ 1, sh[2] }), -1, false);
                logits = try g.adopt(try lazyForward(x, &slot.ctx, next));
                const host = try g.astype(next, .uint32);
                try mlx.check(mlx.mlx_array_eval(host));
                t.* = mlx.mlx_array_data_uint32(host).?[0];
            }
            try x.flushDeferredPle(&slot.ctx);
        }
        try oracle.checkIds(&toks, null);
        try oracle.close();
    }
}

test "qwen4_exp served: batched rows and a batched verify equal the legacy tick per slot" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 43);
    defer p.close();
    var oracle = try Oracle.open("served-batched");
    const x = &p.served;
    var slots: [2]Slot = undefined;
    for (&slots) |*s| try s.init(p.scfg.num_hidden_layers);
    defer for (&slots) |*s| s.deinit(x);
    const prompts = [_][]const i32{ &.{ 4, 8, 15, 16, 23, 42, 9, 10, 11 }, &.{ 42, 101, 7, 1, 2 } };
    for (prompts, 0..) |pr, i| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        try oracle.check(try g.adopt(try x.forwardWith(&slots[i].ctx, try tokens(&g, pr))), null, false);
    }
    const ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    for ([_][2]u32{ .{ 77, 3 }, .{ 100, 64 }, .{ 11, 12 } }) |next| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        var hidden: ?[]Array = null;
        const offs = [_]u32{ @intCast(slots[0].off), @intCast(slots[1].off) };
        const rows = try x.forwardMoeBatchedDecode(&next, &ctxs, &offs, &hidden);
        for (rows) |r| _ = try g.adopt(r);
        for (hidden.?) |h| _ = try g.adopt(h);
        for (&slots) |*s| s.off += 1;
        defer {
            a.free(rows);
            a.free(hidden.?);
        }
        for (rows, hidden.?) |r, h| {
            try oracle.check(r, null, false);
            try oracle.check(h, null, false);
        }
    }
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const ids = [_]i32{ 5, 6, 7, 8, 9, 10 };
    const offs = [_]u32{ @intCast(slots[0].off), @intCast(slots[1].off) };
    var last = mlx.mlx_array_new();
    var all = mlx.mlx_array_new();
    const arr = try g.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 3 }, 2, .int32));
    const l = try g.adopt(try x.forwardMoeBatchedVerify(arr, &ctxs, &offs, &last, &all));
    for ([_]Array{ l, try g.adopt(last), try g.adopt(all) }) |got| try oracle.check(got, null, false);
    try oracle.close();
}

test "qwen4_exp served: batched decode below QSA budget evaluates QSA history arrays each tick" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const x = &p.served;
    const inner = intree.inner(x) orelse return error.NoInnerTrunk;

    var slots: [2]Slot = undefined;
    for (&slots) |*s| try s.init(p.scfg.num_hidden_layers);
    defer for (&slots) |*s| s.deinit(x);

    for ([_][]const i32{ &.{ 4, 8 }, &.{ 15, 16 } }, 0..) |pr, i| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const l = try g.adopt(try x.forwardWith(&slots[i].ctx, try tokens(&g, pr)));
        try mlx.check(mlx.mlx_array_eval(l));
        slots[i].off = pr.len;
    }

    const ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    // Keep kv <= budget + ratio - 1 (11) so `qsaMaskBatched` returns null and `logits` does not depend on QSA history.
    for ([_][2]u32{ .{ 11, 12 }, .{ 13, 14 }, .{ 15, 16 }, .{ 17, 18 } }) |next| {
        const offs = [_]u32{ @intCast(slots[0].off), @intCast(slots[1].off) };
        const rows = try x.forwardMoeBatchedDecode(&next, &ctxs, &offs, null);
        defer {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            a.free(rows);
        }
        for (rows) |r| try mlx.check(mlx.mlx_array_eval(r));
        try mlx.check(mlx.mlx_synchronize(x.s));
        for (&slots) |*s| s.off += 1;

        var checked: usize = 0;
        for (inner.moe_layers, 0..) |*lw, li| {
            if (lw.is_linear or lw.ple != null) continue;
            for (&slots) |*s| {
                const e = &s.ssm[li];
                inline for (.{ e.qsa_key_buf, e.aux_state, e.qsa_pooled_buf, e.qsa_pooled }) |arr| {
                    if (arr.ctx != null) {
                        var avail = false;
                        try mlx.check(mlx._mlx_array_is_available(&avail, arr));
                        try testing.expect(avail);
                        checked += 1;
                    }
                }
            }
        }
        try testing.expect(checked > 0);
    }
}

test "qwen4_exp served: greedy decode and MTP rounds emit the legacy tokens and accepted counts" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    // A random head drafts what the trunk rejects (every round rolls back); a sign-reading lm_head makes the head
    // agree often, so rounds accept all, some or none of their drafts.
    // The GPU n-gram gather (`--ple-gpu`, or auto on a roomy Mac) leaves the history owed past each decode step (`Owed.history`).
    defer ple_gpu.pleGpu().mode = .auto;
    for ([_]u64{ 47, 51, 51 }, [_]fixture.Opts{ .{}, .{ .sign_head = true }, .{ .sign_head = true } }, [_]bool{ false, false, true }, 0..) |seed, opts, gpu, k| {
        // The GPU arm keeps `HEADROOM` past the table: a 16 GB Mac's working set never has it.
        if (gpu and mlx.maxRecommendedWorkingSet() <= ple_gpu.HEADROOM) continue;
        ple_gpu.pleGpu().mode = if (gpu) .on else .off;
        var oracle = try switch (k) {
            0 => Oracle.open("served-runs-0"),
            1 => Oracle.open("served-runs-1"),
            else => Oracle.open("served-runs-2"),
        };
        const p = try Pair.openWith(.q4, seed, opts);
        defer p.close();
        if (gpu) try testing.expect(p.served.qwen4Trunk().?.qwen4.?.gpu != null);
        _ = try expectSameRuns(p, false, &oracle);
        const auto = try expectSameRuns(p, true, &oracle);
        depth_bounds.active = .{ .min = 2, .max = 2 };
        defer depth_bounds.active = .{};
        const pinned = try expectSameRuns(p, true, &oracle);
        if (opts.sign_head) try testing.expect(auto > 0 and pinned > 0);
        try oracle.close();
    }
}

test "qwen4_exp served: an image prompt (M-RoPE table, rows spliced across a chunk boundary) equals the legacy path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.openWith(.q4, 53, .{ .vision = true });
    defer p.close();
    var oracle = try Oracle.open("served-image");
    try testing.expectEqual(@as(u32, fixture.image_id), p.scfg.image_token_id);
    try testing.expect(p.scfg.plugin.?.parsed.mrope.rope_dims == 8);
    // 4 text tokens, a 2x3 image, 6 text tokens: past the image the positions resume after its widest axis.
    const T = 16;
    const img = fixture.image_id;
    const prompt = [T]i32{ 3, 17, 42, 99, img, img, img, img, img, img, 7, 8, 9, 10, 11, 12 };
    var table: [3 * T]i32 = undefined;
    for (0..T) |i| {
        const in_img = i >= 4 and i < 10;
        const r: i32 = if (in_img) @intCast((i - 4) / 3) else 0;
        const c: i32 = if (in_img) @intCast((i - 4) % 3) else 0;
        const t: i32 = if (i < 4) @intCast(i) else if (in_img) 4 else @intCast(i - 10 + 7);
        table[i] = t;
        table[T + i] = if (in_img) t + r else t;
        table[2 * T + i] = if (in_img) t + c else t;
    }
    var prng = std.Random.DefaultPrng.init(9);
    var buf: [6 * 64]f32 = undefined;
    for (&buf) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
    var g0 = ops.Graph.init(a, mlx.gpuStream());
    defer g0.deinit();
    const rows = try g0.astype(try g0.adopt(mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, 6, 64 }, 3, .float32)), .bfloat16);
    const x = &p.served;
    var slot: Slot = undefined;
    try slot.init(p.scfg.num_hidden_layers);
    slot.ctx.mrope_pos = &table;
    slot.ctx.mrope_total = T;
    slot.ctx.mrope_delta = 13 - T;
    slot.ctx.vision_embeddings = rows;
    defer slot.deinit(x);
    const chunks = [_]struct { ids: []const i32, offset: usize = 0, verify: bool = false }{
        .{ .ids = prompt[0..7] },
        .{ .ids = prompt[7..], .offset = 3 },
        .{ .ids = &.{88} },
        .{ .ids = &.{ 5, 61, 100 }, .verify = true },
        .{ .ids = &.{12} },
    };
    for (chunks) |ch| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        slot.ctx.vision_splice_offset = ch.offset;
        slot.ctx.capture_ssm_seq = ch.verify;
        slot.ctx.spec_verify = ch.verify;
        defer {
            slot.ctx.capture_ssm_seq = false;
            slot.ctx.spec_verify = false;
        }
        try oracle.check(try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, ch.ids))), null, false);
    }
    try oracle.close();
}

test "qwen4_exp served: merged [N, S] row-axis verify (N=7, S=2) matches solo forwardWithCaptureAll" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const N = 7;

    var solo_slots: [N]Slot = undefined;
    var grp_slots: [N]Slot = undefined;
    for (0..N) |i| {
        try solo_slots[i].init(p.scfg.num_hidden_layers);
        try grp_slots[i].init(p.scfg.num_hidden_layers);
    }
    defer for (0..N) |i| {
        solo_slots[i].deinit(x);
        grp_slots[i].deinit(x);
    };

    const prompts = [N][]const i32{
        &.{ 4, 8, 15, 16, 23 },
        &.{ 42, 101, 7, 1 },
        &.{ 9, 10, 11, 12, 13, 14 },
        &.{ 3, 17, 42 },
        &.{ 50, 1, 8, 66, 31 },
        &.{ 2, 18, 19, 20 },
        &.{ 77, 3, 100, 64, 11 },
    };
    for (0..N) |i| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const tok = try tokens(&g, prompts[i]);
        const ls = try g.adopt(try x.forwardWith(&solo_slots[i].ctx, tok));
        const lg = try g.adopt(try x.forwardWith(&grp_slots[i].ctx, tok));
        try mlx.check(mlx.mlx_array_eval(ls));
        try mlx.check(mlx.mlx_array_eval(lg));
        solo_slots[i].off = prompts[i].len;
        grp_slots[i].off = prompts[i].len;
    }

    const verify_ids = [N][2]i32{
        .{ 5, 6 }, .{ 7, 8 }, .{ 9, 10 }, .{ 11, 12 }, .{ 13, 14 }, .{ 15, 16 }, .{ 17, 18 },
    };
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var token_rows: [N]Array = undefined;
    var ctxs: [N]*ForwardCtx = undefined;
    for (0..N) |i| {
        token_rows[i] = try tokens(&g, &verify_ids[i]);
        ctxs[i] = &grp_slots[i].ctx;
    }
    var out_logits: [N]Array = undefined;
    var out_last: [N]Array = undefined;
    var out_all: [N]Array = undefined;
    try trunk.forwardRowAxisVerify(&token_rows, &ctxs, &out_logits, &out_last, &out_all, null, null);
    defer for (0..N) |i| {
        _ = mlx.mlx_array_free(out_logits[i]);
        _ = mlx.mlx_array_free(out_last[i]);
        _ = mlx.mlx_array_free(out_all[i]);
    };

    for (0..N) |i| {
        var s_last = mlx.mlx_array_new();
        var s_all = mlx.mlx_array_new();
        solo_slots[i].ctx.capture_ssm_seq = true;
        solo_slots[i].ctx.spec_verify = true;
        defer {
            solo_slots[i].ctx.capture_ssm_seq = false;
            solo_slots[i].ctx.spec_verify = false;
        }
        const s_logits = try g.adopt(try x.forwardWithCaptureAll(&solo_slots[i].ctx, token_rows[i], &s_last, &s_all));
        _ = try g.adopt(s_last);
        _ = try g.adopt(s_all);
        try testing.expect((try maxDiff(s_logits, out_logits[i], mlx.gpuStream())) <= 0.125);
        try testing.expect((try maxDiff(s_last, out_last[i], mlx.gpuStream())) <= 0.125);
        try testing.expect((try maxDiff(s_all, out_all[i], mlx.gpuStream())) <= 0.125);
    }
}

test "qwen4_exp served: merged [N, S] row-axis verify (N=2, S=3) matches solo forwardWithCaptureAll" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const N = 2;

    var solo_slots: [N]Slot = undefined;
    var grp_slots: [N]Slot = undefined;
    for (0..N) |i| {
        try solo_slots[i].init(p.scfg.num_hidden_layers);
        try grp_slots[i].init(p.scfg.num_hidden_layers);
    }
    defer for (0..N) |i| {
        solo_slots[i].deinit(x);
        grp_slots[i].deinit(x);
    };

    const prompts = [N][]const i32{
        &.{ 4, 8, 15, 16, 23 },
        &.{ 42, 101, 7, 1, 9, 10 },
    };
    for (0..N) |i| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const tok = try tokens(&g, prompts[i]);
        const ls = try g.adopt(try x.forwardWith(&solo_slots[i].ctx, tok));
        const lg = try g.adopt(try x.forwardWith(&grp_slots[i].ctx, tok));
        try mlx.check(mlx.mlx_array_eval(ls));
        try mlx.check(mlx.mlx_array_eval(lg));
        solo_slots[i].off = prompts[i].len;
        grp_slots[i].off = prompts[i].len;
    }

    const verify_ids = [N][3]i32{
        .{ 5, 6, 7 }, .{ 8, 9, 10 },
    };
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var token_rows: [N]Array = undefined;
    var ctxs: [N]*ForwardCtx = undefined;
    for (0..N) |i| {
        token_rows[i] = try tokens(&g, &verify_ids[i]);
        ctxs[i] = &grp_slots[i].ctx;
    }
    var out_logits: [N]Array = undefined;
    var out_last: [N]Array = undefined;
    var out_all: [N]Array = undefined;
    try trunk.forwardRowAxisVerify(&token_rows, &ctxs, &out_logits, &out_last, &out_all, null, null);
    defer for (0..N) |i| {
        _ = mlx.mlx_array_free(out_logits[i]);
        _ = mlx.mlx_array_free(out_last[i]);
        _ = mlx.mlx_array_free(out_all[i]);
    };

    for (0..N) |i| {
        var s_last = mlx.mlx_array_new();
        var s_all = mlx.mlx_array_new();
        solo_slots[i].ctx.capture_ssm_seq = true;
        solo_slots[i].ctx.spec_verify = true;
        defer {
            solo_slots[i].ctx.capture_ssm_seq = false;
            solo_slots[i].ctx.spec_verify = false;
        }
        const s_logits = try g.adopt(try x.forwardWithCaptureAll(&solo_slots[i].ctx, token_rows[i], &s_last, &s_all));
        _ = try g.adopt(s_last);
        _ = try g.adopt(s_all);
        try testing.expect((try maxDiff(s_logits, out_logits[i], mlx.gpuStream())) <= 0.125);
        try testing.expect((try maxDiff(s_last, out_last[i], mlx.gpuStream())) <= 0.125);
        try testing.expect((try maxDiff(s_all, out_all[i], mlx.gpuStream())) <= 0.125);
    }
}

test "qwen4_exp served: row-axis batched MTP head (N=6, variable widths) matches solo qwen4MtpForwardOn" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const mtp = @import("mtp.zig");
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const N = 6;
    const seqs = [N]c_int{ 1, 2, 1, 3, 1, 2 };
    const stream_dim: c_int = @intCast(trunk.config.hc_count * trunk.config.hidden_size);

    var prng = std.Random.DefaultPrng.init(0x7410);
    var solo_st: [N]mtp.Qwen4MtpState = undefined;
    var bat_st: [N]mtp.Qwen4MtpState = undefined;
    for (0..N) |i| {
        solo_st[i] = try trunk.qwen4MtpStateNew();
        bat_st[i] = try trunk.qwen4MtpStateNew();
    }
    defer for (0..N) |i| {
        solo_st[i].deinit();
        bat_st[i].deinit();
    };

    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var streams: [N]Array = undefined;
    var toks: [N]Array = undefined;
    var rows: [N]mtp.Qwen4MtpBatchRow = undefined;
    for (0..N) |i| {
        const sl = seqs[i];
        const buf = try a.alloc(f32, @intCast(sl * stream_dim));
        defer a.free(buf);
        for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
        streams[i] = try g.astype(try g.adopt(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, sl, stream_dim }, 3, .float32)), .bfloat16);
        var id_buf: [3]i32 = undefined;
        for (0..@intCast(sl)) |j| id_buf[j] = @intCast((i * 11 + j * 3 + 5) % 120);
        toks[i] = try g.adopt(mlx.mlx_array_new_data(&id_buf, &[_]c_int{sl}, 1, .int32));
        rows[i] = .{ .st = &bat_st[i], .stream = streams[i], .token_ids = toks[i], .pos_offset = 1 };
    }

    const bout = try trunk.qwen4MtpForwardBatched(&rows, .last_row, 2);
    defer {
        for (bout) |o| {
            if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
            if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
            if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
        }
        trunk.allocator.free(bout);
    }

    for (0..N) |i| {
        const sout = try trunk.qwen4MtpForwardOn(&solo_st[i], streams[i], toks[i], 1, null, .last_row);
        defer {
            _ = mlx.mlx_array_free(sout.logits);
            _ = mlx.mlx_array_free(sout.stream);
        }
        try testing.expect((try maxDiff(sout.logits, bout[i].logits, mlx.gpuStream())) <= 0.125);
        try testing.expect((try maxDiff(sout.stream, bout[i].stream, mlx.gpuStream())) <= 0.125);
    }
}

// ── GLP control vectors (the launch's `--glp`) ──

const glp_mod = @import("../../sdk/weights/glp.zig");
const parity = @import("../../sdk/testing/parity.zig");
const CaptureLayers = @import("../../engines/mlx/forward_ctx.zig").CaptureLayers;

/// A GLP vector steering `ids` with the unit rows `dirs` (`ids.len` rows of `width`).
fn glpVector(ids: []const u32, width: usize, dirs: []const f32) glp_mod.Vector {
    return .{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = width, .layers = ids, .directions = dirs, .alpha_default = 1, .name = "fixture", .base_model = "" };
}

/// `rows` unit rows of `width` from a fixed seed, written to `out`.
fn unitDirs(seed: u64, rows: usize, width: usize, out: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..rows) |r| {
        const row = out[r * width ..][0..width];
        var norm: f64 = 0;
        for (row) |*v| {
            v.* = rnd.float(f32) * 2 - 1;
            norm += @as(f64, v.*) * v.*;
        }
        const inv: f32 = @floatCast(1 / @sqrt(norm));
        for (row) |*v| v.* *= inv;
    }
}

/// `slot`'s forward of `ids` with every layer's output stream captured: `out[i]` is what leaves layer i.
fn captureLayers(x: *Transformer, slot: *Slot, ids: []const i32, out: []Array) !void {
    var cap_ids: [64]u32 = undefined;
    for (out, 0..) |_, i| cap_ids[i] = @intCast(i);
    for (out) |*o| o.* = mlx.mlx_array_new();
    var cl: CaptureLayers = .{ .ids = cap_ids[0..out.len], .out = out };
    slot.ctx.capture_layers = &cl;
    defer slot.ctx.capture_layers = null;
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    _ = try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, ids)));
}

/// `out` as fresh handles.
fn newCaps(out: []Array) void {
    for (out) |*o| o.* = mlx.mlx_array_new();
}

/// The handles a capture or a row forward filled; an empty one is not MLX's to free.
fn freeCaps(out: []const Array) void {
    for (out) |c| {
        if (c.ctx != null) _ = mlx.mlx_array_free(c);
    }
}

/// A captured stream `[1, rows, width]` on the host.
fn streamF32(a: std.mem.Allocator, cap: Array, rows: usize, width: usize) ![]f32 {
    return parity.evalToF32(a, cap, rows * width, mlx.gpuStream());
}

/// `|row . d|` of the stream's `rows` rows.
fn dots(stream: []const f32, d: []const f32, rows: usize, out: []f64) void {
    for (0..rows) |r| {
        var c: f64 = 0;
        for (d, 0..) |dj, j| c += @as(f64, stream[r * d.len + j]) * dj;
        out[r] = @abs(c);
    }
}

test "qwen4_exp glp: a vector at alpha 0 is the stock model bit for bit, every layer's stream and the greedy tokens alike" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const p = try Pair.open(.q4, 47);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n * width > 1024) return error.SkipZigTest;
    var dirs: [1024]f32 = undefined;
    unitDirs(11, n, width, &dirs);
    const v = glpVector(&.{ 0, 1, 2, 3 }, width, dirs[0 .. n * width]);
    var stock: Slot = undefined;
    var armed: Slot = undefined;
    try stock.init(p.scfg.num_hidden_layers);
    defer stock.deinit(x);
    try armed.init(p.scfg.num_hidden_layers);
    defer armed.deinit(x);
    const ids = [_]i32{ 3, 17, 42, 99, 7, 50 };
    var s_cap: [8]Array = undefined;
    var a_cap: [8]Array = undefined;
    defer freeCaps(s_cap[0..n]);
    defer freeCaps(a_cap[0..n]);
    var stock_run: Run = .{};
    var armed_run: Run = .{};
    var stock_mtp: Run = .{};
    var armed_mtp: Run = .{};
    defer stock_run.accepted.deinit(testing.allocator);
    defer armed_run.accepted.deinit(testing.allocator);
    defer stock_mtp.accepted.deinit(testing.allocator);
    defer armed_mtp.accepted.deinit(testing.allocator);
    try captureLayers(x, &stock, &ids, s_cap[0..n]);
    try generate(x, null, &stock_run);
    try generate(x, .{ .qwen4 = trunk }, &stock_mtp);
    try trunk.armGlp(.{ .vector = &v, .alpha = 0 });
    try captureLayers(x, &armed, &ids, a_cap[0..n]);
    try generate(x, null, &armed_run);
    try generate(x, .{ .qwen4 = trunk }, &armed_mtp);
    for (0..n) |i| try ops.expectBitEqual(a_cap[i], s_cap[i]);
    try testing.expectEqualSlices(u32, stock_run.tokens[0..stock_run.n], armed_run.tokens[0..armed_run.n]);
    try testing.expectEqualSlices(u32, stock_mtp.tokens[0..stock_mtp.n], armed_mtp.tokens[0..armed_mtp.n]);
    try testing.expectEqualSlices(u32, stock_mtp.accepted.items, armed_mtp.accepted.items);
}

test "qwen4_exp glp: direction.N takes its component out of layer N's output stream, and of nothing before it" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 53);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n > 8 or width > 1024) return error.SkipZigTest;
    var stock: Slot = undefined;
    var armed: Slot = undefined;
    try stock.init(p.scfg.num_hidden_layers);
    defer stock.deinit(x);
    try armed.init(p.scfg.num_hidden_layers);
    defer armed.deinit(x);
    const ids = [_]i32{ 3, 17, 42, 99, 7, 50 };
    var s_cap: [8]Array = undefined;
    var a_cap: [8]Array = undefined;
    defer freeCaps(s_cap[0..n]);
    defer freeCaps(a_cap[0..n]);
    try captureLayers(x, &stock, &ids, s_cap[0..n]);
    const s1 = try streamF32(a, s_cap[1], ids.len, width);
    defer a.free(s1);
    // The direction is the stock stream's last row: projected along it, that row empties.
    var dbuf: [1024]f32 = undefined;
    const d = dbuf[0..width];
    const last = s1[(ids.len - 1) * width ..][0..width];
    var norm: f64 = 0;
    for (last) |c| norm += @as(f64, c) * c;
    norm = @sqrt(norm);
    try testing.expect(norm > 1e-3);
    for (d, last) |*o, c| o.* = @floatCast(@as(f64, c) / norm);
    const v = glpVector(&.{1}, width, d);
    try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
    try captureLayers(x, &armed, &ids, a_cap[0..n]);
    try ops.expectBitEqual(a_cap[0], s_cap[0]);
    try testing.expect(!try parity.bf16BitEqual(a_cap[2], s_cap[2], mlx.gpuStream()));
    const a1 = try streamF32(a, a_cap[1], ids.len, width);
    defer a.free(a1);
    var row_max: f32 = 0;
    for (s1) |c| row_max = @max(row_max, @abs(c));
    for (0..ids.len) |r| {
        var coef: f64 = 0;
        var left: f64 = 0;
        for (d, 0..) |dj, j| {
            coef += @as(f64, s1[r * width + j]) * dj;
            left += @as(f64, a1[r * width + j]) * dj;
        }
        // Each row is the stock row less its component, to the stream's own rounding; what stays along d is rounding too.
        for (d, 0..) |dj, j| try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, s1[r * width + j]) - coef * dj)), a1[r * width + j], row_max / 64);
        try testing.expect(left <= 0.02 * @abs(coef) + row_max / 256);
    }
}

test "qwen4_exp glp: a direction on one stream element empties that element of layer N's stream and touches nothing else" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 57);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n != 4 or width > 1024) return error.SkipZigTest;
    var stock: Slot = undefined;
    var armed: Slot = undefined;
    try stock.init(p.scfg.num_hidden_layers);
    defer stock.deinit(x);
    try armed.init(p.scfg.num_hidden_layers);
    defer armed.deinit(x);
    const ids = [_]i32{ 3, 17, 42, 99, 7, 50 };
    var s_cap: [8]Array = undefined;
    var a_cap: [8]Array = undefined;
    defer freeCaps(s_cap[0..n]);
    defer freeCaps(a_cap[0..n]);
    try captureLayers(x, &stock, &ids, s_cap[0..n]);
    // Stream 2, hidden 5: the vector is stream-major, `d[s * hidden + j]`.
    const at: usize = 2 * p.scfg.hidden_size + 5;
    var dbuf: [1024]f32 = @splat(0);
    dbuf[at] = 1;
    const v = glpVector(&.{2}, width, dbuf[0..width]);
    try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
    try captureLayers(x, &armed, &ids, a_cap[0..n]);
    try ops.expectBitEqual(a_cap[0], s_cap[0]);
    try ops.expectBitEqual(a_cap[1], s_cap[1]);
    try testing.expect(!try parity.bf16BitEqual(a_cap[3], s_cap[3], mlx.gpuStream()));
    const s2 = try streamF32(a, s_cap[2], ids.len, width);
    defer a.free(s2);
    const a2 = try streamF32(a, a_cap[2], ids.len, width);
    defer a.free(a2);
    for (0..ids.len * width) |j| {
        if (j % width == at) try testing.expectEqual(@as(f32, 0), a2[j]) else try testing.expectEqual(s2[j], a2[j]);
    }
}

test "qwen4_exp glp: every steered layer's stream loses its direction, on the prompt forward and on each decode step" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 61);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n * width > 1024) return error.SkipZigTest;
    var dirs: [1024]f32 = undefined;
    unitDirs(17, n, width, &dirs);
    const steps = [_][]const i32{ &.{ 3, 17, 42, 99, 7, 50 }, &.{12}, &.{88}, &.{ 5, 9 } };
    var stock: Slot = undefined;
    var armed: Slot = undefined;
    try stock.init(p.scfg.num_hidden_layers);
    defer stock.deinit(x);
    try armed.init(p.scfg.num_hidden_layers);
    defer armed.deinit(x);
    var s_cap: [steps.len][8]Array = undefined;
    var a_cap: [steps.len][8]Array = undefined;
    for (steps, 0..) |_, k| {
        newCaps(s_cap[k][0..n]);
        newCaps(a_cap[k][0..n]);
    }
    defer for (steps, 0..) |_, k| {
        freeCaps(s_cap[k][0..n]);
        freeCaps(a_cap[k][0..n]);
    };
    for (steps, 0..) |ids, k| try captureLayers(x, &stock, ids, s_cap[k][0..n]);
    const v = glpVector(&.{ 0, 1, 2, 3 }, width, dirs[0 .. n * width]);
    try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
    for (steps, 0..) |ids, k| try captureLayers(x, &armed, ids, a_cap[k][0..n]);
    var stock_total: f64 = 0;
    var steered_total: f64 = 0;
    var norm_total: f64 = 0;
    for (steps, 0..) |ids, k| for (0..n) |i| {
        const s = try streamF32(a, s_cap[k][i], ids.len, width);
        defer a.free(s);
        const g = try streamF32(a, a_cap[k][i], ids.len, width);
        defer a.free(g);
        const d = dirs[i * width ..][0..width];
        var cs: [16]f64 = undefined;
        var cg: [16]f64 = undefined;
        dots(s, d, ids.len, &cs);
        dots(g, d, ids.len, &cg);
        for (0..ids.len) |r| {
            var norm: f64 = 0;
            for (0..width) |j| {
                norm += @as(f64, s[r * width + j]) * s[r * width + j];
            }
            norm = @sqrt(norm);
            // What a steered row keeps along the direction is a tenth of what it lost, at most, and rounding noise.
            try testing.expect(cg[r] <= 0.1 * cs[r] + norm / 1024);
            stock_total += cs[r];
            steered_total += cg[r];
            norm_total += norm;
        }
    };
    // The stock streams carried their directions, and together the steered ones keep under 2% of it.
    try testing.expect(stock_total >= 0.01 * norm_total);
    try testing.expect(steered_total <= 0.02 * stock_total);
}

test "qwen4_exp glp: the batched prefill and the row-axis verify steer as the solo forward does" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const prompts = [_][]const i32{ &.{ 4, 8, 15, 16, 23, 42 }, &.{ 9, 10, 11, 12, 13 } };
    const verify_ids = [_][2]i32{ .{ 77, 3 }, .{ 100, 64 } };
    const p = try Pair.open(.q4, 59);
    defer p.close();
    const q = try Pair.open(.q4, 59);
    defer q.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const bare_trunk = q.served.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n * width > 1024) return error.SkipZigTest;
    var dirs: [1024]f32 = undefined;
    unitDirs(19, n, width, &dirs);
    const v = glpVector(&.{ 0, 1, 2, 3 }, width, dirs[0 .. n * width]);
    try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
    var solo: [2]Slot = undefined;
    var batched: [2]Slot = undefined;
    var bare: [2]Slot = undefined;
    for (0..2) |i| {
        try solo[i].init(p.scfg.num_hidden_layers);
        try batched[i].init(p.scfg.num_hidden_layers);
        try bare[i].init(p.scfg.num_hidden_layers);
    }
    defer for (0..2) |i| {
        solo[i].deinit(x);
        batched[i].deinit(x);
        bare[i].deinit(&q.served);
    };
    var solo_last: [2]Array = undefined;
    var batched_out: [2]Array = undefined;
    var bare_out: [2]Array = undefined;
    var vout: [2]Array = undefined;
    var vlast: [2]Array = undefined;
    var vall: [2]Array = undefined;
    var bout: [2]Array = undefined;
    var blast: [2]Array = undefined;
    var ball: [2]Array = undefined;
    for ([_]*[2]Array{ &solo_last, &batched_out, &bare_out, &vout, &vlast, &vall, &bout, &blast, &ball }) |holder| newCaps(holder);
    defer for ([_][2]Array{ solo_last, batched_out, bare_out, vout, vlast, vall, bout, blast, ball }) |pair| freeCaps(&pair);
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var toks: [2]Array = undefined;
    var bare_toks: [2]Array = undefined;
    for (0..2) |i| {
        toks[i] = try tokens(&g, prompts[i]);
        bare_toks[i] = try tokens(&g, prompts[i]);
        const logits = try g.adopt(try x.forwardWith(&solo[i].ctx, toks[i]));
        solo_last[i] = g.escape(try g.sliceAxis(logits, 1, @intCast(prompts[i].len - 1), @intCast(prompts[i].len)));
    }
    const ctxs = [_]*ForwardCtx{ &batched[0].ctx, &batched[1].ctx };
    const bare_ctxs = [_]*ForwardCtx{ &bare[0].ctx, &bare[1].ctx };
    try trunk.forwardQwen4PrefillRows(&toks, &ctxs, &batched_out);
    try bare_trunk.forwardQwen4PrefillRows(&bare_toks, &bare_ctxs, &bare_out);
    for (0..2) |i| {
        const gap = try maxDiff(solo_last[i], batched_out[i], mlx.gpuStream());
        const steer = try maxDiff(bare_out[i], batched_out[i], mlx.gpuStream());
        try testing.expect(gap <= 0.125);
        try testing.expect(steer > 8 * @max(gap, 1e-3));
    }
    // The verify rows of the two batched-prefilled slots, against the same rows of the solo ones.
    var rows: [2]Array = undefined;
    var bare_rows: [2]Array = undefined;
    for (0..2) |i| {
        rows[i] = try tokens(&g, &verify_ids[i]);
        bare_rows[i] = try tokens(&g, &verify_ids[i]);
    }
    try trunk.forwardRowAxisVerify(&rows, &ctxs, &vout, &vlast, &vall, null, null);
    try bare_trunk.forwardRowAxisVerify(&bare_rows, &bare_ctxs, &bout, &blast, &ball, null, null);
    for (0..2) |i| {
        var s_last = mlx.mlx_array_new();
        var s_all = mlx.mlx_array_new();
        solo[i].ctx.capture_ssm_seq = true;
        solo[i].ctx.spec_verify = true;
        defer {
            solo[i].ctx.capture_ssm_seq = false;
            solo[i].ctx.spec_verify = false;
        }
        const s_logits = try g.adopt(try x.forwardWithCaptureAll(&solo[i].ctx, try tokens(&g, &verify_ids[i]), &s_last, &s_all));
        _ = try g.adopt(s_last);
        _ = try g.adopt(s_all);
        const gap = try maxDiff(s_logits, vout[i], mlx.gpuStream());
        const steer = try maxDiff(bout[i], vout[i], mlx.gpuStream());
        try testing.expect(gap <= 0.125);
        try testing.expect(steer > 8 * @max(gap, 1e-3));
    }
}

test "qwen4_exp glp: a real pack under a real vector steers every listed layer's output stream (QWEN4_TEST_MODEL, GLP_TEST_VECTOR)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const vector_path = std.c.getenv("GLP_TEST_VECTOR") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var why: [512]u8 = undefined;
    var v = try glp_mod.read(a, io, std.mem.span(vector_path), .residual_stream_post_layer, &why);
    defer v.deinit(a);
    var cfg = try model.parseConfig(io, a, std.mem.span(model_dir));
    defer cfg.deinit(a);
    var weights = try model.loadModelWeights(io, a, std.mem.span(model_dir), &cfg, false);
    defer weights.deinit();
    var xfm = try @import("trunk.zig").Trunk.init(io, a, cfg, &weights);
    defer xfm.deinit();
    xfm.compileQwen4Hc();
    xfm.compileGdnGate();
    xfm.compileMoeRouting();
    const n: usize = @intCast(cfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(cfg.hc_count)) * cfg.hidden_size;
    // Another pack than the vector's: nothing to check here.
    if (n > 256 or width != v.width or v.layers[v.layers.len - 1] >= n) return error.SkipZigTest;
    const toks = [_]i32{ 100, 137, 174, 211, 248, 285, 322, 359 };
    const ids = mlx.mlx_array_new_data(&toks, &[_]c_int{ 1, toks.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    var cap_ids: [256]u32 = undefined;
    var s_cap: [256]Array = undefined;
    var a_cap: [256]Array = undefined;
    for (0..n) |i| cap_ids[i] = @intCast(i);
    newCaps(s_cap[0..n]);
    defer freeCaps(s_cap[0..n]);
    newCaps(a_cap[0..n]);
    defer freeCaps(a_cap[0..n]);
    const TestSlot = @import("forward.zig").Qwen4TestSlot;
    const stock = try TestSlot.init(a, cfg.num_hidden_layers);
    defer stock.deinit(a);
    const armed = try TestSlot.init(a, cfg.num_hidden_layers);
    defer armed.deinit(a);
    for ([_]*TestSlot{ stock, armed }, [_][]Array{ s_cap[0..n], a_cap[0..n] }) |slot, caps| {
        var cl: CaptureLayers = .{ .ids = cap_ids[0..n], .out = caps };
        slot.ctx.capture_layers = &cl;
        _ = mlx.mlx_array_free(try xfm.forwardWith(&slot.ctx, ids));
        if (slot == stock) try xfm.armGlp(.{ .vector = &v, .alpha = 1 });
    }
    const first = v.layers[0];
    for (0..first) |i| try ops.expectBitEqual(a_cap[i], s_cap[i]);
    var stock_total: f64 = 0;
    var steered_total: f64 = 0;
    var norm_total: f64 = 0;
    for (v.layers, 0..) |id, k| {
        const s = try streamF32(a, s_cap[id], toks.len, width);
        defer a.free(s);
        const g = try streamF32(a, a_cap[id], toks.len, width);
        defer a.free(g);
        const d = v.directions[k * width ..][0..width];
        for (0..toks.len) |r| {
            const s_row = s[r * width ..][0..width];
            const g_row = g[r * width ..][0..width];
            var coef: f64 = 0;
            var left: f64 = 0;
            var norm: f64 = 0;
            var max_abs: f32 = 0;
            for (s_row, g_row, d) |x, y, dj| {
                coef += @as(f64, x) * dj;
                left += @as(f64, y) * dj;
                norm += @as(f64, x) * x;
                max_abs = @max(max_abs, @abs(x));
            }
            // What a steered row keeps along the direction is a tenth of what it lost, at most, and rounding noise.
            try testing.expect(@abs(left) <= 0.1 * @abs(coef) + @sqrt(norm) / 1024);
            if (id == first) for (d, 0..) |dj, j| try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, s_row[j]) - coef * dj)), g_row[j], max_abs / 64);
            stock_total += @abs(coef);
            steered_total += @abs(left);
            norm_total += @sqrt(norm);
        }
    }
    // The stock streams carried the vector's directions, and together the steered ones keep under 2% of it.
    try testing.expect(stock_total >= 1e-3 * norm_total);
    try testing.expect(steered_total <= 0.02 * stock_total);
}

test "qwen4_exp served: forwardQwen4PrefillRows batch_proj matches serial across 3 ragged rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const p = try Pair.open(.q4, 1682);
    defer p.close();
    const trunk = p.served.qwen4Trunk().?;
    const n_layers = trunk.config.num_hidden_layers;

    const seqs = [_][]const i32{
        &.{ 5, 11, 17, 23 },
        &.{ 3, 9, 15, 21, 27, 33 },
        &.{ 7, 13, 19 },
    };
    var solo_slots: [3]Slot = undefined;
    var bat_slots: [3]Slot = undefined;
    for (0..3) |i| {
        try solo_slots[i].init(n_layers);
        try bat_slots[i].init(n_layers);
    }
    defer for (0..3) |i| {
        solo_slots[i].deinit(&p.served);
        bat_slots[i].deinit(&p.served);
    };

    var tok_arrs: [3]Array = undefined;
    var bat_ctxs: [3]*ForwardCtx = undefined;
    for (seqs, 0..) |ids, i| {
        tok_arrs[i] = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
        bat_ctxs[i] = &bat_slots[i].ctx;
    }
    defer for (tok_arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var bat_logits: [3]Array = @splat(.{ .ctx = null });
    defer for (bat_logits) |l| if (l.ctx != null) {
        _ = mlx.mlx_array_free(l);
    };
    try trunk.forwardQwen4PrefillRows(&tok_arrs, &bat_ctxs, &bat_logits);

    for (seqs, 0..) |ids, i| {
        const solo_l = try trunk.forwardQwen4With(&solo_slots[i].ctx, tok_arrs[i]);
        defer _ = mlx.mlx_array_free(solo_l);
        const sh = mlx.getShape(solo_l);
        const s_len: c_int = @intCast(ids.len);
        var solo_last = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(solo_last);
        try mlx.check(mlx.mlx_slice(&solo_last, solo_l, &[_]c_int{ 0, s_len - 1, 0 }, 3, &[_]c_int{ 1, s_len, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, mlx.gpuStream()));
        try testing.expect((try maxDiff(solo_last, bat_logits[i], mlx.gpuStream())) <= 0.125);
    }
}

test "qwen4_exp served: nested language_model.model.mtp head loads and matches language_model.mtp forward" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const p_std = try Pair.openWith(.q4, 43, .{ .nested_mtp = false });
    defer p_std.close();
    const p_nested = try Pair.openWith(.q4, 43, .{ .nested_mtp = true });
    defer p_nested.close();

    const t_std = p_std.served.qwen4Trunk().?;
    const t_nested = p_nested.served.qwen4Trunk().?;
    try testing.expect(t_std.qwen4_mtp != null);
    try testing.expect(t_nested.qwen4_mtp != null);

    var st_std = try t_std.qwen4MtpStateNew();
    defer st_std.deinit();
    var st_nested = try t_nested.qwen4MtpStateNew();
    defer st_nested.deinit();

    const stream_dim: c_int = @intCast(t_std.config.hc_count * t_std.config.hidden_size);
    const buf = try a.alloc(f32, @intCast(2 * stream_dim));
    defer a.free(buf);
    var prng = std.Random.DefaultPrng.init(0x5a17);
    for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.25;

    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const stream = try g.astype(try g.adopt(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, 2, stream_dim }, 3, .float32)), .bfloat16);
    const ids = [_]i32{ 5, 17 };
    const toks = try g.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{2}, 1, .int32));

    const out_std = try t_std.qwen4MtpForwardOn(&st_std, stream, toks, 1, null, .last_row);
    defer {
        if (out_std.logits.ctx != null) _ = mlx.mlx_array_free(out_std.logits);
        if (out_std.stream.ctx != null) _ = mlx.mlx_array_free(out_std.stream);
        if (out_std.mixed.ctx != null) _ = mlx.mlx_array_free(out_std.mixed);
    }
    const out_nested = try t_nested.qwen4MtpForwardOn(&st_nested, stream, toks, 1, null, .last_row);
    defer {
        if (out_nested.logits.ctx != null) _ = mlx.mlx_array_free(out_nested.logits);
        if (out_nested.stream.ctx != null) _ = mlx.mlx_array_free(out_nested.stream);
        if (out_nested.mixed.ctx != null) _ = mlx.mlx_array_free(out_nested.mixed);
    }
    try testing.expectEqual(@as(f32, 0.0), try maxDiff(out_std.logits, out_nested.logits, mlx.gpuStream()));
}

test "qwen4_exp served: dense BF16 language_model.model.mtp head requantizes to trunk affine bits and forwards" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.openWith(.q4, 43, .{ .nested_mtp = true, .dense_mtp = true });
    defer p.close();

    const t = p.served.qwen4Trunk().?;
    try testing.expectEqual(@as(u32, 4), t.config.quant_bits);
    const mtp = t.qwen4_mtp orelse return error.TestUnexpectedResult;
    try testing.expect(mtp.layer.attn.full.k_s.ctx != null);
    try testing.expect(mtp.layer.mlp.moe.switch_gate_s.ctx != null);
    try testing.expect(mtp.fc_emb_s.ctx != null);

    var st = try t.qwen4MtpStateNew();
    defer st.deinit();
    const stream_dim: c_int = @intCast(t.config.hc_count * t.config.hidden_size);
    const buf = try a.alloc(f32, @intCast(2 * stream_dim));
    defer a.free(buf);
    var prng = std.Random.DefaultPrng.init(0x5a17);
    for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.25;

    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const stream = try g.astype(try g.adopt(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, 2, stream_dim }, 3, .float32)), .bfloat16);
    const ids = [_]i32{ 5, 17 };
    const toks = try g.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{2}, 1, .int32));

    const out = try t.qwen4MtpForwardOn(&st, stream, toks, 1, null, .last_row);
    defer {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
        if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
        if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
    }
    try testing.expect(out.logits.ctx != null);
    try mlx.check(mlx.mlx_array_eval(out.logits));
}
