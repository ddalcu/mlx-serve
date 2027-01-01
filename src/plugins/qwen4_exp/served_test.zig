//! The served path end to end: a tiny qwen4_exp pack with its MTP head loaded as the scheduler loads it, through the
//! plugin table behind the driver's shell (`parseConfig`, `driver.load`, the MTP head on the plugin's trunk through
//! `plugin/intree.zig`). Captured steps, the pipelined greedy decode (deferred n-gram PLE settled through
//! `forward_settle`), batched rows, a batched verify and MTP rounds (pinned and auto depth) emit the tokens, accepted
//! counts and logits the legacy path recorded on the tapes, with the host and the GPU n-gram gather.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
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
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const qwen4 = @import("plugin.zig");
const streamed = @import("../../sdk/weights/streamed.zig");
const routed = @import("../../sdk/weights/routed.zig");
const ple_gpu = @import("ple_gpu.zig");
const fixture = @import("fixture.zig");
const lora = @import("../../sdk/weights/lora.zig");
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
        return openInner(precision, seed, opts, null, null);
    }

    /// `openWith`, under the launch's `--lora` = `adapter_dir`.
    fn openAdapted(precision: fixture.Precision, seed: u64, adapter_dir: []const u8) !*Pair {
        return openInner(precision, seed, .{}, adapter_dir, null);
    }

    fn openStreamed(precision: fixture.Precision, seed: u64, opts: fixture.Opts, stream_setting: ?streamed.Setting) !*Pair {
        return openInner(precision, seed, opts, null, stream_setting);
    }

    fn openInner(precision: fixture.Precision, seed: u64, opts: fixture.Opts, adapter: ?[]const u8, stream_setting: ?streamed.Setting) !*Pair {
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
        if (adapter) |ad| lora.setLaunch(p.dir(), .{ .path = ad }, &.{});
        p.scfg.stream_experts_override = stream_setting;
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
            ssmFreeSpecCapture(e);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(s.ssm);
        s.kv.deinit();
    }
};

fn tokens(g: *ops.Graph, ids: []const i32) !Array {
    return g.adopt(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32));
}

/// A request's emitted tokens and, with MTP, each round's accepted count; `glp` runs it as a `+glp` request.
const Run = struct { tokens: [24]u32 = @splat(0), n: usize = 0, accepted: std.ArrayList(u32) = .empty, glp: bool = false };

fn generate(x: *Transformer, head: ?MtpHeadRef, run: *Run) !void {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28, 40, 41, 3, 7 };
    const clock = test_clock.Frozen.init(testing.io);
    var ctx = x.defaultCtx();
    ctx.glp = run.glp;
    var gen = try Generator.initWithOptions(clock.io(), a, x, &tok, &prompt, run.tokens.len, .{ .temperature = 0.0 }, &.{}, .{
        .ctx = ctx,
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
    return .{ .width = width, .layers = ids, .directions = dirs, .alpha_default = 1, .name = "fixture" };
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
    newCaps(out);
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
    armed.ctx.glp = true;
    const ids = [_]i32{ 3, 17, 42, 99, 7, 50 };
    var s_cap: [8]Array = @splat(.{ .ctx = null });
    var a_cap: [8]Array = @splat(.{ .ctx = null });
    defer freeCaps(s_cap[0..n]);
    defer freeCaps(a_cap[0..n]);
    var stock_run: Run = .{};
    var armed_run: Run = .{ .glp = true };
    var stock_mtp: Run = .{};
    var armed_mtp: Run = .{ .glp = true };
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

test "qwen4_exp glp: a +glp request's steered layer loses its direction on the prompt forward and each decode step, the layer before it and a plain request are untouched" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const p = try Pair.open(.q4, 61);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n < 4 or n * width > 1024) return error.SkipZigTest;
    const steered = [_]u32{ 1, 3 };
    var dirs: [1024]f32 = undefined;
    unitDirs(17, steered.len, width, &dirs);
    const steps = [_][]const i32{ &.{ 3, 17, 42, 99, 7, 50 }, &.{12}, &.{88}, &.{ 5, 9 } };
    var stock: Slot = undefined;
    var armed: Slot = undefined;
    var plain: Slot = undefined;
    try stock.init(p.scfg.num_hidden_layers);
    defer stock.deinit(x);
    try armed.init(p.scfg.num_hidden_layers);
    defer armed.deinit(x);
    try plain.init(p.scfg.num_hidden_layers);
    defer plain.deinit(x);
    armed.ctx.glp = true;
    var s_cap: [steps.len][8]Array = undefined;
    var a_cap: [steps.len][8]Array = undefined;
    var p_cap: [steps.len][8]Array = undefined;
    for (steps, 0..) |_, k| {
        newCaps(s_cap[k][0..n]);
        newCaps(a_cap[k][0..n]);
        newCaps(p_cap[k][0..n]);
    }
    defer for (steps, 0..) |_, k| {
        freeCaps(s_cap[k][0..n]);
        freeCaps(a_cap[k][0..n]);
        freeCaps(p_cap[k][0..n]);
    };
    for (steps, 0..) |ids, k| try captureLayers(x, &stock, ids, s_cap[k][0..n]);
    const v = glpVector(&steered, width, dirs[0 .. steered.len * width]);
    try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
    for (steps, 0..) |ids, k| try captureLayers(x, &armed, ids, a_cap[k][0..n]);
    for (steps, 0..) |ids, k| try captureLayers(x, &plain, ids, p_cap[k][0..n]);
    for (steps, 0..) |_, k| try ops.expectBitEqual(a_cap[k][0], s_cap[k][0]);
    for (steps, 0..) |_, k| for (0..n) |i| try ops.expectBitEqual(p_cap[k][i], s_cap[k][i]);
    var stock_total: f64 = 0;
    var steered_total: f64 = 0;
    var norm_total: f64 = 0;
    for (steps, 0..) |ids, k| for (steered, 0..) |layer, i| {
        const s = try streamF32(a, s_cap[k][layer], ids.len, width);
        defer a.free(s);
        const g = try streamF32(a, a_cap[k][layer], ids.len, width);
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

test "qwen4_exp glp: the batched prefill and the row-axis verify carry plain rows, which an armed vector leaves bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const prompts = [_][]const i32{ &.{ 4, 8, 15, 16, 23, 42 }, &.{ 9, 10, 11, 12, 13 } };
    const verify_ids = [_][2]i32{ .{ 77, 3 }, .{ 100, 64 } };
    const p = try Pair.open(.q4, 59);
    defer p.close();
    const x = &p.served;
    const trunk = x.qwen4Trunk().?;
    const n: usize = @intCast(p.scfg.num_hidden_layers);
    const width: usize = @as(usize, @intCast(p.scfg.hc_count)) * p.scfg.hidden_size;
    if (n * width > 1024) return error.SkipZigTest;
    var dirs: [1024]f32 = undefined;
    unitDirs(19, n, width, &dirs);
    const v = glpVector(&.{ 0, 1, 2, 3 }, width, dirs[0 .. n * width]);
    // [0] the stock trunk's slots, [1] the same trunk's once armed.
    var slots: [2][2]Slot = undefined;
    for (&slots) |*pair| for (pair) |*sl| try sl.init(p.scfg.num_hidden_layers);
    defer for (&slots) |*pair| for (pair) |*sl| sl.deinit(x);
    var pre: [2][2]Array = undefined;
    var vout: [2][2]Array = undefined;
    var vlast: [2][2]Array = undefined;
    var vall: [2][2]Array = undefined;
    for (0..2) |k| for ([_]*[2]Array{ &pre[k], &vout[k], &vlast[k], &vall[k] }) |holder| newCaps(holder);
    defer for (0..2) |k| for ([_][2]Array{ pre[k], vout[k], vlast[k], vall[k] }) |pair| freeCaps(&pair);
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    for (0..2) |k| {
        if (k == 1) try trunk.armGlp(.{ .vector = &v, .alpha = 1 });
        var toks: [2]Array = undefined;
        var rows: [2]Array = undefined;
        for (0..2) |i| {
            toks[i] = try tokens(&g, prompts[i]);
            rows[i] = try tokens(&g, &verify_ids[i]);
        }
        const ctxs = [_]*ForwardCtx{ &slots[k][0].ctx, &slots[k][1].ctx };
        try trunk.forwardQwen4PrefillRows(&toks, &ctxs, &pre[k]);
        try trunk.forwardRowAxisVerify(&rows, &ctxs, &vout[k], &vlast[k], &vall[k], null, null);
    }
    for (0..2) |i| {
        try ops.expectBitEqual(pre[1][i], pre[0][i]);
        try ops.expectBitEqual(vout[1][i], vout[0][i]);
    }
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

fn freeMtpBatchOut(alloc: std.mem.Allocator, out: []@import("mtp.zig").Qwen4MtpOut) void {
    for (out) |o| {
        if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
        if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
        if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
    }
    alloc.free(out);
}

test "qwen4_exp served: batched MTP head (N=2/4/8/16/64, S=1) matches solo and survives rollback" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const mtp = @import("mtp.zig");
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const trunk = p.served.qwen4Trunk().?;
    const stream_dim: c_int = @intCast(trunk.config.hc_count * trunk.config.hidden_size);
    var prng = std.Random.DefaultPrng.init(0x7464);

    for ([_]usize{ 2, 4, 8, 16, 64 }) |n| {
        const solo_st = try a.alloc(mtp.Qwen4MtpState, n);
        defer a.free(solo_st);
        const bat_st = try a.alloc(mtp.Qwen4MtpState, n);
        defer a.free(bat_st);
        var built_st: usize = 0;
        defer for (0..built_st) |i| {
            solo_st[i].deinit();
            bat_st[i].deinit();
        };
        for (0..n) |i| {
            solo_st[i] = try trunk.qwen4MtpStateNew();
            errdefer solo_st[i].deinit();
            bat_st[i] = try trunk.qwen4MtpStateNew();
            built_st = i + 1;
        }

        const streams = try a.alloc(Array, n);
        defer a.free(streams);
        const toks = try a.alloc(Array, n);
        defer a.free(toks);
        const rows = try a.alloc(mtp.Qwen4MtpBatchRow, n);
        defer a.free(rows);
        const pos0 = try a.alloc(c_int, n);
        defer a.free(pos0);

        // Step 0 (.last_row) -> Step 1 (.all_rows) -> truncate back to 1 -> Step 2 (.last_row).
        const step_projects = [_]mtp.Qwen4MtpProject{ .last_row, .all_rows, .last_row };
        for (step_projects, 0..) |proj, step| {
            if (step == 2) {
                for (0..n) |i| {
                    try trunk.qwen4MtpTruncateOn(&solo_st[i], 1);
                    try trunk.qwen4MtpTruncateOn(&bat_st[i], 1);
                    try testing.expectEqual(@as(usize, 1), solo_st[i].seq_offset);
                    try testing.expectEqual(@as(usize, 1), bat_st[i].seq_offset);
                    try testing.expectEqual(@as(usize, 1), solo_st[i].cache.step);
                    try testing.expectEqual(@as(usize, 1), bat_st[i].cache.step);
                }
            }
            var g = ops.Graph.init(a, s);
            defer g.deinit();
            const fbuf = try a.alloc(f32, @intCast(stream_dim));
            defer a.free(fbuf);
            for (0..n) |i| {
                for (fbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
                streams[i] = try g.astype(try g.adopt(mlx.mlx_array_new_data(fbuf.ptr, &[_]c_int{ 1, 1, stream_dim }, 3, .float32)), .bfloat16);
                const id_val: i32 = @intCast((i * 7 + step * 19 + 3) % 120);
                toks[i] = try g.adopt(mlx.mlx_array_new_data(&id_val, &[_]c_int{1}, 1, .int32));
                if (step == 0) pos0[i] = 1 + @as(c_int, @intCast((i % 5) * 3));
                const pos_i = pos0[i] + @as(c_int, @intCast(bat_st[i].seq_offset));
                rows[i] = .{ .st = &bat_st[i], .stream = streams[i], .token_ids = toks[i], .pos_offset = pos_i };
            }

            mtp.qwen4_mtp_head_graphs = 0;
            const bout = try trunk.qwen4MtpForwardBatched(rows, proj, 2);
            defer freeMtpBatchOut(trunk.allocator, bout);
            try testing.expectEqual(@as(usize, 1), mtp.qwen4_mtp_head_graphs);

            for (0..n) |i| {
                const pos_i = pos0[i] + @as(c_int, @intCast(solo_st[i].seq_offset));
                const sout = try trunk.qwen4MtpForwardOn(&solo_st[i], streams[i], toks[i], pos_i, null, proj);
                defer {
                    if (sout.logits.ctx != null) _ = mlx.mlx_array_free(sout.logits);
                    _ = mlx.mlx_array_free(sout.stream);
                }
                try testing.expect((try maxDiff(sout.logits, bout[i].logits, s)) <= 0.125);
                try testing.expect((try maxDiff(sout.stream, bout[i].stream, s)) <= 0.125);
                try testing.expectEqual(solo_st[i].seq_offset, bat_st[i].seq_offset);
                try testing.expectEqual(solo_st[i].cache.step, bat_st[i].cache.step);
            }
        }
    }
}

test "qwen4_exp served: ragged batched MTP head (N=8/16, variable widths) matches solo" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const mtp = @import("mtp.zig");
    const p = try Pair.open(.q4, 43);
    defer p.close();
    const trunk = p.served.qwen4Trunk().?;
    const stream_dim: c_int = @intCast(trunk.config.hc_count * trunk.config.hidden_size);
    var prng = std.Random.DefaultPrng.init(0x7416);

    for ([_]usize{ 8, 16 }) |n| {
        const solo_st = try a.alloc(mtp.Qwen4MtpState, n);
        defer a.free(solo_st);
        const bat_st = try a.alloc(mtp.Qwen4MtpState, n);
        defer a.free(bat_st);
        var built_st: usize = 0;
        defer for (0..built_st) |i| {
            solo_st[i].deinit();
            bat_st[i].deinit();
        };
        for (0..n) |i| {
            solo_st[i] = try trunk.qwen4MtpStateNew();
            errdefer solo_st[i].deinit();
            bat_st[i] = try trunk.qwen4MtpStateNew();
            built_st = i + 1;
        }

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const streams = try a.alloc(Array, n);
        defer a.free(streams);
        const toks = try a.alloc(Array, n);
        defer a.free(toks);
        const rows = try a.alloc(mtp.Qwen4MtpBatchRow, n);
        defer a.free(rows);
        const pos = try a.alloc(c_int, n);
        defer a.free(pos);

        for (0..n) |i| {
            const sl: c_int = 1 + @as(c_int, @intCast(i % 3));
            const fbuf = try a.alloc(f32, @intCast(sl * stream_dim));
            defer a.free(fbuf);
            for (fbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
            streams[i] = try g.astype(try g.adopt(mlx.mlx_array_new_data(fbuf.ptr, &[_]c_int{ 1, sl, stream_dim }, 3, .float32)), .bfloat16);
            var id_buf: [3]i32 = undefined;
            for (0..@intCast(sl)) |j| id_buf[j] = @intCast((i * 11 + j * 3 + 5) % 120);
            toks[i] = try g.adopt(mlx.mlx_array_new_data(&id_buf, &[_]c_int{sl}, 1, .int32));
            pos[i] = 1 + @as(c_int, @intCast((i % 4) * 2));
            rows[i] = .{ .st = &bat_st[i], .stream = streams[i], .token_ids = toks[i], .pos_offset = pos[i] };
        }

        mtp.qwen4_mtp_head_graphs = 0;
        const bout = try trunk.qwen4MtpForwardBatched(rows, .last_row, 2);
        defer freeMtpBatchOut(trunk.allocator, bout);
        try testing.expectEqual(@as(usize, 1), mtp.qwen4_mtp_head_graphs);

        for (0..n) |i| {
            const sout = try trunk.qwen4MtpForwardOn(&solo_st[i], streams[i], toks[i], pos[i], null, .last_row);
            defer {
                if (sout.logits.ctx != null) _ = mlx.mlx_array_free(sout.logits);
                _ = mlx.mlx_array_free(sout.stream);
            }
            try testing.expect((try maxDiff(sout.logits, bout[i].logits, s)) <= 0.125);
            try testing.expect((try maxDiff(sout.stream, bout[i].stream, s)) <= 0.125);
            try testing.expectEqual(solo_st[i].seq_offset, bat_st[i].seq_offset);
            try testing.expectEqual(solo_st[i].cache.step, bat_st[i].cache.step);
        }
    }
}

test "qwen4_exp served: a quantized pack with dense BF16 attention loads and decodes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const p = try Pair.openWith(.q4, 41, .{ .dense_attn = true });
    defer p.close();
    var run: Run = .{};
    try generate(&p.served, null, &run);
    try testing.expectEqual(run.tokens.len, run.n);
    for (run.tokens) |t| try testing.expect(t < fixture.vocab);
}

test "qwen4_exp served: --lora on lm_head — a zero B keeps every logit, a real delta is scale*(x.A).B, and the verify and draft paths read it" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    defer lora.setLaunch("", null, &.{});

    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    const adapter_dir = dirbuf[0..try adir.dir.realPath(testing.io, &dirbuf)];

    // Bare logits; the pack declares the arm.
    var bare: std.ArrayList(f32) = .empty;
    defer bare.deinit(a);
    {
        const p = try Pair.open(.q4, 43);
        defer p.close();
        try testing.expect(p.scfg.plugin.?.parsed.caps.lora);
        try testing.expectEqual(@as(u32, 64), p.scfg.hidden_size);
        try testing.expectEqual(@as(u32, 128), p.scfg.vocab_size);
        try lmHeadLogits(p, &bare);
    }

    // B = 0: attaches and adds exactly nothing.
    try writeAdapter(adir.dir, adapter_dir, "lm_head", 64, 128, true);
    var zero: std.ArrayList(f32) = .empty;
    defer zero.deinit(a);
    {
        const p = try Pair.openAdapted(.q4, 43, adapter_dir);
        defer p.close();
        try lmHeadLogits(p, &zero);
    }
    try testing.expectEqualSlices(f32, bare.items, zero.items);

    // A real adapter moves the logits; an adapter naming a trunk projection refuses the load.
    try writeAdapter(adir.dir, adapter_dir, "lm_head", 64, 128, false);
    const p = try Pair.openAdapted(.q4, 43, adapter_dir);
    defer p.close();
    var real: std.ArrayList(f32) = .empty;
    defer real.deinit(a);
    try lmHeadLogits(p, &real);
    try testing.expect(!std.mem.eql(f32, bare.items, real.items));

    const trunk = intree.inner(&p.served) orelse return error.NoInnerTrunk;
    try expectHeadDelta(trunk, adapter_dir);
    try expectVerifyDelta(p, trunk);

    try writeAdapter(adir.dir, adapter_dir, "model.layers.0.mlp.gate_proj", 64, 64, false);
    if (Pair.openAdapted(.q4, 43, adapter_dir)) |_| return error.TestUnexpectedResult else |_| {}
}

/// Prompt chunk then two decode steps on `p`'s shell: every step's logits as f32, appended to `out`.
fn lmHeadLogits(p: *Pair, out: *std.ArrayList(f32)) !void {
    const a = testing.allocator;
    const x = &p.served;
    var slot: Slot = undefined;
    try slot.init(p.scfg.num_hidden_layers);
    defer slot.deinit(x);
    for ([_][]const i32{ &.{ 4, 8, 15 }, &.{88}, &.{12} }) |step| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const y = try g.astype(try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, step))), .float32);
        try mlx.check(mlx.mlx_array_eval(y));
        const n: usize = @intCast(mlx.mlx_array_size(y));
        try out.appendSlice(a, mlx.mlx_array_data_float32(y).?[0..n]);
    }
}

/// A rank-4, alpha-8 (net scale 2) PEFT adapter on `module` (the release's own key spelling,
/// `base_model.model.<module>.lora_{A,B}.weight`), A random, B zero or random.
fn writeAdapter(tmp: std.Io.Dir, dir: []const u8, module: []const u8, in: c_int, out: c_int, zero_b: bool) !void {
    const a = testing.allocator;
    const r = 4;
    var prng = std.Random.DefaultPrng.init(0x1a04);
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    for ([_][2]c_int{ .{ r, in }, .{ out, r } }, [_][]const u8{ "lora_A.weight", "lora_B.weight" }) |sh, suffix| {
        const buf = try a.alloc(f32, @intCast(sh[0] * sh[1]));
        defer a.free(buf);
        const zero = zero_b and std.mem.eql(u8, suffix, "lora_B.weight");
        for (buf) |*v| v.* = if (zero) 0 else prng.random().floatNorm(f32) * 0.15;
        const arr = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
        defer _ = mlx.mlx_array_free(arr);
        const key = try std.fmt.allocPrintSentinel(a, "base_model.model.{s}.{s}", .{ module, suffix }, 0);
        defer a.free(key);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, key.ptr, arr));
    }
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const file = try std.fmt.allocPrintSentinel(a, "{s}/adapter_model.safetensors", .{dir}, 0);
    defer a.free(file);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, map, meta));
    const leaf = if (std.mem.lastIndexOfScalar(u8, module, '.')) |i| module[i + 1 ..] else module;
    const cfg = try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"{s}\"]}}", .{leaf});
    defer a.free(cfg);
    try tmp.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = cfg });
}

/// The attached ref adds exactly `scale*(x.A).B` on the direct head and on the draft's row-projection
/// path, the delta read back from the adapter file itself.
fn expectHeadDelta(trunk: anytype, adapter_dir: []const u8) !void {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var xbuf: [3 * 64]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x33);
    for (&xbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(&xbuf, &[_]c_int{ 1, 3, 64 }, 3, .float32)), .bfloat16);

    const adapted = try trunk.lmHeadProject(x);
    defer _ = mlx.mlx_array_free(adapted);
    const saved = trunk.lm_head_lora;
    trunk.lm_head_lora = lora.no_ref;
    const bare = try trunk.lmHeadProject(x);
    defer _ = mlx.mlx_array_free(bare);
    trunk.lm_head_lora = saved;

    // The draft's single-row path ([1,1,64] → the quant row kernel) takes the same delta.
    const xrow = try g.sliceAxis(x, 1, 0, 1);
    const row_adapted = try trunk.mtpProjectionRows(xrow, trunk.lm_head_w, trunk.lm_head_s, trunk.lm_head_b, true);
    defer _ = mlx.mlx_array_free(row_adapted);
    trunk.lm_head_lora = lora.no_ref;
    const row_bare = try trunk.mtpProjectionRows(xrow, trunk.lm_head_w, trunk.lm_head_s, trunk.lm_head_b, true);
    defer _ = mlx.mlx_array_free(row_bare);
    trunk.lm_head_lora = saved;

    const file = try std.fmt.allocPrintSentinel(a, "{s}/adapter_model.safetensors", .{adapter_dir}, 0);
    defer a.free(file);
    var tensors = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensors);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const ls = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(ls);
    try mlx.check(mlx.mlx_load_safetensors(&tensors, &meta, file.ptr, ls));
    var ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ab);
    try mlx.check(mlx.mlx_map_string_to_array_get(&ab, tensors, "base_model.model.lm_head.lora_A.weight"));
    var bb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bb);
    try mlx.check(mlx.mlx_map_string_to_array_get(&bb, tensors, "base_model.model.lm_head.lora_B.weight"));

    // want = 2.0 * (x.A^T).B^T over the bf16 x, in f32.
    const x32 = try g.astype(x, .float32);
    const a32 = try g.astype(try g.adopt(try copyArr(ab)), .float32);
    const b32 = try g.astype(try g.adopt(try copyArr(bb)), .float32);
    const xa = try g.matmul(x32, try g.transpose(a32, &.{ 1, 0 }));
    const want = try g.mulScalar(try g.matmul(xa, try g.transpose(b32, &.{ 1, 0 })), 2.0);
    const want_row = try g.sliceAxis(want, 1, 0, 1);
    try expectDelta(try g.sub(try g.adopt(try copyArr(adapted)), try g.adopt(try copyArr(bare))), want);
    try expectDelta(try g.sub(try g.adopt(try copyArr(row_adapted)), try g.adopt(try copyArr(row_bare))), want_row);
}

fn copyArr(v: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, v));
    return out;
}

/// `got` ≈ `want` within the bf16 rounding of the base output and of the sum.
fn expectDelta(got: mlx.mlx_array, want: mlx.mlx_array) !void {
    const s = mlx.gpuStream();
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_astype(&d, got, .float32, s));
    try mlx.check(mlx.mlx_array_eval(d));
    try mlx.check(mlx.mlx_array_eval(want));
    const n: usize = @intCast(mlx.mlx_array_size(want));
    const gv = mlx.mlx_array_data_float32(d).?[0..n];
    const wv = mlx.mlx_array_data_float32(want).?[0..n];
    var peak: f32 = 0;
    for (wv) |w| peak = @max(peak, @abs(w));
    try testing.expect(peak > 0.05);
    for (gv, wv) |gv_, wv_| try testing.expectApproxEqAbs(wv_, gv_, 0.02 + 0.05 * @abs(wv_));
}

/// The verify path (forwardRowAxisVerify) reads the same delta: the fixture's small head always
/// takes the per-row lmHeadProject fallback — the joined kernel needs the real 248320-vocab shape —
/// but the adjusted logits still differ from a ref-cleared verify on an identical ctx.
fn expectVerifyDelta(p: *Pair, trunk: anytype) !void {
    const a = testing.allocator;
    const x = &p.served;
    var slots: [2]Slot = undefined;
    for (&slots) |*slot| try slot.init(p.scfg.num_hidden_layers);
    defer for (&slots) |*slot| {
        slot.deinit(x);
    };
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const prompt = try tokens(&g, &.{ 4, 8, 15, 16 });
    const rows = try tokens(&g, &.{ 77, 3 });
    var ctxs: [2]*ForwardCtx = .{ &slots[0].ctx, &slots[1].ctx };
    var pre: [2]Array = undefined;
    try trunk.forwardQwen4PrefillRows(&.{ prompt, prompt }, &ctxs, &pre);
    defer for (pre) |v| {
        _ = mlx.mlx_array_free(v);
    };
    slots[0].off = 4;
    slots[1].off = 4;

    var vout: [1]Array = undefined;
    var vlast: [1]Array = undefined;
    var vall: [1]Array = undefined;
    try trunk.forwardRowAxisVerify(&.{rows}, ctxs[0..1], &vout, &vlast, &vall, null, null);
    defer {
        for (vout) |v| _ = mlx.mlx_array_free(v);
        for (vlast) |v| _ = mlx.mlx_array_free(v);
        for (vall) |v| _ = mlx.mlx_array_free(v);
    }

    const saved = trunk.lm_head_lora;
    trunk.lm_head_lora = lora.no_ref;
    var vout2: [1]Array = undefined;
    var vlast2: [1]Array = undefined;
    var vall2: [1]Array = undefined;
    try trunk.forwardRowAxisVerify(&.{rows}, ctxs[1..2], &vout2, &vlast2, &vall2, null, null);
    trunk.lm_head_lora = saved;
    defer {
        for (vout2) |v| _ = mlx.mlx_array_free(v);
        for (vlast2) |v| _ = mlx.mlx_array_free(v);
        for (vall2) |v| _ = mlx.mlx_array_free(v);
    }

    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    try testing.expect((try maxDiff(vout[0], vout2[0], mlx.gpuStream())) > 0.001);
}

test "qwen4_exp served: stream_experts matches resident across greedy, MTP, grouped prefill, batched decode and verify with evictions" {
    // Bar: 3 of 4 slot rows/layer forces evictions yet matches resident bit-for-bit across all forward arms.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const res = try Pair.openStreamed(.q4, 43, .{ .sign_head = true }, null);
    defer res.close();
    const live = try Pair.openStreamed(.q4, 43, .{ .sign_head = true }, .{ .rows = 3 });
    defer live.close();

    var r_greedy: Run = .{};
    defer r_greedy.accepted.deinit(a);
    var l_greedy: Run = .{};
    defer l_greedy.accepted.deinit(a);
    try generate(&res.served, null, &r_greedy);
    try generate(&live.served, null, &l_greedy);
    try testing.expectEqualSlices(u32, r_greedy.tokens[0..r_greedy.n], l_greedy.tokens[0..l_greedy.n]);

    var r_mtp: Run = .{};
    defer r_mtp.accepted.deinit(a);
    var l_mtp: Run = .{};
    defer l_mtp.accepted.deinit(a);
    try generate(&res.served, .{ .qwen4 = res.served.qwen4Trunk().? }, &r_mtp);
    try generate(&live.served, .{ .qwen4 = live.served.qwen4Trunk().? }, &l_mtp);
    try testing.expectEqualSlices(u32, r_mtp.tokens[0..r_mtp.n], l_mtp.tokens[0..l_mtp.n]);
    try testing.expectEqualSlices(u32, r_mtp.accepted.items, l_mtp.accepted.items);

    var r_slots: [2]Slot = undefined;
    var l_slots: [2]Slot = undefined;
    for (0..2) |i| {
        try r_slots[i].init(res.scfg.num_hidden_layers);
        try l_slots[i].init(live.scfg.num_hidden_layers);
    }
    defer for (0..2) |i| {
        r_slots[i].deinit(&res.served);
        l_slots[i].deinit(&live.served);
    };
    const r_ctxs = [_]*ForwardCtx{ &r_slots[0].ctx, &r_slots[1].ctx };
    const l_ctxs = [_]*ForwardCtx{ &l_slots[0].ctx, &l_slots[1].ctx };
    {
        // Grouped cold prefill (`forwardQwen4PrefillRows`) across ragged prompt widths.
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const rows_in = [2]Array{
            try tokens(&g, &.{ 4, 8, 15, 16, 23, 42, 9, 10, 11, 12 }),
            try tokens(&g, &.{ 42, 101, 7, 1, 2 }),
        };
        var r_pre: [2]Array = undefined;
        try res.served.qwen4Trunk().?.forwardQwen4PrefillRows(&rows_in, &r_ctxs, &r_pre);
        defer for (r_pre) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        var l_pre: [2]Array = undefined;
        try live.served.qwen4Trunk().?.forwardQwen4PrefillRows(&rows_in, &l_ctxs, &l_pre);
        defer for (l_pre) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        for (r_pre, l_pre) |rp, lp| try ops.expectBitEqual(lp, rp);
    }
    for ([_][2]u32{ .{ 77, 3 }, .{ 100, 64 }, .{ 11, 12 } }) |next| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        var r_hid: ?[]Array = null;
        var l_hid: ?[]Array = null;
        const r_offs = [_]u32{ @intCast(r_slots[0].off), @intCast(r_slots[1].off) };
        const l_offs = [_]u32{ @intCast(l_slots[0].off), @intCast(l_slots[1].off) };
        const r_rows = try res.served.forwardMoeBatchedDecode(&next, &r_ctxs, &r_offs, &r_hid);
        defer {
            a.free(r_rows);
            a.free(r_hid.?);
        }
        const l_rows = try live.served.forwardMoeBatchedDecode(&next, &l_ctxs, &l_offs, &l_hid);
        defer {
            a.free(l_rows);
            a.free(l_hid.?);
        }
        for (r_rows, l_rows) |rr, lr| {
            _ = try g.adopt(rr);
            _ = try g.adopt(lr);
            try ops.expectBitEqual(lr, rr);
        }
        for (r_hid.?, l_hid.?) |rh, lh| {
            _ = try g.adopt(rh);
            _ = try g.adopt(lh);
            try ops.expectBitEqual(lh, rh);
        }
        for (0..2) |i| {
            r_slots[i].off += 1;
            l_slots[i].off += 1;
        }
    }
    // Equal-width merged verify (2x2), unequal-width grouped verify (2+3), and wide serial verify fallback (4+5).
    for ([_][2][]const i32{
        .{ &.{ 5, 6 }, &.{ 7, 8 } },
        .{ &.{ 9, 10 }, &.{ 11, 12, 13 } },
        .{ &.{ 14, 15, 16, 17 }, &.{ 18, 19, 20, 21, 22 } },
    }) |pair| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const r_rows = [2]Array{ try tokens(&g, pair[0]), try tokens(&g, pair[1]) };
        var r_out_l: [2]Array = undefined;
        var r_out_last: [2]Array = undefined;
        var r_out_all: [2]Array = undefined;
        try res.served.qwen4Trunk().?.forwardRowAxisVerify(&r_rows, &r_ctxs, &r_out_l, &r_out_last, &r_out_all, null, null);
        defer for (0..2) |i| {
            _ = mlx.mlx_array_free(r_out_l[i]);
            _ = mlx.mlx_array_free(r_out_last[i]);
            _ = mlx.mlx_array_free(r_out_all[i]);
        };
        var l_out_l: [2]Array = undefined;
        var l_out_last: [2]Array = undefined;
        var l_out_all: [2]Array = undefined;
        try live.served.qwen4Trunk().?.forwardRowAxisVerify(&r_rows, &l_ctxs, &l_out_l, &l_out_last, &l_out_all, null, null);
        defer for (0..2) |i| {
            _ = mlx.mlx_array_free(l_out_l[i]);
            _ = mlx.mlx_array_free(l_out_last[i]);
            _ = mlx.mlx_array_free(l_out_all[i]);
        };
        for (0..2) |i| {
            try ops.expectBitEqual(l_out_l[i], r_out_l[i]);
            try ops.expectBitEqual(l_out_last[i], r_out_last[i]);
            try ops.expectBitEqual(l_out_all[i], r_out_all[i]);
        }
    }

    const m: *qwen4.Model = @ptrCast(@alignCast(live.served.plugin.?.model));
    const st = m.experts.?.src.stats();
    try testing.expect(st.expert_cache_evictions > 0 and st.expert_cache_hits > 0);
}

test "qwen4_exp served: forwardQwen4LayerMajor matches chunked forwardQwen4With across logits, hidden and SSM state" {
    // Bar: multi-chunk layer-major prefill reproduces chunked forwardQwen4With logits, hidden_all, and SSM/PLE/QSA state.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    // Only one streamed expert reader may be open at a time: run `ref` first, close it, then run `lm`.
    const prompt = [_]i32{ 4, 8, 15, 16, 23, 42, 9, 10, 11, 12, 7, 1, 2, 3, 5, 6 };
    const spans = [_]u64{ 4, 8, 12, 15, 16 };
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();

    var ref_logits: Array = .{ .ctx = null };
    defer if (ref_logits.ctx != null) {
        _ = mlx.mlx_array_free(ref_logits);
    };
    var ref_h_all: Array = .{ .ctx = null };
    defer if (ref_h_all.ctx != null) {
        _ = mlx.mlx_array_free(ref_h_all);
    };
    var ref_off: usize = 0;
    const n_layers: usize = 4;
    var ref_inited: [n_layers]bool = undefined;
    var ref_ple_valid: [n_layers]bool = undefined;
    var ref_ple_prev: [n_layers]@FieldType(SSMCacheEntry, "ple_prev") = undefined;
    var ref_conv: [n_layers]Array = @splat(.{ .ctx = null });
    var ref_ssm: [n_layers]Array = @splat(.{ .ctx = null });
    var ref_aux: [n_layers]Array = @splat(.{ .ctx = null });
    defer for (0..n_layers) |i| {
        if (ref_conv[i].ctx != null) _ = mlx.mlx_array_free(ref_conv[i]);
        if (ref_ssm[i].ctx != null) _ = mlx.mlx_array_free(ref_ssm[i]);
        if (ref_aux[i].ctx != null) _ = mlx.mlx_array_free(ref_aux[i]);
    };

    {
        const ref = try Pair.openStreamed(.q4, 43, .{ .sign_head = true }, .{ .rows = 3 });
        defer ref.close();
        try testing.expectEqual(n_layers, ref.scfg.num_hidden_layers);
        var ref_slot: Slot = undefined;
        try ref_slot.init(ref.scfg.num_hidden_layers);
        defer ref_slot.deinit(&ref.served);

        var ref_hidden_parts: [spans.len]Array = undefined;
        var pos: usize = 0;
        for (spans, 0..) |end_u64, ci| {
            const end: usize = @intCast(end_u64);
            const chunk = try tokens(&g, prompt[pos..end]);
            var h_all = mlx.mlx_array_new();
            ref_slot.ctx.capture_hidden_all = &h_all;
            defer ref_slot.ctx.capture_hidden_all = null;
            const out_l = try ref.served.qwen4Trunk().?.forwardQwen4With(&ref_slot.ctx, chunk);
            if (ref.served.qwen4Trunk().?.hasStreamedExperts()) try ref.served.qwen4Trunk().?.evalAndSettleStreamed(&.{ out_l, h_all });
            ref_hidden_parts[ci] = h_all;
            if (ci + 1 == spans.len) {
                ref_logits = out_l;
            } else {
                _ = mlx.mlx_array_free(out_l);
            }
            pos = end;
        }
        defer for (ref_hidden_parts) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const ref_h_vec = mlx.mlx_vector_array_new_data(&ref_hidden_parts, ref_hidden_parts.len);
        defer _ = mlx.mlx_vector_array_free(ref_h_vec);
        var joined = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&joined, ref_h_vec, 1, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(joined));
        ref_h_all = joined;
        ref_off = ref_slot.off;
        for (ref_slot.ssm, 0..) |re, i| {
            ref_inited[i] = re.initialized;
            ref_ple_valid[i] = re.ple_prev_valid;
            ref_ple_prev[i] = re.ple_prev;
            if (re.conv_state.ctx != null) {
                var c = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&c, re.conv_state));
                try mlx.check(mlx.mlx_array_eval(c));
                ref_conv[i] = c;
            }
            if (re.ssm_state.ctx != null) {
                var c = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&c, re.ssm_state));
                try mlx.check(mlx.mlx_array_eval(c));
                ref_ssm[i] = c;
            }
            if (re.aux_state.ctx != null) {
                var c = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&c, re.aux_state));
                try mlx.check(mlx.mlx_array_eval(c));
                ref_aux[i] = c;
            }
        }
    }

    const lm = try Pair.openStreamed(.q4, 43, .{ .sign_head = true }, .{ .rows = 3 });
    defer lm.close();
    var lm_slot: Slot = undefined;
    try lm_slot.init(lm.scfg.num_hidden_layers);
    defer lm_slot.deinit(&lm.served);

    const full_ids = try tokens(&g, &prompt);
    var lm_h_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_h_all);
    lm_slot.ctx.capture_hidden_all = &lm_h_all;
    defer lm_slot.ctx.capture_hidden_all = null;
    const lm_logits = try lm.served.qwen4Trunk().?.forwardQwen4LayerMajor(&lm_slot.ctx, full_ids, &spans, null, &.{}, null);
    defer _ = mlx.mlx_array_free(lm_logits);
    if (lm.served.qwen4Trunk().?.hasStreamedExperts()) try lm.served.qwen4Trunk().?.evalAndSettleStreamed(&.{ lm_logits, lm_h_all });

    try testing.expectEqual(ref_off, lm_slot.off);
    // Layer-major runs MoE once across all tokens (wider matmul/group reduction than per-chunk), so allow bf16
    // rounding (hidden states reach 0.055 apart on NAX) with exact position and PLE history.
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const logits_d = try maxDiff(lm_logits, ref_logits, mlx.gpuStream());
    const h_all_d = try maxDiff(lm_h_all, ref_h_all, mlx.gpuStream());
    try testing.expect(logits_d <= 0.005);
    try testing.expect(h_all_d <= 0.1);
    for (lm_slot.ssm, 0..) |le, i| {
        try testing.expectEqual(ref_inited[i], le.initialized);
        try testing.expectEqual(ref_ple_valid[i], le.ple_prev_valid);
        try testing.expectEqualSlices(u32, &ref_ple_prev[i], &le.ple_prev);
        if (ref_conv[i].ctx != null) try testing.expect((try maxDiff(le.conv_state, ref_conv[i], mlx.gpuStream())) <= 0.02);
        if (ref_ssm[i].ctx != null) try testing.expect((try maxDiff(le.ssm_state, ref_ssm[i], mlx.gpuStream())) <= 0.02);
        if (ref_aux[i].ctx != null) try testing.expect((try maxDiff(le.aux_state, ref_aux[i], mlx.gpuStream())) <= 0.02);
    }

    // Cooperative cancel between layers returns error.Cancelled cleanly without advancing the offset.
    var cancel: std.atomic.Value(bool) = .init(true);
    const saved_off = lm_slot.off;
    lm_slot.ctx.cancel_flag = &cancel;
    defer lm_slot.ctx.cancel_flag = null;
    try testing.expectError(error.Cancelled, lm.served.qwen4Trunk().?.forwardQwen4LayerMajor(&lm_slot.ctx, full_ids, &spans, null, &.{}, null));
    try testing.expectEqual(saved_off, lm_slot.off);
}

test "qwen4_exp served: a wide layer-major prefill reads experts ahead of each streamed layer" {
    // Bar: a 4096-token super-chunk queues every layer's low expert ids once, before that layer's fetch; 4095 queues none.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const Spy = struct {
        var calls: usize = 0;
        var wrong: usize = 0;
        fn prefetch(_: *anyopaque, layer: u32, ids: []const u16) routed.Ret(void) {
            if (layer != calls or !std.mem.eql(u16, ids, &.{ 0, 1, 2, 3 })) wrong += 1;
            calls += 1;
            return .of({});
        }
    };
    const lm = try Pair.openStreamed(.q4, 43, .{ .sign_head = true }, .{ .rows = 3 });
    defer lm.close();
    const x = lm.served.qwen4Trunk().?;
    // The tiny bank is too narrow for the source's own prefetch, so the spy stands where it would.
    for (x.streamed_moes) |*m| m.*.?.streamed.?.routed.prefetch_fn = Spy.prefetch;

    var prompt: [4096]i32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(2 + i % 100);
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    for ([_]u64{ 4095, 4096 }, [_]usize{ 0, 4 }) |len, want| {
        var slot: Slot = undefined;
        try slot.init(lm.scfg.num_hidden_layers);
        defer slot.deinit(&lm.served);
        const ids = try tokens(&g, prompt[0..@intCast(len)]);
        const logits = try x.forwardQwen4LayerMajor(&slot.ctx, ids, &.{ 2048, len }, null, &.{}, null);
        defer _ = mlx.mlx_array_free(logits);
        try x.evalAndSettleStreamed(&.{logits});
        try testing.expectEqual(want, Spy.calls);
    }
    try testing.expectEqual(@as(usize, 0), Spy.wrong);
}

test "qwen4_exp served: load refuses stream_experts on a tensor split" {
    // Bar: tp_size > 1 or distOps() with stream_experts returns an unsupported verdict naming stream_experts.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const files = try fixture.filesWith(arena.allocator(), 43, .q4, .{});
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const mem: sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(qwen4.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &parsed).isOk());
    defer qwen4.table.free_parsed(&parsed);

    const DummyDist = struct {
        fn allSum(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn allGather(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
            return .ok;
        }
    };
    const dist_ops: abi.DistOps = .{ .rank = 0, .world_size = 2, .all_sum = DummyDist.allSum, .all_gather = DummyDist.allGather };
    const cases = [_]abi.LoadCtx{
        .{
            .model_dir = .of(dir),
            .dir = &pd,
            .parsed = &parsed,
            .settings_json = .of("{\"stream_experts\":3}"),
            .stream = .{ .ctx = mlx.gpuStream().ctx },
            .tp_rank = 0,
            .tp_size = 2,
        },
        .{
            .model_dir = .of(dir),
            .dir = &pd,
            .parsed = &parsed,
            .settings_json = .of("{\"stream_experts\":3}"),
            .stream = .{ .ctx = mlx.gpuStream().ctx },
            .dist = &dist_ops,
        },
    };
    for (cases) |ctx| {
        var why: abi.Verdict = .{};
        if (qwen4.table.load(&ctx, &why)) |mp| {
            qwen4.table.unload(mp);
            return error.TestUnexpectedResult;
        }
        try testing.expectEqual(abi.Verdict.Code.unsupported, why.code);
        try testing.expect(std.mem.indexOf(u8, why.why.slice(), "stream_experts") != null);
    }
}

// Exercise the two nested partial-prefix restores that a three-turn short-prompt sequence
// produces. A and B diverge after two tokens; B and C after six. The QSA bank crosses
// its first pooled block (ratio four) in the warm 2 -> 6 transition.
test "Qwen4 chained short warm checkpoints preserve cached prefix state" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const transformer = @import("../../engines/mlx/transformer.zig");
    const cp_mod = @import("../../engines/mlx/cache/prefix_cache.zig");
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const p = try Pair.open(.q4, 1682);
    defer p.close();
    const trunk = p.served.qwen4Trunk().?;
    const n_layers = trunk.config.num_hidden_layers;

    const A = [_]u32{ 5, 11, 55, 23, 29, 31, 7, 15, 19, 27, 33, 37 };
    const B = [_]u32{ 5, 11, 17, 23, 29, 31, 6, 15, 19, 27, 33, 37 };
    const C = [_]u32{ 5, 11, 17, 23, 29, 31, 42, 15, 19, 27, 33, 37 };
    const H = struct {
        fn forward(t: *@import("trunk.zig").Trunk, slot: *Slot, ids: []const u32) !Array {
            slot.ctx.prefill = true;
            const inp = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
            defer _ = mlx.mlx_array_free(inp);
            const out = try t.forwardQwen4With(&slot.ctx, inp);
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            slot.kv.step = slot.off;
            return out;
        }
        fn commit(hc: *cp_mod.HotPrefixCache, t: *@import("trunk.zig").Trunk, slot: *Slot, ids: []const u32, cut: usize) !void {
            const cps = try a.alloc(transformer.SSMCheckpoint, 2);
            cps[0] = transformer.captureSsmCheckpoint(a, slot.ssm, cut, mlx.gpuStream()) catch |e| {
                a.free(cps);
                return e;
            };
            var owned = true;
            var count: usize = 1;
            defer if (owned) {
                for (cps[0..count]) |*cp| cp.deinit(a);
                a.free(cps);
            };
            const tail = try forward(t, slot, ids[cut..]);
            defer _ = mlx.mlx_array_free(tail);
            // Match commit.zig: the decode-end checkpoint owns the pooled bank.
            cps[1] = try transformer.captureSsmCheckpoint(a, slot.ssm, ids.len, mlx.gpuStream());
            count = 2;
            try transformer.handoffQsaHistoryToLatest(cps, slot.ssm, mlx.gpuStream());
            owned = false;
            const status = try hc.commitWithState(&slot.kv, ids, false, &.{}, cps, null, null);
            std.debug.print("[short checkpoint] committed {any}; entries {d}\n", .{ status, hc.entries.items.len });
            try testing.expectEqual(cp_mod.CommitStatus{ .ok = ids.len }, status);
        }
        fn compare(label: []const u8, x: *const Slot, y: *const Slot) !void {
            try testing.expectEqual(x.off, y.off);
            for (x.ssm, y.ssm, 0..) |*l, *r, i| {
                try testing.expectEqual(l.initialized, r.initialized);
                try testing.expectEqual(l.ple_prev_valid, r.ple_prev_valid);
                try testing.expectEqualSlices(u32, &l.ple_prev, &r.ple_prev);
                try testing.expectEqual(l.qsa_hist_rows, r.qsa_hist_rows);
                // The checkpoint keeps only the raw rows needed by the next pooled block.
                try testing.expectEqual(l.qsa_pooled_blocks, r.qsa_pooled_blocks);
                for ([_]Array{ l.conv_state, l.ssm_state, l.qsa_pooled }, [_]Array{ r.conv_state, r.ssm_state, r.qsa_pooled }, 0..) |u, v, j| {
                    try testing.expectEqual(u.ctx == null, v.ctx == null);
                    if (u.ctx == null) continue;
                    try testing.expectEqualSlices(c_int, mlx.getShape(u), mlx.getShape(v));
                    if (mlx.mlx_array_size(u) == 0) continue;
                    const diff = try maxDiff(u, v, mlx.gpuStream());
                    std.debug.print("[short checkpoint] {s} layer={d} field={d} maxdiff={d}\n", .{ label, i, j, diff });
                    try testing.expect(diff < 0.125);
                }
            }
        }
    };

    var hc = cp_mod.HotPrefixCache.initWithMem(a, 4, 0);
    defer hc.deinit();
    hc.hybrid = true;
    hc.qsa_history_required = true;
    var primer: Slot = undefined;
    try primer.init(n_layers);
    defer primer.deinit(&p.served);
    const a_cp = try H.forward(trunk, &primer, A[0..2]);
    _ = mlx.mlx_array_free(a_cp);
    try H.commit(&hc, trunk, &primer, &A, 2);

    var cold: Slot = undefined;
    try cold.init(n_layers);
    defer cold.deinit(&p.served);
    const cold_cp = try H.forward(trunk, &cold, B[0..6]);
    _ = mlx.mlx_array_free(cold_cp);

    var warm: Slot = undefined;
    try warm.init(n_layers);
    defer warm.deinit(&p.served);
    std.debug.print("[short checkpoint] A slot offset {d}, KV step {d}\n", .{ primer.off, primer.kv.step });
    for (primer.ssm, 0..) |e, i| std.debug.print("[short checkpoint] A layer {d} qsa ratio {d} rows {d} pooled {d}\n", .{ i, e.qsa_ratio, e.qsa_hist_rows, e.qsa_pooled_blocks });
    const b_hit = try hc.lookupAndRestore(&warm.kv, &warm.off, warm.ssm, s, &B, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 2), b_hit.matched);
    const warm_cp = try H.forward(trunk, &warm, B[2..6]);
    _ = mlx.mlx_array_free(warm_cp);
    try H.compare("cold six vs restore two + four", &cold, &warm);
    try H.commit(&hc, trunk, &warm, &B, 6);

    var final: Slot = undefined;
    try final.init(n_layers);
    defer final.deinit(&p.served);
    const c_hit = try hc.lookupAndRestore(&final.kv, &final.off, final.ssm, s, &C, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 6), c_hit.matched);
    try H.compare("cold six vs restored six", &cold, &final);
    const cold_tail = try H.forward(trunk, &cold, C[6..]);
    defer _ = mlx.mlx_array_free(cold_tail);
    const warm_tail = try H.forward(trunk, &final, C[6..]);
    defer _ = mlx.mlx_array_free(warm_tail);
    try testing.expect((try maxDiff(cold_tail, warm_tail, s)) < 0.125);
}

// Mirror short production prompt geometry and exercise the actual Generator's prefill,
// checkpoint capture, MTP decode/rollback and commit. Compare B-cold→C against A→B-warm→C.
test "Qwen4 Generator chained warm short prompts match cold-primed output" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const transformer = @import("../../engines/mlx/transformer.zig");
    const cp_mod = @import("../../engines/mlx/cache/prefix_cache.zig");
    const p = try Pair.open(.q4, 1682);
    defer p.close();
    const H = struct {
        fn prompt(comptime n: usize, comptime seed: u32) [n]u32 {
            var out: [n]u32 = undefined;
            for (&out, 0..) |*v, i| v.* = @intCast(1 + (seed + 3 * i) % 100);
            return out;
        }
        fn run(pair: *Pair, hc: *cp_mod.HotPrefixCache, ids: []const u32, expected_hit: usize, prime: bool, expected_cp: usize) ![6]u32 {
            var slot: Slot = undefined;
            try slot.init(pair.scfg.num_hidden_layers);
            defer slot.deinit(&pair.served);
            const hit = try hc.lookupAndRestore(&slot.kv, &slot.off, slot.ssm, mlx.gpuStream(), ids, false, &.{}, null, null);
            try testing.expectEqual(expected_hit, hit.matched);
            const clock = test_clock.Frozen.init(testing.io);
            var tokenizer: Tokenizer = undefined; // no text conversion or recall in these synthetic requests
            const head: ?MtpHeadRef = if (prime) .{ .qwen4 = pair.served.qwen4Trunk().? } else null;
            var gen = try Generator.initWithOptions(clock.io(), a, &pair.served, &tokenizer, ids[hit.matched..], 6, .{ .temperature = 0.0 }, &.{}, .{
                .ctx = slot.ctx,
                .lookup_prompt = ids,
                .ssm_checkpoint_stride = 256,
                .ssm_checkpoint_pos_offset = hit.matched,
                .mtp_enabled = prime,
                .mtp = head,
                .model_has_mtp = true,
                .skip_lazy_preforward = true,
            });
            defer gen.deinit(a);
            var out: [6]u32 = @splat(std.math.maxInt(u32));
            var n: usize = 0;
            if (prime) {
                while (try gen.nextMtp(a)) |res| {
                    defer a.free(res.tokens);
                    try testing.expect(n + res.tokens.len <= out.len);
                    @memcpy(out[n..][0..res.tokens.len], res.tokens);
                    n += res.tokens.len;
                }
                try testing.expect(n > 0);
                var cps = gen.takeSsmCheckpoints();
                var owned = true;
                defer if (owned) {
                    for (cps) |*cp| cp.deinit(a);
                    a.free(cps);
                };
                try testing.expect(cps.len > 0);
                try testing.expectEqual(expected_cp, cps[0].pos);
                const forwarded = gen.generated_ids.items[0 .. gen.generated_ids.items.len - gen.unforwarded_tail];
                const total_len = ids.len + forwarded.len;
                if (slot.off > total_len) _ = gen.rollbackSsmTo(total_len);
                try testing.expectEqual(total_len, slot.off);
                try testing.expect(total_len > expected_cp);
                const tailcp = try transformer.captureSsmCheckpoint(a, slot.ssm, total_len, mlx.gpuStream());
                var tailcp_owned = true;
                defer if (tailcp_owned) {
                    var tmp = tailcp;
                    tmp.deinit(a);
                };
                cps = try a.realloc(cps, cps.len + 1);
                cps[cps.len - 1] = tailcp;
                tailcp_owned = false;
                try transformer.handoffQsaHistoryToLatest(cps, slot.ssm, mlx.gpuStream());
                const full = try std.mem.concat(a, u32, &.{ ids, forwarded });
                defer a.free(full);
                slot.kv.step = slot.off;
                owned = false;
                const commit_status = try hc.commitWithMediaStateRestored(&slot.kv, full, false, &.{}, 0, cps, null, null, ids.len, null, .{ .entry_id = hit.entry_id, .matched = hit.matched });
                try testing.expectEqual(cp_mod.CommitStatus{ .ok = full.len }, commit_status);
            } else {
                while (n < out.len) : (n += 1) out[n] = (try gen.next(a)) orelse break;
                try testing.expect(n > 0);
            }
            return out;
        }
        fn compareRestored(pair: *Pair, warm: *cp_mod.HotPrefixCache, cold: *cp_mod.HotPrefixCache, ids: []const u32) !void {
            const stream = mlx.gpuStream();
            var slots: [2]Slot = undefined;
            try slots[0].init(pair.scfg.num_hidden_layers);
            defer slots[0].deinit(&pair.served);
            try slots[1].init(pair.scfg.num_hidden_layers);
            defer slots[1].deinit(&pair.served);
            for ([_]*cp_mod.HotPrefixCache{ warm, cold }, &slots) |hc, *slot| {
                const hit = try hc.lookupAndRestore(&slot.kv, &slot.off, slot.ssm, stream, ids, false, &.{}, null, null);
                try testing.expectEqual(@as(usize, 6), hit.matched);
            }
            for (slots[0].ssm, slots[1].ssm) |*l, *r| {
                try testing.expectEqual(l.initialized, r.initialized);
                try testing.expectEqual(l.ple_prev_valid, r.ple_prev_valid);
                try testing.expectEqualSlices(u32, &l.ple_prev, &r.ple_prev);
                try testing.expectEqual(l.qsa_hist_rows, r.qsa_hist_rows);
                try testing.expectEqual(l.qsa_pooled_blocks, r.qsa_pooled_blocks);
                for ([_]Array{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }, [_]Array{ r.conv_state, r.ssm_state, r.aux_state, r.qsa_pooled }) |u, v| {
                    try testing.expectEqual(u.ctx == null, v.ctx == null);
                    if (u.ctx != null and mlx.mlx_array_size(u) > 0) try ops.expectBitEqual(u, v);
                }
            }
            for (slots[0].kv.entries, slots[1].kv.entries, 0..) |l, r, j| {
                try testing.expectEqual(l.initialized, r.initialized);
                if (!l.initialized) continue;
                var lv = try slots[0].kv.denseView(@intCast(j), stream);
                defer lv.deinit();
                var rv = try slots[1].kv.denseView(@intCast(j), stream);
                defer rv.deinit();
                try ops.expectBitEqual(lv.k, rv.k);
                try ops.expectBitEqual(lv.v, rv.v);
            }
            const tail_input = mlx.mlx_array_new_data(ids[6..].ptr, &[_]c_int{ 1, @intCast(ids.len - 6) }, 2, .int32);
            defer _ = mlx.mlx_array_free(tail_input);
            const trunk = pair.served.qwen4Trunk().?;
            slots[0].ctx.prefill = true;
            slots[1].ctx.prefill = true;
            const l = try trunk.forwardQwen4With(&slots[0].ctx, tail_input);
            defer _ = mlx.mlx_array_free(l);
            const r = try trunk.forwardQwen4With(&slots[1].ctx, tail_input);
            defer _ = mlx.mlx_array_free(r);
            try ops.expectBitEqual(l, r);
        }
    };
    var A = H.prompt(33, 10);
    var B = H.prompt(37, 20);
    var C = H.prompt(35, 30);
    @memcpy(A[0..2], &[_]u32{ 5, 11 });
    @memcpy(B[0..6], &[_]u32{ 5, 11, 17, 23, 29, 31 });
    @memcpy(C[0..6], B[0..6]);
    var warm = cp_mod.HotPrefixCache.initWithMem(a, 4, 0);
    defer warm.deinit();
    warm.hybrid = true;
    warm.qsa_history_required = true;
    warm.require_short_checkpoint_provenance = true;
    _ = try H.run(p, &warm, &A, 0, true, 2);
    // A grouped warm tail must not re-plan a checkpoint when its other rows skip arrival.
    const Group = @import("../../engines/mlx/batched/prefill_rows.zig").Group;
    const EmptyRest = struct {
        fn run(_: *anyopaque) void {}
    };
    // Inspect the real plugin ABI too: a tiny pack may decline the layer-major path.
    const Observe = struct {
        var original: @FieldType(abi.ModelTable, "forward") = undefined;
        var rows: usize = 0;
        var spans: usize = 0;
        var checkpoints: usize = 0;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (f.rows > 1) {
                rows = f.rows;
                spans = f.prompt_spans.len;
                checkpoints = f.ssm_checkpoints.len;
            }
            return original(m, f, out);
        }
    };
    const original_table = p.served.plugin.?.table;
    var observed_table = original_table.*;
    Observe.original = original_table.forward;
    observed_table.forward = &Observe.forward;
    for ([_]bool{ false, true }) |already_done| {
        p.served.plugin.?.table = &observed_table;
        defer p.served.plugin.?.table = original_table;
        Observe.rows = 0;
        Observe.spans = 0;
        Observe.checkpoints = 0;
        var slot: Slot = undefined;
        try slot.init(p.scfg.num_hidden_layers);
        defer slot.deinit(&p.served);
        const hit = try warm.lookupAndRestore(&slot.kv, &slot.off, slot.ssm, mlx.gpuStream(), &B, false, &.{}, null, null);
        try testing.expectEqual(@as(usize, 2), hit.matched);
        var marker: u8 = 0;
        var group: Group = .{ .members = &.{}, .rest = EmptyRest.run, .rest_ctx = &marker, .done = already_done };
        defer group.deinit();
        var tokenizer: Tokenizer = undefined;
        const clock = test_clock.Frozen.init(testing.io);
        var gen = try Generator.initWithOptions(clock.io(), a, &p.served, &tokenizer, B[hit.matched..], 6, .{ .temperature = 0.0 }, &.{}, .{
            .ctx = slot.ctx,
            .lookup_prompt = &B,
            .ssm_checkpoint_stride = 256,
            .ssm_checkpoint_pos_offset = hit.matched,
            .prefill_rows = &group,
            .skip_lazy_preforward = true,
        });
        defer gen.deinit(a);
        try testing.expect(group.done);
        try testing.expectEqual(@as(usize, if (already_done) 0 else 1), group.n);
        try testing.expectEqual(@as(usize, B.len - 2), Observe.rows);
        try testing.expectEqual(@as(usize, 0), Observe.spans);
        try testing.expectEqual(@as(usize, 0), Observe.checkpoints);
        const cps = gen.takeSsmCheckpoints();
        defer {
            for (cps) |*cp| cp.deinit(a);
            a.free(cps);
        }
        try testing.expectEqual(@as(usize, 0), cps.len);
        try testing.expect((try gen.next(a)) != null);
    }
    _ = try H.run(p, &warm, &B, 2, true, 6);
    var cold = cp_mod.HotPrefixCache.initWithMem(a, 4, 0);
    defer cold.deinit();
    cold.hybrid = true;
    cold.qsa_history_required = true;
    cold.require_short_checkpoint_provenance = true;
    _ = try H.run(p, &cold, &B, 0, true, 6);
    try H.compareRestored(p, &warm, &cold, &C);
    const chained = try H.run(p, &warm, &C, 6, false, 0);
    const independent = try H.run(p, &cold, &C, 6, false, 0);
    try testing.expectEqualSlices(u32, &independent, &chained);
}
