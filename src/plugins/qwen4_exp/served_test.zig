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
const ple_gpu = @import("ple_gpu.zig");
const fixture = @import("fixture.zig");
const lora = @import("../../sdk/weights/lora.zig");
const Oracle = @import("oracle_test.zig").Oracle;
const Trunk = @import("trunk.zig").Trunk;
const AttnLora = @import("trunk/linear.zig").AttnLora;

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
    var s_cap: [8]Array = undefined;
    var a_cap: [8]Array = undefined;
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

/// q/k/v/o of the fixture's two full-attention layers.
const attn_targets = [_]Target{
    .{ .module = "model.layers.1.self_attn.q_proj", .in = 64, .out = 256 },
    .{ .module = "model.layers.1.self_attn.k_proj", .in = 64, .out = 64 },
    .{ .module = "model.layers.1.self_attn.v_proj", .in = 64, .out = 64 },
    .{ .module = "model.layers.1.self_attn.o_proj", .in = 128, .out = 64 },
    .{ .module = "model.layers.3.self_attn.q_proj", .in = 64, .out = 256 },
    .{ .module = "model.layers.3.self_attn.k_proj", .in = 64, .out = 64 },
    .{ .module = "model.layers.3.self_attn.v_proj", .in = 64, .out = 64 },
    .{ .module = "model.layers.3.self_attn.o_proj", .in = 128, .out = 64 },
};

test "qwen4_exp served: --lora on q/k/v/o — a zero B keeps every logit bit, and each projection adds exactly alpha/r*(x.A).B" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    defer lora.setLaunch("", null, &.{});
    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    const adapter_dir = dirbuf[0..try adir.dir.realPath(testing.io, &dirbuf)];

    for ([_]fixture.Opts{ .{}, .{ .dense_attn = true } }) |opts| {
        // The launch borrows the pack's dir, which the last round freed.
        lora.setLaunch("", null, &.{});
        var bare: std.ArrayList(f32) = .empty;
        defer bare.deinit(a);
        {
            const p = try Pair.openWith(.q4, 43, opts);
            defer p.close();
            try attnLogits(p, &bare);
        }
        try writeAdapters(adir.dir, adapter_dir, &attn_targets, 6, .zero_b);
        {
            const p = try Pair.openInner(.q4, 43, opts, adapter_dir, null);
            defer p.close();
            var zero: std.ArrayList(f32) = .empty;
            defer zero.deinit(a);
            try attnLogits(p, &zero);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(bare.items), std.mem.sliceAsBytes(zero.items));
        }
        try writeAdapters(adir.dir, adapter_dir, &attn_targets, 6, .dyadic);
        const p = try Pair.openInner(.q4, 43, opts, adapter_dir, null);
        defer p.close();
        const trunk = p.served.qwen4Trunk().?;
        for ([_]u32{ 1, 3 }) |li| try expectAttnDelta(trunk, li, adapter_dir);
    }
}

/// Past 16 rows and the QSA budget.
const long_prompt = [_]i32{ 4, 8, 15, 16, 23, 42, 7, 1, 9, 10, 11, 12, 13, 14, 3, 17, 50, 66, 31, 2 };

/// `long_prompt`, then two decode steps: every step's logits as f32, appended to `out`.
fn attnLogits(p: *Pair, out: *std.ArrayList(f32)) !void {
    const x = &p.served;
    var slot: Slot = undefined;
    try slot.init(p.scfg.num_hidden_layers);
    defer slot.deinit(x);
    for ([_][]const i32{ &long_prompt, &.{88}, &.{12} }) |step| {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const y = try g.astype(try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, step))), .float32);
        try mlx.check(mlx.mlx_array_eval(y));
        try out.appendSlice(testing.allocator, mlx.mlx_array_data_float32(y).?[0..@intCast(mlx.mlx_array_size(y))]);
    }
}

/// Layer `li`'s q, k, v, o and joined q|k|v each equal their bare output plus the file's own delta, rounded once.
fn expectAttnDelta(trunk: *Trunk, li: u32, adapter_dir: []const u8) !void {
    const a = testing.allocator;
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const tensors = try readAdapter(adapter_dir);
    defer _ = mlx.mlx_map_string_to_array_free(tensors);

    const fa = &trunk.moe_layers[li].attn.full;
    const mtp_layer: u32 = @intCast(trunk.moe_layers.len);
    var wants: [4]Array = undefined;
    inline for (.{ "q", "k", "v", "o" }, .{ 64, 64, 64, 128 }, 0..) |name, in, i| {
        const slot = @field(AttnLora.Slot, name);
        const w, const sc, const b = .{ @field(fa, name ++ "_w"), @field(fa, name ++ "_s"), @field(fa, name ++ "_b") };
        const x = try dyadicInput(&g, in);
        const adapted = try g.adopt(try trunk.attnProj(x, w, sc, b, false, li, slot));
        const bare = try g.adopt(try trunk.qmatmul(x, w, sc, b));
        const module = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.{s}_proj", .{ li, name });
        defer a.free(module);
        const ab = try adapterFactors(&g, tensors, module);
        const xa = try g.matmul(try g.astype(x, .float32), ab[0]);
        wants[i] = try g.mulScalar(try g.matmul(xa, ab[1]), 6.0 / 4.0);
        try expectRoundedSum(&g, adapted, bare, wants[i]);
        try testing.expect((try maxAbs(&g, wants[i])) > 1);
        try ops.expectBitEqual(try g.adopt(try trunk.attnProj(x, w, sc, b, false, mtp_layer, slot)), bare);
    }
    if (fa.qkv.w.ctx == null) return;
    const x = try dyadicInput(&g, 64);
    const bare = try g.adopt(try trunk.qmatmul(x, fa.qkv.w, fa.qkv.s, fa.qkv.b));
    const adapted = try g.adopt(try trunk.addAttnLora(try copyArr(bare), x, li, .qkv));
    try expectRoundedSum(&g, adapted, bare, try g.concat(wants[0..3], 2));
}

/// The raw tensors of the adapter file in `dir`.
fn readAdapter(dir: []const u8) !mlx.mlx_map_string_to_array {
    const file = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/adapter_model.safetensors", .{dir}, 0);
    defer testing.allocator.free(file);
    var tensors = mlx.mlx_map_string_to_array_new();
    errdefer _ = mlx.mlx_map_string_to_array_free(tensors);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const ls = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(ls);
    try mlx.check(mlx.mlx_load_safetensors(&tensors, &meta, file.ptr, ls));
    return tensors;
}

/// `module`'s A as `[in, r]` and B as `[r, out]`.
fn adapterFactors(g: *ops.Graph, tensors: mlx.mlx_map_string_to_array, module: []const u8) ![2]Array {
    var ab: [2]Array = undefined;
    for (&ab, [_][]const u8{ "lora_A", "lora_B" }) |*v, side| {
        const key = try std.fmt.allocPrintSentinel(testing.allocator, "base_model.model.{s}.{s}.weight", .{ module, side }, 0);
        defer testing.allocator.free(key);
        var raw = mlx.mlx_array_new();
        const rc = mlx.mlx_map_string_to_array_get(&raw, tensors, key.ptr);
        const held = try g.adopt(raw);
        try mlx.check(rc);
        v.* = try g.transpose(held, &.{ 1, 0 });
    }
    return ab;
}

/// `[1, 3, in]` bf16, every value in {-0.5, 0, 0.5}.
fn dyadicInput(g: *ops.Graph, comptime in: c_int) !Array {
    var buf: [3 * in]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x33);
    for (&buf) |*v| v.* = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1, 1))) / 2;
    return g.astype(try g.adopt(mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, 3, in }, 3, .float32)), .bfloat16);
}

fn expectRoundedSum(g: *ops.Graph, got: Array, base: Array, delta: Array) !void {
    try ops.expectBitEqual(got, try g.astype(try g.add(try g.astype(base, .float32), delta), .bfloat16));
}

fn maxAbs(g: *ops.Graph, x: Array) !f32 {
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    return maxDiff(x, try g.mulScalar(x, 0), mlx.gpuStream());
}

test "qwen4_exp served: an adapter on q, k, v or o alone reaches the joined q|k|v, grouped prefill, merged verify and ragged verify alike" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const maxDiff = @import("../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
    const s = mlx.gpuStream();
    defer lora.setLaunch("", null, &.{});
    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    const adapter_dir = dirbuf[0..try adir.dir.realPath(testing.io, &dirbuf)];
    const prompts = [2][]const i32{ &.{ 4, 8, 15, 16, 23, 42, 7, 1, 9, 10, 11, 12 }, &.{ 3, 17, 42, 50, 1, 8, 66, 31, 2, 18 } };
    const drafts = [3]i32{ 5, 6, 7 };

    // A path that drops the adapter lands `moved` away from one that applies it.
    const moved = 0.25;
    const same = 0.0625;

    for (0..4) |k| {
        try writeAdapters(adir.dir, adapter_dir, &.{ attn_targets[k], attn_targets[k + 4] }, 128, .normal);
        const p = try Pair.openAdapted(.q4, 43, adapter_dir);
        defer p.close();
        const x = &p.served;
        const trunk = x.qwen4Trunk().?;
        // One row and prompts past 16 take the joined q|k|v; without it the same rows take q, k and v apart.
        {
            var g = ops.Graph.init(testing.allocator, s);
            defer g.deinit();
            var slots: [2]Slot = undefined;
            for (&slots) |*sl| try sl.init(p.scfg.num_hidden_layers);
            defer for (&slots) |*sl| sl.deinit(x);
            for ([_][]const i32{ &long_prompt, &.{88} }) |step| {
                const toks = try tokens(&g, step);
                const joined = try lastRow(&g, try g.adopt(try x.forwardWith(&slots[0].ctx, toks)));
                const one = &trunk.moe_layers[1].attn.full.qkv;
                const three = &trunk.moe_layers[3].attn.full.qkv;
                const groups = .{ one.*, three.* };
                try testing.expect(one.w.ctx != null and three.w.ctx != null);
                one.* = .{};
                three.* = .{};
                defer {
                    one.* = groups[0];
                    three.* = groups[1];
                }
                const apart = try lastRow(&g, try g.adopt(try x.forwardWith(&slots[1].ctx, toks)));
                try testing.expect((try maxDiff(joined, apart, s)) <= same);
            }
        }
        // Equal widths take the merged verify, unequal ones the grouped one.
        for ([_][2]usize{ .{ 3, 3 }, .{ 2, 3 } }) |widths| {
            var g = ops.Graph.init(testing.allocator, s);
            defer g.deinit();
            var slots: [5]Slot = undefined;
            for (&slots) |*sl| try sl.init(p.scfg.num_hidden_layers);
            defer for (&slots) |*sl| sl.deinit(x);
            const solo = slots[0..2];
            const grouped = slots[2..4];
            var toks: [2]Array = undefined;
            var rows: [2]Array = undefined;
            var ctxs: [2]*ForwardCtx = undefined;
            var last: [2]Array = undefined;
            for (0..2) |i| {
                toks[i] = try tokens(&g, prompts[i]);
                rows[i] = try tokens(&g, drafts[0..widths[i]]);
                ctxs[i] = &grouped[i].ctx;
                last[i] = try lastRow(&g, try g.adopt(try x.forwardWith(&solo[i].ctx, toks[i])));
                solo[i].off = prompts[i].len;
            }
            {
                const refs = trunk.attn_lora;
                trunk.attn_lora = &.{};
                defer trunk.attn_lora = refs;
                const stock = try lastRow(&g, try g.adopt(try x.forwardWith(&slots[4].ctx, toks[0])));
                try testing.expect((try maxDiff(stock, last[0], s)) > moved);
            }
            var pre: [2]Array = undefined;
            try trunk.forwardQwen4PrefillRows(&toks, &ctxs, &pre);
            for (0..2) |i| {
                try testing.expect((try maxDiff(last[i], try g.adopt(pre[i]), s)) <= same);
                grouped[i].off = prompts[i].len;
            }
            var logits: [2]Array = undefined;
            var vlast: [2]Array = undefined;
            var vall: [2]Array = undefined;
            try trunk.forwardRowAxisVerify(&rows, &ctxs, &logits, &vlast, &vall, null, null);
            for (0..2) |i| {
                for ([_]Array{ logits[i], vlast[i], vall[i] }) |v| _ = try g.adopt(v);
                solo[i].ctx.capture_ssm_seq = true;
                solo[i].ctx.spec_verify = true;
                defer {
                    solo[i].ctx.capture_ssm_seq = false;
                    solo[i].ctx.spec_verify = false;
                }
                var s_last = mlx.mlx_array_new();
                var s_all = mlx.mlx_array_new();
                const want = try g.adopt(try x.forwardWithCaptureAll(&solo[i].ctx, rows[i], &s_last, &s_all));
                _ = try g.adopt(s_last);
                _ = try g.adopt(s_all);
                try testing.expect((try maxDiff(want, logits[i], s)) <= same);
            }
        }
    }
}

fn lastRow(g: *ops.Graph, y: Array) !Array {
    const n = mlx.getShape(y)[1];
    return g.sliceAxis(y, 1, n - 1, n);
}

test "qwen4_exp served: --lora adapters swapped across loads, or resident on models side by side, each keep their own logits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    defer lora.setLaunch("", null, &.{});
    var dirs = [_]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var bufs: [2][std.fs.max_path_bytes]u8 = undefined;
    var adapters: [3]?[]const u8 = @splat(null);
    for (&dirs, &bufs, adapters[0..2]) |*d, *buf, *path| path.* = buf[0..try d.dir.realPath(testing.io, buf)];
    // The second leaves q, k and v alone and adds the head, so a ref left over from the first shows.
    try writeAdapters(dirs[0].dir, adapters[0].?, &attn_targets, 128, .normal);
    try writeAdapters(dirs[1].dir, adapters[1].?, &.{ attn_targets[3], attn_targets[7], .{ .module = "lm_head", .in = 64, .out = 128 } }, 32, .normal);

    var want: [3]std.ArrayList(f32) = @splat(.empty);
    defer for (&want) |*w| w.deinit(a);
    // Every load follows a different one: none, second, first, second, none, first.
    for ([_]usize{ 2, 1, 0, 1, 2, 0 }) |i| {
        lora.setLaunch("", null, &.{});
        const p = try Pair.openInner(.q4, 43, .{}, adapters[i], null);
        defer p.close();
        try expectOwnLogits(p, &want[i]);
    }
    for ([_][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } }) |pair| {
        try testing.expect(!std.mem.eql(f32, want[pair[0]].items, want[pair[1]].items));
    }

    var resident: [3]*Pair = undefined;
    var open: usize = 0;
    defer for (resident[0..open]) |p| p.close();
    for (adapters) |adapter| {
        lora.setLaunch("", null, &.{});
        resident[open] = try Pair.openInner(.q4, 43, .{}, adapter, null);
        open += 1;
    }
    for ([_]usize{ 0, 1, 2, 0 }) |i| try expectOwnLogits(resident[i], &want[i]);
}

/// `p`'s logits are the bytes in `want`, or become them when it is empty.
fn expectOwnLogits(p: *Pair, want: *std.ArrayList(f32)) !void {
    if (want.items.len == 0) return attnLogits(p, want);
    var got: std.ArrayList(f32) = .empty;
    defer got.deinit(testing.allocator);
    try attnLogits(p, &got);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.items), std.mem.sliceAsBytes(got.items));
}

test "qwen4_exp served: --lora adapters swapped across loads each match the pack with alpha/r*B.A merged into its weights" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    // The decode-only int8 copy rounds a merged weight and a bare one differently.
    const requant = &@import("../../sdk/blocks/attention/decode_attn_quant.zig").decode_attn_quant_override;
    const was = requant.*;
    defer requant.* = was;
    requant.* = false;
    defer lora.setLaunch("", null, &.{});
    const opts: fixture.Opts = .{ .dense_attn = true };
    const sets = [_]struct { targets: []const Target, alpha: u32 }{
        .{ .targets = &attn_targets, .alpha = 6 },
        .{ .targets = &.{ attn_targets[0], attn_targets[2], attn_targets[4], attn_targets[6] }, .alpha = 32 },
        .{ .targets = &.{}, .alpha = 0 },
    };
    var dirs = [_]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var bufs: [2][std.fs.max_path_bytes]u8 = undefined;
    var adapters: [3]?[]const u8 = @splat(null);
    for (&dirs, &bufs, adapters[0..2], sets[0..2]) |*d, *buf, *path, set| {
        path.* = buf[0..try d.dir.realPath(testing.io, buf)];
        try writeAdapters(d.dir, path.*.?, set.targets, set.alpha, .normal);
    }
    var merged: [3]std.ArrayList(f32) = @splat(.empty);
    defer for (&merged) |*m| m.deinit(a);
    for (sets, adapters, &merged) |set, path, *m| {
        const p = try Pair.openWith(.q4, 43, opts);
        defer p.close();
        try mergedLogits(p, path, set.targets, set.alpha, m);
    }
    for ([_]usize{ 0, 1, 0, 2, 1 }) |i| {
        lora.setLaunch("", null, &.{});
        const p = try Pair.openInner(.q4, 43, opts, adapters[i], null);
        defer p.close();
        var got: std.ArrayList(f32) = .empty;
        defer got.deinit(a);
        try attnLogits(p, &got);
        for (merged, 0..) |m, j| {
            var gap: f32 = 0;
            for (m.items, got.items) |x, y| gap = @max(gap, @abs(x - y));
            try testing.expect(if (i == j) gap <= 0.0625 else gap > 0.25);
        }
    }
}

/// `attnLogits` of a bare dense-attention `p` with `alpha`/4*B.A of the adapter in `dir` added to its weights.
fn mergedLogits(p: *Pair, dir: ?[]const u8, targets: []const Target, alpha: u32, out: *std.ArrayList(f32)) !void {
    const layers = p.served.qwen4Trunk().?.moe_layers;
    const bare = .{ layers[1].attn.full, layers[3].attn.full };
    defer {
        layers[1].attn.full = bare[0];
        layers[3].attn.full = bare[1];
    }
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    if (dir) |d| {
        const tensors = try readAdapter(d);
        defer _ = mlx.mlx_map_string_to_array_free(tensors);
        for (targets) |t| {
            const fa = &layers[t.module["model.layers.".len] - '0'].attn.full;
            const w = switch (t.module[t.module.len - "q_proj".len]) {
                'q' => &fa.q_w,
                'k' => &fa.k_w,
                'v' => &fa.v_w,
                else => &fa.o_w,
            };
            const ab = try adapterFactors(&g, tensors, t.module);
            const delta = try g.mulScalar(try g.matmul(ab[0], ab[1]), @as(f32, @floatFromInt(alpha)) / 4);
            w.* = try g.astype(try g.add(try g.astype(w.*, .float32), delta), .bfloat16);
        }
    }
    try attnLogits(p, out);
}

test "qwen4_exp served: --lora refuses a module it does not serve, a shape that does not fit, attention on a split, and --lora-module" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    defer lora.setLaunch("", null, &.{});
    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var abuf: [std.fs.max_path_bytes]u8 = undefined;
    const adapter_dir = abuf[0..try adir.dir.realPath(io, &abuf)];
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const files = try fixture.filesWith(arena.allocator(), 43, .q4, .{});
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var dbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];
    const mem: sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(qwen4.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &parsed).isOk());
    defer qwen4.table.free_parsed(&parsed);
    const named = [_]lora.LaunchModule{.{ .alias = "pi", .path = adapter_dir, .id = 42 }};

    const half: abi.LayerSpan = .{ .first = 0, .count = 2 };
    const cases = [_]struct { t: Target, tp_size: u32 = 1, span: ?*const abi.LayerSpan = null, as_module: bool = false, want: ?[]const u8 }{
        .{ .t = attn_targets[0], .want = null },
        .{ .t = .{ .module = "lm_head", .in = 64, .out = 128 }, .tp_size = 2, .want = null },
        .{ .t = attn_targets[0], .tp_size = 2, .want = "LoraOnPair" },
        .{ .t = attn_targets[0], .span = &half, .want = "LoraOnPair" },
        .{ .t = attn_targets[0], .as_module = true, .want = "LoraModules" },
        .{ .t = .{ .module = attn_targets[0].module, .in = 64, .out = 128 }, .want = "LoraShape" },
        // Layer 0 is a GDN layer.
        .{ .t = .{ .module = "model.layers.0.self_attn.q_proj", .in = 64, .out = 256 }, .want = "LoraUnmatched" },
        .{ .t = .{ .module = "model.layers.0.linear_attn.out_proj", .in = 128, .out = 64 }, .want = "UnknownAdapterModule" },
        .{ .t = .{ .module = "model.layers.1.self_attn.indexer.index_qk_proj", .in = 64, .out = 48 }, .want = "UnknownAdapterModule" },
        .{ .t = .{ .module = "language_model.mtp.layers.0.self_attn.q_proj", .in = 64, .out = 256 }, .want = "UnknownAdapterModule" },
    };
    for (cases) |c| {
        try writeAdapters(adir.dir, adapter_dir, &.{c.t}, 8, .normal);
        lora.setLaunch(dir, if (c.as_module) null else .{ .path = adapter_dir }, if (c.as_module) &named else &.{});
        const ctx: abi.LoadCtx = .{
            .model_dir = .of(dir),
            .dir = &pd,
            .parsed = &parsed,
            .stream = .{ .ctx = mlx.gpuStream().ctx },
            .tp_rank = 0,
            .tp_size = c.tp_size,
            .span = c.span,
        };
        var why: abi.Verdict = .{};
        const loaded = qwen4.table.load(&ctx, &why);
        if (loaded) |mp| qwen4.table.unload(mp);
        try testing.expectEqual(c.want == null, loaded != null);
        if (c.want) |name| try testing.expect(std.mem.indexOf(u8, why.why.slice(), name) != null);
    }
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
    return writeAdapters(tmp, dir, &.{.{ .module = module, .in = in, .out = out }}, 8, if (zero_b) .zero_b else .normal);
}

const Target = struct { module: []const u8, in: c_int, out: c_int };

/// `dyadic`: A in {-1, 0, 1} and B in eighths up to 1, so a delta on a dyadic input is exact in bf16 and f32.
const AdapterValues = enum { zero_b, normal, dyadic };

/// `writeAdapter` over several modules, `lora_alpha` = `alpha`.
fn writeAdapters(tmp: std.Io.Dir, dir: []const u8, targets: []const Target, alpha: u32, values: AdapterValues) !void {
    const a = testing.allocator;
    const r = 4;
    var prng = std.Random.DefaultPrng.init(0x1a04);
    const rnd = prng.random();
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    for (targets) |target| for ([_][2]c_int{ .{ r, target.in }, .{ target.out, r } }, [_][]const u8{ "lora_A.weight", "lora_B.weight" }) |sh, suffix| {
        const buf = try a.alloc(f32, @intCast(sh[0] * sh[1]));
        defer a.free(buf);
        const is_b = std.mem.eql(u8, suffix, "lora_B.weight");
        for (buf) |*v| v.* = switch (values) {
            .zero_b => if (is_b) 0 else rnd.floatNorm(f32) * 0.15,
            .normal => rnd.floatNorm(f32) * 0.15,
            .dyadic => if (is_b) @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))) / 8 else @floatFromInt(rnd.intRangeAtMost(i32, -1, 1)),
        };
        const arr = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
        defer _ = mlx.mlx_array_free(arr);
        const key = try std.fmt.allocPrintSentinel(a, "base_model.model.{s}.{s}", .{ target.module, suffix }, 0);
        defer a.free(key);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, key.ptr, arr));
    };
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const file = try std.fmt.allocPrintSentinel(a, "{s}/adapter_model.safetensors", .{dir}, 0);
    defer a.free(file);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, map, meta));
    const module = targets[0].module;
    const leaf = if (std.mem.lastIndexOfScalar(u8, module, '.')) |i| module[i + 1 ..] else module;
    const cfg = try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"r\":{d},\"lora_alpha\":{d},\"target_modules\":[\"{s}\"]}}", .{ r, alpha, leaf });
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
