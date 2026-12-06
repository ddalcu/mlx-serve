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
const ssmRollbackFromCapture = @import("../../engines/mlx/ssm/entry.zig").ssmRollbackFromCapture;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const decode_attn_quant = @import("../../sdk/blocks/attention/decode_attn_quant.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const plugin_config = @import("../../engines/mlx/plugin/config.zig");
const FsPackDir = @import("../../host/registry/pack_dir.zig").FsPackDir;
const qwen4CompareRows = @import("../../sdk/testing/parity.zig").qwen4CompareRows;
const qwen4ReadF32 = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
const qconfig = @import("config.zig");
const toModelConfig = @import("model_config.zig").toModelConfig;
const trunk_load = @import("trunk_load.zig");
const forward_mod = @import("forward.zig");
const Trunk = @import("trunk.zig").Trunk;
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

test "qwen4_exp served: greedy decode and MTP rounds emit the legacy tokens and accepted counts" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    // A random head drafts what the trunk rejects (every round rolls back); a sign-reading lm_head makes the head
    // agree often, so rounds accept all, some or none of their drafts.
    // The GPU n-gram gather (`--ple-gpu`) leaves the history owed past each decode step (`Owed.history`).
    defer ple_gpu.pleGpu().enabled = false;
    for ([_]u64{ 47, 51, 51 }, [_]fixture.Opts{ .{}, .{ .sign_head = true }, .{ .sign_head = true } }, [_]bool{ false, false, true }, 0..) |seed, opts, gpu, k| {
        // The GPU arm keeps `HEADROOM` past the table: a 16 GB Mac's working set never has it.
        if (gpu and mlx.maxRecommendedWorkingSet() <= ple_gpu.HEADROOM) continue;
        ple_gpu.pleGpu().enabled = gpu;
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

const LoadedTrunkPack = struct {
    fs: FsPackDir,
    parsed: plugin_abi.Parsed,
    cfg: model.ModelConfig,
    weights: model.Weights,
    tr: Trunk,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, config_bytes: []const u8, settings_json: []const u8) !LoadedTrunkPack {
        var fs = try FsPackDir.open(io, dir);
        errdefer fs.close();
        const pd = fs.packDir();
        const full_settings = if (std.mem.eql(u8, settings_json, "{}"))
            try std.fmt.allocPrint(a, "{{\"model_dir\":\"{s}\"}}", .{dir})
        else
            try std.fmt.allocPrint(a, "{{\"model_dir\":\"{s}\",{s}", .{ dir, settings_json[1..] });
        defer a.free(full_settings);

        var parsed: plugin_abi.Parsed = .{};
        try testing.expect(qconfig.parse(&pd, .of(config_bytes), .of(full_settings), null, false, &parsed).isOk());
        errdefer qconfig.freeParsed(&parsed);

        var cfg = try toModelConfig(a, qconfig.of(&parsed), dir);
        errdefer cfg.deinit(a);
        var weights = try model.loadModelWeights(io, a, dir, &cfg, false);
        errdefer weights.deinit();
        model.resolveWeightPrefix(&cfg, &weights);

        const load_ctx: plugin_abi.LoadCtx = .{
            .model_dir = .of(dir),
            .dir = &pd,
            .parsed = &parsed,
            .settings_json = .of(settings_json),
        };
        var tr = try trunk_load.load(io, a, &cfg, &weights, .{ .ctx = &load_ctx });
        errdefer tr.deinit();
        return .{ .fs = fs, .parsed = parsed, .cfg = cfg, .weights = weights, .tr = tr };
    }

    fn deinit(self: *LoadedTrunkPack, a: std.mem.Allocator) void {
        self.tr.deinit();
        self.weights.deinit();
        self.cfg.deinit(a);
        qconfig.freeParsed(&self.parsed);
        self.fs.close();
    }
};

fn runServedSequence(a: std.mem.Allocator, x: *Transformer, layers: u32, req_depth: u32, prompt: []const i32, dec: []const i32) ![]f32 {
    var slot: Slot = undefined;
    try slot.init(layers);
    defer slot.deinit(x);
    slot.ctx.loop_depth = req_depth;

    var out = std.ArrayList(f32).empty;
    errdefer out.deinit(a);
    {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const l = try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, prompt)));
        const part = try qwen4ReadF32(a, l, x.s);
        defer a.free(part);
        try out.appendSlice(a, part);
    }
    for (dec) |tok| {
        var g = ops.Graph.init(a, mlx.gpuStream());
        defer g.deinit();
        const one = [_]i32{tok};
        const l = try g.adopt(try x.forwardWith(&slot.ctx, try tokens(&g, &one)));
        const part = try qwen4ReadF32(a, l, x.s);
        defer a.free(part);
        try out.appendSlice(a, part);
    }
    return out.toOwnedSlice(a);
}

test "qwen4 loop_depth: per-request T=1, T=2, T=3 on T_max=3 trunk are bit-equal across core_exit and layer_tap" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const prev_dq = decode_attn_quant.decode_attn_quant_override;
    decode_attn_quant.decode_attn_quant_override = false;
    defer decode_attn_quant.decode_attn_quant_override = prev_dq;
    const a = testing.allocator;
    const io = testing.io;

    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
    const dec = [_]i32{ 40, 41 };
    const whole_chunks = [_]usize{prompt.len};
    const split_chunks = [_]usize{ 5, 5, 2 };

    const arms = .{
        .{ "core_exit", "first" },
        .{ "layer_tap", "prev" },
    };
    inline for (arms) |arm| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const pack_files = try fixture.files(arena.allocator(), 7, .bf16);

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        for (pack_files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

        var stock = try LoadedTrunkPack.open(a, io, dir, pack_files[0].bytes, "{}");
        defer stock.deinit(a);
        try testing.expect(stock.tr.loop == null);
        const ref_t1_whole = try forward_mod.runForwardLoopSequence(a, &stock.tr, stock.parsed.shell.num_hidden_layers, &prompt, &whole_chunks, &dec);
        defer a.free(ref_t1_whole);
        const ref_t1_split = try forward_mod.runForwardLoopSequence(a, &stock.tr, stock.parsed.shell.num_hidden_layers, &prompt, &split_chunks, &dec);
        defer a.free(ref_t1_split);

        try forward_mod.writeForwardLoopSidecar(io, a, tmp.dir, "loop", arm[0], 0.15, arm[1]);

        var t2_pack = try LoadedTrunkPack.open(a, io, dir, pack_files[0].bytes, "{\"loop_depth\":2}");
        defer t2_pack.deinit(a);
        try testing.expectEqual(@as(u32, 2), t2_pack.tr.loop.?.effective_depth);
        const ref_t2_whole = try forward_mod.runForwardLoopSequence(a, &t2_pack.tr, t2_pack.parsed.shell.num_hidden_layers, &prompt, &whole_chunks, &dec);
        defer a.free(ref_t2_whole);
        const ref_t2_split = try forward_mod.runForwardLoopSequence(a, &t2_pack.tr, t2_pack.parsed.shell.num_hidden_layers, &prompt, &split_chunks, &dec);
        defer a.free(ref_t2_split);

        var t3_pack = try LoadedTrunkPack.open(a, io, dir, pack_files[0].bytes, "{}");
        defer t3_pack.deinit(a);
        const t_max_visits = t3_pack.parsed.shell.num_hidden_layers;
        try testing.expectEqual(@as(u32, 8), t_max_visits);
        try testing.expectEqual(@as(u32, 3), t3_pack.tr.loop.?.effective_depth);

        const dyn_t0 = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 0, &prompt, &whole_chunks, &dec);
        defer a.free(dyn_t0);
        const dyn_t3 = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 3, &prompt, &whole_chunks, &dec);
        defer a.free(dyn_t3);
        try forward_mod.expectLogitBitsEqual(dyn_t0, dyn_t3);
        try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(ref_t1_whole), std.mem.sliceAsBytes(dyn_t0)));
        try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(ref_t2_whole), std.mem.sliceAsBytes(dyn_t0)));

        const dyn_t1_whole = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 1, &prompt, &whole_chunks, &dec);
        defer a.free(dyn_t1_whole);
        try forward_mod.expectLogitBitsEqual(ref_t1_whole, dyn_t1_whole);
        const dyn_t1_split = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 1, &prompt, &split_chunks, &dec);
        defer a.free(dyn_t1_split);
        try forward_mod.expectLogitBitsEqual(ref_t1_split, dyn_t1_split);

        const dyn_t2_whole = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 2, &prompt, &whole_chunks, &dec);
        defer a.free(dyn_t2_whole);
        try forward_mod.expectLogitBitsEqual(ref_t2_whole, dyn_t2_whole);
        const dyn_t2_split = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 2, &prompt, &split_chunks, &dec);
        defer a.free(dyn_t2_split);
        try forward_mod.expectLogitBitsEqual(ref_t2_split, dyn_t2_split);

        const dyn_clamped = try forward_mod.runForwardLoopSequenceWithDepth(a, &t3_pack.tr, t_max_visits, 9, &prompt, &whole_chunks, &dec);
        defer a.free(dyn_clamped);
        try forward_mod.expectLogitBitsEqual(dyn_t0, dyn_clamped);
        try testing.expectEqual(@as(u32, 3), t3_pack.tr.loop.?.effective_depth);
    }
}

test "qwen4 loop_depth: solo MTP verify succeeds at eff_depth 1 and 2 on T_max=3 trunk" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const prev_dq = decode_attn_quant.decode_attn_quant_override;
    decode_attn_quant.decode_attn_quant_override = false;
    defer decode_attn_quant.decode_attn_quant_override = prev_dq;
    const a = testing.allocator;
    const io = testing.io;
    const pack = try forward_mod.ForwardLoopMtpPack.init(a, io);
    defer pack.deinit(a);
    const s = pack.tr.s;

    try testing.expect(pack.tr.isLoopActive());
    try testing.expect(pack.tr.qwen4_mtp != null);
    const visits = pack.tr.visitCount();
    try testing.expectEqual(@as(u32, 8), visits);

    const vocab: usize = @intCast(pack.cfg.vocab_size);
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17 };
    const cont_tokens = [_]i32{ 40, 41, 42 };
    const verify_len: usize = 4;

    const whole_chunks = [_]usize{prompt.len};
    const t3_prefill = try forward_mod.runForwardLoopSequenceWithDepth(a, &pack.tr, visits, 3, &prompt, &whole_chunks, &.{});
    defer a.free(t3_prefill);

    for ([_]u32{ 1, 2 }) |eff_depth| {
        const eff_prefill = try forward_mod.runForwardLoopSequenceWithDepth(a, &pack.tr, visits, eff_depth, &prompt, &whole_chunks, &.{});
        defer a.free(eff_prefill);
        try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(t3_prefill), std.mem.sliceAsBytes(eff_prefill)));

        for ([_]u32{ 2, 0 }) |accepted| {
            const sl = try forward_mod.Qwen4TestSlot.init(a, visits);
            defer sl.deinit(a);
            sl.ctx.loop_depth = eff_depth;

            var h_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_all);
            sl.ctx.capture_stream_all = &h_all;
            const p_logits_arr = try sl.forward(&pack.tr, &prompt);
            sl.ctx.capture_stream_all = null;
            defer _ = mlx.mlx_array_free(p_logits_arr);
            const p_logits = try qwen4ReadF32(a, p_logits_arr, s);
            defer a.free(p_logits);
            const t1 = forward_mod.argmaxRowF32(p_logits[(prompt.len - 1) * vocab ..]);

            try pack.tr.qwen4MtpReset();
            const h_shape = mlx.getShape(h_all);
            {
                var h_prefix = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h_prefix);
                try mlx.check(mlx.mlx_slice(&h_prefix, h_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ h_shape[0], @intCast(prompt.len - 1), h_shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                const prime_ids = mlx.mlx_array_new_data(@ptrCast(prompt[1..].ptr), &[_]c_int{ 1, @intCast(prompt.len - 1) }, 2, .int32);
                defer _ = mlx.mlx_array_free(prime_ids);
                const po = try pack.tr.qwen4MtpForward(h_prefix, prime_ids, 1, null, .all_rows);
                _ = mlx.mlx_array_free(po.logits);
                _ = mlx.mlx_array_free(po.stream);
            }
            var drafts: [verify_len - 1]i32 = undefined;
            var cur_h = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cur_h);
            try mlx.check(mlx.mlx_slice(&cur_h, h_all, &[_]c_int{ 0, @intCast(prompt.len - 1), 0 }, 3, &[_]c_int{ h_shape[0], @intCast(prompt.len), h_shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var cur_tok = t1;
            for (0..drafts.len) |d| {
                const one = [_]i32{cur_tok};
                const tid = mlx.mlx_array_new_data(@ptrCast(&one), &[_]c_int{ 1, 1 }, 2, .int32);
                defer _ = mlx.mlx_array_free(tid);
                const mo = try pack.tr.qwen4MtpForward(cur_h, tid, @intCast(prompt.len + d), null, .last_row);
                defer _ = mlx.mlx_array_free(mo.logits);
                const m_logits = try qwen4ReadF32(a, mo.logits, s);
                defer a.free(m_logits);
                drafts[d] = forward_mod.argmaxRowF32(m_logits);
                cur_tok = drafts[d];
                _ = mlx.mlx_array_free(cur_h);
                cur_h = mo.stream;
            }

            const verify_tokens = [_]i32{ t1, drafts[0], drafts[1], drafts[2] };
            const kv_step_snap = sl.cache.step;
            const base = sl.off;
            sl.ctx.capture_ssm_seq = true;
            const v_logits = try sl.forward(&pack.tr, &verify_tokens);
            sl.ctx.capture_ssm_seq = false;
            _ = mlx.mlx_array_free(v_logits);

            try sl.cache.truncate(base + 1 + accepted, s);
            sl.cache.step = kv_step_snap;
            for (sl.entries) |*e| try ssmRollbackFromCapture(e, accepted, @intCast(verify_len), s);
            for (sl.entries) |*e| ssmFreeSpecCapture(e);
            sl.off = base + 1 + accepted;

            var got = std.ArrayList(f32).empty;
            defer got.deinit(a);
            for (cont_tokens) |tok| {
                const one = [_]i32{tok};
                const part = try forward_mod.forwardLoopSlice(a, &pack.tr, sl, &one);
                defer a.free(part);
                try got.appendSlice(a, part);
            }

            const ref_sl = try forward_mod.Qwen4TestSlot.init(a, visits);
            defer ref_sl.deinit(a);
            ref_sl.ctx.loop_depth = eff_depth;
            const ref_prefill = try forward_mod.forwardLoopSlice(a, &pack.tr, ref_sl, &prompt);
            a.free(ref_prefill);
            for (verify_tokens[0 .. 1 + accepted]) |tok| {
                const one = [_]i32{tok};
                const part = try forward_mod.forwardLoopSlice(a, &pack.tr, ref_sl, &one);
                a.free(part);
            }
            var want = std.ArrayList(f32).empty;
            defer want.deinit(a);
            for (cont_tokens) |tok| {
                const one = [_]i32{tok};
                const part = try forward_mod.forwardLoopSlice(a, &pack.tr, ref_sl, &one);
                defer a.free(part);
                try want.appendSlice(a, part);
            }

            const cmp = qwen4CompareRows(got.items, want.items, cont_tokens.len, vocab);
            try testing.expect(cmp.min_cos > 0.999);
            try testing.expectEqual(cont_tokens.len, cmp.argmax_agree);
        }
    }
    try testing.expectEqual(@as(u32, 3), pack.tr.loop.?.effective_depth);
}

test "qwen4 loop_depth: parseConfig exposes loopMaxDepth and driver/plugin.runOne forward honors abi.Forward.loop_depth" {
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const pack_files = try fixture.files(arena.allocator(), 7, .bf16);

    var tmp_stock = testing.tmpDir(.{});
    defer tmp_stock.cleanup();
    for (pack_files) |f| try tmp_stock.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var sbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_stock = sbuf[0..try tmp_stock.dir.realPath(io, &sbuf)];

    var scfg_stock = try model.parseConfig(io, a, dir_stock);
    defer scfg_stock.deinit(a);
    try testing.expectEqual(@as(u32, 0), scfg_stock.loopMaxDepth());

    var tmp_loop = testing.tmpDir(.{});
    defer tmp_loop.cleanup();
    for (pack_files) |f| try tmp_loop.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    try forward_mod.writeForwardLoopSidecar(io, a, tmp_loop.dir, "loop", "core_exit", 0.15, "first");
    var lbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_loop = lbuf[0..try tmp_loop.dir.realPath(io, &lbuf)];

    var scfg_looped = try model.parseConfig(io, a, dir_loop);
    defer scfg_looped.deinit(a);
    try testing.expect(scfg_looped.plugin != null);
    try testing.expectEqual(@as(u32, 3), scfg_looped.loopMaxDepth());
    try testing.expectEqual(@as(u32, 3), scfg_looped.plugin.?.parsed.loopMaxDepth());
    try testing.expectEqual(@as(u32, 8), scfg_looped.cacheLayerCount());
    const mc_from_parsed = plugin_config.modelConfig(&scfg_looped.plugin.?.parsed);
    try testing.expectEqual(@as(u32, 3), mc_from_parsed.loopMaxDepth());

    var pd_fs = try FsPackDir.open(io, dir_loop);
    defer pd_fs.close();
    const pd = pd_fs.packDir();
    var p_t1: plugin_abi.Parsed = .{};
    try testing.expect(qconfig.parse(&pd, .of(pack_files[0].bytes), .of("{\"loop_depth\":1}"), null, false, &p_t1).isOk());
    defer qconfig.freeParsed(&p_t1);
    try testing.expectEqual(@as(u32, 0), p_t1.loopMaxDepth());

    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;

    var served_stock = try driver.load(io, a, &scfg_stock, dir_stock, mlx.gpuStream());
    defer served_stock.deinit();
    var served_looped = try driver.load(io, a, &scfg_looped, dir_loop, mlx.gpuStream());
    defer served_looped.deinit();

    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22 };
    const dec = [_]i32{ 40, 41 };

    const stock_logits = try runServedSequence(a, &served_stock, scfg_stock.cacheLayerCount(), 0, &prompt, &dec);
    defer a.free(stock_logits);

    const looped_t1 = try runServedSequence(a, &served_looped, scfg_looped.cacheLayerCount(), 1, &prompt, &dec);
    defer a.free(looped_t1);
    try forward_mod.expectLogitBitsEqual(stock_logits, looped_t1);

    const looped_t0 = try runServedSequence(a, &served_looped, scfg_looped.cacheLayerCount(), 0, &prompt, &dec);
    defer a.free(looped_t0);
    const looped_t3 = try runServedSequence(a, &served_looped, scfg_looped.cacheLayerCount(), 3, &prompt, &dec);
    defer a.free(looped_t3);
    try forward_mod.expectLogitBitsEqual(looped_t0, looped_t3);
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(stock_logits), std.mem.sliceAsBytes(looped_t0)));

    const looped_t2 = try runServedSequence(a, &served_looped, scfg_looped.cacheLayerCount(), 2, &prompt, &dec);
    defer a.free(looped_t2);
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(stock_logits), std.mem.sliceAsBytes(looped_t2)));
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(looped_t0), std.mem.sliceAsBytes(looped_t2)));
}
