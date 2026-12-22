//! Inkling 2 served through the engine's plugin driver on its pack (`INKLING2_PACK`): a prompt restored from the
//! prefix cache's checkpoints, as the scheduler restores one, decodes from the logits its first run decoded from.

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

fn expectSame(what: []const u8, at: usize, want: *const Logprobs, got: *const Logprobs) !void {
    if (!std.mem.eql(u8, std.mem.asBytes(want), std.mem.asBytes(got))) std.debug.print("[inkling2 served] {s} restored at {d}: first logprobs differ\n", .{ what, at });
    try testing.expectEqualSlices(u8, std.mem.asBytes(want), std.mem.asBytes(got));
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

// Bar: an exact repeat takes the first token's top-20 logprobs its first run took, bit for bit: a cold prompt's at two
// lengths, and a prompt's that first restored from another's checkpoint inside their shared prefix.
test "inkling2 pack: a prompt restored from the prefix cache decodes from the logits its first run decoded from, bit for bit (INKLING2_PACK)" {
    const dir = env.get(.INKLING2_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var cfg = try model.parseConfig(testing.io, a, std.mem.span(dir));
    defer cfg.deinit(a);
    var xfm = try driver.load(testing.io, a, &cfg, std.mem.span(dir), mlx.gpuStream());
    defer xfm.deinit();
    var ids: [1430]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 50000);
    var at: usize = 0;
    for ([_]usize{ 300, ids.len }) |n| {
        var hc = HotPrefixCache.init(a, 4);
        defer hc.deinit();
        const c = try cold(&xfm, ids[0..n], &hc);
        try expectSame("an exact repeat", n, &c, &try warm(&xfm, ids[0..n], &hc, &at));
    }

    // A 231-token prompt leaves its backoff checkpoint at 200; the second prompt shares its first 220 tokens, restores
    // there and forwards the rest, and its repeat restores at its own backoff: the repeat decodes from its logits.
    var other: [1430]u32 = undefined;
    @memcpy(other[0..220], ids[0..220]);
    for (other[220..], 220..) |*t, i| t.* = @intCast((i * 104729 + 7) % 50000);
    var hc = HotPrefixCache.init(a, 4);
    defer hc.deinit();
    _ = try cold(&xfm, ids[0..231], &hc);
    const shared = try warm(&xfm, &other, &hc, &at);
    try testing.expect(at <= 220);
    try expectSame("a shared-prefix prompt's repeat", at, &shared, &try warm(&xfm, &other, &hc, &at));
}

// Bar: a greedy prompt that does not fit is admitted as a sampled one is: as many looks at the bill, then the same
// refusal by name, with no wait at the pinned width.
test "inkling2 served: a greedy prompt that does not fit is refused as a sampled one is, without waiting for room" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const scheduler = @import("../../engines/mlx/scheduler.zig");
    const registry = @import("../../host/registry/registry.zig");
    const prefill_request = @import("../../engines/mlx/prefill.zig");
    const finish_request = @import("../../engines/mlx/finish.zig");
    const RequestSlot = @import("../../engines/mlx/slot.zig").Slot;
    const KVQuantConfig = @import("../../engines/mlx/cache/kv_quant.zig").KVQuantConfig;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try @import("plugin.zig").conformanceFixture(arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    var xfm = try driver.load(io, a, &cfg, dir, mlx.gpuStream());
    defer xfm.deinit();

    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    var sch: scheduler.Scheduler = undefined;
    sch.registry = try registry.ModelRegistry.init(a, io, null, 4, 0, null);
    const entry = try sch.registry.registerStub("fixture", "/fixture", 1);
    defer {
        entry.transformer = null;
        entry.config = null;
        entry.tokenizer = null;
        sch.registry.deinit();
        sch.cleanup_queue.deinit(a);
        a.free(sch.hot_cache_digests);
    }
    entry.config = &cfg;
    entry.transformer = &xfm;
    entry.tokenizer = &tok;
    entry.state = .ready;
    sch.allocator = a;
    sch.io = io;
    sch.metrics = null;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.pending = .empty;
    sch.cleanup_queue = .empty;
    sch.offloaded = .empty;
    sch.gen_queue = .empty;
    sch.vision_queue = .empty;
    sch.embed_queue = .empty;
    sch.cache_export_queue = .empty;
    sch.cache_import_queue = .empty;
    sch.max_concurrent = 4;
    sch.boundary_depth = 0;
    sch.boundary_outer = null;
    sch.decode_tick = null;
    sch.hot_prefix_cache = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = .init(0);
    sch.reclaimable_hot_cache_bytes = .init(0);
    sch.resident_live_kv_bytes = .init(0);

    const Refuse = struct {
        var looks: usize = 0;
        fn fits(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: u64, _: u64, _: bool, _: bool) bool {
            looks += 1;
            return false;
        }
    };
    const old = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old;
    scheduler.prefill_admission_fits = &Refuse.fits;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    var looks: [2]usize = undefined;
    for ([_]f32{ 0, 1 }, &looks) |temperature, *n| {
        Refuse.looks = 0;
        const s = try RequestSlot.init(a, io, &cfg, .{ .model = entry, .prompt_ids = &prompt, .sampling = .{ .temperature = temperature }, .eos_token_ids = &.{}, .max_tokens = 2 }, KVQuantConfig.dense);
        defer s.deinit();
        try testing.expectError(error.PrefillDoesNotFit, prefill_request.runPrefill(&sch, s));
        finish_request.releasePluginSlot(s);
        n.* = Refuse.looks;
    }
    try testing.expectEqual(looks[1], looks[0]);
}

test "inkling2 served: loopspec verifies pass-1 drafts and emits the serial greedy reply" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("config.zig").fusedOn()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try @import("plugin.zig").conformanceFixture(arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var serial: [12]u32 = undefined;
    for ([_]bool{ false, true }) |draft| {
        const ov = env.override(.MLX_SERVE_INKLING2_LOOPSPEC, if (draft) "1" else "0");
        defer ov.restore();
        var cfg = try model.parseConfig(io, a, dir);
        defer cfg.deinit(a);
        var xfm = try driver.load(io, a, &cfg, dir, mlx.gpuStream());
        defer xfm.deinit();
        try testing.expectEqual(@as(u32, @intFromBool(draft)), driver.nativeStages(&xfm));
        var tok: Tokenizer = undefined;
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, serial.len, .{ .temperature = 0 }, &.{}, .{ .mtp_enabled = draft });
        defer gen.deinit(a);
        if (!draft) {
            for (&serial) |*id| id.* = (try gen.next(a)) orelse return error.ShortReply;
            continue;
        }
        var next = gen.next_token_id;
        var verified: usize = 0;
        var n: usize = 0;
        while (n < serial.len) {
            const cap: u32 = @intCast(@min(4, serial.len - n - 1));
            const r = try driver.nativeRound(&xfm, &gen.ctx, next, .{ .cap = cap });
            verified += r.rows - 1;
            try testing.expectEqualSlices(u32, serial[n..][0..r.n], r.tokens[0..r.n]);
            n += r.n;
            next = r.next_token;
        }
        try testing.expect(verified > 0);
    }
}
