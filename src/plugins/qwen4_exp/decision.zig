//! Decision scoring on the resident trunk (`/predict`, `/v1/decisions`, `/v1/systemone` on a chat model): a prefix
//! every prompt of a pass shares is prefilled once and kept as a snapshot (`DecisionPrefixCache`), then each prompt's
//! suffix runs from it, many in one batched forward whose head reads only the candidate label rows. The branches'
//! caches live for one wave and never reach the engine's prefix cache. A prefix with images splices their rows as it
//! is prefilled and keeps its M-RoPE table, and is kept apart per image set (`Snap.media_hash`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const media_progress = @import("../../sdk/media/progress.zig");
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const kv_mod = @import("../../engines/mlx/kv/cache.zig");
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const checkpoint = @import("../../engines/mlx/ssm/checkpoint.zig");
const qsa_checkpoint = @import("qsa/checkpoint.zig");
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const Trunk = @import("trunk.zig").Trunk;

const KVCache = kv_mod.KVCache;
const KVCacheSnapshot = kv_mod.KVCacheSnapshot;
const SSMCheckpoint = checkpoint.SSMCheckpoint;

/// The shortest prefix worth a snapshot.
pub const MIN_CACHED_PREFIX: usize = 16;
pub const MAX_CACHED_ENTRIES: usize = 4;
/// Prefix tokens all entries hold together; a longer prefix is prefilled for its pass and dropped after it.
pub const MAX_CACHED_TOKENS: usize = 32768;
/// One prompt forward's width when a prefix, or a suffix's lead, is prefilled alone.
pub const PREFILL_CHUNK: usize = 2048;
/// A batched forward's bounds, the engine's batched prefill's (`batched/prefill_rows.zig`): each row brings at most
/// `ROW_MAX_TAIL` tokens (a longer suffix prefills its lead alone first) and a wave at most `WAVE_MAX_TOKENS`.
pub const ROW_MAX_TAIL: usize = 2048;
pub const WAVE_MAX_TOKENS: usize = 8192;
pub const WAVE_MAX_ROWS: usize = MAX_BATCH_ROWS;

/// A prefix's state: its tokens, the full-attention KV and every layer's recurrent state (with the QSA key history)
/// after them; with images, the hash naming them and the prefix's own M-RoPE table and decode delta.
const Snap = struct {
    tokens: []u32,
    kv: KVCacheSnapshot,
    ssm: SSMCheckpoint,
    media_hash: u64 = 0,
    mrope_pos: ?[]i32 = null,
    mrope_delta: i32 = 0,

    fn deinit(s: *Snap, t: *Trunk) void {
        const a = t.allocator;
        a.free(s.tokens);
        s.kv.deinit();
        s.ssm.deinit(a);
        if (s.mrope_pos) |p| freeTable(t, p);
    }
};

/// Frees a table a forward read: the pooled-key rope cache keys it by address, so a later table there must not hit.
fn freeTable(t: *Trunk, pos: []i32) void {
    t.allocator.free(pos);
    t.resetQsaPooledRope();
}

/// What a prefix with images adds to its prefill: the images' rows `[1, image rows, hidden]` in order, its M-RoPE
/// table `[3 × prefix.len]` and decode delta, and the hash naming the images.
const Media = struct { emb: mlx.mlx_array, pos: []const i32, delta: i32, hash: u64 };

/// The trunk's decision prefixes, least recently used out first (`Trunk.decision_cache`).
pub const DecisionPrefixCache = struct {
    entries: std.ArrayList(Entry) = .empty,
    clock: u64 = 0,

    const Entry = struct { snap: Snap, used: u64 };

    pub fn deinit(self: *DecisionPrefixCache, t: *Trunk) void {
        for (self.entries.items) |*e| e.snap.deinit(t);
        self.entries.deinit(t.allocator);
    }

    fn touch(self: *DecisionPrefixCache, e: *Entry) *const Snap {
        self.clock += 1;
        e.used = self.clock;
        return &e.snap;
    }

    fn exact(self: *DecisionPrefixCache, tokens: []const u32, media_hash: u64) ?*Entry {
        for (self.entries.items) |*e| if (e.snap.media_hash == media_hash and std.mem.eql(u32, e.snap.tokens, tokens)) return e;
        return null;
    }

    /// The longest entry every prompt begins with and runs past, at most `limit` tokens long: one with the prompts'
    /// images (`media_hash`), or a text entry that ends by `text_limit`, where the prompts' first image starts.
    fn longestPrefix(self: *DecisionPrefixCache, prompts: []const []const u32, limit: usize, media_hash: u64, text_limit: usize) ?*Entry {
        var best: ?*Entry = null;
        for (self.entries.items) |*e| {
            const n = e.snap.tokens.len;
            if (n > limit or (best != null and n <= best.?.snap.tokens.len)) continue;
            const text_before = media_hash != 0 and e.snap.media_hash == 0 and n <= text_limit;
            if (e.snap.media_hash != media_hash and !text_before) continue;
            for (prompts) |p| {
                if (p.len <= n or !std.mem.eql(u32, p[0..n], e.snap.tokens)) break;
            } else best = e;
        }
        return best;
    }

    /// Takes `snap` in, evicting the least recently used until it fits; the entry stays valid until the next insert.
    fn insert(self: *DecisionPrefixCache, t: *Trunk, snap: Snap) !*const Snap {
        var held: usize = 0;
        for (self.entries.items) |e| held += e.snap.tokens.len;
        while (self.entries.items.len > 0 and (self.entries.items.len >= MAX_CACHED_ENTRIES or held + snap.tokens.len > MAX_CACHED_TOKENS)) {
            const i = lruVictim(self.entries.items);
            held -= self.entries.items[i].snap.tokens.len;
            var gone = self.entries.swapRemove(i);
            gone.snap.deinit(t);
        }
        try self.entries.append(t.allocator, .{ .snap = snap, .used = 0 });
        return self.touch(&self.entries.items[self.entries.items.len - 1]);
    }
};

fn lruVictim(entries: []const DecisionPrefixCache.Entry) usize {
    var at: usize = 0;
    for (entries, 0..) |e, i| if (e.used < entries[at].used) {
        at = i;
    };
    return at;
}

/// Scores the next token of every prompt `prefix ++ suffixes[i]` at `cand_ids`: `out[i * K + j]` is prompt i's logit
/// for `cand_ids[j]`. A prefix (at least `MIN_CACHED_PREFIX` tokens) is kept as a snapshot; with none, the longest
/// cached prefix every suffix begins with serves them, and nothing new is kept. A prefix with images (`media_hash`
/// nonzero) brings their rows `vision_emb`, one per image token in it, and its M-RoPE table `[3 × prefix.len]`.
/// Returns the prefix tokens read from a snapshot instead of prefilled.
pub fn score(t: *Trunk, prefix: []const u32, suffixes: []const []const u32, cand_ids: []const u32, out: []f32, vision_emb: mlx.mlx_array, mrope_pos: ?[]const i32, mrope_delta: i32, media_hash: u64) !u64 {
    const k = cand_ids.len;
    if (suffixes.len == 0 or k == 0 or out.len != suffixes.len * k) return error.DecisionShape;
    if (prefix.len > 0 and prefix.len < MIN_CACHED_PREFIX) return error.DecisionShape;
    for (suffixes) |s| if (s.len == 0) return error.DecisionShape;
    const cfg = &t.config;
    const media: ?Media = if (media_hash != 0) blk: {
        const pos = mrope_pos orelse return error.DecisionShape;
        if (prefix.len == 0 or vision_emb.ctx == null or pos.len != 3 * prefix.len) return error.DecisionShape;
        const sh = mlx.getShape(vision_emb);
        if (sh.len != 3 or @as(usize, @intCast(sh[1])) != std.mem.countScalar(u32, prefix, cfg.image_token_id)) return error.DecisionShape;
        break :blk .{ .emb = vision_emb, .pos = pos, .delta = mrope_delta, .hash = media_hash };
    } else null;
    const a = t.allocator;
    const cache = &t.decision_cache;
    var owned: ?Snap = null;
    defer if (owned) |*s| s.deinit(t);
    var cached: usize = 0;
    // Tokens of each suffix a snapshot found for the suffixes themselves already covers.
    var skip: usize = 0;
    const snap: ?*const Snap = if (prefix.len > 0) blk: {
        if (cache.exact(prefix, media_hash)) |e| {
            cached = prefix.len;
            break :blk cache.touch(e);
        }
        // A cached prefix of this one is the start of its prefill: one with its images, or text before them.
        const first_image = std.mem.indexOfAny(u32, prefix, &.{ cfg.vision_start_token_id, cfg.image_token_id }) orelse prefix.len;
        const base = cache.longestPrefix(&.{prefix}, prefix.len - 1, media_hash, first_image);
        if (base) |b| cached = b.snap.tokens.len;
        const fresh = try prefill(t, prefix, if (base) |b| cache.touch(b) else null, media);
        if (prefix.len > MAX_CACHED_TOKENS) {
            owned = fresh;
            break :blk &owned.?;
        }
        var keep = fresh;
        errdefer keep.deinit(t);
        break :blk try cache.insert(t, keep);
    } else blk: {
        const e = cache.longestPrefix(suffixes, MAX_CACHED_TOKENS, 0, 0) orelse break :blk null;
        skip = e.snap.tokens.len;
        cached = skip;
        break :blk cache.touch(e);
    };

    const tails = try a.alloc(usize, suffixes.len);
    defer a.free(tails);
    for (suffixes, tails) |s, *tl| tl.* = @min(s.len - skip, ROW_MAX_TAIL);
    var waves = WaveIter{ .tails = tails };
    while (waves.next()) |w| {
        try runWave(t, snap, skip, suffixes[w.start..w.end], cand_ids, out[w.start * k .. w.end * k]);
        // Chat gets its turn between waves, as between a media job's steps.
        if (media_progress.genYield().*) |y| y.step(y.ctx);
    }
    return cached;
}

/// The prefix's state after `tokens`, prefilled from `base` (a cached prefix of them) or from nothing, with `media`'s
/// rows spliced at its image tokens.
fn prefill(t: *Trunk, tokens: []const u32, base: ?*const Snap, media: ?Media) !Snap {
    const a = t.allocator;
    const layers: u32 = @intCast(t.config.num_hidden_layers);
    var kv = try KVCache.initWithConfig(a, layers, KVQuantConfig.dense);
    defer kv.deinit();
    kv.reserve_tokens = tokens.len;
    const ssm = try freshEntries(a, layers);
    defer freeEntries(t, ssm);
    // The snapshot's own table, the one every forward from it reads.
    const pos: ?[]i32 = if (media) |m| try a.dupe(i32, m.pos) else null;
    errdefer if (pos) |p| freeTable(t, p);
    var offset: usize = 0;
    if (base) |b| {
        try restoreInto(t, &kv, ssm, b);
        offset = b.tokens.len;
    }
    var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &offset, .ssm_entries = ssm, .capture_hidden = null, .vision_embeddings = null };
    if (media) |m| {
        ctx.vision_embeddings = m.emb;
        ctx.vision_splice_offset = std.mem.countScalar(u32, tokens[0..offset], t.config.image_token_id);
        ctx.mrope_pos = pos;
        ctx.mrope_total = tokens.len;
        ctx.mrope_delta = m.delta;
    }
    try forwardAlone(t, &ctx, tokens[offset..], true);
    const owned_tokens = try a.dupe(u32, tokens);
    errdefer a.free(owned_tokens);
    var cps = [1]SSMCheckpoint{try checkpoint.captureSsmCheckpoint(a, ssm, tokens.len, t.s)};
    errdefer cps[0].deinit(a);
    // The checkpoint carries the QSA key history itself: a restore reads it as a view, never from the live slot.
    try qsa_checkpoint.attachQsaHistoryToLatest(&cps, ssm, t.s);
    return .{
        .tokens = owned_tokens,
        .kv = try kv.snapshot(),
        .ssm = cps[0],
        .media_hash = if (media) |m| m.hash else 0,
        .mrope_pos = pos,
        .mrope_delta = if (media) |m| m.delta else 0,
    };
}

/// `kv` and `ssm` stand where `snap` does: its KV shared by refcount, its key history a view of its bank.
fn restoreInto(t: *Trunk, kv: *KVCache, ssm: []SSMCacheEntry, snap: *const Snap) !void {
    try kv.restore(&snap.kv);
    try checkpoint.restoreSsmCheckpoint(ssm, &snap.ssm);
    try qsa_checkpoint.applyQsaHistoryAt(ssm, &snap.ssm, snap.tokens.len, t.s, false);
}

/// `ids` forwarded through `ctx` in `PREFILL_CHUNK` pieces with no head, each piece's state evaluated before the next.
/// `yields` gives chat its turn between pieces (a long prefix runs for seconds).
fn forwardAlone(t: *Trunk, ctx: *ForwardCtx, ids: []const u32, yields: bool) !void {
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = false;
    var at: usize = 0;
    while (at < ids.len) {
        const len = @min(PREFILL_CHUNK, ids.len - at);
        const piece = ids[at..][0..len];
        const arr = tokenRow(piece);
        defer _ = mlx.mlx_array_free(arr);
        const mixed = try t.forwardQwen4With(ctx, arr);
        _ = mlx.mlx_array_free(mixed);
        try evalState(ctx.cache, ctx.ssm_entries.?);
        // The next piece's image tokens take the rows after this piece's.
        if (ctx.vision_embeddings != null) ctx.vision_splice_offset += std.mem.countScalar(u32, piece, t.config.image_token_id);
        at += len;
        if (yields and at < ids.len) if (media_progress.genYield().*) |y| y.step(y.ctx);
    }
}

/// `ids` as the `[1, len]` int32 row the trunk embeds (a copy).
fn tokenRow(ids: []const u32) mlx.mlx_array {
    return mlx.mlx_array_new_data(@ptrCast(ids.ptr), &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
}

/// One sync for the KV and recurrent state a prefill left: the next piece starts from evaluated buffers.
fn evalState(kv: *const KVCache, ssm: []const SSMCacheEntry) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (kv.entries) |e| if (e.initialized) {
        inline for (.{ e.keys, e.values }) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        };
    };
    for (ssm) |e| inline for (.{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |arr| if (arr.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, arr);
    };
    try mlx.check(mlx.mlx_eval(vec));
}

fn freshEntries(a: std.mem.Allocator, layers: u32) ![]SSMCacheEntry {
    const ssm = try a.alloc(SSMCacheEntry, layers);
    const gen = nextSsmMemberGen();
    for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
    return ssm;
}

fn freeEntries(t: *Trunk, ssm: []SSMCacheEntry) void {
    t.ssmGroupDrop(ssm);
    for (ssm) |*e| {
        ssmFreeSpecCapture(e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    }
    t.allocator.free(ssm);
}

/// One prompt of a wave: its own caches, from the prefix's snapshot when there is one. Its KV reads the prefix in
/// place (a read-only split segment from the first row on) and keeps only its own rows.
const Branch = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    offset: usize,
    ctx: ForwardCtx = undefined,

    fn init(t: *Trunk, snap: ?*const Snap) !Branch {
        const a = t.allocator;
        const layers: u32 = @intCast(t.config.num_hidden_layers);
        var kv = try KVCache.initWithConfig(a, layers, KVQuantConfig.dense);
        errdefer kv.deinit();
        kv.split_prefix_enabled = true;
        kv.min_split_prefix = 1;
        const ssm = try freshEntries(a, layers);
        errdefer freeEntries(t, ssm);
        if (snap) |s| try restoreInto(t, &kv, ssm, s);
        return .{ .kv = kv, .ssm = ssm, .offset = if (snap) |s| s.tokens.len else 0 };
    }

    fn deinit(b: *Branch, t: *Trunk) void {
        freeEntries(t, b.ssm);
        b.kv.deinit();
    }
};

/// `rows` past their first `skip` tokens, from `snap`, in one batched forward (each lead past `ROW_MAX_TAIL`
/// prefilled alone first), their candidate logits read in one sync. Past a prefix with images, a row's positions
/// follow its table's delta, and its pooled QSA keys over the prefix the table itself.
fn runWave(t: *Trunk, snap: ?*const Snap, skip: usize, rows: []const []const u32, cand_ids: []const u32, out: []f32) !void {
    const n = rows.len;
    const branches = try t.allocator.alloc(Branch, n);
    defer t.allocator.free(branches);
    var made: usize = 0;
    defer for (branches[0..made]) |*b| b.deinit(t);
    for (branches) |*b| {
        b.* = try Branch.init(t, snap);
        made += 1;
        b.ctx = .{ .cache = &b.kv, .moe_seq_offset = &b.offset, .ssm_entries = b.ssm, .capture_hidden = null, .vision_embeddings = null };
        if (snap) |s| if (s.mrope_pos) |p| {
            b.ctx.mrope_pos = p;
            b.ctx.mrope_total = s.tokens.len;
            b.ctx.mrope_delta = s.mrope_delta;
        };
    }
    var toks: [WAVE_MAX_ROWS]mlx.mlx_array = undefined;
    var ptrs: [WAVE_MAX_ROWS]*ForwardCtx = undefined;
    var built: usize = 0;
    defer for (toks[0..built]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    for (rows, branches, 0..) |row, *b, i| {
        const tail_at = row.len - @min(row.len - skip, ROW_MAX_TAIL);
        try forwardAlone(t, &b.ctx, row[skip..tail_at], false);
        toks[i] = tokenRow(row[tail_at..]);
        built += 1;
        ptrs[i] = &b.ctx;
    }
    const logits = try t.forwardQwen4PrefillRowsLogits(toks[0..n], ptrs[0..n], cand_ids);
    defer _ = mlx.mlx_array_free(logits);
    var f32s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32s);
    try mlx.check(mlx.mlx_astype(&f32s, logits, .float32, t.s));
    try mlx.check(mlx.mlx_array_eval(f32s));
    const data = mlx.mlx_array_data_float32(f32s) orelse return error.DecisionLogitsUnreadable;
    @memcpy(out, data[0..out.len]);
}

/// The waves of rows whose tails are `tails`, in order: each at most `WAVE_MAX_ROWS` rows and `WAVE_MAX_TOKENS` tokens
/// (a row alone may carry up to `ROW_MAX_TAIL`, which the tails already respect).
const WaveIter = struct {
    tails: []const usize,
    at: usize = 0,

    const Wave = struct { start: usize, end: usize };

    fn next(self: *WaveIter) ?Wave {
        if (self.at >= self.tails.len) return null;
        const start = self.at;
        var tokens: usize = 0;
        while (self.at < self.tails.len and self.at - start < WAVE_MAX_ROWS) : (self.at += 1) {
            if (self.at > start and tokens + self.tails[self.at] > WAVE_MAX_TOKENS) break;
            tokens += self.tails[self.at];
        }
        return .{ .start = start, .end = self.at };
    }
};

// ── tests ──

const testing = std.testing;

test "qwen4 decision waves: rows split at 64 rows or 8192 tokens, in order, every row in exactly one wave" {
    var short: [130]usize = @splat(40);
    var it = WaveIter{ .tails = &short };
    try testing.expectEqual(WaveIter.Wave{ .start = 0, .end = 64 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 64, .end = 128 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 128, .end = 130 }, it.next().?);
    try testing.expect(it.next() == null);

    // Long tails close a wave on tokens: 4 x 2048 fill one, the fifth starts the next.
    const long = [_]usize{ 2048, 2048, 2048, 2048, 2048, 100 };
    it = .{ .tails = &long };
    try testing.expectEqual(WaveIter.Wave{ .start = 0, .end = 4 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 4, .end = 6 }, it.next().?);
    try testing.expect(it.next() == null);
}

test "qwen4 decision cache: the least recently used entry is the one evicted" {
    var entries: [3]DecisionPrefixCache.Entry = undefined;
    for (&entries, [_]u64{ 5, 2, 9 }) |*e, used| e.used = used;
    try testing.expectEqual(@as(usize, 1), lruVictim(&entries));
    entries[1].used = 11;
    try testing.expectEqual(@as(usize, 0), lruVictim(&entries));
}

test "qwen4 decision cache: a prompt is served by the longest entry it begins with and runs past" {
    var cache: DecisionPrefixCache = .{};
    defer cache.entries.deinit(testing.allocator);
    var short = [_]u32{ 1, 2 };
    var long = [_]u32{ 1, 2, 3, 4 };
    var other = [_]u32{ 9, 9, 9 };
    for ([_][]u32{ &short, &long, &other }) |toks| try cache.entries.append(testing.allocator, .{ .snap = .{ .tokens = toks, .kv = undefined, .ssm = undefined }, .used = 0 });
    const a = [_]u32{ 1, 2, 3, 4, 5 };
    const b = [_]u32{ 1, 2, 3, 4, 6, 7 };
    try testing.expectEqual(@as(usize, 4), cache.longestPrefix(&.{ &a, &b }, 100, 0, 0).?.snap.tokens.len);
    // A prompt must keep a token past the prefix; the limit caps the match.
    const c = [_]u32{ 1, 2, 3, 4 };
    try testing.expectEqual(@as(usize, 2), cache.longestPrefix(&.{ &a, &c }, 100, 0, 0).?.snap.tokens.len);
    try testing.expectEqual(@as(usize, 2), cache.longestPrefix(&.{&a}, 3, 0, 0).?.snap.tokens.len);
    const d = [_]u32{ 7, 1, 2 };
    try testing.expect(cache.longestPrefix(&.{ &a, &d }, 100, 0, 0) == null);
    try testing.expectEqual(@as(usize, 3), cache.exact(&other, 0).?.snap.tokens.len);
}

test "qwen4 decision cache: a prefix with images serves only its own images; a text one only up to the first image" {
    // Image rows are spliced by position, so the token ids alone cannot tell two image sets apart.
    const VS = 900;
    const IMG = 901;
    const VE = 902;
    var cache: DecisionPrefixCache = .{};
    defer cache.entries.deinit(testing.allocator);
    var header = [_]u32{ 1, 2, 3 };
    var with_a = [_]u32{ 1, 2, 3, VS, IMG, IMG, VE, 7 };
    var with_b = with_a;
    for ([_][]u32{ &header, &with_a, &with_b }, [_]u64{ 0, 0xa1, 0xb1 }) |toks, hash|
        try cache.entries.append(testing.allocator, .{ .snap = .{ .tokens = toks, .kv = undefined, .ssm = undefined, .media_hash = hash }, .used = 0 });

    // The same ids under another image set, or as text, are no match.
    try testing.expectEqual(@as(u64, 0xa1), cache.exact(&with_a, 0xa1).?.snap.media_hash);
    try testing.expectEqual(@as(u64, 0xb1), cache.exact(&with_a, 0xb1).?.snap.media_hash);
    try testing.expect(cache.exact(&with_a, 0xc1) == null);
    try testing.expect(cache.exact(&with_a, 0) == null);

    const prompt = [_]u32{ 1, 2, 3, VS, IMG, IMG, VE, 7, 8, 9 };
    try testing.expectEqual(@as(u64, 0xb1), cache.longestPrefix(&.{&prompt}, 100, 0xb1, 3).?.snap.media_hash);
    // Other images: only the text before the first image is shared.
    const text = cache.longestPrefix(&.{&prompt}, 100, 0xc1, 3).?;
    try testing.expectEqual(@as(u64, 0), text.snap.media_hash);
    try testing.expectEqual(@as(usize, 3), text.snap.tokens.len);
    try testing.expect(cache.longestPrefix(&.{&prompt}, 100, 0xc1, 2) == null);
    // A text prompt with the same ids never reads an image entry.
    try testing.expectEqual(@as(usize, 3), cache.longestPrefix(&.{&prompt}, 100, 0, 0).?.snap.tokens.len);
}
