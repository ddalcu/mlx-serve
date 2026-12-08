//! Compare warm Engram reads of one real prompt with the forward and other readers stopped.
const std = @import("std");
const eg = @import("../engram.zig");
const read = @import("engram_read.zig");
const seq = @import("seq_split.zig");
const env = @import("../../../env.zig");
const crt = @import("../../../sdk/util/crt.zig");

const a = std.heap.c_allocator;
const tokens = 16384;
const span = 256;
const arms = [_][:0]const u8{
    "off",         "layer/1", "layer/8",  "layer/32", "layer/64", "layer/128",
    "mmap/1",      "mmap/8",  "mmap/32",  "mmap/64",  "mmap/128", "willneed/8",
    "willneed/32", "pages/8", "pages/32", "pages/64",
};

pub fn run(half_order: bool) !void {
    const count = env.span(.DSV41_BENCH_ENGRAM_READ) orelse return error.SkipZigTest;
    const reps = try std.fmt.parseInt(usize, count, 10);
    if (reps == 0) return error.SkipZigTest;
    const dir = env.span(.DSV41_BENCH_ENGRAM) orelse return error.ModelDirectoryRequired;
    const prompt = env.span(.DSV41_PREFILL_TEXT) orelse return error.PromptFileRequired;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try @import("../../../sdk/testing/pack_config.zig").packConfig(@import("../config.zig"), io, dir);
    if (cfg.dsv41_n_engram_layers != 2 or cfg.dsv41_engram_layers[0] != 1 or cfg.dsv41_engram_layers[1] != 14) return error.ExpectedEngramLayers1And14;
    const map = try eg.loadTokenMap(a, dir, cfg.vocab_size, cfg.dsv41_engram_compressed_vocab);
    defer a.free(map);
    if (cfg.dsv41_engram_pad_id >= map.len) return error.EngramTokenMap;
    const hs = try eg.Hash.init(&cfg, map[cfg.dsv41_engram_pad_id]);
    var tokenizer = try @import("../../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, a, dir);
    defer tokenizer.deinit();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, prompt, a, .limited(64 << 20));
    defer a.free(text);
    const ids = try tokenizer.encode(a, text);
    defer a.free(ids);
    if (ids.len < tokens) return error.Need16384PromptTokens;
    for (ids[0..tokens]) |*id| id.* = if (id.* < map.len) map[id.*] else 0;
    const refs = try a.alloc(u32, tokens * hs.cols() * hs.n_layers);
    defer a.free(refs);
    hs.rows(&.{}, ids[0..tokens], refs);

    const scale_mode = env.span(.MLX_SERVE_DSV41_ENGRAM_RESIDENT_SCALES) orelse return error.SelectResidentScalesArm;
    const resident = std.mem.eql(u8, scale_mode, "1");
    if (!resident and !std.mem.eql(u8, scale_mode, "0")) return error.SelectResidentScalesArm;
    var tables: [2]eg.Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, 0..) |*t, l| {
        t.* = try eg.Table.open(a, dir, l, cfg.dsv41_engram_layers[l], cfg.dsv41_engram_rows[l], cfg.dsv41_engram_head_dim);
        opened += 1;
        t.openCodes();
        if (resident) try t.keepScales();
    }
    std.debug.print("[eg2] prompt={s} prompt_tokens={d} resident_scale_bytes={d}\n", .{ prompt, ids.len, tables[0].scales.len + tables[1].scales.len });
    if (half_order) {
        const saved = try a.dupe(u32, refs);
        defer a.free(saved);
        for (0..2) |rank| {
            @memcpy(refs, saved);
            const owned = seq.halfEngramIds(refs, hs.cols() * 2, tokens, span, tokens / 2, rank);
            try compareOrder(&tables, owned, hs.cols(), reps, @intCast(rank));
        }
        return;
    }
    try compare(&.{ &tables[0], &tables[1] }, refs, hs.cols(), reps, "full");
    const rank0 = seq.halfEngramIds(refs, hs.cols() * 2, tokens, span, tokens / 2, 0);
    try compare(&.{ &tables[0], &tables[1] }, rank0, hs.cols(), reps, "rank0");
}

/// Time each deadline on identical hashes. The mapping starts fresh for each rank.
pub fn compareOrder(tables: *[2]eg.Table, refs: []const u32, nc: usize, reps: usize, rank: u32) !void {
    const shape = if (rank == 0) "rank0" else "rank1";
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const diag = env.override(.MLX_SERVE_DIAG, "dsv41-engram-trace");
    defer diag.restore();
    tables[0].mapFirstCodes();
    defer if (tables[0].first_mapping) |m| {
        m.close();
        tables[0].first_mapping = null;
    };
    const lead = (refs.len / (nc * tables.len)) / 2 / span;
    var digest: ?u64 = null;
    const variants = [_]eg.ReadOrder{ .off, .half, .@"half-map" };
    for (0..reps + 1) |r| for (0..variants.len) |i| {
        const variant = variants[(i + r % variants.len) % variants.len];
        const order = env.override(.MLX_SERVE_DSV41_EG_ORDER, @tagName(variant));
        defer order.restore();
        const got = try measure(&.{ &tables[0], &tables[1] }, refs, nc, shape, "layer/1", r, lead, rank);
        if (digest) |want| if (got.digest != want) return error.EngramRowsDiffer;
        digest = got.digest;
        if (r != 0 and (got.order != variant or !got.engaged)) return error.EngramReaderNotEngaged;
        std.debug.print("[eg3] shape={s} rep={d} order={s} a_ready_ms={d} b_ready_ms={d} digest={x}\n", .{
            shape, r, @tagName(got.order), got.lead_ms, got.layer1_ms, got.digest,
        });
    };
}

pub fn compare(tables: []const *const eg.Table, refs: []const u32, nc: usize, reps: usize, shape: []const u8) !void {
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const diag = env.override(.MLX_SERVE_DIAG, "dsv41-engram-trace");
    defer diag.restore();
    const order = env.override(.MLX_SERVE_DSV41_EG_ORDER, "off");
    defer order.restore();
    const warmup = try measure(tables, refs, nc, shape, "off", 0, 1, 0);
    const ready = try a.alloc(i64, try std.math.mul(usize, reps, arms.len));
    defer a.free(ready);
    var engaged: [arms.len]bool = @splat(true);
    for (0..reps) |r| for (0..arms.len) |i| {
        const k = if (r % 2 == 0) i else arms.len - i - 1;
        const got = try measure(tables, refs, nc, shape, arms[k], r + 1, 1, 0);
        if (got.digest != warmup.digest) return error.EngramRowsDiffer;
        ready[k * reps + r] = got.layer1_ms;
        engaged[k] = engaged[k] and got.engaged;
    };
    var best: usize = 0;
    var best_ms: f64 = std.math.inf(f64);
    for (arms, 0..) |arm, k| {
        if (!engaged[k]) continue;
        const times = ready[k * reps ..][0..reps];
        std.mem.sort(i64, times, {}, std.sort.asc(i64));
        const med = @as(f64, @floatFromInt(times[(reps - 1) / 2] + times[reps / 2])) / 2;
        std.debug.print("[eg2] shape={s} arm={s} layer1_median_ms={d:.1} min_ms={d} max_ms={d} reps={d}\n", .{ shape, arm, med, times[0], times[reps - 1], reps });
        if (med < best_ms) {
            best = k;
            best_ms = med;
        }
    }
    std.debug.print("[eg2] shape={s} fastest_layer1={s} median_ms={d:.1}\n", .{ shape, arms[best], best_ms });
}

const Sample = struct { digest: u64, layer1_ms: i64, lead_ms: i64, engaged: bool, order: eg.ReadOrder };
fn measure(tables: []const *const eg.Table, refs: []const u32, nc: usize, shape: []const u8, arm: [:0]const u8, rep: usize, lead_spans: usize, rank: u32) !Sample {
    const setting = env.override(.MLX_SERVE_DSV41_EG_READ, arm);
    defer setting.restore();
    const len = refs.len / (nc * tables.len);
    const start = crt.monotonicMs();
    const pf = try eg.Prefetch.start(a, tables, &.{.{ .at = 0, .len = len, .ids = refs, .first = true, .prompt_rank = rank, .lead_spans = lead_spans }}, nc, span);
    defer pf.finish();
    pf.thread.?.join();
    pf.thread = null;
    // Hash and free after the worker finishes, outside all reported times.
    var hash = std.hash.Wyhash.init(41);
    var engaged = true;
    for (tables, 0..) |t, l| {
        const stats = pf.grids[0].stats[l];
        const ms = stats.read_ms orelse return error.EngramTraceRequired;
        const secs = @as(f64, @floatFromInt(@max(1, ms))) * 0.001;
        const rows: f64 = @floatFromInt(len * nc);
        const row_bytes = t.wlen + t.slen + if (t.mode == .affine) t.slen else 0;
        std.debug.print("[eg2] shape={s} tokens={d} rep={d} requested={s} effective={s} layer={d} refs={d} distinct={d} hits={d} ready_ms={d} table_ms={d} prepare_ms={d} lookup_ms={d} rows/s={d:.0} output_GB/s={d:.3}\n", .{
            shape,                     len, rep,              arm,             @tagName(stats.method), if (l == 0) @as(usize, 1) else 14,                      len * nc, stats.distinct, stats.hits,
            stats.finished_ms - start, ms,  stats.prepare_ms, stats.lookup_ms, rows / secs,            rows * @as(f64, @floatFromInt(row_bytes)) / secs / 1e9,
        });
        const expected = if (stats.order == .@"half-map") read.Method.mmap else read.Options.parse(arm).method;
        engaged = engaged and expected == stats.method;
        for (0..(len + span - 1) / span) |k| {
            const raw = try pf.take(0, l, k);
            defer raw.deinit(a);
            hash.update(raw.w);
            hash.update(raw.s);
            hash.update(raw.b);
        }
    }
    const first = pf.grids[0].stats[0];
    return .{ .digest = hash.final(), .layer1_ms = first.finished_ms - start, .lead_ms = first.lead_ready_ms - start, .engaged = engaged, .order = first.order };
}
