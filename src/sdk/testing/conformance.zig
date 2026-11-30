//! The conformance suite: what every plugin table holds, run on each registered plugin and template in `zig build
//! test` (from the generated registry) and on an outside plugin's dylib (`mlx-serve plugin check`, a `Subject` from
//! its manifest). MLX-free by construction for claims and parse (the build checks each `config.zig`'s imports);
//! `expectExactness` runs a plugin's declared exactness contracts on an engine serving it.

const std = @import("std");
const env = @import("../../env.zig");
const common = @import("../../abi/common.zig");
const model_abi = @import("../../abi/plugin.zig");
const media_abi = @import("../../abi/media.zig");
const quant_abi = @import("../../abi/quant.zig");
const engine_abi = @import("../../abi/engine.zig");
const exactness = @import("../../abi/exactness_test.zig");
const sdk_plugin = @import("../plugin.zig");
const fixture = @import("fixture.zig");
const test_cache = @import("cache_ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const resident_weights = @import("../weights/resident.zig");
const kit_alloc = @import("../bill/alloc.zig");
const kit_resident = @import("../bill/resident.zig");
const load_price = @import("../bill/load.zig");
const run_mod = @import("../bases/run.zig");
const Resident = resident_weights.Resident;
const loadWeightsOpt = @import("../weights/load.zig").loadWeightsOpt;
const streamed = @import("../weights/streamed.zig");
const KVCache = @import("../kv/cache.zig").KVCache;
const accounts = @import("../../mlx/accounts.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;
const Str = common.Str;
const Verdict = common.Verdict;
const Array = common.Array;
const Claim = common.Claim;

/// Every template and registered plugin of the generated registry `R`, then one claimant per fixture pack.
pub fn expectRegistry(comptime R: type) !void {
    inline for (R.templates) |M| try expectPlugin(M);
    inline for (R.plugins) |M| try expectPlugin(M);
    try expectOneClaimant(&R.entries, &R.model_configs);
}

/// A split test registry's slice of conformance: every plugin (and template, when declared) in `R`, plus the
/// fixture-pack claimant check when `R` supplies `claimant_entries` and `model_configs`.
pub fn expectRegistrySlice(comptime R: type) !void {
    if (@hasDecl(R, "templates")) inline for (R.templates) |M| try expectPlugin(M);
    inline for (R.plugins) |M| try expectPlugin(M);
    if (@hasDecl(R, "claimant_entries")) try expectOneClaimant(&R.claimant_entries, &R.model_configs);
}

/// A plugin as the suite sees it: a built-in from its root (`subjectOf`) or an outside one from its dylib's manifest.
pub const Subject = struct {
    name: []const u8,
    /// The `model_type`s it declares.
    claims: []const []const u8 = &.{},
    table: Table,
    fixture: fixture.Fixture,

    pub const Table = union(sdk_plugin.Kind) {
        model: *const model_abi.ModelTable,
        media: *const media_abi.MediaTable,
        quant: *const quant_abi.QuantTable,
        engine: *const engine_abi.Engine,
    };
};

/// Plugin root `M` as a subject; its fixture is built in `a`.
pub fn subjectOf(comptime M: type, a: Allocator) !Subject {
    return .{
        .name = M.plugin.name,
        .claims = M.plugin.claims,
        .table = @unionInit(Subject.Table, @tagName(M.plugin.kind), &M.table),
        .fixture = try M.conformanceFixture(a),
    };
}

pub fn expectPlugin(comptime M: type) !void {
    if (@import("media_pack.zig").ramShort(M)) return;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectSubject(testing.io, arena.allocator(), try subjectOf(M, arena.allocator()));
}

/// The suite on one subject; `a` should be an arena (the suite frees nothing it allocates in it).
pub fn expectSubject(io: std.Io, a: Allocator, s: Subject) !void {
    // An error an earlier test left latched would fail this plugin's job; drop it, saying whose it was not.
    var buf: [512]u8 = undefined;
    if (mlx.takeError(&buf)) |stale| std.debug.print("conformance: plugin {s}: dropped an earlier test's MLX error ({s})\n", .{ s.name, stale });
    switch (s.table) {
        .model => |t| try expectModel(io, a, s, t),
        .media => |t| try expectMedia(io, a, s, t),
        .quant => |t| try expectQuant(s, t),
        .engine => |t| try expectEngine(io, a, s, t),
    }
}

/// An engine plugin on its fixture staged on disk: it probes and opens it on its own thread (an outside engine never
/// calls MLX), serves one request (prefilled, tokens, one `finished`) and closes. The full engine contract
/// (`abi/contract_test.zig`) runs on the kit's example engine in `zig build test`.
fn expectEngine(io: std.Io, a: Allocator, s: Subject, t: *const engine_abi.Engine) !void {
    if (t.size != @sizeOf(engine_abi.Engine) or t.version != engine_abi.version) return fail(s.name, "table size or version is not this ABI's", .{});
    var staged = try Staged.init(io, a, s.fixture);
    defer staged.deinit();
    const cfg = s.fixture.file("config.json") orelse "";
    var v: Verdict = .{};
    if (!t.probe(.of(staged.path), .of(cfg), &v)) return fail(s.name, "does not probe its own fixture", v.why);
    var run: EngineRun = .{};
    const host: engine_abi.Host = .{ .ctx = &run, .log = EngineRun.log, .wake = EngineRun.wake };
    const o: engine_abi.Open = .{ .model_dir = .of(staged.path), .model_type = .{}, .config_json = .of(cfg), .context = 0, .max_concurrent = 1, .memory_budget = 1 << 30, .settings_json = .{}, .options_json = .{}, .host = &host };
    var info: engine_abi.Info = .{ .name = .{}, .version = .{}, .caps = .{}, .threading = .host_gpu_thread, .context_window = 0, .max_concurrent = 0, .embedding_dims = 0, .eos = .{}, .startup = .{} };
    const e = t.open(&o, &info, &v) orelse return fail(s.name, "does not open its own fixture", v.why);
    defer t.close(e);
    if (info.size != @sizeOf(engine_abi.Info) or info.name.len == 0 or info.context_window == 0 or info.max_concurrent == 0) return fail(s.name, "info lacks its size, name, window or concurrency", .{});
    if (info.threading != .own_thread or t.step != null) return fail(s.name, "an outside engine runs its own runtime on its own thread (`Threading.own_thread`, no `step`)", .{});
    const prompt = [_]u32{ 1, 2, 3 };
    const r: engine_abi.Request = .{ .prompt = .of(&prompt), .max_tokens = 4 };
    const sv = t.submit(e, 1, &r, .{ .ctx = &run, .event = EngineRun.event });
    if (!sv.isOk()) return fail(s.name, "refuses a plain request", sv.why);
    var waited: u32 = 0;
    while (run.finished.load(.acquire) == 0) : (waited += 1) {
        if (waited == 30_000) return fail(s.name, "a plain request never finished", .{});
        io.sleep(.fromMilliseconds(1), .awake) catch {};
    }
    if (run.bad.load(.acquire)) return fail(s.name, "a request's events are out of order (prefilled, tokens, one finished)", .{});
    if (run.reason != .length or run.tokens.load(.acquire) != 4) return fail(s.name, "a plain request does not run to its max_tokens", .{});
}

/// What one request's events looked like, recorded on the engine's thread.
const EngineRun = struct {
    prefilled: std.atomic.Value(u32) = .init(0),
    tokens: std.atomic.Value(u32) = .init(0),
    finished: std.atomic.Value(u32) = .init(0),
    bad: std.atomic.Value(bool) = .init(false),
    reason: @FieldType(engine_abi.Event, "reason") = .stop,

    fn log(_: *anyopaque, _: u8, _: Str) callconv(.c) void {}
    fn wake(_: *anyopaque) callconv(.c) void {}
    fn event(ctx: *anyopaque, id: u64, ev: *const engine_abi.Event) callconv(.c) engine_abi.Action {
        const r: *EngineRun = @ptrCast(@alignCast(ctx));
        if (id != 1 or ev.size < @sizeOf(engine_abi.Event) or r.finished.load(.acquire) > 0) r.bad.store(true, .release);
        switch (ev.kind) {
            .prefilled => if (r.prefilled.fetchAdd(1, .acq_rel) > 0 or r.tokens.load(.acquire) > 0) r.bad.store(true, .release),
            .tokens => {
                if (r.prefilled.load(.acquire) == 0 or ev.tokens.len == 0) r.bad.store(true, .release);
                _ = r.tokens.fetchAdd(@intCast(ev.tokens.len), .acq_rel);
            },
            .audio => r.bad.store(true, .release),
            .finished => {
                r.reason = ev.reason;
                _ = r.finished.fetchAdd(1, .release);
            },
        }
        return .go;
    }
};

/// A prompt token of the suite's runs: `1 + 7i mod (vocab - 1)`, never 0 and never past the last id. A vocabulary under
/// 2 has no such token.
pub fn tokenAt(i: u64, vocab: u32) u32 {
    std.debug.assert(vocab >= 2);
    return @intCast(i * 7 % (vocab - 1) + 1);
}

test "tokenAt: every token is an id of the vocabulary and none is 0" {
    for ([_]u32{ 2, 7, 8, 64, 151_936 }) |v| {
        var i: u64 = 0;
        while (i < 3 * v) : (i += 1) {
            const t = tokenAt(i, v);
            try testing.expect(t >= 1 and t < v);
        }
    }
}

fn fail(name: []const u8, comptime what: []const u8, why: Str) error{Conformance} {
    std.debug.print("conformance: plugin {s}: " ++ what ++ " ({s})\n", .{ name, why.slice() });
    return error.Conformance;
}

fn expectOk(name: []const u8, comptime what: []const u8, v: Verdict) !void {
    if (v.isOk()) return;
    var buf: [512]u8 = undefined;
    if (mlx.takeError(&buf)) |text| std.debug.print("conformance: plugin {s}: latched MLX error: {s}\n", .{ name, text });
    return fail(name, what, v.why);
}

fn expectHead(s: Subject, comptime T: type, version: u32, t: *const T) !void {
    if (t.size != @sizeOf(T) or t.version != version) return fail(s.name, "table size or version is not this ABI's", .{});
    if (!std.mem.eql(u8, t.name.slice(), s.name)) return fail(s.name, "table name differs from its declaration", t.name);
}

/// A plugin's fixture staged on disk under `$TMPDIR` (MLX loads by path) and as a `PackDir` over the same files.
const Staged = struct {
    io: std.Io,
    path: []const u8,
    dir: common.PackDir,

    fn init(io: std.Io, a: Allocator, fx: fixture.Fixture) !Staged {
        var rnd: [8]u8 = undefined;
        io.random(&rnd);
        const base = std.mem.trimEnd(u8, if (env.get(.TMPDIR)) |t| std.mem.span(t) else "/tmp", "/");
        const path = try std.fmt.allocPrint(a, "{s}/mlx-serve-conformance-{x}", .{ base, std.mem.readInt(u64, &rnd, .little) });
        var dir = try std.Io.Dir.cwd().createDirPathOpen(io, path, .{});
        defer dir.close(io);
        errdefer std.Io.Dir.cwd().deleteTree(io, path) catch {};
        for (fx.files) |f| {
            if (std.fs.path.dirname(f.name)) |d| try dir.createDirPath(io, d);
            try dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        }
        const mem = try a.create(fixture.MemDir);
        mem.* = .{ .files = fx.files };
        return .{ .io = io, .path = path, .dir = mem.packDir() };
    }
    fn deinit(self: *Staged) void {
        std.Io.Dir.cwd().deleteTree(self.io, self.path) catch {};
    }
};

/// A model plugin's fixture, parsed (full) and loaded on the CPU stream. For the suite and plugin tests (`Pack`).
pub const Loaded = struct {
    name: []const u8,
    table: *const model_abi.ModelTable,
    staged: Staged,
    stream: mlx.mlx_stream,
    parsed: model_abi.Parsed = .{},
    model: *anyopaque = undefined,
    /// The map's zeroed experts (`Opts.zero_experts`), held to ask whether anything evaluated them.
    zeroed: std.ArrayList(mlx.mlx_array) = .empty,
    /// The kind of the stream the load runs on (`LoadCtx.stream_kind`); the price check bills at it.
    kind: model_abi.StreamKind = .cpu,
    /// MLX active memory before the fixture's weights loaded, on the GPU stream (0 elsewhere).
    active_before_load: usize = 0,
    /// The load's peak in an account of its own, on the GPU stream (0 elsewhere): the tensors read, the plugin's load
    /// and the map freed at its end, as the engine's load runs.
    load_peak: u64 = 0,

    pub const Opts = struct {
        /// The load's settings (`LoadCtx.settings_json`, the parse's too).
        settings: []const u8 = "",
        /// The fixture's routed experts affine 8-bit on disk (`quantizeExperts`).
        quantize_experts: bool = false,
        /// The engine's map holds those experts zeroed: only a load that reads them from the pack serves them.
        zero_experts: bool = false,
        /// On the GPU stream (the stream's reads land behind Metal events), not the CPU's.
        gpu: bool = false,
        /// The `Host` table the load is handed (`LoadCtx.host`); null = none, as a test host has.
        host: ?*const @import("../../abi/host.zig").Host = null,
    };

    pub fn open(io: std.Io, a: Allocator, name: []const u8, table: *const model_abi.ModelTable, fx: fixture.Fixture) !Loaded {
        return openWith(io, a, name, table, fx, .{});
    }

    pub fn openWith(io: std.Io, a: Allocator, name: []const u8, table: *const model_abi.ModelTable, fx: fixture.Fixture, opts: Opts) !Loaded {
        const cfg = fx.file("config.json") orelse return error.FixtureWithoutConfig;
        var self: Loaded = .{ .name = name, .table = table, .staged = try Staged.init(io, a, fx), .stream = if (opts.gpu) mlx.mlx_default_gpu_stream_new() else mlx.mlx_default_cpu_stream_new(), .kind = if (opts.gpu) .gpu else .cpu };
        errdefer {
            _ = mlx.mlx_stream_free(self.stream);
            self.staged.deinit();
        }
        if (opts.quantize_experts) try quantizeExperts(io, a, self.staged.path, fx);
        if (opts.gpu) {
            // An empty buffer cache: every buffer the load keeps is a fresh one, at MLX's allocation size.
            _ = mlx.mlx_clear_cache();
            _ = mlx.mlx_get_active_memory(&self.active_before_load);
        }
        try expectOk(name, "parse of its fixture", table.parse(&self.staged.dir, .of(cfg), .of(opts.settings), null, false, &self.parsed));
        errdefer table.free_parsed(&self.parsed);
        // The engine's loader reads the fixture's tensors, as it does for a served pack.
        // The towers its parse declares load too, as a served load keeps them.
        const caps = self.parsed.caps;
        if (opts.gpu) {
            _ = accounts.close(load_account, accounts.unscoped);
            accounts.mlx_account_reset_peak(load_account);
        }
        const prev_account = if (opts.gpu) accounts.enter(load_account) else 0;
        // Its bytes go back to the scope the load ran in.
        defer if (opts.gpu) {
            accounts.leave(prev_account);
            _ = accounts.close(load_account, prev_account);
        };
        var weights = Resident.adopt(try loadWeightsOpt(io, std.heap.c_allocator, self.staged.path, .{ .vision = caps.images or caps.video or caps.audio, .audio_tower = caps.audio }));
        var weights_live = true;
        defer if (weights_live) weights.deinit();
        if (opts.zero_experts) {
            var it = weights.weights.map.iterator();
            while (it.next()) |e| if (streamed.expertTensor(e.key_ptr.*)) {
                var z = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&z, mlx.mlx_array_shape(e.value_ptr.*), mlx.mlx_array_ndim(e.value_ptr.*), mlx.mlx_array_dtype(e.value_ptr.*), self.stream));
                _ = mlx.mlx_array_free(e.value_ptr.*);
                e.value_ptr.* = z;
                var held = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&held, z));
                try self.zeroed.append(std.heap.c_allocator, held);
            };
        }
        const src = weights.source();
        var why: Verdict = .{};
        self.model = table.load(&.{ .model_dir = .of(self.staged.path), .dir = &self.staged.dir, .parsed = &self.parsed, .settings_json = .of(opts.settings), .stream = .{ .ctx = self.stream.ctx }, .weights = &src, .host = opts.host, .stream_kind = self.kind }, &why) orelse {
            // A plugin whose kernels this device cannot run says so by name; the suite has nothing to check here.
            if (why.code == .unsupported) return error.UnsupportedOnThisDevice;
            return fail(name, "load of its fixture", why.why);
        };
        weights.deinit();
        weights_live = false;
        if (opts.gpu) {
            _ = mlx.mlx_synchronize(self.stream);
            self.load_peak = accounts.mlx_account_stat_of(load_account).peak;
        }
        return self;
    }
    pub fn close(self: *Loaded) void {
        // Work still queued on the stream reads the staged files' mappings: a removed file is a SIGBUS there.
        _ = mlx.mlx_synchronize(self.stream);
        self.table.unload(self.model);
        self.table.free_parsed(&self.parsed);
        for (self.zeroed.items) |z| _ = mlx.mlx_array_free(z);
        self.zeroed.deinit(std.heap.c_allocator);
        _ = mlx.mlx_stream_free(self.stream);
        self.staged.deinit();
    }
};

/// Rewrites the staged fixture's float routed-expert weights as affine 8-bit at group 32 (scales and biases bf16, as
/// mlx-lm stores them) and indexes every shard (`model.safetensors.index.json`), as a downloaded pack is.
fn quantizeExperts(io: std.Io, a: Allocator, dir: []const u8, fx: fixture.Fixture) !void {
    // A safetensors load evaluates on the CPU only.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var index: std.Io.Writer.Allocating = .init(a);
    try index.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
    var first = true;
    for (fx.files) |f| if (std.mem.endsWith(u8, f.name, ".safetensors")) {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, f.name }, 0);
        var in = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(in);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try mlx.check(mlx.mlx_load_safetensors(&in, &meta, path.ptr, s));
        const out = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(out);
        const all = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(all);
        const it = mlx.mlx_map_string_to_array_iterator_new(in);
        defer _ = mlx.mlx_map_string_to_array_iterator_free(it);
        var key: ?[*:0]const u8 = null;
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        while (mlx.mlx_map_string_to_array_iterator_next(&key, &v, it) == 0) {
            const k = std.mem.span(key.?);
            const sh = mlx.mlx_array_shape(v);
            const nd = mlx.mlx_array_ndim(v);
            const float = switch (mlx.mlx_array_dtype(v)) {
                .float32, .float16, .bfloat16 => true,
                else => false,
            };
            const parts: [3]mlx.mlx_array = if (std.mem.endsWith(u8, k, ".weight") and streamed.expertTensor(k) and float and nd >= 2 and @mod(sh[nd - 1], 32) == 0) blk: {
                var q = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(q);
                try mlx.check(mlx.mlx_quantize(&q, v, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
                var r: [3]mlx.mlx_array = undefined;
                for (&r, 0..) |*x, i| {
                    var raw = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_vector_array_get(&raw, q, i));
                    x.* = if (i == 0) raw else c: {
                        var c = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_astype(&c, raw, .bfloat16, s));
                        _ = mlx.mlx_array_free(raw);
                        break :c c;
                    };
                }
                break :blk r;
            } else .{ v, .{ .ctx = null }, .{ .ctx = null } };
            const base = k[0 .. k.len - (if (parts[1].ctx != null) ".weight".len else 0)];
            for (parts, [_][]const u8{ if (parts[1].ctx != null) ".weight" else "", ".scales", ".biases" }) |x, suffix| if (x.ctx != null) {
                const name = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ base, suffix }, 0);
                try mlx.check(mlx.mlx_map_string_to_array_insert(out, name.ptr, x));
                try mlx.check(mlx.mlx_vector_array_append_value(all, x));
                try index.writer.print("{s}\"{s}\":\"{s}\"", .{ if (first) "" else ",", name, f.name });
                first = false;
                if (parts[1].ctx != null) _ = mlx.mlx_array_free(x);
            };
        }
        // Every array read before the file under it is replaced.
        try mlx.check(mlx.mlx_eval(all));
        try mlx.check(mlx.mlx_save_safetensors(path.ptr, out, meta));
    };
    try index.writer.writeAll("}}");
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    try d.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
}

/// Plugin root `M`'s fixture, loaded (`Loaded`).
pub fn Pack(comptime M: type) type {
    return struct {
        pub fn open(a: Allocator) !Loaded {
            return Loaded.open(testing.io, a, M.plugin.name, &M.table, try M.conformanceFixture(a)) catch |e|
                if (e == error.UnsupportedOnThisDevice) error.SkipZigTest else e;
        }
    };
}

/// The values of `arr` as f32 (any float dtype); consumes the reference.
pub fn consumeF32(a: Allocator, arr: Array) ![]f32 {
    const x: mlx.mlx_array = .{ .ctx = arr.ctx };
    defer _ = mlx.mlx_array_free(x);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const data = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return a.dupe(f32, data[0..n]);
}

// ── model ──

fn expectModel(io: std.Io, a: Allocator, s: Subject, t: *const model_abi.ModelTable) !void {
    const name = s.name;
    try expectHead(s, model_abi.ModelTable, model_abi.version, t);
    const fx = s.fixture;
    const cfg = fx.file("config.json") orelse return error.FixtureWithoutConfig;
    const mem: fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    const none: fixture.MemDir = .{ .files = &.{} };
    const empty = none.packDir();

    // Claims: its fixture and every declared type, never a stranger.
    if (t.claims(.of(try sdk_plugin.modelTypeOf(a, cfg)), .of(cfg), &dir) == .no) return fail(name, "does not claim its own fixture", .{});
    for (s.claims) |mt| if (t.claims(.of(mt), .of(cfg), &dir) == .no) return fail(name, "does not claim a declared model_type", .of(mt));
    if (t.claims(.of("conformance_stranger"), .of("{}"), &empty) != .no) return fail(name, "claims a stranger's pack", .{});

    // Stub parse (discovery): sized structs, a sane shell; a broken config is refused by name with nothing to free.
    var stub: model_abi.Parsed = .{};
    try expectOk(name, "stub parse of its fixture", t.parse(&dir, .of(cfg), .{}, null, true, &stub));
    defer t.free_parsed(&stub);
    try expectParsed(name, &stub);
    var bad: model_abi.Parsed = .{};
    const v = t.parse(&dir, .of("{"), .{}, null, true, &bad);
    if (v.isOk() or v.why.len == 0 or bad.private != null) return fail(name, "a broken config.json is not refused by name", .{});

    // The load runs on the stream kind the engine serves: the GPU's where it runs Metal kernels.
    var pack = Loaded.openWith(io, a, name, t, fx, .{ .gpu = servesGpu() }) catch |e| if (e == error.UnsupportedOnThisDevice) return else return e;
    defer pack.close();
    try expectParsed(name, &pack.parsed);

    // Cache layout: one sized entry per layer, the trunk's and the spec-head layers the Bill declares
    // (`Bill.spec_layers`); it decides whether the bill may price KV.
    var b_spec: model_abi.Bill = .{};
    t.bill(&pack.parsed, &.{ .context = 4096, .stream_kind = pack.kind }, &b_spec);
    const n_layers = pack.parsed.shell.num_hidden_layers + b_spec.specLayers();
    const layers = try a.alloc(model_abi.LayerCache, n_layers + 1);
    const n = if (t.cache.layout != null) t.cache.readLayout(&pack.parsed, null, layers) else n_layers;
    if (n != n_layers) return fail(name, "cache layout length is not num_hidden_layers plus Bill.spec_layers", .{});
    var attention: u32 = if (t.cache.layout == null) n else 0;
    if (t.cache.layout != null) for (layers[0..n]) |l| {
        if (l.size < model_abi.LayerCache.min_size or l.size > @sizeOf(model_abi.LayerCache)) return fail(name, "a cache layout entry has a size this host does not know", .{});
        if (l.kind == .full or l.kind == .sliding) attention += 1;
    };

    // Bill: sized, deterministic, no KV without an attention layer.
    var b1: model_abi.Bill = .{};
    var b2: model_abi.Bill = .{};
    const shape: model_abi.Shape = .{ .context = 4096 };
    t.bill(&pack.parsed, &shape, &b1);
    t.bill(&pack.parsed, &shape, &b2);
    if (b1.size != @sizeOf(model_abi.Bill)) return fail(name, "bill has another size", .{});
    inline for (@typeInfo(model_abi.Bill).@"struct".field_names) |f| if (!std.meta.eql(@field(b1, f), @field(b2, f))) return fail(name, "bill is not deterministic: " ++ f, .{});
    if (attention == 0 and b1.kv_per_token != 0) return fail(name, "bills KV with no attention layer", .{});
    // An unpriced model whose estimate is empty (no bytes a token: no KV at its rate or its shell's geometry, no state;
    // and no fixed bytes a slot) has its requests refused by name by the engine. Listed for every plugin the registry
    // runs: none that serves today may be.
    const priced_bill = if (b1.billFlags()) |f| f.prices_request else false;
    const sh = pack.parsed.shell;
    const shell_kv = sh.num_hidden_layers > 0 and sh.num_key_value_heads > 0 and sh.head_dim > 0;
    if (!priced_bill and !pack.parsed.caps.embed and !pack.parsed.caps.streamed_weights and b1.kv_per_token == 0 and !shell_kv and b1.state_per_token == 0 and b1.fixed_slot_bytes == 0)
        std.debug.print("conformance accounts: plugin {s}: unpriced with an empty estimate (no bytes a token or a slot): its requests would be refused by name\n", .{name});
    std.debug.print("conformance accounts: plugin {s}: estimate {s}: kv_per_token {d}, shell layers {d} kv heads {d} head dim {d}, state_per_token {d}, fixed_slot_bytes {d}\n", .{ name, if (priced_bill) "priced" else "unpriced", b1.kv_per_token, sh.num_hidden_layers, sh.num_key_value_heads, sh.head_dim, b1.state_per_token, b1.fixed_slot_bytes });
    try expectBillOnTwoThreads(name, t, &pack.parsed, pack.kind);
    try expectResidentBytes(t, &pack, if (b1.billFlags()) |f| f.prices_request else false);
    try listLoadPrice(t, &pack);

    inline for (@typeInfo(model_abi.Mode).@"enum".field_names) |f| try expectForward(a, &pack, @field(model_abi.Mode, f));
    try expectPrice(a, &pack, if (t.cache.layout != null) layers[0..n] else null);
    if (pack.parsed.caps.experts_stream) try expectStreamedExperts(io, a, name, t, fx);
}

/// The rows the price check's prompt writes: past the sliding ring and the 2,048-key threshold some plugins switch at,
/// across several chunk ends, and bounded for a fixture's run.
fn pricePromptRows(ring: u32) u64 {
    return @min(@max(@as(u64, ring) + 4 * price_chunk, 2048 + 2 * price_chunk), 16_384);
}
const price_chunk: u64 = 256;

/// Says one gap the price check found. The check stops at the first: it fails a plugin that sets
/// `BillFlags.prices_request`, and only prints for one that does not (it keeps the engine's estimate until it moves).
fn priceGap(name: []const u8, comptime what: []const u8, at: u64, held: u64, billed: u64) void {
    std.debug.print("conformance: plugin {s}: " ++ what ++ " at {d} rows: holds {d} B, its Bill says {d} B\n", .{ name, at, held, billed });
}

/// The price contract (`BillFlags.prices_request`, `docs/plugin-abi.md`): a prompt run through a plain cache in chunks
/// past the sliding ring, then a few decode steps. At every step the full layers' KV is the rows times `kv_per_token`,
/// the rings' rows times `fixed_slot_bytes` (this cache keeps every row), the recurrent state the `ssm_checkpoint` of
/// that position (one state copy), and every ring append keeps `CacheFacts.sliding_ring` rows. On a real GPU a prompt
/// forward's peak past what it adds is at most its `prefill_bytes`. Every plugin leaves the deprecated
/// `CacheFacts.ssm_state.checkpoint_bytes` at 0.
fn expectPrice(a: Allocator, pack: *Loaded, layout: ?[]const model_abi.LayerCache) !void {
    const name = pack.name;
    const p = &pack.parsed;
    if (p.cache.ssm_state.checkpoint_bytes != 0) return fail(name, "sets the deprecated CacheFacts.ssm_state.checkpoint_bytes (a checkpoint's bytes are Bill.ssm_checkpoint)", .{});
    var b0: model_abi.Bill = .{};
    pack.table.bill(p, &.{ .context = 4096, .stream_kind = pack.kind }, &b0);
    const priced = if (b0.billFlags()) |f| f.prices_request else false;
    if (priced) {
        const f = b0.flags;
        if (b0.state_per_token != 0) return fail(name, "a priced Bill sets state_per_token (its bytes are ssm_checkpoint's)", .{});
        if (f.reserves_request or f.decode_room != .by_name) return fail(name, "a priced Bill sets reserves_request or a decode room", .{});
        try expectLayoutRates(pack, layout);
    }
    // A priced plugin with its own prefix-cache state (`CacheHooks.aux`): its reserve, snapshot, restore and decode-end
    // copy against the price, on a real GPU.
    if (priced and !mlx.noGpuBackend() and !mlx.virtualGpu()) try expectAuxPrice(a, pack, b0, layout);
    if (p.caps.embed or p.caps.owns_decode_state) return;
    // A plugin without the bit is only read for its first gap.
    const total = if (priced) pricePromptRows(p.cache.sliding_ring) else 2 * price_chunk;
    const gpu = !mlx.noGpuBackend() and !mlx.virtualGpu();
    // Work the forward leaves in flight on the GPU is part of its working set and varies run to run (amendment A2):
    // a priced plugin's prompt runs `price_passes` times, each chunk at the eval cadence the engine serves, and every
    // peak seen must hold, so the bar holds on the largest.
    const passes: u32 = if (priced and gpu) price_passes else 1;
    for (0..passes) |pass| try pricePass(a, pack, layout, priced, total, gpu, pass + 1 == passes);
}

/// The times a priced plugin's price-check prompt runs on a real GPU.
const price_passes: u32 = 3;

// ── accounts ──
//
// On a real GPU every price-check forward runs in its own account, as the engine scopes it: a prompt chunk in a work
// account, a decode step in a step account; after it the test cache's arrays move to the slot's keep account (the
// sweep) and the stream is synchronized. Then the forward's account must be empty (a buffer the slot's arrays do not
// reach is a missed buffer), the keep account must hold the priced persistent bytes, and the forward's own peak past
// what it added to the cache must stay under its working-set price (`prefill_bytes`, `decode_bytes`). At a forced
// ceiling (`MLX_SERVE_GPU_CEILING_MB`, the iPhone-sized proof) each forward's peak beside the keep account must fit it
// too. A gap is reported per plugin (`AccountReport`), never patched here: a plugin's price is its lane's.

/// The recorder slots the suite uses (above every reserve's table in a test process).
const acct_work: u32 = accounts.max - 6;
const acct_step: u32 = accounts.max - 5;
const acct_keep: u32 = accounts.max - 4;

/// One plugin's account results, printed once at the end of its price check.
const AccountReport = struct {
    forwards: u32 = 0,
    /// The most bytes a forward's account still held at a synchronize point.
    left_max: u64 = 0,
    /// The largest gap between the keep account's sized bytes and the priced persistent bytes, and where.
    keep_gap: i64 = 0,
    keep_gap_at: u64 = 0,
    /// The highest ratio (x1000) of a forward's own peak to its working-set price, per kind, and its figures.
    prompt_peak: u64 = 0,
    prompt_billed: u64 = 0,
    decode_peak: u64 = 0,
    decode_billed: u64 = 0,
    /// A forward's peak beside the keep account past the forced ceiling (bytes), 0 = none or no ceiling.
    over_ceiling: u64 = 0,

    fn note(r: *AccountReport, prompt: bool, ws: u64, billed: u64) void {
        const worse = struct {
            fn f(peak: u64, bill: u64, old_peak: u64, old_bill: u64) bool {
                // Compare peak/bill without dividing: a zero bill with any peak is the worst.
                return @as(u128, peak) * @max(old_bill, 1) > @as(u128, old_peak) * @max(bill, 1);
            }
        }.f;
        if (prompt) {
            if (worse(ws, billed, r.prompt_peak, r.prompt_billed)) {
                r.prompt_peak = ws;
                r.prompt_billed = billed;
            }
        } else if (worse(ws, billed, r.decode_peak, r.decode_billed)) {
            r.decode_peak = ws;
            r.decode_billed = billed;
        }
    }

    fn print(r: AccountReport, name: []const u8, priced: bool) void {
        const verdict = r.left_max == 0 and r.keep_gap == 0 and r.prompt_peak <= r.prompt_billed and (!priced or r.decode_peak <= r.decode_billed) and r.over_ceiling == 0;
        std.debug.print("conformance accounts: plugin {s} ({s}): {s}; {d} forwards; synchronize-point leftover max {d} B; keep vs priced persistent {d} B (at {d} rows); prompt peak {d} of {d} B; decode peak {d} of {d} B; past the forced ceiling {d} B\n", .{
            name,
            if (priced) "priced" else "unpriced",
            if (verdict) "PASS" else "GAP",
            r.forwards,
            r.left_max,
            r.keep_gap,
            r.keep_gap_at,
            r.prompt_peak,
            r.prompt_billed,
            r.decode_peak,
            r.decode_billed,
            r.over_ceiling,
        });
    }
};

/// The forced ceiling of an iPhone-sized proof run, in bytes (`MLX_SERVE_GPU_CEILING_MB`, MB); 0 = none forced.
fn forcedCeiling() u64 {
    const v = std.c.getenv("MLX_SERVE_GPU_CEILING_MB") orelse return 0;
    const mb = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return 0;
    return mb << 20;
}

/// The sweep of the test cache: every buffer behind its arrays to the keep account.
fn sweepTestCache(cache: *const test_cache.TestCache) void {
    var buf: [64]mlx.mlx_array = undefined;
    var n: usize = 0;
    const Flush = struct {
        fn f(b: []mlx.mlx_array) void {
            _ = accounts.moveArrays(b, acct_keep) catch {};
        }
    };
    for (cache.kv.entries) |*e| {
        if (!e.initialized) continue;
        inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |x| if (x.ctx != null) {
            if (n == buf.len) {
                Flush.f(buf[0..n]);
                n = 0;
            }
            buf[n] = x;
            n += 1;
        };
    }
    for (cache.entries) |*e| inline for (.{ e.conv_state, e.ssm_state, e.spec_state_seq, e.spec_conv_input, e.spec_state_in }) |x| if (x.ctx != null) {
        if (n == buf.len) {
            Flush.f(buf[0..n]);
            n = 0;
        }
        buf[n] = x;
        n += 1;
    };
    if (n > 0) Flush.f(buf[0..n]);
}

/// One run of the price check's prompt through a fresh test cache, then (on the last pass) its verify round.
fn pricePass(a: Allocator, pack: *Loaded, layout: ?[]const model_abi.LayerCache, priced: bool, total: u64, gpu: bool, last: bool) !void {
    const name = pack.name;
    const p = &pack.parsed;
    const n_layers = p.shell.num_hidden_layers;
    const vocab = p.shell.vocab_size;
    const ring = p.cache.sliding_ring;
    var b0: model_abi.Bill = .{};
    pack.table.bill(p, &.{ .context = 4096, .stream_kind = pack.kind }, &b0);
    const score_width: u32 = if (priced) b0.prefill_score_width else p.shell.head_dim;
    var cache = try test_cache.TestCache.init(a, n_layers);
    defer cache.deinit();
    // The prompt and the decode steps reserved up front, as the engine reserves a request's rows: no append grows.
    cache.reserve(@intCast(total + 3 + price_verify_rows + model_abi.max_round_tokens + 1));
    const handles = [_]model_abi.Handle{cache.handle()};
    var report: AccountReport = .{};
    const ceiling = forcedCeiling();
    if (gpu) for ([_]u32{ acct_work, acct_step, acct_keep }) |id| {
        _ = accounts.close(id, accounts.unscoped);
    };
    defer if (gpu and last) report.print(name, priced);
    var pos: u64 = 0;
    while (pos < total + 3) {
        const rows: u32 = if (pos < total) @intCast(@min(price_chunk, total - pos)) else 1;
        const tokens = try a.alloc(u32, rows);
        for (tokens, 0..) |*tok, i| tok.* = tokenAt(pos + i, vocab);
        const held_before = heldKv(&cache, layout, n_layers, ring);
        var active_before: usize = 0;
        if (gpu) {
            _ = mlx.mlx_synchronize(pack.stream);
            _ = mlx.mlx_clear_cache();
            _ = mlx.mlx_get_active_memory(&active_before);
            _ = mlx.mlx_reset_peak_memory();
        }
        var fo: model_abi.ForwardOut = .{};
        const mode: model_abi.Mode = if (rows > 1) .prefill else .decode;
        // The eval cadence the engine's driver hands this forward (`run.servedEvalEvery`).
        const every = run_mod.servedEvalEvery(p.cache.ssm_state.entries > 0, score_width, p.shell.head_dim, p.shell.num_attention_heads, p.shell.num_key_value_heads, rows, pos + rows, false);
        // The forward runs in its own account, as the engine scopes it.
        const fwd_acct: u32 = if (mode == .prefill) acct_work else acct_step;
        const keep_before: u64 = if (gpu) accounts.stat(acct_keep).held() else 0;
        if (gpu) accounts.resetPeak(fwd_acct);
        const prev_scope = if (gpu) accounts.enter(fwd_acct) else 0;
        const fwd_v = pack.table.forward(pack.model, &.{ .mode = mode, .rows = rows, .tokens = .of(tokens), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{@intCast(pos)}), .caches = .of(&handles), .cache_ops = &test_cache.ops, .eval_every = every }, &fo);
        if (gpu) accounts.leave(prev_scope);
        try expectOk(name, "a prompt chunk of the price check", fwd_v);
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
        _ = try consumeF32(a, fo.logits);
        pos += rows;
        if (gpu) {
            // The sweep, then a synchronize point: the forward's account must be empty.
            const fwd_peak = accounts.stat(fwd_acct).peak;
            sweepTestCache(&cache);
            _ = mlx.mlx_synchronize(pack.stream);
            const left = accounts.stat(fwd_acct).held();
            report.left_max = @max(report.left_max, left);
            _ = accounts.close(fwd_acct, accounts.unscoped);
            report.forwards += 1;
            // The forward's own peak past what it added to the slot, against its working-set price.
            const keep_now = accounts.stat(acct_keep).held();
            const added_keep = keep_now -| keep_before;
            const own = fwd_peak -| added_keep;
            var fbill: model_abi.Bill = .{};
            pack.table.bill(p, &.{ .context = pos, .stream_kind = pack.kind }, &fbill);
            const billed = if (rows > 1)
                (if (fbill.prefill_bytes) |f| f(p, pos, rows, 0, 0) else 0)
            else
                (if (fbill.decodeBytes()) |f| f(p, pos, 1, 0) else 0);
            report.note(rows > 1, own, billed);
            if (ceiling > 0 and fwd_peak +| keep_before > ceiling) report.over_ceiling = @max(report.over_ceiling, fwd_peak +| keep_before -| ceiling);
        }
        var bill: model_abi.Bill = .{};
        pack.table.bill(p, &.{ .context = pos, .stream_kind = pack.kind }, &bill);
        const h = heldKv(&cache, layout, n_layers, ring);
        var gap = true;
        // Each K and V buffer at MLX's allocation size on both sides, at the capacity the engine's cache holds it at:
        // the reserved rows for the full layers, the ring's own for a ring.
        const full_price = layerBuffersAt(bill, p.shell.act_dtype, layout, ring > 0, false, h.full_cap);
        const ring_price = layerBuffersAt(bill, p.shell.act_dtype, layout, ring > 0, true, h.ring_cap);
        if (gpu) {
            // The keep account against the priced persistent bytes (one state copy).
            const want: u64 = full_price + ring_price + bill.ssm_checkpoint;
            const got: u64 = accounts.stat(acct_keep).sized;
            const d: i64 = @as(i64, @intCast(got)) - @as(i64, @intCast(want));
            if (@abs(d) > @abs(report.keep_gap)) {
                report.keep_gap = d;
                report.keep_gap_at = pos;
            }
        }
        if (h.full != full_price) {
            priceGap(name, "full-attention KV is not the layout's buffers at its rows (kv_per_token)", pos, h.full, full_price);
        } else if (h.ring != ring_price) {
            priceGap(name, "ring KV is not the layout's ring buffers at its rows (fixed_slot_bytes)", pos, h.ring, ring_price);
        } else if (h.state != bill.ssm_checkpoint) {
            priceGap(name, "the recurrent state is not ssm_checkpoint at its position", pos, h.state, bill.ssm_checkpoint);
        } else if (h.ring_ask != 0 and h.ring_ask != ring) {
            priceGap(name, "a ring append keeps other rows than CacheFacts.sliding_ring", pos, h.ring_ask, ring);
        } else gap = false;
        if (!gap and gpu) {
            // Every forward kind the engine serves is barred against its bill (amendment A8): a prompt chunk against
            // `prefill_bytes`, a decode step against `decode_bytes`.
            var peak: usize = 0;
            _ = mlx.mlx_get_peak_memory(&peak);
            const added = (h.full + h.ring + h.state) -| (held_before.full + held_before.ring + held_before.state);
            const ws = peak -| active_before -| added;
            if (rows > 1) {
                const billed = if (bill.prefill_bytes) |f| f(p, pos, rows, 0, 0) else 0;
                gap = ws > billed;
                if (gap) priceGap(name, "a prompt forward's working set passes its prefill_bytes", pos, ws, billed);
            } else if (priced) {
                const billed = if (bill.decodeBytes()) |f| f(p, pos, 1, 0) else 0;
                gap = ws > billed;
                if (gap) priceGap(name, "a decode step's working set passes its decode_bytes", pos, ws, billed);
            }
        }
        if (!gap and gpu and h.state > 0 and rows > 1) {
            // A checkpoint at this position: the engine files one owned copy of every layer's state, which the price
            // counts as one `ssm_checkpoint`.
            const ws = try checkpointCopyPeak(pack, &cache);
            gap = ws > bill.ssm_checkpoint;
            if (gap) priceGap(name, "a checkpoint's copy of the state passes ssm_checkpoint", pos, ws, bill.ssm_checkpoint);
        }
        if (gap) {
            if (priced) return error.Conformance;
            return;
        }
    }
    // The verify window and the drafter round, every pass: the bar holds on the worst run (amendment A8).
    if (priced and gpu) {
        try expectVerifyRound(a, pack, &cache, pos);
        try expectDrafterRound(a, pack, &cache, pos);
    }
}

/// A priced plugin with its own drafter (`SpecHooks.native_drafter`, active on this load): one greedy round from the
/// price check's position, as the engine's `nativeRound` runs it, against `decode_bytes` at the round's widest rows (its
/// token and every draft, `price.decodeRows`'s for a native drafter). Nothing without one.
fn expectDrafterRound(a: Allocator, pack: *Loaded, cache: *test_cache.TestCache, pos: u64) !void {
    const spec = pack.table.spec orelse return;
    if (spec.size < @offsetOf(model_abi.SpecHooks, "native_drafter") + @sizeOf(?*const model_abi.NativeDrafter)) return;
    const nd = spec.native_drafter orelse return;
    if (nd.size >= @offsetOf(model_abi.NativeDrafter, "active") + @sizeOf(?*const fn (*anyopaque) callconv(.c) bool)) {
        if (nd.active) |f| if (!f(pack.model)) return;
    }
    const p = &pack.parsed;
    const tokens = [_]u32{tokenAt(pos, p.shell.vocab_size)};
    const handles = [_]model_abi.Handle{cache.handle()};
    const n_layers = p.shell.num_hidden_layers;
    const ring = p.cache.sliding_ring;
    const before = heldKv(cache, null, n_layers, ring);
    var active_before: usize = 0;
    _ = mlx.mlx_synchronize(pack.stream);
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_get_active_memory(&active_before);
    _ = mlx.mlx_reset_peak_memory();
    const cap: u32 = model_abi.max_round_tokens;
    var out: model_abi.ForwardOut = .{};
    try expectOk(pack.name, "a drafter round of the price check", nd.step(pack.model, &.{ .mode = .decode, .rows = 1, .tokens = .of(&tokens), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{@intCast(pos)}), .caches = .of(&handles), .cache_ops = &test_cache.ops, .accept_cap = cap, .settles_round = true }, &out));
    _ = mlx.mlx_synchronize(pack.stream);
    if (out.logits.ctx != null) _ = try consumeF32(a, out.logits);
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    const after = heldKv(cache, null, n_layers, ring);
    const added = (after.full + after.ring + after.state) -| (before.full + before.ring + before.state);
    const ws = peak -| active_before -| added;
    const rows: u32 = cap + 1;
    var bill: model_abi.Bill = .{};
    pack.table.bill(p, &.{ .context = pos + rows, .stream_kind = pack.kind }, &bill);
    const billed = if (bill.decodeBytes()) |f| f(p, pos + rows, rows, 0) else 0;
    if (ws > billed) {
        priceGap(pack.name, "a drafter round's working set passes its decode_bytes", pos, ws, billed);
        return error.Conformance;
    }
}

/// A priced plugin's cache layout names each own-KV layer's geometry (`kv_heads`, `k_dim`, `v_dim`), and at each width
/// it declares those layers' rows sum to `kv_per_token` (the ring layers' to `fixed_slot_bytes`): the facts the engine
/// rounds each KV buffer from (`kit.bill.kvLayerBytes`), one fact with this cross-check.
fn expectLayoutRates(pack: *Loaded, layout: ?[]const model_abi.LayerCache) !void {
    const name = pack.name;
    const ls = layout orelse return fail(name, "a priced plugin names no cache layout (CacheHooks.layout), the facts the engine rounds each KV buffer from", .{});
    const rings = pack.parsed.cache.sliding_ring > 0;
    var b0: model_abi.Bill = .{};
    pack.table.bill(&pack.parsed, &.{ .context = 4096, .stream_kind = pack.kind }, &b0);
    const w = b0.kvWidths();
    const every = @as(u8, @bitCast(w)) == 0;
    const widths = [_]struct { bits: u8, on: bool }{
        .{ .bits = 0, .on = every or w.activation },
        .{ .bits = 32, .on = w.f32 },
        .{ .bits = 8, .on = every or w.q8 },
        .{ .bits = 4, .on = every or w.q4 },
    };
    // The engine's affine scheme quantizes whole groups: a width no layer's dims divide into is not one it can store.
    var groups_fit = true;
    for (ls) |l| if (l.kv_source < 0 and (l.kind == .full or l.kind == .sliding) and l.kv_heads > 0 and !l.activation_width) {
        groups_fit = groups_fit and l.k_dim % kit_alloc.affine_group == 0 and l.v_dim % kit_alloc.affine_group == 0;
    };
    for (widths) |x| if (x.on and (x.bits == 0 or x.bits == 32 or groups_fit)) {
        var b: model_abi.Bill = .{};
        pack.table.bill(&pack.parsed, &.{ .context = 4096, .kv_bits = x.bits, .stream_kind = pack.kind }, &b);
        for (ls) |l| if (l.kv_source < 0 and (l.kind == .full or l.kind == .sliding) and l.kv_heads > 0 and l.k_dim == 0)
            return fail(name, "an attention layer of a priced plugin's cache layout names kv_heads but no k_dim", .{});
        const rows = layoutRowRates(ls, pack.parsed.shell.act_dtype, x.bits, rings);
        const full = rows.full;
        const ring = rows.ring;
        if (full != b.kv_per_token) {
            priceGap(name, "the cache layout's own-KV layers do not sum to kv_per_token (the 'rows' are the KV bits)", x.bits, full, b.kv_per_token);
            return error.Conformance;
        }
        if (ring != b.fixed_slot_bytes) {
            priceGap(name, "the cache layout's ring layers do not sum to fixed_slot_bytes (the 'rows' are the KV bits)", x.bits, ring, b.fixed_slot_bytes);
            return error.Conformance;
        }
    };
}

/// The row bytes a priced layout's own-KV layers add at KV width `bits`, the full layers' and the ring layers' (with
/// `rings` on): each layer at the store it declares, its affine scales at its `scale_dtype` (the activation dtype when
/// unset), a layer at `activation_width` at the activation dtype at every width. A layer that names no heads keeps its
/// rows in a row group and counts nothing here.
pub fn layoutRowRates(ls: []const model_abi.LayerCache, act: model_abi.DType, bits: u8, rings: bool) struct { full: u64, ring: u64 } {
    var full: u64 = 0;
    var ring: u64 = 0;
    for (ls) |l| {
        if (l.kv_source >= 0 or (l.kind != .full and l.kind != .sliding) or l.kv_heads == 0 or l.k_dim == 0) continue;
        const store = kit_alloc.KvStore.atShapeBits(if (l.activation_width) 0 else bits, act).withScales(l.scale_dtype);
        const row = kit_alloc.kvLayerRowBytes(l.kv_heads, l.k_dim, l.v_dim, store);
        if (l.kind == .sliding and rings) ring += row else full += row;
    }
    return .{ .full = full, .ring = ring };
}

test "conformance: a layout's affine scales count at the dtype the layer declares, not the activation dtype" {
    // Two 64-wide layers of 2 heads at 8 bits: one declares f32 scales (a plugin's own KV), one leaves them at bf16.
    const ls = [_]model_abi.LayerCache{
        .{ .kv_heads = 2, .k_dim = 128, .v_dim = 128, .scale_dtype = .f32 },
        .{ .kv_heads = 2, .k_dim = 128, .v_dim = 128 },
    };
    const f32_scales: kit_alloc.KvStore = .{ .bits = 8, .elem_bytes = 4 };
    const bf16_scales: kit_alloc.KvStore = .{ .bits = 8, .elem_bytes = 2 };
    const got = layoutRowRates(&ls, .bf16, 8, false);
    try std.testing.expectEqual(kit_alloc.kvLayerRowBytes(2, 128, 128, f32_scales) + kit_alloc.kvLayerRowBytes(2, 128, 128, bf16_scales), got.full);
    // Packed 2 x 128 bytes a side, plus 2 x 2 groups of scales and biases a side: 4 bytes each at f32, 2 at bf16.
    try std.testing.expectEqual(@as(u64, 2 * (256 + 2 * 4 * 4)) + 2 * (256 + 2 * 4 * 2), got.full);
    // Dense widths ignore the scales' dtype.
    try std.testing.expectEqual(@as(u64, 2 * 2 * (2 * 128 * 2)), layoutRowRates(&ls, .bf16, 0, false).full);
}

/// The peak of one checkpoint of `cache`'s recurrent state: an owned copy of each layer's conv and scan state, as the
/// engine's checkpoint capture makes.
fn checkpointCopyPeak(pack: *Loaded, cache: *const test_cache.TestCache) !u64 {
    const copy = @import("../../mlx/array.zig").materializedOwnedCopy;
    var copies: [2 * 256]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (copies[0..n]) |c| {
        _ = mlx.mlx_array_free(c);
    };
    const r = Rise.begin(pack.stream);
    for (cache.entries) |l| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |st| {
        if (st.ctx == null or n == copies.len) continue;
        copies[n] = try copy(pack.stream, st);
        n += 1;
    };
    return r.peak(pack.stream);
}

/// The test-only reply headroom past the prompt the aux phases reserve, so a short reply passes it.
const aux_reply_rows: u64 = 256;

/// The store the price check's Bill (`Shape.kv_bits` 0) prices: the pack's activation dtype `act`, or f32 for a
/// plugin that declares f32 alone.
fn checkStore(b: model_abi.Bill, act: model_abi.DType) kit_alloc.KvStore {
    const w = b.kvWidths();
    return .atShapeBits(if (w.f32 and !w.activation) 32 else 0, act);
}

/// The full layers' KV buffers (`ring` false) or the ring layers' (`ring` true, with `rings` on) at `rows` rows, as the
/// price counts them: each own-KV layer of `layout` at MLX's allocation size (`kit.bill.kvLayerBytes`), and any part of
/// the rate (`kv_per_token`, `fixed_slot_bytes`) the layout does not name at the rate.
fn layerBuffersAt(b: model_abi.Bill, act: model_abi.DType, layout: ?[]const model_abi.LayerCache, rings: bool, ring: bool, rows: u64) u64 {
    const store = checkStore(b, act);
    var bytes: u64 = 0;
    var rate: u64 = 0;
    if (layout) |ls| for (ls) |l| {
        if (l.kv_source >= 0 or (l.kind != .full and l.kind != .sliding)) continue;
        if ((l.kind == .sliding and rings) != ring) continue;
        const at: kit_alloc.KvStore = if (l.activation_width) .atShapeBits(0, act) else store.withScales(l.scale_dtype);
        bytes +|= kit_alloc.kvLayerBytes(l.kv_heads, l.k_dim, l.v_dim, rows, at);
        rate +|= kit_alloc.kvLayerRowBytes(l.kv_heads, l.k_dim, l.v_dim, at);
    };
    const named = if (ring) b.fixed_slot_bytes else b.kv_per_token;
    return bytes +| rows *| (named -| rate);
}

fn kvBuffersAt(b: model_abi.Bill, act: model_abi.DType, layout: ?[]const model_abi.LayerCache, rings: bool, rows: u64) u64 {
    return layerBuffersAt(b, act, layout, rings, false, rows);
}

/// Group `g`'s stores at `rows` rows each, one buffer a store at MLX's allocation size.
fn storesAt(g: model_abi.RowGroup, rows: u64) u64 {
    const stores: u64 = @max(g.stores, 1);
    return stores *| kit_alloc.mlxAllocBytes(rows *| (g.row_bytes / stores));
}

/// Bytes a priced plugin keeps for `tokens` reserved rows: its KV buffers at `KVCache.capacityFor` rows and each row
/// group's stores, each buffer at MLX's allocation size.
fn reservedKvBytes(b: model_abi.Bill, act: model_abi.DType, layout: ?[]const model_abi.LayerCache, rings: bool, tokens: u64) u64 {
    const rows: u64 = KVCache.capacityFor(@intCast(tokens), @intCast(tokens), 0, @intCast(tokens));
    var bytes = kvBuffersAt(b, act, layout, rings, rows);
    for (b.rowGroups()) |g| {
        const want = (tokens + g.ratio - 1) / @max(g.ratio, 1);
        bytes +|= storesAt(g, KVCache.capacityFor(@intCast(want), @intCast(want), 0, @intCast(want)));
    }
    return bytes;
}

/// A snapshot of a slot at `seq`: its KV there and one state copy (the price's snapshot and decode-end copy terms),
/// each buffer at MLX's allocation size.
fn snapshotPrice(pack: *Loaded, layout: ?[]const model_abi.LayerCache, seq: u64) u64 {
    var b: model_abi.Bill = .{};
    pack.table.bill(&pack.parsed, &.{ .context = seq, .stream_kind = pack.kind }, &b);
    var bytes = kvBuffersAt(b, pack.parsed.shell.act_dtype, layout, pack.parsed.cache.sliding_ring > 0, seq) +| b.ssm_checkpoint;
    for (b.rowGroups()) |g| bytes +|= storesAt(g, (seq + g.ratio - 1) / @max(g.ratio, 1));
    return bytes;
}

/// MLX's peak above active memory since `begin`.
const Rise = struct {
    before: usize = 0,
    fn begin(stream: mlx.mlx_stream) Rise {
        var r: Rise = .{};
        _ = mlx.mlx_synchronize(stream);
        _ = mlx.mlx_clear_cache();
        _ = mlx.mlx_get_active_memory(&r.before);
        _ = mlx.mlx_reset_peak_memory();
        return r;
    }
    fn peak(r: Rise, stream: mlx.mlx_stream) u64 {
        _ = mlx.mlx_synchronize(stream);
        var p: usize = 0;
        _ = mlx.mlx_get_peak_memory(&p);
        return p -| r.before;
    }
};

/// The aux phases of a priced plugin with its own prefix-cache state, on slot 0 (and slot 1 for the restore):
/// `AuxHooks.reserve` at the prompt plus a short reply allocates at most the KV and row-group bytes of those rows;
/// the prompt-end snapshot holds at most the price's snapshot; a restore's peak is at most `restore_peak` (twice the
/// snapshot's bytes without it); a reply past the reservation grows by the engine's rule; and the decode-end copy's peak
/// is at most the price's copy at the committed rows.
fn expectAuxPrice(a: Allocator, pack: *Loaded, b0: model_abi.Bill, layout: ?[]const model_abi.LayerCache) !void {
    const rings = pack.parsed.cache.sliding_ring > 0;
    const name = pack.name;
    const p = &pack.parsed;
    if (pack.table.cache.size < @offsetOf(model_abi.CacheHooks, "aux") + @sizeOf(?*const model_abi.AuxHooks)) return;
    const hooks = pack.table.cache.aux orelse return;
    if (hooks.size < model_abi.AuxHooks.min_size or !hooks.enabled(pack.model)) return;
    const m = pack.model;
    const n: u64 = 2 * price_chunk;
    const prompt = try a.alloc(u32, n + 8);
    for (prompt, 0..) |*tok, i| tok.* = tokenAt(i, p.shell.vocab_size);
    var cache = try test_cache.TestCache.init(a, p.shell.num_hidden_layers);
    defer cache.deinit();
    const handles = [_]model_abi.Handle{cache.handle()};

    // The reserve: the KV for the prompt and the test reply, allocated before any forward.
    try expectOk(name, "an aux prompt setup", hooks.begin_prompt(m, 0, .of(prompt[0..n]), .{ .ctx = null }, 0, true));
    const reserved = n + aux_reply_rows;
    const r0 = Rise.begin(pack.stream);
    try expectOk(name, "AuxHooks.reserve at the prompt and a short reply", hooks.reserve(m, 0, reserved));
    const reserve_peak = r0.peak(pack.stream);
    const reserve_price = reservedKvBytes(b0, p.shell.act_dtype, layout, rings, reserved);
    if (reserve_peak > reserve_price) {
        priceGap(name, "AuxHooks.reserve allocates more than the KV of its rows", reserved, reserve_peak, reserve_price);
        return error.Conformance;
    }
    var pos: u64 = 0;
    while (pos < n) : (pos += price_chunk) {
        var fo: model_abi.ForwardOut = .{};
        try expectOk(name, "an aux prompt chunk", pack.table.forward(m, &.{ .mode = .prefill, .rows = @intCast(price_chunk), .tokens = .of(prompt[pos..][0..price_chunk]), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{@intCast(pos)}), .caches = .of(&handles), .cache_ops = &test_cache.ops }, &fo));
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
        _ = try consumeF32(a, fo.logits);
    }

    // The prompt-end snapshot: at most the price's snapshot of the slot at the prompt.
    var snap: model_abi.Handle = null;
    try expectOk(name, "the prompt-end snapshot", hooks.snapshot(m, 0, &snap));
    defer if (snap != null) hooks.free(m, snap);
    const snap_bytes = hooks.bytes(m, snap);
    const snap_price = snapshotPrice(pack, layout, n);
    if (snap_bytes > snap_price) {
        priceGap(name, "the prompt-end snapshot holds more than the price's snapshot", n, snap_bytes, snap_price);
        return error.Conformance;
    }

    // A restore of it on another slot: its peak is what the engine claims before it.
    try expectOk(name, "an aux restore's prompt setup", hooks.begin_prompt(m, 1, .of(prompt[0..n]), .{ .ctx = null }, n, false));
    const claim = if (hooks.restorePeak()) |f| f(m, snap, n) else 2 *| snap_bytes;
    const r1 = Rise.begin(pack.stream);
    try expectOk(name, "an aux restore", hooks.restore_at(m, 1, snap, n));
    const restore_peak = r1.peak(pack.stream);
    if (restore_peak > claim) {
        priceGap(name, "a restore's peak passes its restore_peak (or twice the snapshot)", n, restore_peak, claim);
        return error.Conformance;
    }

    // A reply past the reservation: each grow by the engine's rule, one store at a time.
    var cap: u64 = reserved;
    var at: u64 = n;
    while (at < reserved + 8) : (at += 1) {
        if (at + 1 > cap) {
            const next: u64 = KVCache.capacityFor(@intCast(reserved), 0, @intCast(cap), @intCast(at + 1));
            const rg = Rise.begin(pack.stream);
            try expectOk(name, "AuxHooks.reserve of a grow past the reservation", hooks.reserve(m, 0, next));
            const grow_peak = rg.peak(pack.stream);
            // The new rows and one old store beside them.
            const grow_price = reservedKvBytes(b0, p.shell.act_dtype, layout, rings, next) -| reservedKvBytes(b0, p.shell.act_dtype, layout, rings, cap) +| reservedKvBytes(b0, p.shell.act_dtype, layout, rings, cap) / @max(p.shell.num_hidden_layers, 1);
            if (grow_peak > grow_price) {
                priceGap(name, "a grow past the reservation allocates more than its new rows and one old store", next, grow_peak, grow_price);
                return error.Conformance;
            }
            cap = next;
        }
        var fo: model_abi.ForwardOut = .{};
        const tok = [_]u32{tokenAt(at, p.shell.vocab_size)};
        try expectOk(name, "an aux decode step", pack.table.forward(m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&tok), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{@intCast(at)}), .caches = .of(&handles), .cache_ops = &test_cache.ops }, &fo));
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
        _ = try consumeF32(a, fo.logits);
    }

    // The decode-end copy: the slot's tokens as a prompt it stands at the end of, captured once more.
    const held = try a.alloc(u32, at + 1);
    for (held, 0..) |*tok, i| tok.* = tokenAt(i, p.shell.vocab_size);
    const rc = Rise.begin(pack.stream);
    try expectOk(name, "the decode-end capture", hooks.begin_prompt(m, 0, .of(held), .{ .ctx = null }, at, true));
    var tail: model_abi.Handle = null;
    try expectOk(name, "the decode-end snapshot", hooks.snapshot(m, 0, &tail));
    defer if (tail != null) hooks.free(m, tail);
    const copy_peak = rc.peak(pack.stream);
    const copy_price = snapshotPrice(pack, layout, at);
    if (copy_peak > copy_price) {
        priceGap(name, "the decode-end copy's peak passes the price's copy at its rows", at, copy_peak, copy_price);
        return error.Conformance;
    }
}

/// The rows a verify round of the price check forwards: a draft of three and the token before it.
const price_verify_rows: u32 = 4;

/// One verify round at `pos`: its working set past what it adds is at most `Bill.decode_bytes` at its rows (the engine
/// prices a decode or verify forward there; without the hook it prices none).
fn expectVerifyRound(a: Allocator, pack: *Loaded, cache: *test_cache.TestCache, pos: u64) !void {
    const p = &pack.parsed;
    const tokens = try a.alloc(u32, price_verify_rows);
    for (tokens, 0..) |*tok, i| tok.* = tokenAt(pos + i, p.shell.vocab_size);
    const handles = [_]model_abi.Handle{cache.handle()};
    const n_layers = p.shell.num_hidden_layers;
    const ring = p.cache.sliding_ring;
    const before = heldKv(cache, null, n_layers, ring);
    var active_before: usize = 0;
    _ = mlx.mlx_synchronize(pack.stream);
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_get_active_memory(&active_before);
    _ = mlx.mlx_reset_peak_memory();
    var fo: model_abi.ForwardOut = .{};
    try expectOk(pack.name, "a verify round of the price check", pack.table.forward(pack.model, &.{ .mode = .verify, .logits = .all_rows, .rows = price_verify_rows, .tokens = .of(tokens), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{@intCast(pos)}), .caches = .of(&handles), .cache_ops = &test_cache.ops }, &fo));
    if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
    _ = try consumeF32(a, fo.logits);
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    const after = heldKv(cache, null, n_layers, ring);
    const added = (after.full + after.ring + after.state) -| (before.full + before.ring + before.state);
    const ws = peak -| active_before -| added;
    var bill: model_abi.Bill = .{};
    pack.table.bill(p, &.{ .context = pos + price_verify_rows, .stream_kind = pack.kind }, &bill);
    const billed = if (bill.decodeBytes()) |f| f(p, pos + price_verify_rows, price_verify_rows, 0) else 0;
    if (ws > billed) {
        priceGap(pack.name, "a verify round's working set passes its decode_bytes", pos, ws, billed);
        return error.Conformance;
    }
}

/// A priced plugin's `WeightHooks.resident_bytes_on` at the stream kind of its load is exactly what the load keeps in
/// MLX active memory, read right after the load, before any forward: each resident buffer at MLX's allocation size
/// (`kit.bill.mlxAllocBytes`), no tolerance.
fn expectResidentBytes(t: *const model_abi.ModelTable, pack: *const Loaded, priced: bool) !void {
    if (!priced or pack.kind != .gpu) return;
    var est: u64 = 0;
    if (t.weights.residentBytesOf()) |f| {
        // The engine's tensor visitor over the staged pack, as its preflight hands it.
        var pv: kit_resident.PackVisitor = .{ .io = pack.staged.io, .gpa = std.heap.c_allocator, .model_dir = pack.staged.path, .keep = .{ .p = &pack.parsed, .key = t.weights.keep_key } };
        const tensors = pv.visitor();
        const v = f(&pack.parsed, .of(""), pack.kind, &tensors, &est);
        if (!v.isOk()) return fail(pack.name, "resident_bytes_of refuses its own fixture", v.why);
    } else {
        const f = t.weights.residentBytesOn() orelse return;
        // `shards` is what the ABI names: the safetensors bytes the staged pack's index names, as the engine's
        // preflight hands it (after any rewrite of the staged files, `Opts.quantize_experts`).
        const shards = resident_weights.shardBytes(pack.staged.io, pack.staged.path);
        if (!f(&pack.parsed, .of(pack.staged.path), .of(""), shards, pack.kind, &est).isOk()) return;
    }
    _ = mlx.mlx_synchronize(pack.stream);
    var now: usize = 0;
    _ = mlx.mlx_get_active_memory(&now);
    const kept = now -| pack.active_before_load;
    if (est != kept) {
        priceGap(pack.name, "the load keeps other bytes than its resident_bytes_on", 0, kept, est);
        return error.Conformance;
    }
}

/// The recorder slot a fixture's load is measured in, past the ones a reserve opens.
const load_account: u32 = accounts.max - 3;

/// The load's price as the engine's preflight makes it over the staged pack (`sdk/bill/load.zig`: the kept bytes the
/// plugin's resident bill names, else the shards', and the largest join and the transient beside them) against the
/// load's measured peak, listed per plugin. GAP: the load held more than its price.
fn listLoadPrice(t: *const model_abi.ModelTable, pack: *const Loaded) !void {
    if (pack.kind != .gpu) return;
    const io = pack.staged.io;
    const gpa = std.heap.c_allocator;
    const shards = resident_weights.shardBytes(io, pack.staged.path);
    var exact = shards;
    var pv: kit_resident.PackVisitor = .{ .io = io, .gpa = gpa, .model_dir = pack.staged.path, .keep = .{ .p = &pack.parsed, .key = t.weights.keep_key } };
    const tensors = pv.visitor();
    const v: Verdict = if (t.weights.residentBytesOf()) |f|
        f(&pack.parsed, .of(""), pack.kind, &tensors, &exact)
    else if (t.weights.residentBytesOn()) |f|
        f(&pack.parsed, .of(pack.staged.path), .of(""), shards, pack.kind, &exact)
    else if (t.weights.resident_bytes) |f|
        f(&pack.parsed, .of(pack.staged.path), .of(""), shards, &exact)
    else
        .ok;
    if (!v.isOk()) return fail(pack.name, "its resident bill refuses its own fixture", v.why);
    const pt = load_price.packTransient(io, gpa, pack.staged.path, .{ .p = &pack.parsed, .key = t.weights.keep_key });
    const claim: load_price.LoadClaim = .{ .exact = exact, .join = pt.join, .transient = load_price.loadTransientBytes(pt, 0, 0, 0) };
    std.debug.print("conformance load: plugin {s}: {s}; peak {d} B of price {d} B (exact {d}, largest join {d}, transient {d})\n", .{ pack.name, if (pack.load_peak > claim.figure()) "GAP" else "OK", pack.load_peak, claim.figure(), claim.exact, claim.join, claim.transient });
}

/// Whether the engine serves this device's plugins on the GPU stream: it runs Metal kernels there.
fn servesGpu() bool {
    return !mlx.noGpuBackend() and !mlx.virtualGpu();
}

/// `bill` is pure and called from any thread: the same Bills on two threads at once as on one, at several contexts.
fn expectBillOnTwoThreads(name: []const u8, t: *const model_abi.ModelTable, p: *const model_abi.Parsed, kind: model_abi.StreamKind) !void {
    const contexts = [_]u64{ 1, 4096, 65_536, 1 << 20 };
    const Run = struct {
        fn bills(tt: *const model_abi.ModelTable, pp: *const model_abi.Parsed, k: model_abi.StreamKind, out: *[contexts.len]model_abi.Bill) void {
            for (contexts, out) |c, *b| {
                b.* = .{};
                tt.bill(pp, &.{ .context = c, .stream_kind = k }, b);
            }
        }
    };
    var one: [contexts.len]model_abi.Bill = undefined;
    Run.bills(t, p, kind, &one);
    var left: [contexts.len]model_abi.Bill = undefined;
    var right: [contexts.len]model_abi.Bill = undefined;
    const th = try std.Thread.spawn(.{}, Run.bills, .{ t, p, kind, &left });
    Run.bills(t, p, kind, &right);
    th.join();
    for (one, left, right) |o, l, r| inline for (@typeInfo(model_abi.Bill).@"struct".field_names) |f| {
        if (!std.meta.eql(@field(o, f), @field(l, f)) or !std.meta.eql(@field(o, f), @field(r, f))) return fail(name, "bill differs on two threads at once: " ++ f, .{});
    };
}

/// What `cache` holds by the price's terms, and the capacity the full layers' and the ring layers' buffers are at.
const HeldKv = struct { full: u64 = 0, ring: u64 = 0, state: u64 = 0, ring_ask: u32 = 0, full_cap: u64 = 0, ring_cap: u64 = 0 };

/// What `cache` holds by the price's terms; a sliding layer without a ring (`ring` 0) is held as a full layer is.
fn heldKv(cache: *const test_cache.TestCache, layout: ?[]const model_abi.LayerCache, n_layers: u32, ring: u32) HeldKv {
    var h: HeldKv = .{};
    for (0..n_layers) |i| {
        const got = cache.held(i);
        h.state += got.state;
        if (got.ring != 0) h.ring_ask = got.ring;
        const l: model_abi.LayerCache = if (layout) |ls| ls[i] else .{};
        if (l.kv_source >= 0) continue;
        const as_ring = l.kind == .sliding and ring > 0;
        if (l.kind != .full and l.kind != .sliding) continue;
        if (as_ring) {
            h.ring += got.kv;
            h.ring_cap = @max(h.ring_cap, got.cap);
        } else {
            h.full += got.kv;
            h.full_cap = @max(h.full_cap, got.cap);
        }
    }
    return h;
}

/// A plugin that streams its experts (`Caps.experts_stream`) serves the same logits streamed as in memory, over its
/// fixture with the routed experts affine 8-bit (what the stream reads). The streamed load's map holds them zeroed, so
/// only a load that reads them from the pack matches.
pub fn expectStreamedExperts(io: std.Io, a: Allocator, name: []const u8, t: *const model_abi.ModelTable, fx: fixture.Fixture) !void {
    // Said, not skipped: the registry runs every plugin in one test, and a skip would end it at the first.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) {
        std.debug.print("conformance: plugin {s}: streamed experts unchecked here (no expert streamer or no real GPU)\n", .{name});
        return;
    }
    var resident = try Loaded.openWith(io, a, name, t, fx, .{ .quantize_experts = true, .gpu = true });
    defer resident.close();
    var live = try Loaded.openWith(io, a, name, t, fx, .{ .quantize_experts = true, .zero_experts = true, .gpu = true, .settings = "{\"stream_experts\":true}" });
    defer live.close();
    try expectSameLogits(name, try promptThenStep(a, &resident), try promptThenStep(a, &live), "streamed experts serve other logits than the same experts in memory");
    // A batched decode over two row groups of 8 (GLM's) serves streamed what it serves in memory; a streamed load may
    // run single-flight (refused `unsupported`). A fixture's few experts all fit the transient rows, so this cannot
    // see a fetch rewrite rows a pending group still reads (glm5_next evaluates each group first).
    if (model_abi.declaresMode(resident.parsed.caps, .batched_rows)) {
        const want = (try batchedStep(a, &resident, 16)) orelse return fail(name, "a declared batched decode is refused", .{});
        if (try batchedStep(a, &live, 16)) |got| try expectSameLogits(name, want, got, "a batched decode over streamed experts serves other logits than in memory");
    }
    // Logits cannot see a load that keeps its experts too: the zeroed copies the map holds stay unread.
    for (live.zeroed.items) |z| {
        var read = false;
        _ = mlx._mlx_array_is_available(&read, z);
        if (read) return fail(name, "a streamed load made the experts it streams resident", .{});
    }
}

fn expectSameLogits(name: []const u8, want: []const f32, got: []const f32, comptime why: []const u8) !void {
    var top: f32 = 0;
    var diff: f32 = 0;
    for (want, got) |w, g| {
        top = @max(top, @abs(w));
        diff = @max(diff, @abs(w - g));
    }
    if (!(diff <= 1e-3 * @max(1, top))) {
        std.debug.print("conformance: plugin {s}: streamed logits differ by {d} (largest {d})\n", .{ name, diff, top });
        return fail(name, why, .{});
    }
}

/// The logits of one batched decode step over `n` fresh slots, a token each; null when the load refuses the mode.
fn batchedStep(a: Allocator, pack: *Loaded, n: u32) !?[]f32 {
    const vocab = pack.parsed.shell.vocab_size;
    const tokens = try a.alloc(u32, n);
    const slot_ids = try a.alloc(u32, n);
    const positions = try a.alloc(u32, n);
    for (tokens, slot_ids, 0..) |*tok, *s, i| {
        tok.* = @intCast((i * 7 + 1) % vocab);
        s.* = @intCast(i);
    }
    @memset(positions, 0);
    const caches = try a.alloc(test_cache.TestCache, n);
    const handles = try a.alloc(model_abi.Handle, n);
    for (caches, handles) |*c, *h| {
        c.* = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
        h.* = c.handle();
    }
    defer for (caches) |*c| c.deinit();
    var fo: model_abi.ForwardOut = .{};
    const v = pack.table.forward(pack.model, &.{ .mode = .batched_rows, .logits = .last_row, .rows = 1, .tokens = .of(tokens), .slots = .of(slot_ids), .positions = .of(positions), .caches = .of(handles), .cache_ops = &test_cache.ops }, &fo);
    if (v.code == .unsupported and fo.logits.ctx == null) return null;
    // A fixture's bank (a row or two) is too small for MLX's row-block class a wide batch takes; a pack's holds dozens.
    if (std.mem.eql(u8, v.why.slice(), "StreamedBankTooFewRows")) return null;
    try expectOk(pack.name, "batched decode over streamed experts", v);
    if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
    const l = try consumeF32(a, fo.logits);
    if (l.len != n * vocab) return fail(pack.name, "batched logits are not [slots, vocab]", .{});
    return l;
}

/// The logits of a four-token prompt (last row) then of one decode step on its cache, back to back.
fn promptThenStep(a: Allocator, pack: *Loaded) ![]f32 {
    const vocab = pack.parsed.shell.vocab_size;
    var cache = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const out = try a.alloc(f32, 2 * vocab);
    for ([_]u32{ 4, 1 }, [_]u32{ 0, 4 }, 0..) |rows, pos, k| {
        const tokens = try a.alloc(u32, rows);
        for (tokens, 0..) |*tok, i| tok.* = tokenAt(pos + i, vocab);
        const handles = [_]model_abi.Handle{cache.handle()};
        var fo: model_abi.ForwardOut = .{};
        const mode: model_abi.Mode = if (rows > 1) .prefill else .decode;
        try expectOk(pack.name, "forward over streamed experts", pack.table.forward(pack.model, &.{ .mode = mode, .rows = rows, .tokens = .of(tokens), .slots = .of(&[_]u32{0}), .positions = .of(&[_]u32{pos}), .caches = .of(&handles), .cache_ops = &test_cache.ops }, &fo));
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
        const l = try consumeF32(a, fo.logits);
        if (l.len != vocab) return fail(pack.name, "logits are not [1, vocab]", .{});
        @memcpy(out[k * vocab ..][0..vocab], l);
    }
    return out;
}

fn expectParsed(name: []const u8, p: *const model_abi.Parsed) !void {
    inline for (.{ "shell", "chat", "tokenizer", "cache", "spec", "placeholder_ids", "embed", "weights" }) |field| {
        if (@field(p, field).size != @sizeOf(@TypeOf(@field(p, field)))) return fail(name, "parsed " ++ field ++ " has another size", .{});
    }
    if (p.size != @sizeOf(model_abi.Parsed)) return fail(name, "parsed has another size", .{});
    const s = p.shell;
    if (s.vocab_size == 0 or s.hidden_size == 0 or s.num_hidden_layers == 0) return fail(name, "shell lacks its dimensions", .{});
    if (s.eos_count > model_abi.max_eos or p.tokenizer.extra_eos_count > model_abi.max_eos) return fail(name, "an eos count past its array", .{});
}

/// One forward per mode: a declared mode returns [R, vocab] finite logits (an encoder: its hidden rows), an
/// undeclared one is refused `unsupported`.
fn expectForward(a: Allocator, pack: *Loaded, mode: model_abi.Mode) !void {
    const name = pack.name;
    const vocab = pack.parsed.shell.vocab_size;
    const slots: u32, const rows: u32, const logits: model_abi.Logits = switch (mode) {
        .prefill => .{ 1, 4, .last_row },
        .decode => .{ 1, 1, .last_row },
        .verify => .{ 1, 3, .all_rows },
        .batched_rows => .{ 2, 1, .last_row },
    };
    const tokens = try a.alloc(u32, slots * rows);
    for (tokens, 0..) |*tok, i| tok.* = @intCast((i * 7 + 1) % vocab);
    const slot_ids = try a.alloc(u32, slots);
    for (slot_ids, 0..) |*s, i| s.* = @intCast(i);
    const positions = try a.alloc(u32, slots);
    @memset(positions, 0);
    // Each slot reads and writes a plain cache through `cache_ops`, as the engine's slots do.
    const caches = try a.alloc(test_cache.TestCache, slots);
    const handles = try a.alloc(model_abi.Handle, slots);
    for (caches, handles) |*c, *h| {
        c.* = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
        h.* = c.handle();
    }
    defer for (caches) |*c| c.deinit();
    var out: model_abi.ForwardOut = .{};
    const v = pack.table.forward(pack.model, &.{ .mode = mode, .logits = logits, .rows = rows, .tokens = .of(tokens), .slots = .of(slot_ids), .positions = .of(positions), .caches = .of(handles), .cache_ops = &test_cache.ops }, &out);
    if (!model_abi.declaresMode(pack.parsed.caps, mode)) {
        if (v.code != .unsupported or out.logits.ctx != null) return fail(name, "an undeclared forward mode is not refused unsupported", .{});
        return;
    }
    try expectOk(name, "forward in a declared mode", v);
    if (pack.parsed.caps.embed) return expectHidden(name, a, out, slots, rows, pack.parsed.shell.hidden_size);
    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    const x: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    if (x.ctx == null) return fail(name, "forward returned no logits", .{});
    const want_rows = if (logits == .last_row) slots else slots * rows;
    const shape = mlx.mlx_array_shape(x);
    if (mlx.mlx_array_ndim(x) != 2 or shape[0] != want_rows or shape[1] != vocab) {
        _ = mlx.mlx_array_free(x);
        return fail(name, "logits are not [rows, vocab]", .of(@tagName(mode)));
    }
    for (try consumeF32(a, out.logits)) |l| if (!std.math.isFinite(l)) return fail(name, "non-finite logits", .of(@tagName(mode)));
}

/// An encoder's prefill: finite hidden rows `[slots, rows, hidden]` (logits, if any, are freed unread).
fn expectHidden(name: []const u8, a: Allocator, out: model_abi.ForwardOut, slots: u32, rows: u32, hidden: u32) !void {
    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
    const x: mlx.mlx_array = .{ .ctx = out.hidden.ctx };
    if (x.ctx == null) return fail(name, "an encoder forward returned no hidden rows", .{});
    const shape = mlx.mlx_array_shape(x);
    if (mlx.mlx_array_ndim(x) != 3 or shape[0] != slots or shape[1] != rows or shape[2] != hidden) {
        _ = mlx.mlx_array_free(x);
        return fail(name, "hidden rows are not [slots, rows, hidden]", .{});
    }
    for (try consumeF32(a, out.hidden)) |h| if (!std.math.isFinite(h)) return fail(name, "non-finite hidden rows", .{});
}

/// The exactness contracts a plugin declares in its caps (drafted == plain, resumed == cold, concurrent == solo), on
/// an engine serving its pack. `expectModel` calls it once an engine serves plugins (P8: the MLX table over
/// `Pack.staged.path`, and the gate model env-gated).
pub fn expectExactness(engine: *const engine_abi.Engine, fx: exactness.Fixture, caps: model_abi.Caps) !void {
    try exactness.expect(engine, fx, .declaredBy(caps));
}

// ── media ──

/// Counts the host callbacks of a job; `leave` makes the client go away at the first boundary.
const Recorder = struct {
    reports: u32 = 0,
    boundaries: u32 = 0,
    leave: bool = false,

    fn progress(self: *Recorder) media_abi.Progress {
        return .{ .ctx = self, .report = report, .boundary = boundary };
    }
    fn report(ctx: ?*anyopaque, _: Str, _: u32, _: u32) callconv(.c) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx.?));
        self.reports += 1;
    }
    fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
        const self: *Recorder = @ptrCast(@alignCast(ctx.?));
        self.boundaries += 1;
        return self.leave;
    }
};

fn expectMedia(io: std.Io, a: Allocator, subject: Subject, t: *const media_abi.MediaTable) !void {
    const name = subject.name;
    try expectHead(subject, media_abi.MediaTable, media_abi.version, t);
    const fx = subject.fixture;
    var staged = try Staged.init(io, a, fx);
    defer staged.deinit();
    const dir = &staged.dir;
    const none: fixture.MemDir = .{ .files = &.{} };
    const empty = none.packDir();

    const mt = if (fx.file("config.json")) |cfg| try sdk_plugin.modelTypeOf(a, cfg) else "";
    if (t.claims(.of(mt), dir) == .no) return fail(name, "does not claim its own fixture", .{});
    if (t.claims(.of("conformance_stranger"), &empty) != .no) return fail(name, "claims a stranger's pack", .{});
    if (t.required_file.len != 0 and !dir.has(t.required_file.slice())) return fail(name, "its fixture lacks the required file", t.required_file);

    var caps: media_abi.MediaCaps = .{};
    t.caps(dir, &caps);
    if (caps.size != @sizeOf(media_abi.MediaCaps) or caps.routes.size != @sizeOf(media_abi.Routes)) return fail(name, "caps have another size", .{});
    const machine: media_abi.Machine = .{};
    if (t.bill_load(dir, &machine) == 0) return fail(name, "bills a load at zero bytes", .{});
    if (t.bill_request(dir, &machine, .of(fx.body)) != t.bill_request(dir, &machine, .of(fx.body))) return fail(name, "request bill is not deterministic", .{});

    // A virtual GPU refuses the job's kernels (its threadgroup caps): the checks above are the proof there.
    if (mlx.virtualGpu()) return;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var why: Verdict = .{};
    const e = t.load(&.{ .model_dir = .of(staged.path), .dir = dir, .stream = .{ .ctx = s.ctx } }, &why) orelse return fail(name, "load of its fixture", why.why);
    defer t.unload(e);
    if (t.set_loras) |f| try expectOk(name, "clearing the LoRA stack", f(e, .{}));

    var msg_buf: [512]u8 = undefined;
    var msg_len: usize = 0;
    const inputs = try a.alloc(Str, fx.inputs.len);
    for (inputs, fx.inputs) |*i, x| i.* = .of(x);
    const req: media_abi.Request = .{ .body = .of(fx.body), .inputs = .of(inputs), .model_id = .of(name), .message = .{ .ptr = &msg_buf, .cap = msg_buf.len, .len = &msg_len }, .dir = dir };
    var rec: Recorder = .{};
    try expectOk(name, "a job on its fixture", t.step(e, &req, &rec.progress()));
    if (rec.reports == 0 or rec.boundaries == 0) return fail(name, "a job never reports progress or yields at a boundary", .{});
    var bytes: Str = .{};
    try expectOk(name, "encode", t.encode(e, &bytes));
    if (bytes.len == 0) return fail(name, "encode returned no bytes", .{});

    if (t.step_batch) |batch| {
        const reqs = [_]media_abi.Request{ req, req };
        var out: [2]Verdict = undefined;
        var results: [2]Str = undefined;
        var brec: Recorder = .{};
        batch(e, .of(&reqs), &out, &results, &brec.progress());
        for (out, results) |bv, r| {
            try expectOk(name, "a merged job on its fixture", bv);
            if (r.len == 0) return fail(name, "a merged job returned no bytes", .{});
        }
    }

    var gone: Recorder = .{ .leave = true };
    const v = t.step(e, &req, &gone.progress());
    if (v.isOk() or v.why.len == 0) return fail(name, "a job whose client left is not stopped by name", .{});
}

// ── quant ──

fn expectQuant(s: Subject, t: *const quant_abi.QuantTable) !void {
    const name = s.name;
    try expectHead(s, quant_abi.QuantTable, quant_abi.version, t);
    const fx = s.fixture;
    const mem: fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    const config = fx.file("config.json") orelse "{}";
    if (t.claims(.of(fx.block), .of(config)) == .no) return fail(name, "does not claim its own block", .of(fx.block));
    if (t.claims(.of("{}"), .of("{}")) != .no) return fail(name, "claims an empty block", .{});
    try expectOk(name, "validate of its own block", t.validate(.of(fx.block), .of(config), &dir));
}

// ── claims across plugins ──

/// Every pack has at most one claimant at the top rank (`by_marker` > `by_type`); two fail, naming them.
pub fn expectOneClaimant(list: []const sdk_plugin.Entry, packs: []const fixture.File) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ranks = try a.alloc(Claim, list.len);
    for (packs) |pack| {
        const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = pack.bytes }} };
        const dir = mem.packDir();
        const got = sdk_plugin.claimsOf(list, try sdk_plugin.modelTypeOf(a, pack.bytes), pack.bytes, &dir, ranks);
        _ = common.pick(got) catch {
            const top = std.mem.max(u8, std.mem.sliceAsBytes(got));
            std.debug.print("claims: {s} is claimed at one rank by", .{pack.name});
            for (list, got) |e, c| if (@intFromEnum(c) == top) std.debug.print(" {s}", .{e.plugin.name});
            std.debug.print("\n", .{});
            return error.TwoClaimants;
        };
    }
}

// ── tests ──

fn fakeModel(comptime name: []const u8, comptime claims: *const fn (Str, Str, *const common.PackDir) callconv(.c) Claim) model_abi.ModelTable {
    return .{ .name = .of(name), .claims = claims, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
}

fn claimsByMarker(_: Str, config_json: Str, _: *const common.PackDir) callconv(.c) Claim {
    return if (std.mem.indexOf(u8, config_json.slice(), "\"num_attention_heads_per_layer\"") != null) .by_marker else .no;
}

const laguna_pack: fixture.File = .{ .name = "laguna.json", .bytes = @embedFile("../../fixtures/model-configs/laguna.json") };
const gemma_pack: fixture.File = .{ .name = "gemma3-text.json", .bytes = @embedFile("../../fixtures/model-configs/gemma3-text.json") };

test "conformance claims: two type claims on one fixture pack fail; a marker claim outranks a type claim" {
    const by_type = comptime fakeModel("laguna", sdk_plugin.claimsByType(&.{"laguna"}));
    const twin = comptime fakeModel("laguna_twin", sdk_plugin.claimsByType(&.{"laguna"}));
    const marker = comptime fakeModel("flint_like", claimsByMarker);
    const gemma = comptime fakeModel("gemma3", sdk_plugin.claimsByType(&.{"gemma3_text"}));
    const packs = [_]fixture.File{ laguna_pack, gemma_pack };

    try expectOneClaimant(&.{ .{ .plugin = .{ .name = "laguna", .kind = .model }, .model = &by_type }, .{ .plugin = .{ .name = "gemma3", .kind = .model }, .model = &gemma } }, &packs);
    try testing.expectError(error.TwoClaimants, expectOneClaimant(&.{
        .{ .plugin = .{ .name = "laguna", .kind = .model }, .model = &by_type },
        .{ .plugin = .{ .name = "laguna_twin", .kind = .model }, .model = &twin },
    }, &packs));

    // The marker claimant wins laguna.json over the type claimant, and the claims pick names it.
    const list = [_]sdk_plugin.Entry{
        .{ .plugin = .{ .name = "laguna", .kind = .model }, .model = &by_type },
        .{ .plugin = .{ .name = "flint_like", .kind = .model }, .model = &marker },
    };
    try expectOneClaimant(&list, &packs);
    var ranks: [2]Claim = undefined;
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = laguna_pack.bytes }} };
    const dir = mem.packDir();
    try testing.expectEqual(@as(?usize, 1), try common.pick(sdk_plugin.claimsOf(&list, "laguna", laguna_pack.bytes, &dir, &ranks)));
}
