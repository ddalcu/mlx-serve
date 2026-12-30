//! The kit's proof: the example plugins, built from the staged kit by `zig build test` (build/kit.zig hands their
//! folder over as `MLX_SERVE_KIT_PLUGINS`), are installed into a scratch plugins folder, loaded by the loader, and pass
//! the conformance suite; the model example's KV cache is read and written across the dylib boundary.

const std = @import("std");
const env = @import("../../env.zig");
const loader = @import("loader.zig");
const cli = @import("cli.zig");
const conformance = @import("../../sdk/testing/conformance.zig");
const test_cache = @import("../../sdk/testing/cache_ops.zig");
const sdk_dylib = @import("../../sdk/dylib.zig");
const dylib_abi = @import("../../abi/dylib.zig");
const model_abi = @import("../../abi/plugin.zig");
const lane_qmm = @import("../../sdk/blocks/qmm/lane_qmm.zig");
const media_abi = @import("../../abi/media.zig");
const host_abi = @import("../../abi/host.zig");
const host_process = @import("../../sdk/host_process.zig");
const mlx = @import("../../mlx/ffi.zig");
const Trunk = @import("../../sdk/bases/trunk.zig").Trunk;
/// In the loader's order (file names sorted).
const examples = [_][]const u8{ "_example", "_example_engine", "_example_media", "_example_quant" };

const testing = std.testing;

/// The scratch plugins folder with every example installed, their receipts, and the loaded set.
const Installed = struct {
    tmp: testing.TmpDir,
    arena: *std.heap.ArenaAllocator,
    receipts: [examples.len]loader.Receipt = undefined,
    set: loader.Set = .{},

    fn init() !Installed {
        const built = std.mem.span(env.get(.MLX_SERVE_KIT_PLUGINS) orelse return error.SkipZigTest);
        const arena = try testing.allocator.create(std.heap.ArenaAllocator);
        arena.* = .init(testing.allocator);
        var self: Installed = .{ .tmp = testing.tmpDir(.{}), .arena = arena };
        errdefer self.deinit();
        const a = arena.allocator();
        const dir = try self.path("plugins");
        for (examples, &self.receipts) |ex, *r| {
            const src = try std.fmt.allocPrint(a, "{s}/{s}/lib/lib{s}.dylib", .{ built, ex, ex });
            switch (try cli.install(testing.io, a, src, dir, &yes)) {
                .ok => |got| r.* = got,
                .refused => |why| {
                    std.debug.print("install {s}: {s}\n", .{ ex, why });
                    return error.Refused;
                },
            }
        }
        self.set = try loader.loadDir(testing.io, testing.allocator, dir, .{ .enabled = true }, @import("mlx_stamp").bytes);
        return self;
    }
    fn yes(_: std.Io, _: cli.Pending) bool {
        return true;
    }
    /// `rel` under the scratch folder (in the arena).
    fn path(self: *Installed, rel: []const u8) ![]const u8 {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = buf[0..try self.tmp.dir.realPath(testing.io, &buf)];
        return std.fs.path.join(self.arena.allocator(), &.{ root, rel });
    }
    fn deinit(self: *Installed) void {
        self.set.deinit(testing.allocator);
        self.tmp.cleanup();
        self.arena.deinit();
        testing.allocator.destroy(self.arena);
    }
};

test "kit examples: built from the kit, installed with receipts, loaded, negotiated, and conformant" {
    var inst = try Installed.init();
    defer inst.deinit();
    for (inst.set.refused.items) |r| std.debug.print("refused {s}: {s}\n", .{ r.path, r.why });
    try testing.expectEqual(@as(usize, 0), inst.set.refused.items.len);
    try testing.expectEqual(examples.len, inst.set.plugins.items.len);
    for (inst.set.plugins.items, examples) |p, ex| {
        try testing.expectEqualStrings(ex, p.name());
        try cli.checkPlugin(testing.io, testing.allocator, p);
    }
    try testing.expectEqual(dylib_abi.Kind.media, inst.set.plugins.items[2].manifest.kind);
    // The receipt Settings lists: the plugin's own version and the file's signer beside its hash.
    for (inst.receipts, inst.set.plugins.items) |r, p| {
        try testing.expectEqualStrings("0.1.0", r.version);
        if (p.manifest.kind == .model or p.manifest.kind == .media) try testing.expectEqualStrings(p.name(), r.model_types[0]);
        try testing.expectEqualStrings(&p.sha256, r.sha256);
        try testing.expect(r.signature.len > 0);
    }
    try testing.expect(inst.set.entries.items[0].model != null and inst.set.entries.items[3].quant != null);
}

test "kit examples: a changed install is refused by its receipt; a disabled one is not opened" {
    var inst = try Installed.init();
    defer inst.deinit();
    const dir = try inst.path("plugins");
    // Another plugin's bytes under this name: the hash no longer matches the receipt.
    var plugins = try inst.tmp.dir.openDir(testing.io, "plugins", .{});
    defer plugins.close(testing.io);
    const other = try plugins.readFileAlloc(testing.io, "_example_quant.dylib", testing.allocator, .limited(1 << 30));
    defer testing.allocator.free(other);
    // A new file renamed over it: this process has the old one mapped.
    try plugins.writeFile(testing.io, .{ .sub_path = "swap.tmp", .data = other });
    try plugins.rename("swap.tmp", plugins, "_example_media.dylib", testing.io);
    var set = try loader.loadDir(testing.io, testing.allocator, dir, .{ .enabled = true, .disabled = &.{ "_example", "_example_engine" } }, @import("mlx_stamp").bytes);
    defer set.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), set.plugins.items.len);
    try testing.expectEqualStrings("_example_quant", set.plugins.items[0].name());
    try testing.expectEqual(@as(usize, 1), set.refused.items.len);
    try testing.expectEqualStrings("changed since it was installed (hash differs from its receipt)", set.refused.items[0].why);
    // Built against another MLX: refused by negotiation.
    var stale = try loader.loadDir(testing.io, testing.allocator, dir, .{ .enabled = true, .disabled = &.{"_example_media"} }, "mlx=another");
    defer stale.deinit(testing.allocator);
    // The engine never calls MLX: another MLX leaves it loading.
    try testing.expectEqual(@as(usize, 1), stale.plugins.items.len);
    try testing.expectEqualStrings("_example_engine", stale.plugins.items[0].name());
    try testing.expectEqualStrings("plugin was built against another MLX: rebuild it with this release's kit", stale.refused.items[0].why);
    // A rebuild fixes that one, not the changed hash.
    try testing.expect(stale.refused.items[0].rebuild and !set.refused.items[0].rebuild);
}

/// The last row's logits of `tokens` fed as `chunks` forwards (prefill, then decode steps) on one fresh cache.
fn lastLogits(pack: *conformance.Loaded, tokens: []const u32, first_chunk: usize) ![]f32 {
    var cache = try test_cache.TestCache.init(testing.allocator, pack.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const h = [_]model_abi.Handle{cache.handle()};
    var at: usize = 0;
    var logits: []f32 = &.{};
    while (at < tokens.len) {
        const n = if (at == 0) first_chunk else 1;
        var out: model_abi.ForwardOut = .{};
        const pos = [_]u32{@intCast(at)};
        const v = pack.table.forward(pack.model, &.{ .mode = if (n > 1) .prefill else .decode, .rows = @intCast(n), .tokens = .of(tokens[at..][0..n]), .slots = .of(&[_]u32{0}), .positions = .of(&pos), .caches = .of(&h), .cache_ops = &test_cache.ops }, &out);
        if (!v.isOk()) return error.ForwardRefused;
        testing.allocator.free(logits);
        logits = try conformance.consumeF32(testing.allocator, out.logits);
        at += n;
    }
    return logits;
}

test "kit examples: the model plugin's cache crosses the boundary (prefill then decode equals one prefill)" {
    var inst = try Installed.init();
    defer inst.deinit();
    const p = inst.set.plugins.items[0];
    const m = p.manifest;
    var f: dylib_abi.Fixture = .{};
    try testing.expect(m.fixture(&f).isOk());
    defer m.fixture_free(&f);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try conformance.Loaded.open(testing.io, arena.allocator(), p.name(), @ptrCast(@alignCast(m.table)), try sdk_dylib.filesOf(arena.allocator(), &f));
    defer pack.close();
    const tokens = [_]u32{ 1, 5, 9, 3, 30, 2 };
    const whole = try lastLogits(&pack, &tokens, tokens.len);
    defer testing.allocator.free(whole);
    const stepped = try lastLogits(&pack, &tokens, 2);
    defer testing.allocator.free(stepped);
    try testing.expectEqual(@as(usize, 260), whole.len);
    for (whole, stepped) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4);
}

test "kit examples: the model plugin's fixture written as a pack is one it claims and parses" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[0];
    const pack = try inst.path("pack");
    try cli.writeFixture(testing.io, a, p, pack);
    for ([_][]const u8{ "config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors" }) |f|
        try inst.tmp.dir.access(testing.io, try std.fs.path.join(a, &.{ "pack", f }), .{});
    try testing.expectEqualStrings("_example, 2 layers, hidden 16, vocab 260 (by_type)", try cli.checkPack(testing.io, a, p, pack));
    // The media example claims nothing of a model pack.
    try testing.expectError(error.NotClaimed, cli.checkPack(testing.io, a, inst.set.plugins.items[2], pack));
}

test "kit examples: a quant plugin's pack is claimed and validated" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[3];
    const pack = try inst.path("quant-pack");
    try inst.tmp.dir.createDirPath(testing.io, "quant-pack");
    const good = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"mode\":\"_example_quant\",\"bits\":4,\"group_size\":64}}";
    try inst.tmp.dir.writeFile(testing.io, .{ .sub_path = "quant-pack/config.json", .data = good });
    try testing.expectEqualStrings("claimed (by_type), validated the quantization block", try cli.checkPack(testing.io, a, p, pack));

    const fallback = "{\"quantization_config\":{\"mode\":\"other\"},\"quantization\":{\"mode\":\"_example_quant\",\"bits\":4,\"group_size\":64}}";
    try inst.tmp.dir.writeFile(testing.io, .{ .sub_path = "quant-pack/config.json", .data = fallback });
    try testing.expectEqualStrings("claimed (by_type), validated the quantization block", try cli.checkPack(testing.io, a, p, pack));

    const invalid = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"mode\":\"_example_quant\",\"bits\":3,\"group_size\":64}}";
    try inst.tmp.dir.writeFile(testing.io, .{ .sub_path = "quant-pack/config.json", .data = invalid });
    try testing.expectError(error.ValidateRefused, cli.checkPack(testing.io, a, p, pack));

    const other = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"mode\":\"other\",\"bits\":4,\"group_size\":64}}";
    try inst.tmp.dir.writeFile(testing.io, .{ .sub_path = "quant-pack/config.json", .data = other });
    try testing.expectError(error.NotClaimed, cli.checkPack(testing.io, a, p, pack));
}

test "kit examples: a plugin with no fixture is told apart from one failing the suite, and its pack still checks" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[0];
    const pack = try inst.path("pack");
    try cli.writeFixture(testing.io, a, p, pack);
    // The model example as a plugin whose packs have no tiny form: `plugin check --model` checks the pack alone.
    var m = p.manifest.*;
    m.fixture = &noFixture;
    var bare = p;
    bare.manifest = &m;
    try testing.expectError(error.NoFixture, cli.checkPlugin(testing.io, testing.allocator, bare));
    try testing.expectEqualStrings("_example, 2 layers, hidden 16, vocab 260 (by_type)", try cli.checkPack(testing.io, a, bare, pack));
}

fn noFixture(_: *dylib_abi.Fixture) callconv(.c) dylib_abi.Verdict {
    return dylib_abi.Verdict.refuse(.unsupported, "no tiny form");
}

test "kit examples: a model's fixture load gets a Host table in a test process and under plugin check, as served" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[0];
    // The model example behind a load that refuses to run without a table.
    HostProbe.inner = @ptrCast(@alignCast(p.manifest.table));
    HostProbe.table = HostProbe.inner.*;
    HostProbe.table.load = &HostProbe.load;
    var m = p.manifest.*;
    m.table = &HostProbe.table;
    var probe = p;
    probe.manifest = &m;
    var f: dylib_abi.Fixture = .{};
    try testing.expect(m.fixture(&f).isOk());
    defer m.fixture_free(&f);
    var pack = try conformance.Loaded.open(testing.io, a, p.name(), &HostProbe.table, try sdk_dylib.filesOf(a, &f));
    pack.close();
    try cli.checkPlugin(testing.io, testing.allocator, probe);
}

/// The model example behind a load that refuses to run without a `Host` table; `seen` is the last load's.
const HostProbe = struct {
    var inner: *const model_abi.ModelTable = undefined;
    var table: model_abi.ModelTable = undefined;
    var seen: ?*const host_abi.Host = null;

    fn load(ctx: *const model_abi.LoadCtx, out: *model_abi.Verdict) callconv(.c) ?*anyopaque {
        seen = ctx.host;
        _ = @import("../../sdk/host.zig").Host.of(ctx.host) catch {
            out.* = model_abi.Verdict.refuse(.failed, "host probe: no Host table");
            return null;
        };
        return inner.load(ctx, out);
    }
};

// Bar: the table the server publishes (`plugin_host_impl.options`, built by `host_process`) answers `format_claimant`
// where a kit dylib reads it (`host_process.process()`), and a model fixture load that reads its pack's format through
// it passes conformance and `plugin check`. Red where `host_process.Builtin` leaves `format_claimant` out.
test "kit examples: plugin check hands a model's fixture load the process's Host table, so a load that reads its pack through format_claimant passes" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[0];
    // The model example, its load first asking the host for the format of its pack's block (an outside runner's way).
    FormatProbe.inner = @ptrCast(@alignCast(p.manifest.table));
    FormatProbe.table = FormatProbe.inner.*;
    FormatProbe.table.load = &FormatProbe.load;
    var m = p.manifest.*;
    m.table = &FormatProbe.table;
    var probe = p;
    probe.manifest = &m;
    // The server's table published, as `main.zig` publishes it before `plugin check` runs (`processHost`).
    var published: PublishedHost = .{};
    published.initWith(@import("../plugin_host_impl.zig").options(testing.allocator, null));
    defer published.deinit();
    const h = try host_process.process();
    try testing.expectEqual(published.b.host(), h);
    try testing.expect(host_abi.formatClaimantOf(h) != null);

    var f: dylib_abi.Fixture = .{};
    try testing.expect(m.fixture(&f).isOk());
    defer m.fixture_free(&f);
    // A conformance load handed no Host gets the process's table.
    FormatProbe.seen = null;
    try conformance.expectSubject(testing.io, a, .{ .name = p.name(), .table = .{ .model = &FormatProbe.table }, .fixture = try sdk_dylib.filesOf(a, &f) });
    try testing.expectEqual(@as(?*const host_abi.Host, h), FormatProbe.seen);
    // `plugin check` hands it the process's own table, as a served load gets it.
    FormatProbe.seen = null;
    try cli.checkPlugin(testing.io, testing.allocator, probe);
    try testing.expectEqual(@as(?*const host_abi.Host, h), FormatProbe.seen);
}

/// The model example behind a load that reads its pack's format through `Host.format_claimant`; `seen` is the last
/// load's table.
const FormatProbe = struct {
    var inner: *const model_abi.ModelTable = undefined;
    var table: model_abi.ModelTable = undefined;
    var seen: ?*const host_abi.Host = null;

    fn load(ctx: *const model_abi.LoadCtx, out: *model_abi.Verdict) callconv(.c) ?*anyopaque {
        seen = ctx.host;
        const host = ctx.host orelse {
            out.* = model_abi.Verdict.refuse(.failed, "format probe: no Host table");
            return null;
        };
        const claimant = host_abi.formatClaimantOf(host) orelse {
            out.* = model_abi.Verdict.refuse(.failed, "format probe: the Host has no format_claimant");
            return null;
        };
        if (claimant(host.ctx, .of("{}"), .of("{}")) == null) {
            out.* = model_abi.Verdict.refuse(.failed, "format probe: no format for the pack");
            return null;
        }
        return inner.load(ctx, out);
    }
};

/// The media example behind a load that refuses to run without a `Host` table; `seen` is the last load's.
const MediaHostProbe = struct {
    var inner: *const media_abi.MediaTable = undefined;
    var table: media_abi.MediaTable = undefined;
    var seen: ?*const host_abi.Host = null;

    fn load(ctx: *const media_abi.LoadCtx, out: *media_abi.Verdict) callconv(.c) ?*anyopaque {
        seen = ctx.host;
        _ = @import("../../sdk/host.zig").Host.of(ctx.host) catch {
            out.* = media_abi.Verdict.refuse(.failed, "host probe: no Host table");
            return null;
        };
        return inner.load(ctx, out);
    }
};

/// A table the test builds, published as the process's until `deinit`.
const PublishedHost = struct {
    b: host_process.Builtin = undefined,
    saved: ?*const host_abi.Host = null,

    fn init(self: *PublishedHost) void {
        self.initWith(.{ .allocator = testing.allocator });
    }
    /// Built from `opts`: the server's (`plugin_host_impl.options`) for what only the server's table answers.
    fn initWith(self: *PublishedHost, opts: host_process.Options) void {
        self.b.init(opts);
        self.saved = host_process.published.get().host;
        host_process.published.get().host = self.b.host();
    }
    fn deinit(self: *PublishedHost) void {
        host_process.published.get().host = self.saved;
        self.b.deinit();
    }
};

// Bar: a media fixture load in a test host that names no table, and under `plugin check`, gets the process's table.
test "kit examples: a media fixture load gets the process's Host table in a test process and under plugin check, as served" {
    // A virtual GPU stops the media suite before its load.
    if (mlx.virtualGpu()) return error.SkipZigTest;
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[2];
    try testing.expectEqualStrings("_example_media", p.name());
    MediaHostProbe.inner = @ptrCast(@alignCast(p.manifest.table));
    MediaHostProbe.table = MediaHostProbe.inner.*;
    MediaHostProbe.table.load = &MediaHostProbe.load;
    var m = p.manifest.*;
    m.table = &MediaHostProbe.table;
    var probe = p;
    probe.manifest = &m;
    var f: dylib_abi.Fixture = .{};
    try testing.expect(m.fixture(&f).isOk());
    defer m.fixture_free(&f);
    var published: PublishedHost = .{};
    published.init();
    defer published.deinit();

    MediaHostProbe.seen = null;
    try conformance.expectSubject(testing.io, a, .{ .name = p.name(), .table = .{ .media = &MediaHostProbe.table }, .fixture = try sdk_dylib.filesOf(a, &f) });
    try testing.expectEqual(@as(?*const host_abi.Host, published.b.host()), MediaHostProbe.seen);
    MediaHostProbe.seen = null;
    try cli.checkPlugin(testing.io, testing.allocator, probe);
    try testing.expectEqual(@as(?*const host_abi.Host, published.b.host()), MediaHostProbe.seen);
}

// Bar: the model load a plugin's trunk runs (`Trunk.load`) gets the process's table.
test "kit examples: a trunk another plugin runs (Trunk.load) gets the process's Host table, as a served load does" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = inst.set.plugins.items[0];
    HostProbe.inner = @ptrCast(@alignCast(p.manifest.table));
    HostProbe.table = HostProbe.inner.*;
    HostProbe.table.load = &HostProbe.load;
    const pack = try inst.path("pack");
    try cli.writeFixture(testing.io, a, p, pack);
    var published: PublishedHost = .{};
    published.init();
    defer published.deinit();

    HostProbe.seen = null;
    var t = try Trunk.parse(testing.io, a, pack, &.{&HostProbe.table}, "{}");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const loaded = if (t.load(testing.io, a, pack, s, null)) true else |_| false;
    defer t.close(loaded);
    try testing.expectEqual(@as(?*const host_abi.Host, published.b.host()), HostProbe.seen);
    try testing.expect(loaded);
}

test "kit examples: the model plugin's fixture pack tokenizes and renders its chat template as the server will" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const pack = try inst.path("pack");
    try cli.writeFixture(testing.io, a, inst.set.plugins.items[0], pack);
    var tok = try @import("../../sdk/tokenizer/load.zig").loadTokenizer(testing.io, a, pack);
    defer tok.deinit();
    try testing.expectEqualSlices(u32, &.{ 258, 'h', 'i', 256 }, try tok.encode(a, "<|user|>hi<|end|>"));
    const chat_config = try @import("../chat/template_load.zig").loadChatConfig(testing.io, a, pack);
    const Message = @import("../chat/types.zig").Message;
    const prompt = try @import("../chat/render.zig").renderChatTemplate(a, &[_]Message{.{ .role = "user", .content = "hi" }}, &chat_config, null, null, false, null, false);
    try testing.expectEqualStrings("<|user|>hi<|end|><|assistant|>", prompt);
}

test "kit blocks: every block file of an exposed area is in kit.blocks, or is a test, contract or CUDA file" {
    inline for (comptime std.meta.declarations(@import("../../kit.zig").blocks)) |area| try expectAreaExposed(area);
}

/// `area` is a folder of `src/sdk/blocks/` when it has one (`embedding` is a file, not an area).
fn expectAreaExposed(comptime area: []const u8) !void {
    const exposed = @field(@import("../../kit.zig").blocks, area);
    var dir = std.Io.Dir.cwd().openDir(testing.io, "src/sdk/blocks/" ++ area, .{ .iterate = true }) catch return;
    defer dir.close(testing.io);
    var it = dir.iterate();
    while (try it.next(testing.io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".zig")) continue;
        const stem = e.name[0 .. e.name.len - 4];
        if (std.mem.endsWith(u8, stem, "_test") or std.mem.startsWith(u8, stem, "contract") or std.mem.eql(u8, stem, "testkit")) continue;
        if (std.mem.indexOf(u8, stem, "_cuda") != null or std.mem.indexOf(u8, stem, "ubench") != null) continue;
        var listed = false;
        inline for (comptime std.meta.declarations(exposed)) |d| listed = listed or std.mem.eql(u8, d, stem);
        if (!listed) std.debug.print("src/sdk/blocks/{s}/{s} is not in kit.blocks.{s} (src/kit.zig)\n", .{ area, e.name, area });
        try testing.expect(listed);
    }
}

test "kit: the module names the sdk files the Ling and GLM runners import, each as that file" {
    // (the name a plugin reaches, its path from `kit`, the file the runner imports: the KDA-hybrid base's trunk, kda.zig
    // and moe.zig, and the base itself, for both runners; bailing_hybrid's plugin.zig, mla.zig and table_forward.zig for
    // Ling; mlx_scope (glm5_next.zig), system (GLM's per-core lever) and mlx_device (the NAX router's naxAvailable and
    // tf32Matmul) for GLM's outside plugin; the kernel contract for a plugin's own kernel gates)
    const want = .{
        .{ "bases.run", .{ "bases", "run" }, @import("../../sdk/bases/run.zig") },
        .{ "bases.blocks.compiled", .{ "bases", "blocks", "compiled" }, @import("../../sdk/bases/blocks/compiled.zig") },
        .{ "bases.blocks.conv1d", .{ "bases", "blocks", "conv1d" }, @import("../../sdk/bases/blocks/conv1d.zig") },
        .{ "bases.blocks.gdn", .{ "bases", "blocks", "gdn" }, @import("../../sdk/bases/blocks/gdn.zig") },
        .{ "bases.blocks.moe", .{ "bases", "blocks", "moe" }, @import("../../sdk/bases/blocks/moe.zig") },
        .{ "bases.blocks.state", .{ "bases", "blocks", "state" }, @import("../../sdk/bases/blocks/state.zig") },
        .{ "bill.prefill", .{ "bill", "prefill" }, @import("../../sdk/bill/prefill.zig") },
        .{ "outside_model", .{"outside_model"}, @import("../../sdk/quant/outside_model.zig") },
        .{ "blocks.kda.gate", .{ "blocks", "kda", "gate" }, @import("../../sdk/blocks/kda/gate.zig") },
        .{ "blocks.kda.recurrence", .{ "blocks", "kda", "recurrence" }, @import("../../sdk/blocks/kda/recurrence.zig") },
        .{ "testing.kernel_contract", .{ "testing", "kernel_contract" }, @import("../../sdk/testing/kernel_contract/root.zig") },
        .{ "log", .{"log"}, @import("../../sdk/util/log.zig") },
        .{ "mlx_ops", .{"mlx_ops"}, @import("../../mlx/ops.zig") },
        .{ "mlx_array", .{"mlx_array"}, @import("../../mlx/array.zig") },
        .{ "mlx_scope", .{"mlx_scope"}, @import("../../mlx/scope.zig") },
        .{ "system", .{"system"}, @import("../../sdk/util/system.zig") },
        .{ "mlx_device", .{"mlx_device"}, @import("../../mlx/device.zig") },
        .{ "bases.kda_hybrid.config", .{ "bases", "kda_hybrid", "config" }, @import("../../sdk/bases/kda_hybrid/config.zig") },
        .{ "bases.kda_hybrid.trunk", .{ "bases", "kda_hybrid", "trunk" }, @import("../../sdk/bases/kda_hybrid/trunk.zig") },
        .{ "bases.kda_hybrid.kda", .{ "bases", "kda_hybrid", "kda" }, @import("../../sdk/bases/kda_hybrid/kda.zig") },
        .{ "bases.kda_hybrid.slots", .{ "bases", "kda_hybrid", "slots" }, @import("../../sdk/bases/kda_hybrid/slots.zig") },
        .{ "bases.kda_hybrid.host", .{ "bases", "kda_hybrid", "host" }, @import("../../sdk/bases/kda_hybrid/host.zig") },
        .{ "bases.kda_hybrid.moe", .{ "bases", "kda_hybrid", "moe" }, @import("../../sdk/bases/kda_hybrid/moe.zig") },
        .{ "bases.kda_hybrid.fixture", .{ "bases", "kda_hybrid", "fixture" }, @import("../../sdk/bases/kda_hybrid/fixture.zig") },
    };
    var missing: usize = 0;
    inline for (want) |w| {
        const ok = if (comptime named(w[1])) |T| T == w[2] else false;
        if (!ok) {
            std.debug.print("kit.{s} does not name the file the runners import\n", .{w[0]});
            missing += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), missing);
}

test "kit: the module names the core files the Inkling 2 runner imports, each as that file" {
    // (the name, its path from `kit`, the file inkling2 and the files it copies import from outside its folder:
    // CommunityServe's inkling2_fast runs that runner as an outside plugin)
    const want = .{
        .{ "ane.offload", .{ "ane", "offload" }, @import("../../sdk/ane/offload.zig") },
        .{ "bases.block", .{ "bases", "block" }, @import("../../sdk/bases/block.zig") },
        .{ "bases.kv", .{ "bases", "kv" }, @import("../../sdk/bases/kv.zig") },
        .{ "bases.blocks.decoder_attention", .{ "bases", "blocks", "decoder_attention" }, @import("../../sdk/bases/blocks/decoder_attention.zig") },
        .{ "bases.blocks.embed", .{ "bases", "blocks", "embed" }, @import("../../sdk/bases/blocks/embed.zig") },
        .{ "bases.blocks.head", .{ "bases", "blocks", "head" }, @import("../../sdk/bases/blocks/head.zig") },
        .{ "bases.blocks.linear", .{ "bases", "blocks", "linear" }, @import("../../sdk/bases/blocks/linear.zig") },
        .{ "bases.blocks.row_exact", .{ "bases", "blocks", "row_exact" }, @import("../../sdk/bases/blocks/row_exact.zig") },
        .{ "bases.blocks.sliding", .{ "bases", "blocks", "sliding" }, @import("../../sdk/bases/blocks/sliding.zig") },
        .{ "blocks.attention.contract", .{ "blocks", "attention", "contract" }, @import("../../sdk/blocks/attention/contract.zig") },
        .{ "config.json", .{ "config", "json" }, @import("../../sdk/config/json.zig") },
        .{ "config.quantization_config", .{ "config", "quantization_config" }, @import("../../sdk/config/quantization_config.zig") },
        .{ "config.rope_scaling", .{ "config", "rope_scaling" }, @import("../../sdk/config/rope_scaling.zig") },
        .{ "config.sliding_ring", .{ "config", "sliding_ring" }, @import("../../sdk/config/sliding_ring.zig") },
        .{ "quant.params", .{ "quant", "params" }, @import("../../sdk/quant/params.zig") },
        .{ "quant.layout", .{ "quant", "layout" }, @import("../../sdk/quant/layout.zig") },
        .{ "spec.rounds", .{ "spec", "rounds" }, @import("../../sdk/spec/rounds.zig") },
        .{ "testing.parity", .{ "testing", "parity" }, @import("../../sdk/testing/parity.zig") },
        .{ "util.shared", .{ "util", "shared" }, @import("../../sdk/util/shared.zig") },
        .{ "util.io_util", .{ "util", "io_util" }, @import("../../sdk/util/io_util.zig") },
        .{ "vision.qwen_vision", .{ "vision", "qwen_vision" }, @import("../../sdk/vision/qwen_vision.zig") },
        .{ "weights.resident", .{ "weights", "resident" }, @import("../../sdk/weights/resident.zig") },
        .{ "weights.load", .{ "weights", "load" }, @import("../../sdk/weights/load.zig") },
        .{ "weights.lora", .{ "weights", "lora" }, @import("../../sdk/weights/lora.zig") },
    };
    var missing: usize = 0;
    inline for (want) |w| {
        const ok = if (comptime named(w[1])) |T| T == w[2] else false;
        if (!ok) {
            std.debug.print("kit.{s} does not name the file the Inkling 2 runner imports\n", .{w[0]});
            missing += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), missing);
}

test "kit: the module names the core files the DeepSeek-V4.1 runner imports, each as that file" {
    // (the name, its path from `kit`, the file deepseek_v41 imports from outside its folder: CommunityServe's
    // nvfp4_ds41 runs that runner as an outside plugin)
    const want = .{
        .{ "mlx_kernels", .{"mlx_kernels"}, @import("../../mlx/kernels.zig") },
        .{ "mlx_state", .{"mlx_state"}, @import("../../mlx/state.zig") },
        .{ "util.shared", .{ "util", "shared" }, @import("../../sdk/util/shared.zig") },
        .{ "util.io_util", .{ "util", "io_util" }, @import("../../sdk/util/io_util.zig") },
        .{ "util.crt", .{ "util", "crt" }, @import("../../sdk/util/crt.zig") },
        .{ "util.err_name", .{ "util", "err_name" }, @import("../../sdk/util/err_name.zig") },
        .{ "quant.params", .{ "quant", "params" }, @import("../../sdk/quant/params.zig") },
        .{ "quant.layout", .{ "quant", "layout" }, @import("../../sdk/quant/layout.zig") },
        .{ "quant.outside", .{ "quant", "outside" }, @import("../../sdk/quant/outside.zig") },
        .{ "quant.gguf.root", .{ "quant", "gguf", "root" }, @import("../../sdk/quant/gguf/root.zig") },
        .{ "quant.gguf.kernels", .{ "quant", "gguf", "kernels" }, @import("../../sdk/quant/gguf/kernels.zig") },
        .{ "quant.gguf.quants", .{ "quant", "gguf", "quants" }, @import("../../sdk/quant/gguf/quants.zig") },
        .{ "quant.gguf.claim", .{ "quant", "gguf", "claim" }, @import("../../sdk/quant/gguf/claim.zig") },
        .{ "quant.gguf.contract", .{ "quant", "gguf", "contract" }, @import("../../sdk/quant/gguf/contract.zig") },
        .{ "quant.gguf.deepseek41", .{ "quant", "gguf", "deepseek41" }, @import("../../sdk/quant/gguf/arch/deepseek41.zig") },
        .{ "weights.resident", .{ "weights", "resident" }, @import("../../sdk/weights/resident.zig") },
        .{ "weights.load", .{ "weights", "load" }, @import("../../sdk/weights/load.zig") },
        .{ "weights.shard", .{ "weights", "shard" }, @import("../../sdk/weights/shard.zig") },
        .{ "tokenizer", .{"tokenizer"}, @import("../../sdk/tokenizer/tokenizer.zig") },
        .{ "spec.mtp_acceptance", .{ "spec", "mtp_acceptance" }, @import("../../sdk/spec/mtp_acceptance.zig") },
        .{ "spec.rounds", .{ "spec", "rounds" }, @import("../../sdk/spec/rounds.zig") },
        .{ "vision.qwen_vision", .{ "vision", "qwen_vision" }, @import("../../sdk/vision/qwen_vision.zig") },
        .{ "blocks.attention.contract", .{ "blocks", "attention", "contract" }, @import("../../sdk/blocks/attention/contract.zig") },
        .{ "testing.pack_config", .{ "testing", "pack_config" }, @import("../../sdk/testing/pack_config.zig") },
    };
    var missing: usize = 0;
    inline for (want) |w| {
        const ok = if (comptime named(w[1])) |T| T == w[2] else false;
        if (!ok) {
            std.debug.print("kit.{s} does not name the file the DeepSeek-V4.1 runner imports\n", .{w[0]});
            missing += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), missing);
}

/// The declaration a plugin reaches as `kit.<path[0]>.<path[1]>...`, where each step is a type; null where the kit has
/// no such name.
fn named(comptime path: anytype) ?type {
    comptime var T: type = @import("../../kit.zig");
    inline for (path) |d| {
        if (!@hasDecl(T, d) or @TypeOf(@field(T, d)) != type) return null;
        T = @field(T, d);
    }
    return T;
}

test "kit examples: the engine example serves the model it names, passes the engine contract and claims no pack" {
    var inst = try Installed.init();
    defer inst.deinit();
    const a = inst.arena.allocator();
    const p = &inst.set.plugins.items[1];
    try testing.expectEqual(dylib_abi.Kind.engine, p.manifest.kind);
    try testing.expectEqualStrings("_example_engine", inst.receipts[1].models[0]);
    try testing.expectEqual(@as(?*const loader.Plugin, p), loader.engineIn(inst.set.plugins.items, "_example_engine"));
    try testing.expect(loader.engineIn(inst.set.plugins.items, "_example") == null);
    const e = inst.set.entries.items[1];
    try testing.expect(e.model == null and e.media == null and e.quant == null);
    const pack = try inst.path("engine_pack");
    try cli.writeFixture(testing.io, a, p.*, pack);
    try testing.expectEqualStrings("it probes the pack (the engine serves the model folders it names)", try cli.checkPack(testing.io, a, p.*, pack));
    const cfg = try inst.tmp.dir.readFileAlloc(testing.io, "engine_pack/config.json", a, .limited(1 << 16));
    try @import("../../abi/contract_test.zig").run(@ptrCast(@alignCast(p.manifest.table)), .{ .model_dir = pack, .model_type = "", .config_json = cfg, .prompt = &.{ 258, 'h', 'i', 256, 259 } });
}


/// The host's own quant table for the outside probe: it claims a block naming "_outside_toy" and counts its opens and
/// closes; it loads nothing.
const OutsideToy = struct {
    const quant = @import("../../abi/quant.zig");
    var opens: u32 = 0;
    var closes: u32 = 0;
    fn claims(block: quant.Str, _: quant.Str) callconv(.c) quant.Claim {
        return if (std.mem.indexOf(u8, block.slice(), "_outside_toy") != null) .by_type else .no;
    }
    fn validate(_: quant.Str, _: quant.Str, _: *const quant.PackDir) callconv(.c) quant.Verdict {
        return .ok;
    }
    fn bill(_: quant.Str, _: quant.Str, stored: u64) callconv(.c) u64 {
        return stored;
    }
    fn open(_: *quant.LoadCtx) callconv(.c) quant.Verdict {
        opens += 1;
        return .ok;
    }
    fn close(_: *quant.LoadCtx) callconv(.c) void {
        closes += 1;
    }
    fn load(_: *const quant.LoadCtx, _: quant.Str, _: u32, _: *quant.Weight) callconv(.c) quant.Verdict {
        return quant.Verdict.refuse(.unsupported, "_outside_toy");
    }
    fn release(_: *quant.Weight) callconv(.c) void {}
    fn matmul(_: *const quant.Weight, _: quant.Array, _: quant.Stream, _: *quant.Array) callconv(.c) quant.Verdict {
        return quant.Verdict.refuse(.unsupported, "_outside_toy");
    }
    fn moe(_: *const quant.Weight, _: quant.Array, _: quant.Array, _: quant.Array, _: bool, _: quant.Stream, _: *quant.Array) callconv(.c) quant.Verdict {
        return quant.Verdict.refuse(.unsupported, "_outside_toy");
    }
    const table: quant.QuantTable = .{ .name = .of("_outside_toy"), .claims = &claims, .validate = &validate, .bill = &bill, .open = &open, .close = &close, .load_tensor = &load, .load_bank = &load, .release = &release, .matmul = &matmul, .moe = &moe };
};

test "kit shared state: a kit-built model dylib reads and writes the server's own cells (its quant tables, its int8 owners)" {
    const built = std.mem.span(env.get(.MLX_SERVE_KIT_PLUGINS) orelse return error.SkipZigTest);
    const outside = @import("../../sdk/quant/outside.zig");
    const host_impl = @import("../../sdk/host_process.zig");
    const FsPackDir = @import("../../sdk/util/pack_dir.zig").FsPackDir;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(testing.io, &root_buf)];

    // The probe, installed and loaded as any outside model plugin.
    const plugins_dir = try std.fs.path.join(a, &.{ root, "plugins" });
    const src = try std.fmt.allocPrint(a, "{s}/_outside_probe/lib/lib_outside_probe.dylib", .{built});
    switch (try cli.install(testing.io, a, src, plugins_dir, &Installed.yes)) {
        .ok => {},
        .refused => |why| {
            std.debug.print("install _outside_probe: {s}\n", .{why});
            return error.Refused;
        },
    }
    var set = try loader.loadDir(testing.io, testing.allocator, plugins_dir, .{ .enabled = true }, @import("mlx_stamp").bytes);
    defer set.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), set.plugins.items.len);
    const model = set.plugins.items[0].entry().model.?;

    // A pack the toy claims, and the toy registered with the host only.
    try tmp.dir.createDirPath(testing.io, "pack");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pack/config.json", .data = "{\"model_type\":\"_outside_probe\",\"quantization_config\":{\"quant_method\":\"_outside_toy\"}}" });
    const pack = try std.fs.path.join(a, &.{ root, "pack" });
    var fs = try FsPackDir.open(testing.io, pack);
    defer fs.close();
    const pd = fs.packDir();
    const saved = outside.tables.get().*;
    defer outside.tables.get().* = saved;
    outside.tables.get().* = .{};
    outside.register(&OutsideToy.table);
    OutsideToy.opens = 0;
    OutsideToy.closes = 0;

    // A host whose `quant_claimant` is null: the probe finds the toy in the server's own list.
    var b: host_impl.Builtin = undefined;
    b.init(.{ .allocator = testing.allocator });
    defer b.deinit();
    var bare = b.table;
    bare.quant_claimant = null;
    var parsed: model_abi.Parsed = .{};
    var ctx: model_abi.LoadCtx = .{ .model_dir = .of(pack), .dir = &pd, .parsed = &parsed, .host = &bare };
    var v: model_abi.Verdict = .{};
    const h = model.load(&ctx, &v) orelse {
        std.debug.print("_outside_probe load: {s}\n", .{v.why.slice()});
        return error.ProbeRefused;
    };
    // The probe's load armed the int8 prefill for its handle; its unload disarms it.
    try testing.expect(lane_qmm.int8Armed(@intFromPtr(h)));
    model.unload(h);
    try testing.expect(!lane_qmm.int8Armed(@intFromPtr(h)));
    try testing.expectEqual(@as(u32, 1), OutsideToy.opens);
    try testing.expectEqual(@as(u32, 1), OutsideToy.closes);
}

test "kit shared state: a dylib whose cell layout the server lacks is refused at load, naming the cell" {
    const built = std.mem.span(env.get(.MLX_SERVE_KIT_PLUGINS) orelse return error.SkipZigTest);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The probe built in the other optimize mode: its int8 owner set has another layout (a hash map's safety lock).
    const path = try std.fmt.allocPrint(a, "{s}/_outside_probe_other_mode/lib/lib_outside_probe.dylib", .{built});
    var lib = try loader.Library.read(testing.io, a, .cwd(), path, .source);
    defer lib.close(testing.io);
    switch (try loader.open(a, path, &lib, @import("mlx_stamp").bytes)) {
        // Refused as stale: a rebuild with this release's kit binds the cell.
        .stale => |why| try testing.expect(std.mem.indexOf(u8, why, "_mlx_serve_shared_lane_qmm_int8_owners_") != null),
        else => return error.ExpectedStale,
    }
}

test "kit shared state: the server exports every cell an image may bind to, and only those, each from its listed file" {
    const listed = @import("../../sdk/util/shared_cells.zig");
    const cells = @import("../../shared_all.zig").cells;
    try testing.expectEqual(listed.cells.len, cells.len);
    inline for (cells) |c| {
        const file = comptime listed.file(c.cell_name) orelse "not_in_shared_cells.zig";
        try testing.expectEqualStrings(@import("../../sdk/util/shared.zig").fileType(file), @typeName(c.cell_owner));
    }
}

// Bar: a kit-built dylib with no model table of its own runs this trunk through `Host.model_claimant` and sees a late
// token at row 0; with the member null it is refused by name.
test "kit trunk probe: a kit-built plugin runs the built-in qwen3_5 trunk the host names, both ways; with the member null it is refused by name" {
    const built = std.mem.span(env.get(.MLX_SERVE_KIT_PLUGINS) orelse return error.SkipZigTest);
    const sdk = @import("../../sdk/root.zig");
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const host_impl = @import("../plugin_host_impl.zig");
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const plugins_dir = try std.fs.path.join(a, &.{ root, "plugins" });
    const src = try std.fmt.allocPrint(a, "{s}/_trunk_probe/lib/lib_trunk_probe.dylib", .{built});
    switch (try cli.install(io, a, src, plugins_dir, &Installed.yes)) {
        .ok => {},
        .refused => |why| {
            std.debug.print("install _trunk_probe: {s}\n", .{why});
            return error.Refused;
        },
    }
    var set = try loader.loadDir(io, testing.allocator, plugins_dir, .{ .enabled = true }, @import("mlx_stamp").bytes);
    defer set.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), set.plugins.items.len);
    const probe = set.plugins.items[0].entry().media.?;

    var t = sdk.tensors.Tensors.init(a, 92);
    try sdk.tiny_qwen35.weights(&t);
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = sdk.tiny_qwen35.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model.safetensors", .data = try t.bytes() });
    const pack = try std.fs.path.join(a, &.{ root, "pack" });
    var fs = try @import("../../sdk/util/pack_dir.zig").FsPackDir.open(io, pack);
    defer fs.close();
    const pd = fs.packDir();

    const st = loader.process.get();
    const saved = st.builtins;
    defer st.builtins = saved;
    // The real qwen3_5 table: the core test binary's registry holds config-only stubs.
    const qwen3_5 = @import("../../plugins/qwen3_5/plugin.zig");
    st.builtins = &.{.{ .plugin = qwen3_5.plugin, .model = &qwen3_5.table }};

    var b: host_process.Builtin = undefined;
    b.init(host_impl.options(testing.allocator, null));
    defer b.deinit();
    const s = mlx.gpuStream();
    var ctx: media_abi.LoadCtx = .{ .model_dir = .of(pack), .dir = &pd, .stream = .{ .ctx = s.ctx }, .host = b.host() };
    var v: media_abi.Verdict = .{};
    const h = probe.load(&ctx, &v) orelse {
        std.debug.print("_trunk_probe load: {s}\n", .{v.why.slice()});
        return error.ProbeRefused;
    };
    probe.unload(h);

    var bare = b.table;
    bare.model_claimant = null;
    ctx.host = &bare;
    v = .{};
    try testing.expect(probe.load(&ctx, &v) == null);
    try testing.expectEqualStrings("HostHasNoModelClaimant", v.why.slice());
}
