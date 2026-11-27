//! Loads, unloads, jobs and their accounts on the reserve (design v4 sections 5, 6 and 9): each failing path of the
//! claims map in this area, as the outcome a user would see. The reserve runs over the fake recorder (`accounts.Fake`,
//! MLX's rules) and a fixed machine, inside a scheduler built around it with a real registry; the tests that tear a
//! model down or free a cache also call into MLX (its pool clear, the wired policy), so the filter `loads path` runs
//! under the GPU lock.

const std = @import("std");
const testing = std.testing;
const reserve = @import("reserve.zig");
const accounts = @import("accounts.zig");
const reserve_live = @import("reserve_live.zig");
const models = @import("models.zig");
const preflight = @import("../runtime/preflight.zig");
const registry_mod = @import("../../../host/registry/registry.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const LoadedModel = registry_mod.LoadedModel;
const ModelRegistry = registry_mod.ModelRegistry;

const Record = reserve.Record;
const Terms = reserve.Terms;
const Handle = accounts.Handle;
const withMargin = reserve.withMargin;
const gib: u64 = 1 << 30;
const mib: u64 = 1 << 20;

/// A scheduler around a reserve over the fake recorder, with a real (empty) registry: the fields the reserve's
/// model and job events, the loop's work check and a teardown touch.
const World = struct {
    f: reserve.Fixture,
    bound: reserve_live.Bound = undefined,
    sch: Scheduler = undefined,
    reg: *ModelRegistry = undefined,

    fn init(w: *World, ceiling: u64) !void {
        w.f = reserve.Fixture.init(ceiling);
        w.bound = .{ .reserve = w.f.reserve() };
        w.reg = try ModelRegistry.init(testing.allocator, testing.io, null, 8, 0, null);
        const s = &w.sch;
        s.allocator = testing.allocator;
        s.io = testing.io;
        s.queue_mu = .init;
        s.queue_cond = .init;
        s.reserve = &w.bound;
        s.registry = w.reg;
        s.current_model = null;
        s.xfm = null;
        s.weights = null;
        s.vision_encoder = null;
        s.drafter = null;
        s.dflash = null;
        s.hot_prefix_cache = null;
        s.metrics = null;
        s.warm_queue = .empty;
        s.cleanup_queue = .{};
        s.pending = .empty;
        s.decoding = .empty;
        s.vision_queue = .empty;
        s.embed_queue = .empty;
        s.load_queue = .empty;
        s.gen_queue = .empty;
        s.unload_queue = .empty;
        s.hot_cache_digests = &.{};
        s.digest_residency = 0;
        s.digest_mu = .init;
        s.resident_hot_cache_bytes = .init(0);
        s.reclaimable_hot_cache_bytes = .init(0);
        s.hot_cache_parked_bytes = .init(0);
        s.hot_cache_checked_out_bytes = .init(0);
        s.hot_cache_evicted_billed_bytes = .init(0);
        s.hot_cache_evicted_live_bytes = .init(0);
    }

    fn deinit(w: *World) void {
        w.sch.load_queue.deinit(testing.allocator);
        w.sch.gen_queue.deinit(testing.allocator);
        w.reg.deinit();
        w.f.deinit();
    }

    fn rs(w: *World) *reserve.Reserve {
        return &w.bound.reserve;
    }

    /// A ready model in the registry, its account holding `bytes` (one buffer).
    fn model(w: *World, id: []const u8, bytes: u64) !*LoadedModel {
        const m = try w.reg.registerStub(id, id, bytes);
        w.reg.mutex.lockUncancelable(testing.io);
        w.reg.markReadyLocked(m, bytes);
        w.reg.mutex.unlock(testing.io);
        const h = w.rs().open(.model).?;
        m.account = @bitCast(h);
        if (bytes > 0) _ = w.f.allocIn(h, bytes);
        return m;
    }

    fn process(w: *World, bytes: u64) usize {
        return w.f.allocIn(.{ .index = accounts.process, .gen = 1 }, bytes);
    }

    fn need(w: *World) u64 {
        w.sch.queue_mu.lockUncancelable(w.sch.io);
        defer w.sch.queue_mu.unlock(w.sch.io);
        _ = w.rs().read();
        return w.rs().need(null, .{}, .prompt, .running);
    }
};

fn handleOf(bits: u64) Handle {
    return @bitCast(bits);
}

// ── loads ──

test "loads path LJ01: an 86 GiB pack under a 112 GiB ceiling loads on an idle server: tensor bytes bare, 5/4 on the transient only" {
    var w: World = .{ .f = undefined };
    try w.init(112 * gib);
    defer w.deinit();
    // A MoE pack: its joined projections are its attention's only; the largest tensor is one expert stack.
    const transient = preflight.loadTransientBytes(.{ .fused = 900 * mib, .largest = 1536 * mib }, 0, 4096, 0);
    const claim: preflight.LoadClaim = .{ .exact = 86 * gib, .transient = transient };
    try testing.expect(claim.figure() <= 112 * gib);
    const m = try w.model("pack", 0);
    try reserve_live.loadClaim(&w.sch, claim.exact, claim.transient, null, handleOf(m.account));
    // The weights land in the model's account: held, they cover the claim's exact part; nothing counts twice.
    _ = w.f.allocIn(handleOf(m.account), 86 * gib);
    try testing.expectEqual(86 * gib + withMargin(transient), w.need());
    reserve_live.endJob(&w.sch, .load);
    try testing.expectEqual(86 * gib, w.need());
}

test "loads path LJ02: the load claim lists the MTP sidecar, the coarse head and the n-gram table" {
    var config: @import("../../../sdk/config/model.zig").ModelConfig = .{ .hidden_size = 4096 };
    const c = preflight.textLoadClaim(testing.io, &config, .{}, 60 * gib, 2 * gib, 3 * gib, 3 * gib, 300 * mib);
    try testing.expectEqual(60 * gib + 2 * gib + 3 * gib + 300 * mib, c.exact);
    // The coarse head's build and the drafter's conversion are the transient's candidates.
    try testing.expect(c.transient >= 3 * gib);
}

test "loads path LJ03: the load's claim ends when the weights are in, so a warm-up request on a 48 GiB Mac runs" {
    var w: World = .{ .f = undefined };
    try w.init(48 * gib);
    defer w.deinit();
    const m = try w.model("m30", 0);
    try reserve_live.loadClaim(&w.sch, 30 * gib, 1 * gib, null, handleOf(m.account));
    _ = w.f.allocIn(handleOf(m.account), 30 * gib);
    reserve_live.endJob(&w.sch, .load);
    // A warm request is a slot with its own claim: 12 GiB of KV and a 3 GiB working set beside the 30 GiB weights.
    var warm: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startOrWait(&w.sch, &warm, .{ .persistent = 12 * gib, .prompt = 3 * gib }, .prompt, 0, .{}));
}

test "loads path LJ04: a granted load that fails before it runs leaves no claim, and the next load is checked" {
    var w: World = .{ .f = undefined };
    try w.init(40 * gib);
    defer w.deinit();
    // A running request holds 20 GiB, which it gives back when it ends.
    var other: Record = .{ .kind = .staging, .keep = w.rs().open(.keep).? };
    w.rs().admit(&other, .{ .persistent = 20 * gib }, .decode);
    const busy = w.f.allocIn(other.keep, 20 * gib);
    var m: LoadedModel = undefined;
    m.account = @bitCast(w.rs().open(.model).?);
    m.step_account = 0;
    // 28 GiB does not fit beside 20: the load waits.
    try testing.expectError(error.LoadWaitsForMemory, reserve_live.loadClaim(&w.sch, 28 * gib, 0, null, handleOf(m.account)));
    try w.f.fake.free(busy);
    w.f.fake.clearPool();
    w.rs().release(&other);
    {
        w.sch.queue_mu.lockUncancelable(w.sch.io);
        defer w.sch.queue_mu.unlock(w.sch.io);
        _ = w.rs().read();
        try testing.expect(w.rs().nextGrant() != null);
        w.rs().grant(&w.bound.load);
    }
    try testing.expect(w.bound.load.token.live());
    // Its host preflight refuses it before it runs on the grant: every exit gives the grant back.
    models.loadFailed(&w.sch, &m);
    try testing.expect(!w.bound.load.token.live());
    try testing.expect(!w.bound.load.linked);
    try testing.expectEqual(@as(u64, 0), w.need());
    try testing.expect(!models.loadEnded(&w.sch));
    // The next load of any size is checked against the room, not waved through on a stale grant.
    var m2: LoadedModel = undefined;
    m2.account = @bitCast(w.rs().open(.model).?);
    try testing.expectError(error.InsufficientMemory, reserve_live.loadClaim(&w.sch, 41 * gib, 0, null, handleOf(m2.account)));
    // A grant nobody consumed or cancelled is caught when the load returns, and goes back.
    w.rs().admit(&other, .{ .persistent = 20 * gib }, .decode);
    _ = w.f.allocIn(other.keep, 20 * gib);
    try testing.expectError(error.LoadWaitsForMemory, reserve_live.loadClaim(&w.sch, 30 * gib, 0, null, handleOf(m2.account)));
    {
        w.sch.queue_mu.lockUncancelable(w.sch.io);
        defer w.sch.queue_mu.unlock(w.sch.io);
        w.rs().grant(&w.bound.load);
    }
    try testing.expect(models.loadEnded(&w.sch));
    try testing.expect(!w.bound.load.token.live());
}

test "loads path LJ05: a waiting load's grant is judged at the ceiling with its own wired floor" {
    var gated: @import("../../../sdk/config/model.zig").ModelConfig = .{ .model_type = "qwen4_exp" };
    gated.legacy.caps.long_ctx = true;
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    w.bound.models.load_config = &gated;
    // While its claim waits (and after its grant, until it runs) the pass's ceiling keeps the load's floor in.
    {
        w.sch.queue_mu.lockUncancelable(w.sch.io);
        defer w.sch.queue_mu.unlock(w.sch.io);
        w.rs().wait(&w.bound.load, .{ .exact = 10 * gib }, .new_work);
        try testing.expectEqual(@as(?*const @import("../../../sdk/config/model.zig").ModelConfig, &gated), models.passCeilingConfig(null, false, 0, models.waitingLoadConfigLocked(&w.bound)));
    }
    // beginPass reads it: with no ready model, the pass ceiling is the waiting load's.
    reserve_live.beginPass(&w.sch);
    try testing.expectEqual(@as(?*const @import("../../../sdk/config/model.zig").ModelConfig, &gated), w.bound.ceiling_config);
}

test "loads path LJ06: RAM eviction plans for the reserve's one figure, and a victim frees what its account holds" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const claim: preflight.LoadClaim = .{ .exact = 40 * gib, .transient = 2 * gib };
    // On an idle server the reserve's need for the claim is the figure RAM eviction planned for.
    {
        w.sch.queue_mu.lockUncancelable(w.sch.io);
        defer w.sch.queue_mu.unlock(w.sch.io);
        _ = w.rs().read();
        try testing.expectEqual(claim.figure(), w.rs().need(null, .{ .exact = claim.exact, .claim = claim.transient }, .prompt, .new_work));
    }
    // A victim billed 10 GiB whose account holds 14 (its weights, drafter and tower) frees 14.
    const v = try w.model("victim", 14 * gib);
    v.bytes_resident = 10 * gib;
    const held = models.heldTable(&w.sch);
    try testing.expectEqual(14 * gib, held.of(v));
}

test "loads path LJ07: the registry gate reads the load's claim, so a 70 GiB pack the gate passes on a 96 GiB working set loads" {
    var w: World = .{ .f = undefined };
    try w.init(96 * gib);
    defer w.deinit();
    const claim: preflight.LoadClaim = .{ .exact = 70 * gib, .transient = 2 * gib };
    // The gate compares the figure against the working set; the reserve admits the same claim on an idle server.
    try testing.expect(!preflight.loadExceedsMemCap(claim.figure(), 96 * gib));
    const m = try w.model("p70", 0);
    try reserve_live.loadClaim(&w.sch, claim.exact, claim.transient, null, handleOf(m.account));
}

test "loads path LJ08: a media load on a Mac claims its weights and its peak, so it waits beside a slot's unheld claim" {
    var w: World = .{ .f = undefined };
    try w.init(26 * gib);
    defer w.deinit();
    // A chat slot decodes with 8 GiB priced, not yet held.
    var slot: Record = .{};
    w.rs().admit(&slot, .{ .persistent = 8 * gib }, .decode);
    // The media pack's weights are 18 GiB of a 20 GiB peak: the claim is all of it, on unified memory too.
    const split = preflight.mediaBill(20 * gib, 18 * gib, true);
    try testing.expectEqual(20 * gib, split.ram + split.gpu);
    const m = try w.model("media", 0);
    try testing.expectError(error.LoadWaitsForMemory, reserve_live.loadClaim(&w.sch, split.ram, split.gpu, null, handleOf(m.account)));
}

// ── jobs ──

test "loads path LJ10: a media job claims its transient, not its resident weights, and starts beside a chat model" {
    var w: World = .{ .f = undefined };
    try w.init(48 * gib);
    defer w.deinit();
    // flux2: no request bill; its load bill is its resident weights, already in the model's account.
    const flux = try w.model("flux2", 24 * gib);
    _ = try w.model("chat", 12 * gib);
    const claim = models.mediaJobClaim(0, 24 * gib, models.modelHeld(&w.sch, flux), 0);
    try testing.expectEqual(@as(u64, 0), claim);
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, claim));
    reserve_live.endJob(&w.sch, .media);
    // A plugin's request bill is its transient as it stands.
    try testing.expectEqual(6 * gib, models.mediaJobClaim(6 * gib, 24 * gib, 24 * gib, 0));
}

test "loads path LJ11: an in-job sizer asks the room inside its job's claim, not live memory beside others' unheld claims" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    // Another slot has 30 GiB priced it does not hold yet: live memory would show it as free.
    var other: Record = .{};
    w.rs().admit(&other, .{ .persistent = 30 * gib }, .decode);
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 10 * gib));
    defer reserve_live.endJob(&w.sch, .media);
    _ = w.f.allocIn(reserve_live.jobAccount(&w.sch, .media), 4 * gib);
    try testing.expectEqual(@as(?u64, 6 * gib), models.jobHeadroom(&w.sch, .media));
}

test "loads path LJ12: a media job's LoRA adapters are in its claim and stay in the media model's account" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const m = try w.model("flux", 20 * gib);
    try testing.expectEqual(5 * gib + 1 * gib, models.mediaJobClaim(5 * gib, 0, 20 * gib, 1 * gib));
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 6 * gib));
    // The adapter loads inside the job; at its end the job's account closes into the model's.
    _ = w.f.allocIn(reserve_live.jobAccount(&w.sch, .media), 1 * gib);
    reserve_live.endJobInto(&w.sch, .media, handleOf(m.account));
    try testing.expectEqual(21 * gib, models.modelHeld(&w.sch, m));
    try testing.expectEqual(21 * gib, w.need());
}

test "loads path LJ13: a merged media batch takes a job only while that job's claim fits beside the others'" {
    var w: World = .{ .f = undefined };
    try w.init(40 * gib);
    defer w.deinit();
    _ = w.process(20 * gib);
    // Three decision jobs of 8 GiB each: two fit in the 20 GiB room (16 x 5/4), the third goes back to the queue.
    const take = models.mergedTake(&w.sch, &.{ 8 * gib, 8 * gib, 8 * gib });
    try testing.expectEqual(@as(usize, 2), take.n);
    try testing.expectEqual(16 * gib, take.claim);
}

test "loads path LJ14: a cached vision piece's rows move from the job to the encoder cache, and count once" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .vision, 1 * gib));
    const rows = w.f.allocIn(reserve_live.jobAccount(&w.sch, .vision), 200 * mib);
    const cache = w.rs().open(.entry).?;
    _ = w.rs().move(.store, &.{accounts.fakeArray(rows)}, cache);
    reserve_live.endJobInto(&w.sch, .vision, .{ .index = accounts.process, .gen = 1 });
    // The rows are the cache's: once, as entry bytes the give-back's first step can drop.
    try testing.expectEqual(200 * mib, w.need());
    try testing.expectEqual(200 * mib, w.rs().heldOf(cache));
    try testing.expectEqual(200 * mib, w.rs().credit().entries);
}

test "loads path LJ16: a GGUF engine's buffers are a foreign account at the bytes it reports" {
    var w: World = .{ .f = undefined };
    try w.init(96 * gib);
    defer w.deinit();
    const m = try w.reg.registerStub("gguf", "gguf", 20 * gib);
    const h = models.openForeignModel(&w.sch, m);
    models.foreignSet(&w.sch, h, 20 * gib);
    // A 77 GiB prompt is refused by name beside the engine's 20 GiB, where only MLX's 0 bytes were counted.
    var r: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.refused, reserve_live.startOrWait(&w.sch, &r, .{ .persistent = 77 * gib }, .prompt, 0, .{}));
    try testing.expectEqual(20 * gib, w.rs().heldOf(h));
}

test "loads path LJ17: an outside engine's load claims its reported bytes in its foreign account, held after the load" {
    var w: World = .{ .f = undefined };
    try w.init(64 * gib);
    defer w.deinit();
    const m = try w.reg.registerStub("outside", "outside", 0);
    const h = models.openForeignModel(&w.sch, m);
    try reserve_live.loadClaim(&w.sch, 30 * gib, 0, null, h);
    models.foreignSet(&w.sch, h, 30 * gib);
    // Held, the bytes cover the claim: counted once.
    try testing.expectEqual(30 * gib, w.need());
    reserve_live.endJob(&w.sch, .load);
    // After the load the engine's memory still counts: a 40 GiB prompt cannot fit beside it.
    try testing.expectEqual(30 * gib, w.need());
    var r: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.refused, reserve_live.startOrWait(&w.sch, &r, .{ .persistent = 40 * gib }, .prompt, 0, .{}));
}

test "loads path LJ18: a Neural Engine build's copies are claimed before it runs, so slots admitted during it count them" {
    var w: World = .{ .f = undefined };
    try w.init(32 * gib);
    defer w.deinit();
    const m = try w.reg.registerStub("ane", "ane", 0);
    try testing.expectEqual(reserve_live.Start.started, models.aneClaim(&w.sch, m, 12 * gib, true));
    // A 24 GiB prompt arriving during the minutes-long build waits for the copies' 12 GiB.
    var r: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.waiting, reserve_live.startOrWait(&w.sch, &r, .{ .persistent = 24 * gib }, .prompt, 0, .{}));
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    w.rs().unqueue(&r);
    w.sch.queue_mu.unlock(w.sch.io);
    // Built: the copies are the model's foreign bytes and the claim ends; counted once.
    models.aneBuilt(&w.sch, m, 12 * gib);
    try testing.expectEqual(12 * gib, w.need());
}

test "loads path LJ19: the --ane-prefill copies are a claim before the build, not a gate against total RAM" {
    var w: World = .{ .f = undefined };
    try w.init(32 * gib);
    defer w.deinit();
    const ane_prefill = @import("../ane_prefill.zig");
    const ane_state = @import("../../../sdk/ane/offload.zig").aneState();
    const m = try w.model("27b", 20 * gib);
    m.foreign_account = 0;
    // Another slot's 8 GiB priced, unheld: the 6 GiB of copies do not fit beside it, whatever total RAM says.
    var other: Record = .{};
    w.rs().admit(&other, .{ .persistent = 8 * gib }, .decode);
    models.anePrefillBegin(&w.sch, m);
    try testing.expect(!ane_prefill.build_claim.?(6 * gib));
    // 3 GiB fit: claimed; the build publishes them and they become the model's foreign bytes.
    try testing.expect(ane_prefill.build_claim.?(3 * gib));
    _ = ane_state.live_int8_bytes.fetchAdd(3 * gib, .monotonic);
    defer _ = ane_state.live_int8_bytes.fetchSub(3 * gib, .monotonic);
    models.anePrefillEnd(&w.sch, m);
    try testing.expect(ane_prefill.build_claim == null);
    try testing.expectEqual(3 * gib, w.rs().heldOf(handleOf(m.foreign_account)));
    try testing.expectEqual(20 * gib + 8 * gib + 3 * gib, w.need());
}

test "loads path LJ20: the Neural Engine media offload's copies are a claim inside the job" {
    var w: World = .{ .f = undefined };
    try w.init(40 * gib);
    defer w.deinit();
    const server = @import("../../../host/http/server.zig");
    const was = server.launch().global_scheduler;
    server.launch().global_scheduler = &w.sch;
    defer server.launch().global_scheduler = was;
    var other: Record = .{};
    w.rs().admit(&other, .{ .persistent = 20 * gib }, .decode);
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 10 * gib));
    defer reserve_live.endJob(&w.sch, .media);
    models.jobHeadroomOn(&w.sch, .media);
    defer models.jobHeadroomOff();
    const claim = @import("../../../sdk/media/job_hooks.zig").job_claim.get().f.?;
    // 7.5 GiB of room is left beside the slot and the job's claim at 5/4: 15 GiB of copies and build transient do not
    // fit, 7 do.
    try testing.expect(!claim(15 * gib));
    try testing.expect(claim(7 * gib));
    try testing.expectEqual(7 * gib, w.bound.media.terms.exact);
}

test "loads path LJ23: a Thunderbolt pair's load bills the share its plan chose (one reading)" {
    // Unpaired, the share is the whole pack: the plan and the bill read the same figure by construction.
    var config: @import("../../../sdk/config/model.zig").ModelConfig = .{ .num_hidden_layers = 48 };
    try testing.expectEqual(80 * gib, @import("../cluster/distributed.zig").hostShare("/not/paired", &config, 80 * gib));
}

// ── the give-back and the connection thread ──

/// Step 4 over a fake unloader: frees the model's buffer and closes its account.
const FakeUnload = struct {
    w: *World,
    unloaded: [4]Handle = @splat(.none),
    n: usize = 0,

    fn unload(self: *FakeUnload, h: Handle) bool {
        self.w.sch.queue_mu.lockUncancelable(self.w.sch.io);
        defer self.w.sch.queue_mu.unlock(self.w.sch.io);
        _ = self.w.rs().close(h, .none);
        // The closed account's buffers moved to unscoped; freeing them is the teardown's free.
        var it = self.w.f.fake.bufs.iterator();
        while (it.next()) |e| if (e.value_ptr.live and e.value_ptr.account == accounts.unscoped) {
            self.w.f.fake.free(e.key_ptr.*) catch unreachable;
        };
        self.w.f.fake.clearPool();
        self.unloaded[self.n] = h;
        self.n += 1;
        return true;
    }

    fn hook(ctx: ?*anyopaque, probe: *reserve_live.Probe) bool {
        const self: *FakeUnload = @ptrCast(@alignCast(ctx.?));
        return models.unloadIdleWith(&self.w.sch, probe, self, unload);
    }
};

fn markIdle(w: *World, m: *const LoadedModel, idle: bool) void {
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    defer w.sch.queue_mu.unlock(w.sch.io);
    w.rs().setIdle(handleOf(m.account), idle);
}

test "loads path A30: a prompt that fits only once an idle model goes is admitted by the inference thread's give-back" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    _ = w.process(10 * gib);
    const old = try w.model("old", 15 * gib);
    const newer = try w.model("newer", 40 * gib);
    _ = try w.model("busy", 20 * gib);
    markIdle(&w, old, true);
    markIdle(&w, newer, true);
    w.rs().touch(handleOf(newer.account));
    var fake: FakeUnload = .{ .w = &w };
    w.bound.hooks.ctx = &fake;
    w.bound.hooks.unload_idle = &FakeUnload.hook;
    // 30 GiB beside 85 GiB held: the least recently used idle model (15 GiB) is enough, and only it goes.
    var r: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startOrWait(&w.sch, &r, .{ .persistent = 30 * gib }, .prompt, 0, .{}));
    try testing.expectEqual(@as(usize, 1), fake.n);
    try testing.expectEqual(old.account, @as(u64, @bitCast(fake.unloaded[0])));
}

test "loads path A06: the connection thread asks whether a prompt fits even alone, by a fresh reading, and unloads nothing" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    _ = w.process(25 * gib);
    // Room alone is 20 GiB plus two idle models of 15 and 40 GiB: a 30 GiB prompt fits.
    const a = try w.model("a", 15 * gib);
    const b = try w.model("b", 40 * gib);
    markIdle(&w, a, true);
    markIdle(&w, b, true);
    const answer = models.fitsAloneNow(&w.sch, .{ .persistent = 30 * gib }).?;
    try testing.expect(answer.fits);
    try testing.expectEqual(75 * gib, answer.alone);
    // Both models stay loaded: the give-back, if any, is the inference thread's.
    try testing.expect(w.rs().resolve(handleOf(a.account)) != null);
    try testing.expect(w.rs().resolve(handleOf(b.account)) != null);
    // With nothing idle, the same prompt is refused by name on the connection thread, without an unload.
    markIdle(&w, a, false);
    markIdle(&w, b, false);
    try testing.expect(!models.fitsAloneNow(&w.sch, .{ .persistent = 30 * gib }).?.fits);
}

test "loads path LJ24: the guard's answer is read after the inference thread's last unload, never the published one" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const m = try w.model("m", 40 * gib);
    markIdle(&w, m, true);
    _ = w.need();
    const stale = w.rs().aloneRoom();
    // The model is no longer idle (a request took it): a fresh answer counts it, the published figure does not.
    markIdle(&w, m, false);
    const fresh = models.fitsAloneNow(&w.sch, .{ .persistent = 70 * gib }).?;
    try testing.expect(stale > fresh.alone);
    try testing.expect(!fresh.fits);
}

test "loads path A22: the context pin after an on-demand load sizes against the room read after the weights landed" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    _ = w.need();
    const before = w.rs().aloneRoom();
    // The load's 40 GiB land in the model's account; no decision has read them yet.
    const m = try w.model("new", 40 * gib);
    _ = m;
    try testing.expectEqual(before, w.rs().aloneRoom());
    const fresh = reserve_live.aloneRoomFresh(&w.sch).?;
    try testing.expectEqual(before - 40 * gib, fresh);
}

test "loads path LJ25: the hot-cache plan at a load reads the same fresh room as the context pin" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const server = @import("../../../host/http/server.zig");
    const was = server.launch().global_scheduler;
    server.launch().global_scheduler = &w.sch;
    defer server.launch().global_scheduler = was;
    _ = w.need();
    const m = try w.model("new", 40 * gib);
    // The request that asked for the load holds it, so the model is not idle.
    _ = m.refcount.fetchAdd(1, .acq_rel);
    defer _ = m.refcount.fetchSub(1, .acq_rel);
    var config: @import("../../../sdk/config/model.zig").ModelConfig = .{};
    // active (the 40 GiB just loaded) + the room alone now: the ceiling, not the ceiling plus the new weights.
    try testing.expectEqual(100 * gib, models.sizerCeiling(&config, 40 * gib));
}

test "loads path A13: the room a streamed load leaves for one prompt stands as the model's claim until that prompt's slot takes it" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const m = try w.model("streamed", 80 * gib);
    models.standRoom(&w.sch, handleOf(m.account), 9 * gib);
    // A 12 GiB vision job no longer fits into the streamed prompt's room.
    try testing.expectEqual(reserve_live.Start.waiting, reserve_live.startJob(&w.sch, .vision, 12 * gib));
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    w.rs().unqueue(&w.bound.vision);
    w.sch.queue_mu.unlock(w.sch.io);
    // The streamed prompt's slot takes the room over at its first check: its own 9 GiB claim stands in for it.
    var slot: Slot = undefined;
    slot.rec = .{};
    slot.model = m;
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startOrWait(&w.sch, &slot.rec, .{ .persistent = 9 * gib }, .prompt, 0, .{}));
    try testing.expectEqual(80 * gib + 9 * gib, w.need());
    // The standing claim goes with the model's teardown too.
    models.standRoom(&w.sch, handleOf(m.account), 9 * gib);
    models.dropStanding(&w.sch, m);
    try testing.expectEqual(80 * gib + 9 * gib, w.need());
}

test "loads path A02: a job's held bytes are its account's: a 20 GiB claim with 15 GiB allocated reserves 5 more" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 20 * gib));
    defer reserve_live.endJob(&w.sch, .media);
    _ = w.f.allocIn(reserve_live.jobAccount(&w.sch, .media), 15 * gib);
    try testing.expectEqual(15 * gib + withMargin(5 * gib), w.need());
}

test "loads path A04: staged host bytes in a foreign account count once when free RAM binds the ceiling" {
    // The reserve's ceiling adds every recorded byte, foreign ones included, back to free RAM once.
    const ws: u64 = 100 * gib;
    const mlx_bytes: u64 = 50 * gib;
    const staged: u64 = 4 * gib;
    const free: u64 = 20 * gib; // the staged bytes are already gone from it
    const ceiling = memory_ceiling.gpuCeilingWithWiredFloor(ws, mlx_bytes + staged, free, 0);
    // Room for new work: the ceiling less every account's bytes is exactly what is free.
    try testing.expectEqual(free, ceiling - (mlx_bytes + staged));
}

test "loads path LJ26: the SSD writer's staging, once a foreign account, leaves the room by its bytes only" {
    var w: World = .{ .f = undefined };
    try w.init(30 * gib);
    defer w.deinit();
    const staging = w.rs().open(.foreign).?;
    w.rs().foreignAdd(staging, @intCast(2 * gib));
    var r: Record = .{ .kind = .staging };
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startOrWait(&w.sch, &r, .{ .persistent = 28 * gib }, .prompt, 0, .{}));
}

test "loads path LJ27: a resident media pack is its model's bytes, given back by step 1 or step 4 while no job leases it" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const h3 = try w.model("h3", 4 * gib);
    // A job loads its DiT (16 GiB) and ends: the pack is the model's.
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 16 * gib));
    _ = w.f.allocIn(reserve_live.jobAccount(&w.sch, .media), 16 * gib);
    reserve_live.endJobInto(&w.sch, .media, handleOf(h3.account));
    try testing.expectEqual(20 * gib, models.modelHeld(&w.sch, h3));
    // Idle, unleased: the give-back can take it, so the next job's claim is not refused beside it.
    markIdle(&w, h3, true);
    _ = w.need();
    try testing.expectEqual(20 * gib, w.rs().credit().models);
    // A running job leases it: no credit.
    models.leaseMedia(&w.sch, h3);
    _ = w.need();
    try testing.expectEqual(@as(u64, 0), w.rs().credit().models);
    models.unleaseMedia(&w.sch);
}

// ── lifetimes ──

test "loads path OL1: an unload then a media job, and a load's eviction then its claim, read no freed cache" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const victim = try w.model("victim", 10 * gib);
    const hc = try testing.allocator.create(@import("../cache/prefix_cache.zig").HotPrefixCache);
    hc.* = @import("../cache/prefix_cache.zig").HotPrefixCache.init(testing.allocator, 4);
    victim.prefix_cache = hc;
    // A pass reads the models (no cache pointer is kept).
    reserve_live.beginPass(&w.sch);
    // The unload frees the model's cache and closes its accounts.
    @import("../runtime/model_state.zig").freeMlx(victim);
    reserve_live.closeModel(&w.sch, victim);
    try testing.expect(victim.prefix_cache == null);
    // A media job starts in the same loop iteration, and a load claims after its own eviction: neither reads it.
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startJob(&w.sch, .media, 1 * gib));
    reserve_live.endJob(&w.sch, .media);
    const m = try w.model("next", 0);
    try reserve_live.loadClaim(&w.sch, 20 * gib, 1 * gib, null, handleOf(m.account));
    reserve_live.endJob(&w.sch, .load);
}

test "loads path OL2: a waiting prompt's give-back cannot free a running media job's pack" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const server = @import("../../../host/http/server.zig");
    const was = server.launch().global_scheduler;
    server.launch().global_scheduler = &w.sch;
    defer server.launch().global_scheduler = was;
    models.install(&w.sch);
    const h3 = @import("../../../plugins/minimax_h3/h3.zig");
    var held = h3.Resident.init(testing.allocator);
    held.bytes = 1000;
    h3.registerResident(&held);
    defer h3.unregisterResident(&held);
    const m = try w.model("h3", 4 * gib);
    markIdle(&w, m, true);
    models.leaseMedia(&w.sch, m);
    // Between the job's steps chat runs; a waiting prompt's give-back (step 1, step 4) finds the pack leased.
    try testing.expectEqual(@as(u64, 0), @import("../../../host/media_jobs/gen.zig").releaseMediaResidency());
    try testing.expectEqual(@as(u64, 1000), held.bytes);
    var fake: FakeUnload = .{ .w = &w };
    var probe: reserve_live.Probe = .{ .sch = &w.sch, .owner = null, .add = .{ .persistent = 99 * gib }, .phase = .prompt, .ask = .new_work };
    _ = models.unloadIdleWith(&w.sch, &probe, &fake, FakeUnload.unload);
    try testing.expectEqual(@as(usize, 0), fake.n);
    // The job ended: the pack is the give-back's again.
    models.unleaseMedia(&w.sch);
    try testing.expectEqual(@as(u64, 1000), @import("../../../host/media_jobs/gen.zig").releaseMediaResidency());
}

test "loads path OL3: a slot leases its model for its life, so neither the give-back nor a teardown takes it before the drain" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const m = try w.model("m", 10 * gib);
    markIdle(&w, m, true);
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    const lease = models.leaseLocked(&w.sch, m);
    w.sch.queue_mu.unlock(w.sch.io);
    try testing.expectEqual(@as(u16, 1), models.leases(&w.sch, m));
    var fake: FakeUnload = .{ .w = &w };
    var probe: reserve_live.Probe = .{ .sch = &w.sch, .owner = null, .add = .{ .persistent = 99 * gib }, .phase = .prompt, .ask = .new_work };
    _ = models.unloadIdleWith(&w.sch, &probe, &fake, FakeUnload.unload);
    try testing.expectEqual(@as(usize, 0), fake.n);
    // The cleanup drain frees the slot and ends its lease: the model may go now.
    models.unlease(&w.sch, lease);
    try testing.expectEqual(@as(u16, 0), models.leases(&w.sch, m));
    _ = models.unloadIdleWith(&w.sch, &probe, &fake, FakeUnload.unload);
    try testing.expectEqual(@as(usize, 1), fake.n);
}

test "loads path OL4: the one teardown clears the scheduler's borrowed views of an evicted model and closes its accounts" {
    var w: World = .{ .f = undefined };
    try w.init(100 * gib);
    defer w.deinit();
    const m = try w.model("current", 0);
    w.sch.current_model = m;
    w.sch.xfm = @ptrFromInt(0x1000);
    w.sch.weights = @ptrFromInt(0x1000);
    const h = handleOf(m.account);
    w.reg.mutex.lockUncancelable(testing.io);
    w.reg.markEvictingLocked(m);
    w.reg.mutex.unlock(testing.io);
    @import("../runtime/load_requests.zig").teardown(&w.sch, m);
    try testing.expect(w.sch.current_model == null);
    try testing.expect(w.sch.xfm == null);
    try testing.expect(w.sch.weights == null);
    try testing.expect(w.rs().resolve(h) == null);
    try testing.expectEqual(registry_mod.LoadState.unloaded, m.state);
}

// ── parking ──

test "loads path R2: a load whose claim waits is parked: the loop has no work and sleeps until the grant or the idle tick" {
    var w: World = .{ .f = undefined };
    try w.init(10 * gib);
    defer w.deinit();
    const loop = @import("../runtime/loop.zig");
    var req: @import("../../../host/gpu_thread/requests.zig").LoadRequest = undefined;
    try w.sch.load_queue.append(testing.allocator, &req);
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    defer w.sch.queue_mu.unlock(w.sch.io);
    w.rs().wait(&w.bound.load, .{ .exact = 20 * gib }, .new_work);
    try testing.expect(!loop.hasWorkPendingLocked(&w.sch));
    // A wait only free RAM can end is checked again on the idle tick.
    try testing.expectEqual(@as(?u32, loop.parked_tick_ms), loop.parkedTickMsLocked(&w.sch));
    // Granted, the load is work again.
    w.rs().grant(&w.bound.load);
    try testing.expect(loop.hasWorkPendingLocked(&w.sch));
}

// ── the forced iPhone-sized ceiling ──

test "loads path D19: at a forced 5,500 MB ceiling a 4 GiB model loads and a request runs within its claims, where (4+0.5+1)x5/4 was refused" {
    const o = memory_ceiling.overrides();
    const saved = o.*;
    defer o.* = saved;
    // `MLX_SERVE_GPU_CEILING_MB=5500` stands in for the working set; free RAM on the Mac is plentiful.
    o.static_ceiling = 5500 * mib;
    o.machine_free = .{ .idle = 100 * gib, .request = 100 * gib };
    const ceiling = memory_ceiling.gpuCeilingWithWiredFloor(o.static_ceiling.?, 0, memory_ceiling.freeWithProcLimit(100 * gib, 0), 0);
    try testing.expectEqual(5500 * mib, ceiling);
    // On iOS the per-process limit binds the free-RAM term.
    try testing.expectEqual(5 * gib, memory_ceiling.freeWithProcLimit(100 * gib, 5 * gib));
    var w: World = .{ .f = undefined };
    try w.init(ceiling);
    defer w.deinit();
    // A 4 GiB dense model: its joined projections are 300 MiB, its largest tensor (the embedding) 500 MiB.
    const transient = preflight.loadTransientBytes(.{ .fused = 300 * mib, .largest = 500 * mib }, 0, 2560, 0);
    const claim: preflight.LoadClaim = .{ .exact = 4 * gib, .transient = transient };
    // v3.1 claimed (W + min(W/8, 6 GiB) + 1 GiB) x 5/4: refused here.
    try testing.expect(withMargin(4 * gib + 512 * mib + 1 * gib) > ceiling);
    const m = try w.model("phone", 0);
    try reserve_live.loadClaim(&w.sch, claim.exact, claim.transient, null, handleOf(m.account));
    _ = w.f.allocIn(handleOf(m.account), 4 * gib);
    reserve_live.endJob(&w.sch, .load);
    // A request: 256 MiB of KV and a 400 MiB working set, within its claims.
    var slot: Record = .{ .kind = .staging, .keep = w.rs().open(.keep).?, .work = w.rs().open(.work).? };
    try testing.expectEqual(reserve_live.Start.started, reserve_live.startOrWait(&w.sch, &slot, .{ .persistent = 256 * mib, .prompt = 400 * mib }, .prompt, 0, .{}));
    const kv = w.f.allocIn(slot.keep, 256 * mib);
    const ws_buf = w.f.allocIn(slot.work, 400 * mib);
    try testing.expect(w.need() <= ceiling);
    try w.f.fake.free(ws_buf);
    try w.f.fake.free(kv);
    w.sch.queue_mu.lockUncancelable(w.sch.io);
    w.rs().release(&slot);
    w.sch.queue_mu.unlock(w.sch.io);
}
