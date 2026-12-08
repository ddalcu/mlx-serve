//! The no-change test of the admission port: with main's policy behind it, every site decides as main decided before
//! the port. Each case fixes the machine's readings (`port.Fixed`) and a world (hot-cache entries, media caches, idle
//! models, the claim's bill); the site runs once through the port, and once through `mainBefore`, the decision main
//! took at that call site before the port, read off its code. Verdict, evictions, unloads and media steps must match.

const std = @import("std");
const port = @import("port.zig");
const policy_main = @import("policy_main.zig");
const testing = std.testing;

/// One site's world, in whole units; the live room is the fixed reading plus what was given back.
const World = struct {
    need: u64,
    /// Hot-cache entries, least recently used first.
    entries: []const u64 = &.{},
    /// The entry the prompt restored from: the first hot-cache pass keeps it.
    restored: ?usize = null,
    /// A shared restore billed as a second copy: taking it over lowers the bill by this much.
    take_over: u64 = 0,
    /// A module binding whose restore can be dropped (the prompt's own give-back).
    module: bool = false,
    emb: u64 = 0,
    residency: u64 = 0,
    /// Idle models, least recently used first.
    idle: []const u64 = &.{},
    company: bool = false,
    /// What the connection thread credits the inference thread's pass with (`Bill.reclaimable`).
    reclaimable: u64 = 0,
    /// Bytes of hot cache this prompt would share (`pinnedResidentBytes`).
    pinned: u64 = 0,

    // ── outcome ──
    freed: u64 = 0,
    evicted: [8]bool = @splat(false),
    unloaded: usize = 0,
    media_steps: u8 = 0,
    took_over: bool = false,
    dropped_restore: bool = false,

    fn room(w: *const World) u64 {
        const active = port.active(.chunk_room);
        return port.reading(.chunk_room, .live, null, active) -| active +| w.freed;
    }
    fn bill(w: *const World) u64 {
        return if (w.took_over) w.need -| w.take_over else w.need;
    }
    fn fitsNow(w: *const World) bool {
        return w.bill() <= w.room();
    }
    fn resident(w: *const World) u64 {
        var b: u64 = 0;
        for (w.entries, 0..) |e, i| if (!w.evicted[i]) {
            b += e;
        };
        return b;
    }
    /// `evictLruToAdmit`: LRU first, never the kept entry, until the claim fits or nothing is left.
    fn evictPass(w: *World, keep: bool) bool {
        while (!w.fitsNow()) {
            var victim: ?usize = null;
            for (w.entries, 0..) |_, i| {
                if (w.evicted[i]) continue;
                if (keep and w.restored == i and !w.dropped_restore) continue;
                victim = i;
                break;
            }
            const v = victim orelse break;
            w.evicted[v] = true;
            w.freed += w.entries[v];
        }
        return w.fitsNow();
    }
    fn unloadOne(w: *World) bool {
        if (w.unloaded == w.idle.len) return false;
        w.freed += w.idle[w.unloaded];
        w.unloaded += 1;
        return true;
    }
    fn idleTotal(w: *const World) u64 {
        var b: u64 = 0;
        for (w.idle) |x| b += x;
        return b;
    }
    fn mediaStep(w: *World, i: u8) ?bool {
        switch (i) {
            0 => {
                if (w.emb == 0) return false;
                w.freed += w.emb;
                w.emb = 0;
                w.media_steps += 1;
                return true;
            },
            1 => {
                if (w.residency == 0) return false;
                w.freed += w.residency;
                w.residency = 0;
                w.media_steps += 1;
                return true;
            },
            else => return null,
        }
    }
    fn takeOver(w: *World) bool {
        if (w.took_over or w.restored == null or w.take_over == 0) return false;
        w.took_over = true;
        return true;
    }
    fn ownDrop(w: *World) bool {
        if (w.restored == null or !w.module or w.dropped_restore) return false;
        w.dropped_restore = true;
        return true;
    }
};

// ── main before the port: the decision each call site took, step for step, at 82f8b2664 ──
// This proves the policy against main's decision at each site. That the call sites hand the port main's inputs and
// keep main's side effects is proved by main's own tests run on main and on the port alike (the window step).

fn mainBefore(site: port.Site, w: *World) port.Verdict {
    return switch (site) {
        // prefill.zig:432-523: embeddings, media residency, take over a shared restore, evict keeping it, drop the restore and
        // evict again, refuse.
        .prompt => blk: {
            var fits = w.fitsNow();
            if (!fits) if (w.mediaStep(0).?) {
                fits = w.fitsNow();
            };
            if (!fits) if (w.mediaStep(1).?) {
                fits = w.fitsNow();
            };
            if (!fits and w.takeOver()) fits = w.fitsNow();
            if (!fits) {
                fits = w.evictPass(true);
                if (!fits and w.ownDrop()) fits = w.evictPass(false);
            }
            break :blk if (fits) .admit else .refuse;
        },
        // admit.zig:222-283 admitPrompt: fits, else admit on the inference thread's credit or a shared prefix, else unload idle models
        // oldest first until it fits.
        .prompt_precheck => blk: {
            if (w.fitsNow()) break :blk .admit;
            if (w.need <= w.room() +| w.reclaimable) break :blk .admit;
            if (w.pinned > 0) break :blk .admit;
            while (!w.fitsNow()) if (!w.unloadOne()) break :blk .refuse;
            break :blk .admit;
        },
        // pending.zig:17-41 slotHoldsForMemory: back to pending only without a fit and with company.
        .prompt_hold => if (!w.fitsNow() and w.company) .wait else .admit,
        // prefill.zig:129 restoreDiskModule, budget.zig:264-271 admitModuleStaging: evict until the peak fits.
        .module_restore, .ssd_staging => if (w.evictPass(false)) .admit else .refuse,
        // peer_transfer.zig:512-521 admitImport: refused before any eviction when the room and the whole cache cannot hold it.
        .peer_import => blk: {
            if (w.need > w.room() +| w.resident()) break :blk .refuse;
            break :blk if (w.evictPass(false)) .admit else .refuse;
        },
        // peer_transfer.zig:516 the tail, :239 the export read-back, :458 the receiver check, request.zig:281-304 the upload pre-check: the room as it is.
        .peer_import_tail, .peer_export_readback, .peer_export_receiver, .peer_import_upload => if (w.fitsNow()) .admit else .refuse,
        // scheduler.zig:808-835 ensureLoaded: try, and on a memory refusal unload one idle model and try again. planEvictionsLocked:
        // (registry.zig:1244-1281) while the caps do not hold, plan out the oldest idle model; none left refuses.
        .load_retry, .registry_gate => blk: {
            while (!w.fitsNow()) if (!w.unloadOne()) break :blk .refuse;
            break :blk .admit;
        },
        // load_requests.zig:68-83 makeRoomInRam: nothing when it fits or when every idle model cannot make it fit; else the fewest, oldest first.
        .load_ram => blk: {
            if (w.fitsNow()) break :blk .admit;
            if (w.room() +| w.idleTotal() < w.need) break :blk .refuse;
            while (!w.fitsNow()) _ = w.unloadOne();
            break :blk .admit;
        },
        // preflight.zig:241-253 availForLoad: a load that would be refused makes the media residency let go.
        .load_preflight => blk: {
            if (w.fitsNow()) break :blk .admit;
            if (w.mediaStep(1).?) if (w.fitsNow()) break :blk .admit;
            break :blk .refuse;
        },
        // peer_transfer.zig:357, :409 the export copies and media_runner.zig:99 a media job: main never checked them.
        .peer_export_copy, .media_job => .admit,
        else => unreachable,
    };
}

// ── the same decision through the port ──

const Hooks = struct {
    fn of(ctx: *anyopaque) *World {
        return @ptrCast(@alignCast(ctx));
    }
    fn fits(ctx: *anyopaque) bool {
        return of(ctx).fitsNow();
    }
    fn fitsAloneImport(ctx: *anyopaque) bool {
        const w = of(ctx);
        return w.need <= w.room() +| w.resident();
    }
    fn fitsAloneRam(ctx: *anyopaque) bool {
        const w = of(ctx);
        return w.room() +| w.idleTotal() >= w.need;
    }
    fn media(ctx: *anyopaque, i: u8) ?bool {
        return of(ctx).mediaStep(i);
    }
    fn residencyOnly(ctx: *anyopaque, i: u8) ?bool {
        if (i > 0) return null;
        return of(ctx).mediaStep(1);
    }
    fn takeOver(ctx: *anyopaque) bool {
        return of(ctx).takeOver();
    }
    fn evict(ctx: *anyopaque, _: port.Grant, after_own: bool) bool {
        return of(ctx).evictPass(!after_own);
    }
    fn evictFree(ctx: *anyopaque, _: port.Grant, _: bool) bool {
        return of(ctx).evictPass(false);
    }
    fn credit(ctx: *anyopaque, _: port.Grant, _: bool) bool {
        const w = of(ctx);
        return w.need <= w.room() +| w.reclaimable or w.pinned > 0;
    }
    fn own(ctx: *anyopaque) bool {
        return of(ctx).ownDrop();
    }
    fn unload(ctx: *anyopaque, _: port.Grant) bool {
        return of(ctx).unloadOne();
    }
    /// `makeRoomInRam`'s idle step: the whole plan at once.
    fn unloadPlan(ctx: *anyopaque, _: port.Grant) bool {
        const w = of(ctx);
        if (w.fitsNow()) return false;
        while (!w.fitsNow()) if (!w.unloadOne()) break;
        return true;
    }
};

/// The ask each call site makes, with the hooks it offers.
fn portAsk(site: port.Site, w: *World) port.Ask {
    const H = Hooks;
    return switch (site) {
        .prompt => .{ .ctx = w, .fits = H.fits, .hooks = .{ .media = H.media, .take_over = H.takeOver, .evict = H.evict, .own = H.own } },
        .prompt_precheck => .{ .ctx = w, .fits = H.fits, .hooks = .{ .evict = H.credit, .unload_idle = H.unload } },
        .prompt_hold => .{ .ctx = w, .fits = H.fits, .company = w.company },
        .module_restore, .ssd_staging => .{ .ctx = w, .fits = H.fits, .hooks = .{ .evict = H.evictFree } },
        .peer_import => .{ .ctx = w, .fits = H.fits, .fits_alone = H.fitsAloneImport, .hooks = .{ .evict = H.evictFree } },
        .peer_import_tail, .peer_export_readback, .peer_export_receiver, .peer_import_upload => .{ .ctx = w, .fits = H.fits },
        .load_retry, .registry_gate => .{ .ctx = w, .fits = H.fits, .hooks = .{ .unload_idle = H.unload } },
        .load_ram => .{ .ctx = w, .fits = H.fits, .fits_alone = H.fitsAloneRam, .hooks = .{ .unload_idle = H.unloadPlan } },
        .load_preflight => .{ .ctx = w, .fits = H.fits, .hooks = .{ .media = H.residencyOnly } },
        .peer_export_copy, .media_job => .{ .ctx = w, .bytes = w.need },
        else => unreachable,
    };
}

fn throughPort(site: port.Site, w: *World) port.Verdict {
    return throughPortAs(site, w, .none);
}

fn throughPortAs(site: port.Site, w: *World, owner: port.Owner) port.Verdict {
    var ask = portAsk(site, w);
    ask.owner = owner;
    return switch (port.spec(site).kind) {
        .claim => port.claim(site, &ask),
        .alone => if (port.alone(site, &ask)) .admit else .refuse,
        else => unreachable,
    };
}

/// Every site that admits, waits or refuses.
const decision_sites = [_]port.Site{
    .prompt,           .prompt_precheck, .prompt_hold,          .module_restore,
    .ssd_staging,      .peer_import,     .peer_import_tail,     .peer_export_readback,
    .peer_export_copy, .load_retry,      .load_ram,             .load_preflight,
    .media_job,        .registry_gate,   .peer_export_receiver, .peer_import_upload,
};

/// The worlds every site runs in: fits outright, fits after media, after a takeover, after evictions, only after the
/// restore is dropped, only after idle unloads, never; with and without company and a cold-thread credit.
fn worlds() [12]World {
    const lru = &[_]u64{ 3, 4, 5 };
    return .{
        .{ .need = 4 },
        .{ .need = 12, .emb = 3, .residency = 2, .entries = lru },
        .{ .need = 12, .emb = 3, .residency = 2 },
        .{ .need = 15, .entries = lru, .restored = 2, .take_over = 6 },
        .{ .need = 16, .entries = lru, .restored = 2 },
        .{ .need = 21, .entries = lru, .restored = 2, .module = true },
        .{ .need = 21, .entries = lru, .restored = 2 },
        .{ .need = 30, .entries = lru, .idle = &.{ 8, 9, 20 } },
        .{ .need = 30, .idle = &.{ 2, 3 }, .company = true },
        .{ .need = 12, .company = true, .reclaimable = 8 },
        .{ .need = 12, .pinned = 1, .idle = &.{6} },
        .{ .need = 200, .entries = lru, .emb = 1, .residency = 1, .idle = &.{ 1, 2 }, .restored = 0, .module = true, .take_over = 1 },
    };
}

test "no change: main's policy behind the port decides every site as main did, in every world" {
    port.usePolicy(&policy_main.policy);
    defer port.useMachine();
    // A live room of 8: ceiling 40, active 32. The static and idle figures differ so a site that reads the wrong
    // one moves its verdict.
    port.useFixed(.{ .active = 32, .live_ceiling = 40, .idle_ceiling = 36, .static_ceiling = 64, .context_ceiling = 56 });
    for (decision_sites) |site| {
        for (worlds(), 0..) |w0, wi| {
            var before = w0;
            var after = w0;
            const want = mainBefore(site, &before);
            const got = throughPort(site, &after);
            errdefer std.debug.print("site {s}, world {d}: main {s}, port {s}\n", .{ @tagName(site), wi, @tagName(want), @tagName(got) });
            try testing.expectEqual(want, got);
            try testing.expectEqualSlices(bool, &before.evicted, &after.evicted);
            try testing.expectEqual(before.unloaded, after.unloaded);
            try testing.expectEqual(before.media_steps, after.media_steps);
            try testing.expectEqual(before.took_over, after.took_over);
            try testing.expectEqual(before.dropped_restore, after.dropped_restore);
            try testing.expectEqual(before.freed, after.freed);
        }
    }
}

test "no change: the test covers every decision site the port has" {
    for (std.enums.values(port.Site)) |site| {
        const k = port.spec(site).kind;
        const listed = std.mem.indexOfScalar(port.Site, &decision_sites, site) != null;
        try testing.expectEqual(k == .claim or k == .alone, listed);
    }
}

test "no change: the prompt gives back in main's order" {
    port.usePolicy(&policy_main.policy);
    defer port.useMachine();
    port.useFixed(.{ .active = 32, .live_ceiling = 40 });
    port.resetTrace();
    var w: World = .{ .need = 200, .entries = &.{ 3, 4, 5 }, .emb = 1, .residency = 1, .restored = 0, .module = true, .take_over = 1 };
    try testing.expectEqual(port.Verdict.refuse, throughPort(.prompt, &w));
    try testing.expectEqualSlices(port.Step, &.{ .media, .media, .take_over, .evict, .own, .evict_after_own }, port.trace.slice());
}

test "no change: an import that cannot fit even alone is refused with nothing evicted" {
    port.useFixed(.{ .active = 32, .live_ceiling = 40 });
    defer port.useMachine();
    port.resetTrace();
    var w: World = .{ .need = 30, .entries = &.{ 3, 4, 5 } };
    try testing.expectEqual(port.Verdict.refuse, throughPort(.peer_import, &w));
    try testing.expectEqualSlices(port.Step, &.{.refused_first}, port.trace.slice());
    try testing.expectEqual(@as(u64, 0), w.freed);
}

test "no change: a prefill that does not fit waits only while another request is live" {
    port.useFixed(.{ .active = 32, .live_ceiling = 40 });
    defer port.useMachine();
    var with: World = .{ .need = 12, .company = true };
    var alone: World = .{ .need = 12 };
    var fits: World = .{ .need = 4, .company = true };
    try testing.expectEqual(port.Verdict.wait, throughPort(.prompt_hold, &with));
    try testing.expectEqual(port.Verdict.admit, throughPort(.prompt_hold, &alone)); // alone it never waits
    try testing.expectEqual(port.Verdict.admit, throughPort(.prompt_hold, &fits));
}

test "no change: every reading under main's policy is the fixed machine reading" {
    port.usePolicy(&policy_main.policy);
    defer port.useMachine();
    const f: port.Fixed = .{ .active = 7, .live_ceiling = 11, .idle_ceiling = 13, .static_ceiling = 17, .context_ceiling = 19, .working_set = 23, .load_avail = 29, .proc_avail = 31, .load_room = 37, .host_avail = 41 };
    port.useFixed(f);
    for (std.enums.values(port.Site)) |site| {
        const s = port.spec(site);
        if (s.kind == .reading) {
            var it = s.figures.iterator();
            while (it.next()) |fig| {
                const want: u64 = switch (fig) {
                    .active => f.active,
                    .static => f.static_ceiling,
                    .context => f.context_ceiling,
                    .live => f.live_ceiling,
                    .idle => f.idle_ceiling,
                    .job => f.working_set - f.active,
                    .load => f.load_avail,
                    .proc => f.proc_avail,
                    .load_room => f.load_room,
                    .host => f.host_avail,
                };
                try testing.expectEqual(want, port.reading(site, fig, null, f.active));
            }
        }
    }
}

test "no change: the asker-less deciders run main's step once" {
    const R = struct {
        revised: ?bool = null,
        unloads: usize = 0,
        fn revise(ctx: *anyopaque, _: port.Grant, grow_only: bool) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.revised = grow_only;
        }
        fn unload(ctx: *anyopaque, _: port.Grant) bool {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.unloads += 1;
            return true;
        }
    };
    for ([_]bool{ false, true }) |grow_only| {
        var p: R = .{};
        port.reclaim(.pressure_reclamp, &.{ .ctx = &p, .grow_only = grow_only, .revise = R.revise });
        try testing.expectEqual(@as(?bool, grow_only), p.revised);
        var b: R = .{};
        port.reclaim(.budget_revise, &.{ .ctx = &b, .grow_only = grow_only, .revise = R.revise });
        try testing.expectEqual(@as(?bool, grow_only), b.revised);
    }
    var q: R = .{};
    port.reclaim(.squeezed_media_unload, &.{ .ctx = &q, .unload_idle = R.unload });
    try testing.expectEqual(@as(usize, 1), q.unloads);
}

test "the owner lifecycle: every (state, event) pair moves as the table says, and finished has no exits" {
    const L = port.Life;
    const E = port.LifeEvent;
    const want = struct {
        fn of(from: L, e: E) ?L {
            return switch (from) {
                .claimed => switch (e) {
                    .admit => .admitted,
                    .refuse, .finish => .finished,
                    .pass, .end => null,
                },
                .admitted => switch (e) {
                    .admit => .admitted,
                    .refuse, .finish => .finished,
                    .pass => .passing,
                    .end => null,
                },
                .passing => switch (e) {
                    .admit => .passing,
                    .pass => null,
                    .refuse, .finish => .finished,
                    .end => .admitted,
                },
                .finished => null,
            };
        }
    }.of;
    for (std.enums.values(L)) |from| for (std.enums.values(E)) |e| {
        if (want(from, e)) |to| {
            try testing.expectEqual(to, try port.life.apply(from, e));
        } else try testing.expectError(error.Refused, port.life.apply(from, e));
    };
    try testing.expect(port.life.terminal(.finished));
}

test "no change: main's policy decides every site the same with an owner through its whole life" {
    port.usePolicy(&policy_main.policy);
    defer port.useMachine();
    port.useFixed(.{ .active = 32, .live_ceiling = 40, .idle_ceiling = 36, .static_ceiling = 64, .context_ceiling = 56 });
    const refused_before = port.refusedMoves();
    for (decision_sites) |site| {
        if (port.spec(site).kind != .claim) continue;
        for (worlds()) |w0| {
            var bare = w0;
            var owned = w0;
            const want = throughPort(site, &bare);
            const o = port.open(site);
            try testing.expect(!o.isNone());
            try testing.expectEqual(port.Life.claimed, port.lifeOf(o).?);
            const got = throughPortAs(site, &owned, o);
            try testing.expectEqual(want, got);
            try testing.expectEqualSlices(bool, &bare.evicted, &owned.evicted);
            try testing.expectEqual(bare.unloaded, owned.unloaded);
            try testing.expectEqual(bare.freed, owned.freed);
            switch (got) {
                .admit => {
                    try testing.expectEqual(port.Life.admitted, port.lifeOf(o).?);
                    port.pass(o);
                    try testing.expectEqual(port.Life.passing, port.lifeOf(o).?);
                    port.end(o);
                    port.finish(o);
                },
                .wait => {
                    try testing.expectEqual(port.Life.claimed, port.lifeOf(o).?);
                    port.finish(o);
                },
                .refuse => if (port.spec(site).refusal_ends) {
                    try testing.expect(port.lifeOf(o) == null); // finished, its record free
                } else port.finish(o),
            }
            try testing.expect(port.lifeOf(o) == null);
        }
    }
    try testing.expectEqual(refused_before, port.refusedMoves());
}

test "the owner records are reused only under a new generation" {
    const a = port.open(.prompt);
    port.finish(a);
    const b = port.open(.prompt);
    defer port.finish(b);
    try testing.expect(port.lifeOf(a) == null);
    try testing.expectEqual(port.Life.claimed, port.lifeOf(b).?);
}

test "the admit-all test policy admits every claim and alone check, gives nothing back and keeps the lifecycle" {
    port.usePolicy(&policy_main.admit_all);
    defer port.usePolicy(&policy_main.policy);
    defer port.useMachine();
    port.useFixed(.{ .active = 32, .live_ceiling = 40 });
    for (decision_sites) |site| {
        var w: World = .{ .need = 200, .entries = &.{ 3, 4, 5 }, .idle = &.{ 1, 2 }, .emb = 1, .residency = 1 };
        const o = if (port.spec(site).kind == .claim) port.open(site) else port.Owner.none;
        try testing.expectEqual(port.Verdict.admit, throughPortAs(site, &w, o));
        try testing.expectEqual(@as(u64, 0), w.freed);
        port.finish(o);
    }
}
