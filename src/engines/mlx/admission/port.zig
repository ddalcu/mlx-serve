//! The admission port: every GPU-memory decision of the MLX engine is one call here, answered by the active policy.
//! A call names its `Site`; `spec` holds each site's kind and mode, their one definition. The caller brings its facts
//! (`Ask.fits` on its own bill) and the give-back steps it can offer (`Hooks`); the policy reads memory through the
//! one `Reader`, orders the steps and gives the verdict. Main's policy (`policy_main.zig`) is the default; a policy is
//! never absent. The evict, budget and unload primitives take a `Grant`, which only this file makes and only a policy
//! is handed, so a decision taken outside the port does not compile.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const system = @import("../../../sdk/util/system.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const log = @import("../../../sdk/util/log.zig");
const Handle = @import("accounts.zig").Handle;
const testing = std.testing;

pub const Kind = enum {
    /// Admit, wait or refuse work, giving back what the mode allows first.
    claim,
    /// Whether a claim would fit with everything it may take gone; no side effect (connection-thread pre-checks).
    alone,
    /// A memory figure a sizer prices against (`Figure`).
    reading,
    /// A decision no request asked for: a budget re-clamp or an idle unload.
    reclaim,
};

/// What a claim may give back. A policy takes them in this order: media, the hot cache, idle models.
pub const Takes = struct { media: bool = false, hot_cache: bool = false, idle_models: bool = false };

/// When the caller's own give-back (`Hooks.own`) runs: before the policy's steps, or after its hot-cache pass.
pub const Own = enum { none, before_policy, after_policy };

/// What a claim that still does not fit gets: a refusal, or a wait behind live work (`Ask.company`).
pub const NoFit = enum { refuse, wait };

pub const Mode = struct {
    /// Refuse, with nothing given back, a claim that cannot fit even with all it may take gone (`Ask.fits_alone`).
    refuse_first: bool = false,
    takes: Takes = .{},
    own: Own = .none,
    no_fit: NoFit = .refuse,
};

/// The memory figure a reading returns.
pub const Figure = enum {
    /// MLX's live bytes.
    active,
    /// The machine's static ceiling, the same boot to boot (`staticGpuMemoryCeiling`).
    static,
    /// The static ceiling less the OS reserve, which a served context is decided under (`contextCeiling`).
    context,
    /// The GPU ceiling under external pressure now (`currentGpuMemoryCeiling`).
    live,
    /// The ceiling a hot cache may keep while the server idles (`idleCacheGpuMemoryCeiling`).
    idle,
    /// The room a running job may still take: Metal's working set less live bytes.
    job,
    /// Host RAM a model load may take (`getLoadAvailableMemBytes`).
    load,
    /// The per-process limit's room, where the OS has one (iOS); 0 elsewhere.
    proc,
    /// Host RAM a load can take beside everything resident.
    load_room,
    /// Host RAM the OS will grant now.
    host,
};

pub const Figures = std.EnumSet(Figure);

pub const Spec = struct {
    kind: Kind,
    mode: Mode = .{},
    /// The figures a `reading` site may ask for.
    figures: Figures = .empty,
    /// A refusal here ends the owner's request or job. False: the claim is an optional part of work that goes on
    /// without it (a module restore that falls back to a cold prefill, a bundle's tail).
    refusal_ends: bool = true,
};

/// Every decision site, one per call. A new decider adds its site here, and `spec` gives it a kind and mode.
pub const Site = enum {
    /// The prefill's admission pass on the inference thread (`prefill.zig`).
    prompt,
    /// The connection thread's guard before a prompt is queued (`admitPrompt`).
    prompt_precheck,
    /// A pending prompt beside live work, re-billed before its prefill (`slotHoldsForMemory`).
    prompt_hold,
    /// An SSD module snapshot restored into a prompt (`restoreDiskModule`).
    module_restore,
    /// An owed SSD flush slice staging its blob in host memory (`admitModuleStaging`).
    ssd_staging,
    /// A peer import: a single module, a bundle's boundary, or an engine-KV session.
    peer_import,
    /// A bundle's optional tail after its boundary was admitted.
    peer_import_tail,
    /// The SSD read-back of a session tip for another machine's export (`tipHit`).
    peer_export_readback,
    /// The contiguous copies an export makes on the inference thread.
    peer_export_copy,
    /// A load refused for memory, retried after idle unloads (`ensureLoaded`).
    load_retry,
    /// Idle unloads that let a load fit in RAM (`makeRoomInRam`).
    load_ram,
    /// The load preflight: a resident media cache lets go before a load is refused (`availForLoad`).
    load_preflight,
    /// A media job on the inference thread (`runGenRequests`).
    media_job,
    /// The registry's caps (resident bytes, model count) for a load: idle models are planned out, oldest first, until
    /// they hold, through the engine table (`Admission.registry_gate`).
    registry_gate,
    /// The sender's check that the receiver can take an export.
    peer_export_receiver,
    /// The connection thread's check before an import body is read.
    peer_import_upload,
    /// The live room a prompt's bill compares against (`prefillAdmissionBill`).
    prompt_bill,
    /// The live room a per-request prefill width is chosen in (`requestPrefillChunkNow`).
    request_chunk,
    /// The live room of one prefill chunk, one import or one staging slice (`prefillHeadroomNow`).
    chunk_room,
    /// The static room the served context is decided under (`memoryLimitAt`).
    served_context,
    /// The static room the load-time prefill width and a model's own pass are pinned under (`pinPrefillChunk`).
    chunk_pin,
    /// The live room the largest context fits now (`computeMemoryContext`, `/props`).
    memory_context,
    /// The room a running media job may still take, as the host table hands it to the plugin (`Request.gpu_room`).
    job_room,
    /// The hot-cache budget at load and at every revise (`prefixCacheMemForLoad`).
    cache_plan,
    /// The static room a streamed bank shares with one prompt (`driver.streamRoom`).
    stream_room,
    /// The live bytes a pending prompt's sibling ledger counts (`slotHoldsForMemory`).
    hold_ledger,
    /// What an eviction gave back, live, for the shared-entry stop (`evictLruToAdmit`).
    evict_measure,
    /// Host RAM a model load may take, and the room beside residents (load preflight, `makeRoomInRam`).
    load_room,
    /// The GPU working set a media model's load still has (`media_load.zig`).
    media_load_gpu,
    /// Whether a media job grew live memory, which re-checks the budgets (`runGenRequests`).
    media_job_growth,
    /// Host RAM per rank that a pipeline split plans from (`cluster/distributed.zig`).
    cluster_place,
    /// A change in the OS memory-pressure level re-clamps the hot-cache budgets (`followMemoryPressure`).
    pressure_reclamp,
    /// A squeezed hot cache unloads one idle media model (`reclaimSqueezedCache`).
    squeezed_media_unload,
    /// Residency changed (a load, an unload, a media job, a prefill in the armed window): the budgets follow.
    budget_revise,
};

/// The one definition of each site's kind and mode.
pub fn spec(site: Site) Spec {
    return switch (site) {
        .prompt => .{ .kind = .claim, .mode = .{ .takes = .{ .media = true, .hot_cache = true }, .own = .after_policy } },
        // The hot-cache step here credits what the inference thread's pass gives back; it evicts nothing itself.
        .prompt_precheck => .{ .kind = .claim, .mode = .{ .takes = .{ .hot_cache = true, .idle_models = true } } },
        .prompt_hold => .{ .kind = .claim, .mode = .{ .no_fit = .wait } },
        .module_restore => .{ .kind = .claim, .mode = .{ .takes = .{ .hot_cache = true } }, .refusal_ends = false },
        .ssd_staging => .{ .kind = .claim, .mode = .{ .takes = .{ .hot_cache = true } } },
        .peer_import => .{ .kind = .claim, .mode = .{ .refuse_first = true, .takes = .{ .hot_cache = true } } },
        // Ask only: an optional tail never takes anything back.
        .peer_import_tail => .{ .kind = .claim, .refusal_ends = false },
        // Another machine's request gives back nothing local.
        .peer_export_readback, .peer_export_copy => .{ .kind = .claim },
        .load_retry, .registry_gate => .{ .kind = .claim, .mode = .{ .takes = .{ .idle_models = true } } },
        .load_ram => .{ .kind = .claim, .mode = .{ .refuse_first = true, .takes = .{ .idle_models = true } } },
        .load_preflight => .{ .kind = .claim, .mode = .{ .takes = .{ .media = true } } },
        .media_job => .{ .kind = .claim },
        .peer_export_receiver, .peer_import_upload => .{ .kind = .alone },
        .prompt_bill, .request_chunk, .chunk_room, .memory_context => .{ .kind = .reading, .figures = .initMany(&.{ .active, .live }) },
        .served_context, .chunk_pin => .{ .kind = .reading, .figures = .initOne(.context) },
        .stream_room => .{ .kind = .reading, .figures = .initOne(.static) },
        .cache_plan => .{ .kind = .reading, .figures = .initMany(&.{ .active, .live, .idle, .static }) },
        .hold_ledger, .evict_measure, .media_job_growth => .{ .kind = .reading, .figures = .initOne(.active) },
        .load_room => .{ .kind = .reading, .figures = .initMany(&.{ .load, .proc, .load_room }) },
        .media_load_gpu, .job_room => .{ .kind = .reading, .figures = .initOne(.job) },
        .cluster_place => .{ .kind = .reading, .figures = .initOne(.host) },
        .pressure_reclamp, .budget_revise => .{ .kind = .reclaim, .mode = .{ .takes = .{ .hot_cache = true } } },
        .squeezed_media_unload => .{ .kind = .reclaim, .mode = .{ .takes = .{ .idle_models = true } } },
    };
}

pub const Verdict = enum { admit, wait, refuse };

/// The right to run an evict, budget or unload primitive. Only `grant` makes one, and only a policy is handed one.
pub const Grant = struct { key: *const Key };
const Key = struct { k: u8 };
const key: Key = .{ .k = 0 };

fn grant() Grant {
    return .{ .key = &key };
}

/// A test that drives a primitive directly.
pub const test_grant: Grant = if (builtin.is_test) .{ .key = &key } else @compileError("a grant outside a test is made by the port only");

/// The give-back steps a caller can offer. Each re-asks nothing itself; the policy re-asks `Ask.fits` after a step that
/// gave something back.
pub const Hooks = struct {
    /// Media step `i` (0, 1, ...): null when there is no step `i`, else whether it gave something back.
    media: ?*const fn (ctx: *anyopaque, i: u8) ?bool = null,
    /// Take over the entry the prompt restored from instead of copying it; true when it moved.
    take_over: ?*const fn (ctx: *anyopaque) bool = null,
    /// One hot-cache pass, evicting until the claim fits or nothing is left; true when it fits after. Off the
    /// inference thread it evicts nothing and answers whether the pass there will make the claim fit.
    evict: ?*const fn (ctx: *anyopaque, g: Grant, after_own: bool) bool = null,
    /// The caller's own give-back; true when it gave something back. A hook that fails keeps its error in `ctx` and
    /// answers false; the caller returns it after the claim.
    own: ?*const fn (ctx: *anyopaque) bool = null,
    /// One idle-model step; false when nothing idle is left.
    unload_idle: ?*const fn (ctx: *anyopaque, g: Grant) bool = null,
};

pub const Ask = struct {
    ctx: *anyopaque,
    /// The caller's bill against the reading it priced it with. Null: the caller has no test of its own, and the claim
    /// is `bytes`.
    fits: ?*const fn (ctx: *anyopaque) bool = null,
    /// Whether the claim fits with everything its mode may take gone (`Mode.refuse_first`).
    fits_alone: ?*const fn (ctx: *anyopaque) bool = null,
    /// The claim's bytes as the caller priced them, where it has no `fits`.
    bytes: u64 = 0,
    /// Live work runs beside this claim, so a wait ends.
    company: bool = false,
    hooks: Hooks = .{},
    /// The request or job this claim is for (`open`); none for a claim that holds nothing once decided.
    owner: Owner = .none,
    /// The claim's price once it is admitted, where the caller computes it after the give-back steps (a prompt's bill
    /// at the warm prefix the steps left); null: `bytes`.
    price: ?*const fn (ctx: *anyopaque) u64 = null,
};

// ── the owner lifecycle: one record per request or job, kept here ──

/// An owner's place in its life: claimed (asked, not yet admitted), admitted, in a pass, finished.
pub const Life = enum { claimed, admitted, passing, finished };

/// What moves an owner. `admit` and `refuse` come from a claim's verdict; `pass`, `end` and `finish` from its caller.
pub const LifeEvent = enum { admit, refuse, pass, end, finish };

pub const life = @import("lifecycle.zig").Machine(Life, LifeEvent, &.{
    .{ .claimed, .admit, .admitted },
    .{ .claimed, .refuse, .finished },
    .{ .claimed, .finish, .finished },
    // A later claim of an admitted owner (its prompt after its hold, a grow) is granted or refused in place.
    .{ .admitted, .admit, .admitted },
    .{ .admitted, .refuse, .finished },
    .{ .admitted, .pass, .passing },
    .{ .admitted, .finish, .finished },
    .{ .passing, .admit, .passing },
    .{ .passing, .refuse, .finished },
    .{ .passing, .end, .admitted },
    .{ .passing, .finish, .finished },
});

/// A handle to one owner record: its slot and the generation that opened it; `none` = no owner.
pub const Owner = packed struct(u32) {
    slot: u16,
    gen: u16,
    pub const none: Owner = .{ .slot = 0, .gen = 0 };
    pub fn isNone(o: Owner) bool {
        return o.gen == 0;
    }
};

pub const Record = struct {
    gen: u16 = 0,
    site: Site = .prompt,
    life: Life = .finished,
    /// What the claims granted so far priced, in the caller's terms; a policy that keeps its own bookkeeping reads it.
    bytes: u64 = 0,
    /// The memory accounts the owner's work allocates in (`link`): a slot's keep and work accounts.
    accounts: [2]Handle = .{ .none, .none },
};

pub const MAX_OWNERS = 512;

pub const Reclaim = struct {
    ctx: *anyopaque,
    /// A re-clamp that may raise a budget but never lower one.
    grow_only: bool = false,
    /// Re-clamp every resident hot cache's budget.
    revise: ?*const fn (ctx: *anyopaque, g: Grant, grow_only: bool) void = null,
    /// Unload one idle model; false when none is.
    unload_idle: ?*const fn (ctx: *anyopaque, g: Grant) bool = null,
};

/// A policy: the code behind the port that decides.
pub const Policy = struct {
    name: []const u8,
    claim: *const fn (site: Site, mode: Mode, ask: *const Ask, g: Grant) Verdict,
    alone: *const fn (site: Site, ask: *const Ask) bool,
    reading: *const fn (site: Site, figure: Figure, config: ?*const ModelConfig, active: u64) u64,
    reclaim: *const fn (site: Site, mode: Mode, r: *const Reclaim, g: Grant) void,
    /// After every owner move the port made: `from` → `to` on `event`.
    moved: *const fn (owner: Owner, rec: *const Record, from: Life, event: LifeEvent) void,
    /// The owner's prompt ended, on every exit (`promptEnd`).
    prompt_end: *const fn (owner: Owner) void = noPromptEnd,
    /// The policy counts admitted owners' unheld prices itself, so a caller's own promise count stands aside.
    owes: bool = false,
};

fn noPromptEnd(_: Owner) void {}

/// The one source of machine memory readings. Every live read a decision takes goes through it, so a test can fix them.
pub const Reader = struct {
    active: *const fn () u64,
    live_ceiling: *const fn (config: ?*const ModelConfig, active: u64) u64,
    idle_ceiling: *const fn (config: ?*const ModelConfig, active: u64) u64,
    static_ceiling: *const fn () u64,
    context_ceiling: *const fn () u64,
    working_set: *const fn () u64,
    load_avail: *const fn () u64,
    proc_avail: *const fn () u64,
    load_room: *const fn () u64,
    host_avail: *const fn () u64,
};

fn machineActive() u64 {
    return system.memoryNow().active;
}

/// The machine's own readings.
pub const machine: Reader = .{
    .active = machineActive,
    .live_ceiling = memory_ceiling.currentGpuMemoryCeiling,
    .idle_ceiling = memory_ceiling.idleCacheGpuMemoryCeiling,
    .static_ceiling = memory_ceiling.staticGpuMemoryCeiling,
    .context_ceiling = memory_ceiling.contextCeiling,
    .working_set = workingSet,
    .load_avail = system.getLoadAvailableMemBytes,
    .proc_avail = system.getProcAvailableMemBytes,
    .load_room = system.getLoadRoomBytes,
    .host_avail = system.getAvailableMemBytes,
};

fn workingSet() u64 {
    return mlx.maxRecommendedWorkingSet();
}

/// Fixed readings in place of the machine's; a ceiling is the same for every model and active figure.
pub const Fixed = struct {
    active: u64 = 0,
    live_ceiling: u64 = 0,
    idle_ceiling: u64 = 0,
    static_ceiling: u64 = 0,
    context_ceiling: u64 = 0,
    working_set: u64 = 0,
    load_avail: u64 = 0,
    proc_avail: u64 = 0,
    load_room: u64 = 0,
    host_avail: u64 = 0,
};

const State = struct {
    policy: *const Policy,
    reader: *const Reader,
    fixed: Fixed = .{},
    records: [MAX_OWNERS]Record = @splat(.{}),
    next_gen: u16 = 1,
    /// Lifecycle moves refused (a caller out of order): counted and logged, never applied.
    refused_moves: u32 = 0,
    /// `asking`.
    asker: Owner = .none,
};

pub const state_shared = @import("../../../sdk/util/shared.zig").Shared(State, "admission_port", .{
    .policy = &@import("policy_main.zig").policy,
    .reader = &machine,
}, @This());

fn st() *State {
    return state_shared.get();
}

const fixed_reader: Reader = .{
    .active = struct {
        fn f() u64 {
            return st().fixed.active;
        }
    }.f,
    .live_ceiling = struct {
        fn f(_: ?*const ModelConfig, _: u64) u64 {
            return st().fixed.live_ceiling;
        }
    }.f,
    .idle_ceiling = struct {
        fn f(_: ?*const ModelConfig, _: u64) u64 {
            return st().fixed.idle_ceiling;
        }
    }.f,
    .static_ceiling = struct {
        fn f() u64 {
            return st().fixed.static_ceiling;
        }
    }.f,
    .context_ceiling = struct {
        fn f() u64 {
            return st().fixed.context_ceiling;
        }
    }.f,
    .working_set = struct {
        fn f() u64 {
            return st().fixed.working_set;
        }
    }.f,
    .load_avail = struct {
        fn f() u64 {
            return st().fixed.load_avail;
        }
    }.f,
    .proc_avail = struct {
        fn f() u64 {
            return st().fixed.proc_avail;
        }
    }.f,
    .load_room = struct {
        fn f() u64 {
            return st().fixed.load_room;
        }
    }.f,
    .host_avail = struct {
        fn f() u64 {
            return st().fixed.host_avail;
        }
    }.f,
};

/// The reader every policy reads through.
pub fn reader() *const Reader {
    return st().reader;
}

/// Read `f` in place of the machine until `useMachine`.
pub fn useFixed(f: Fixed) void {
    st().fixed = f;
    st().reader = &fixed_reader;
}

pub fn useMachine() void {
    st().reader = &machine;
}

pub fn policy() *const Policy {
    return st().policy;
}

pub fn usePolicy(p: *const Policy) void {
    st().policy = p;
}

// ── the calls ──

pub fn claim(site: Site, ask: *const Ask) Verdict {
    const s = spec(site);
    std.debug.assert(s.kind == .claim);
    const v = st().policy.claim(site, s.mode, ask, grant());
    if (!ask.owner.isNone()) switch (v) {
        .admit => {
            if (recordOf(ask.owner)) |r| r.bytes +|= ask.bytes;
            move(ask.owner, .admit);
        },
        .refuse => if (s.refusal_ends) move(ask.owner, .refuse),
        .wait => {},
    };
    return v;
}

/// A new owner in `claimed`, for `site`'s request or job; `none` when every record is in use (its claims then decide
/// as an owner-less claim's).
pub fn open(site: Site) Owner {
    const state = st();
    for (&state.records, 0..) |*r, i| {
        if (i == 0 or r.life != .finished) continue;
        const gen = state.next_gen;
        state.next_gen = if (gen == std.math.maxInt(u16)) 1 else gen + 1;
        r.* = .{ .gen = gen, .site = site, .life = .claimed };
        return .{ .slot = @intCast(i), .gen = gen };
    }
    return .none;
}

/// The owner takes part in a scheduler pass (a prompt pass, a decode tick, a job's run).
pub fn pass(o: Owner) void {
    move(o, .pass);
}

/// The owner's pass ended.
pub fn end(o: Owner) void {
    move(o, .end);
}

/// The owner is done; its record is free once the policy has seen the move.
pub fn finish(o: Owner) void {
    move(o, .finish);
}

/// Lifecycle moves refused so far.
pub fn refusedMoves() u32 {
    return st().refused_moves;
}

/// Whether the owner is in a pass (a pass that ended in a refusal is not).
pub fn inPass(o: Owner) bool {
    const r = recordOf(o) orelse return false;
    return r.life == .passing;
}

pub fn lifeOf(o: Owner) ?Life {
    const r = recordOf(o) orelse return null;
    return r.life;
}

fn recordOf(o: Owner) ?*Record {
    if (o.isNone()) return null;
    const r = &st().records[o.slot];
    return if (r.gen == o.gen) r else null;
}

/// The one write of an owner's state: from the state it is in, along the table, or refused.
fn move(o: Owner, event: LifeEvent) void {
    const r = recordOf(o) orelse return;
    const from = r.life;
    r.life = life.apply(from, event) catch {
        st().refused_moves +%= 1;
        log.warn("[admission] owner {d} ({s}): {s} refused in state {s}\n", .{ o.slot, @tagName(r.site), @tagName(event), @tagName(from) });
        return;
    };
    st().policy.moved(o, r, from, event);
    if (r.life == .finished) r.gen = 0;
}

/// The owner's work allocates in `accounts` from now on (a slot's keep and work accounts, opened at its first prefill).
pub fn link(o: Owner, accounts: [2]Handle) void {
    const r = recordOf(o) orelse return;
    r.accounts = accounts;
}

/// The owner's prompt ended (every exit): what it priced and does not hold yet stops counting.
pub fn promptEnd(o: Owner) void {
    if (recordOf(o) == null) return;
    st().policy.prompt_end(o);
}

/// The live owner record of `o`, or null.
pub fn ownerRecord(o: Owner) ?*const Record {
    return recordOf(o);
}

/// Every owner record (a policy walks the live ones).
pub fn records() []const Record {
    return &st().records;
}

/// The owner whose own claim is being priced now: a policy that counts owners' prices leaves it out of the figure
/// that claim is compared against. `asking(o)` returns the asker before it; `asked` restores it.
pub fn asking(o: Owner) Owner {
    const prev = st().asker;
    st().asker = o;
    return prev;
}

pub fn asked(prev: Owner) void {
    st().asker = prev;
}

pub fn asker() Owner {
    return st().asker;
}

pub fn alone(site: Site, ask: *const Ask) bool {
    std.debug.assert(spec(site).kind == .alone);
    return st().policy.alone(site, ask);
}

/// The live bytes `site` prices against.
pub fn active(site: Site) u64 {
    return reading(site, .active, null, 0);
}

/// Figure `f` at `site`; `active_now` is the live figure the caller read through `active` (a ceiling depends on it).
pub fn reading(site: Site, f: Figure, config: ?*const ModelConfig, active_now: u64) u64 {
    const s = spec(site);
    std.debug.assert(s.kind == .reading and s.figures.contains(f));
    return st().policy.reading(site, f, config, active_now);
}

pub fn reclaim(site: Site, r: *const Reclaim) void {
    const s = spec(site);
    std.debug.assert(s.kind == .reclaim);
    st().policy.reclaim(site, s.mode, r, grant());
}

// ── the step trace a test reads ──

/// A give-back step a policy ran, in order.
pub const Step = enum { refused_first, media, take_over, evict, own, evict_after_own, unload_idle, revise, waited };

pub const Trace = struct {
    steps: [32]Step = undefined,
    n: usize = 0,

    pub fn slice(t: *const Trace) []const Step {
        return t.steps[0..t.n];
    }
};

/// Test builds record every step a policy runs; other builds record nothing.
pub var trace: if (builtin.is_test) Trace else void = if (builtin.is_test) .{} else {};

pub fn record(s: Step) void {
    if (comptime builtin.is_test) {
        if (trace.n < trace.steps.len) {
            trace.steps[trace.n] = s;
            trace.n += 1;
        }
    }
}

pub fn resetTrace() void {
    if (comptime builtin.is_test) trace = .{};
}

// ── tests ──

test "every site has a spec, and a reading site names its figures" {
    for (std.enums.values(Site)) |site| {
        const s = spec(site);
        try testing.expect(s.kind != .reading or s.figures.count() > 0);
        try testing.expect(s.kind == .reading or s.figures.count() == 0);
    }
}

test "the fixed reader answers every reading in place of the machine" {
    defer useMachine();
    useFixed(.{ .active = 3, .live_ceiling = 10, .idle_ceiling = 9, .static_ceiling = 12, .context_ceiling = 11 });
    try testing.expectEqual(@as(u64, 3), reader().active());
    try testing.expectEqual(@as(u64, 10), reader().live_ceiling(null, 3));
    try testing.expectEqual(@as(u64, 9), reader().idle_ceiling(null, 3));
    try testing.expectEqual(@as(u64, 12), reader().static_ceiling());
    try testing.expectEqual(@as(u64, 11), reader().context_ceiling());
}
