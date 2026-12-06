//! memv4's admission policy behind the port: main's give-back order and refusals, with one more term in the live
//! figure a claim is compared against. Each admitted owner's prompt price that its memory accounts do not hold yet
//! counts as used: `price - held`, with no margin, from the claim that admitted it until its prompt ends (or the owner
//! finishes). After the prompt, an owner counts only what its accounts hold, which MLX's live bytes already include.
//! An owner that does not fit waits where main's does (the prompt hold); there is no queue of its own.
//!
//! On by default (`MLX_SERVE_MEMV4=0`: main's policy). It needs the allocator accounts (`mlx/accounts.zig`), which the
//! lever turns on; a build or process without them keeps main's policy.

const std = @import("std");
const port = @import("port.zig");
const main = @import("policy_main.zig");
const ledger = @import("ledger.zig");
const Handle = @import("accounts.zig").Handle;
const env = @import("../../../env.zig");
const mlx_accounts = @import("../../../mlx/accounts.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

pub const policy: port.Policy = .{
    .name = "memv4",
    .claim = claim,
    .alone = main.policy.alone,
    .reading = reading,
    .reclaim = main.policy.reclaim,
    .moved = moved,
    .prompt_end = promptEnd,
    .owes = true,
};

const State = struct {
    /// Each owner's admitted prompt price, by owner slot, valid for `gen`.
    price: [port.MAX_OWNERS]u64 = @splat(0),
    gen: [port.MAX_OWNERS]u16 = @splat(0),
    /// The inference thread, which alone reads the accounts; another thread reads `published`.
    thread: ?std.Thread.Id = null,
    published: std.atomic.Value(u64) = .init(0),
    /// The bytes an account holds (a test plants its own).
    held: *const fn (Handle) u64 = ledger.heldBy,
};

pub const state_shared = @import("../../../sdk/util/shared.zig").Shared(State, "admission_memv4", .{}, @This());

fn st() *State {
    return state_shared.get();
}

/// Whether the lever asks for memv4: on unless `MLX_SERVE_MEMV4=0`.
pub fn wanted(raw: ?[*:0]const u8) bool {
    return env.notOffValue(raw);
}

/// What `install` does at process start.
pub const Install = enum {
    /// main's policy, with no line: the lever is off, or the build has no allocator accounts (Linux, Windows), so the
    /// default can never be met there.
    main_quiet,
    /// main's policy, with a warning: a build that has the accounts asked for memv4, but the recorder is off.
    main_warn,
    /// memv4 decides.
    memv4,
};

/// The one decision behind `install`: `asked` is the lever, `available` whether the build has the accounts, `recording`
/// whether the recorder is on.
pub fn installs(asked: bool, available: bool, recording: bool) Install {
    if (!asked or !available) return .main_quiet;
    return if (recording) .memv4 else .main_warn;
}

/// At process start, after the accounts lever: memv4 decides when the lever asks for it and the accounts record.
pub fn install() void {
    switch (installs(wanted(env.get(.MLX_SERVE_MEMV4)), mlx_accounts.available, mlx_accounts.on())) {
        .main_quiet => {},
        .main_warn => log.warn("[admission] memv4 needs the allocator accounts, which this process does not record: main's policy decides\n", .{}),
        .memv4 => {
            port.usePolicy(&policy);
            log.info("[admission] memv4: an admitted prompt's price that its accounts do not hold yet counts as used (MLX_SERVE_MEMV4=0: main's policy)\n", .{});
        },
    }
}

/// The inference thread, at its start.
pub fn bindThread() void {
    st().thread = std.Thread.getCurrentId();
}

/// The prompt sites: a pending prompt's hold and the prefill's own claim. A later claim replaces the earlier price.
fn priced(site: port.Site) bool {
    return site == .prompt or site == .prompt_hold;
}

fn claim(site: port.Site, mode: port.Mode, ask: *const port.Ask, g: port.Grant) port.Verdict {
    const prev = port.asking(if (ask.owner.isNone()) port.asker() else ask.owner);
    defer port.asked(prev);
    const before = owed();
    const v = main.policy.claim(site, mode, ask, g);
    if (before > 0) log.info("[admission] memv4: {d} MB priced and not yet held counted against {s} ({s})\n", .{ before >> 20, @tagName(site), @tagName(v) });
    if (v == .admit and priced(site) and port.ownerRecord(ask.owner) != null) {
        const s = st();
        s.price[ask.owner.slot] = if (ask.price) |f| f(ask.ctx) else ask.bytes;
        s.gen[ask.owner.slot] = ask.owner.gen;
    }
    return v;
}

/// The figures a claim compares its bill with; the sizers and the eviction measures read main's.
fn counts(site: port.Site) bool {
    return switch (site) {
        .prompt_bill, .request_chunk, .chunk_room => true,
        else => false,
    };
}

fn reading(site: port.Site, figure: port.Figure, config: ?*const ModelConfig, active: u64) u64 {
    const r = main.policy.reading(site, figure, config, active);
    if (figure != .active or !counts(site)) return r;
    return r +| owed();
}

/// Every live owner's admitted price less what its accounts hold, the asker's own left out.
pub fn owed() u64 {
    const s = st();
    if (s.thread) |t| if (t != std.Thread.getCurrentId()) return s.published.load(.monotonic);
    const skip = port.asker();
    var total: u64 = 0;
    var own: u64 = 0;
    for (port.records(), 0..) |r, i| {
        if (r.life == .finished or s.price[i] == 0 or s.gen[i] != r.gen) continue;
        var held: u64 = 0;
        for (r.accounts) |h| if (!h.isNone()) {
            held +|= s.held(h);
        };
        const unheld = s.price[i] -| held;
        total +|= unheld;
        if (!skip.isNone() and skip.slot == i and skip.gen == r.gen) own = unheld;
    }
    s.published.store(total, .monotonic);
    return total - own;
}

fn moved(owner: port.Owner, rec: *const port.Record, _: port.Life, _: port.LifeEvent) void {
    if (rec.life == .finished) st().price[owner.slot] = 0;
}

fn promptEnd(owner: port.Owner) void {
    st().price[owner.slot] = 0;
}

// ── tests ──

const Fake = struct {
    var bytes: [4]u64 = @splat(0);
    fn held(h: Handle) u64 {
        return if (h.index < bytes.len) bytes[h.index] else 0;
    }
};

/// memv4 over the fixed reader and fake account bytes, every record and price cleared; `done` puts main's back.
fn useFake(active: u64) void {
    st().* = .{ .held = Fake.held };
    Fake.bytes = @splat(0);
    port.usePolicy(&policy);
    port.useFixed(.{ .active = active, .live_ceiling = 100 << 30, .context_ceiling = 100 << 30, .static_ceiling = 100 << 30 });
}

fn done() void {
    st().* = .{};
    port.usePolicy(&main.policy);
    port.useMachine();
}

const Admit = struct {
    fn yes(_: *anyopaque) bool {
        return true;
    }
};

/// An owner admitted at `.prompt` for `price` bytes, its accounts `keep` and `work`.
fn admitted(price: u64, keep: u32, work: u32) port.Owner {
    const o = port.open(.prompt);
    var unused: u8 = 0;
    std.debug.assert(port.claim(.prompt, &.{ .ctx = &unused, .fits = Admit.yes, .bytes = price, .owner = o }) == .admit);
    port.link(o, .{ .{ .index = keep, .gen = 1 }, .{ .index = work, .gen = 1 } });
    return o;
}

test "memv4: an admitted prompt's price less what its accounts hold counts in the claim figure, with no margin" {
    useFake(10 << 30);
    defer done();
    const o = admitted(8 << 30, 1, 2);
    defer port.finish(o);
    try testing.expectEqual(@as(u64, 18 << 30), port.active(.prompt_bill));
    Fake.bytes[1] = 1 << 30;
    Fake.bytes[2] = 2 << 30;
    try testing.expectEqual(@as(u64, 15 << 30), port.active(.prompt_bill));
    // Held past the price owes nothing; the sizers read main's figure.
    Fake.bytes[2] = 9 << 30;
    try testing.expectEqual(@as(u64, 10 << 30), port.active(.prompt_bill));
    try testing.expectEqual(@as(u64, 10 << 30), port.active(.cache_plan));
}

test "memv4: at the prompt's end its unheld price stops counting; only what its accounts hold stays" {
    useFake(10 << 30);
    defer done();
    const o = admitted(8 << 30, 1, 2);
    defer port.finish(o);
    Fake.bytes[1] = 3 << 30;
    try testing.expectEqual(@as(u64, 15 << 30), port.active(.prompt_bill));
    port.promptEnd(o);
    try testing.expectEqual(@as(u64, 10 << 30), port.active(.prompt_bill));
}

test "memv4: a finished owner owes nothing, and an owner is not counted against its own claim" {
    useFake(10 << 30);
    defer done();
    const a = admitted(4 << 30, 0, 0);
    const b = admitted(2 << 30, 0, 0);
    try testing.expectEqual(@as(u64, 16 << 30), port.active(.prompt_bill));
    const prev = port.asking(b);
    try testing.expectEqual(@as(u64, 14 << 30), port.active(.prompt_bill));
    port.asked(prev);
    port.finish(a);
    try testing.expectEqual(@as(u64, 12 << 30), port.active(.prompt_bill));
    port.finish(b);
    try testing.expectEqual(@as(u64, 10 << 30), port.active(.prompt_bill));
}

test "memv4: a later prompt claim replaces the hold's price, priced after its give-back steps" {
    useFake(0);
    defer done();
    const o = port.open(.prompt);
    defer port.finish(o);
    var unused: u8 = 0;
    try testing.expectEqual(port.Verdict.admit, port.claim(.prompt_hold, &.{ .ctx = &unused, .fits = Admit.yes, .bytes = 6 << 30, .owner = o }));
    try testing.expectEqual(@as(u64, 6 << 30), port.active(.prompt_bill));
    const P = struct {
        fn price(_: *anyopaque) u64 {
            return 5 << 30;
        }
    };
    try testing.expectEqual(port.Verdict.admit, port.claim(.prompt, &.{ .ctx = &unused, .fits = Admit.yes, .bytes = 9 << 30, .price = P.price, .owner = o }));
    try testing.expectEqual(@as(u64, 5 << 30), port.active(.prompt_bill));
}

test "memv4: a prompt that does not fit beside an owed price waits on the hold, as main's does, with no step of its own" {
    useFake(0);
    defer done();
    const a = admitted(4 << 30, 0, 0);
    defer port.finish(a);
    const b = port.open(.prompt_hold);
    defer port.finish(b);
    const No = struct {
        fn fits(_: *anyopaque) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    port.resetTrace();
    try testing.expectEqual(port.Verdict.wait, port.claim(.prompt_hold, &.{ .ctx = &unused, .fits = No.fits, .company = true, .bytes = 1, .owner = b }));
    try testing.expectEqualSlices(port.Step, &.{.waited}, port.trace.slice());
    // Alone, it goes on to the prompt's own claim, as main's does.
    try testing.expectEqual(port.Verdict.admit, port.claim(.prompt_hold, &.{ .ctx = &unused, .fits = No.fits, .company = false, .bytes = 1, .owner = b }));
}

test "memv4: the lever is on by default; MLX_SERVE_MEMV4=0 keeps main's policy" {
    try testing.expect(wanted(null));
    try testing.expect(!wanted("0"));
    try testing.expect(wanted("1"));
    try testing.expectEqualStrings("on", env.info(.MLX_SERVE_MEMV4).default);
}

test "memv4: a build without the allocator accounts keeps main's policy with no warning; a recorder that is off warns" {
    // Linux and Windows: the lever is on by default, but the build has no accounts, so no start warns.
    try testing.expectEqual(Install.main_quiet, installs(true, false, false));
    try testing.expectEqual(Install.main_quiet, installs(false, false, false));
    // macOS: memv4 asked for and the recorder off (an allocation came first) is the one case that warns.
    try testing.expectEqual(Install.main_warn, installs(true, true, false));
    try testing.expectEqual(Install.memv4, installs(true, true, true));
    try testing.expectEqual(Install.main_quiet, installs(false, true, true));
    try testing.expectEqual(Install.main_quiet, installs(false, true, false));
}
