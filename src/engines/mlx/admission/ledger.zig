//! The ledger: the one owner of the memory accounts (`accounts.zig`) MLX's allocator records into
//! (`recorder_mlx.zig`). It alone opens, closes, scopes and moves an account: every write of the table and the
//! recorder takes its `Right`, which only this file makes, so a write anywhere else does not compile. It decides
//! nothing; a policy reads its accounts.
//!
//! The accounts it keeps: a model's weights and model-level caches (`model`, opened at its load) and its decode steps
//! (`step`); a slot's KV, state and checkpoints (`keep`) and its prompt's forwards (`work`), opened at its first
//! prefill; a model's merged decode state (`group`); each hot-cache entry, pending SSD holder and encoder cache
//! (`entry`); each media, vision or embedding job (`job`). A forward runs in its account's scope; after it, the sweep
//! moves every buffer behind the slot's arrays to its keep account (the adopt move), but never one an entry account
//! holds: a cache's buffers stay its until it closes. A closed account's survivors move to its heir (the slot an entry
//! is loaned to, or the model a job ran for), unscoped when it has none.
//!
//! Off unless the recorder is on (`mlx/accounts.zig`): every entry point returns at one branch. The inference thread
//! is its only caller, except `closeSlot` of a slot that never prefilled (it holds no account).

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const log = @import("../../../sdk/util/log.zig");
const mlx_accounts = @import("../../../mlx/accounts.zig");
const accounts = @import("accounts.zig");
const recorder_mlx = @import("recorder_mlx.zig");
const plugin_driver = @import("../plugin/driver.zig");
const Slot = @import("../slot.zig").Slot;
const KVCache = @import("../kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const SSMCheckpoint = @import("../ssm/checkpoint.zig").SSMCheckpoint;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const testing = std.testing;

pub const Handle = accounts.Handle;

/// The right to write an account. Only `right` makes one, and only the ledger holds it.
pub const Right = struct { key: *const Key };
const Key = struct { k: u8 };
const key: Key = .{ .k = 0 };

fn right() Right {
    return .{ .key = &key };
}

/// A test that writes the table or a fake recorder directly.
pub const test_right: Right = if (builtin.is_test) .{ .key = &key } else @compileError("an account write outside a test is the ledger's alone");

pub const Ledger = struct {
    rec: accounts.Recorder,
    /// Made at the first open.
    table: ?accounts.Table = null,
    /// A test ledger over the fake recorder records with the lever off too.
    always: bool = false,

    pub fn on(l: *const Ledger) bool {
        return l.always or mlx_accounts.on();
    }

    fn index(l: *const Ledger, h: Handle) ?u32 {
        if (l.table) |*t| return t.resolve(h);
        return null;
    }

    /// A new account of `kind`; none while off or when every slot is open.
    pub fn open(l: *Ledger, kind: accounts.Kind) Handle {
        if (!l.on()) return .none;
        if (l.table == null) l.table = accounts.Table.init();
        return l.table.?.open(right(), kind) orelse .none;
    }

    /// Closes `h`: what it still holds moves to `heir`, else to the slot it is loaned to, else to unscoped. Returns
    /// the moved bytes.
    pub fn close(l: *Ledger, h: Handle, heir: Handle) u64 {
        if (!l.on()) return 0;
        const i = l.index(h) orelse return 0;
        const t = &l.table.?;
        const to = l.index(heir) orelse (if (t.slots[i].loans > 0) l.index(t.slots[i].borrower) else null) orelse accounts.unscoped;
        const moved = l.rec.close(right(), i, to);
        _ = l.table.?.close(right(), h);
        return moved;
    }

    /// The calling thread allocates in `h` until the scope leaves; nothing changes for a closed or absent account.
    pub fn scope(l: *Ledger, h: Handle) Scope {
        if (!l.on()) return .{};
        const i = l.index(h) orelse return .{};
        return .{ .l = l, .prev = l.rec.scopeSet(right(), i) };
    }

    /// The scope of a base account (`accounts.process`), which no handle names.
    pub fn scopeBase(l: *Ledger, id: u32) Scope {
        if (!l.on()) return .{};
        return .{ .l = l, .prev = l.rec.scopeSet(right(), id) };
    }

    /// Moves the buffers behind `arrays` to `to` at the named event `m`. Returns their bytes.
    pub fn move(l: *Ledger, m: accounts.Move, arrays: []const accounts.Recorder.Array, to: Handle) u64 {
        _ = m;
        if (!l.on() or arrays.len == 0) return 0;
        const i = l.index(to) orelse return 0;
        return l.rec.moveArrays(right(), arrays, i);
    }

    /// The open entry account (a cache's) that holds `a`'s buffer, if any.
    fn cacheOwner(l: *const Ledger, a: ops.Array) ?u32 {
        const o = l.rec.owner(recorder_mlx.arr(a)) orelse return null;
        if (l.table) |*t| if (t.isOpen(o) and t.kindOf(o) == .entry) return o;
        return null;
    }

    /// The bytes `h` holds.
    pub fn held(l: *const Ledger, h: Handle) u64 {
        if (!l.on()) return 0;
        const i = l.index(h) orelse return 0;
        return l.rec.stat(i).held();
    }

    /// A synchronize point for a forward's account: it must hold nothing once the slots it served were swept. A
    /// leftover moves to unscoped, where it still counts, and is logged. Returns it.
    pub fn syncPoint(l: *Ledger, h: Handle, what: []const u8) u64 {
        if (!l.on()) return 0;
        const i = l.index(h) orelse return 0;
        const left = l.rec.stat(i).held();
        if (left == 0) return 0;
        _ = l.rec.close(right(), i, accounts.unscoped);
        log.warn("[accounts] {s}: {d} KB ({d} B) left in a {s} account, moved to unscoped\n", .{ what, left >> 10, left, @tagName(l.table.?.kindOf(i)) });
        return left;
    }
};

pub const Scope = struct {
    l: ?*Ledger = null,
    prev: u32 = 0,
    /// A forward's scope also marks its model for `Host.model_scope`; the mark before it, restored at leave.
    marked: bool = false,
    mark_prev: u64 = 0,

    pub fn leave(s: Scope) void {
        const l = s.l orelse return;
        _ = l.rec.scopeSet(right(), s.prev);
        if (s.marked) model_mark.get().* = s.mark_prev;
    }

    fn marking(s: Scope, model: u64) Scope {
        if (s.l == null) return s;
        var m = s;
        m.marked = true;
        m.mark_prev = model_mark.get().*;
        model_mark.get().* = model;
        return m;
    }
};

/// The model account of the forward the calling thread runs (handle bits; 0 = none), for `Host.model_scope`.
pub const model_mark = @import("../../../sdk/util/shared.zig").SharedThreadLocal(u64, "admission_model_mark", 0);

const no_prev: u32 = std.math.maxInt(u32);

/// `Host.model_scope`: `enter` puts the calling thread in the account of the model whose forward runs (`model_mark`)
/// and writes the account it left to `prev`; `enter` false with that `prev` goes back. Nothing marked, nothing changes.
fn modelScopeIn(l: *Ledger, mark: Handle, enter: bool, prev: *u32) void {
    if (enter) {
        prev.* = no_prev;
        if (!l.on()) return;
        const i = l.index(mark) orelse return;
        prev.* = l.rec.scopeSet(right(), i);
    } else if (prev.* != no_prev and l.on()) {
        _ = l.rec.scopeSet(right(), prev.*);
    }
}

fn modelScopeC(enter: bool, prev: *u32) callconv(.c) void {
    modelScopeIn(live(), @bitCast(model_mark.get().*), enter, prev);
}

/// The server's ledger, over MLX's recorder.
pub const ledger_shared = @import("../../../sdk/util/shared.zig").Shared(Ledger, "admission_ledger", .{ .rec = recorder_mlx.recorder() });

pub fn live() *Ledger {
    return ledger_shared.get();
}

/// The inference thread allocates in the process account outside every other scope. Its start calls it once.
pub fn enterProcess() void {
    const l = live();
    if (!l.on()) return;
    _ = l.scopeBase(accounts.process);
    @import("../../../host/host_table.zig").model_scope.get().f = modelScopeC;
}

// ── slots ──

pub const SlotAccounts = struct {
    keep: Handle = .none,
    work: Handle = .none,
    /// The entry accounts whose buffers the slot shares (a RAM restore by share): its sweep leaves them there.
    loans: [4]Handle = @splat(.none),
};

/// A slot's keep and work accounts, opened at its first prefill; a held slot that prefills again keeps them.
pub fn openSlot(slot: *Slot) void {
    const l = live();
    if (!l.on() or !slot.ledger.keep.isNone()) return;
    slot.ledger = .{ .keep = l.open(.keep), .work = l.open(.work) };
}

/// The prompt's restore and forwards allocate in the slot's work account.
pub fn workScope(slot: *const Slot) Scope {
    const l = live();
    if (!l.on()) return .{};
    return l.scope(slot.ledger.work).marking(slot.model.ledger_accounts[0]);
}

/// The end of a prompt, every exit: its slot's arrays are evaluated in the work scope, so a state its last forward
/// left lazy frees the graph inputs it holds there; then the scope leaves, the sweep moves the arrays to the keep
/// account, and the work account must hold nothing (a synchronize point). Nothing evaluates after a latched MLX error.
pub fn endPrompt(slot: *Slot, s: Scope) void {
    const l = live();
    if (!l.on()) return;
    const evaluated = !mlx.errorPending() and evalSlot(l, slot);
    s.leave();
    sweepInto(l, slot, slot.ledger.keep, .adopt);
    if (evaluated) _ = l.syncPoint(slot.ledger.work, "prompt end");
    // A restore or a module commit during the prompt changed what the cache holds.
    if (slot.prefix_cache) |hc| hc.ledgerSync();
}

/// After a forward of `slot`: every buffer behind its arrays moves to its keep account.
pub fn sweep(slot: *Slot) void {
    const l = live();
    if (!l.on()) return;
    sweepInto(l, slot, slot.ledger.keep, .adopt);
}

/// After a decode tick: `sweep` of every slot still running (a finished slot's arrays may be freed already).
pub fn sweepAll(slots: []const *Slot) void {
    const l = live();
    if (!l.on()) return;
    for (slots) |s| if (!s.finished) sweepInto(l, s, s.ledger.keep, .adopt);
}

/// A slot's end, after its arrays are freed: its accounts close. What the hot cache still holds of its buffers moves
/// to unscoped, where it still counts.
pub fn closeSlot(acc: SlotAccounts, model: u64) void {
    closeSlotIn(live(), acc, handleOf(model));
}

/// What survives the slot's keep account (a plugin's state parked for a later request to continue) is its model's.
fn closeSlotIn(l: *Ledger, acc: SlotAccounts, model: Handle) void {
    if (!l.on() or acc.keep.isNone()) return;
    for (acc.loans) |h| unloan(l, h);
    _ = l.close(acc.work, .none);
    _ = l.close(acc.keep, model);
}

/// Each kind's bytes, after a request's cleanup, with the accounts on: what a census of the accounts reads.
pub fn census(what: []const u8) void {
    const l = live();
    if (!l.on()) return;
    const t = if (l.table) |*tt| tt else return;
    var by_kind: [@typeInfo(accounts.Kind).@"enum".field_names.len]u64 = @splat(0);
    var total: u64 = 0;
    for (0..t.high) |i| {
        const idx: u32 = @intCast(i);
        if (!t.isOpen(idx)) continue;
        const b = l.rec.stat(idx).held();
        by_kind[@backingInt(t.kindOf(idx))] += b;
        total += b;
    }
    var buf: [512]u8 = undefined;
    var n: usize = 0;
    inline for (@typeInfo(accounts.Kind).@"enum".field_names, 0..) |name, k| {
        const part = std.fmt.bufPrint(buf[n..], " {s} {d}", .{ name, by_kind[k] }) catch "";
        n += part.len;
    }
    log.info("[accounts] census ({s}): accounts {d} B, unscoped {d} B;{s}\n", .{ what, total, by_kind[@backingInt(accounts.Kind.unscoped)], buf[0..n] });
}

// ── hot-cache entries, the encoder cache and jobs ──

pub fn on() bool {
    return live().on();
}

/// The slot shares entry account `h`'s buffers (a RAM restore by share): its sweep leaves them in the entry, and the
/// slot is the entry's heir if the entry closes first. The loan ends once the slot holds none of them, or at its end.
pub fn loan(slot: *Slot, h: Handle) void {
    loanIn(live(), &slot.ledger.loans, slot.ledger.keep, h);
}

fn loanIn(l: *Ledger, loans: *[4]Handle, keep: Handle, h: Handle) void {
    if (!l.on()) return;
    const i = l.index(h) orelse return;
    for (loans) |o| if (o.index == h.index and o.gen == h.gen) return;
    for (loans) |*o| if (o.isNone()) {
        o.* = h;
        const s = &l.table.?.slots[i];
        s.loans += 1;
        s.borrower = keep;
        return;
    };
}

/// After a slot's sweep (`w`): a loan ends once the slot holds none of its entry's buffers and no shared row.
fn endLoans(l: *Ledger, w: *const Walk, loans: *[4]Handle) void {
    if (w.saw_shared) return;
    for (loans, 0..) |*h, k| if (!h.isNone() and !w.still[k]) {
        unloan(l, h.*);
        h.* = .none;
    };
}

fn unloan(l: *Ledger, h: Handle) void {
    const i = l.index(h) orelse return;
    const s = &l.table.?.slots[i];
    s.loans -|= 1;
}

/// A cache holder's account (`h`, opened here when it has none) takes the buffers behind `arrays` that no other cache
/// holder has: a commit's hand-over from the slot, or what a closed holder left. True when `h` opened now.
pub fn adoptForCache(h: *Handle, arrays: []const ops.Array) bool {
    return adoptIn(live(), h, arrays);
}

fn adoptIn(l: *Ledger, h: *Handle, arrays: []const ops.Array) bool {
    if (!l.on()) return false;
    var opened = false;
    if (l.index(h.*) == null) {
        h.* = l.open(.entry);
        if (h.isNone()) return false;
        opened = true;
    }
    var w: Walk = .{ .l = l, .to = h.*, .ev = .hand_over, .keep_other_caches = true };
    for (arrays) |a| w.add(a);
    w.flush();
    return opened;
}

/// Moves the buffers behind `arrays` to `to` whatever holds them: a checked-out entry's KV to the slot that took it.
pub fn checkOut(arrays: []const ops.Array, to: Handle) void {
    checkOutIn(live(), arrays, to);
}

fn checkOutIn(l: *Ledger, arrays: []const ops.Array, to: Handle) void {
    if (!l.on()) return;
    var w: Walk = .{ .l = l, .to = to, .ev = .check_out };
    for (arrays) |a| w.add(a);
    w.flush();
}

/// A vision job's rows enter the encoder cache, whose entry account `h` opens at its first store.
pub fn store(h: *Handle, a: ops.Array) void {
    storeIn(live(), h, a);
}

fn storeIn(l: *Ledger, h: *Handle, a: ops.Array) void {
    if (!l.on()) return;
    if (l.index(h.*) == null) h.* = l.open(.entry);
    _ = l.move(.store, &.{recorder_mlx.arr(a)}, h.*);
}

/// A cache holder's end, after its buffers are freed: what another still holds moves to its heir.
pub fn closeCacheAccount(h: Handle) void {
    const l = live();
    if (!l.on()) return;
    _ = l.close(h, .none);
}

pub fn heldBy(h: Handle) u64 {
    return live().held(h);
}

/// A media, vision or embedding job's account: it allocates there until `end`, and what outlives it (weights a media
/// model loads at its first job, rows handed to a request) moves to the model's account.
pub const Job = struct {
    l: ?*Ledger = null,
    scope: Scope = .{},
    h: Handle = .none,
    heir: Handle = .none,

    pub fn end(j: Job) void {
        const l = j.l orelse return;
        j.scope.leave();
        _ = l.close(j.h, j.heir);
    }
};

pub fn beginJob(m: *const LoadedModel) Job {
    return beginJobIn(live(), handleOf(m.ledger_accounts[0]));
}

fn beginJobIn(l: *Ledger, model: Handle) Job {
    if (!l.on()) return .{};
    const h = l.open(.job);
    return .{ .l = l, .scope = l.scope(h), .h = h, .heir = model };
}

// ── models ──

fn handleOf(bits: u64) Handle {
    return @bitCast(bits);
}

/// A model's load allocates in its model account, opened at its first load (`LoadedModel.ledger_accounts`: the model
/// and step handles).
pub fn loadScope(m: *LoadedModel) Scope {
    const l = live();
    if (!l.on()) return .{};
    if (l.index(handleOf(m.ledger_accounts[0])) == null) {
        m.ledger_accounts = .{ @bitCast(l.open(.model)), @bitCast(l.open(.step)) };
    }
    return l.scope(handleOf(m.ledger_accounts[0])).marking(m.ledger_accounts[0]);
}

/// A model's decode, verify, drafter and MTP steps allocate in its step account.
pub fn stepScope(m: *const LoadedModel) Scope {
    const l = live();
    if (!l.on()) return .{};
    return l.scope(handleOf(m.ledger_accounts[1])).marking(m.ledger_accounts[0]);
}

/// `stepScope` of a group's model (one model a group); nothing for no slots.
pub fn stepScopeOf(slots: []const *Slot) Scope {
    const l = live();
    if (!l.on() or slots.len == 0) return .{};
    return l.scope(handleOf(slots[0].model.ledger_accounts[1])).marking(slots[0].model.ledger_accounts[0]);
}

pub const ModelAccounts = struct { model: Handle = .none, step: Handle = .none, group: Handle = .none };

/// A model's accounts, read before its unload frees what names them.
pub fn modelAccounts(m: *const LoadedModel) ModelAccounts {
    if (!live().on()) return .{};
    const group: Handle = if (m.transformer) |xfm| handleOf(xfm.ssm_group.account) else .none;
    return .{ .model = handleOf(m.ledger_accounts[0]), .step = handleOf(m.ledger_accounts[1]), .group = group };
}

/// A model's unload, after its arrays are freed: its accounts close.
pub fn closeModel(m: *LoadedModel, acc: ModelAccounts) void {
    const l = live();
    if (!l.on()) return;
    _ = l.close(acc.group, .none);
    _ = l.close(acc.step, .none);
    _ = l.close(acc.model, .none);
    m.ledger_accounts = @splat(0);
}

/// After a batched step of one model's `slots`: the merged state of its decode group moves to the model's group account (the
/// merge move). A member that leaves gets its row back as an array of its own, which its next sweep adopts.
pub fn adoptGroup(slots: []const *Slot) void {
    const l = live();
    if (!l.on() or slots.len == 0) return;
    const xfm = slots[0].model.transformer orelse return;
    const g = &xfm.ssm_group;
    if (!g.live) return;
    var h = handleOf(g.account);
    if (l.index(h) == null) {
        h = l.open(.group);
        g.account = @bitCast(h);
    }
    var w: Walk = .{ .l = l, .to = h, .ev = .merge };
    addState(&w, g.layers);
    w.flush();
}

// ── the sweep ──

/// The arrays a walk collects, moved in batches (or evaluated, for `evalSlot`).
const Walk = struct {
    l: *Ledger,
    to: Handle,
    ev: accounts.Move,
    buf: [256]ops.Array = undefined,
    n: usize = 0,
    /// Evaluate the arrays instead of moving them; `failed` after an MLX failure.
    eval: bool = false,
    failed: bool = false,
    /// A slot's sweep or a cache's adoption: a buffer another cache holder's account has stays there.
    keep_other_caches: bool = false,
    /// A slot's sweep: its loans, whether a buffer of each is still among its arrays, and whether a shared row was.
    loans: []const Handle = &.{},
    still: [4]bool = @splat(false),
    saw_shared: bool = false,

    fn add(w: *Walk, a: ops.Array) void {
        if (a.ctx == null) return;
        if (w.keep_other_caches and !w.eval) if (w.l.cacheOwner(a)) |o| {
            if (o != w.to.index) {
                for (w.loans, 0..) |h, k| if (h.index == o and h.gen == w.l.table.?.slots[o].gen) {
                    w.still[k] = true;
                };
                return;
            }
        };
        if (w.n == w.buf.len) w.flush();
        w.buf[w.n] = a;
        w.n += 1;
    }

    fn flush(w: *Walk) void {
        if (w.n == 0) return;
        if (w.eval) {
            ops.evalMany(w.buf[0..w.n]) catch {
                w.failed = true;
            };
        } else {
            // An `mlx_array` is the recorder's opaque array (`recorder_mlx.zig` asserts the layout).
            const arrays: [*]const accounts.Recorder.Array = @ptrCast(&w.buf);
            _ = w.l.move(w.ev, arrays[0..w.n], w.to);
        }
        w.n = 0;
    }
};

fn sweepInto(l: *Ledger, slot: *Slot, to: Handle, ev: accounts.Move) void {
    var w: Walk = .{ .l = l, .to = to, .ev = ev, .keep_other_caches = true, .loans = &slot.ledger.loans };
    collect(&w, slot);
    w.flush();
    endLoans(l, &w, &slot.ledger.loans);
}

/// Evaluates every array the sweep of `slot` reaches, in the calling thread's scope. False on an MLX failure.
fn evalSlot(l: *Ledger, slot: *Slot) bool {
    var w: Walk = .{ .l = l, .to = .none, .ev = .adopt, .eval = true };
    collect(&w, slot);
    w.flush();
    return !w.failed;
}

/// A KV cache's rows; a RAM restore's shared rows stay the hot entry's until the first write copies them.
fn addKv(w: *Walk, cache: *const KVCache, shared_too: bool) void {
    for (cache.entries) |*e| {
        if (!e.initialized) continue;
        if (e.shared_view and !shared_too) {
            w.saw_shared = true;
            continue;
        }
        inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |a| w.add(a);
    }
}

fn addState(w: *Walk, ents: []const SSMCacheEntry) void {
    for (ents) |*e| inline for (.{ e.conv_state, e.ssm_state, e.spec_state_seq, e.spec_conv_input, e.spec_state_in, e.aux_state, e.spec_ple_input, e.qsa_pooled, e.qsa_key_buf, e.qsa_pooled_buf, e.qsa_score_bank, e.qsa_score_buf }) |a| w.add(a);
}

fn addCheckpoints(w: *Walk, cps: []const SSMCheckpoint) void {
    for (cps) |*cp| for (cp.layers) |*s| inline for (.{ s.conv_state, s.ssm_state, s.aux_state, s.qsa_pooled }) |a| w.add(a);
}

/// What the sweep walks: the slot's KV and recurrent state, and its Generator's checkpoints, MTP head history, DFlash
/// context, the ring rows kept for its commit and its pending logits and token.
fn collect(w: *Walk, slot: *Slot) void {
    addKv(w, &slot.cache, false);
    if (slot.vision_embeddings) |v| w.add(v);
    if (slot.ssm_entries) |ents| addState(w, ents);
    if (slot.legacy_gen) |*g| {
        addCheckpoints(w, g.ssm_checkpoints.items);
        if (g.mtp_cache) |*mc| switch (mc.*) {
            .qwen => |*c| addKv(w, c, true),
            .plugin => |*r| {
                addKv(w, &r.kv, true);
                addState(w, r.ssm);
            },
            // A head whose history is its trunk's keeps none here.
            else => {},
        };
        if (g.dflash_ctx) |*dc| {
            addKv(w, &dc.cache, true);
            w.add(dc.anchor);
        }
        if (g.ring_tail) |*t| for (t.entries) |*e| {
            if (e.initialized) inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |a| w.add(a);
        };
        if (g.has_pending_logits) w.add(g.pending_logits);
        if (g.has_pending_token) w.add(g.pending_token);
    }
    // The plugin's own per-slot arrays, as it lists them (`CacheHooks.slot_arrays`); a plugin without the hook lists
    // none, and they stay where they were allocated.
    const xfm = slot.model.transformer orelse return;
    const id = if (slot.ctx.plugin_slot != 0) slot.ctx.plugin_slot else if (slot.legacy_gen) |*g| g.ctx.plugin_slot else 0;
    if (id == 0) return;
    var arrays: [64]ops.Array = undefined;
    var at: u32 = 0;
    while (true) {
        const n = plugin_driver.auxSlotArrays(xfm, id, at, &arrays);
        for (arrays[0..n]) |a| w.add(a);
        if (n < arrays.len) break;
        at += n;
    }
}

// ── tests ──

fn fakeLedger(f: *accounts.Fake) Ledger {
    return .{ .rec = f.recorder(), .always = true };
}

test "ledger: an account scopes its thread's allocations, and closing it moves its survivors to the heir" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const keep = l.open(.keep);
    const work = l.open(.work);
    try testing.expect(!keep.isNone() and !work.isNone());
    const s = l.scope(work);
    const a = try f.alloc(100_000);
    const b = try f.alloc(5_000);
    s.leave();
    try testing.expectEqual(accounts.unscoped, f.scope);
    try testing.expectEqual(@as(?u32, work.index), f.ownerOf(a));
    _ = l.move(.adopt, &.{accounts.fakeArray(a)}, keep);
    try testing.expectEqual(@as(?u32, keep.index), f.ownerOf(a));
    try testing.expectEqual(f.sized(5_000), l.held(work));
    // The work account closes with the keep account as heir: its survivor moves there, and the handle stops resolving.
    _ = l.close(work, keep);
    try testing.expectEqual(@as(?u32, keep.index), f.ownerOf(b));
    try testing.expectEqual(@as(u64, 0), l.held(work));
    try testing.expectEqual(f.activeBytes(), l.held(keep));
    // A scope of a closed account changes nothing.
    const gone = l.scope(work);
    defer gone.leave();
    try testing.expectEqual(accounts.unscoped, f.scope);
}

test "ledger: a synchronize point moves a forward account's leftover to unscoped, where it still counts" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const work = l.open(.work);
    const s = l.scope(work);
    const a = try f.alloc(3 * 16384);
    s.leave();
    try testing.expectEqual(@as(u64, 3 * 16384), l.syncPoint(work, "test"));
    try testing.expectEqual(@as(?u32, accounts.unscoped), f.ownerOf(a));
    try testing.expectEqual(@as(u64, 0), l.held(work));
    try testing.expectEqual(@as(u64, 0), l.syncPoint(work, "test"));
}

fn fa(id: usize) ops.Array {
    return .{ .ctx = accounts.fakeArray(id) };
}

test "ledger: a cache holder's adoption takes a slot's buffer and leaves one another holder has" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const keep = l.open(.keep);
    var other = l.open(.entry);
    const ks = l.scope(keep);
    const x = try f.alloc(20_000);
    ks.leave();
    const os = l.scope(other);
    const y = try f.alloc(30_000);
    os.leave();
    var entry: Handle = .none;
    try testing.expect(adoptIn(&l, &entry, &.{ fa(x), fa(y) }));
    try testing.expectEqual(@as(?u32, entry.index), f.ownerOf(x));
    try testing.expectEqual(@as(?u32, other.index), f.ownerOf(y));
    // A second adoption opens nothing new.
    try testing.expect(!adoptIn(&l, &entry, &.{fa(x)}));
    _ = adoptIn(&l, &other, &.{fa(x)});
    try testing.expectEqual(@as(?u32, entry.index), f.ownerOf(x));
}

test "ledger: the check-out move takes an entry's buffer to the slot that checked it out" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const keep = l.open(.keep);
    var entry: Handle = .none;
    const x = try f.alloc(20_000);
    _ = adoptIn(&l, &entry, &.{fa(x)});
    try testing.expectEqual(@as(?u32, entry.index), f.ownerOf(x));
    checkOutIn(&l, &.{fa(x)}, keep);
    try testing.expectEqual(@as(?u32, keep.index), f.ownerOf(x));
}

test "ledger: a slot's sweep leaves a loaned entry's buffer to it, keeping the loan while it shares one, and ends it after" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const keep = l.open(.keep);
    var entry: Handle = .none;
    const shared = try f.alloc(20_000);
    _ = adoptIn(&l, &entry, &.{fa(shared)});
    var loans: [4]Handle = @splat(.none);
    loanIn(&l, &loans, keep, entry);
    try testing.expectEqual(@as(u16, 1), l.table.?.slots[entry.index].loans);
    const own = try f.alloc(10_000);
    {
        var w: Walk = .{ .l = &l, .to = keep, .ev = .adopt, .keep_other_caches = true, .loans = &loans };
        w.add(fa(shared));
        w.add(fa(own));
        w.flush();
        endLoans(&l, &w, &loans);
    }
    try testing.expectEqual(@as(?u32, entry.index), f.ownerOf(shared));
    try testing.expectEqual(@as(?u32, keep.index), f.ownerOf(own));
    try testing.expect(!loans[0].isNone());
    // The slot's first write copied the shared rows: it holds none of the entry's buffers, and the loan ends.
    {
        var w: Walk = .{ .l = &l, .to = keep, .ev = .adopt, .keep_other_caches = true, .loans = &loans };
        w.add(fa(own));
        w.flush();
        endLoans(&l, &w, &loans);
    }
    try testing.expect(loans[0].isNone());
    try testing.expectEqual(@as(u16, 0), l.table.?.slots[entry.index].loans);
}

test "ledger: an entry that closes while loaned leaves what survives it to the borrowing slot" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const keep = l.open(.keep);
    var entry: Handle = .none;
    const x = try f.alloc(20_000);
    _ = adoptIn(&l, &entry, &.{fa(x)});
    var loans: [4]Handle = @splat(.none);
    loanIn(&l, &loans, keep, entry);
    _ = l.close(entry, .none);
    try testing.expectEqual(@as(?u32, keep.index), f.ownerOf(x));
    // Without a loan the survivor goes to unscoped, where it still counts.
    var e2: Handle = .none;
    const y = try f.alloc(20_000);
    _ = adoptIn(&l, &e2, &.{fa(y)});
    _ = l.close(e2, .none);
    try testing.expectEqual(@as(?u32, accounts.unscoped), f.ownerOf(y));
}

test "ledger: a job allocates in its own account, and what outlives it closes into its model's" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const model = l.open(.model);
    const job = beginJobIn(&l, model);
    try testing.expectEqual(job.h.index, f.scope);
    const kept = try f.alloc(40_000);
    const temp = try f.alloc(10_000);
    try f.free(temp);
    job.end();
    try testing.expectEqual(accounts.unscoped, f.scope);
    try testing.expectEqual(@as(?u32, model.index), f.ownerOf(kept));
    try testing.expectEqual(@as(u64, 0), l.held(job.h));
}

test "ledger: the store move puts a job's rows in the encoder cache's account, opened at its first store" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const job = l.open(.job);
    const js = l.scope(job);
    const rows = try f.alloc(50_000);
    js.leave();
    var cache: Handle = .none;
    storeIn(&l, &cache, fa(rows));
    try testing.expect(!cache.isNone());
    try testing.expectEqual(accounts.Kind.entry, l.table.?.kindOf(cache.index));
    try testing.expectEqual(@as(?u32, cache.index), f.ownerOf(rows));
}

test "ledger: a slot's close leaves what survives its keep account (a plugin's parked state) to its model" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const model = l.open(.model);
    const acc: SlotAccounts = .{ .keep = l.open(.keep), .work = l.open(.work) };
    const ks = l.scope(acc.keep);
    const parked = try f.alloc(30_000);
    ks.leave();
    closeSlotIn(&l, acc, model);
    try testing.expectEqual(@as(?u32, model.index), f.ownerOf(parked));
    try testing.expect(l.index(acc.keep) == null and l.index(acc.work) == null);
}

test "ledger: Host.model_scope puts a model-level build in the marked model's account, and goes back" {
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l = fakeLedger(&f);
    const model = l.open(.model);
    const work = l.open(.work);
    const ws = l.scope(work);
    var prev: u32 = 0;
    modelScopeIn(&l, model, true, &prev);
    const built = try f.alloc(20_000);
    modelScopeIn(&l, model, false, &prev);
    const step = try f.alloc(10_000);
    ws.leave();
    try testing.expectEqual(@as(?u32, model.index), f.ownerOf(built));
    try testing.expectEqual(@as(?u32, work.index), f.ownerOf(step));
    // Nothing marked: nothing changes, and the leave restores nothing.
    modelScopeIn(&l, .none, true, &prev);
    try testing.expectEqual(no_prev, prev);
    try testing.expectEqual(accounts.unscoped, f.scope);
    modelScopeIn(&l, .none, false, &prev);
    try testing.expectEqual(accounts.unscoped, f.scope);
}

test "ledger: with the accounts lever off, the server's ledger opens, scopes and moves nothing" {
    if (mlx_accounts.on()) return error.SkipZigTest;
    var f = accounts.Fake.init(testing.allocator);
    defer f.deinit();
    var l: Ledger = .{ .rec = f.recorder() };
    const h = l.open(.keep);
    try testing.expect(h.isNone());
    try testing.expect(l.table == null);
    const s = l.scope(.{ .index = 2, .gen = 1 });
    defer s.leave();
    try testing.expectEqual(accounts.unscoped, f.scope);
    try testing.expect(s.l == null);
    try testing.expectEqual(@as(u64, 0), l.move(.adopt, &.{accounts.fakeArray(1)}, .{ .index = 2, .gen = 1 }));
    var cache: Handle = .none;
    try testing.expect(!adoptIn(&l, &cache, &.{fa(1)}));
    storeIn(&l, &cache, fa(1));
    try testing.expect(cache.isNone());
    const job = beginJobIn(&l, .none);
    try testing.expect(job.l == null);
    var prev: u32 = 0;
    modelScopeIn(&l, .{ .index = 2, .gen = 1 }, true, &prev);
    try testing.expectEqual(no_prev, prev);
    try testing.expectEqual(accounts.unscoped, f.scope);
    std.debug.print("ledger: lever off: nothing opened, scoped or moved\n", .{});
}

test "ledger: with the accounts lever on, a model scope and a work scope put MLX's buffers in their accounts, and the adopt move takes them to the keep account" {
    if (comptime !mlx_accounts.available) return error.SkipZigTest;
    if (!mlx_accounts.on()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const l = live();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const n = 5 << 14;

    const model = l.open(.model);
    const keep = l.open(.keep);
    const work = l.open(.work);
    defer {
        _ = l.close(work, .none);
        _ = l.close(keep, .none);
        _ = l.close(model, .none);
    }
    const ms = l.scope(model);
    const w0 = g.zeros(&.{n}, .uint8);
    const e0 = if (w0) |v| ops.eval(v) else |e| e;
    ms.leave();
    const weights = try w0;
    try e0;
    const ws = l.scope(work);
    const k0 = g.zeros(&.{n}, .uint8);
    const e1 = if (k0) |v| ops.eval(v) else |e| e;
    ws.leave();
    const kv = try k0;
    try e1;
    std.debug.print("ledger: lever on: model {d} B, work {d} B before the sweep\n", .{ l.held(model), l.held(work) });
    try testing.expectEqual(@as(?u32, model.index), recorder_mlx.ownerOf(weights));
    try testing.expectEqual(@as(?u32, work.index), recorder_mlx.ownerOf(kv));
    try testing.expect(l.held(model) >= mlx_accounts.sizedBytes(n));
    try testing.expect(l.move(.adopt, &.{recorder_mlx.arr(kv)}, keep) >= mlx_accounts.sizedBytes(n));
    try testing.expectEqual(@as(?u32, keep.index), recorder_mlx.ownerOf(kv));
    try testing.expectEqual(@as(?u32, model.index), recorder_mlx.ownerOf(weights));
}

fn testEntry(keys: ops.Array, shared: bool) @import("../../../sdk/kv/cache.zig").KVCacheEntry {
    return .{
        .keys = keys,
        .values = .{},
        .keys_scales = .{},
        .keys_biases = .{},
        .values_scales = .{},
        .values_biases = .{},
        .key_view = .{},
        .value_view = .{},
        .key_scales_view = .{},
        .key_biases_view = .{},
        .value_scales_view = .{},
        .value_biases_view = .{},
        .offset = 1,
        .initialized = true,
        .shared_view = shared,
    };
}

test "ledger: with the accounts lever on, the sweep moves a KV cache's rows to the keep account and leaves a RAM share's to its entry" {
    if (comptime !mlx_accounts.available) return error.SkipZigTest;
    if (!mlx_accounts.on()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const l = live();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const keep = l.open(.keep);
    const work = l.open(.work);
    defer {
        _ = l.close(work, .none);
        _ = l.close(keep, .none);
    }
    const ws = l.scope(work);
    const r0 = g.zeros(&.{4 << 14}, .uint8);
    const r1 = g.zeros(&.{2 << 14}, .uint8);
    const ev = if (r0) |a| (if (r1) |b| ops.evalMany(&.{ a, b }) else |e| e) else |e| e;
    ws.leave();
    const own = try r0;
    const shared = try r1;
    try ev;
    var entries = [_]@import("../../../sdk/kv/cache.zig").KVCacheEntry{ testEntry(own, false), testEntry(shared, true) };
    var cache: KVCache = undefined;
    cache.entries = &entries;
    var w: Walk = .{ .l = l, .to = keep, .ev = .adopt };
    addKv(&w, &cache, false);
    w.flush();
    try testing.expectEqual(@as(?u32, keep.index), recorder_mlx.ownerOf(own));
    try testing.expectEqual(@as(?u32, work.index), recorder_mlx.ownerOf(shared));
}
