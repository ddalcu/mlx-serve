//! A served model's MTP head (`SpecHooks.head`) as the generator drives it (`MtpHeadRef.plugin`): the plugin runs
//! the head's layer over its own KV cache and hands back the last row's normed output; the engine keeps the readout
//! the sidecar head keeps (the draft-only low-bit head, the coarse rerank head, the full trunk-head readout), built
//! from the trunk head the shell borrowed through `trunk_weight`, so drafts select exactly as on the legacy path.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const log = @import("../../../sdk/util/log.zig");
const mtp_mod = @import("../../../sdk/spec/mtp/mtp.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const FsPackDir = @import("../../../host/registry/pack_dir.zig").FsPackDir;
const Transformer = @import("../transformer.zig").Transformer;
const KVCache = @import("../kv/cache.zig").KVCache;
const PluginRef = @import("../spec/mtp_head_ref.zig").MtpCacheRef.PluginRef;
const Bound = @import("driver.zig").Bound;
const tensorPeer = @import("driver.zig").boundPeer;
const distributed = @import("../cluster/distributed.zig");
const preflight = @import("../runtime/preflight.zig");
const tensor_head = @import("../cluster/tensor_head.zig");

const MtpModel = mtp_mod.MtpModel;
const Array = mlx.mlx_array;

/// A head step's 1-D position, or its M-RoPE angles `[2, 1, 1, rows, rope_dims]` (owned).
const Place = struct {
    pos: u32,
    angles: Array = .{ .ctx = null },

    fn deinit(p: Place) void {
        if (p.angles.ctx != null) _ = mlx.mlx_array_free(p.angles);
    }
};

pub const Head = struct {
    s: mlx.mlx_stream,
    bound: *Bound,
    hooks: *const abi.HeadHooks,
    /// The cost surface the plugin declares (`SpecFacts.cost_profile`); generic when it names none.
    profile: mtp_mod.MtpCostProfile = .generic,
    /// The head's half of the measured fingerprint (`HeadHooks.cost_fingerprint`), read when no profile is declared.
    fingerprint: ?mtp_mod.HeadFingerprint = null,
    /// Heads, one per draft depth (`SpecFacts.mtp_heads`); 1 = one head chained on its own output.
    heads: u32 = 1,
    // The readout state `MtpModel` keeps, read by its readout functions.
    draft_head: ?mtp_mod.QLinear = null,
    draft_head_bits: u32 = 0,
    draft_head_group: u32 = 0,
    rerank_coarse: ?mtp_mod.RerankCoarse = null,
    rerank_logged: bool = false,
    ev_seed_accept: ?[mtp_mod.MAX_DEPTH]f32 = null,
    ev_seed_m_lo: u32 = 1,

    pub fn deinit(self: *Head) void {
        if (self.rerank_coarse) |*rc| rc.deinit();
        if (self.draft_head) |*dh| dh.deinit();
    }

    /// The declared profile, else the one the legacy sidecar arm selects for this head on `target`.
    pub fn m5NaxCostProfile(self: *const Head, target: *const Transformer) mtp_mod.MtpCostProfile {
        if (self.profile != .generic) return self.profile;
        const draft: ?*const mtp_mod.QLinear = if (self.draft_head) |*q| q else null;
        return mtp_mod.m5NaxProfileFor(self.fingerprint, target, draft, self.draft_head_bits, self.draft_head_group);
    }

    /// Draft steps for several requests as rows of one head forward (`HeadHooks.forward_lanes`, one head only).
    pub fn lanes(self: *const Head) bool {
        return self.heads <= 1 and self.hooks.forward_lanes != null and !self.onRanks();
    }

    /// Every rank of a tensor group runs this head's steps.
    pub fn onRanks(self: *const Head) bool {
        return tensorPeer(self.bound) != null;
    }

    pub fn canRerankDrafts(self: *const Head) bool {
        return self.rerank_coarse != null;
    }

    /// One head forward: `logits = .last_row` lets leading rows append K/V only (the engine projects the last
    /// row), `.none` with `want_hidden` runs every row, `.none` without it appends history only.
    /// `trunk`: the hidden rows are the trunk's for the history rows this step appends, else the head's last output.
    fn run(self: *Head, ref: *PluginRef, head: u32, id_arr: Array, hidden: Array, place: Place, logits: abi.Logits, want_hidden: bool, trunk: bool) !Array {
        const rows: c_int = mlx.getShape(id_arr)[0];
        const peer = tensorPeer(self.bound);
        if (peer) |p| try self.lockstep(p, ref, id_arr, place, logits, want_hidden, trunk);
        // From here on the workers are inside this step's sums.
        errdefer if (peer) |p| p.breakTensorLink();
        var ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_reshape(&ids, id_arr, &[_]c_int{ 1, rows }, 2, self.s));
        var slot: cache_ops.Slot = .{ .kv = &ref.kv, .ssm = ref.ssm };
        const handles = [_]abi.Handle{slot.handle()};
        const pos = [_]u32{place.pos};
        const f: abi.Forward = .{
            .mrope = .{ .ctx = place.angles.ctx },
            .mode = if (rows == 1) .decode else .prefill,
            .logits = logits,
            .want_hidden = want_hidden,
            .rows = @intCast(rows),
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .positions = .of(&pos),
            .caches = .of(&handles),
            .cache_ops = &cache_ops.ops,
            .hidden_in = .{ .ctx = hidden.ctx },
            .head = head,
        };
        var out: abi.ForwardOut = .{};
        const v = self.hooks.forward(self.bound.model, &f, &out);
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (!v.isOk()) {
            if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            log.err("[plugin] {s}: MTP head forward failed: {s}\n", .{ self.bound.table.name.slice(), v.why.slice() });
            return error.PluginForwardFailed;
        }
        if (peer != null) tensor_head.drain(ref, .{ .ctx = out.hidden.ctx }) catch |e| {
            if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            return e;
        };
        return .{ .ctx = out.hidden.ctx };
    }

    /// Sends every worker the head step `run` is about to take. A draft's id is read here, which waits for it.
    fn lockstep(self: *Head, p: *distributed.Peer, ref: *PluginRef, id_arr: Array, place: Place, logits: abi.Logits, want_hidden: bool, trunk: bool) !void {
        if (place.angles.ctx != null) return error.PluginForwardUnsupported;
        var ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_astype(&ids, id_arr, .int32, self.s));
        try mlx.check(mlx.mlx_array_eval(ids));
        const n = mlx.mlx_array_size(ids);
        const ptr = mlx.mlx_array_data_int32(ids) orelse return error.PluginForwardFailed;
        const kv_len = std.math.cast(u32, ref.kv.seqLen(0)) orelse return error.DistBadMessage;
        try tensor_head.broadcast(p, .{
            .kv_len = kv_len,
            .pos = place.pos,
            .logits = logits,
            .want_hidden = want_hidden,
            .trunk_at = if (trunk) std.math.cast(u32, ref.trunk_ahead + kv_len) orelse return error.DistBadMessage else null,
        }, @as([*]const u32, @ptrCast(ptr))[0..n]);
    }

    /// Where a step of `rows` at `rope_offset` ropes, decided per call as the legacy sidecar arm decides it: inside
    /// the prompt's M-RoPE table, the angle rows (owned); past it, the 1-D position carrying the delta.
    fn placeAt(self: *Head, target: *Transformer, rope_offset: c_int, rows: c_int, mrope_ctx: ?mtp_mod.MropeContext) !Place {
        const positions = mrope_ctx orelse return .{ .pos = @intCast(rope_offset) };
        const rel: usize = @intCast(rope_offset);
        const abs = positions.absolutePosition(rel);
        if (abs >= positions.total) return .{ .pos = @intCast(@as(i64, @intCast(abs)) + positions.delta) };
        const cs = try target.buildMropeCosSin(positions, rel, @intCast(rows));
        defer _ = mlx.mlx_array_free(cs.cos);
        defer _ = mlx.mlx_array_free(cs.sin);
        const halves = [_]Array{ cs.cos, cs.sin };
        const vec = mlx.mlx_vector_array_new_data(&halves, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var angles = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(angles);
        try mlx.check(mlx.mlx_stack_axis(&angles, vec, 0, self.s));
        return .{ .pos = @intCast(rope_offset), .angles = angles };
    }

    /// Committed rows (`opens`) open a round at head 0; each chained step runs the next head, the last one again
    /// past the end. With several heads every step reads the trunk's hidden, handed on unchanged, and the head's
    /// output is the vector the trunk head reads (`rerank_x` under `.mixed`).
    pub fn forward(self: *Head, target: *Transformer, ref: *PluginRef, id_arr: Array, hidden: Array, rope_offset: c_int, want: mtp_mod.StepWant, mrope_ctx: ?mtp_mod.MropeContext, opens: bool) !mtp_mod.StepOut {
        if (mrope_ctx != null and self.heads > 1) return error.PluginForwardUnsupported;
        const rows: c_int = mlx.getShape(id_arr)[0];
        if (mrope_ctx != null and want == .logits and rows > 1) {
            // The legacy arm's merged step: leading rows K/V only, then the last row, each roped on its own side.
            var g = ops.Graph.init(target.allocator, self.s);
            defer g.deinit();
            const hs = mlx.getShape(hidden);
            const ids_head = try g.slice(id_arr, &.{0}, &.{rows - 1});
            const hid_head = try g.slice(hidden, &.{ 0, 0, 0 }, &.{ 1, rows - 1, hs[2] });
            try self.appendRows(target, ref, ids_head, hid_head, rope_offset, mrope_ctx);
            const ids_last = try g.slice(id_arr, &.{rows - 1}, &.{rows});
            const hid_last = try g.slice(hidden, &.{ 0, rows - 1, 0 }, &.{ 1, rows, hs[2] });
            return self.forward(target, ref, ids_last, hid_last, rope_offset + rows - 1, want, mrope_ctx, opens);
        }
        const head = if (opens) 0 else @min(ref.next_head, self.heads - 1);
        // Several heads: a step that wants nothing appends history (no `want_hidden`), as MiMo's legacy arm does.
        const want_hidden = self.heads <= 1 or want != .none;
        if (want_hidden) ref.next_head = head + 1;
        const place = try self.placeAt(target, rope_offset, rows, mrope_ctx);
        defer place.deinit();
        const out = try self.run(ref, head, id_arr, hidden, place, if (want == .logits) .last_row else .none, want_hidden, opens);
        if (out.ctx == null and want_hidden) return error.PluginForwardFailed;
        if (self.heads <= 1) {
            if (want != .logits) return .{ .logits = .{ .ctx = null }, .hidden_next = out };
            errdefer _ = mlx.mlx_array_free(out);
            return .{ .logits = try mtp_mod.targetLmHead(self, target, out, self.s), .hidden_next = out };
        }
        var trunk = mlx.mlx_array_new();
        mlx.check(mlx.mlx_array_set(&trunk, hidden)) catch |e| {
            _ = mlx.mlx_array_free(out);
            _ = mlx.mlx_array_free(trunk);
            return e;
        };
        switch (want) {
            .none => {
                if (out.ctx != null) _ = mlx.mlx_array_free(out);
                return .{ .logits = .{ .ctx = null }, .hidden_next = trunk };
            },
            .mixed => return .{ .logits = .{ .ctx = null }, .hidden_next = trunk, .rerank_x = out },
            .logits => {
                defer _ = mlx.mlx_array_free(out);
                errdefer _ = mlx.mlx_array_free(trunk);
                return .{ .logits = try mtp_mod.targetLmHead(self, target, out, self.s), .hidden_next = trunk };
            },
        }
    }

    pub fn appendHistory(self: *Head, target: *Transformer, ref: *PluginRef, token_ids: []const u32, hidden: Array, rope_offset: c_int, mrope_ctx: ?mtp_mod.MropeContext, allocator: std.mem.Allocator) !void {
        if (token_ids.len == 0) return;
        if (mrope_ctx != null and self.heads > 1) return error.PluginForwardUnsupported;
        const ids = try allocator.alloc(i32, token_ids.len);
        defer allocator.free(ids);
        for (token_ids, ids) |t, *o| o.* = @intCast(t);
        const id_arr = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(id_arr);
        try self.appendRows(target, ref, id_arr, hidden, rope_offset, mrope_ctx);
    }

    /// Committed rows `id_arr` `[n]` with `hidden` `[1, n, H]` into the history at `rope_offset`, K/V only.
    pub fn appendRows(self: *Head, target: *Transformer, ref: *PluginRef, id_arr: Array, hidden: Array, rope_offset: c_int, mrope_ctx: ?mtp_mod.MropeContext) !void {
        ref.next_head = 0;
        const place = try self.placeAt(target, rope_offset, mlx.getShape(id_arr)[0], mrope_ctx);
        defer place.deinit();
        const out = try self.run(ref, 0, id_arr, hidden, place, .none, false, true);
        if (out.ctx != null) _ = mlx.mlx_array_free(out);
    }

    pub const Lane = struct { ref: *PluginRef, id: Array, hidden: Array, rope_offset: c_int };

    /// One draft step for every lane as the rows of one head forward; the normed rows `[1, n, H]`.
    pub fn forwardLanes(self: *Head, lanes_in: []const Lane) !Array {
        const n = lanes_in.len;
        if (n == 0 or n > mtp_mod.MAX_LANES) return error.MtpLaneCount;
        const forward_lanes = self.hooks.forward_lanes orelse return error.PluginForwardUnsupported;
        var flat: [mtp_mod.MAX_LANES]Array = undefined;
        var flat_n: usize = 0;
        defer for (flat[0..flat_n]) |x| {
            _ = mlx.mlx_array_free(x);
        };
        var parts: [mtp_mod.MAX_LANES]Array = undefined;
        var slots: [mtp_mod.MAX_LANES]cache_ops.Slot = undefined;
        var handles: [mtp_mod.MAX_LANES]abi.Handle = undefined;
        var pos: [mtp_mod.MAX_LANES]u32 = undefined;
        for (lanes_in, 0..) |l, k| {
            flat[k] = mlx.mlx_array_new();
            flat_n = k + 1;
            try mlx.check(mlx.mlx_reshape(&flat[k], l.id, &[_]c_int{1}, 1, self.s));
            parts[k] = l.hidden;
            slots[k] = .{ .kv = &l.ref.kv, .ssm = l.ref.ssm };
            handles[k] = slots[k].handle();
            pos[k] = @intCast(l.rope_offset);
        }
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        const idv = mlx.mlx_vector_array_new_data(&flat, n);
        defer _ = mlx.mlx_vector_array_free(idv);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, idv, 0, self.s));
        var ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_reshape(&ids, cat, &[_]c_int{ @intCast(n), 1 }, 2, self.s));
        var hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden);
        const hv = mlx.mlx_vector_array_new_data(&parts, n);
        defer _ = mlx.mlx_vector_array_free(hv);
        try mlx.check(mlx.mlx_concatenate_axis(&hidden, hv, 1, self.s));
        const f: abi.Forward = .{
            .mode = .batched_rows,
            .logits = .none,
            .want_hidden = true,
            .rows = 1,
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .positions = .of(pos[0..n]),
            .caches = .of(handles[0..n]),
            .cache_ops = &cache_ops.ops,
            .hidden_in = .{ .ctx = hidden.ctx },
        };
        var out: abi.ForwardOut = .{};
        const v = forward_lanes(self.bound.model, &f, &out);
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (!v.isOk() or out.hidden.ctx == null) {
            if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            log.err("[plugin] {s}: MTP head lanes failed: {s}\n", .{ self.bound.table.name.slice(), v.why.slice() });
            return error.PluginForwardFailed;
        }
        return .{ .ctx = out.hidden.ctx };
    }

    pub fn draftSelect(self: *Head, target: *Transformer, x: Array, suppress_mask: ?Array) !Array {
        return MtpModel.draftSelect(self, target, x, suppress_mask);
    }

    pub fn draftShortlist(self: *Head, target: *Transformer, x: Array, suppress_mask: ?Array) !?mtp_mod.Shortlist {
        return MtpModel.draftShortlist(self, target, x, suppress_mask);
    }
};

/// The original preflight room, including any drafter still loading beside the model.
pub const Room = struct {
    weights: u64 = 0,
    available: u64 = 0,
    grafted: bool = false,
    sidecar: bool = false,

    fn reserve(self: *Room, extra: u64) bool {
        const total = self.weights +| extra;
        if (preflight.memInsufficientForLoad(total, self.available)) return false;
        self.weights = total;
        return true;
    }
};

const Admission = struct {
    fs: *const FsPackDir,
    room: *Room,

    fn allow(ctx: ?*anyopaque, file: abi.Str) callconv(.c) bool {
        const self: *Admission = @ptrCast(@alignCast(ctx.?));
        const rel = for (&mtp_mod.sidecar_rel_paths) |name| {
            if (std.mem.eql(u8, file.slice(), name)) break name;
        } else return false;
        const extra = preflight.extraMtpBytes(self.fs.io, self.fs.root, rel, self.room.grafted);
        self.room.sidecar = true;
        return self.room.reserve(extra);
    }
};

/// The table's own load of its head from the pack in `dir`.
pub fn callLoad(io: std.Io, b: *const Bound, hooks: *const abi.HeadHooks, parsed: *const abi.Parsed, dir: []const u8, s: mlx.mlx_stream) !abi.Verdict {
    var room: Room = .{};
    return callLoadWithRoom(io, b, hooks, parsed, dir, s, &room);
}

fn callLoadWithRoom(io: std.Io, b: *const Bound, hooks: *const abi.HeadHooks, parsed: *const abi.Parsed, dir: []const u8, s: mlx.mlx_stream, room: *Room) !abi.Verdict {
    var fs = try FsPackDir.open(io, dir);
    defer fs.close();
    const pack = fs.packDir();
    var admission: Admission = .{ .fs = &fs, .room = room };
    return hooks.load(b.model, &.{
        .model_dir = .of(dir),
        .dir = &pack,
        .parsed = parsed,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .of(mlx.streamIsGpu(s)),
        .head_ctx = if (room.available != 0) &admission else null,
        .admit_head = if (room.available != 0) &Admission.allow else null,
    });
}

/// The served model's head, loaded (`HeadHooks.load`) and its readout built from the shell's trunk head; null when
/// the table has none or the shell carries no trunk head (`Bound.trunk`). A failed load only turns MTP off.
pub fn load(io: std.Io, a: std.mem.Allocator, xfm: *Transformer, model_dir: []const u8) ?*Head {
    return loadWithRoom(io, a, xfm, model_dir, .{});
}

pub fn loadWithRoom(io: std.Io, a: std.mem.Allocator, xfm: *Transformer, model_dir: []const u8, room: Room) ?*Head {
    var budget = room;
    const b = xfm.plugin orelse return null;
    const hooks = (b.table.spec orelse return null).head orelse return null;
    if (tensorPeer(b)) |p| if (!p.head_steps) {
        log.info("[plugin] {s}: the tensor group runs no MTP head steps — MTP off\n", .{b.table.name.slice()});
        return null;
    };
    // Whatever keeps the head from loading here, the group then drafts nothing.
    var loaded = false;
    defer if (!loaded) if (tensorPeer(b)) |p| {
        p.head_steps = false;
    };
    if (!b.trunk) {
        log.warn("[plugin] {s}: the MTP head needs the trunk head (trunk_weight) — MTP off\n", .{b.table.name.slice()});
        return null;
    }
    const parsed = &xfm.config.plugin.?.parsed;
    // A refused head turns MTP off, never the next request: a failed read inside the load latched its error.
    const had_err = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_err);
    const v = callLoadWithRoom(io, b, hooks, parsed, model_dir, xfm.s, &budget) catch return null;
    if (!v.isOk()) {
        // A pack that ships no head is not a failed load.
        if (std.mem.eql(u8, v.why.slice(), "MissingMtpWeight")) {
            log.debug("[plugin] {s}: no MTP head in this pack\n", .{b.table.name.slice()});
        } else if (std.mem.eql(u8, v.why.slice(), "InsufficientMemory")) {
            log.warn("[plugin] {s}: MTP sidecar does not fit beside the model, serving without it\n", .{b.table.name.slice()});
        } else log.warn("[plugin] {s}: MTP head failed to load ({s}) — MTP off\n", .{ b.table.name.slice(), v.why.slice() });
        return null;
    }
    const h = a.create(Head) catch return null;
    h.* = .{ .s = xfm.s, .bound = b, .hooks = hooks, .profile = std.enums.fromInt(mtp_mod.MtpCostProfile, parsed.spec.cost_profile) orelse .generic, .heads = @max(1, parsed.spec.mtp_heads) };
    if (hooks.cost_fingerprint) |f| {
        const key = f(b.model);
        if (key != 0) h.fingerprint = .{ .bits = key >> 16, .group_size = key & 0xffff };
    }
    loaded = true;
    const coarse_bits = parsed.mtpCoarseBitsOf();
    const bits: u32 = if (coarse_bits != 0) coarse_bits else mtp_mod.DRAFT_HEAD_BITS;
    if (budget.sidecar and xfm.rht == null) {
        const shape = mlx.getShape(xfm.lm_head_w);
        if (shape.len == 2 and !budget.reserve(mtp_mod.rerankCoarseBytes(shape[0], @intCast(xfm.config.hidden_size), bits))) {
            log.info("[mtp] no room for the draft readout copy, using the trunk head\n", .{});
            return h;
        }
    }
    if (h.heads > 1 or coarse_bits != 0) {
        // Build only the shortlist copy priced by preflight. A refusal leaves the full trunk readout.
        if (coarse_bits != 0 or xfm.lm_head_s.ctx != null) {
            h.rerank_coarse = mtp_mod.buildRerankCoarse(h.s, xfm, bits);
        }
    } else {
        MtpModel.buildDraftHead(h, xfm) catch |err| {
            log.warn("[mtp] draft lm_head build failed ({s}) — drafts use the trunk head\n", .{@errorName(err)});
        };
        MtpModel.maybeBuildDraftRerank(h, xfm);
    }
    return h;
}

pub fn destroy(h: *Head, a: std.mem.Allocator) void {
    h.deinit();
    a.destroy(h);
}

test "MTP admission: a sidecar request outside the known layouts never reaches the pack" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const fs: FsPackDir = .{ .io = t.io, .root = tmp.dir };
    var room: Room = .{ .weights = 1, .available = 2 << 30 };
    var admission: Admission = .{ .fs = &fs, .room = &room };
    for ([_][]const u8{ "/mtp.safetensors", "../mtp.safetensors", "other", "mtp.safetensors\x00" }) |name|
        try t.expect(!Admission.allow(&admission, .of(name)));
    try t.expect(!room.sidecar);
}
