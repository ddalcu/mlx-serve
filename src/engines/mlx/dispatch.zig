//! engines/mlx/dispatch.
//! Owns defaultCtx, module_owned_state_fields, module_shared_readonly_fields, ownsModuleDecodeState, sharesModuleReadonlyState, moduleSpecWiring, and 7 more.

const std = @import("std");
const distributed_mod = @import("cluster/distributed.zig");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const ForwardCtx = @import("forward_ctx.zig").ForwardCtx;
const testing = @import("kv/cache.zig").testing;
const Transformer = @import("transformer.zig").Transformer;
const plugin_driver = @import("plugin/driver.zig");
const intree = @import("plugin/intree.zig");

/// Default forward context, routing through the Transformer's own state.
/// Used by the single-slot legacy path and by Phase-2 prefill on a slot
/// that has had its KVCache temporarily swapped onto the Transformer.
pub fn defaultCtx(self: *Transformer) ForwardCtx {
    return .{
        .cache = &self.cache,
        .moe_seq_offset = &self.moe_seq_offset,
        .ssm_entries = self.ssm_entries,
        .capture_hidden = self.capture_hidden,
        .vision_embeddings = self.vision_embeddings,
        .plugin_slot = ForwardCtx.shell_slot,
    };
}

/// Archs whose per-request decode state lives on their OWN module — one
/// instance per MODEL, not one per slot — instead of in this shell's
/// KVCache/ssm_entries. Every member is by construction single-flight at
/// admission (`scheduler.modelExclusiveDecode`): the state is rebuilt at
/// `cache.step == 0` and advanced by each tick, so a second interleaved
/// slot deinits and rebuilds the live request's state and both then append
/// to the ONE state. Add a new arm here the moment its pointer field is
/// added above, or the arch serves two clients one mangled stream.
pub const module_owned_state_fields = [_][]const u8{};

/// Module pointer fields that hold READ-ONLY per-model state (qwen4: the trunk module with the
/// n-gram hash + mmapped table). Every per-request thing lives on the
/// slot's `SSMCacheEntry` (GDN pair, PLE window + tokens, QSA keys +
/// pooled blocks) and per-request `Qwen4MtpState`, so text and MTP slots
/// interleave AND batch freely.
pub const module_shared_readonly_fields = [_][]const u8{};

/// A served model's caps; null on the legacy path.
fn servedCaps(self: *const Transformer) ?abi.Caps {
    if (self.plugin == null) return null;
    return self.config.plugin.?.parsed.caps;
}

pub fn ownsModuleDecodeState(self: *const Transformer) bool {
    if (servedCaps(self)) |c| if (c.owns_decode_state) return true;
    inline for (module_owned_state_fields) |f| {
        if (@field(self, f) != null) return true;
    }
    return servesWithWorker(self);
}

/// Rank 0 of a pair: the worker holds the later layers (pipeline) or the other expert halves (tensor), and its own
/// per-request state.
fn servesWithWorker(self: *const Transformer) bool {
    if (intree.trunk(self)) |t| if (t.dist_peer != null) return true;
    if (self.plugin) |b| if (b.dist_peer != null) return true;
    return false;
}

pub fn sharesModuleReadonlyState(self: *const Transformer) bool {
    if (servedCaps(self)) |c| if (c.shared_readonly_state) return true;
    inline for (module_shared_readonly_fields) |f| {
        if (@field(self, f) != null) return true;
    }
    return false;
}

/// Spec wiring class: module archs run only their OWN MTP head
/// (`moduleStateSpecRollback`), PLD/drafters stay off — unmeasured there.
/// Covers both the owned and the shared-readonly lists so a shared arch
/// does not fall onto the generic wiring and pick up PLD by default.
pub fn moduleSpecWiring(self: *const Transformer) bool {
    // A tensor-parallel plugin whose workers drop rejected drafts (a KV cache alone: `Caps.verify_truncates`; recurrent
    // state too: `Caps.tensor_follows_verify`) stays single-flight through `ownsModuleDecodeState`, and speculation
    // engages normally.
    if (self.plugin) |b| if (b.dist_peer) |p| if (p.mode == .tensor) {
        if (p.tensor_slots != 0) return true;
        if (servedCaps(self)) |c| if ((c.verify_truncates or c.tensor_follows_verify) and !c.owns_decode_state) return false;
    };
    return self.ownsModuleDecodeState() or self.sharesModuleReadonlyState();
}

/// Can this arch's MODULE-owned decode state be rolled back across a
/// speculative verify?
///
/// This is what `ownsModuleDecodeState` actually stood in for: the reason
/// module-owned archs had every spec mode forced off is that a rejected
/// draft tail cannot be rewound, not the ownership itself. An arch earns
/// a true here by shipping per-position state capture plus a rewind,
/// pinned against fresh forwards at every accepted count. dsv4 cannot:
/// its rings and compressed caches have no per-position capture, and it
/// has DSpark for drafting anyway.
pub fn prefillsWholePrompt(self: *const Transformer) bool {
    if (servedCaps(self)) |c| return c.whole_prompt_prefill;
    return false;
}

/// The plugin runs the prefill's last chunk and final span as one forward (`Caps.folds_prompt_tail`), and this device
/// has the NAX verify kernels; anywhere else the engine runs its chunks and the tail span. On a tensor group every
/// rank's host must take the state (`HostPrefix.fold`).
pub fn foldsPromptTail(self: *const Transformer) bool {
    const caps = servedCaps(self) orelse return false;
    if (!caps.folds_prompt_tail or !@import("transformer.zig").verifyQmmNaxAvailable()) return false;
    const peer = plugin_driver.tensorPeer(self) orelse return true;
    return if (self.plugin.?.host_prefix) |h| h.folds and peer.workersFold() else false;
}

/// DeepSeek's own DSpark draft stages (V4 or V4.1) loaded on this model.
pub fn dsparkStages(self: *const Transformer) usize {
    if (intree.dsv4(self)) |m| return m.n_mtp;
    if (intree.dsv41(self)) |m| return m.n_mtp;
    if (plugin_driver.nativeStages(self) > 0) return plugin_driver.nativeStages(self);
    return 0;
}

pub fn moduleStateSpecRollback(self: *const Transformer) bool {
    // A pipeline worker never rewinds, and a tensor worker goes back only over the rows of a verify it ran
    // (`TensorWorker.rewind`), never over QSA state.
    if (servesWithWorker(self)) return false;
    if (servedCaps(self)) |c| if (c.spec_rollback) return true;
    // qwen4_exp: GDN per-position capture + PLE window/token capture +
    // positional QSA key histories (`ssmRollbackFromCapture`), so the MTP
    // head's verify can rewind. dsv4 cannot.
    return false;
}

/// Is this arch's MTP head the checkpoint's OWN trained layer AND measured
/// no-worse-than-serial across the whole context ladder on this family?
///
/// `defaultEnableMtp`'s `is_moe` caution is about a BOLTED-ON sidecar
/// paying expert routing in a verify it was never designed around. It does
/// not describe a head that ships inside the checkpoint — dsv4's DSpark
/// stages already get the same exemption through `dsv4_stages`.
///
/// The bar for adding an arch here is a MEASUREMENT, not the head's
/// provenance: no losing cell on the context ladder against the same
/// model's serial decode, on prompt text that is not trivially draftable.
pub fn forward(self: *Transformer, token_ids: mlx.mlx_array) !mlx.mlx_array {
    var ctx = self.defaultCtx();
    return self.forwardWith(&ctx, token_ids);
}

pub fn forwardWith(self: *Transformer, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (ctx.prefilled) |row| return row.take(ctx, token_ids);
    if (ctx.batch_slots == null) try self.ssmGroupRelease(ctx);
    if (self.plugin) |b| return plugin_driver.forward(self, b, ctx, token_ids);
    return error.PluginDeclinedNoLegacy;
}

/// Does `forwardWith` honor `ForwardCtx.capture_layers`? A served plugin captures layers; a drafter also reads the
/// trunk's embedding and head (`Bound.drafters`). `DflashModel.bind` gates on this predicate.
pub fn supportsLayerCapture(self: *const Transformer) bool {
    const b = self.plugin orelse return false;
    return b.drafters;
}

// ── tests ──

test "ownsModuleDecodeState covers every module-owned arch" {
    // The bug this pins: a SECOND module-owned arch arrived and
    // `scheduler.modelExclusiveDecode` kept keying on `dsv4` alone, so two
    // concurrent requests shared ONE module state — the dsv4
    // clobber, verbatim. The predicate reads a NAMED LIST so it cannot
    // drift from itself; this test pins the list against the struct.
    var t: Transformer = undefined;
    t.plugin = null;
    t.rht = null;
    try testing.expect(!t.ownsModuleDecodeState());

    // A plugin bound to a distributed pipeline peer (`Bound.dist_peer`) owns remote worker cache state.
    var table: abi.ModelTable = undefined;
    var binding: @import("plugin/config.zig").Binding = .{ .table = &table, .parsed = .{} };
    var dummy_model: u8 = 0;
    var bound: plugin_driver.Bound = .{
        .table = &table,
        .model = &dummy_model,
        .dist_peer = null,
    };
    t.config = .{ .plugin = &binding };
    t.plugin = &bound;
    try testing.expect(!t.ownsModuleDecodeState());
    bound.dist_peer = @ptrFromInt(0x1000);
    try testing.expect(t.ownsModuleDecodeState());
}

test "moduleSpecWiring returns false for a tensor plugin peer whose workers drop rejected drafts" {
    const dist_mod = @import("cluster/distributed.zig");
    var t: Transformer = undefined;
    t.rht = null;
    var table: abi.ModelTable = undefined;
    var binding: @import("plugin/config.zig").Binding = .{ .table = &table, .parsed = .{} };
    binding.parsed.caps.verify_truncates = true;
    binding.parsed.caps.owns_decode_state = false;
    var dummy_model: u8 = 0;
    var peer: dist_mod.Peer = .{
        .link = .{ .group = undefined, .rank = 0, .size = 2 },
        .mode = .tensor,
        .model = "/m/Toy",
        .split = null,
    };
    var bound: plugin_driver.Bound = .{
        .table = &table,
        .model = &dummy_model,
        .dist_peer = &peer,
    };
    t.config = .{ .plugin = &binding };
    t.plugin = &bound;

    // Tensor peer with KV-cache rollback (`verify_truncates`, not `owns_decode_state`) engages sidecar spec wiring.
    try testing.expect(t.ownsModuleDecodeState());
    try testing.expect(!t.moduleSpecWiring());
    binding.parsed.caps = .{ .tensor_follows_verify = true };
    try testing.expect(!t.moduleSpecWiring());
    binding.parsed.caps = .{ .verify_truncates = true };

    // Pipeline peer, non-truncating plugin, or module-state-owning plugin stays on moduleSpecWiring.
    peer.mode = .pipeline;
    try testing.expect(t.moduleSpecWiring());
    peer.mode = .tensor;
    binding.parsed.caps.verify_truncates = false;
    try testing.expect(t.moduleSpecWiring());
    binding.parsed.caps.verify_truncates = true;
    binding.parsed.caps.owns_decode_state = true;
    try testing.expect(t.moduleSpecWiring());
}

test "moduleStateSpecRollback: a plugin that rewinds its own state does not rewind a worker's" {
    const dist_mod = @import("cluster/distributed.zig");
    var t: Transformer = undefined;
    t.rht = null;
    var table: abi.ModelTable = undefined;
    var binding: @import("plugin/config.zig").Binding = .{ .table = &table, .parsed = .{} };
    binding.parsed.caps.spec_rollback = true;
    var dummy_model: u8 = 0;
    var peer: dist_mod.Peer = .{
        .link = .{ .group = undefined, .rank = 0, .size = 2 },
        .mode = .tensor,
        .model = "/m/Toy",
        .split = null,
    };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = &dummy_model, .dist_peer = null };
    t.config = .{ .plugin = &binding };
    t.plugin = &bound;
    try testing.expect(t.moduleStateSpecRollback());
    bound.dist_peer = &peer;
    try testing.expect(!t.moduleStateSpecRollback());
    peer.mode = .pipeline;
    try testing.expect(!t.moduleStateSpecRollback());
}

test "every optional pointer on Transformer is declared module-owned, shared read-only or engine-owned" {
    // A third arch declared like the module-owned ones is exclusive by construction only if it lands in a list:
    // forgetting it is silent until two clients arrive at once.
    const engine_owned = [_][]const u8{ "ane_prefill", "plugin", "rht", "int8_cache", "capture_hidden", "spec_tree" };
    const info = @typeInfo(Transformer).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        const ti = @typeInfo(T);
        if (ti == .optional and @typeInfo(ti.optional.child) == .pointer and @typeInfo(ti.optional.child).pointer.size == .one) {
            var listed = false;
            for (module_owned_state_fields ++ module_shared_readonly_fields ++ engine_owned) |l| {
                if (std.mem.eql(u8, l, name)) listed = true;
            }
            if (!listed) std.debug.print("Transformer.{s}: an optional pointer in no list\n", .{name});
            try testing.expect(listed);
        }
    }
}
