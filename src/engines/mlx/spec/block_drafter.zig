//! The engine's block-drafter interface.
//!
//! The host stores and passes a sidecar around as an opaque
//! `?*handles.BlockDrafter` (scheduler / params / registry / slot); the engine
//! sees the real union below. DFlash and DSpine2 ride the same handle and the
//! same entry points:
//!
//!   - `unpack` / `of` turn the handle (or a Generator's bound fields) into the
//!     typed models;
//!   - `nextRound` is the one solo block round (draft, verify, accept, commit);
//!   - `slotGroupable` / `runGroups` are the one group path;
//!   - `deinit` releases whichever model the handle holds.
//!
//! Callers do not pick an implementation with null checks or flags: the
//! variant is the handle.

const std = @import("std");
const dflash_model = @import("dflash/dflash.zig");
const dflash_round = @import("dflash.zig");
const dspine2_model = @import("dspine2/model.zig");
const dspine2_round = @import("dspine2/round.zig");
const dspine2_group = @import("dspine2/group.zig");
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Generator = @import("../generate/generator.zig").Generator;
const Scheduler = @import("../../../host/gpu_thread/scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

pub const BlockDrafter = union(enum) {
    dflash: *dflash_model.DflashModel,
    dspine2: *dspine2_model.Dspine2Model,

    pub const Kind = enum { dflash, dspine2 };

    pub fn kind(self: BlockDrafter) Kind {
        return switch (self) {
            .dflash => .dflash,
            .dspine2 => .dspine2,
        };
    }

    pub fn dflashModel(self: BlockDrafter) ?*dflash_model.DflashModel {
        return switch (self) {
            .dflash => |m| m,
            .dspine2 => null,
        };
    }

    pub fn dspine2Model(self: BlockDrafter) ?*dspine2_model.Dspine2Model {
        return switch (self) {
            .dflash => null,
            .dspine2 => |m| m,
        };
    }

    pub fn deinit(self: *BlockDrafter) void {
        switch (self.*) {
            .dflash => |m| m.deinit(),
            .dspine2 => |m| m.deinit(),
        }
    }
};

/// The handle's typed models (mutually exclusive).
pub const Models = struct {
    dflash: ?*dflash_model.DflashModel = null,
    dspine2: ?*dspine2_model.Dspine2Model = null,
};

/// Unpack a host handle into the typed models; `.{}` when there is none.
pub fn unpack(handle: ?*const BlockDrafter) Models {
    const bd = handle orelse return .{};
    return switch (bd.*) {
        .dflash => |m| .{ .dflash = m },
        .dspine2 => |m| .{ .dspine2 = m },
    };
}

/// The block drafter a Generator is running, if any.
pub fn of(gen: *const Generator) ?BlockDrafter {
    if (gen.dflash) |m| return .{ .dflash = m };
    if (gen.dspine2) |m| return .{ .dspine2 = m };
    return null;
}

/// One solo block-drafter round: draft, verify with the round's layer taps,
/// accept, roll back and commit the tap/cache state.
pub fn nextRound(gen: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const bd = of(gen) orelse return error.BlockDrafterNotBound;
    return switch (bd) {
        .dflash => dflash_round.nextDflash(gen, allocator),
        .dspine2 => dspine2_round.nextDspine2(gen, allocator),
    };
}

/// Whether `slot` can take a batched block-drafter group round right now.
/// Only DSpine2 carries a group round today; a DFlash slot ticks its solo round.
pub fn slotGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    const bd = of(gen) orelse return false;
    return switch (bd) {
        .dflash => false,
        .dspine2 => dspine2_group.slotGroupable(slot),
    };
}

/// Debug aid: why a group-capable block-drafter slot missed the group path
/// (null when the slot is not a group candidate at all).
pub fn groupMissReason(slot: *const Slot) ?[]const u8 {
    const gen = if (slot.legacy_gen) |*g| g else return null;
    const bd = of(gen) orelse return null;
    return switch (bd) {
        .dflash => null,
        .dspine2 => if (gen.spec_disabled_runtime) null else (dspine2_group.slotRejectReason(slot) orelse "?"),
    };
}

/// Run the grouped slots through the block-drafter group path, by drafter kind.
pub fn runGroups(sch: *Scheduler, slots: []*Slot) !void {
    if (slots.len == 0) return;
    const gen = if (slots[0].legacy_gen) |*g| g else return error.BlockDrafterNotBound;
    const bd = of(gen) orelse return error.BlockDrafterNotBound;
    switch (bd) {
        .dflash => return error.BlockDrafterGroupUnsupported,
        .dspine2 => try dspine2_group.runDspine2Groups(sch, slots),
    }
}
