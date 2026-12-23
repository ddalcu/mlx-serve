//! The engine's loaded block-drafter sidecars.
//!
//! The host stores and passes a sidecar around as an opaque
//! `?*handles.DflashModel` (scheduler / params / registry / slot). That handle
//! is this union so both block drafters ride the same channel without any
//! host-side API change; the engine unpacks the variant into the Generator's
//! typed fields (`Generator.dflash` / `Generator.dspine2`).

const dflash_mod = @import("dflash/dflash.zig");
const dspine2_model = @import("dspine2/model.zig");

pub const BlockDrafter = union(enum) {
    dflash: *dflash_mod.DflashModel,
    dspine2: *dspine2_model.Dspine2Model,
};
