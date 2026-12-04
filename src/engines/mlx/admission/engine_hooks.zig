//! The admission port's answers through the engine table (`abi.Admission`): the registry's caps gate and a media job's
//! room. The host reaches the port only through them; the null-object engine of the media test root serves the same.

const abi = @import("../../../abi/engine.zig");
const port = @import("port.zig");

pub fn registryGate(gate: *const abi.RegistryGate) callconv(.c) bool {
    const G = struct {
        fn fits(ctx: *anyopaque) bool {
            const g: *const abi.RegistryGate = @ptrCast(@alignCast(ctx));
            return g.fits(g.ctx);
        }
        fn unloadOne(ctx: *anyopaque, _: port.Grant) bool {
            const g: *const abi.RegistryGate = @ptrCast(@alignCast(ctx));
            return g.unload_one(g.ctx);
        }
    };
    return port.claim(.registry_gate, &.{ .ctx = @constCast(gate), .fits = G.fits, .hooks = .{ .unload_idle = G.unloadOne } }) == .admit;
}

pub fn jobRoom() callconv(.c) u64 {
    return port.reading(.job_room, .job, null, 0);
}
