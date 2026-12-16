//! A Thunderbolt group's wire protocol (fixed int32[8] control messages, then any payload tensor) and the link a plugin's
//! split job talks over, as the engine's cluster hands it (`engines/mlx/cluster/distributed.zig`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

pub const MAGIC: i32 = 0x4D4C5853; // "MLXS"
pub const Msg = [8]i32;

pub const OP_FORWARD = op("forward");
pub const OP_STOP = op("stop");
pub const OP_MOE = op("moe");
pub const OP_H3_JOB = op("h3_job");
pub const OP_H3_STEP = op("h3_step");
pub const OP_H3_END = op("h3_end");
/// The host unloaded the pair's model: the worker frees its part and waits for the next plan.
pub const OP_RELEASE = op("release");
pub const OP_DSV41 = op("dsv41");
pub const OP_DSV41_TP = op("dsv41_tp");
pub const OP_DSV41_TP_BATCH = op("dsv41_tp_batch");
pub const OP_DSV41_TP_FREE = op("dsv41_tp_free");
pub const OP_DSV41_TP_SNAP = op("dsv41_tp_snap");
pub const OP_DSV41_TP_LOAD = op("dsv41_tp_load");
pub const OP_DSV41_TP_DRAFT = op("dsv41_tp_draft");
pub const OP_DSV41_TP_PIPE = op("dsv41_tp_pipe");
pub const OP_PLUGIN_TP = op("plugin_tp");

/// Above every bell byte and status code, below MAGIC and the hello identity range.
fn op(comptime name: []const u8) i32 {
    return @intCast(256 + std.hash.Fnv1a_32.hash(name) % (0x4000_0000 - 256));
}

/// All public i32s here share the first word of Msg, including MAGIC and the synthesized pipe step.
fn opcodeCollision(comptime table: type) ?[]const u8 {
    const names = std.meta.declarations(table);
    for (names, 0..) |name, i| {
        const code = @field(table, name);
        if (@TypeOf(code) != i32) continue;
        for (names[0..i]) |earlier| {
            const prev = @field(table, earlier);
            if (@TypeOf(prev) == i32 and prev == code) return earlier ++ " and " ++ name ++ " share a cluster opcode";
        }
    }
    return null;
}

comptime {
    if (opcodeCollision(@This())) |msg| @compileError(msg);
}

/// The other rank of a two-Mac group.
pub const Link = struct {
    ctx: *const anyopaque,
    vt: *const VTable,

    pub const VTable = struct {
        send_op: *const fn (ctx: *const anyopaque, m: Msg) anyerror!void,
        recv_op: *const fn (ctx: *const anyopaque) anyerror!Msg,
        send_now: *const fn (ctx: *const anyopaque, x: mlx.mlx_array, dst: u32) anyerror!void,
        recv_now: *const fn (ctx: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) anyerror!mlx.mlx_array,
        all_gather: *const fn (ctx: *const anyopaque, x: mlx.mlx_array) anyerror!mlx.mlx_array,
    };

    /// A control message to the other rank.
    pub fn sendOp(self: *const Link, m: Msg) !void {
        return self.vt.send_op(self.ctx, m);
    }

    pub fn recvOp(self: *const Link) !Msg {
        return self.vt.recv_op(self.ctx);
    }

    /// `x` sent and complete before this returns.
    pub fn sendNow(self: *const Link, x: mlx.mlx_array, dst: u32) !void {
        return self.vt.send_now(self.ctx, x, dst);
    }

    pub fn recvNow(self: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
        return self.vt.recv_now(self.ctx, shape, dtype, src);
    }

    /// Every rank's `x` stacked on axis 0 in rank order; the shapes must match.
    pub fn allGather(self: *const Link, x: mlx.mlx_array) !mlx.mlx_array {
        return self.vt.all_gather(self.ctx, x);
    }
};

test "dist: cluster opcodes leave the bell bytes and control headers free" {
    inline for (comptime std.meta.declarations(@This())) |name| {
        if (comptime std.mem.startsWith(u8, name, "OP_")) {
            const code = @field(@This(), name);
            try std.testing.expect(code > 255 and code < 0x4000_0000 and code != MAGIC);
        }
    }
}

test "dist: cluster opcode check catches a repeat across worker loops" {
    const Repeat = struct {
        pub const OP_A = OP_STOP;
        pub const OP_B = OP_H3_JOB;
        pub const OP_C = OP_STOP;
    };
    try std.testing.expect(comptime opcodeCollision(Repeat) != null);
    try std.testing.expect(comptime opcodeCollision(@This()) == null);
}
