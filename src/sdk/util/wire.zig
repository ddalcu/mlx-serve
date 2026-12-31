//! A Thunderbolt group's wire protocol (fixed int32[8] control messages, then any payload tensor) and the link a plugin's
//! split job talks over, as the engine's cluster hands it (`engines/mlx/cluster/distributed.zig`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

pub const MAGIC: i32 = 0x4D4C5853; // "MLXS"
pub const Msg = [8]i32;

pub const OP_STOP = op("stop");
pub const OP_H3_JOB = op("h3_job");
pub const OP_H3_STEP = op("h3_step");
pub const OP_H3_END = op("h3_end");
/// The host unloaded the pair's model: the worker frees its part and waits for the next plan.
pub const OP_RELEASE = op("release");

/// Above every bell byte and status code, below MAGIC and the hello identity range.
pub fn op(comptime name: []const u8) i32 {
    return @intCast(256 + std.hash.Fnv1a_32.hash(name) % (0x4000_0000 - 256));
}

/// The OP_ codes of every table share the first word of Msg with MAGIC; the engine keeps its own opcodes and checks
/// them together with these. A re-export under the same name is the same opcode, not a repeat.
pub fn opcodeCollision(comptime tables: []const type) ?[]const u8 {
    comptime var names: []const []const u8 = &.{"MAGIC"};
    comptime var codes: []const i32 = &.{MAGIC};
    inline for (tables) |table| {
        inline for (comptime std.meta.declarations(table)) |name| {
            if (comptime !std.mem.startsWith(u8, name, "OP_")) continue;
            const code: i32 = @field(table, name);
            for (names, codes) |prev, c| {
                if (c == code and !std.mem.eql(u8, prev, name)) return prev ++ " and " ++ name ++ " share a cluster opcode";
            }
            names = names ++ .{name};
            codes = codes ++ .{code};
        }
    }
    return null;
}

comptime {
    if (opcodeCollision(&.{@This()})) |msg| @compileError(msg);
}

/// A plugin's view of the group: control messages and tensors between rank 0 and each worker.
pub const Link = struct {
    ctx: *const anyopaque,
    vt: *const VTable,
    rank: u32,
    size: u32,

    pub const VTable = struct {
        send_op: *const fn (ctx: *const anyopaque, m: Msg, dst: u32) anyerror!void,
        recv_op: *const fn (ctx: *const anyopaque, src: u32) anyerror!Msg,
        send_now: *const fn (ctx: *const anyopaque, x: mlx.mlx_array, dst: u32) anyerror!void,
        recv_now: *const fn (ctx: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) anyerror!mlx.mlx_array,
        /// `drop`.
        drop: ?*const fn (ctx: *const anyopaque) void = null,
    };

    /// Rank 0: ends every worker, for a job that failed where no message reaches them.
    pub fn drop(self: *const Link) void {
        if (self.vt.drop) |f| f(self.ctx);
    }

    /// A control message to rank `dst`.
    pub fn sendOp(self: *const Link, m: Msg, dst: u32) !void {
        return self.vt.send_op(self.ctx, m, dst);
    }

    /// Rank 0: `m` to every worker.
    pub fn sendOpAll(self: *const Link, m: Msg) !void {
        for (1..self.size) |k| try self.sendOp(m, @intCast(k));
    }

    pub fn recvOp(self: *const Link, src: u32) !Msg {
        return self.vt.recv_op(self.ctx, src);
    }

    /// `x` sent and complete before this returns.
    pub fn sendNow(self: *const Link, x: mlx.mlx_array, dst: u32) !void {
        return self.vt.send_now(self.ctx, x, dst);
    }

    pub fn recvNow(self: *const Link, shape: []const c_int, dtype: mlx.mlx_dtype, src: u32) !mlx.mlx_array {
        return self.vt.recv_now(self.ctx, shape, dtype, src);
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
    try std.testing.expect(comptime opcodeCollision(&.{Repeat}) != null);
    try std.testing.expect(comptime opcodeCollision(&.{@This()}) == null);
}
