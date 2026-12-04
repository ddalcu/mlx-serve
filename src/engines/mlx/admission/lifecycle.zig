//! One mechanism for an explicit state machine: a closed state enum, a closed event enum, one transition table and
//! its terminal states. `apply` is the only move; any pair not in the table is refused by name, and a terminal state
//! has no exits.

const std = @import("std");
const testing = std.testing;

pub fn Machine(comptime State: type, comptime Event: type, comptime table: []const struct { State, Event, State }) type {
    comptime {
        for (table, 0..) |a, i| for (table[i + 1 ..]) |b| {
            if (a[0] == b[0] and a[1] == b[1]) @compileError("two moves for one (state, event)");
        };
    }
    return struct {
        pub const Refused = error{Refused};

        /// The state `event` moves `from` to; `error.Refused` for a move the table does not hold.
        pub fn apply(from: State, event: Event) Refused!State {
            inline for (table) |m| if (m[0] == from and m[1] == event) return m[2];
            return error.Refused;
        }

        /// A state no move leaves.
        pub fn terminal(s: State) bool {
            inline for (table) |m| if (m[0] == s) return false;
            return true;
        }
    };
}

test "a machine moves only along its table, and a terminal state has no exits" {
    const S = enum { a, b, done };
    const E = enum { go, stop };
    const M = Machine(S, E, &.{ .{ .a, .go, .b }, .{ .a, .stop, .done }, .{ .b, .stop, .done } });
    try testing.expectEqual(S.b, try M.apply(.a, .go));
    try testing.expectEqual(S.done, try M.apply(.b, .stop));
    try testing.expectError(error.Refused, M.apply(.b, .go));
    for (std.enums.values(E)) |e| try testing.expectError(error.Refused, M.apply(.done, e));
    try testing.expect(M.terminal(.done) and !M.terminal(.a));
}
