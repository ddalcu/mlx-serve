//! Local Session Continuity (LSC) primitives for byte-exact KV prefix reuse:
//! canonical key-sorted JSON serialization for tool schemas and call arguments,
//! frozen session clocks for deterministic template timestamps, and hysteretic
//! round-boundary context trimming (`rho = 3/5` default) that pins leading
//! system/developer prompts and the opening user turn while dropping only
//! complete multi-turn rounds on overflow.

const std = @import("std");
const types = @import("types.zig");
const Message = types.Message;

/// Session-frozen Unix timestamp (seconds) passed into `renderChatTemplateAt`
/// so `strftime_now` templates produce byte-identical prefixes across turns.
pub const FrozenClock = struct {
    unix_seconds: i64,

    pub fn init(unix_seconds: i64) FrozenClock {
        return .{ .unix_seconds = unix_seconds };
    }

    pub fn now(self: FrozenClock) i64 {
        return self.unix_seconds;
    }
};

/// Canonicalize a JSON payload (tool definitions or tool-call arguments) into
/// compact UTF-8 JSON with every object's keys sorted lexicographically and
/// array element order preserved verbatim.
pub fn canonicalizeJson(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{
        .duplicate_field_behavior = .use_last,
        .parse_numbers = false,
    });

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try writeCanonicalValue(allocator, arena, &out, parsed);
    return out.toOwnedSlice(allocator);
}

fn writeCanonicalValue(
    out_alloc: std.mem.Allocator,
    scratch: std.mem.Allocator,
    out: *std.ArrayList(u8),
    value: std.json.Value,
) !void {
    switch (value) {
        .null => try out.appendSlice(out_alloc, "null"),
        .bool => |b| try out.appendSlice(out_alloc, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const text = try std.fmt.bufPrint(&buf, "{d}", .{n});
            try out.appendSlice(out_alloc, text);
        },
        .float => |f| {
            const text = try std.json.Stringify.valueAlloc(scratch, f, .{});
            try out.appendSlice(out_alloc, text);
        },
        .number_string => |s| try out.appendSlice(out_alloc, s),
        .string => |s| {
            const encoded = try std.json.Stringify.valueAlloc(scratch, s, .{});
            try out.appendSlice(out_alloc, encoded);
        },
        .array => |arr| {
            try out.append(out_alloc, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(out_alloc, ',');
                try writeCanonicalValue(out_alloc, scratch, out, item);
            }
            try out.append(out_alloc, ']');
        },
        .object => |obj| {
            const keys = try scratch.alloc([]const u8, obj.count());
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| {
                keys[idx] = entry.key_ptr.*;
                idx += 1;
            }
            std.sort.pdq([]const u8, keys, {}, struct {
                fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lessThan);
            try out.append(out_alloc, '{');
            for (keys, 0..) |k, i| {
                if (i > 0) try out.append(out_alloc, ',');
                const encoded_key = try std.json.Stringify.valueAlloc(scratch, k, .{});
                try out.appendSlice(out_alloc, encoded_key);
                try out.append(out_alloc, ':');
                try writeCanonicalValue(out_alloc, scratch, out, obj.get(k).?);
            }
            try out.append(out_alloc, '}');
        },
    }
}

/// An indivisible conversation unit `[start_index, end_index)` in a message list.
/// Assistant tool calls stay bound to the user turn and tool responses that
/// belong to the same round so eviction never leaves orphan tool messages.
pub const Round = struct {
    start_index: usize,
    end_index: usize,
    tokens: usize,
    pinned: bool,
};

/// Hysteretic context trimming policy. When total tokens exceed `max_tokens`,
/// oldest unpinned rounds are dropped until the kept total is at or below
/// `floor(max_tokens * rho_num / rho_den)`, creating stable append headroom.
pub const Policy = struct {
    max_tokens: usize,
    rho_num: u64 = 3,
    rho_den: u64 = 5,
    pin_first_user: bool = true,

    pub fn targetTokens(self: Policy) usize {
        if (self.rho_den == 0 or self.rho_num == 0) return 0;
        if (self.rho_num >= self.rho_den) return self.max_tokens;
        const scaled: u128 = (@as(u128, self.max_tokens) * @as(u128, self.rho_num)) / @as(u128, self.rho_den);
        return @intCast(scaled);
    }
};

/// Result of planning a hysteretic trim over a message list: messages in
/// `[drop_start, drop_end)` are removed while `[0, drop_start)` and
/// `[drop_end, len)` stay byte-identical.
pub const TrimPlan = struct {
    trimmed: bool,
    pinned_end: usize,
    drop_start: usize,
    drop_end: usize,
    kept_tokens: usize,
    dropped_tokens: usize,
    dropped_rounds: usize,
};

fn isLeadingInstructionRole(role: []const u8) bool {
    return std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
}

/// Partition `messages` into atomic rounds with aligned `token_counts`.
/// Leading system/developer messages form a pinned prefix round; when
/// `pin_first_user` is true, the opening user round is also pinned.
pub fn groupRounds(
    allocator: std.mem.Allocator,
    messages: []const Message,
    token_counts: []const usize,
    pin_first_user: bool,
) ![]Round {
    if (messages.len != token_counts.len) return error.LengthMismatch;
    var rounds: std.ArrayList(Round) = .empty;
    errdefer rounds.deinit(allocator);
    if (messages.len == 0) return rounds.toOwnedSlice(allocator);

    var i: usize = 0;
    while (i < messages.len and isLeadingInstructionRole(messages[i].role)) : (i += 1) {}
    if (i > 0) {
        var toks: usize = 0;
        for (token_counts[0..i]) |t| toks += t;
        try rounds.append(allocator, .{
            .start_index = 0,
            .end_index = i,
            .tokens = toks,
            .pinned = true,
        });
    }

    var saw_user_round = false;
    while (i < messages.len) {
        const start = i;
        var toks: usize = token_counts[i];
        const starts_user = std.mem.eql(u8, messages[i].role, "user");
        i += 1;
        while (i < messages.len and !std.mem.eql(u8, messages[i].role, "user")) : (i += 1) {
            toks += token_counts[i];
        }
        const pinned = pin_first_user and starts_user and !saw_user_round;
        if (starts_user) saw_user_round = true;
        try rounds.append(allocator, .{
            .start_index = start,
            .end_index = i,
            .tokens = toks,
            .pinned = pinned,
        });
    }

    return rounds.toOwnedSlice(allocator);
}

/// Compute a hysteretic round-boundary trim plan without mutating `messages`.
/// Below or equal to `policy.max_tokens`, returns a no-op plan so the full KV
/// prefix stays valid. Above `policy.max_tokens`, drops oldest unpinned rounds
/// until kept tokens are `<= policy.targetTokens()` while keeping the trailing
/// active round intact.
pub fn planHystereticTrim(
    allocator: std.mem.Allocator,
    messages: []const Message,
    token_counts: []const usize,
    policy: Policy,
) !TrimPlan {
    const rounds = try groupRounds(allocator, messages, token_counts, policy.pin_first_user);
    defer allocator.free(rounds);

    var total: usize = 0;
    for (rounds) |r| total += r.tokens;

    var first_unpinned: usize = 0;
    while (first_unpinned < rounds.len and rounds[first_unpinned].pinned) : (first_unpinned += 1) {}
    const pinned_end = if (first_unpinned < rounds.len) rounds[first_unpinned].start_index else messages.len;

    if (total <= policy.max_tokens or first_unpinned >= rounds.len) {
        return .{
            .trimmed = false,
            .pinned_end = pinned_end,
            .drop_start = pinned_end,
            .drop_end = pinned_end,
            .kept_tokens = total,
            .dropped_tokens = 0,
            .dropped_rounds = 0,
        };
    }

    const target = policy.targetTokens();
    var kept = total;
    var dropped_toks: usize = 0;
    var drop_idx = first_unpinned;
    // Never evict the final active round so the live turn always remains.
    const max_drop_exclusive = if (rounds.len > 0) rounds.len - 1 else 0;
    while (drop_idx < max_drop_exclusive and kept > target) : (drop_idx += 1) {
        kept -= rounds[drop_idx].tokens;
        dropped_toks += rounds[drop_idx].tokens;
    }

    const drop_end = if (drop_idx > first_unpinned) rounds[drop_idx - 1].end_index else pinned_end;
    return .{
        .trimmed = drop_idx > first_unpinned,
        .pinned_end = pinned_end,
        .drop_start = pinned_end,
        .drop_end = drop_end,
        .kept_tokens = kept,
        .dropped_tokens = dropped_toks,
        .dropped_rounds = drop_idx - first_unpinned,
    };
}

/// Materialize the kept messages after applying `plan`.
pub fn applyTrimPlan(allocator: std.mem.Allocator, messages: []const Message, plan: TrimPlan) ![]Message {
    if (!plan.trimmed) return allocator.dupe(Message, messages);
    const tail_len = messages.len - plan.drop_end;
    const out = try allocator.alloc(Message, plan.drop_start + tail_len);
    @memcpy(out[0..plan.drop_start], messages[0..plan.drop_start]);
    @memcpy(out[plan.drop_start..], messages[plan.drop_end..]);
    return out;
}

// ── tests ──

const testing = std.testing;

test "lsc: canonicalizeJson sorts nested object keys and preserves array order" {
    const a = testing.allocator;
    const lhs = try canonicalizeJson(a, "{\"b\":2,\"a\":{\"z\":1,\"m\":[3,1,2]},\"flag\":true}");
    defer a.free(lhs);
    const rhs = try canonicalizeJson(a, "{ \"flag\" : true , \"a\" : { \"m\" : [ 3 , 1 , 2 ] , \"z\" : 1 } , \"b\" : 2 }");
    defer a.free(rhs);
    try testing.expectEqualStrings("{\"a\":{\"m\":[3,1,2],\"z\":1},\"b\":2,\"flag\":true}", lhs);
    try testing.expectEqualStrings(lhs, rhs);
}

test "lsc: FrozenClock returns the same session timestamp across turns" {
    const clock = FrozenClock.init(1_700_000_000);
    try testing.expectEqual(@as(i64, 1_700_000_000), clock.now());
    try testing.expectEqual(@as(i64, 1_700_000_000), clock.now());
}

test "lsc: hysteretic trimming pins system + opening user turn and drops whole tool rounds to rho = 3/5" {
    const a = testing.allocator;
    const messages = [_]Message{
        .{ .role = "system", .content = "sys" },
        .{ .role = "user", .content = "initial task" },
        .{ .role = "assistant", .content = "ack" },
        .{ .role = "user", .content = "round 2" },
        .{ .role = "assistant", .content = "call tool" },
        .{ .role = "tool", .content = "tool result", .tool_call_id = "c1" },
        .{ .role = "assistant", .content = "done 2" },
        .{ .role = "user", .content = "round 3" },
        .{ .role = "assistant", .content = "ans 3" },
        .{ .role = "user", .content = "round 4" },
        .{ .role = "assistant", .content = "ans 4" },
    };
    // Pinned prefix: sys(10) + round1(10+10) = 30.
    // Round 2 (user+asst+tool+asst) = 25, Round 3 = 25, Round 4 = 25 => total = 105.
    const counts = [_]usize{ 10, 10, 10, 5, 5, 10, 5, 10, 15, 10, 15 };
    const policy = Policy{ .max_tokens = 100 };
    try testing.expectEqual(@as(usize, 60), policy.targetTokens());

    const plan = try planHystereticTrim(a, &messages, &counts, policy);
    try testing.expect(plan.trimmed);
    try testing.expectEqual(@as(usize, 3), plan.pinned_end);
    try testing.expectEqual(@as(usize, 3), plan.drop_start);
    // Dropping Round 2 leaves 80 > 60; dropping Round 3 leaves 55 <= 60 (keeps pinned + Round 4).
    try testing.expectEqual(@as(usize, 9), plan.drop_end);
    try testing.expectEqual(@as(usize, 2), plan.dropped_rounds);
    try testing.expectEqual(@as(usize, 55), plan.kept_tokens);
    try testing.expectEqual(@as(usize, 50), plan.dropped_tokens);

    const kept = try applyTrimPlan(a, &messages, plan);
    defer a.free(kept);
    try testing.expectEqual(@as(usize, 5), kept.len);
    try testing.expectEqualStrings("sys", kept[0].content);
    try testing.expectEqualStrings("initial task", kept[1].content);
    try testing.expectEqualStrings("ack", kept[2].content);
    try testing.expectEqualStrings("round 4", kept[3].content);
    try testing.expectEqualStrings("ans 4", kept[4].content);

    // Next turn fits inside the 45-token hysteresis headroom with zero eviction.
    const next_counts = [_]usize{ 10, 10, 10, 10, 15, 20 };
    const next_msgs = [_]Message{
        kept[0],
        kept[1],
        kept[2],
        kept[3],
        kept[4],
        .{ .role = "user", .content = "round 5" },
    };
    const next_plan = try planHystereticTrim(a, &next_msgs, &next_counts, policy);
    try testing.expect(!next_plan.trimmed);
    try testing.expectEqual(@as(usize, 75), next_plan.kept_tokens);
}

test "lsc: planHystereticTrim never drops the only unpinned active round" {
    const a = testing.allocator;
    const messages = [_]Message{
        .{ .role = "system", .content = "sys" },
        .{ .role = "user", .content = "first" },
        .{ .role = "user", .content = "huge current" },
    };
    const counts = [_]usize{ 20, 20, 90 };
    const plan = try planHystereticTrim(a, &messages, &counts, .{ .max_tokens = 100 });
    try testing.expect(!plan.trimmed);
    try testing.expectEqual(@as(usize, 130), plan.kept_tokens);
}
