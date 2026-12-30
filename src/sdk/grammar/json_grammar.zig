//! Streaming JSON grammar state machine constrained by a `json_schema.Schema`.
//!
//! Architecture
//! ============
//! The grammar holds a single Config = a stack of Frames. Each Frame represents
//! an in-progress JSON value being parsed against a schema node. Bytes are fed in
//! one-at-a-time via `acceptByte`. The `allowedBytes` query enumerates which next
//! bytes would not be rejected — this is what the token-mask layer uses to filter
//! the LLM's vocabulary.
//!
//! Snapshots support speculative lookahead: the token-mask builder simulates each
//! candidate token's bytes through the grammar from a snapshot, accepting/rejecting
//! the token without permanently advancing real state.
//!
//! Schema construct support
//! ========================
//! Enforced strictly:
//!   * JSON syntax (RFC 8259), including \uXXXX escapes and control-char rejection
//!   * `type`: object/array/string/number/integer/boolean/null
//!   * `properties` + `required` + `additionalProperties: false` + closed-object cardinality
//!   * `items` (homogeneous arrays)
//!   * `enum` / `const` (prefix-matched against canonical JSON encoding)
//!   * `minItems` / `maxItems`
//!   * `minLength` / `maxLength` on strings
//!   * `$ref` to a local pointer (resolved in json_schema.zig; others relax to any)
//!   * disjoint value types in `anyOf` / `oneOf`
//! Best-effort (relaxed) — overlapping unions, enum and nested union branches,
//! `pattern`, and numeric bounds. These constraints remain in the model prompt.

const std = @import("std");
const schema_mod = @import("json_schema.zig");

pub const Schema = schema_mod.Schema;
pub const Node = schema_mod.Node;
pub const Kind = schema_mod.Kind;

// ── ByteMask ──────────────────────────────────────────────────────────────────

pub const ByteMask = struct {
    bits: [4]u64 = @splat(0),

    pub fn empty() ByteMask {
        return .{};
    }

    pub fn full() ByteMask {
        return .{ .bits = .{ ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0) } };
    }

    pub fn add(self: *ByteMask, b: u8) void {
        self.bits[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
    }

    pub fn addRange(self: *ByteMask, lo: u8, hi: u8) void {
        var b: u16 = lo;
        while (b <= hi) : (b += 1) self.add(@intCast(b));
    }

    pub fn contains(self: *const ByteMask, b: u8) bool {
        return (self.bits[b >> 6] >> @intCast(b & 63)) & 1 == 1;
    }

    pub fn isEmpty(self: *const ByteMask) bool {
        return self.bits[0] == 0 and self.bits[1] == 0 and self.bits[2] == 0 and self.bits[3] == 0;
    }
};

fn isWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

// ── Frame state types ─────────────────────────────────────────────────────────

const StringState = struct {
    /// Only complete Unicode scalars count toward minLength/maxLength.
    chars: u32 = 0,
    scalar: StringScalar = .{},
};

const StringScalar = struct {
    // Two UTF-16 escapes are the longest encoding of one scalar.
    bytes: [12]u8 = undefined,
    len: u4 = 0,

    fn push(self: *StringScalar, byte: u8) ?ScalarPrefix {
        if (self.len == self.bytes.len) return null;
        self.bytes[self.len] = byte;
        const next_len = self.len + 1;
        const prefix = scalarPrefix(self.bytes[0..next_len]) orelse return null;
        self.len = if (prefix.complete) 0 else next_len;
        return prefix;
    }
};

const NumberPhase = enum {
    after_minus,
    leading_zero,
    int_digits,
    after_dot,
    frac_digits,
    after_exp,
    after_exp_sign,
    exp_digits,
};

const NumberState = struct {
    phase: NumberPhase,
};

const ObjectPhase = enum {
    expect_first_key_or_close,
    expect_key, // after `,`
    in_key,
    after_key,
    expect_value,
    after_value,
};

const max_free_key_bytes = 256;

const ObjectState = struct {
    phase: ObjectPhase,
    /// Properties already named: the first 64 here, the rest in `Grammar.seen` from `seen_at`.
    seen: u64 = 0,
    seen_at: u32,
    seen_count: u32 = 0,
    required_left: u32,
    /// Half-open range of property names sharing the decoded key prefix.
    key_first: usize = 0,
    key_end: usize = 0,
    key_len: usize = 0,
    key_scalar: StringScalar = .{},
    /// Resolved during `:` handling: index of property whose value we're about to read,
    /// or null for an additional-property (free-form key).
    current_prop: ?u32 = null,
};

const ArrayPhase = enum {
    expect_first_value_or_close,
    expect_value,
    after_value,
};

const ArrayState = struct {
    phase: ArrayPhase,
    count: u32 = 0,
};

const EnumState = struct {
    /// The run `[lo, hi)` of the sorted `enum_values` that starts with the bytes typed.
    lo: u32,
    hi: u32,
    byte_count: u32,
    can_end: bool = false,
};

const KeywordState = struct {
    target: []const u8,
    pos: u8,
};

const FrameSub = union(enum) {
    expect_value,
    in_string: StringState,
    in_number: NumberState,
    in_object: ObjectState,
    in_array: ArrayState,
    in_enum: EnumState,
    in_keyword: KeywordState,
    accepted,
};

const Frame = struct {
    schema: *const Node,
    sub: FrameSub,
};

// ── Grammar ───────────────────────────────────────────────────────────────────

const MAX_STACK = 64;
/// Consecutive free-whitespace bytes the grammar admits between tokens.
pub const MAX_FREE_WS = 16;

pub const Grammar = struct {
    gpa: std.mem.Allocator,
    schema: *const Schema,
    stack: std.ArrayListUnmanaged(Frame),
    /// Seen-property bits past the first 64 of each open object, innermost last.
    /// Empty for smaller schemas, so their snapshots allocate nothing extra.
    seen: std.ArrayListUnmanaged(u64) = .empty,
    /// Set true once all configurations have rejected and recovery is impossible.
    dead: bool = false,
    ws_run: u16 = 0,
    leading_separator: bool = false,

    pub fn init(gpa: std.mem.Allocator, schema: *const Schema) std.mem.Allocator.Error!Grammar {
        var g: Grammar = .{
            .gpa = gpa,
            .schema = schema,
            .stack = .empty,
        };
        try g.stack.append(gpa, .{ .schema = schema.root, .sub = .expect_value });
        return g;
    }

    /// A canonical reasoning boundary can precede the root with JSON whitespace.
    pub fn allowLeadingSeparator(self: *Grammar) void {
        self.leading_separator = true;
    }

    pub fn deinit(self: *Grammar) void {
        self.stack.deinit(self.gpa);
        self.seen.deinit(self.gpa);
    }

    pub fn isDead(self: *const Grammar) bool {
        return self.dead;
    }

    /// True when the root value can end at this byte.
    pub fn isComplete(self: *const Grammar) bool {
        if (self.stack.items.len != 1) return false;
        return switch (self.topConst().sub) {
            .accepted => true,
            .in_number => |n| numberCanEnd(n.phase),
            .in_enum => |e| e.can_end,
            else => false,
        };
    }

    /// Remaining scalar capacity at a string body boundary, or maxInt when
    /// unbounded. Tokens must be walked while a scalar is in flight.
    pub fn stringBodyRoom(self: *const Grammar) ?u32 {
        if (self.dead) return null;
        const frame = self.topConst();
        const s = switch (frame.sub) {
            .in_string => |st| st,
            else => return null,
        };
        if (s.scalar.len != 0) return null;
        const max = frame.schema.str_max_len orelse return std.math.maxInt(u32);
        return max -| s.chars;
    }

    /// Bitset of bytes that would be accepted by the grammar in its current state.
    /// Implemented by speculative trial: snapshot, try each byte, restore.
    pub fn allowedBytes(self: *Grammar) std.mem.Allocator.Error!ByteMask {
        var mask = ByteMask.empty();
        if (self.dead) return mask;

        const snap = try self.snapshot();
        defer self.discardSnapshot(snap);

        var b: u16 = 0;
        while (b < 256) : (b += 1) {
            const byte: u8 = @intCast(b);
            try self.restoreFrom(snap);
            if (try self.tryAdvance(byte)) {
                mask.add(byte);
            }
        }
        try self.restoreFrom(snap);
        return mask;
    }

    /// Try to consume one byte. Returns true if accepted (state advanced),
    /// false if rejected (state unchanged).
    pub fn acceptByte(self: *Grammar, byte: u8) std.mem.Allocator.Error!bool {
        if (self.dead) return false;
        const snap = try self.snapshot();
        defer self.discardSnapshot(snap);
        const ok = try self.tryAdvance(byte);
        if (!ok) try self.restoreFrom(snap);
        return ok;
    }

    /// Speculative variant of `acceptByte` that does NOT take an internal snapshot.
    /// On rejection, the grammar may be left in an indeterminate state — the caller
    /// MUST hold an outer snapshot and restore it. Used by the token-mask builder
    /// to amortise away ~100k redundant per-byte allocations.
    pub fn acceptByteFast(self: *Grammar, byte: u8) std.mem.Allocator.Error!bool {
        if (self.dead) return false;
        return try self.tryAdvance(byte);
    }

    /// Internal: advance state by one byte. May replay (e.g., when a number ends
    /// before its actual terminator byte). Returns true on success, false on reject.
    fn tryAdvance(self: *Grammar, byte: u8) std.mem.Allocator.Error!bool {
        var b: u8 = byte;
        // Bounded replay loop: consume at most a few replays per input byte.
        var iter: u32 = 0;
        while (iter < 8) : (iter += 1) {
            const r = try advanceOne(self, b);
            switch (r) {
                .consumed, .consumed_ws => return true,
                .replay => |nb| b = nb,
                .reject => return false,
            }
        }
        return false;
    }

    // ── Snapshot / restore ────────────────────────────────────────────────────
    // A snapshot is a deep copy of the state. We use it for both speculative
    // byte trials (in allowedBytes) and for token-mask probes by external callers.

    pub const Snapshot = struct {
        stack: []Frame, // owned
        seen: []u64, // owned
        dead: bool,
        ws_run: u16,
        leading_separator: bool,
    };

    pub fn snapshot(self: *const Grammar) std.mem.Allocator.Error!Snapshot {
        const stack = try self.gpa.dupe(Frame, self.stack.items);
        errdefer self.gpa.free(stack);
        const seen = try self.gpa.dupe(u64, self.seen.items);
        return .{ .stack = stack, .seen = seen, .dead = self.dead, .ws_run = self.ws_run, .leading_separator = self.leading_separator };
    }

    pub fn restoreFrom(self: *Grammar, snap: Snapshot) std.mem.Allocator.Error!void {
        self.stack.clearRetainingCapacity();
        try self.stack.appendSlice(self.gpa, snap.stack);
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.gpa, snap.seen);
        self.dead = snap.dead;
        self.ws_run = snap.ws_run;
        self.leading_separator = snap.leading_separator;
    }

    pub fn discardSnapshot(self: *const Grammar, snap: Snapshot) void {
        self.gpa.free(snap.stack);
        self.gpa.free(snap.seen);
    }

    fn top(self: *Grammar) *Frame {
        return &self.stack.items[self.stack.items.len - 1];
    }

    fn topConst(self: *const Grammar) *const Frame {
        return &self.stack.items[self.stack.items.len - 1];
    }
};

// ── Advance result ────────────────────────────────────────────────────────────

const StepResult = union(enum) {
    consumed,
    consumed_ws,
    replay: u8,
    reject,
};

fn advanceOne(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    const r = try advanceOneInner(g, byte);
    if (r == .consumed) g.ws_run = 0;
    return r;
}

/// Free whitespace is capped per run: a masked model whose real argmax is
/// off-schema otherwise idles on whitespace until the loop guard cuts it.
fn freeWhitespace(g: *Grammar) StepResult {
    if (g.ws_run >= MAX_FREE_WS) return .reject;
    g.ws_run += 1;
    return .consumed_ws;
}

fn advanceOneInner(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    // Nothing outside the root value: whitespace there is a greedy near-tie
    // the model pads with (`\r   \r   \r  {`) or idles on, and it carries no
    // formatting the model prefers. Inside the root its own layout stays.
    if (g.stack.items.len == 0) return .reject;
    if (g.stack.items.len == 1 and g.topConst().sub == .accepted) return .reject;
    const before_root = g.stack.items.len == 1 and g.topConst().sub == .expect_value;

    // Free whitespace handling for between-token positions.
    if (isWs(byte) and (!before_root or g.leading_separator) and canAcceptFreeWhitespace(g.topConst())) {
        return freeWhitespace(g);
    }

    if (g.stack.items.len > MAX_STACK) {
        g.dead = true;
        return .reject;
    }

    const frame = g.top();
    return switch (frame.sub) {
        .expect_value => try stepExpectValue(g, byte),
        .in_string => try stepString(g, byte),
        .in_number => try stepNumber(g, byte),
        .in_object => try stepObject(g, byte),
        .in_array => try stepArray(g, byte),
        .in_enum => |e| try narrowEnum(g, e, byte),
        .in_keyword => try stepKeyword(g, byte),
        .accepted => .reject,
    };
}

fn canAcceptFreeWhitespace(frame: *const Frame) bool {
    return switch (frame.sub) {
        .expect_value, .accepted => true,
        .in_string, .in_keyword, .in_enum => false,
        .in_number => false,
        .in_object => |o| switch (o.phase) {
            .expect_first_key_or_close, .expect_key, .after_key, .expect_value, .after_value => true,
            .in_key => false,
        },
        .in_array => |a| switch (a.phase) {
            .expect_first_value_or_close, .expect_value, .after_value => true,
        },
    };
}

// ── expect_value dispatch ─────────────────────────────────────────────────────

fn stepExpectValue(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    const schema = g.top().schema;
    return switch (schema.kind) {
        .null_ => try startKeyword(g, byte, "null"),
        .boolean => switch (byte) {
            't' => try startKeyword(g, byte, "true"),
            'f' => try startKeyword(g, byte, "false"),
            else => .reject,
        },
        .integer, .number => startNumber(g, byte),
        .string => startString(g, byte),
        .array => startArray(g, byte),
        .object => startObject(g, byte),
        .enum_ => try startEnum(g, byte),
        .any => try startFreeValue(g, byte),
        .any_of => try startUnion(g, schema.any_of_options, byte),
    };
}

const ValueType = enum(u3) {
    null_,
    boolean,
    number,
    string,
    array,
    object,

    fn fromKind(kind: Kind) ?ValueType {
        return switch (kind) {
            .null_ => .null_,
            .boolean => .boolean,
            .integer, .number => .number,
            .string => .string,
            .array => .array,
            .object => .object,
            .any, .enum_, .any_of => null,
        };
    }

    fn fromByte(byte: u8) ?ValueType {
        return switch (byte) {
            'n' => .null_,
            't', 'f' => .boolean,
            '-', '0'...'9' => .number,
            '"' => .string,
            '[' => .array,
            '{' => .object,
            else => null,
        };
    }
};

fn startUnion(g: *Grammar, options: []const *const Node, byte: u8) std.mem.Allocator.Error!StepResult {
    const requested = ValueType.fromByte(byte) orelse return .reject;
    var seen: u8 = 0;
    var selected: ?*const Node = null;
    for (options) |option| {
        const kind = ValueType.fromKind(option.kind) orelse return startFreeValue(g, byte);
        const bit = @as(u8, 1) << @backingInt(kind);
        // A shared opener would need parallel grammar states.
        if (seen & bit != 0) return startFreeValue(g, byte);
        seen |= bit;
        if (kind == requested) selected = option;
    }
    g.top().schema = selected orelse return .reject;
    return stepExpectValue(g, byte);
}

fn startFreeValue(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    g.top().schema = anyNode();
    return startAnyValue(g, byte);
}

fn startAnyValue(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    return switch (byte) {
        '"' => startString(g, byte),
        '{' => startObject(g, byte),
        '[' => startArray(g, byte),
        't' => try startKeyword(g, byte, "true"),
        'f' => try startKeyword(g, byte, "false"),
        'n' => try startKeyword(g, byte, "null"),
        '-', '0'...'9' => startNumber(g, byte),
        else => .reject,
    };
}

// ── keyword (true/false/null) ─────────────────────────────────────────────────

fn startKeyword(g: *Grammar, byte: u8, target: []const u8) std.mem.Allocator.Error!StepResult {
    if (target.len == 0 or target[0] != byte) return .reject;
    g.top().sub = .{ .in_keyword = .{ .target = target, .pos = 1 } };
    if (target.len == 1) try popAccepted(g);
    return .consumed;
}

fn stepKeyword(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    var k = g.top().sub.in_keyword;
    if (k.pos >= k.target.len) return .reject;
    if (k.target[k.pos] != byte) return .reject;
    k.pos += 1;
    g.top().sub = .{ .in_keyword = k };
    if (k.pos == k.target.len) try popAccepted(g);
    return .consumed;
}

// ── string ────────────────────────────────────────────────────────────────────

fn startString(g: *Grammar, byte: u8) StepResult {
    if (byte != '"') return .reject;
    g.top().sub = .{ .in_string = .{} };
    return .consumed;
}

fn stepString(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    var s = g.top().sub.in_string;
    const schema = g.top().schema;

    if (s.scalar.len == 0) {
        if (byte == '"') {
            if (schema.str_min_len) |min| if (s.chars < min) return .reject;
            try popAccepted(g);
            return .consumed;
        }
        if (schema.str_max_len) |max| if (s.chars >= max) return .reject;
    }

    const scalar = s.scalar.push(byte) orelse return .reject;
    s.chars +|= @intFromBool(scalar.complete);
    g.top().sub = .{ .in_string = s };
    return .consumed;
}

// ── number ────────────────────────────────────────────────────────────────────

fn startNumber(g: *Grammar, byte: u8) StepResult {
    var phase: NumberPhase = undefined;
    switch (byte) {
        '-' => phase = .after_minus,
        '0' => phase = .leading_zero,
        '1'...'9' => phase = .int_digits,
        else => return .reject,
    }
    g.top().sub = .{ .in_number = .{ .phase = phase } };
    return .consumed;
}

fn stepNumber(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    var n = g.top().sub.in_number;
    const integer_only = g.top().schema.kind == .integer;

    switch (n.phase) {
        .after_minus => switch (byte) {
            '0' => n.phase = .leading_zero,
            '1'...'9' => n.phase = .int_digits,
            else => return .reject,
        },
        .leading_zero => switch (byte) {
            '.' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return try numberEndAndReplay(g, byte),
        },
        .int_digits => switch (byte) {
            '0'...'9' => {},
            '.' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return try numberEndAndReplay(g, byte),
        },
        .after_dot => switch (byte) {
            '0'...'9' => n.phase = .frac_digits,
            else => return .reject,
        },
        .frac_digits => switch (byte) {
            '0'...'9' => {},
            'e', 'E' => n.phase = .after_exp,
            else => return try numberEndAndReplay(g, byte),
        },
        .after_exp => switch (byte) {
            '+', '-' => n.phase = .after_exp_sign,
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .after_exp_sign => switch (byte) {
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .exp_digits => switch (byte) {
            '0'...'9' => {},
            else => return try numberEndAndReplay(g, byte),
        },
    }
    g.top().sub = .{ .in_number = n };
    return .consumed;
}

fn numberCanEnd(phase: NumberPhase) bool {
    return switch (phase) {
        .leading_zero, .int_digits, .frac_digits, .exp_digits => true,
        .after_minus, .after_dot, .after_exp, .after_exp_sign => false,
    };
}

fn numberEndAndReplay(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    if (!numberCanEnd(g.top().sub.in_number.phase)) return .reject;
    try popAccepted(g);
    return .{ .replay = byte };
}

// ── enum ──────────────────────────────────────────────────────────────────────

fn startEnum(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    const all: u32 = @intCast(g.top().schema.enum_values.len);
    return narrowEnum(g, .{ .lo = 0, .hi = all, .byte_count = 0 }, byte);
}

/// Where the next byte sorts against a value's; a value that ended sorts first.
const NextByte = struct {
    at: u32,
    byte: u8,

    fn order(self: NextByte, value: schema_mod.EnumValue) std.math.Order {
        const theirs: i16 = if (value.json.len > self.at) value.json[self.at] else -1;
        return std.math.order(@as(i16, self.byte), theirs);
    }
};

fn narrowEnum(g: *Grammar, e: EnumState, byte: u8) std.mem.Allocator.Error!StepResult {
    const values = g.top().schema.enum_values;
    const next: NextByte = .{ .at = e.byte_count, .byte = byte };
    const run = std.sort.equalRange(schema_mod.EnumValue, values[e.lo..e.hi], next, NextByte.order);
    if (run[0] == run[1]) {
        if (!e.can_end) return .reject;
        try popAccepted(g);
        return .{ .replay = byte };
    }
    const lo = e.lo + @as(u32, @intCast(run[0]));
    const hi = e.lo + @as(u32, @intCast(run[1]));
    const byte_count = e.byte_count + 1;
    // An exact match sorts before its extensions (1 before 10).
    if (values[hi - 1].json.len == byte_count) {
        try popAccepted(g);
    } else {
        g.top().sub = .{ .in_enum = .{
            .lo = lo,
            .hi = hi,
            .byte_count = byte_count,
            .can_end = values[lo].json.len == byte_count,
        } };
    }
    return .consumed;
}

// ── object ────────────────────────────────────────────────────────────────────

fn startObject(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    if (byte != '{') return .reject;
    const seen_at: u32 = @intCast(g.seen.items.len);
    try g.seen.appendNTimes(g.gpa, 0, (g.top().schema.obj_properties.len -| 1) / 64);
    g.top().sub = .{ .in_object = .{
        .phase = .expect_first_key_or_close,
        .seen_at = seen_at,
        .required_left = g.top().schema.obj_required_count,
    } };
    return .consumed;
}

fn closeObject(g: *Grammar, o: ObjectState) std.mem.Allocator.Error!StepResult {
    if (o.required_left != 0 or o.seen_count < g.top().schema.obj_min_properties) return .reject;
    g.seen.shrinkRetainingCapacity(o.seen_at);
    try popAccepted(g);
    return .consumed;
}

const Seen = struct {
    head: u64,
    rest: []const u64,

    fn has(self: Seen, i: usize) bool {
        const word = if (i < 64) self.head else self.rest[i / 64 - 1];
        return (word >> @intCast(i % 64)) & 1 != 0;
    }
};

fn seenOf(g: *const Grammar, o: ObjectState) Seen {
    return .{ .head = o.seen, .rest = g.seen.items[o.seen_at..] };
}

fn stepObject(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    var o = g.top().sub.in_object;
    const schema = g.top().schema;

    const required_only = o.required_left == schema.obj_max_properties - o.seen_count;
    const can_add_key = schema.obj_additional or
        (o.seen_count < schema.obj_properties.len and o.seen_count < schema.obj_max_properties);

    switch (o.phase) {
        .expect_first_key_or_close, .expect_key => |phase| {
            if (phase == .expect_first_key_or_close and byte == '}') return closeObject(g, o);
            if (byte != '"' or !can_add_key) return .reject;
            o.phase = .in_key;
            o.key_first = 0;
            o.key_end = schema.obj_properties.len;
            o.key_len = 0;
            o.key_scalar = .{};
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .in_key => {
            const seen = seenOf(g, o);
            const exact = exactProperty(schema, o);
            const forbidden = if (exact) |index| schema.obj_properties[index].schema.impossible else false;
            if (byte == '"' and o.key_scalar.len == 0) {
                if (forbidden) return .reject;
                o.current_prop = if (exact) |index|
                    if (selectableProperty(schema.obj_properties[index], seen, required_only, index)) @intCast(index) else null
                else
                    null;
                if (o.current_prop == null and !schema.obj_additional) return .reject;
                o.phase = .after_key;
            } else {
                // At the free-key limit an exact forbidden name must still be
                // able to diverge. Declared names are bounded by the schema.
                const free_extension = schema.obj_additional and (o.key_len < max_free_key_bytes or forbidden);
                if (!extendKey(schema, &o, seen, required_only, free_extension, byte)) return .reject;
            }
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .after_key => {
            if (byte != ':') return .reject;
            o.phase = .expect_value;
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .expect_value => {
            const child_schema = if (o.current_prop) |idx|
                schema.obj_properties[idx].schema
            else
                anyNode();
            if (o.current_prop) |idx| {
                const word = if (idx < 64) &o.seen else &g.seen.items[o.seen_at + idx / 64 - 1];
                word.* |= @as(u64, 1) << @intCast(idx % 64);
                o.seen_count += 1;
                o.required_left -= @intFromBool(schema.obj_properties[idx].required);
            }
            o.phase = .after_value;
            g.top().sub = .{ .in_object = o };
            try g.stack.append(g.gpa, .{ .schema = child_schema, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                if (!can_add_key) return .reject;
                o.phase = .expect_key;
                g.top().sub = .{ .in_object = o };
                return .consumed;
            }
            if (byte == '}') return closeObject(g, o);
            return .reject;
        },
    }
}

fn exactProperty(schema: *const Node, o: ObjectState) ?usize {
    if (o.key_first == o.key_end or schema.obj_properties[o.key_first].name.len != o.key_len) return null;
    return o.key_first;
}

fn selectableProperty(prop: schema_mod.Property, seen: Seen, required_only: bool, index: usize) bool {
    return !prop.schema.impossible and !seen.has(index) and (!required_only or prop.required);
}

fn extendKey(schema: *const Node, o: *ObjectState, seen: Seen, required_only: bool, free_extension: bool, byte: u8) bool {
    const scalar = o.key_scalar.push(byte) orelse return false;
    if (free_extension and !scalar.complete) return true;

    var first = o.key_end;
    var end = o.key_end;
    var selectable = false;
    for (o.key_first..o.key_end) |index| {
        const prop = schema.obj_properties[index];
        if (prop.name.len == o.key_len) continue;
        const tail = prop.name[o.key_len..];
        const n = std.unicode.utf8ByteSequenceLength(tail[0]) catch unreachable;
        const codepoint = std.unicode.utf8Decode(tail[0..n]) catch unreachable;
        if (!scalar.contains(codepoint)) continue;
        first = @min(first, index);
        end = index + 1;
        if (selectableProperty(prop, seen, required_only, index)) selectable = true;
    }
    if (!free_extension and !selectable) return false;
    if (scalar.complete) {
        o.key_first = first;
        o.key_end = end;
        o.key_len += std.unicode.utf8CodepointSequenceLength(@intCast(scalar.first.?.lo)) catch unreachable;
    }
    return true;
}

const ScalarRange = struct {
    lo: u32,
    hi: u32,

    fn intersect(range: ScalarRange, lo: u32, hi: u32) ?ScalarRange {
        const result: ScalarRange = .{ .lo = @max(range.lo, lo), .hi = @min(range.hi, hi) };
        return if (result.lo <= result.hi) result else null;
    }

    fn contains(range: ScalarRange, codepoint: u32) bool {
        return range.lo <= codepoint and codepoint <= range.hi;
    }

    fn prefix(value: u32, remaining_bits: u5) ScalarRange {
        const lo = value << remaining_bits;
        return .{ .lo = lo, .hi = lo | ((@as(u32, 1) << remaining_bits) - 1) };
    }
};

const ScalarPrefix = struct {
    first: ?ScalarRange,
    second: ?ScalarRange = null,
    complete: bool = false,

    fn single(codepoint: u32) ScalarPrefix {
        return .{ .first = .{ .lo = codepoint, .hi = codepoint }, .complete = true };
    }

    fn contains(scalar: ScalarPrefix, codepoint: u32) bool {
        if (scalar.first) |range| if (range.contains(codepoint)) return true;
        if (scalar.second) |range| if (range.contains(codepoint)) return true;
        return false;
    }
};

/// Possible decoded scalars after this prefix. Escape and UTF-8 validity
/// belong here so keys and values agree at token boundaries.
fn scalarPrefix(bytes: []const u8) ?ScalarPrefix {
    const first = bytes[0];
    if (first == '\\') return escapedScalarPrefix(bytes);
    if (first < 0x20) return null;
    if (first < 0x80) return ScalarPrefix.single(first);

    const n = std.unicode.utf8ByteSequenceLength(first) catch return null;
    if (bytes.len > n or first < 0xC2 or first > 0xF4) return null;
    var prefix: u32 = first & (@as(u8, 0x7F) >> @as(u3, @intCast(n)));
    for (bytes[1..]) |byte| {
        if (byte & 0xC0 != 0x80) return null;
        prefix = (prefix << 6) | (byte & 0x3F);
    }
    const lo: u32 = switch (n) {
        2 => 0x80,
        3 => 0x800,
        4 => 0x10000,
        else => unreachable,
    };
    const hi: u32 = if (first == 0xED) 0xD7FF else 0x10FFFF;
    const range = ScalarRange.prefix(prefix, @intCast(6 * (n - bytes.len))).intersect(lo, hi) orelse return null;
    return .{ .first = range, .complete = bytes.len == n };
}

fn escapedScalarPrefix(bytes: []const u8) ?ScalarPrefix {
    if (bytes.len == 1) return .{ .first = .{ .lo = 0, .hi = 0x10FFFF } };
    if (bytes[1] != 'u') return switch (bytes[1]) {
        '"', '\\', '/' => ScalarPrefix.single(bytes[1]),
        'b' => ScalarPrefix.single(0x08),
        'f' => ScalarPrefix.single(0x0C),
        'n' => ScalarPrefix.single('\n'),
        'r' => ScalarPrefix.single('\r'),
        't' => ScalarPrefix.single('\t'),
        else => null,
    };
    if (bytes.len == 2) return .{ .first = .{ .lo = 0, .hi = 0x10FFFF } };

    const unit = hexUnitPrefix(bytes[2..@min(bytes.len, 6)]) orelse return null;
    if (bytes.len > 6 and (bytes[6] != '\\' or (bytes.len > 7 and bytes[7] != 'u'))) return null;

    const bmp = unit.intersect(0, 0xD7FF) orelse unit.intersect(0xE000, 0xFFFF);
    if (bytes.len == 6 and bmp != null) return ScalarPrefix.single(unit.lo);

    var supplementary: ?ScalarRange = null;
    if (unit.intersect(0xD800, 0xDBFF)) |high| {
        const low = if (bytes.len <= 8)
            ScalarRange{ .lo = 0xDC00, .hi = 0xDFFF }
        else
            (hexUnitPrefix(bytes[8..]) orelse return null).intersect(0xDC00, 0xDFFF) orelse return null;
        supplementary = .{
            .lo = 0x10000 + ((high.lo - 0xD800) << 10) + low.lo - 0xDC00,
            .hi = 0x10000 + ((high.hi - 0xD800) << 10) + low.hi - 0xDC00,
        };
    }
    if (bmp == null and supplementary == null) return null;
    if (bytes.len == 12) return ScalarPrefix.single(supplementary.?.lo);
    return .{ .first = bmp, .second = supplementary };
}

fn hexUnitPrefix(digits: []const u8) ?ScalarRange {
    var unit: u32 = 0;
    for (digits) |digit| unit = (unit << 4) | (std.fmt.charToDigit(digit, 16) catch return null);
    return ScalarRange.prefix(unit, @intCast(4 * (4 - digits.len)));
}

// ── array ─────────────────────────────────────────────────────────────────────

fn startArray(g: *Grammar, byte: u8) StepResult {
    if (byte != '[') return .reject;
    g.top().sub = .{ .in_array = .{ .phase = .expect_first_value_or_close } };
    return .consumed;
}

fn stepArray(g: *Grammar, byte: u8) std.mem.Allocator.Error!StepResult {
    var a = g.top().sub.in_array;
    const schema = g.top().schema;

    switch (a.phase) {
        .expect_first_value_or_close => {
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            const child = schema.arr_items orelse anyNode();
            try g.stack.append(g.gpa, .{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .expect_value => {
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            const child = schema.arr_items orelse anyNode();
            try g.stack.append(g.gpa, .{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                // At maxItems a comma leads to expect_value, which takes no
                // item: only whitespace, then an empty mask. `]` is the way out.
                if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
                a.phase = .expect_value;
                g.top().sub = .{ .in_array = a };
                return .consumed;
            }
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            return .reject;
        },
    }
}

// ── helpers ───────────────────────────────────────────────────────────────────

fn popAccepted(g: *Grammar) std.mem.Allocator.Error!void {
    g.top().sub = .accepted;
    if (g.stack.items.len <= 1) return; // root accepted, leave on stack
    _ = g.stack.pop();
    // Parent state is already in its post-value phase (e.g., object.after_value);
    // it'll naturally handle the next byte.
}

/// A "no-constraints" schema node. Used when a sub-tree is unconstrained:
///   * inside `anyOf` (relaxed branch — see header doc)
///   * for objects with no `properties`
///   * for arrays with no `items`
///   * for additional-property values when `additionalProperties: true`
///
/// `obj_additional = true` so any property name is accepted; `arr_items = null`
/// so any items kind is accepted (recurses to `any` automatically).
fn anyNode() *const Node {
    const S = struct {
        const node: Node = .{ .kind = .any, .obj_additional = true };
    };
    return &S.node;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseSchema(gpa: std.mem.Allocator, src: []const u8) !Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return schema_mod.parse(gpa, v.value);
}

fn feed(g: *Grammar, input: []const u8) !void {
    for (input) |c| {
        const ok = try g.acceptByte(c);
        if (!ok) return error.GrammarRejected;
    }
}

test "grammar accepts simple object matching schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"name\":\"alice\"}");
    try testing.expect(g.isComplete());
}

test "grammar rejects missing required" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // Empty object is missing required `name`
    try testing.expectError(error.GrammarRejected, feed(&g, "{}"));
}

test "grammar rejects unknown property when additional=false" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // After typing "age" through the prefix-match phase, `e"` tries to close the key — but `age`
    // isn't a known property and additional is false, so it should reject when matching.
    // (Our grammar rejects sooner — when the second char doesn't extend `name`.)
    try testing.expectError(error.GrammarRejected, feed(&g, "{\"a"));
}

test "grammar enforces enum values" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"role":{"enum":["admin","user"]}},"required":["role"]}
    );
    defer schema.deinit();

    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "{\"role\":\"admin\"}");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "{\"role\":\"guest"));
    }
}

test "numeric enum allows both a complete value and its extensions" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"enum":[100,1,10]}}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "[1");
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('0'));
    try testing.expect(mask.contains(','));
    try testing.expect(mask.contains(']'));
    try testing.expect(!mask.contains('2'));
    try feed(&g, ",10 ,100,1]");
    try testing.expect(g.isComplete());
}

test "root numeric enum can stop at a prefix or continue" {
    var schema = try parseSchema(testing.allocator,
        \\{"enum":[1,123]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "1");
    try testing.expect(g.isComplete());
    try feed(&g, "2");
    try testing.expect(!g.isComplete());
    try feed(&g, "3");
    try testing.expect(g.isComplete());
}

test "root number is complete after a digit" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"number"}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "-");
    try testing.expect(!g.isComplete());
    try feed(&g, "1");
    try testing.expect(g.isComplete());
    try feed(&g, ".");
    try testing.expect(!g.isComplete());
    try feed(&g, "5");
    try testing.expect(g.isComplete());
}

test "grammar accepts array of integers" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "[1, 2, 30, -7]");
    try testing.expect(g.isComplete());
}

test "grammar rejects float in integer array" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expectError(error.GrammarRejected, feed(&g, "[1.5"));
}

test "grammar handles string escapes and unicode" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"hi\\n\\u00e9!\"");
    try testing.expect(g.isComplete());
}

test "grammar rejects unescaped control char in string" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expectError(error.GrammarRejected, feed(&g, "\"hi\nthere\""));
}

test "grammar respects minLength and maxLength" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"string","minLength":2,"maxLength":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"a\""));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "\"abc\"");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"abcd"));
    }
}

test "a string at maxLength admits its closing quote and no escape" {
    // A `\` at maxLength opens an escape no character can finish, so the mask
    // comes back empty. maxLength counts characters, a whole escape being one.
    const max3 =
        \\{"type":"string","maxLength":3}
    ;
    const exactly3 =
        \\{"type":"string","minLength":3,"maxLength":3}
    ;
    const cases = [_]struct { schema: []const u8, prefix: []const u8, byte: u8, ok: bool }{
        .{ .schema = max3, .prefix = "\"abc", .byte = '\\', .ok = false },
        .{ .schema = max3, .prefix = "\"abc", .byte = '"', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\u00e9", .byte = '\\', .ok = false },
        .{ .schema = max3, .prefix = "\"ab\xc3\xa9", .byte = '\\', .ok = false },
        // One unit short, an escape still finishes.
        .{ .schema = max3, .prefix = "\"ab", .byte = '\\', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\", .byte = 'n', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\u00e", .byte = '9', .ok = true },
        .{ .schema = exactly3, .prefix = "\"ab", .byte = '"', .ok = false },
        .{ .schema = exactly3, .prefix = "\"ab\\n", .byte = '"', .ok = true },
    };
    for (cases) |c| {
        errdefer std.debug.print("prefix {s} byte {c}\n", .{ c.prefix, c.byte });
        var schema = try parseSchema(testing.allocator, c.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, c.prefix);
        const mask = try g.allowedBytes();
        try testing.expectEqual(c.ok, mask.contains(c.byte));
    }
}

test "grammar respects minItems and maxItems" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1]"));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "[1,2,3]");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1,2,3,4"));
    }
}

// The model keeps its own layout inside the root; outside it nothing is admitted.
test "grammar admits free whitespace inside the root value only" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for (" \t\n\r") |ws| try testing.expect(!(try g.allowedBytes()).contains(ws));
    try testing.expect(!try g.acceptByte('\n'));
    try feed(&g, "{\n  \"x\" : 42\n}");
    try testing.expect(g.isComplete());
    for (" \t\n\r") |ws| try testing.expect(!(try g.allowedBytes()).contains(ws));
    try testing.expect(!try g.acceptByte(' '));
}

test "grammar relaxes overlapping anyOf to any-json" {
    var schema = try parseSchema(testing.allocator,
        \\{"anyOf":[{"type":"integer"},{"type":"number"}]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[1,2,3]"); // an array — also accepted under "any"
    try testing.expect(g.isComplete());
}

test "allowedBytes initial returns object opener" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('{'));
    try testing.expect(!mask.contains('['));
    try testing.expect(!mask.contains('"'));
}

test "allowedBytes after { restricts to property prefixes" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    _ = try g.acceptByte('{');
    _ = try g.acceptByte('"');
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('n')); // start of "name"
    try testing.expect(mask.contains('a')); // start of "age"
    try testing.expect(!mask.contains('z'));
}

test "no comma after the last property when additionalProperties is false" {
    // The mask is the only thing standing between the model and off-schema
    // output, so a state it can enter must always have a legal next byte. With
    // every declared property seen and `additionalProperties:false`, a comma
    // leads to expect_key where NOTHING is legal — the mask comes back empty,
    // argmax over an all-(-inf) row picks id 0, and the resulting byte kills
    // the grammar (live: `"!__employee_id__"` spliced into an
    // otherwise conforming object once enforcement switched off).
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\",\"age\":1") |b| try testing.expect(try g.acceptByte(b));

    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('}'));
    try testing.expect(!mask.contains(','));
    try testing.expect(!try g.acceptByte(','));
}

test "comma still allowed while a property remains unseen" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\"") |b| try testing.expect(try g.acceptByte(b));

    const mask = try g.allowedBytes();
    try testing.expect(mask.contains(','));
    // `}` is not: `age` is required and still unseen.
    try testing.expect(!mask.contains('}'));
}

test "an array at maxItems admits `]` and no comma" {
    // A comma at maxItems leads where no item is legal: free whitespace runs
    // out after MAX_FREE_WS and the mask comes back empty.
    const tags =
        \\{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"},"maxItems":3}}}
    ;
    const pair =
        \\{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}
    ;
    const nested =
        \\{"type":"array","items":{"type":"array","items":{"type":"integer"},"maxItems":1},"maxItems":2}
    ;
    const cases = [_]struct { schema: []const u8, prefix: []const u8, comma: bool, close: bool }{
        .{ .schema = tags, .prefix = "{\"tags\":[\"a\",\"b\"", .comma = true, .close = true },
        .{ .schema = tags, .prefix = "{\"tags\":[\"a\",\"b\",\"c\"", .comma = false, .close = true },
        .{ .schema = pair, .prefix = "[1", .comma = true, .close = false },
        .{ .schema = pair, .prefix = "[1,2", .comma = false, .close = true },
        .{ .schema = nested, .prefix = "[[1", .comma = false, .close = true },
        .{ .schema = nested, .prefix = "[[1]", .comma = true, .close = true },
        .{ .schema = nested, .prefix = "[[1],[2]", .comma = false, .close = true },
    };
    for (cases) |c| {
        errdefer std.debug.print("prefix {s}\n", .{c.prefix});
        var schema = try parseSchema(testing.allocator, c.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, c.prefix);
        const mask = try g.allowedBytes();
        try testing.expectEqual(c.comma, mask.contains(','));
        try testing.expectEqual(c.close, mask.contains(']'));
    }
}

test "snapshot/restore roundtrip" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    _ = try g.acceptByte('{');
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);

    _ = try g.acceptByte('"');
    _ = try g.acceptByte('a');
    _ = try g.acceptByte('"');
    try g.restoreFrom(snap);

    // After restore we're back at expect_first_key_or_close. `"` is allowed
    // (start the required key); `}` is NOT allowed because required `a` is unseen.
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('"'));
    try testing.expect(!mask.contains('}'));
}

test "cruise-app-style nested schema parses sample response" {
    const src =
        \\{
        \\  "type":"object",
        \\  "properties":{
        \\    "blocks":{
        \\      "type":"array",
        \\      "items":{
        \\        "anyOf":[
        \\          {"type":"object","properties":{"type":{"enum":["text"]},"content":{"type":"string"}},"required":["type","content"],"additionalProperties":false}
        \\        ]
        \\      }
        \\    }
        \\  },
        \\  "required":["blocks"],
        \\  "additionalProperties":false
        \\}
    ;
    var schema = try parseSchema(testing.allocator, src);
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"blocks\":[{\"type\":\"text\",\"content\":\"hi\"}]}");
    try testing.expect(g.isComplete());
}

// A masked model whose real argmax is off-schema falls back to whitespace,
// which the grammar admitted forever; the bar is that a free-whitespace run
// ends and structure is forced.
test "free whitespace is capped so a masked model cannot idle forever" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expect(try g.acceptByte('{'));
    var i: usize = 0;
    while (i < MAX_FREE_WS) : (i += 1) try testing.expect(try g.acceptByte('\n'));
    try testing.expect(!try g.acceptByte('\n'));
    const capped = try g.allowedBytes();
    try testing.expect(!capped.contains(' '));
    try testing.expect(capped.contains('"'));

    // A snapshot carries the run; a structural byte resets it.
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    try feed(&g, "\"x\":");
    try testing.expect(try g.acceptByte(' '));
    try g.restoreFrom(snap);
    try testing.expect(!try g.acceptByte(' '));

    try feed(&g, "\"x\":1}");
    try testing.expect(g.isComplete());
}

test "grammar enforces a $ref into $defs like the inlined schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["facts"],
        \\ "properties":{"facts":{"type":"array","items":{"$ref":"#/$defs/Fact"}}},
        \\ "$defs":{"Fact":{"type":"object","additionalProperties":false,"required":["kind"],
        \\   "properties":{"kind":{"enum":["fact"]}}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"facts\":[{\"kind\":\"fact\"}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"facts\":[false"));
}

test "grammar enforces a recursive $ref at every depth" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["name"],
        \\ "properties":{"name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#"}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"name\":\"a\",\"children\":[{\"name\":\"b\",\"children\":[{\"name\":\"c\"}]}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"name\":\"a\",\"children\":[{\"x"));
}

test "every value of an enum past 64 entries can be generated" {
    const a = testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(a);
    try src.appendSlice(a, "{\"enum\":[");
    for (0..200) |i| try src.print(a, "{s}\"v{d}\"", .{ if (i > 0) "," else "", i });
    try src.appendSlice(a, "]}");
    var schema = try parseSchema(a, src.items);
    defer schema.deinit();

    var buf: [8]u8 = undefined;
    for (0..200) |i| {
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        try feed(&g, try std.fmt.bufPrint(&buf, "\"v{d}\"", .{i}));
        try testing.expect(g.isComplete());
    }
    var g = try Grammar.init(a, &schema);
    defer g.deinit();
    try testing.expectError(error.GrammarRejected, feed(&g, "\"v200\""));
}

test "properties past the 64th are generated, named once and required, per nested object" {
    const a = testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(a);
    try src.appendSlice(a, "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"p199\"],\"properties\":{\"p000\":{\"$ref\":\"#\"}");
    for (1..200) |i| try src.print(a, ",\"p{d:0>3}\":{{\"type\":\"integer\"}}", .{i});
    try src.appendSlice(a, "}}");
    var schema = try parseSchema(a, src.items);
    defer schema.deinit();

    var g = try Grammar.init(a, &schema);
    defer g.deinit();
    // The nested object names p100 and p199 afresh.
    try feed(&g, "{\"p100\":1,\"p000\":{\"p100\":2,\"p199\":3}");
    try testing.expect(!try g.acceptByte('}')); // the outer p199 is required and unseen
    try feed(&g, ",\"p10");
    try testing.expectError(error.GrammarRejected, feed(&g, "0")); // the outer p100 is taken
    try feed(&g, "1\":4,\"p199\":5}");
    try testing.expect(g.isComplete());
}

test "a value whose schema names no type accepts any object" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","required":["meta"],"properties":{"meta":{"description":"free-form"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"meta\":{\"k\":[1,{\"x\":null}]}}");
    try testing.expect(g.isComplete());
}

test "maxLength counts characters and never cuts one" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":3}");
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "\"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\"");
        try testing.expect(g.isComplete());
    }
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"ab\xe6");
    // Inside the third character only the bytes that finish it are left.
    var mask = try g.allowedBytes();
    try testing.expect(mask.contains(0x97));
    for ("\"\\cx\xe6") |b| try testing.expect(!mask.contains(b));
    try feed(&g, "\x97\xa5");
    mask = try g.allowedBytes();
    try testing.expect(mask.contains('"'));
    for ("x\\\x97\xe6") |b| try testing.expect(!mask.contains(b));
}

test "an object that declares no properties accepts any keys" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"meta":{"type":"object"},"none":{"type":"object","additionalProperties":false},"empty":{"type":"object","properties":{}}},"required":["meta","none","empty"]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"meta\":{\"a\":1},\"none\":{");
    try testing.expectError(error.GrammarRejected, feed(&g, "\"a\""));
    var declared_empty = try Grammar.init(testing.allocator, &schema);
    defer declared_empty.deinit();
    // `"properties":{}` says there are none.
    try feed(&declared_empty, "{\"meta\":{},\"none\":{},\"empty\":{");
    try testing.expectError(error.GrammarRejected, feed(&declared_empty, "\"a\""));
    var closed = try Grammar.init(testing.allocator, &schema);
    defer closed.deinit();
    // The object that declares properties stays strict.
    try testing.expectError(error.GrammarRejected, feed(&closed, "{\"other\""));
}

test "bounded closed objects reserve the last key for required properties" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"boolean"}},"required":["b"],"minProperties":1,"maxProperties":1,"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"");
    const mask = try g.allowedBytes();
    try testing.expect(!mask.contains('a'));
    try testing.expect(mask.contains('b'));
    try feed(&g, "b\":true");
    try testing.expect(!(try g.allowedBytes()).contains(','));
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "closed object with a lower bound cannot close early" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"boolean"}},"minProperties":2,"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"a\":true");
    try testing.expect(!(try g.allowedBytes()).contains('}'));
    try feed(&g, ",\"b\":false}");
    try testing.expect(g.isComplete());
}

test "closed empty object cannot start a key" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{");
    try testing.expect(!(try g.allowedBytes()).contains('"'));
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "disjoint union masks types and preserves nested constraints" {
    for ([_][]const u8{
        \\{"anyOf":[{"type":"null"},{"type":"object","properties":{"item":{"type":["array","string"],"minItems":1,"minLength":1,"items":{"type":"integer"}}},"required":["item"],"additionalProperties":false}]}
        ,
        \\{"oneOf":[{"type":"null"},{"type":"object","properties":{"item":{"type":["array","string"],"minItems":1,"minLength":1,"items":{"type":"integer"}}},"required":["item"],"additionalProperties":false}]}
        ,
    }) |raw| {
        var schema = try parseSchema(testing.allocator, raw);
        defer schema.deinit();
        for ([_][]const u8{ "null", "{\"item\":[1]}", "{\"item\":\"x\"}" }) |value| {
            var g = try Grammar.init(testing.allocator, &schema);
            defer g.deinit();
            try feed(&g, value);
            try testing.expect(g.isComplete());
        }
        for ([_][]const u8{ "[]", "{\"item\":[]}", "{\"item\":\"\"}", "{\"item\":[true]}" }) |value| {
            var g = try Grammar.init(testing.allocator, &schema);
            defer g.deinit();
            try testing.expectError(error.GrammarRejected, feed(&g, value));
        }
    }
}

test "impossible object alternatives are masked while viable alternatives keep their types" {
    const cases = [_]struct { schema: []const u8, value: []const u8 }{
        .{
            .schema =
            \\{"type":["null","object"],"properties":{},"additionalProperties":false,"minProperties":1}
            ,
            .value = "null",
        },
        .{
            .schema =
            \\{"anyOf":[{"type":"object","additionalProperties":false,"minProperties":1},{"type":"boolean"},{"type":"array","minItems":1,"items":{"type":"integer"}}]}
            ,
            .value = "[1]",
        },
        .{
            .schema =
            \\{"oneOf":[{"type":"object","additionalProperties":false,"minProperties":1},{"type":"boolean"}]}
            ,
            .value = "true",
        },
    };
    for (cases) |case| {
        var schema = try parseSchema(testing.allocator, case.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expect(!(try g.allowedBytes()).contains('{'));
        try testing.expect(!(try g.allowedBytes()).contains('"'));
        try feed(&g, case.value);
        try testing.expect(g.isComplete());
    }
}

test "an impossible optional property cannot consume a closed object's key budget" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"minProperties":1,"properties":{
        \\ "bad":{"type":"object","additionalProperties":false,"minProperties":1},
        \\ "ok":{"type":"boolean"}}}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{");
    try testing.expect(!try g.acceptByte('}'));
    try feed(&g, "\"");
    try testing.expect(!try g.acceptByte('b'));
    try feed(&g, "ok\":true");
    try testing.expect(!(try g.allowedBytes()).contains(','));
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "an impossible open-object property cannot be emitted as an extra key" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":true,"properties":{"bad":{"type":"object","additionalProperties":false,"minProperties":1}}}
    );
    defer schema.deinit();
    for ([_][]const u8{ "{\"bad", "{\"\\u0062ad" }) |key| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, key);
        try testing.expect(!(try g.allowedBytes()).contains('"'));
        try feed(&g, "-extra\":true}");
        try testing.expect(g.isComplete());
    }
}

test "a forbidden open-object key can still diverge at capacity" {
    const capacity = max_free_key_bytes;
    const name: [capacity]u8 = @splat('b');
    const raw = try std.fmt.allocPrint(testing.allocator,
        \\{{"type":"object","additionalProperties":true,"properties":{{"{s}":{{"type":"object","additionalProperties":false,"minProperties":1}}}}}}
    , .{&name});
    defer testing.allocator.free(raw);
    var schema = try parseSchema(testing.allocator, raw);
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"");
    try feed(&g, name[0 .. capacity - 1]);
    try feed(&g, "b");
    const mask = try g.allowedBytes();
    try testing.expect(!mask.contains('"'));
    try testing.expect(mask.contains('x'));
    try feed(&g, "x\":true}");
    try testing.expect(g.isComplete());
}

test "an array with impossible items can only be empty" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"object","additionalProperties":false,"minProperties":1}}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[");
    try testing.expect(!(try g.allowedBytes()).contains('{'));
    try feed(&g, "]");
    try testing.expect(g.isComplete());
}

test "pruning across shared recursive refs preserves viable values at every depth" {
    var schema = try parseSchema(testing.allocator,
        \\{"$defs":{"Choice":{"anyOf":[{"type":"object","additionalProperties":false,"minProperties":1},{"type":"null"}]}},
        \\ "type":"object","additionalProperties":false,"required":["a","b"],
        \\ "properties":{"a":{"$ref":"#/$defs/Choice"},"b":{"$ref":"#/$defs/Choice"},"child":{"$ref":"#"}}}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"a\":");
    try testing.expect(!try g.acceptByte('{'));
    try feed(&g, "null,\"b\":");
    try testing.expect(!try g.acceptByte('{'));
    try feed(&g, "null,\"child\":{\"a\":null,\"b\":null}}");
    try testing.expect(g.isComplete());
}

test "impossible alternatives cannot open a value" {
    for ([_]struct { schema: []const u8, opener: u8 }{
        .{ .schema = "{\"type\":[\"null\",\"array\"],\"minItems\":1,\"items\":{\"enum\":[]}}", .opener = '[' },
        .{
            .schema =
            \\{"$defs":{"R":{"type":"object","properties":{"x":{"$ref":"#/$defs/R"}},"required":["x"]}},
            \\ "anyOf":[{"type":"null"},{"$ref":"#/$defs/R"}]}
            ,
            .opener = '{',
        },
        .{ .schema = "{\"type\":[\"null\",\"string\"],\"minLength\":1,\"maxLength\":0}", .opener = '"' },
        .{ .schema = "{\"type\":[\"null\",\"array\"],\"minItems\":1,\"maxItems\":0}", .opener = '[' },
        .{ .schema = "{\"anyOf\":[{\"type\":\"string\",\"minLength\":3,\"maxLength\":1},{\"type\":\"null\"}]}", .opener = '"' },
        .{ .schema = "{\"oneOf\":[{\"type\":\"array\",\"minItems\":3,\"maxItems\":1},{\"type\":\"null\"}]}", .opener = '[' },
    }) |case| {
        var schema = try parseSchema(testing.allocator, case.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expect(!(try g.allowedBytes()).contains(case.opener));
        try feed(&g, "null");
        try testing.expect(g.isComplete());
    }
}

test "closed property masks accept every prefix of each valid escape spelling" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":["null","object"],"properties":{"a\"\\/é😀\n":{"type":"boolean"}},"additionalProperties":false,"minProperties":1}
    );
    defer schema.deinit();
    for ([_][]const u8{
        \\{"a\"\\\/é😀\n":true}
        ,
        \\{"a\u0022\u005C/\u00E9\uD83d\uDE00\u000a":false}
        ,
        \\{"a\"\\/\u00e9\uD83D\uDe00\n":true}
        ,
    }) |value| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        for (value) |byte| {
            try testing.expect((try g.allowedBytes()).contains(byte));
            try testing.expect(try g.acceptByte(byte));
        }
        try testing.expect(g.isComplete());
    }
}

test "closed property masks reject malformed or mismatched escape prefixes" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a\"b":{"type":"boolean"},"a😀":{"type":"boolean"},"aé":{"type":"boolean"}},"additionalProperties":false,"minProperties":1}
    );
    defer schema.deinit();
    for ([_]struct { prefix: []const u8, bad: u8, good: u8 }{
        .{ .prefix = "{\"a\\", .bad = 'q', .good = '"' },
        .{ .prefix = "{\"a\\u", .bad = 'z', .good = 'D' },
        .{ .prefix = "{\"a\\u00", .bad = 'f', .good = '2' },
        .{ .prefix = "{\"a\\uD", .bad = 'E', .good = '8' },
        .{ .prefix = "{\"a\\uD83D", .bad = '"', .good = '\\' },
        .{ .prefix = "{\"a\\uD83D\\uD", .bad = '8', .good = 'E' },
        .{ .prefix = "{\"a\xf0", .bad = 0x80, .good = 0x9f },
    }) |case| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, case.prefix);
        const mask = try g.allowedBytes();
        try testing.expect(!mask.contains(case.bad));
        try testing.expect(mask.contains(case.good));
        try testing.expect(!try g.acceptByte(case.bad));
        try testing.expect(try g.acceptByte(case.good));
    }
}

test "escaped open keys resolve to their declared schemas" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a\"b":{"type":"boolean"}},"required":["a\"b"],"additionalProperties":true}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"a\\u0022b\":");
    try testing.expect(!try g.acceptByte('0'));
    try feed(&g, "true,\"extra\\\"key\":null}");
    try testing.expect(g.isComplete());
}

test "escaped aliases cannot repeat a closed property" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"boolean"}},"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"\\u0061\":true,\"\\u006");
    const mask = try g.allowedBytes();
    try testing.expect(!mask.contains('1'));
    try testing.expect(mask.contains('2'));
    try feed(&g, "2\":false}");
    try testing.expect(g.isComplete());
}

test "string length bounds count raw and surrogate-escaped scalars alike" {
    var max_one = try parseSchema(testing.allocator, "{\"type\":[\"null\",\"string\"],\"maxLength\":1}");
    defer max_one.deinit();
    var min_two = try parseSchema(testing.allocator, "{\"type\":[\"null\",\"string\"],\"minLength\":2}");
    defer min_two.deinit();

    for ([_][]const u8{ "\"😀", "\"\\uD83D\\uDE00" }) |prefix| {
        var short = try Grammar.init(testing.allocator, &max_one);
        defer short.deinit();
        try feed(&short, prefix);
        const full = try short.allowedBytes();
        try testing.expect(full.contains('"'));
        try testing.expect(!full.contains('\\'));
        try testing.expect(!full.contains('x'));
        try feed(&short, "\"");
        try testing.expect(short.isComplete());

        var long = try Grammar.init(testing.allocator, &min_two);
        defer long.deinit();
        try feed(&long, prefix);
        try testing.expect(!(try long.allowedBytes()).contains('"'));
        try testing.expect(!try long.acceptByte('"'));
        try feed(&long, "x\"");
        try testing.expect(long.isComplete());
    }
}

test "string masks wait for a complete scalar and require legal continuations" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":1}");
    defer schema.deinit();
    for ([_]struct { prefix: []const u8, rejected: []const u8, accepted: u8 }{
        .{ .prefix = "\"", .rejected = "\x80\xc0\xf5", .accepted = '\\' },
        .{ .prefix = "\"\\", .rejected = "qx", .accepted = 'u' },
        .{ .prefix = "\"\\uD", .rejected = "cF", .accepted = '8' },
        .{ .prefix = "\"\\uD83D", .rejected = "\"x", .accepted = '\\' },
        .{ .prefix = "\"\\uD83D\\", .rejected = "\"n", .accepted = 'u' },
        .{ .prefix = "\"\\uD83D\\uD", .rejected = "8B", .accepted = 'E' },
        .{ .prefix = "\"\\uD83D\\uDE0", .rejected = "\"G", .accepted = '0' },
        .{ .prefix = "\"\xf0", .rejected = "\"\\\x8f", .accepted = 0x9f },
        .{ .prefix = "\"\xed", .rejected = "\"\xa0", .accepted = 0x9f },
        .{ .prefix = "\"\xf4", .rejected = "\x90x", .accepted = 0x8f },
    }) |case| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, case.prefix);
        const mask = try g.allowedBytes();
        for (case.rejected) |byte| {
            try testing.expect(!mask.contains(byte));
            try testing.expect(!try g.acceptByte(byte));
        }
        try testing.expect(mask.contains(case.accepted));
        try testing.expect(try g.acceptByte(case.accepted));
    }
}
