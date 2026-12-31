//! JSON Schema → internal IR for grammar-constrained decoding.
//!
//! Supports the "common" subset:
//!   * type (single string or array, incl. null/integer/number/string/boolean/object/array)
//!   * properties / required / additionalProperties, and minProperties / maxProperties for closed objects
//!   * items (homogeneous array)
//!   * anyOf / oneOf (treated identically for grammar purposes)
//!   * enum / const (treated as a 1-element enum)
//!   * minLength / maxLength
//!   * minItems / maxItems
//!   * minimum / maximum / exclusiveMinimum / exclusiveMaximum
//!   * pattern: accepted, never enforced (the model reads it in the prompt)
//!   * $ref to a local JSON pointer (`#`, `#/$defs/Name`, `#/definitions/Name`),
//!     recursive refs included; any other ref stays `any`
//!
//! Strict OpenAI mode: when `additionalProperties` is unspecified, it defaults to `false`, except
//! for an object with no `properties` at all, which takes any.
//!
//! A `Schema` owns an arena allocator; freeing the schema frees every node, string
//! and property name in one shot.

const std = @import("std");

pub const Kind = enum {
    any,
    null_,
    boolean,
    integer,
    number,
    string,
    array,
    object,
    enum_,
    any_of,
};

pub const Property = struct {
    name: []const u8,
    schema: *const Node,
    required: bool,
};

pub const Node = struct {
    kind: Kind,
    impossible: bool = false,

    // string
    str_min_len: ?u32 = null,
    str_max_len: ?u32 = null,

    // number / integer
    num_min: ?f64 = null,
    num_max: ?f64 = null,
    num_excl_min: ?f64 = null,
    num_excl_max: ?f64 = null,

    // array
    arr_items: ?*const Node = null,
    arr_min_items: ?u32 = null,
    arr_max_items: ?u32 = null,

    // object
    obj_properties: []const Property = &.{}, // sorted alphabetically by name
    obj_additional: bool = false,
    obj_min_properties: u32 = 0,
    obj_max_properties: u32 = std.math.maxInt(u32),
    obj_required_count: u32 = 0,

    // enum / const
    enum_values: []const EnumValue = &.{}, // sorted by `json`

    // any_of (and one_of)
    any_of_options: []const *const Node = &.{},
};

/// A single enum/const value rendered as canonical JSON text.
/// Keeping the textual form lets the grammar prefix-match incrementally.
pub const EnumValue = struct {
    /// Canonical JSON encoding, e.g. `"text"`, `42`, `true`, `null`, `{"a":1}`.
    json: []const u8,
};

pub const Schema = struct {
    arena: std.heap.ArenaAllocator,
    root: *const Node,

    pub fn deinit(self: *Schema) void {
        self.arena.deinit();
    }
};

pub const ParseError = error{
    InvalidSchema,
    UnsupportedConstruct,
    OutOfMemory,
};

/// Parse a `std.json.Value` into a `Schema`. The returned schema owns its memory.
pub fn parse(gpa: std.mem.Allocator, value: std.json.Value) ParseError!Schema {
    var schema: Schema = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .root = undefined,
    };
    errdefer schema.arena.deinit();

    var ctx: Ctx = .{ .arena = schema.arena.allocator(), .root = value };
    // The root is the `#` ref, so a recursive ref back to it lands on this node.
    schema.root = try parseRef(&ctx, "#");
    if (ctx.needs_viability_check) try excludeImpossibleBranches(gpa, ctx.arena, schema.root);
    return schema;
}

const Ctx = struct {
    arena: std.mem.Allocator,
    root: std.json.Value,
    refs: std.StringHashMapUnmanaged(*Node) = .empty,
    needs_viability_check: bool = false,
};

/// Only contradictions and recursive references need a viability check. Waiting until
/// refs are resolved keeps a recursive placeholder from counting as an option.
fn excludeImpossibleBranches(gpa: std.mem.Allocator, arena: std.mem.Allocator, root: *const Node) ParseError!void {
    var nodes: std.ArrayList(*Node) = .empty;
    defer nodes.deinit(gpa);
    var visited: std.AutoHashMapUnmanaged(*const Node, void) = .empty;
    defer visited.deinit(gpa);
    try enqueueNode(gpa, &nodes, &visited, root);
    var i: usize = 0;
    while (i < nodes.items.len) : (i += 1) {
        const node = nodes.items[i];
        node.impossible = true;
        switch (node.kind) {
            .array => if (node.arr_items) |child| try enqueueNode(gpa, &nodes, &visited, child),
            .object => for (node.obj_properties) |prop| try enqueueNode(gpa, &nodes, &visited, prop.schema),
            .any_of => for (node.any_of_options) |option| try enqueueNode(gpa, &nodes, &visited, option),
            else => {},
        }
    }

    // A recursive branch earns viability when it can reach a finite value.
    var changed = true;
    while (changed) {
        changed = false;
        var j = nodes.items.len;
        while (j > 0) {
            j -= 1;
            const node = nodes.items[j];
            if (!node.impossible or !hasValue(node)) continue;
            node.impossible = false;
            changed = true;
        }
    }
    if (root.impossible) return error.InvalidSchema;

    for (nodes.items) |node| {
        if (node.impossible) continue;
        switch (node.kind) {
            .array => if (node.arr_items) |child| {
                if (child.impossible) node.arr_max_items = 0;
            },
            .object => {
                if (node.obj_additional) continue;
                var viable: u32 = 0;
                for (node.obj_properties) |prop| viable += @intFromBool(!prop.schema.impossible);
                node.obj_max_properties = @min(node.obj_max_properties, viable);
            },
            .any_of => {
                var viable: usize = 0;
                for (node.any_of_options) |option| viable += @intFromBool(!option.impossible);
                if (viable == node.any_of_options.len) continue;
                // Ref slots can share an options slice.
                const options = try arena.alloc(*const Node, viable);
                var j: usize = 0;
                for (node.any_of_options) |option| {
                    if (option.impossible) continue;
                    options[j] = option;
                    j += 1;
                }
                node.any_of_options = options;
            },
            else => {},
        }
    }
    // A single surviving branch needs no union fallback. Viable single-option
    // chains cannot cycle: they had to reach a finite value above.
    for (nodes.items) |node| {
        if (node.impossible or node.kind != .any_of or node.any_of_options.len != 1) continue;
        var target = node.any_of_options[0];
        while (target.kind == .any_of and target.any_of_options.len == 1) target = target.any_of_options[0];
        node.* = target.*;
    }
}

fn enqueueNode(
    gpa: std.mem.Allocator,
    nodes: *std.ArrayList(*Node),
    visited: *std.AutoHashMapUnmanaged(*const Node, void),
    node: *const Node,
) std.mem.Allocator.Error!void {
    const entry = try visited.getOrPut(gpa, node);
    if (!entry.found_existing) try nodes.append(gpa, @constCast(node));
}

fn hasValue(node: *const Node) bool {
    switch (node.kind) {
        .enum_ => return node.enum_values.len != 0,
        .string => return !contradictoryBounds(node.str_min_len, node.str_max_len),
        .array => {
            const min = node.arr_min_items orelse 0;
            if (contradictoryBounds(node.arr_min_items, node.arr_max_items)) return false;
            return min == 0 or (node.arr_items == null or !node.arr_items.?.impossible);
        },
        .object => {
            if (node.obj_min_properties > node.obj_max_properties or
                node.obj_required_count > node.obj_max_properties) return false;
            var viable: usize = 0;
            var viable_required: usize = 0;
            for (node.obj_properties) |prop| {
                if (!prop.schema.impossible) {
                    viable += 1;
                    viable_required += @intFromBool(prop.required);
                } else if (prop.required) return false;
            }
            return viable_required == node.obj_required_count and
                (node.obj_additional or viable >= node.obj_min_properties);
        },
        .any_of => {
            for (node.any_of_options) |option| if (!option.impossible) return true;
            return false;
        },
        else => return true,
    }
}

/// The slot is memoised before its target parses, so a recursive ref points
/// back at it; the grammar only follows a child when it descends into it.
fn parseRef(ctx: *Ctx, ref: []const u8) ParseError!*const Node {
    if (ctx.refs.get(ref)) |slot| {
        // A reference to an unfinished slot may have no finite expansion.
        if (slot.impossible) ctx.needs_viability_check = true;
        return slot;
    }
    var target = resolvePointer(ctx.root, ref) orelse return anyLeaf(ctx.arena);
    var hops: u8 = 0;
    while (target == .object) : (hops += 1) {
        const next = target.object.get("$ref") orelse break;
        if (next != .string) break;
        if (hops == 16) return anyLeaf(ctx.arena); // a ref chain that never reaches a schema
        target = resolvePointer(ctx.root, next.string) orelse return anyLeaf(ctx.arena);
    }
    const slot = try ctx.arena.create(Node);
    slot.* = .{ .kind = .any, .impossible = true };
    try ctx.refs.put(ctx.arena, ref, slot);
    slot.* = (try parseNode(ctx, target)).*;
    return slot;
}

/// A local JSON pointer into the root's objects; anything else is unresolved.
fn resolvePointer(root: std.json.Value, ref: []const u8) ?std.json.Value {
    if (ref.len == 0 or ref[0] != '#') return null;
    var node = root;
    var it = std.mem.tokenizeScalar(u8, ref[1..], '/');
    while (it.next()) |escaped| {
        var buf: [256]u8 = undefined;
        var len: usize = 0;
        var i: usize = 0;
        while (i < escaped.len) : (i += 1) {
            if (len == buf.len) return null;
            buf[len] = escaped[i];
            if (escaped[i] == '~' and i + 1 < escaped.len and (escaped[i + 1] == '0' or escaped[i + 1] == '1')) {
                buf[len] = if (escaped[i + 1] == '1') '/' else '~';
                i += 1;
            }
            len += 1;
        }
        if (node != .object) return null;
        node = node.object.get(buf[0..len]) orelse return null;
    }
    return node;
}

fn anyLeaf(arena: std.mem.Allocator) ParseError!*const Node {
    const node = try arena.create(Node);
    node.* = .{ .kind = .any };
    return node;
}

fn parseNode(ctx: *Ctx, value: std.json.Value) ParseError!*const Node {
    const arena = ctx.arena;
    if (value != .object) {
        // Boolean schema: `true` (any), `false` (none — we don't model "none").
        if (value == .bool) return anyLeaf(arena);
        return error.InvalidSchema;
    }
    const obj = value.object;

    if (obj.get("$ref")) |r| {
        if (r == .string) return parseRef(ctx, r.string);
    }

    // anyOf / oneOf — branching schemas. Both compile to a Kind.any_of node.
    if (obj.get("anyOf")) |v| return try parseAnyOf(ctx, v);
    if (obj.get("oneOf")) |v| return try parseAnyOf(ctx, v);

    // enum / const — one or more allowed literal values.
    if (obj.get("const")) |v| {
        const node = try arena.create(Node);
        node.* = .{
            .kind = .enum_,
            .enum_values = try makeEnumValues(arena, &.{v}),
        };
        return node;
    }
    if (obj.get("enum")) |v| {
        if (v != .array) return error.InvalidSchema;
        if (v.array.items.len == 0) ctx.needs_viability_check = true;
        const node = try arena.create(Node);
        node.* = .{
            .kind = .enum_,
            .enum_values = try makeEnumValues(arena, v.array.items),
        };
        return node;
    }

    // type — may be a string or an array of strings. Array form compiles to anyOf.
    const type_val = obj.get("type") orelse {
        // Unspecified type — treat as `any`. Consumers will allow any JSON value.
        return anyLeaf(arena);
    };

    if (type_val == .array) {
        if (type_val.array.items.len == 0) return error.InvalidSchema;
        var options = try arena.alloc(*const Node, type_val.array.items.len);
        for (type_val.array.items, 0..) |t, i| {
            if (t != .string) return error.InvalidSchema;
            for (type_val.array.items[0..i]) |prev| {
                if (std.mem.eql(u8, prev.string, t.string)) return error.InvalidSchema;
            }
            options[i] = try parseSingleType(ctx, obj, t.string);
        }
        const node = try arena.create(Node);
        node.* = .{ .kind = .any_of, .any_of_options = options };
        return node;
    }
    if (type_val != .string) return error.InvalidSchema;
    return try parseSingleType(ctx, obj, type_val.string);
}

fn parseAnyOf(ctx: *Ctx, v: std.json.Value) ParseError!*const Node {
    if (v != .array) return error.InvalidSchema;
    if (v.array.items.len == 0) return error.InvalidSchema;
    var options = try ctx.arena.alloc(*const Node, v.array.items.len);
    for (v.array.items, 0..) |item, i| {
        options[i] = try parseNode(ctx, item);
    }
    const node = try ctx.arena.create(Node);
    node.* = .{ .kind = .any_of, .any_of_options = options };
    return node;
}

fn parseSingleType(ctx: *Ctx, obj: std.json.ObjectMap, t: []const u8) ParseError!*const Node {
    const arena = ctx.arena;
    const node = try arena.create(Node);

    if (std.mem.eql(u8, t, "null")) {
        node.* = .{ .kind = .null_ };
    } else if (std.mem.eql(u8, t, "boolean")) {
        node.* = .{ .kind = .boolean };
    } else if (std.mem.eql(u8, t, "integer")) {
        node.* = .{
            .kind = .integer,
            .num_min = readF64(obj, "minimum"),
            .num_max = readF64(obj, "maximum"),
            .num_excl_min = readF64(obj, "exclusiveMinimum"),
            .num_excl_max = readF64(obj, "exclusiveMaximum"),
        };
    } else if (std.mem.eql(u8, t, "number")) {
        node.* = .{
            .kind = .number,
            .num_min = readF64(obj, "minimum"),
            .num_max = readF64(obj, "maximum"),
            .num_excl_min = readF64(obj, "exclusiveMinimum"),
            .num_excl_max = readF64(obj, "exclusiveMaximum"),
        };
    } else if (std.mem.eql(u8, t, "string")) {
        node.* = .{
            .kind = .string,
            .str_min_len = readU32(obj, "minLength"),
            .str_max_len = readU32(obj, "maxLength"),
        };
    } else if (std.mem.eql(u8, t, "array")) {
        var items_node: ?*const Node = null;
        if (obj.get("items")) |iv| {
            // Tuple form (`items: [a, b]`) is not in our subset.
            if (iv == .array) return error.UnsupportedConstruct;
            items_node = try parseNode(ctx, iv);
        }
        node.* = .{
            .kind = .array,
            .arr_items = items_node,
            .arr_min_items = readU32(obj, "minItems"),
            .arr_max_items = readU32(obj, "maxItems"),
        };
    } else if (std.mem.eql(u8, t, "object")) {
        const properties = obj.get("properties");
        // additionalProperties defaults to `false` (OpenAI strict semantics). A bare
        // `{"type":"object"}` is the exception: closed, it could only ever be `{}`.
        var additional = properties == null;
        if (obj.get("additionalProperties")) |ap| {
            // `additionalProperties: <schema>` would constrain extra keys; we don't
            // model that yet, so treat any non-bool form as "allow any extra".
            additional = ap != .bool or ap.bool;
        }
        var required: std.StringHashMapUnmanaged(void) = .empty;
        if (properties != null or !additional) {
            if (obj.get("required")) |r| {
                if (r != .array) return error.InvalidSchema;
                for (r.array.items) |item| {
                    if (item != .string) return error.InvalidSchema;
                    try required.put(arena, item.string, {});
                }
            }
        }
        const props = if (properties) |pv| try parseProperties(ctx, pv, required) else &[_]Property{};
        var declared_required: u32 = 0;
        for (props) |prop| declared_required += @intFromBool(prop.required);
        // A closed branch cannot supply a required name outside its properties.
        const required_count: u32 = if (additional) declared_required else @intCast(required.count());
        const min = if (additional) 0 else (try propertyBound(obj, "minProperties")) orelse 0;
        const max = if (additional) std.math.maxInt(u32) else (try propertyBound(obj, "maxProperties")) orelse std.math.maxInt(u32);
        if (min > max or min > props.len or required_count > max or
            required_count != declared_required) ctx.needs_viability_check = true;
        node.* = .{
            .kind = .object,
            .obj_properties = props,
            .obj_additional = additional,
            .obj_min_properties = min,
            .obj_max_properties = max,
            .obj_required_count = required_count,
        };
    } else {
        return error.UnsupportedConstruct;
    }

    ctx.needs_viability_check = ctx.needs_viability_check or switch (node.kind) {
        .string => contradictoryBounds(node.str_min_len, node.str_max_len),
        .array => contradictoryBounds(node.arr_min_items, node.arr_max_items),
        else => false,
    };
    return node;
}

fn contradictoryBounds(min: ?u32, max: ?u32) bool {
    return (min orelse 0) > (max orelse std.math.maxInt(u32));
}

fn parseProperties(
    ctx: *Ctx,
    properties: std.json.Value,
    required: std.StringHashMapUnmanaged(void),
) ParseError![]Property {
    const arena = ctx.arena;
    if (properties != .object) return error.InvalidSchema;
    const map = properties.object;

    var props = try arena.alloc(Property, map.count());
    var i: usize = 0;
    var it = map.iterator();
    while (it.next()) |entry| : (i += 1) {
        const name_owned = try arena.dupe(u8, entry.key_ptr.*);
        const child = try parseNode(ctx, entry.value_ptr.*);
        props[i] = .{
            .name = name_owned,
            .schema = child,
            .required = required.contains(name_owned),
        };
    }
    // Sort alphabetically — keeps prefix-matching deterministic regardless of
    // the JSON parser's internal map order.
    std.mem.sort(Property, props, {}, lessThanProperty);
    return props;
}

fn lessThanProperty(_: void, a: Property, b: Property) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

fn lessThanEnumValue(_: void, a: EnumValue, b: EnumValue) bool {
    return std.mem.lessThan(u8, a.json, b.json);
}

fn makeEnumValues(arena: std.mem.Allocator, items: []const std.json.Value) ParseError![]EnumValue {
    var out = try arena.alloc(EnumValue, items.len);
    for (items, 0..) |v, i| {
        out[i] = .{ .json = try canonicalJson(arena, v) };
    }
    std.mem.sort(EnumValue, out, {}, lessThanEnumValue);
    return out;
}

/// Render a `std.json.Value` to canonical JSON text (no extraneous whitespace).
/// Used so the grammar can prefix-match against allowed enum/const literals byte-by-byte.
fn canonicalJson(arena: std.mem.Allocator, value: std.json.Value) ParseError![]const u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(arena);
    try writeCanonical(arena, &buf, value);
    return try buf.toOwnedSlice(arena);
}

fn writeCanonical(arena: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), value: std.json.Value) ParseError!void {
    switch (value) {
        .null => try buf.appendSlice(arena, "null"),
        .bool => |b| try buf.appendSlice(arena, if (b) "true" else "false"),
        .integer => |i| {
            try buf.print(arena, "{d}", .{i});
        },
        .number_string => |s| try buf.appendSlice(arena, s),
        .float => |f| {
            try buf.print(arena, "{d}", .{f});
        },
        .string => |s| try writeJsonString(arena, buf, s),
        .array => |arr| {
            try buf.append(arena, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try buf.append(arena, ',');
                try writeCanonical(arena, buf, item);
            }
            try buf.append(arena, ']');
        },
        .object => |o| {
            try buf.append(arena, '{');
            // Sorted keys for deterministic output
            var keys = arena.alloc([]const u8, o.count()) catch return error.OutOfMemory;
            defer arena.free(keys);
            var it = o.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) keys[i] = entry.key_ptr.*;
            std.mem.sort([]const u8, keys, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            for (keys, 0..) |k, j| {
                if (j > 0) try buf.append(arena, ',');
                try writeJsonString(arena, buf, k);
                try buf.append(arena, ':');
                try writeCanonical(arena, buf, o.get(k).?);
            }
            try buf.append(arena, '}');
        },
    }
}

fn writeJsonString(arena: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), s: []const u8) ParseError!void {
    try buf.append(arena, '"');
    for (s) |c| {
        switch (c) {
            '"' => try buf.appendSlice(arena, "\\\""),
            '\\' => try buf.appendSlice(arena, "\\\\"),
            '\n' => try buf.appendSlice(arena, "\\n"),
            '\r' => try buf.appendSlice(arena, "\\r"),
            '\t' => try buf.appendSlice(arena, "\\t"),
            0...8, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const n = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{c}) catch unreachable;
                try buf.appendSlice(arena, n);
            },
            else => try buf.append(arena, c),
        }
    }
    try buf.append(arena, '"');
}

fn propertyBound(obj: std.json.ObjectMap, key: []const u8) ParseError!?u32 {
    const bound = readF64(obj, key) orelse return if (obj.contains(key)) error.InvalidSchema else null;
    if (bound < 0 or @trunc(bound) != bound) return error.InvalidSchema;
    // Above the key-count limit a minimum is impossible and a maximum imposes no restriction.
    return @intFromFloat(@min(bound, std.math.maxInt(u32)));
}

fn readU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i < 0) null else @intCast(i),
        else => null,
    };
}

fn readF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseStr(gpa: std.mem.Allocator, src: []const u8) !Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return parse(gpa, v.value);
}

test "parse simple object schema with required" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.object, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.obj_properties.len);
    try testing.expectEqualStrings("name", s.root.obj_properties[0].name);
    try testing.expect(s.root.obj_properties[0].required);
    try testing.expectEqual(Kind.string, s.root.obj_properties[0].schema.kind);
    try testing.expect(!s.root.obj_additional);
}

test "additionalProperties defaults to false (OpenAI strict)" {
    var s = try parseStr(testing.allocator, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}");
    defer s.deinit();
    try testing.expect(!s.root.obj_additional);
}

test "additionalProperties:true is honored" {
    var s = try parseStr(testing.allocator, "{\"type\":\"object\",\"additionalProperties\":true}");
    defer s.deinit();
    try testing.expect(s.root.obj_additional);
}

test "anyOf becomes any_of node" {
    var s = try parseStr(testing.allocator,
        \\{"anyOf":[{"type":"string"},{"type":"null"}]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any_of, s.root.kind);
    try testing.expectEqual(@as(usize, 2), s.root.any_of_options.len);
    try testing.expectEqual(Kind.string, s.root.any_of_options[0].kind);
    try testing.expectEqual(Kind.null_, s.root.any_of_options[1].kind);
}

test "type names must be unique even when their JSON values overlap" {
    try testing.expectError(error.InvalidSchema, parseStr(testing.allocator, "{\"type\":[\"object\",\"null\",\"object\"]}"));
    try testing.expectError(error.UnsupportedConstruct, parseStr(testing.allocator, "{\"type\":[\"null\",\"unknown\"]}"));
    var s = try parseStr(testing.allocator, "{\"type\":[\"number\",\"integer\"]}");
    defer s.deinit();
    try testing.expectEqual(Kind.number, s.root.any_of_options[0].kind);
    try testing.expectEqual(Kind.integer, s.root.any_of_options[1].kind);
}

test "type as array compiles to any_of" {
    try testing.expectError(error.InvalidSchema, parseStr(testing.allocator, "{\"type\":[]}"));
    var s = try parseStr(testing.allocator,
        \\{"type":["string","null"]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any_of, s.root.kind);
    try testing.expectEqual(@as(usize, 2), s.root.any_of_options.len);
}

test "enum values render to canonical JSON" {
    var s = try parseStr(testing.allocator,
        \\{"enum":["text","cruise_cards",42,true,null]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.enum_, s.root.kind);
    try testing.expectEqual(@as(usize, 5), s.root.enum_values.len);
    try testing.expectEqualStrings("\"cruise_cards\"", s.root.enum_values[0].json);
    try testing.expectEqualStrings("\"text\"", s.root.enum_values[1].json);
    try testing.expectEqualStrings("42", s.root.enum_values[2].json);
    try testing.expectEqualStrings("null", s.root.enum_values[3].json);
    try testing.expectEqualStrings("true", s.root.enum_values[4].json);
}

test "const collapses to single-element enum" {
    var s = try parseStr(testing.allocator, "{\"const\":\"hello\"}");
    defer s.deinit();
    try testing.expectEqual(Kind.enum_, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.enum_values.len);
    try testing.expectEqualStrings("\"hello\"", s.root.enum_values[0].json);
}

test "string constraints are captured" {
    var s = try parseStr(testing.allocator,
        \\{"type":"string","minLength":2,"maxLength":10}
    );
    defer s.deinit();
    try testing.expectEqual(@as(?u32, 2), s.root.str_min_len);
    try testing.expectEqual(@as(?u32, 10), s.root.str_max_len);
}

test "number constraints are captured" {
    var s = try parseStr(testing.allocator,
        \\{"type":"number","minimum":0,"exclusiveMaximum":1}
    );
    defer s.deinit();
    try testing.expectEqual(@as(?f64, 0), s.root.num_min);
    try testing.expectEqual(@as(?f64, 1), s.root.num_excl_max);
}

test "array with items schema" {
    var s = try parseStr(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.array, s.root.kind);
    try testing.expect(s.root.arr_items != null);
    try testing.expectEqual(Kind.integer, s.root.arr_items.?.kind);
    try testing.expectEqual(@as(?u32, 1), s.root.arr_min_items);
    try testing.expectEqual(@as(?u32, 3), s.root.arr_max_items);
}

test "properties are sorted alphabetically" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"number"},"m":{"type":"boolean"}}}
    );
    defer s.deinit();
    try testing.expectEqual(@as(usize, 3), s.root.obj_properties.len);
    try testing.expectEqualStrings("a", s.root.obj_properties[0].name);
    try testing.expectEqualStrings("m", s.root.obj_properties[1].name);
    try testing.expectEqualStrings("z", s.root.obj_properties[2].name);
}

test "nested cruise-app-style schema" {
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
    var s = try parseStr(testing.allocator, src);
    defer s.deinit();
    try testing.expectEqual(Kind.object, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.obj_properties.len);
    const blocks = s.root.obj_properties[0].schema;
    try testing.expectEqual(Kind.array, blocks.kind);
    const item = blocks.arr_items.?;
    try testing.expectEqual(Kind.any_of, item.kind);
    try testing.expectEqual(@as(usize, 1), item.any_of_options.len);
    const text_opt = item.any_of_options[0];
    try testing.expectEqual(Kind.object, text_opt.kind);
    // Type discriminator should be an enum
    var found_type = false;
    for (text_opt.obj_properties) |p| {
        if (std.mem.eql(u8, p.name, "type")) {
            found_type = true;
            try testing.expectEqual(Kind.enum_, p.schema.kind);
            try testing.expectEqualStrings("\"text\"", p.schema.enum_values[0].json);
        }
    }
    try testing.expect(found_type);
}

test "boolean schema true => any" {
    const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, "true", .{});
    defer v.deinit();
    var s = try parse(testing.allocator, v.value);
    defer s.deinit();
    try testing.expectEqual(Kind.any, s.root.kind);
}

test "unsupported tuple-form items returns error" {
    const result = parseStr(testing.allocator,
        \\{"type":"array","items":[{"type":"string"},{"type":"number"}]}
    );
    try testing.expectError(error.UnsupportedConstruct, result);
}

test "$ref resolves through $defs and definitions; a recursive ref points back at its target" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{
        \\  "a":{"$ref":"#/$defs/A"},"b":{"$ref":"#/definitions/B"},"self":{"$ref":"#"},
        \\  "remote":{"$ref":"https://example.com/x.json"}},
        \\ "$defs":{"A":{"type":"string"}},"definitions":{"B":{"type":"integer"}}}
    );
    defer s.deinit();
    const props = s.root.obj_properties; // sorted: a, b, remote, self
    try testing.expectEqual(Kind.string, props[0].schema.kind);
    try testing.expectEqual(Kind.integer, props[1].schema.kind);
    try testing.expectEqual(Kind.any, props[2].schema.kind);
    try testing.expectEqual(s.root, props[3].schema);
}

test "a $ref pointer reads ~0 and ~1 and keeps any other ~ literally" {
    var s = try parseStr(testing.allocator,
        \\{"properties":{"a":{"$ref":"#/$defs/x~1y"},"b":{"$ref":"#/$defs/x~0y"},"c":{"$ref":"#/$defs/x~2y"}},"type":"object",
        \\ "$defs":{"x/y":{"type":"string"},"x~y":{"type":"integer"},"x~2y":{"type":"boolean"}}}
    );
    defer s.deinit();
    const props = s.root.obj_properties;
    try testing.expectEqual(Kind.string, props[0].schema.kind);
    try testing.expectEqual(Kind.integer, props[1].schema.kind);
    try testing.expectEqual(Kind.boolean, props[2].schema.kind);
}

test "a $ref chain that never reaches a schema relaxes to any" {
    var s = try parseStr(testing.allocator,
        \\{"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any, s.root.kind);
}

test "a pattern the regex engine cannot compile is not a rejection" {
    var s = try parseStr(testing.allocator, "{\"type\":\"string\",\"pattern\":\"^(?!x).*$\"}");
    defer s.deinit();
    try testing.expectEqual(Kind.string, s.root.kind);
}
