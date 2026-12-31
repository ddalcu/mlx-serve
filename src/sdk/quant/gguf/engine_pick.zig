//! Minimal GGUF header reader: the KV pairs at the top of a `.gguf`, without materializing tensors. It reads
//! `general.architecture`, `split.count`, `<arch>.context_length` (the trained window an engine opens) and the
//! `<arch>.` dimensions a GGUF row reports.
//!
//! Why we don't reuse libllama's metadata API: `llama_model_load_from_file`
//! rejects unknown architectures BEFORE metadata becomes readable. A
//! purpose-built reader keeps the read cheap and side-effect free.

const std = @import("std");

/// The engine beside MLX that serves a GGUF; a `?Engine` of null leaves it to the header (`--mlx-gguf` may claim it).
pub const Engine = enum { llama };

/// Routing decision for a GGUF entry resolved at preload time: the actual `.gguf` file (owned by the connection
/// thread, freed after the load completes; the engines copy what they keep) and which embedded engine serves it.
pub const Route = struct {
    path: []const u8,
    engine: Engine,
};

pub const Info = struct {
    /// Owned dupe of `general.architecture` value; null if the key was
    /// absent or not a string.
    architecture: ?[]u8 = null,
    /// `split.count`: shards of a split GGUF (gguf-split / convert --split-max-size).
    /// Writers put it after every other key, so the whole KV section is walked.
    split_count: u32 = 1,
    /// `<arch>.context_length`: the window the checkpoint was trained for; 0 when absent.
    context_length: u32 = 0,
    /// `<arch>.` dimensions, each 0 when absent or per-layer (an array).
    block_count: u32 = 0,
    embedding_length: u32 = 0,
    head_count: u32 = 0,
    head_count_kv: u32 = 0,
    key_length: u32 = 0,
    key_length_swa: u32 = 0,
    /// `attention.head_count_kv` when it is per layer (`head_count_kv` is 0 then).
    head_count_kv_layers: []const u32 = &.{},
    /// `attention.sliding_window_pattern`: 1 marks a sliding layer, `key_length_swa` wide.
    swa_layers: []const u32 = &.{},
    /// `attention.shared_kv_layers`: the last layers read an earlier layer's KV and hold none.
    shared_kv_layers: u32 = 0,

    /// Values one cell holds on one side (K or V), over the layers llama.cpp allocates a KV for.
    pub fn kvValuesPerCell(self: *const Info) u64 {
        const full: u64 = if (self.key_length > 0) self.key_length else self.headDim();
        const scalar_heads = if (self.head_count_kv > 0) self.head_count_kv else self.head_count;
        var values: u64 = 0;
        for (0..@min(self.block_count -| self.shared_kv_layers, MAX_LAYERS)) |il| {
            const heads = if (self.head_count_kv_layers.len == 0) scalar_heads else if (il < self.head_count_kv_layers.len) self.head_count_kv_layers[il] else 0;
            const sliding = il < self.swa_layers.len and self.swa_layers[il] != 0;
            values +|= @as(u64, heads) *| if (sliding and self.key_length_swa > 0) self.key_length_swa else full;
        }
        return values;
    }

    /// The head width as llama.cpp derives it: `key_length` (0 when the sliding layers' differs), else
    /// `embedding_length / head_count`.
    pub fn headDim(self: *const Info) u32 {
        if (self.key_length > 0) return if (self.key_length_swa == 0 or self.key_length_swa == self.key_length) self.key_length else 0;
        return if (self.head_count > 0) self.embedding_length / self.head_count else 0;
    }

    pub fn deinit(self: *Info, allocator: std.mem.Allocator) void {
        if (self.architecture) |a| allocator.free(a);
        allocator.free(self.head_count_kv_layers);
        allocator.free(self.swa_layers);
        self.* = .{};
    }
};

pub const Error = error{
    BadMagic,
    UnsupportedVersion,
    UnsupportedType,
    Truncated,
    KeyTooLong,
} || std.mem.Allocator.Error;

// GGUF value types — kept private to this file.
const TY_U8: u32 = 0;
const TY_I8: u32 = 1;
const TY_U16: u32 = 2;
const TY_I16: u32 = 3;
const TY_U32: u32 = 4;
const TY_I32: u32 = 5;
const TY_F32: u32 = 6;
const TY_BOOL: u32 = 7;
const TY_STRING: u32 = 8;
const TY_ARRAY: u32 = 9;
const TY_U64: u32 = 10;
const TY_I64: u32 = 11;
const TY_F64: u32 = 12;

// Defensive caps. A key over 1 KiB or a value-string over 16 MiB indicates
// a malformed file (or a malicious one); GGUFs in the wild have keys under
// 100 bytes and string values under a few KiB. Vocab arrays go through a
// separate path that doesn't materialize anything.
const MAX_KEY_LEN: u64 = 1024;
const MAX_STR_VALUE_LEN: u64 = 16 * 1024 * 1024;
const MAX_LAYERS = 4096;

/// The `<arch>.` scalars `Info` keeps: field, key after the arch.
const arch_scalars = .{
    .{ "context_length", "context_length" },
    .{ "block_count", "block_count" },
    .{ "embedding_length", "embedding_length" },
    .{ "head_count", "attention.head_count" },
    .{ "head_count_kv", "attention.head_count_kv" },
    .{ "key_length", "attention.key_length" },
    .{ "key_length_swa", "attention.key_length_swa" },
    .{ "shared_kv_layers", "attention.shared_kv_layers" },
};

/// `<arch>.<suffix>`, never a sub-namespace's (`<arch>.vision.<suffix>`).
fn isArchKey(key: []const u8, suffix: []const u8) bool {
    const dot = std.mem.indexOfScalar(u8, key, '.') orelse return false;
    return std.mem.eql(u8, key[dot + 1 ..], suffix);
}

/// Stream-parse metadata.
pub fn parseInfo(allocator: std.mem.Allocator, reader: *std.Io.Reader) Error!Info {
    var info: Info = .{};
    errdefer info.deinit(allocator);

    // Magic + version + counts.
    const magic = takeBytes(reader, 4) catch return error.Truncated;
    if (!std.mem.eql(u8, magic, "GGUF")) return error.BadMagic;
    const version = takeIntT(reader, u32) catch return error.Truncated;
    if (version < 2 or version > 3) return error.UnsupportedVersion;
    _ = takeIntT(reader, u64) catch return error.Truncated; // tensor_count
    const kv_count = takeIntT(reader, u64) catch return error.Truncated;

    var i: u64 = 0;
    while (i < kv_count) : (i += 1) {
        // Key. Match first, then advance: the next take invalidates the slice.
        const key_len = takeIntT(reader, u64) catch return error.Truncated;
        if (key_len > MAX_KEY_LEN) return error.KeyTooLong;
        const key_buf = takeBytes(reader, @intCast(key_len)) catch return error.Truncated;
        const is_arch = std.mem.eql(u8, key_buf, "general.architecture");
        const is_split_count = std.mem.eql(u8, key_buf, "split.count");
        var scalar: ?*u32 = null;
        inline for (arch_scalars) |f| {
            if (isArchKey(key_buf, f[1])) scalar = &@field(info, f[0]);
        }
        var layers: ?*[]const u32 = null;
        if (isArchKey(key_buf, "attention.head_count_kv")) layers = &info.head_count_kv_layers;
        if (isArchKey(key_buf, "attention.sliding_window_pattern")) layers = &info.swa_layers;

        const value_type = takeIntT(reader, u32) catch return error.Truncated;

        if (is_arch and value_type == TY_STRING) {
            const v_len = takeIntT(reader, u64) catch return error.Truncated;
            if (v_len > MAX_STR_VALUE_LEN) return error.Truncated;
            const v_buf = takeBytes(reader, @intCast(v_len)) catch return error.Truncated;
            const owned = try allocator.dupe(u8, v_buf);
            if (info.architecture) |old| allocator.free(old);
            info.architecture = owned;
        } else if (is_split_count and isNumeric(value_type)) {
            info.split_count = @intFromFloat(std.math.clamp(try takeNumeric(reader, value_type), 1, std.math.maxInt(u32)));
        } else if (scalar != null and isNumeric(value_type)) {
            scalar.?.* = @intFromFloat(std.math.clamp(try takeNumeric(reader, value_type), 0, std.math.maxInt(u32)));
        } else if (layers != null and value_type == TY_ARRAY) {
            const per_layer = try takeLayers(allocator, reader);
            allocator.free(layers.?.*);
            layers.?.* = per_layer;
        } else {
            try skipValue(reader, value_type);
        }
    }
    return info;
}

/// True when the header names a pooling type (`<arch>.pooling_type` > 0), llama.cpp's
/// mark of an embedding or reranker model: no engine here generates text from one.
/// Stops at the first `tokenizer.` key; converters write the arch keys before it.
pub fn declaresPooling(r: *std.Io.Reader) Error!bool {
    const magic = takeBytes(r, 4) catch return error.Truncated;
    if (!std.mem.eql(u8, magic, "GGUF")) return error.BadMagic;
    const version = takeIntT(r, u32) catch return error.Truncated;
    if (version < 2 or version > 3) return error.UnsupportedVersion;
    _ = takeIntT(r, u64) catch return error.Truncated; // tensor_count
    const kv_count = takeIntT(r, u64) catch return error.Truncated;
    var i: u64 = 0;
    while (i < kv_count) : (i += 1) {
        const key_len = takeIntT(r, u64) catch return error.Truncated;
        if (key_len > MAX_KEY_LEN) return error.KeyTooLong;
        const key = takeBytes(r, @intCast(key_len)) catch return error.Truncated;
        if (std.mem.startsWith(u8, key, "tokenizer.")) return false;
        const is_pooling = std.mem.endsWith(u8, key, ".pooling_type");
        const value_type = takeIntT(r, u32) catch return error.Truncated;
        if (is_pooling and isNumeric(value_type)) return (try takeNumeric(r, value_type)) > 0;
        try skipValue(r, value_type);
    }
    return false;
}

/// `declaresPooling` for `sub_path` under `dir`; false when it cannot be read.
pub fn fileDeclaresPooling(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) bool {
    var file = dir.openFile(io, sub_path, .{}) catch return false;
    defer file.close(io);
    var rbuf: [16 * 1024]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    return declaresPooling(&rs.interface) catch false;
}

/// What one file's header says of being a language model or an MTP draft head. `trunk`: it lists block 0, as a model that
/// carries its own head does. `head`: it marks block 0 `nextn`, or its arch is an `-assistant`, a drafter with blocks of
/// its own. `neither`: a head that numbers its blocks past the trunk's, or one shard of a set. A header cut short
/// after a mark is an error, not a head.
pub const BlockZero = enum { neither, trunk, head };

pub fn blockZero(r: *std.Io.Reader) Error!BlockZero {
    const magic = takeBytes(r, 4) catch return error.Truncated;
    if (!std.mem.eql(u8, magic, "GGUF")) return error.BadMagic;
    const version = takeIntT(r, u32) catch return error.Truncated;
    if (version < 2 or version > 3) return error.UnsupportedVersion;
    const tensor_count = takeIntT(r, u64) catch return error.Truncated;
    const kv_count = takeIntT(r, u64) catch return error.Truncated;
    var found: BlockZero = .neither;
    for (0..kv_count) |_| {
        const key_len = takeIntT(r, u64) catch return error.Truncated;
        if (key_len > MAX_KEY_LEN) return error.KeyTooLong;
        const is_arch = std.mem.eql(u8, takeBytes(r, @intCast(key_len)) catch return error.Truncated, "general.architecture");
        const value_type = takeIntT(r, u32) catch return error.Truncated;
        if (is_arch and value_type == TY_STRING) {
            const len = takeIntT(r, u64) catch return error.Truncated;
            if (len > MAX_KEY_LEN) return error.KeyTooLong;
            if (std.mem.endsWith(u8, takeBytes(r, @intCast(len)) catch return error.Truncated, "-assistant")) found = .head;
        } else try skipValue(r, value_type);
    }
    for (0..tensor_count) |_| {
        const name_len = takeIntT(r, u64) catch return error.Truncated;
        if (name_len > MAX_KEY_LEN) return error.KeyTooLong;
        const name = takeBytes(r, @intCast(name_len)) catch return error.Truncated;
        if (std.mem.startsWith(u8, name, "blk.0.")) {
            if (std.mem.startsWith(u8, name["blk.0.".len..], "nextn.")) found = .head;
            if (found == .neither) found = .trunk;
        }
        const n_dims = takeIntT(r, u32) catch return error.Truncated;
        r.discardAll64(@as(u64, n_dims) * 8 + 4 + 8) catch return error.Truncated; // dims, type, offset
    }
    return found;
}

/// `blockZero` for `sub_path` under `dir`.
pub fn fileBlockZero(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) !BlockZero {
    var file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);
    var rbuf: [16 * 1024]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    return blockZero(&rs.interface);
}

/// Open the GGUF file and parse Info via the file's buffered reader.
/// Caller owns the returned Info (call `.deinit(allocator)`).
pub fn readFromFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Info {
    var file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var rbuf: [16 * 1024]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    return parseInfo(allocator, &rs.interface);
}

// ── private ──

fn isNumeric(ty: u32) bool {
    return switch (ty) {
        TY_U8, TY_I8, TY_U16, TY_I16, TY_U32, TY_I32, TY_F32, TY_U64, TY_I64, TY_F64 => true,
        else => false,
    };
}

fn fixedTypeSize(ty: u32) ?u64 {
    return switch (ty) {
        TY_U8, TY_I8, TY_BOOL => 1,
        TY_U16, TY_I16 => 2,
        TY_U32, TY_I32, TY_F32 => 4,
        TY_U64, TY_I64, TY_F64 => 8,
        else => null,
    };
}

/// Integer value of a numeric KV as f64 (floats pass through; the callers
/// only compare against zero).
fn takeNumeric(r: *std.Io.Reader, ty: u32) Error!f64 {
    return switch (ty) {
        TY_U8 => @floatFromInt(takeIntT(r, u8) catch return error.Truncated),
        TY_I8 => @floatFromInt(takeIntT(r, i8) catch return error.Truncated),
        TY_U16 => @floatFromInt(takeIntT(r, u16) catch return error.Truncated),
        TY_I16 => @floatFromInt(takeIntT(r, i16) catch return error.Truncated),
        TY_U32 => @floatFromInt(takeIntT(r, u32) catch return error.Truncated),
        TY_I32 => @floatFromInt(takeIntT(r, i32) catch return error.Truncated),
        TY_U64 => @floatFromInt(takeIntT(r, u64) catch return error.Truncated),
        TY_I64 => @floatFromInt(takeIntT(r, i64) catch return error.Truncated),
        TY_F32 => @as(f32, @bitCast(takeIntT(r, u32) catch return error.Truncated)),
        TY_F64 => @as(f64, @bitCast(takeIntT(r, u64) catch return error.Truncated)),
        else => error.UnsupportedType,
    };
}

/// A per-layer array of numbers or bools.
fn takeLayers(allocator: std.mem.Allocator, r: *std.Io.Reader) Error![]u32 {
    const inner = takeIntT(r, u32) catch return error.Truncated;
    const count = takeIntT(r, u64) catch return error.Truncated;
    if (count > MAX_LAYERS) return error.Truncated;
    const out = try allocator.alloc(u32, @intCast(count));
    errdefer allocator.free(out);
    for (out) |*v| v.* = if (inner == TY_BOOL)
        takeIntT(r, u8) catch return error.Truncated
    else
        @intFromFloat(std.math.clamp(try takeNumeric(r, inner), 0, std.math.maxInt(u32)));
    return out;
}

fn skipValue(r: *std.Io.Reader, ty: u32) Error!void {
    if (fixedTypeSize(ty)) |n| {
        r.discardAll64(n) catch return error.Truncated;
        return;
    }
    switch (ty) {
        TY_STRING => {
            const n = takeIntT(r, u64) catch return error.Truncated;
            r.discardAll64(n) catch return error.Truncated;
        },
        TY_ARRAY => {
            const inner_ty = takeIntT(r, u32) catch return error.Truncated;
            const inner_count = takeIntT(r, u64) catch return error.Truncated;
            if (fixedTypeSize(inner_ty)) |sz| {
                // count * sz could overflow u64 in theory; fail-safe.
                const total = std.math.mul(u64, inner_count, sz) catch return error.Truncated;
                r.discardAll64(total) catch return error.Truncated;
            } else if (inner_ty == TY_STRING) {
                var k: u64 = 0;
                while (k < inner_count) : (k += 1) {
                    const sl = takeIntT(r, u64) catch return error.Truncated;
                    r.discardAll64(sl) catch return error.Truncated;
                }
            } else if (inner_ty == TY_ARRAY) {
                var k: u64 = 0;
                while (k < inner_count) : (k += 1) try skipValue(r, TY_ARRAY);
            } else {
                return error.UnsupportedType;
            }
        },
        else => return error.UnsupportedType,
    }
}

// Reader-method wrappers that translate the std error set into our Error.
// `takeArray(n)` would want a comptime n; we use `take(n)` for runtime n
// then convert to a slice.
fn takeBytes(r: *std.Io.Reader, n: usize) ![]const u8 {
    return r.take(n);
}

fn takeIntT(r: *std.Io.Reader, comptime T: type) !T {
    return r.takeInt(T, .little);
}

// ── tests ──

const testing = std.testing;

pub const Value = union(enum) {
    str: []const u8,
    u32_v: u32,
    u64_v: u64,
    f32_v: f32,
    str_array: []const []const u8,
    u32_array: []const u32,
    bool_array: []const bool,
};

pub const KV = struct { key: []const u8, value: Value };

fn appendU32(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var tmp: [4]u8 = undefined;
    std.mem.writeInt(u32, &tmp, v, .little);
    try buf.appendSlice(allocator, &tmp);
}

fn appendU64(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
    var tmp: [8]u8 = undefined;
    std.mem.writeInt(u64, &tmp, v, .little);
    try buf.appendSlice(allocator, &tmp);
}

fn appendStr(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try appendU64(buf, allocator, s.len);
    try buf.appendSlice(allocator, s);
}

pub const TensorInfo = struct { name: []const u8, ggml_type: u32, dims: []const u64 = &.{ 640, 2560 }, offset: u64 = 0 };

/// Build a minimal but valid GGUF v3 header from a KV list, with no tensors.
pub fn buildHeader(allocator: std.mem.Allocator, kvs: []const KV) ![]u8 {
    return buildHeaderWithTensors(allocator, kvs, &.{});
}

/// GGUF v3 header followed by tensor infos; no tensor data.
pub fn buildHeaderWithTensors(allocator: std.mem.Allocator, kvs: []const KV, tensors: []const TensorInfo) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.appendSlice(allocator, "GGUF");
    try appendU32(&buf, allocator, 3); // version
    try appendU64(&buf, allocator, @intCast(tensors.len)); // tensor_count
    try appendU64(&buf, allocator, @intCast(kvs.len)); // kv_count
    for (kvs) |kv| {
        try appendStr(&buf, allocator, kv.key);
        switch (kv.value) {
            .str => |s| {
                try appendU32(&buf, allocator, TY_STRING);
                try appendStr(&buf, allocator, s);
            },
            .u32_v => |v| {
                try appendU32(&buf, allocator, TY_U32);
                try appendU32(&buf, allocator, v);
            },
            .u64_v => |v| {
                try appendU32(&buf, allocator, TY_U64);
                try appendU64(&buf, allocator, v);
            },
            .f32_v => |v| {
                try appendU32(&buf, allocator, TY_F32);
                try appendU32(&buf, allocator, @bitCast(v));
            },
            .str_array => |arr| {
                try appendU32(&buf, allocator, TY_ARRAY);
                try appendU32(&buf, allocator, TY_STRING);
                try appendU64(&buf, allocator, arr.len);
                for (arr) |s| try appendStr(&buf, allocator, s);
            },
            .u32_array => |arr| {
                try appendU32(&buf, allocator, TY_ARRAY);
                try appendU32(&buf, allocator, TY_U32);
                try appendU64(&buf, allocator, arr.len);
                for (arr) |v| try appendU32(&buf, allocator, v);
            },
            .bool_array => |arr| {
                try appendU32(&buf, allocator, TY_ARRAY);
                try appendU32(&buf, allocator, TY_BOOL);
                try appendU64(&buf, allocator, arr.len);
                for (arr) |v| try buf.append(allocator, @intFromBool(v));
            },
        }
    }
    for (tensors) |t| {
        try appendStr(&buf, allocator, t.name);
        try appendU32(&buf, allocator, @intCast(t.dims.len));
        for (t.dims) |dim| try appendU64(&buf, allocator, dim);
        try appendU32(&buf, allocator, t.ggml_type);
        try appendU64(&buf, allocator, t.offset);
    }
    return buf.toOwnedSlice(allocator);
}

fn parseBytes(allocator: std.mem.Allocator, bytes: []const u8) Error!Info {
    var r = std.Io.Reader.fixed(bytes);
    return parseInfo(allocator, &r);
}

test "parseInfo reads the architecture" {
    const bytes = try buildHeader(testing.allocator, &.{
        .{ .key = "general.architecture", .value = .{ .str = "llama" } },
    });
    defer testing.allocator.free(bytes);
    var info = try parseBytes(testing.allocator, bytes);
    defer info.deinit(testing.allocator);
    try testing.expectEqualStrings("llama", info.architecture.?);
}

test "the trained window is read from <arch>.context_length, not from a sub-namespace's key" {
    const bytes = try buildHeader(testing.allocator, &.{
        .{ .key = "general.architecture", .value = .{ .str = "glm-dsa" } },
        .{ .key = "glm-dsa.vision.context_length", .value = .{ .u32_v = 4096 } },
        .{ .key = "glm-dsa.context_length", .value = .{ .u64_v = 1048576 } },
    });
    defer testing.allocator.free(bytes);
    var info = try parseBytes(testing.allocator, bytes);
    defer info.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 1048576), info.context_length);

    const bare = try buildHeader(testing.allocator, &.{.{ .key = "general.architecture", .value = .{ .str = "glm-dsa" } }});
    defer testing.allocator.free(bare);
    var none = try parseBytes(testing.allocator, bare);
    defer none.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), none.context_length);
}

test "parseInfo reads the <arch>. dimensions: scalars, a per-layer array as 0, head_dim like llama.cpp" {
    // Bar: Gemma 4's sliding width differs (head_dim 0); without key_length it is embedding_length / head_count.
    const bytes = try buildHeader(testing.allocator, &.{
        .{ .key = "general.architecture", .value = .{ .str = "gemma4" } },
        .{ .key = "gemma4.block_count", .value = .{ .u32_v = 42 } },
        .{ .key = "gemma4.embedding_length", .value = .{ .u32_v = 2560 } },
        .{ .key = "gemma4.attention.head_count", .value = .{ .u32_v = 8 } },
        .{ .key = "gemma4.attention.head_count_kv", .value = .{ .u32_array = &.{ 2, 2, 1 } } },
        .{ .key = "gemma4.vision.attention.head_count", .value = .{ .u32_v = 16 } },
        .{ .key = "gemma4.attention.key_length", .value = .{ .u32_v = 512 } },
        .{ .key = "gemma4.attention.key_length_swa", .value = .{ .u32_v = 256 } },
    });
    defer testing.allocator.free(bytes);
    var info = try parseBytes(testing.allocator, bytes);
    defer info.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 42), info.block_count);
    try testing.expectEqual(@as(u32, 2560), info.embedding_length);
    try testing.expectEqual(@as(u32, 8), info.head_count);
    try testing.expectEqual(@as(u32, 0), info.head_count_kv);
    try testing.expectEqual(@as(u32, 0), info.headDim());
    info.key_length_swa = 512;
    try testing.expectEqual(@as(u32, 512), info.headDim());
    info.key_length = 0;
    try testing.expectEqual(@as(u32, 320), info.headDim());
}

test "parseInfo: split.count is read past the vocab's string array" {
    // Split writers put `split.count` after every other key, the vocab included.
    const tokens = [_][]const u8{ "<s>", "</s>" };
    for ([_][]const u8{ "qwen4exp", "deepseek4", "llama" }) |arch| {
        const bytes = try buildHeader(testing.allocator, &.{
            .{ .key = "general.architecture", .value = .{ .str = arch } },
            .{ .key = "tokenizer.ggml.tokens", .value = .{ .str_array = &tokens } },
            .{ .key = "split.no", .value = .{ .u32_v = 0 } },
            .{ .key = "split.count", .value = .{ .u32_v = 4 } },
        });
        defer testing.allocator.free(bytes);
        var info = try parseBytes(testing.allocator, bytes);
        defer info.deinit(testing.allocator);
        try testing.expectEqual(@as(u32, 4), info.split_count);
    }
}

test "parseInfo: bad magic → BadMagic" {
    const bytes = "NOPE\x03\x00\x00\x00" ++ @as([16]u8, @splat(0));
    try testing.expectError(error.BadMagic, parseBytes(testing.allocator, bytes));
}

test "parseInfo: unsupported version → UnsupportedVersion" {
    var bytes: [16]u8 = undefined;
    @memcpy(bytes[0..4], "GGUF");
    std.mem.writeInt(u32, bytes[4..8], 1, .little); // v1 — unsupported
    std.mem.writeInt(u64, bytes[8..16], 0, .little);
    // Truncated; we never get past version check.
    try testing.expectError(error.UnsupportedVersion, parseBytes(testing.allocator, &bytes));
}

test "parseInfo: truncated mid-KV → Truncated" {
    // Header announces 5 KVs but body is empty.
    var bytes: [24]u8 = undefined;
    @memcpy(bytes[0..4], "GGUF");
    std.mem.writeInt(u32, bytes[4..8], 3, .little);
    std.mem.writeInt(u64, bytes[8..16], 0, .little); // tensor_count
    std.mem.writeInt(u64, bytes[16..24], 5, .little); // kv_count
    try testing.expectError(error.Truncated, parseBytes(testing.allocator, &bytes));
}

test "declaresPooling: an embedding GGUF names a pooling type, a chat GGUF does not" {
    const cases = [_]struct { kvs: []const KV, want: bool }{
        .{ .kvs = &.{
            .{ .key = "general.architecture", .value = .{ .str = "gemma-embedding" } },
            .{ .key = "gemma-embedding.pooling_type", .value = .{ .u32_v = 1 } },
        }, .want = true },
        .{ .kvs = &.{
            .{ .key = "general.architecture", .value = .{ .str = "qwen35" } },
            .{ .key = "qwen35.block_count", .value = .{ .u32_v = 32 } },
            .{ .key = "tokenizer.ggml.model", .value = .{ .str = "gpt2" } },
        }, .want = false },
        .{ .kvs = &.{
            .{ .key = "general.architecture", .value = .{ .str = "llama" } },
            .{ .key = "llama.pooling_type", .value = .{ .u32_v = 0 } },
        }, .want = false },
    };
    for (cases) |c| {
        const bytes = try buildHeader(testing.allocator, c.kvs);
        defer testing.allocator.free(bytes);
        var r: std.Io.Reader = .fixed(bytes);
        try testing.expectEqual(c.want, try declaresPooling(&r));
    }
}
