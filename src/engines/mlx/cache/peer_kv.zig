//! Peer transfer of a prefix-cache entry whose state the engine owns (`KVCache` + hybrid SSM checkpoints) as the
//! named tensors of a `peer_wire` envelope: every layer's K/V cut to the length the entry restores, and on a hybrid
//! the checkpoints the match carries, the newest there. A plugin that owns its state (`ModuleBinding`) transfers through its own hooks instead.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const peer_wire = @import("peer_wire.zig");
const kv_quant = @import("kv_quant.zig");
const module_record = @import("ssd/module_record.zig");

const KVCache = transformer_mod.KVCache;
const SSMCheckpoint = transformer_mod.SSMCheckpoint;
const SSMCacheEntrySnapshot = transformer_mod.SSMCacheEntrySnapshot;

/// The plugin header of a KV envelope. `kv`: per layer `initialized, offset, base, keep, window`; `cps`: the hybrid's
/// checkpoints, ascending, the last at the entry's length, each with per layer whether it holds a conv and a
/// recurrent state (none without SSM layers).
const Header = struct {
    step: usize,
    kv: []const [5]u64,
    cps: []const Checkpoint,

    const Checkpoint = struct { pos: usize, ssm: []const [2]bool };
};

const kv_fields_dense = [_][]const u8{ "k", "v" };
const kv_fields_sym8 = [_][]const u8{ "k", "v", "ks", "vs" };
const kv_fields_affine = [_][]const u8{ "k", "v", "ks", "kb", "vs", "vb" };
const ssm_fields = [_][]const u8{ "conv", "state" };

fn kvFieldsFor(scheme: kv_quant.Scheme) []const []const u8 {
    return switch (scheme) {
        .off => &kv_fields_dense,
        .sym_i8 => &kv_fields_sym8,
        .affine => &kv_fields_affine,
    };
}

pub const Encoded = struct {
    arena: std.heap.ArenaAllocator,
    header: []const u8,
    tensors: []module_record.Tensor,
    /// Contiguous and evaluated, one per tensor; owned.
    arrays: []mlx.mlx_array,

    pub fn deinit(self: *Encoded) void {
        for (self.arrays) |a| _ = mlx.mlx_array_free(a);
        self.arena.deinit();
    }
};

fn wireDtype(d: mlx.mlx_dtype) ![]const u8 {
    for ([_][]const u8{ "BOOL", "U8", "I8", "U16", "I16", "F16", "BF16", "U32", "I32", "F32", "U64", "I64" }) |name| {
        if (peer_wire.lookupDtype(name).?.mlx_dtype == d) return name;
    }
    return error.UnsupportedDtype;
}

/// The entry `m` names, cut to `m.n`. `error.UnsupportedState`: a checkpoint carries state beside the GDN pair
/// (qwen4_exp's PLE window and QSA history), which this format does not hold.
pub fn encode(allocator: std.mem.Allocator, m: prefix_cache_mod.HotPrefixCache.KvExportMatch, s: mlx.mlx_stream) !Encoded {
    var out: Encoded = .{ .arena = .init(allocator), .header = "", .tensors = &.{}, .arrays = &.{} };
    errdefer out.deinit();
    const a = out.arena.allocator();

    var snap = try m.entry.snapshot.trimmedCopy(m.n, s);
    defer snap.deinit();

    var names: std.ArrayList([]const u8) = .empty;
    var arrays: std.ArrayList(mlx.mlx_array) = .empty;
    defer for (arrays.items[out.arrays.len..]) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const add = struct {
        fn f(al: std.mem.Allocator, ns: *std.ArrayList([]const u8), as: *std.ArrayList(mlx.mlx_array), name: []const u8, src: mlx.mlx_array, st: mlx.mlx_stream) !void {
            try ns.ensureUnusedCapacity(al, 1);
            try as.ensureUnusedCapacity(al, 1);
            var cont = mlx.mlx_array_new();
            mlx.check(mlx.mlx_contiguous(&cont, src, false, st)) catch |err| {
                _ = mlx.mlx_array_free(cont);
                return err;
            };
            as.appendAssumeCapacity(cont);
            ns.appendAssumeCapacity(name);
        }
    }.f;

    const kv_meta = try a.alloc([5]u64, snap.entries.len);
    for (snap.entries, kv_meta, 0..) |e, *meta, i| {
        meta.* = .{ @intFromBool(e.initialized), e.offset, e.base, e.keep, e.window };
        if (!e.initialized) continue;
        const fields = kvFieldsFor(snap.config.scheme);
        const parts = switch (snap.config.scheme) {
            .off => [_]mlx.mlx_array{ e.keys, e.values, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } },
            .sym_i8 => [_]mlx.mlx_array{ e.keys, e.values, e.keys_scales, e.values_scales, .{ .ctx = null }, .{ .ctx = null } },
            .affine => [_]mlx.mlx_array{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases },
        };
        for (parts[0..fields.len], fields) |arr, field| {
            try add(a, &names, &arrays, try std.fmt.allocPrint(a, "kv.{d}.{s}", .{ i, field }), arr, s);
        }
    }

    var cps_meta: std.ArrayList(Header.Checkpoint) = .empty;
    for (m.checkpoints) |*cp| {
        if (cp.layers.len == 0) continue; // a shed stub restores nothing
        const ssm_meta = try a.alloc([2]bool, cp.layers.len);
        for (cp.layers, ssm_meta, 0..) |l, *meta, i| {
            if (l.aux_state.ctx != null or l.qsa_pooled.ctx != null or l.ple_prev_valid) return error.UnsupportedState;
            meta.* = .{ l.initialized and l.conv_state.ctx != null, l.initialized and l.ssm_state.ctx != null };
            for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }, ssm_fields, meta.*) |arr, field, present| {
                if (present) try add(a, &names, &arrays, try std.fmt.allocPrint(a, "ssm.{d}.{d}.{s}", .{ cps_meta.items.len, i, field }), arr, s);
            }
        }
        try cps_meta.append(a, .{ .pos = cp.pos, .ssm = ssm_meta });
    }

    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrays.items) |arr| try mlx.check(mlx.mlx_vector_array_append_value(vec, arr));
    try mlx.check(mlx.mlx_eval(vec));
    if (mlx.errorPending()) return error.MlxError;

    const tensors = try a.alloc(module_record.Tensor, arrays.items.len);
    for (arrays.items, names.items, tensors) |arr, name, *t| {
        const dims = mlx.getShape(arr);
        const shape = try a.alloc(u64, dims.len);
        for (dims, shape) |d, *o| o.* = @intCast(d);
        t.* = .{ .name = name, .dtype = try wireDtype(mlx.mlx_array_dtype(arr)), .shape = shape, .bytes = @as(u64, mlx.mlx_array_size(arr)) * mlx.mlx_array_itemsize(arr) };
    }
    out.header = try std.json.Stringify.valueAlloc(a, Header{ .step = snap.step, .kv = kv_meta, .cps = cps_meta.items }, .{});
    out.tensors = tensors;
    out.arrays = try a.dupe(mlx.mlx_array, arrays.items);
    return out;
}

pub const Decoded = struct {
    cache: KVCache,
    /// A hybrid's checkpoints, ascending, the last at the entry's length; ownership passes to the commit.
    checkpoints: ?[]SSMCheckpoint,
};

/// `env` as a cache of `layers` layers (`hybrid`: with the checkpoints every SSM layer needs). Arrays copy the
/// payload; `allocator` must outlive the entry the commit makes of them. `error.BadEnvelope`: the header, names or
/// shapes do not describe such a cache.
pub fn decode(allocator: std.mem.Allocator, env: *const peer_wire.DecodedEnvelope, layers: usize, hybrid: bool) !Decoded {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const h = std.json.parseFromSliceLeaky(Header, scratch.allocator(), env.plugin_header, .{}) catch return error.BadEnvelope;
    const n = env.ids.len;
    if (h.step > n or h.kv.len != layers or (h.cps.len > 0) != hybrid) return error.BadEnvelope;
    for (h.cps, 0..) |cp, c| {
        const last = c + 1 == h.cps.len;
        if (cp.ssm.len != layers or cp.pos == 0 or (last and cp.pos != n) or (!last and cp.pos >= h.cps[c + 1].pos)) return error.BadEnvelope;
    }

    const used = try scratch.allocator().alloc(bool, env.tensors.len);
    @memset(used, false);
    const Take = struct {
        fn f(e: *const peer_wire.DecodedEnvelope, u: []bool, name: []const u8, rows: ?u64) !mlx.mlx_array {
            for (e.tensors, e.descriptors, u) |t, d, *seen| {
                if (!std.mem.eql(u8, t.name, name)) continue;
                if (seen.* or (rows != null and (t.shape.len != 4 or t.shape[2] != rows.?))) return error.BadEnvelope;
                seen.* = true;
                var c_shape: [8]c_int = undefined;
                for (t.shape, 0..) |dim, k| c_shape[k] = @intCast(dim);
                const slice = e.payload[@intCast(d.offset)..@intCast(d.end)];
                const arr = mlx.mlx_array_new_data(slice.ptr, &c_shape, @intCast(t.shape.len), d.mlx_dtype);
                if (arr.ctx == null) return error.MlxError;
                return arr;
            }
            return error.BadEnvelope;
        }
    }.f;

    var cache = try KVCache.initWithConfig(allocator, @intCast(layers), env.quant_config);
    errdefer cache.deinit();
    var name_buf: [32]u8 = undefined;
    for (cache.entries, h.kv, 0..) |*e, meta, i| {
        const init = meta[0] == 1;
        const offset, const base = .{ meta[1], meta[2] };
        if (meta[0] > 1 or (init and (offset == 0 or offset > n or base >= offset))) return error.BadEnvelope;
        e.initialized = init;
        e.offset = @intCast(offset);
        e.base = @intCast(base);
        e.keep = @intCast(meta[3]);
        e.window = @intCast(meta[4]);
        if (!init) continue;
        const fields = kvFieldsFor(env.quant_config.scheme);
        const slots = switch (env.quant_config.scheme) {
            .off => [_]*mlx.mlx_array{ &e.keys, &e.values, &e.keys_scales, &e.values_scales, &e.keys_biases, &e.values_biases },
            .sym_i8 => [_]*mlx.mlx_array{ &e.keys, &e.values, &e.keys_scales, &e.values_scales, &e.keys_biases, &e.values_biases },
            .affine => [_]*mlx.mlx_array{ &e.keys, &e.values, &e.keys_scales, &e.keys_biases, &e.values_scales, &e.values_biases },
        };
        for (slots[0..fields.len], fields) |slot, field| {
            slot.* = try Take(env, used, try std.fmt.bufPrint(&name_buf, "kv.{d}.{s}", .{ i, field }), offset - base);
        }
        if (env.quant_config.scheme == .sym_i8) {
            if (mlx.mlx_array_dtype(e.keys) != .uint32 or mlx.mlx_array_dtype(e.values) != .uint32 or
                mlx.mlx_array_dtype(e.keys_scales) != .float16 or mlx.mlx_array_dtype(e.values_scales) != .float16)
            {
                return error.BadEnvelope;
            }
            const gs: c_int = @intCast(env.quant_config.group_size);
            const k_dim = kv_quant.unpackedDim(mlx.getShape(e.keys)[3], 8);
            const v_dim = kv_quant.unpackedDim(mlx.getShape(e.values)[3], 8);
            if (k_dim <= 0 or v_dim <= 0 or @rem(k_dim, gs) != 0 or @rem(v_dim, gs) != 0 or
                mlx.getShape(e.keys_scales)[3] != @divExact(k_dim, gs) or
                mlx.getShape(e.values_scales)[3] != @divExact(v_dim, gs))
            {
                return error.BadEnvelope;
            }
        }
    }
    cache.step = h.step;

    var checkpoints: ?[]SSMCheckpoint = null;
    errdefer if (checkpoints) |cps| {
        for (cps) |*cp| cp.deinit(allocator);
        allocator.free(cps);
    };
    if (hybrid) {
        const cps = try allocator.alloc(SSMCheckpoint, h.cps.len);
        for (cps, h.cps) |*cp, meta| cp.* = .{ .pos = meta.pos, .layers = &.{} };
        checkpoints = cps;
        for (cps, h.cps, 0..) |*cp, meta, c| {
            cp.layers = try allocator.alloc(SSMCacheEntrySnapshot, layers);
            for (cp.layers) |*l| l.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
            for (cp.layers, meta.ssm, 0..) |*l, present, i| {
                if (present[0]) l.conv_state = try Take(env, used, try std.fmt.bufPrint(&name_buf, "ssm.{d}.{d}.conv", .{ c, i }), null);
                if (present[1]) l.ssm_state = try Take(env, used, try std.fmt.bufPrint(&name_buf, "ssm.{d}.{d}.state", .{ c, i }), null);
                l.initialized = present[0] or present[1];
            }
        }
    }
    for (used) |u| if (!u) return error.BadEnvelope;
    return .{ .cache = cache, .checkpoints = checkpoints };
}

test "peer kv decode: a header that does not describe this model or these tokens is a bad envelope" {
    const cases = [_][]const u8{
        "not json",
        \\{"step":0,"kv":[[0,0,0,0,0]],"cps":[]}
        , // one layer, the model has two
        \\{"step":5,"kv":[[0,0,0,0,0],[0,0,0,0,0]],"cps":[]}
        , // a step past the four tokens
        \\{"step":4,"kv":[[1,5,0,0,0],[0,0,0,0,0]],"cps":[]}
        , // a layer holding more rows than tokens
        \\{"step":4,"kv":[[1,4,4,0,0],[0,0,0,0,0]],"cps":[]}
        , // a ring with nothing left in view
        \\{"step":4,"kv":[[0,0,0,0,0],[0,0,0,0,0]],"cps":[{"pos":4,"ssm":[[false,false],[false,false]]}]}
        , // a checkpoint on a model with no SSM layers
    };
    const hybrid_cases = [_][]const u8{
        \\{"step":4,"kv":[[0,0,0,0,0],[0,0,0,0,0]],"cps":[]}
        , // a hybrid with no checkpoint
        \\{"step":4,"kv":[[0,0,0,0,0],[0,0,0,0,0]],"cps":[{"pos":3,"ssm":[[false,false],[false,false]]}]}
        , // the newest checkpoint short of the tokens
        \\{"step":4,"kv":[[0,0,0,0,0],[0,0,0,0,0]],"cps":[{"pos":4,"ssm":[[false,false],[false,false]]},{"pos":4,"ssm":[[false,false],[false,false]]}]}
        , // checkpoints out of order
    };
    for (cases ++ hybrid_cases, 0..) |header, i| {
        const env: peer_wire.DecodedEnvelope = .{
            .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
            .layout_key = 0,
            .pack_identity = 0,
            .settings = 0,
            .prefix_key = 0,
            .cache_key = 0,
            .variant = 0,
            .has_tools = false,
            .quant_config = .dense,
            .ids = &.{ 1, 2, 3, 4 },
            .plugin_header = header,
            .tensors = &.{},
            .descriptors = &.{},
            .payload = &.{},
            .media = &.{},
            .session = 0,
        };
        try std.testing.expectError(error.BadEnvelope, decode(std.testing.allocator, &env, 2, i >= cases.len));
    }
}
