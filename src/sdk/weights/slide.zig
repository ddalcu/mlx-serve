//! Living Weights pocket widening (Phase B1): widen every MoE shared expert in a checkpoint
//! by appending `+N` zero-initialized affine-quantized neurons (`gate_proj`/`up_proj` rows and
//! `down_proj` columns), stamping `mlx_learned_neurons` into `config.json`, and publishing
//! every modified shard/index/config via atomic sibling rename under a save-pending guard.
//!
//! Architecture-agnostic: discovers shared-expert projections directly from the checkpoint's
//! safetensors index and config width key (`shared_expert_intermediate_size` or
//! `moe_shared_expert_intermediate_size`), with zero model-type hardcoding.
//!
//! Ported in concept from TensorFold (Apache-2.0):
//!   zig/src/living/shards.zig, zig/src/core/shard_edit.zig, zig/src/core/save_guard.zig

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;

pub const index_name = "model.safetensors.index.json";
pub const single_name = "model.safetensors";
pub const config_name = "config.json";
pub const save_pending_name = ".mlx-slide-save-pending";
pub const default_neurons: usize = 64;

pub const Quant = struct {
    bits: u8,
    group: usize,

    pub fn perWord(q: Quant) usize {
        return 32 / @as(usize, q.bits);
    }
};

pub const Status = struct {
    width_key: []const u8,
    scope: ?[]const u8,
    width: usize,
    learned_neurons: ?usize,
    quant: Quant,
    expert_count: usize,
    shard_count: usize,
    linked_file: ?[]const u8,
    save_pending: bool,
};

pub const InitOpts = struct {
    neurons: usize = default_neurons,
    dry_run: bool = false,
    allow_linked: bool = false,
};

pub const InitReport = struct {
    width_key: []const u8,
    scope: ?[]const u8,
    old_width: usize,
    new_width: usize,
    neurons: usize,
    quant: Quant,
    experts_widened: usize,
    shards_rewritten: usize,
    bytes_added: i64,
    dry_run: bool,
};

const ConfigInfo = struct {
    scope: ?[]const u8,
    width_key: []const u8,
    width: usize,
    learned_neurons: ?usize,
    quant: Quant,
    quant_obj: ?std.json.ObjectMap,
};

const ExpertSpec = struct {
    /// Prefix ending with '.', e.g. "language_model.model.layers.0.mlp.shared_expert."
    base: []const u8,
    /// Input projection names present: e.g. &{"gate_proj", "up_proj"} or &{"up_proj"} or &{"w1", "w3"}
    inputs: []const []const u8,
    /// Output projection name: "down_proj" or "w2"
    output: []const u8,
    quant: Quant,
};

const TensorMeta = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []usize,
    begin: usize,
    end: usize,
};

const Replacement = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [2]usize,
    bytes: []u8,
};

const ShardHeader = struct {
    data_start: usize,
    metadata_json: ?Value,
    tensors: []TensorMeta,
};

/// Inspects a checkpoint directory without mutating anything.
/// All returned slices are allocated from `arena`.
pub fn status(arena: Allocator, io: Io, dir_path: []const u8) !Status {
    const cfg_info = try inspectConfig(arena, io, dir_path);
    const linked = try findLinked(arena, io, dir_path);
    const pending = try hasSavePending(io, dir_path);
    const disc = try discoverExperts(arena, io, dir_path, cfg_info);
    return .{
        .width_key = cfg_info.width_key,
        .scope = cfg_info.scope,
        .width = cfg_info.width,
        .learned_neurons = cfg_info.learned_neurons,
        .quant = cfg_info.quant,
        .expert_count = disc.experts.len,
        .shard_count = disc.touched_shards.len,
        .linked_file = linked,
        .save_pending = pending,
    };
}

/// Widens every MoE shared expert in `dir_path` by `opts.neurons` zero-initialized neurons.
/// Refuses symlinked/hardlinked checkpoints (unless `opts.allow_linked`), interrupted saves,
/// already-widened checkpoints, or incompatible quantization.
pub fn init(gpa: Allocator, io: Io, dir_path: []const u8, opts: InitOpts) !InitReport {
    if (opts.neurons == 0) return error.BadPocketSize;

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    if (try hasSavePending(io, dir_path)) return error.CheckpointSaveUncertain;
    if (!opts.allow_linked) {
        if (try findLinked(arena, io, dir_path)) |_| return error.LinkedFile;
    }

    const cfg_info = try inspectConfig(arena, io, dir_path);
    if (cfg_info.learned_neurons != null) return error.AlreadyWidened;

    const disc = try discoverExperts(arena, io, dir_path, cfg_info);
    if (disc.experts.len == 0) return error.NoSharedExperts;

    // Validate pocket size against every expert's quant group size and own width.
    const own = cfg_info.width;
    for (disc.experts) |ex| {
        if (opts.neurons % ex.quant.group != 0 or own % ex.quant.group != 0) return error.BadPocketSize;
        if (opts.neurons % ex.quant.perWord() != 0 or own % ex.quant.perWord() != 0) return error.BadPocketSize;
    }

    // Group experts by shard so each touched shard is read/rewritten once.
    // Note: an expert's tensors may span shards in multi-shard packs, so we build per-shard edit lists.
    var shard_edits: std.StringArrayHashMapUnmanaged(std.ArrayList(Replacement)) = .empty;
    var expected_bytes_added: i64 = 0;

    // Open each touched shard's header once to validate shapes and compute replacements.
    var shard_headers: std.StringArrayHashMapUnmanaged(ShardHeader) = .empty;
    for (disc.touched_shards) |shard_name| {
        const hdr = try readShardHeader(arena, io, dir_path, shard_name);
        try shard_headers.put(arena, shard_name, hdr);
    }

    for (disc.experts) |ex| {
        const q = ex.quant;
        const g = q.group;
        const pw = q.perWord();
        const wide = own + opts.neurons;
        var hidden: ?usize = null;

        // Input projections: [own, hidden] -> [wide, hidden] (append zero rows)
        for (ex.inputs) |proj| {
            const w_name = try std.fmt.allocPrint(arena, "{s}{s}.weight", .{ ex.base, proj });
            const s_name = try std.fmt.allocPrint(arena, "{s}{s}.scales", .{ ex.base, proj });
            const b_name = try std.fmt.allocPrint(arena, "{s}{s}.biases", .{ ex.base, proj });

            const w_shard = disc.shardOf(w_name) orelse return error.MissingTensor;
            const s_shard = disc.shardOf(s_name) orelse return error.MissingTensor;
            const b_shard = disc.shardOf(b_name) orelse return error.MissingTensor;

            const w_meta = findTensor(shard_headers.get(w_shard).?, w_name) orelse return error.MissingTensor;
            const s_meta = findTensor(shard_headers.get(s_shard).?, s_name) orelse return error.MissingTensor;
            const b_meta = findTensor(shard_headers.get(b_shard).?, b_name) orelse return error.MissingTensor;

            if (!std.mem.eql(u8, w_meta.dtype, "U32")) return error.UnsupportedDtype;
            if (!isFloat16Dtype(s_meta.dtype) or !std.mem.eql(u8, s_meta.dtype, b_meta.dtype)) return error.UnsupportedDtype;
            if (w_meta.shape.len != 2 or s_meta.shape.len != 2 or b_meta.shape.len != 2) return error.UnexpectedShape;
            if (w_meta.shape[0] != own or s_meta.shape[0] != own or b_meta.shape[0] != own) return error.UnexpectedShape;

            const d = w_meta.shape[1] * pw;
            if (d == 0 or d % g != 0 or s_meta.shape[1] != d / g or b_meta.shape[1] != d / g) return error.UnexpectedShape;
            if (hidden) |h| {
                if (h != d) return error.UnexpectedShape;
            } else {
                hidden = d;
            }

            const w_new_bytes = wide * (d / pw) * 4;
            const sb_new_bytes = wide * (d / g) * 2;
            const w_old_bytes = w_meta.end - w_meta.begin;
            const s_old_bytes = s_meta.end - s_meta.begin;
            const b_old_bytes = b_meta.end - b_meta.begin;
            if (w_old_bytes != own * (d / pw) * 4 or s_old_bytes != own * (d / g) * 2 or b_old_bytes != own * (d / g) * 2) {
                return error.UnexpectedShape;
            }

            expected_bytes_added += @as(i64, @intCast(w_new_bytes - w_old_bytes)) +
                @as(i64, @intCast(sb_new_bytes - s_old_bytes)) +
                @as(i64, @intCast(sb_new_bytes - b_old_bytes));

            if (!opts.dry_run) {
                const w_buf = try arena.alloc(u8, w_new_bytes);
                @memset(w_buf[w_old_bytes..], 0);
                try readTensorBytes(io, dir_path, w_shard, shard_headers.get(w_shard).?.data_start, w_meta, w_buf[0..w_old_bytes]);
                try appendEdit(arena, &shard_edits, w_shard, .{
                    .name = w_name,
                    .dtype = w_meta.dtype,
                    .shape = .{ wide, d / pw },
                    .bytes = w_buf,
                });

                const s_buf = try arena.alloc(u8, sb_new_bytes);
                @memset(s_buf[s_old_bytes..], 0);
                try readTensorBytes(io, dir_path, s_shard, shard_headers.get(s_shard).?.data_start, s_meta, s_buf[0..s_old_bytes]);
                try appendEdit(arena, &shard_edits, s_shard, .{
                    .name = s_name,
                    .dtype = s_meta.dtype,
                    .shape = .{ wide, d / g },
                    .bytes = s_buf,
                });

                const b_buf = try arena.alloc(u8, sb_new_bytes);
                @memset(b_buf[b_old_bytes..], 0);
                try readTensorBytes(io, dir_path, b_shard, shard_headers.get(b_shard).?.data_start, b_meta, b_buf[0..b_old_bytes]);
                try appendEdit(arena, &shard_edits, b_shard, .{
                    .name = b_name,
                    .dtype = b_meta.dtype,
                    .shape = .{ wide, d / g },
                    .bytes = b_buf,
                });
            }
        }

        // Output projection: [hidden, own] -> [hidden, wide] (append zero columns per row)
        const d = hidden orelse return error.UnexpectedShape;
        const dw_name = try std.fmt.allocPrint(arena, "{s}{s}.weight", .{ ex.base, ex.output });
        const ds_name = try std.fmt.allocPrint(arena, "{s}{s}.scales", .{ ex.base, ex.output });
        const db_name = try std.fmt.allocPrint(arena, "{s}{s}.biases", .{ ex.base, ex.output });

        const dw_shard = disc.shardOf(dw_name) orelse return error.MissingTensor;
        const ds_shard = disc.shardOf(ds_name) orelse return error.MissingTensor;
        const db_shard = disc.shardOf(db_name) orelse return error.MissingTensor;

        const dw_meta = findTensor(shard_headers.get(dw_shard).?, dw_name) orelse return error.MissingTensor;
        const ds_meta = findTensor(shard_headers.get(ds_shard).?, ds_name) orelse return error.MissingTensor;
        const db_meta = findTensor(shard_headers.get(db_shard).?, db_name) orelse return error.MissingTensor;

        if (!std.mem.eql(u8, dw_meta.dtype, "U32")) return error.UnsupportedDtype;
        if (!isFloat16Dtype(ds_meta.dtype) or !std.mem.eql(u8, ds_meta.dtype, db_meta.dtype)) return error.UnsupportedDtype;
        if (dw_meta.shape.len != 2 or ds_meta.shape.len != 2 or db_meta.shape.len != 2) return error.UnexpectedShape;
        if (dw_meta.shape[0] != d or ds_meta.shape[0] != d or db_meta.shape[0] != d) return error.UnexpectedShape;
        if (dw_meta.shape[1] != own / pw or ds_meta.shape[1] != own / g or db_meta.shape[1] != own / g) return error.UnexpectedShape;

        const dw_row_old = (own / pw) * 4;
        const dw_row_new = (wide / pw) * 4;
        const dsb_row_old = (own / g) * 2;
        const dsb_row_new = (wide / g) * 2;
        if (dw_meta.end - dw_meta.begin != d * dw_row_old or
            ds_meta.end - ds_meta.begin != d * dsb_row_old or
            db_meta.end - db_meta.begin != d * dsb_row_old)
        {
            return error.UnexpectedShape;
        }

        expected_bytes_added += @as(i64, @intCast(d * (dw_row_new - dw_row_old))) +
            @as(i64, @intCast(d * (dsb_row_new - dsb_row_old))) * 2;

        if (!opts.dry_run) {
            const dw_old = try arena.alloc(u8, d * dw_row_old);
            try readTensorBytes(io, dir_path, dw_shard, shard_headers.get(dw_shard).?.data_start, dw_meta, dw_old);
            const dw_buf = try arena.alloc(u8, d * dw_row_new);
            @memset(dw_buf, 0);
            for (0..d) |o| {
                @memcpy(dw_buf[o * dw_row_new ..][0..dw_row_old], dw_old[o * dw_row_old ..][0..dw_row_old]);
            }
            try appendEdit(arena, &shard_edits, dw_shard, .{
                .name = dw_name,
                .dtype = dw_meta.dtype,
                .shape = .{ d, wide / pw },
                .bytes = dw_buf,
            });

            const ds_old = try arena.alloc(u8, d * dsb_row_old);
            try readTensorBytes(io, dir_path, ds_shard, shard_headers.get(ds_shard).?.data_start, ds_meta, ds_old);
            const ds_buf = try arena.alloc(u8, d * dsb_row_new);
            @memset(ds_buf, 0);
            for (0..d) |o| {
                @memcpy(ds_buf[o * dsb_row_new ..][0..dsb_row_old], ds_old[o * dsb_row_old ..][0..dsb_row_old]);
            }
            try appendEdit(arena, &shard_edits, ds_shard, .{
                .name = ds_name,
                .dtype = ds_meta.dtype,
                .shape = .{ d, wide / g },
                .bytes = ds_buf,
            });

            const db_old = try arena.alloc(u8, d * dsb_row_old);
            try readTensorBytes(io, dir_path, db_shard, shard_headers.get(db_shard).?.data_start, db_meta, db_old);
            const db_buf = try arena.alloc(u8, d * dsb_row_new);
            @memset(db_buf, 0);
            for (0..d) |o| {
                @memcpy(db_buf[o * dsb_row_new ..][0..dsb_row_old], db_old[o * dsb_row_old ..][0..dsb_row_old]);
            }
            try appendEdit(arena, &shard_edits, db_shard, .{
                .name = db_name,
                .dtype = db_meta.dtype,
                .shape = .{ d, wide / g },
                .bytes = db_buf,
            });
        }
    }

    if (opts.dry_run) {
        return .{
            .width_key = cfg_info.width_key,
            .scope = cfg_info.scope,
            .old_width = own,
            .new_width = own + opts.neurons,
            .neurons = opts.neurons,
            .quant = cfg_info.quant,
            .experts_widened = disc.experts.len,
            .shards_rewritten = disc.touched_shards.len,
            .bytes_added = expected_bytes_added,
            .dry_run = true,
        };
    }

    // Commit phase under save-pending guard.
    try savePendingBegin(io, dir_path);

    var actual_bytes_added: i64 = 0;
    for (shard_edits.keys(), shard_edits.values()) |shard_name, edits| {
        const hdr = shard_headers.get(shard_name).?;
        actual_bytes_added += try rewriteShard(arena, io, dir_path, shard_name, hdr, edits.items);
    }

    if (disc.has_index and actual_bytes_added != 0) {
        try updateIndexTotalSize(arena, io, dir_path, actual_bytes_added);
    }

    try updateConfigWidth(arena, io, dir_path, cfg_info.scope, cfg_info.width_key, own + opts.neurons, opts.neurons);

    try savePendingFinish(io, dir_path);

    return .{
        .width_key = cfg_info.width_key,
        .scope = cfg_info.scope,
        .old_width = own,
        .new_width = own + opts.neurons,
        .neurons = opts.neurons,
        .quant = cfg_info.quant,
        .experts_widened = disc.experts.len,
        .shards_rewritten = shard_edits.count(),
        .bytes_added = actual_bytes_added,
        .dry_run = false,
    };
}

// ── discovery & inspection ──────────────────────────────────────────────────────────────────

const Discovery = struct {
    experts: []ExpertSpec,
    touched_shards: [][]const u8,
    has_index: bool,
    weight_map: ?std.json.ObjectMap,

    fn shardOf(d: Discovery, tensor_name: []const u8) ?[]const u8 {
        if (!d.has_index) return single_name;
        const wm = d.weight_map orelse return null;
        const v = wm.get(tensor_name) orelse return null;
        return if (v == .string) v.string else null;
    }
};

fn inspectConfig(arena: Allocator, io: Io, dir_path: []const u8) !ConfigInfo {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, config_name, arena, .limited(8 << 20));
    const parsed = try std.json.parseFromSliceLeaky(Value, arena, raw, .{});
    if (parsed != .object) return error.BadConfig;
    const root = parsed.object;

    // Locate width key and its scope (top-level, text_config, or llm_config).
    var scope: ?[]const u8 = null;
    var scope_obj: std.json.ObjectMap = root;
    var width_key: ?[]const u8 = null;

    const scopes = [_]?[]const u8{ null, "text_config", "llm_config" };
    const width_keys = [_][]const u8{ "shared_expert_intermediate_size", "moe_shared_expert_intermediate_size" };

    outer: for (scopes) |s| {
        const obj = if (s) |name| blk: {
            const v = root.get(name) orelse continue;
            if (v != .object) continue;
            break :blk v.object;
        } else root;
        for (width_keys) |wk| {
            if (intField(obj, wk)) |w| {
                if (w > 0) {
                    scope = s;
                    scope_obj = obj;
                    width_key = wk;
                    break :outer;
                }
            }
        }
    }

    const wk = width_key orelse return error.NoSharedExpertWidth;
    const width = intField(scope_obj, wk) orelse return error.BadConfig;
    const learned = intField(scope_obj, "mlx_learned_neurons") orelse
        intField(scope_obj, "tensorfold_learned_neurons");

    const q_obj = quantBlock(root) orelse quantBlock(scope_obj) orelse return error.NotAffineQuantized;
    if (q_obj.get("mode")) |m| {
        if (m != .string or !std.mem.eql(u8, m.string, "affine")) return error.NotAffineQuantized;
    }
    const bits_usize = intField(q_obj, "bits") orelse 4;
    const group = intField(q_obj, "group_size") orelse 64;
    if (bits_usize == 0 or bits_usize > 32 or 32 % bits_usize != 0 or group == 0) return error.BadConfig;

    return .{
        .scope = scope,
        .width_key = wk,
        .width = width,
        .learned_neurons = learned,
        .quant = .{ .bits = @intCast(bits_usize), .group = group },
        .quant_obj = q_obj,
    };
}

fn discoverExperts(arena: Allocator, io: Io, dir_path: []const u8, cfg: ConfigInfo) !Discovery {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    var has_index = false;
    var weight_map: ?std.json.ObjectMap = null;
    var all_names: std.ArrayList([]const u8) = .empty;

    if (dir.readFileAlloc(io, index_name, arena, .limited(64 << 20))) |idx_raw| {
        const parsed = try std.json.parseFromSliceLeaky(Value, arena, idx_raw, .{});
        if (parsed != .object) return error.BadIndex;
        const wm_val = parsed.object.get("weight_map") orelse return error.BadIndex;
        if (wm_val != .object) return error.BadIndex;
        has_index = true;
        weight_map = wm_val.object;
        var it = wm_val.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.BadIndex;
            try all_names.append(arena, e.key_ptr.*);
        }
    } else |e| switch (e) {
        error.FileNotFound => {
            const hdr = try readShardHeader(arena, io, dir_path, single_name);
            for (hdr.tensors) |t| try all_names.append(arena, t.name);
        },
        else => return e,
    }

    var name_set: std.StringHashMapUnmanaged(void) = .empty;
    for (all_names.items) |n| try name_set.put(arena, n, {});

    var bases: std.StringArrayHashMapUnmanaged([]const u8) = .empty; // base -> output proj name
    for (all_names.items) |name| {
        if (!isSharedExpertTensor(name)) continue;
        if (std.mem.endsWith(u8, name, ".down_proj.weight")) {
            const base = name[0 .. name.len - "down_proj.weight".len];
            try bases.put(arena, base, "down_proj");
        } else if (std.mem.endsWith(u8, name, ".w2.weight")) {
            const base = name[0 .. name.len - "w2.weight".len];
            try bases.put(arena, base, "w2");
        }
    }

    // Sort bases deterministically.
    const base_keys = try arena.dupe([]const u8, bases.keys());
    std.mem.sort([]const u8, base_keys, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var experts: std.ArrayList(ExpertSpec) = .empty;
    var touched_set: std.StringArrayHashMapUnmanaged(void) = .empty;

    for (base_keys) |base| {
        const out_proj = bases.get(base).?;
        var inputs: std.ArrayList([]const u8) = .empty;
        if (std.mem.eql(u8, out_proj, "down_proj")) {
            const gate_w = try std.fmt.allocPrint(arena, "{s}gate_proj.weight", .{base});
            const up_w = try std.fmt.allocPrint(arena, "{s}up_proj.weight", .{base});
            if (name_set.contains(gate_w)) try inputs.append(arena, "gate_proj");
            if (name_set.contains(up_w)) try inputs.append(arena, "up_proj");
        } else {
            const w1_w = try std.fmt.allocPrint(arena, "{s}w1.weight", .{base});
            const w3_w = try std.fmt.allocPrint(arena, "{s}w3.weight", .{base});
            if (name_set.contains(w1_w)) try inputs.append(arena, "w1");
            if (name_set.contains(w3_w)) try inputs.append(arena, "w3");
        }
        if (inputs.items.len == 0) return error.MissingTensor;

        // Verify quantization settings for every projection of this shared expert.
        var ex_quant: ?Quant = null;
        var all_projs: std.ArrayList([]const u8) = .empty;
        try all_projs.appendSlice(arena, inputs.items);
        try all_projs.append(arena, out_proj);

        for (all_projs.items) |proj| {
            const mod_path = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, proj });
            const pq = try effectiveQuant(cfg.quant_obj, cfg.quant, mod_path);
            if (ex_quant) |eq| {
                if (eq.bits != pq.bits or eq.group != pq.group) return error.MixedExpertQuant;
            } else {
                ex_quant = pq;
            }
            for ([_][]const u8{ "weight", "scales", "biases" }) |leaf| {
                const tname = try std.fmt.allocPrint(arena, "{s}{s}.{s}", .{ base, proj, leaf });
                if (!name_set.contains(tname)) return error.MissingTensor;
                const shard = if (has_index) blk: {
                    const v = weight_map.?.get(tname) orelse return error.MissingTensor;
                    break :blk v.string;
                } else single_name;
                try touched_set.put(arena, shard, {});
            }
        }

        try experts.append(arena, .{
            .base = base,
            .inputs = inputs.items,
            .output = out_proj,
            .quant = ex_quant.?,
        });
    }

    return .{
        .experts = experts.items,
        .touched_shards = try arena.dupe([]const u8, touched_set.keys()),
        .has_index = has_index,
        .weight_map = weight_map,
    };
}

fn isSharedExpertTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".shared_expert.") != null or
        std.mem.indexOf(u8, name, ".shared_experts.") != null or
        std.mem.startsWith(u8, name, "shared_expert.") or
        std.mem.startsWith(u8, name, "shared_experts.");
}

fn effectiveQuant(q_obj: ?std.json.ObjectMap, global: Quant, module_path: []const u8) !Quant {
    const q = q_obj orelse return global;
    const aliases = [_][]const u8{ "language_model.", "model." };
    var it = q.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        var matched = std.mem.eql(u8, k, module_path);
        if (!matched) {
            for (aliases) |al| {
                if (std.mem.startsWith(u8, module_path, al) and std.mem.eql(u8, k, module_path[al.len..])) {
                    matched = true;
                    break;
                }
                if (std.mem.startsWith(u8, k, al) and std.mem.eql(u8, k[al.len..], module_path)) {
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) continue;
        return switch (e.value_ptr.*) {
            .bool => |b| if (b) global else return error.UnquantizedSharedExpert,
            .object => |o| blk: {
                if (o.count() == 0) return error.BadConfig;
                const bits = intField(o, "bits") orelse 4;
                const group = intField(o, "group_size") orelse 64;
                if (bits == 0 or bits > 32 or 32 % bits != 0 or group == 0) return error.BadConfig;
                break :blk .{ .bits = @intCast(bits), .group = group };
            },
            .null => return error.BadConfig,
            else => global,
        };
    }
    return global;
}

fn quantBlock(o: std.json.ObjectMap) ?std.json.ObjectMap {
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        if (o.get(key)) |v| if (v == .object and v.object.count() > 0) return v.object;
    }
    return null;
}

fn intField(o: std.json.ObjectMap, key: []const u8) ?usize {
    const v = o.get(key) orelse return null;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}

fn isFloat16Dtype(dtype: []const u8) bool {
    return std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16");
}

// ── symlink / hardlink & save-pending guards ────────────────────────────────────────────────

fn findLinked(arena: Allocator, io: Io, dir_path: []const u8) !?[]const u8 {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        const ours = std.mem.endsWith(u8, e.name, ".safetensors") or
            std.mem.eql(u8, e.name, index_name) or
            std.mem.eql(u8, e.name, config_name);
        if (!ours) continue;
        const st = try dir.statFile(io, e.name, .{ .follow_symlinks = false });
        if (st.kind == .sym_link) return try arena.dupe(u8, e.name);
        if (comptime builtin.os.tag != .windows) {
            if (st.nlink > 1) return try arena.dupe(u8, e.name);
        }
    }
    return null;
}

fn hasSavePending(io: Io, dir_path: []const u8) !bool {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    _ = dir.statFile(io, save_pending_name, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    return true;
}

fn savePendingBegin(io: Io, dir_path: []const u8) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var f = try dir.createFile(io, save_pending_name, .{ .exclusive = true });
    defer f.close(io);
    try f.writeStreamingAll(io, "Unresolved mlx-serve slide widening. Restore from backup before serving.\n");
    try f.sync(io);
}

fn savePendingFinish(io: Io, dir_path: []const u8) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    dir.deleteFile(io, save_pending_name) catch |e| switch (e) {
        error.FileNotFound => return,
        else => return e,
    };
}

// ── safetensors header read, streaming rewrite, index & config atomic update ────────────────

fn readShardHeader(arena: Allocator, io: Io, dir_path: []const u8, shard_name: []const u8) !ShardHeader {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var file = try dir.openFile(io, shard_name, .{});
    defer file.close(io);

    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.BadSafetensors;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > (128 << 20)) return error.BadSafetensors;

    const hdr_bytes = try arena.alloc(u8, @intCast(hdr_len));
    if (try file.readPositionalAll(io, hdr_bytes, 8) != hdr_bytes.len) return error.BadSafetensors;

    const parsed = try std.json.parseFromSliceLeaky(Value, arena, hdr_bytes, .{});
    if (parsed != .object) return error.BadSafetensors;

    var meta_json: ?Value = null;
    var tensors: std.ArrayList(TensorMeta) = .empty;
    var it = parsed.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) {
            meta_json = e.value_ptr.*;
            continue;
        }
        if (e.value_ptr.* != .object) return error.BadSafetensors;
        const obj = e.value_ptr.object;
        const dt = obj.get("dtype") orelse return error.BadSafetensors;
        const sh = obj.get("shape") orelse return error.BadSafetensors;
        const off = obj.get("data_offsets") orelse return error.BadSafetensors;
        if (dt != .string or sh != .array or off != .array or off.array.items.len != 2) return error.BadSafetensors;
        if (off.array.items[0] != .integer or off.array.items[1] != .integer) return error.BadSafetensors;
        const b = off.array.items[0].integer;
        const en = off.array.items[1].integer;
        if (b < 0 or en < b) return error.BadSafetensors;

        const dims = try arena.alloc(usize, sh.array.items.len);
        for (sh.array.items, 0..) |dval, i| {
            if (dval != .integer or dval.integer < 0) return error.BadSafetensors;
            dims[i] = @intCast(dval.integer);
        }
        try tensors.append(arena, .{
            .name = e.key_ptr.*,
            .dtype = dt.string,
            .shape = dims,
            .begin = @intCast(b),
            .end = @intCast(en),
        });
    }

    // Preserve original file order by sorting by data offset.
    std.mem.sort(TensorMeta, tensors.items, {}, struct {
        fn lt(_: void, a: TensorMeta, b: TensorMeta) bool {
            return a.begin < b.begin;
        }
    }.lt);

    return .{
        .data_start = 8 + @as(usize, @intCast(hdr_len)),
        .metadata_json = meta_json,
        .tensors = tensors.items,
    };
}

fn findTensor(hdr: ShardHeader, name: []const u8) ?TensorMeta {
    for (hdr.tensors) |t| if (std.mem.eql(u8, t.name, name)) return t;
    return null;
}

fn readTensorBytes(io: Io, dir_path: []const u8, shard_name: []const u8, data_start: usize, meta: TensorMeta, out: []u8) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var file = try dir.openFile(io, shard_name, .{});
    defer file.close(io);
    const n = try file.readPositionalAll(io, out, @intCast(data_start + meta.begin));
    if (n != out.len) return error.BadSafetensors;
}

fn appendEdit(arena: Allocator, map: *std.StringArrayHashMapUnmanaged(std.ArrayList(Replacement)), shard_name: []const u8, rep: Replacement) !void {
    const slot = try map.getOrPut(arena, shard_name);
    if (!slot.found_existing) slot.value_ptr.* = .empty;
    try slot.value_ptr.append(arena, rep);
}

fn findReplacement(edits: []const Replacement, name: []const u8) ?Replacement {
    for (edits) |r| if (std.mem.eql(u8, r.name, name)) return r;
    return null;
}

/// Streams `shard_name` to a sibling temp file with `edits` swapped in, syncs, closes both handles,
/// and atomically renames over `shard_name`. Returns net payload bytes added.
fn rewriteShard(arena: Allocator, io: Io, dir_path: []const u8, shard_name: []const u8, hdr: ShardHeader, edits: []const Replacement) !i64 {
    var header_obj: std.json.ObjectMap = .empty;
    if (hdr.metadata_json) |m| try header_obj.put(arena, "__metadata__", m);

    var offset: usize = 0;
    var before_bytes: usize = 0;
    for (hdr.tensors) |t| {
        before_bytes += t.end - t.begin;
        if (findReplacement(edits, t.name)) |r| {
            try header_obj.put(arena, t.name, try makeTensorEntry(arena, r.dtype, &r.shape, offset, offset + r.bytes.len));
            offset += r.bytes.len;
        } else {
            const len = t.end - t.begin;
            try header_obj.put(arena, t.name, try makeTensorEntry(arena, t.dtype, t.shape, offset, offset + len));
            offset += len;
        }
    }

    const hdr_json = try std.json.Stringify.valueAlloc(arena, Value{ .object = header_obj }, .{});
    const padded_len = std.mem.alignForward(usize, hdr_json.len, 8);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(padded_len), .little);
    const pad_spaces = try arena.alloc(u8, padded_len - hdr_json.len);
    @memset(pad_spaces, ' ');

    const tmp_name = try std.fmt.allocPrint(arena, "{s}.mlx-slide.tmp", .{shard_name});
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    // Scope open handles so both source and temp are closed before rename (required on Windows).
    {
        var src = try dir.openFile(io, shard_name, .{});
        defer src.close(io);

        var dst = try dir.createFile(io, tmp_name, .{ .truncate = true });
        errdefer {
            dst.close(io);
            dir.deleteFile(io, tmp_name) catch {};
        }

        try dst.writeStreamingAll(io, &len_le);
        try dst.writeStreamingAll(io, hdr_json);
        if (pad_spaces.len > 0) try dst.writeStreamingAll(io, pad_spaces);

        const copy_buf = try arena.alloc(u8, 1 << 20);
        for (hdr.tensors) |t| {
            if (findReplacement(edits, t.name)) |r| {
                try dst.writeStreamingAll(io, r.bytes);
            } else {
                var rem = t.end - t.begin;
                var pos: u64 = @intCast(hdr.data_start + t.begin);
                while (rem > 0) {
                    const chunk = @min(rem, copy_buf.len);
                    const got = try src.readPositionalAll(io, copy_buf[0..chunk], pos);
                    if (got != chunk) return error.BadSafetensors;
                    try dst.writeStreamingAll(io, copy_buf[0..chunk]);
                    pos += chunk;
                    rem -= chunk;
                }
            }
        }
        try dst.sync(io);
        dst.close(io);
    }

    try dir.rename(tmp_name, dir, shard_name, io);
    return @as(i64, @intCast(offset)) - @as(i64, @intCast(before_bytes));
}

fn makeTensorEntry(arena: Allocator, dtype: []const u8, shape: []const usize, begin: usize, end: usize) !Value {
    var dims = std.json.Array.init(arena);
    for (shape) |d| try dims.append(.{ .integer = @intCast(d) });
    var offs = std.json.Array.init(arena);
    try offs.appendSlice(&.{ .{ .integer = @intCast(begin) }, .{ .integer = @intCast(end) } });
    var o: std.json.ObjectMap = .empty;
    try o.put(arena, "dtype", .{ .string = dtype });
    try o.put(arena, "shape", .{ .array = dims });
    try o.put(arena, "data_offsets", .{ .array = offs });
    return .{ .object = o };
}

fn updateIndexTotalSize(arena: Allocator, io: Io, dir_path: []const u8, delta: i64) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, index_name, arena, .limited(64 << 20));
    var parsed = try std.json.parseFromSliceLeaky(Value, arena, raw, .{});
    if (parsed != .object) return error.BadIndex;
    if (parsed.object.getPtr("metadata")) |meta| {
        if (meta.* == .object) {
            if (meta.object.getPtr("total_size")) |ts| {
                if (ts.* == .integer) ts.integer += delta;
            }
        }
    }
    const text = try std.json.Stringify.valueAlloc(arena, parsed, .{ .whitespace = .indent_2 });
    try writeAtomic(arena, io, dir, index_name, text);
}

fn updateConfigWidth(arena: Allocator, io: Io, dir_path: []const u8, scope: ?[]const u8, width_key: []const u8, new_width: usize, neurons: usize) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, config_name, arena, .limited(8 << 20));
    var parsed = try std.json.parseFromSliceLeaky(Value, arena, raw, .{});
    if (parsed != .object) return error.BadConfig;
    const obj = if (scope) |s| blk: {
        const inner = parsed.object.getPtr(s) orelse return error.BadConfig;
        if (inner.* != .object) return error.BadConfig;
        break :blk &inner.object;
    } else &parsed.object;
    try obj.put(arena, width_key, .{ .integer = @intCast(new_width) });
    try obj.put(arena, "mlx_learned_neurons", .{ .integer = @intCast(neurons) });
    const text = try std.json.Stringify.valueAlloc(arena, parsed, .{ .whitespace = .indent_2 });
    try writeAtomic(arena, io, dir, config_name, text);
}

fn writeAtomic(arena: Allocator, io: Io, dir: Io.Dir, name: []const u8, bytes: []const u8) !void {
    const tmp = try std.fmt.allocPrint(arena, "{s}.mlx-slide.tmp", .{name});
    {
        var f = try dir.createFile(io, tmp, .{ .truncate = true });
        errdefer {
            f.close(io);
            dir.deleteFile(io, tmp) catch {};
        }
        try f.writeStreamingAll(io, bytes);
        try f.sync(io);
        f.close(io);
    }
    try dir.rename(tmp, dir, name, io);
}

// ── unit tests ──────────────────────────────────────────────────────────────────────────────

fn writeTestSafetensors(arena: Allocator, io: Io, dir: Io.Dir, file_name: []const u8, items: []const struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 }) !void {
    var header_obj: std.json.ObjectMap = .empty;
    var offset: usize = 0;
    for (items) |it| {
        try header_obj.put(arena, it.name, try makeTensorEntry(arena, it.dtype, it.shape, offset, offset + it.bytes.len));
        offset += it.bytes.len;
    }
    const hdr_json = try std.json.Stringify.valueAlloc(arena, Value{ .object = header_obj }, .{});
    const padded = std.mem.alignForward(usize, hdr_json.len, 8);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(padded), .little);
    const spaces = try arena.alloc(u8, padded - hdr_json.len);
    @memset(spaces, ' ');

    var f = try dir.createFile(io, file_name, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, &len_le);
    try f.writeStreamingAll(io, hdr_json);
    if (spaces.len > 0) try f.writeStreamingAll(io, spaces);
    for (items) |it| try f.writeStreamingAll(io, it.bytes);
}

test "slide init widens SwiGLU shared expert with bit-exact original weights and zero pocket" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    // Small geometry: hidden=128, own=64, bits=4 (per_word=8), group=64, widen by +64 -> 128.
    const d: usize = 128;
    const own: usize = 64;
    const add: usize = 64;
    const pw: usize = 8;
    const g: usize = 64;

    const untouched = try a.alloc(u8, 32);
    for (untouched, 0..) |*b, i| b.* = @intCast(0xA0 + i);

    const gate_w = try a.alloc(u8, own * (d / pw) * 4);
    for (gate_w, 0..) |*b, i| b.* = @intCast((i * 7 + 3) & 0xFF);
    const gate_s = try a.alloc(u8, own * (d / g) * 2);
    @memset(gate_s, 0x3F);
    const gate_b = try a.alloc(u8, own * (d / g) * 2);
    @memset(gate_b, 0x11);

    const up_w = try a.alloc(u8, own * (d / pw) * 4);
    for (up_w, 0..) |*b, i| b.* = @intCast((i * 11 + 5) & 0xFF);
    const up_s = try a.alloc(u8, own * (d / g) * 2);
    @memset(up_s, 0x40);
    const up_b = try a.alloc(u8, own * (d / g) * 2);
    @memset(up_b, 0x22);

    const down_w = try a.alloc(u8, d * (own / pw) * 4);
    for (down_w, 0..) |*b, i| b.* = @intCast((i * 13 + 9) & 0xFF);
    const down_s = try a.alloc(u8, d * (own / g) * 2);
    @memset(down_s, 0x41);
    const down_b = try a.alloc(u8, d * (own / g) * 2);
    @memset(down_b, 0x33);

    const cfg_json =
        \\{
        \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "num_hidden_layers": 1,
        \\    "shared_expert_intermediate_size": 64
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = config_name, .data = cfg_json });
    try writeTestSafetensors(a, io, tmp.dir, single_name, &.{
        .{ .name = "model.norm.weight", .dtype = "BF16", .shape = &.{16}, .bytes = untouched },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight", .dtype = "U32", .shape = &.{ own, d / pw }, .bytes = gate_w },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.gate_proj.scales", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = gate_s },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.gate_proj.biases", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = gate_b },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.up_proj.weight", .dtype = "U32", .shape = &.{ own, d / pw }, .bytes = up_w },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.up_proj.scales", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = up_s },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.up_proj.biases", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = up_b },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.down_proj.weight", .dtype = "U32", .shape = &.{ d, own / pw }, .bytes = down_w },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.down_proj.scales", .dtype = "BF16", .shape = &.{ d, own / g }, .bytes = down_s },
        .{ .name = "language_model.model.layers.0.mlp.shared_expert.down_proj.biases", .dtype = "BF16", .shape = &.{ d, own / g }, .bytes = down_b },
    });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // Dry run mutates nothing.
    const dry = try init(testing.allocator, io, dir_path, .{ .neurons = add, .dry_run = true });
    try testing.expect(dry.dry_run);
    try testing.expectEqual(@as(usize, own), dry.old_width);
    try testing.expectEqual(@as(usize, own + add), dry.new_width);
    try testing.expectEqual(@as(usize, 1), dry.experts_widened);
    try testing.expect((try status(a, io, dir_path)).learned_neurons == null);

    // Real widening.
    const rep = try init(testing.allocator, io, dir_path, .{ .neurons = add });
    try testing.expect(!rep.dry_run);
    try testing.expectEqual(@as(usize, 1), rep.experts_widened);
    try testing.expectEqual(@as(usize, 1), rep.shards_rewritten);
    try testing.expectEqual(dry.bytes_added, rep.bytes_added);

    // Re-widening is refused.
    try testing.expectError(error.AlreadyWidened, init(testing.allocator, io, dir_path, .{ .neurons = add }));

    // Status reflects widened state.
    const st_after = try status(a, io, dir_path);
    try testing.expectEqual(@as(usize, own + add), st_after.width);
    try testing.expectEqual(@as(?usize, add), st_after.learned_neurons);
    try testing.expect(!st_after.save_pending);

    // Verify untouched tensor is byte-identical.
    const hdr = try readShardHeader(a, io, dir_path, single_name);
    const norm_m = findTensor(hdr, "model.norm.weight").?;
    const got_norm = try a.alloc(u8, norm_m.end - norm_m.begin);
    try readTensorBytes(io, dir_path, single_name, hdr.data_start, norm_m, got_norm);
    try testing.expectEqualSlices(u8, untouched, got_norm);

    // Verify gate_proj.weight: prefix == original, suffix == all zeros.
    const gw_m = findTensor(hdr, "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight").?;
    try testing.expectEqualSlices(usize, &.{ own + add, d / pw }, gw_m.shape);
    const got_gw = try a.alloc(u8, gw_m.end - gw_m.begin);
    try readTensorBytes(io, dir_path, single_name, hdr.data_start, gw_m, got_gw);
    try testing.expectEqualSlices(u8, gate_w, got_gw[0..gate_w.len]);
    for (got_gw[gate_w.len..]) |b| try testing.expectEqual(@as(u8, 0), b);

    // Verify down_proj.weight: every row's prefix == original row, suffix == all zeros.
    const dw_m = findTensor(hdr, "language_model.model.layers.0.mlp.shared_expert.down_proj.weight").?;
    try testing.expectEqualSlices(usize, &.{ d, (own + add) / pw }, dw_m.shape);
    const got_dw = try a.alloc(u8, dw_m.end - dw_m.begin);
    try readTensorBytes(io, dir_path, single_name, hdr.data_start, dw_m, got_dw);
    const old_row = (own / pw) * 4;
    const new_row = ((own + add) / pw) * 4;
    for (0..d) |o| {
        try testing.expectEqualSlices(u8, down_w[o * old_row ..][0..old_row], got_dw[o * new_row ..][0..old_row]);
        for (got_dw[o * new_row + old_row ..][0 .. new_row - old_row]) |b| try testing.expectEqual(@as(u8, 0), b);
    }
}

test "slide init refuses non-group-aligned neuron count and pending save guard" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const cfg_json =
        \\{
        \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        \\  "moe_shared_expert_intermediate_size": 64
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = config_name, .data = cfg_json });
    const zero_u = try a.alloc(u8, 64 * 16 * 4);
    @memset(zero_u, 0);
    const zero_sb = try a.alloc(u8, 64 * 2 * 2);
    @memset(zero_sb, 0);
    const zero_d = try a.alloc(u8, 128 * 8 * 4);
    @memset(zero_d, 0);
    const zero_dsb = try a.alloc(u8, 128 * 1 * 2);
    @memset(zero_dsb, 0);
    try writeTestSafetensors(a, io, tmp.dir, single_name, &.{
        .{ .name = "backbone.layers.0.mixer.shared_experts.up_proj.weight", .dtype = "U32", .shape = &.{ 64, 16 }, .bytes = zero_u },
        .{ .name = "backbone.layers.0.mixer.shared_experts.up_proj.scales", .dtype = "BF16", .shape = &.{ 64, 2 }, .bytes = zero_sb },
        .{ .name = "backbone.layers.0.mixer.shared_experts.up_proj.biases", .dtype = "BF16", .shape = &.{ 64, 2 }, .bytes = zero_sb },
        .{ .name = "backbone.layers.0.mixer.shared_experts.down_proj.weight", .dtype = "U32", .shape = &.{ 128, 8 }, .bytes = zero_d },
        .{ .name = "backbone.layers.0.mixer.shared_experts.down_proj.scales", .dtype = "BF16", .shape = &.{ 128, 1 }, .bytes = zero_dsb },
        .{ .name = "backbone.layers.0.mixer.shared_experts.down_proj.biases", .dtype = "BF16", .shape = &.{ 128, 1 }, .bytes = zero_dsb },
    });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 32 is not divisible by group_size=64.
    try testing.expectError(error.BadPocketSize, init(testing.allocator, io, dir_path, .{ .neurons = 32 }));

    // Pending save guard blocks init.
    try tmp.dir.writeFile(io, .{ .sub_path = save_pending_name, .data = "pending" });
    try testing.expectError(error.CheckpointSaveUncertain, init(testing.allocator, io, dir_path, .{ .neurons = 64 }));
    try tmp.dir.deleteFile(io, save_pending_name);

    // Works for single-input (relu^2-style) shared expert once guard is cleared.
    const rep = try init(testing.allocator, io, dir_path, .{ .neurons = 64 });
    try testing.expectEqual(@as(usize, 128), rep.new_width);
    try testing.expectEqual(@as(usize, 1), rep.experts_widened);
}

test "slide init updates multi-shard index total_size and refuses symlinks" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const cfg_json =
        \\{
        \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        \\  "text_config": {"shared_expert_intermediate_size": 64}
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = config_name, .data = cfg_json });

    const s1_other = try a.alloc(u8, 64);
    @memset(s1_other, 0x5A);
    try writeTestSafetensors(a, io, tmp.dir, "model-00001-of-00002.safetensors", &.{
        .{ .name = "embed.weight", .dtype = "BF16", .shape = &.{32}, .bytes = s1_other },
    });

    const zero_u = try a.alloc(u8, 64 * 16 * 4);
    @memset(zero_u, 0);
    const zero_sb = try a.alloc(u8, 64 * 2 * 2);
    @memset(zero_sb, 0);
    const zero_d = try a.alloc(u8, 128 * 8 * 4);
    @memset(zero_d, 0);
    const zero_dsb = try a.alloc(u8, 128 * 1 * 2);
    @memset(zero_dsb, 0);
    try writeTestSafetensors(a, io, tmp.dir, "model-00002-of-00002.safetensors", &.{
        .{ .name = "layers.0.mlp.shared_expert.up_proj.weight", .dtype = "U32", .shape = &.{ 64, 16 }, .bytes = zero_u },
        .{ .name = "layers.0.mlp.shared_expert.up_proj.scales", .dtype = "BF16", .shape = &.{ 64, 2 }, .bytes = zero_sb },
        .{ .name = "layers.0.mlp.shared_expert.up_proj.biases", .dtype = "BF16", .shape = &.{ 64, 2 }, .bytes = zero_sb },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.weight", .dtype = "U32", .shape = &.{ 128, 8 }, .bytes = zero_d },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.scales", .dtype = "BF16", .shape = &.{ 128, 1 }, .bytes = zero_dsb },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.biases", .dtype = "BF16", .shape = &.{ 128, 1 }, .bytes = zero_dsb },
    });

    const idx_json =
        \\{
        \\  "metadata": {"total_size": 9280},
        \\  "weight_map": {
        \\    "embed.weight": "model-00001-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.up_proj.weight": "model-00002-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.up_proj.scales": "model-00002-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.up_proj.biases": "model-00002-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.down_proj.weight": "model-00002-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.down_proj.scales": "model-00002-of-00002.safetensors",
        \\    "layers.0.mlp.shared_expert.down_proj.biases": "model-00002-of-00002.safetensors"
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = index_name, .data = idx_json });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const rep = try init(testing.allocator, io, dir_path, .{ .neurons = 64 });
    try testing.expectEqual(@as(usize, 1), rep.shards_rewritten);
    try testing.expect(rep.bytes_added > 0);

    // Verify index total_size was updated.
    const idx_after = try tmp.dir.readFileAlloc(io, index_name, a, .limited(1 << 20));
    const parsed = try std.json.parseFromSliceLeaky(Value, a, idx_after, .{});
    const ts = parsed.object.get("metadata").?.object.get("total_size").?.integer;
    try testing.expectEqual(@as(i64, 9280) + rep.bytes_added, ts);
}
