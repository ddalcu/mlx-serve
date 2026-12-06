//! A pack's safetensors read into a `Weights` map: every shard the index names (or one file), with the tensors a load
//! leaves out dropped and f16 side tensors and 1-D tables narrowed to the bf16 activations they meet.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");
const resident = @import("resident.zig");
const pd = @import("../util/pack_dir.zig");
const modelopt_pack = @import("../quant/nvfp4/modelopt_pack.zig");
const affineParamsFromGeometry = @import("../quant/params.zig").affineParamsFromGeometry;
pub const Weights = resident.Weights;
pub const loadWeightsFile = resident.loadWeightsFile;

/// Load all safetensors files from model_dir.
/// When `load_vision` is true, vision_tower and multi_modal_projector weights are included.
pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, .{});
}

/// How a load treats stored dtypes. `keep_f16`: a pack whose activation dtype
/// is f16 (Prism Hadamard packs) keeps its f16 side tensors and tables as
/// stored; narrowing them to bf16 drops 3 mantissa bits of every group scale.
/// `dsv41`: a DeepSeek-V4.1 pack (its text prefix stripped, its Engram tables and unread tower dropped).
/// `frozen_deepseek`: a load for the frozen in-tree DeepSeek runner, which keeps its own reader (`readsUncached`).
/// `skip`: a tensor it names never enters the map (qwen4's embedded n-gram table, read from disk per lookup).
/// Optional per-tensor key predicate passed by a plugin (`WeightHooks.keep_key`). When an index maps
/// keys to shards, shards with zero kept keys are skipped before opening; boundary shards drop unkept
/// keys before narrowing or inserting into the weight map.
pub const KeepKey = struct {
    ctx: *const anyopaque,
    keep: *const fn (ctx: *const anyopaque, key: []const u8) bool,
};

pub const LoadOpts = struct {
    vision: bool = false,
    modelopt: bool = false,
    audio_tower: bool = false,
    keep_f16: bool = false,
    skip: ?*const fn (key: []const u8) bool = null,
    keep_key: ?KeepKey = null,
    defer_qwen4_norms: bool = false,
    dsv41: bool = false,
    frozen_deepseek: bool = false,
    shard: []const u8 = "",
    owners: ?*const Owners = null,
    carriers: ?*const Carriers = null,
};

pub const Owners = std.StringHashMapUnmanaged([]const u8);

/// `.weight` key -> the shard of record allowed to place it; null = untracked,
/// placed from any carrier, first copy wins. The fold that fills it: one
/// carrier owns its own key; the index's owner wins when a second carrier
/// proves the fork adopted it; a stale naming entry nulls the key — it never
/// deletes the only copy; with no naming entry a PACKED carrier owns the key
/// (its copy is the loadable arm of the pair beside it) and a float twin
/// retires; two float carriers tie and leave it untracked. Quant leaves ride
/// their weight's carrier of record, except one the index names there — the
/// owner's own pair, which stays whatever the weight proves. A float winner
/// sheds the pair it retired; a packed winner keeps its own.
pub const Carriers = std.StringHashMapUnmanaged(?[]const u8);

/// tensor -> shard from the index's `weight_map`, strings owned by `arena`.
pub fn indexOwners(io: std.Io, arena: std.mem.Allocator, dir: std.Io.Dir) ?Owners {
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", arena, .limited(64 * 1024 * 1024)) catch return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch return null;
    if (parsed != .object) return null;
    const wm = parsed.object.get("weight_map") orelse return null;
    if (wm != .object) return null;
    var out: Owners = .empty;
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) continue;
        // An owner shard that is not on disk claims nothing.
        _ = dir.statFile(io, e.value_ptr.string, .{}) catch continue;
        out.put(arena, e.key_ptr.*, e.value_ptr.string) catch return null;
    }
    return out;
}

const HeaderEntry = struct {
    key: []const u8,
    is_packed: bool,
};

/// One shard header's `.weight` keys parsed out, names leaked to `arena`.
fn headerWeights(arena: std.mem.Allocator, raw: []const u8) []const HeaderEntry {
    var parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch return &.{};
    if (parsed != .object) return &.{};
    var out: std.ArrayList(HeaderEntry) = .empty;
    var it = parsed.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.endsWith(u8, k, ".weight")) continue;
        const dt = if (e.value_ptr.* == .object) e.value_ptr.object.get("dtype") else null;
        const affine = dt != null and dt.? == .string and
            (std.mem.eql(u8, dt.?.string, "U32") or std.mem.eql(u8, dt.?.string, "U8"));
        out.append(arena, .{ .key = k, .is_packed = affine }) catch return out.items;
    }
    return out.items;
}

/// One header's `.weight` key folded into `car` per `Carriers`' rules.
fn foldCarrier(arena: std.mem.Allocator, car: *Carriers, e: HeaderEntry, shard: []const u8, owners: *const Owners) void {
    const k = e.key;
    const gce = car.getOrPut(arena, k) catch return;
    if (!gce.found_existing) {
        gce.key_ptr.* = arena.dupe(u8, k) catch return;
        gce.value_ptr.* = arena.dupe(u8, shard) catch return;
        return;
    }
    if (gce.value_ptr.* == null) return;
    const prior = gce.value_ptr.*.?;
    if (std.mem.eql(u8, prior, shard)) return;
    if (owners.get(k)) |own| {
        gce.value_ptr.* = if (std.mem.eql(u8, own, shard) or std.mem.eql(u8, prior, own)) own else null;
        return;
    }
    if (e.is_packed) {
        gce.value_ptr.* = arena.dupe(u8, shard) catch return;
        return;
    }
    gce.value_ptr.* = prior;
}

/// deepseek_v41 reads its Engram tables from disk per lookup (~100 GB a layer), so they never enter
/// the weight map; the vision tower only when the load asks for it.
pub fn dsv41DropsKey(key: []const u8, vision: bool) bool {
    return (!vision and dsv41VisionKey(key)) or std.mem.indexOf(u8, key, ".engram.embed.") != null;
}

pub fn dsv41VisionKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "vision.") or std.mem.startsWith(u8, key, "aligner.") or std.mem.startsWith(u8, key, "image_");
}

/// Load ONE safetensors file (absolute path) into a Weights map — for
/// sidecar files that live beside the trunk shards (e.g. a root-level
/// `mtp.safetensors`), where a directory scan would sweep in the trunk.
pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);

    const pathz = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(pathz);
    try loadSafetensorsFile(allocator, &weights, pathz, s, .{});

    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} — corrupt or empty safetensors file?\n", .{abs_path});
        return error.NoWeightFiles;
    }
    return weights;
}

pub fn loadWeightsWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, .{ .vision = true });
}

pub fn loadWeightsOpt(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, opts: LoadOpts) !Weights {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    return loadWeightsFromOpenDir(io, allocator, dir, model_dir, opts);
}

/// Load every `*.safetensors` in an already-open `dir` into a Weights map.
/// `model_dir` is the on-disk path string, used both to build the per-file
/// absolute path for `mlx_load_safetensors` and to phrase the error message.
/// Kept apart from `loadWeightsOpt` so the incomplete-checkpoint guard below is
/// unit-testable against a `tmpDir` (mirrors `model_discovery.discoverModelsInDir`).
pub fn loadWeightsFromOpenDir(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8, opts: LoadOpts) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);

    // The index names the shards; anything else is dead weight (issue #274:
    // a pack shipped two shards no weight_map entry names — RAM for nothing)
    // or a foreign file whose parse failure would be an uncatchable MLX abort.
    var referenced = resident.indexShardSet(io, dir);
    defer if (referenced) |*r| resident.freeShardSet(r);

    var scan_arena = std.heap.ArenaAllocator.init(allocator);
    defer scan_arena.deinit();
    var owners: ?Owners = indexOwners(io, scan_arena.allocator(), dir);
    var kept_shards: ?std.StringHashMapUnmanaged(void) = null;
    if (opts.keep_key) |kk| if (owners) |o| {
        var ks: std.StringHashMapUnmanaged(void) = .empty;
        var oit = o.iterator();
        while (oit.next()) |e| {
            if (kk.keep(kk.ctx, e.key_ptr.*)) try ks.put(scan_arena.allocator(), e.value_ptr.*, {});
        }
        kept_shards = ks;
    };
    var carriers: Carriers = .empty;
    var hbuf: []u8 = &.{};
    if (owners) |_| hbuf = scan_arena.allocator().alloc(u8, 1 << 20) catch hbuf;
    var pack = pd.FsPackDir{ .io = io, .root = dir };

    // Pass 1: every shard the load will actually open, headers only — each
    // parsed once — so a duplicated key resolves to its carrier before either
    // shard places. An extra shard the index never names contributes nothing:
    // it never loads, so its keys are not competition for a carrier slot.
    if (owners) |_| {
        var hd = dir.iterate();
        while (hd.next(io) catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            if (referenced) |r| if (!r.contains(entry.name)) continue;
            if (kept_shards) |ks| if (!ks.contains(entry.name)) continue;
            var hlen: usize = 0;
            if (hbuf.len > 0 and pack.packDir().safetensors_header(pack.packDir().ctx, .of(entry.name), hbuf.ptr, hbuf.len, &hlen).isOk()) {
                for (headerWeights(scan_arena.allocator(), hbuf[0..hlen])) |e| {
                    foldCarrier(scan_arena.allocator(), &carriers, e, entry.name, &owners.?);
                }
            }
        }
    }

    var file_count: u32 = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        // Accept regular files AND symlinks: HuggingFace cache snapshots store
        // every weight file as a symlink into ../../blobs/<hash>. mlx_load_safetensors
        // resolves the link at the OS level, so a symlinked *.safetensors loads fine.
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) {
            log.warn("skipping {s}: not named by model.safetensors.index.json\n", .{entry.name});
            continue;
        };
        if (kept_shards) |ks| if (!ks.contains(entry.name)) continue;

        const path_slice = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, entry.name });
        defer allocator.free(path_slice);
        const path = try allocator.dupeSentinel(u8, path_slice, 0);
        defer allocator.free(path);

        log.info("Loading {s}...\n", .{entry.name});
        var shard_opts = opts;
        shard_opts.shard = entry.name;
        if (owners) |*o| {
            shard_opts.owners = o;
            shard_opts.carriers = &carriers;
        }
        try loadSafetensorsFile(allocator, &weights, path, s, shard_opts);
        file_count += 1;
    }
    // A ModelOpt index may name shards in a subdirectory (NVIDIA's `tensors/`); the scan above sees the root only.
    if (opts.modelopt) if (referenced) |r| {
        var kit = r.keyIterator();
        while (kit.next()) |name| {
            if (std.mem.indexOfScalar(u8, name.*, '/') == null or std.mem.indexOf(u8, name.*, "..") != null) continue;
            if (kept_shards) |ks| if (!ks.contains(name.*)) continue;
            const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, name.* }, 0);
            defer allocator.free(path);
            log.info("Loading {s}...\n", .{name.*});
            var shard_opts = opts;
            shard_opts.shard = name.*;
            if (owners) |_| shard_opts.carriers = &carriers;
            try loadSafetensorsFile(allocator, &weights, path, s, shard_opts);
            file_count += 1;
        }
    };

    // Incomplete-checkpoint guard. A dir with config/tokenizer but no (or no
    // usable) *.safetensors is the classic interrupted-download shape: the
    // small files land first, the multi-GB weight shards never finalize. Before
    // this guard the loader returned an empty map and the caller crashed with a
    // misleading `MISSING WEIGHT: <prefix>.embed_tokens.weight` (the first
    // weight looked up) + `unreachable`, pointing at the model arch instead of
    // the download. Fail here with an actionable message, mirroring the
    // tokenizer path's "incomplete download?" hint (see main.zig).
    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} ({d} *.safetensors file(s) found) — the checkpoint looks like an incomplete download (config/tokenizer present, weight shards missing). Re-download the model (e.g. `mlx-serve pull <model>`) or delete the dir and re-fetch.\n", .{ model_dir, file_count });
        return error.NoWeightFiles;
    }

    try viewByteAffineWeights(&weights, s);
    log.info("Loaded {d} weights from {d} file(s)\n", .{ weights.count(), file_count });
    if (!opts.defer_qwen4_norms) reportF16Narrowing();
    return weights;
}

/// An affine weight (`.scales` AND `.biases` beside it) stored as uint8 is MLX's packed
/// uint32 words written byte-wise (Recursive's Flint export); MLX's quantized kernels read
/// uint32 only. NVFP4/MXFP8/FP8 bytes carry no `.biases` and keep their dtype.
pub fn viewByteAffineWeights(weights: *Weights, s: mlx.mlx_stream) !void {
    var buf: [512]u8 = undefined;
    var it = weights.map.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (!std.mem.endsWith(u8, key, ".weight") or mlx.mlx_array_dtype(e.value_ptr.*) != .uint8) continue;
        const shape = mlx.getShape(e.value_ptr.*);
        if (shape.len == 0 or @rem(shape[shape.len - 1], 4) != 0) continue;
        const base = key[0 .. key.len - ".weight".len];
        const scales = std.fmt.bufPrint(&buf, "{s}.scales", .{base}) catch continue;
        if (weights.map.get(scales) == null) continue;
        const biases = std.fmt.bufPrint(&buf, "{s}.biases", .{base}) catch continue;
        if (weights.map.get(biases) == null) continue;
        var words = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_view(&words, e.value_ptr.*, .uint32, s));
        _ = mlx.mlx_array_free(e.value_ptr.*);
        e.value_ptr.* = words;
    }
}

/// Whether a just-loaded f16 tensor must be narrowed to the engine's bf16
/// activation dtype.
///
/// Two shapes qualify, for the same underlying reason — an f16 value that
/// meets a bf16 activation promotes the RESULT to f32:
///
///   - Quant SIDE tensors (scales/biases), which can be 2-D so they are keyed
///     on the suffix. f16 side tensors force gather_qmm/qmatmul onto a ~4x
///     slower mixed-dtype path (hy_v3 2-bit live, 0.70 vs 0.18 ms
///     per 8-expert gather — 1.2 tok/s on the 295B instead of ~15+).
///   - ANY 1-D f16 tensor: a per-channel table (norm weight, bias, A_log,
///     dt_bias) that is multiplied or added straight into the residual. Leave
///     one f16 and the residual turns f32 at the first layer and STAYS f32,
///     so every later weight read is upcast — the Laguna YaRN-mscale class,
///     one level up. Measured on prism-ml/Ternary-Bonsai-27B-mlx-2bit (the
///     only f16 checkpoint on hand, qwen3_5 GDN hybrid): 27.99 -> 23.88
///     ms/forward, 14.7%, three paired boots with cooldown.
///
/// Plain multi-dimensional WEIGHTS keep their dtype. They are matmul
/// OPERANDS, and MLX selects its kernel off that dtype, so narrowing one is a
/// kernel-selection change rather than a promotion fix — measured as a wash
/// here (23.15 vs 23.47 ms, inside boot-to-boot drift), so the minimal rule
/// is the one that ships.
///
/// The cast node stays lazy, so the load-time batch eval materializes bf16
/// directly. Delta from the 3 dropped mantissa bits: cos 0.99999994 — far
/// below any quant noise floor.
pub fn narrowsLoadedF16(key: []const u8, ndim: usize, dtype: mlx.mlx_dtype) bool {
    if (dtype != .float16) return false;
    if (std.mem.endsWith(u8, key, ".suh") or std.mem.endsWith(u8, key, ".svh")) return false;
    if (std.mem.endsWith(u8, key, ".scales") or std.mem.endsWith(u8, key, ".biases")) return true;
    return ndim == 1;
}

/// An f32 layer-norm weight beside bf16 activations (NVIDIA's ModelOpt GLM pack stores
/// `post_attention_layernorm` f32; the loader narrows it for ModelOpt packs only, the one
/// reference measured): `rms_norm` promotes to the weight's dtype, so the MoE reads f32
/// and the fused hyper-connection read declines. Narrowed like the f16 norms; the f32 per-channel
/// state tables (`A_log`, `dt_bias`, `hc_*`, `e_score_correction_bias`) are not norms and stay f32, and a
/// vision tower keeps the f32 its reference runs in.
pub fn narrowsLoadedF32Norm(key: []const u8, ndim: usize, dtype: mlx.mlx_dtype) bool {
    return dtype == .float32 and ndim == 1 and std.mem.indexOf(u8, key, "language_model.") != null and
        (std.mem.endsWith(u8, key, "layernorm.weight") or std.mem.endsWith(u8, key, "language_model.norm.weight"));
}

/// ON for Metal and CUDA: an f16 norm left beside bf16 activations widens the
/// whole residual to f32. OFF for the Omarchy Vulkan backend, which has no
/// bf16 GPU kernel.
pub fn narrow1dDefault(darwin: bool, cuda: bool) bool {
    return darwin or cuda;
}

pub fn narrow1dEnabled() bool {
    if (narrow_1d_cached) |v| return v;
    const on = narrow1dDefault(builtin.os.tag.isDarwin(), mlx.cudaAvailable());
    narrow_1d_cached = on;
    return on;
}

pub fn reportF16Narrowing() void {
    if (narrowed_1d == 0) return;
    log.info("[dtype] narrowed {d} 1-D f16 tables to bf16\n", .{narrowed_1d});
    narrowed_1d = 0;
}

/// Whether a load reads its safetensors past the page cache: the one decision of the load-memory invariant. On
/// Darwin a pack byte becomes memory once, as the MLX buffer that keeps it (`nocache_reader`): MLX's own reader would
/// also leave it in the unified page cache, up to twice the pack at the load's peak. Linux and Windows read cached.
/// One exemption: the frozen in-tree DeepSeek runner (`src/plugins/deepseek_v4*/`) keeps the reader it had, uncached
/// for its `dsv41` shards and cached for every other file of its loads (`frozen_deepseek`, or a map a `dsv41` or
/// `frozen_deepseek` load filled: its Engram residents).
pub fn readsUncached(weights: *const Weights, opts: LoadOpts) bool {
    if (comptime !builtin.os.tag.isDarwin()) return false;
    const frozen = opts.frozen_deepseek or opts.dsv41 or weights.frozen_deepseek;
    return !frozen or opts.dsv41;
}

/// One safetensors file's tensors, lazy and as stored, into `tensors` and its metadata into `meta`, through the
/// reader `readsUncached` picks for a load with no exemption: every other reader of a pack file reads through here.
pub fn readSafetensors(tensors: *mlx.mlx_map_string_to_array, meta: *mlx.mlx_map_string_to_string, path: [*:0]const u8, s: mlx.mlx_stream) !void {
    return readWith(tensors, meta, path, s, comptime builtin.os.tag.isDarwin());
}

fn readWith(tensors: *mlx.mlx_map_string_to_array, meta: *mlx.mlx_map_string_to_string, path: [*:0]const u8, s: mlx.mlx_stream, uncached: bool) !void {
    if (comptime builtin.os.tag.isDarwin()) if (uncached) return @import("nocache_reader.zig").loadSafetensors(tensors, meta, path, s);
    try mlx.check(mlx.mlx_load_safetensors(tensors, meta, path, s));
}

pub fn loadSafetensorsFile(
    allocator: std.mem.Allocator,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    opts: LoadOpts,
) !void {
    var tensor_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensor_map);

    var meta_map = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta_map);

    if (opts.dsv41 or opts.frozen_deepseek) weights.frozen_deepseek = true;
    try readWith(&tensor_map, &meta_map, path, s, readsUncached(weights, opts));

    const iter = mlx.mlx_map_string_to_array_iterator_new(tensor_map);
    defer _ = mlx.mlx_map_string_to_array_iterator_free(iter);

    while (true) {
        var key: ?[*:0]const u8 = null;
        var value = mlx.mlx_array_new();

        const ret = mlx.mlx_map_string_to_array_iterator_next(&key, &value, iter);
        if (ret != 0 or key == null) {
            _ = mlx.mlx_array_free(value);
            break;
        }

        const key_str = std.mem.span(key.?);

        // Placement follows the scan's carrier of record (`Carriers`' rules):
        // a foreign copy drops, a retired leaf is shed below once the placed
        // weight proves float, the owner's own indexed pair stays.
        var shed_leaf_key: ?[]const u8 = null;
        var foreign_copy = false;
        const scan_base: ?[]const u8 = if (baseOf(key_str)) |b| b else if (std.mem.endsWith(u8, key_str, ".weight"))
            key_str[0 .. key_str.len - ".weight".len]
        else
            null;
        if (opts.carriers) |c| {
            if (scan_base) |base| {
                var wbuf: [512]u8 = undefined;
                const wkey = std.fmt.bufPrintSentinel(&wbuf, "{s}.weight", .{base}, 0) catch key_str;
                if (c.get(wkey)) |carrier| {
                    if (carrier) |shard_of_record| {
                        if (!std.mem.eql(u8, shard_of_record, opts.shard)) {
                            // A leaf is a retired pair's only beside a copy of its weight; alone, it is the far half
                            // of a triple a size-based shard split cut in two.
                            foreign_copy = baseOf(key_str) == null or shardCarries(tensor_map, wkey);
                        } else if (baseOf(key_str) != null) {
                            // The owner's own indexed pair stays; it rides.
                            const named_here = if (opts.owners) |o|
                                (o.get(key_str) != null and std.mem.eql(u8, o.get(key_str).?, opts.shard))
                            else
                                false;
                            if (!named_here) shed_leaf_key = base;
                        }
                    } else if (baseOf(key_str) != null) {
                        // An untracked key's leaf rides the first carrier too.
                        shed_leaf_key = base;
                    }
                }
            }
        }
        if (foreign_copy) {
            _ = mlx.mlx_array_free(value);
            continue;
        }
        if (!keepsTensor(key_str, opts) or (if (opts.skip) |skip| skip(key_str) else false) or
            (if (opts.keep_key) |kk| !kk.keep(kk.ctx, key_str) else false) or
            (opts.dsv41 and dsv41DropsKey(key_str, opts.vision)))
        {
            _ = mlx.mlx_array_free(value);
            continue;
        }

        // Read the shape BEFORE the cast frees `value` — a freed handle's
        // ndim is a use-after-free, not a zero.
        const ndim = mlx.mlx_array_ndim(value);
        var final_value = value;
        if (!(opts.defer_qwen4_norms and qwen4NormNeedsFold(key_str)) and
            !opts.keep_f16 and (narrowsLoadedF16(key_str, ndim, mlx.mlx_array_dtype(value)) or (opts.modelopt and narrowsLoadedF32Norm(key_str, ndim, mlx.mlx_array_dtype(value)))) and
            (ndim != 1 or narrow1dEnabled()))
        {
            var cast = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&cast, value, .bfloat16, s));
            _ = mlx.mlx_array_free(value);
            final_value = cast;
            if (ndim == 1) narrowed_1d += 1;
        }

        // oMLX's V4.1 packs nest the text model under `language_model.`: kept under the release's names.
        const name = if (opts.dsv41 and std.mem.startsWith(u8, key_str, dsv41_text_prefix)) key_str[dsv41_text_prefix.len..] else key_str;
        const owned_key = try allocator.dupe(u8, name);
        const gpe = weights.map.getOrPut(owned_key) catch |e| {
            allocator.free(owned_key);
            return e;
        };
        const was_packed = if (gpe.found_existing) isPacked(mlx.mlx_array_dtype(gpe.value_ptr.*)) else false;
        if (gpe.found_existing) {
            _ = mlx.mlx_array_free(gpe.value_ptr.*);
            // The slot keeps its key (same name by construction); the fresh dupe goes.
            allocator.free(owned_key);
        } else {
            gpe.key_ptr.* = owned_key;
        }
        gpe.value_ptr.* = final_value;

        if (std.mem.endsWith(u8, name, ".weight")) {
            // A float winner over a packed copy sheds the pair it retired.
            if (gpe.found_existing and was_packed) shedQuantPairIfFloat(weights, name, opts.owners);
        } else if (shed_leaf_key) |base| {
            // A retired leaf beside a float winner is out, in both orders.
            var float_winner = false;
            var wbuf: [512]u8 = undefined;
            const wkey_buf = std.fmt.bufPrint(&wbuf, "{s}.weight", .{base}) catch name;
            if (weights.map.get(wkey_buf)) |w| {
                if (isFloat(mlx.mlx_array_dtype(w))) float_winner = true;
            }
            if (float_winner) {
                weights.remove(name);
                continue;
            }
        }
    }
}

/// Whether this shard's own tensors hold `key`.
fn shardCarries(tensors: mlx.mlx_map_string_to_array, key: [:0]const u8) bool {
    var probe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probe);
    return mlx.mlx_map_string_to_array_get(&probe, tensors, key.ptr) == 0;
}

/// A float weight dtype: every quantized arm routes a float weight to a
/// kernel that refuses it, so a pair beside a float weight is dead weight.
fn isFloat(dt: mlx.mlx_dtype) bool {
    return switch (dt) {
        .bfloat16, .float16, .float32 => true,
        else => false,
    };
}

/// A packed weight's dtype: the affine layouts an overwrite sheds a pair for.
fn isPacked(dt: mlx.mlx_dtype) bool {
    return switch (dt) {
        .uint32, .uint8 => true,
        else => false,
    };
}

/// The `.weight` a leaf belongs to, when `key` is one.
fn baseOf(key: []const u8) ?[]const u8 {
    for (quant_leaves) |leaf| if (std.mem.endsWith(u8, key, leaf)) return key[0 .. key.len - leaf.len];
    return null;
}

const quant_leaves = [_][]const u8{ ".scales", ".biases", ".weight_scale_inv" };

/// A float `.weight` placement that overwrote a packed copy frees the pair it
/// retired (`Carriers`' rules); the winner's own indexed pair stays.
fn shedQuantPairIfFloat(weights: *Weights, weight_key: []const u8, owners: ?*const Owners) void {
    const w = weights.map.get(weight_key) orelse return;
    if (!isFloat(mlx.mlx_array_dtype(w))) return;
    var buf: [512]u8 = undefined;
    const base = weight_key[0 .. weight_key.len - ".weight".len];
    for (quant_leaves) |leaf| {
        const side = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, leaf }) catch continue;
        // The winner's own indexed pair stays.
        if (owners) |o| if (o.get(weight_key)) |wn| if (o.get(side)) |ln| {
            if (std.mem.eql(u8, ln, wn)) continue;
        };
        weights.remove(side);
    }
}

pub const dsv41_text_prefix = "language_model.";

pub fn qwen4NormNeedsFold(key: []const u8) bool {
    const suffixes = [_][]const u8{
        "hc_norm.weight",      "q_norm.weight",         "k_norm.weight",        "q_layernorm.weight",           "k_layernorm.weight",
        "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
    };
    for (suffixes) |suffix| if (std.mem.endsWith(u8, key, suffix)) return true;
    return false;
}

/// `shouldKeepWeightKey`, plus Qwen3-ASR's `audio_tower.*` under the same media gate.
pub fn keepsTensor(key: []const u8, opts: LoadOpts) bool {
    if (opts.modelopt and modelopt_pack.skipsAtLoad(key)) return false;
    if (opts.audio_tower and opts.vision and std.mem.startsWith(u8, key, "audio_tower.")) return true;
    return shouldKeepWeightKey(key, opts.vision);
}

/// True if the safetensors weight `key` should be retained for the text
/// forward pass. Audio is always dropped; vision is dropped unless
/// `load_vision` is set. MTP-style head tensors (`*.mtp.*`) on Qwen3.5/3.6
/// checkpoints are kept (the binder ignores them, but the loader doesn't
/// need to know that).
pub fn shouldKeepWeightKey(key: []const u8, load_vision: bool) bool {
    // Gemma 4 12B `gemma4_unified` is encoder-free: it ships a tiny vision
    // patch embedder (`vision_embedder.*` + `embed_vision.*`) and a raw-waveform
    // audio projection (`embed_audio.*`) instead of the SigLIP vision tower and
    // conformer audio tower of earlier Gemma 4 variants. Those embedders are
    // wired in src/engines/mlx/vision_encoder.zig (UnifiedEmbedder), so keep them under the same
    // `load_vision` gate as the SigLIP weights (`--no-vision` → text only).
    const is_vision = std.mem.startsWith(u8, key, "vision_tower.") or
        std.mem.startsWith(u8, key, "vision_model.") or
        std.mem.startsWith(u8, key, "vision_projector.") or
        std.mem.startsWith(u8, key, "mlp1.") or
        std.mem.startsWith(u8, key, "embed_vision.") or
        std.mem.startsWith(u8, key, "merger.") or
        std.mem.startsWith(u8, key, "vit_merger.") or
        std.mem.startsWith(u8, key, "vision_embedder.") or
        std.mem.startsWith(u8, key, "embed_audio.") or
        std.mem.startsWith(u8, key, "multi_modal_projector.") or
        std.mem.startsWith(u8, key, "language_model.multi_modal_projector.");
    // The heavy SigLIP-era conformer audio tower is still not wired — drop it.
    const is_audio_tower = std.mem.startsWith(u8, key, "audio_tower.") or
        std.mem.startsWith(u8, key, "language_model.audio_multi_modal_projector.");
    if (is_audio_tower) return false;
    // Muse-Glimmer nests its tower/adapter/projection under "model."; the
    // mlx-community re-nest drops that prefix (its bare "vision_tower." already
    // rides the is_vision gate above). Both follow --no-vision.
    if (!load_vision and (std.mem.startsWith(u8, key, "model.vision_tower.") or
        // LFM2-VL's HF nesting puts the projector one level above its tower.
        std.mem.startsWith(u8, key, "model.multi_modal_projector.") or
        std.mem.startsWith(u8, key, "model.vision_adapter.") or
        std.mem.startsWith(u8, key, "model.vision_projection.") or
        std.mem.startsWith(u8, key, "vision_adapter.") or
        std.mem.startsWith(u8, key, "vision_projection.") or
        // avlp12's Qwen3.8 "Alis" packs spell the Qwen3-VL tower
        // `model.visual.` (pure rename of `vision_tower.`).
        std.mem.startsWith(u8, key, "model.visual."))) return false;
    if (is_vision and !load_vision) return false;
    return true;
}

/// The 1-D arm. A load-time
/// dtype normalization is invisible once the model is up, so a one-boot A/B
/// switch is the only way to attribute a future f16-checkpoint regression to
/// it. The side-tensor arm predates this and is not switchable.
pub var narrow_1d_cached: ?bool = null;

/// Count of 1-D f16 tables narrowed this load — reported once per model so a
/// declined normalization is nameable from the log instead of silently
/// reading as "this checkpoint just isn't f16".
pub var narrowed_1d: usize = 0;

/// A tiny affine-quantized tensor rewritten as the dense `[out, in]` a dense
/// checkpoint ships (untransposed), so the paths keyed on the dense layout
/// (hc prefill, the fused HC read, the softmax_gate fold) serve it too.
pub fn dequantizeSmall(w: *mlx.mlx_array, sc: *mlx.mlx_array, bi: *mlx.mlx_array, in_dim: u32, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !void {
    if (sc.ctx == null or bi.ctx == null) return;
    const qp = affineParamsFromGeometry(w.*, sc.*, in_dim) orelse return;
    var d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_dequantize(&d, w.*, sc.*, bi.*, mlx.mlx_optional_int.some(@intCast(qp.group_size)), mlx.mlx_optional_int.some(@intCast(qp.bits)), "affine", .{ .ctx = null }, .{ .value = mlx.mlx_array_dtype(sc.*), .has_value = true }, s));
    try mlx.check(mlx.mlx_array_eval(d));
    try owned.append(allocator, d);
    w.* = d;
    sc.* = mlx.mlx_array_new();
    bi.* = mlx.mlx_array_new();
}

test "weights load: keep_key skips unowned shards before open and filters boundary shards per tensor" {
    const testing = std.testing;
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const header = "{\"layers.15.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"layers.16.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    var shard_buf: [8 + header.len + 8]u8 = undefined;
    std.mem.writeInt(u64, shard_buf[0..8], header.len, .little);
    @memcpy(shard_buf[8..][0..header.len], header);
    std.mem.writeInt(u32, shard_buf[8 + header.len ..][0..4], @bitCast(@as(f32, 1.5)), .little);
    std.mem.writeInt(u32, shard_buf[8 + header.len + 4 ..][0..4], @bitCast(@as(f32, 2.5)), .little);

    try tmp.dir.writeFile(io, .{ .sub_path = "shard-kept.safetensors", .data = &shard_buf });
    // Corrupt bytes prove the loader never opens a shard whose keys are all rejected by keep_key.
    try tmp.dir.writeFile(io, .{ .sub_path = "shard-unkept.safetensors", .data = "NOT-SAFETENSORS" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"layers.0.w\":\"shard-unkept.safetensors\",\"layers.15.w\":\"shard-kept.safetensors\",\"layers.16.w\":\"shard-kept.safetensors\"}}",
    });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const Filter = struct {
        start: u32,
        fn keep(ctx: *const anyopaque, key: []const u8) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            if (!std.mem.startsWith(u8, key, "layers.")) return false;
            const dot = std.mem.indexOfScalarPos(u8, key, 7, '.') orelse return false;
            const idx = std.fmt.parseInt(u32, key[7..dot], 10) catch return false;
            return idx >= self.start;
        }
    };
    const filter: Filter = .{ .start = 16 };
    var w = try loadWeightsOpt(io, a, dir_path, .{ .keep_key = .{ .ctx = &filter, .keep = &Filter.keep } });
    defer w.deinit();
    try testing.expectEqual(@as(u32, 1), w.count());
    try testing.expect(w.get("layers.16.w") != null);
    try testing.expect(w.get("layers.15.w") == null);
    try testing.expect(w.get("layers.0.w") == null);
}

test "weights load: every load reads past the page cache on macOS; the frozen DeepSeek runner keeps its own reader" {
    const t = std.testing;
    const darwin = comptime builtin.os.tag.isDarwin();
    var plain = Weights.init(t.allocator);
    defer plain.deinit();
    var deepseek = Weights.init(t.allocator);
    defer deepseek.deinit();
    deepseek.frozen_deepseek = true;
    try t.expectEqual(darwin, readsUncached(&plain, .{}));
    try t.expectEqual(darwin, readsUncached(&plain, .{ .vision = true, .keep_f16 = true }));
    // The runner's V4.1 pack shards stay uncached, every other file of its loads cached (its Engram residents).
    try t.expectEqual(darwin, readsUncached(&plain, .{ .dsv41 = true }));
    try t.expectEqual(darwin, readsUncached(&deepseek, .{ .dsv41 = true }));
    try t.expect(!readsUncached(&plain, .{ .frozen_deepseek = true }));
    try t.expect(!readsUncached(&deepseek, .{}));
}

/// Which pages of `path` are in the page cache (caller frees): `mincore` over a read-only map, which faults nothing in.
/// `evict` first drops the file's clean pages (msync MS_SYNC | MS_INVALIDATE over the map, as the box's eviction tool
/// does).
fn residentPagesForTest(path: [:0]const u8, evict: bool) ![]bool {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0) return try std.testing.allocator.alloc(bool, 0);
    const size: usize = @intCast(end);
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    defer std.posix.munmap(map);
    if (evict) try std.posix.msync(map, std.c.MSF.SYNC | std.c.MSF.INVALIDATE);
    const page = std.heap.pageSize();
    const vec = try std.testing.allocator.alloc(u8, (size + page - 1) / page);
    defer std.testing.allocator.free(vec);
    if (std.c.mincore(@ptrCast(map.ptr), size, vec.ptr) != 0) return error.MincoreFailed;
    const out = try std.testing.allocator.alloc(bool, vec.len);
    for (out, vec) |*o, v| o.* = v & 1 != 0;
    return out;
}

/// Bytes of `path` in the page cache.
fn residentBytesForTest(path: [:0]const u8) !u64 {
    const pages = try residentPagesForTest(path, false);
    defer std.testing.allocator.free(pages);
    return std.mem.count(bool, pages, &.{true}) * std.heap.pageSize();
}

/// Prints the cached pages among `pages[from..]` by index, and returns how many there are.
fn cachedPagesForTest(what: []const u8, pages: []const bool, from: usize) usize {
    var n: usize = 0;
    for (pages[from..], from..) |p, i| if (p) {
        if (n == 0) std.debug.print("weights load test: {s}: cached pages", .{what});
        std.debug.print(" {d}", .{i});
        n += 1;
    };
    if (n > 0) std.debug.print(" (of {d})\n", .{pages.len});
    return n;
}

/// `n` f32 tensors `layers.<i>.w` of [256, 4096] (4 MiB each) written to `path` past the page cache, in whole pages: the
/// header is padded with spaces (the format allows it) so the data starts on a 64 KiB boundary. Another process may
/// read a new file's head after it closes (a managed Mac's endpoint security reads its first 32 KiB); the padding keeps
/// those pages in the header, apart from the tensor data. Returns the file size.
fn writeUncachedFixtureForTest(path: [:0]const u8, n: usize) !u64 {
    const a = std.testing.allocator;
    const tensor_bytes: usize = 256 * 4096 * 4;
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    try hdr.writer.writeAll("{");
    for (0..n) |i| try hdr.writer.print("{s}\"layers.{d}.w\":{{\"dtype\":\"F32\",\"shape\":[256,4096],\"data_offsets\":[{d},{d}]}}", .{ if (i > 0) "," else "", i, i * tensor_bytes, (i + 1) * tensor_bytes });
    try hdr.writer.writeAll("}");
    const align_to: usize = 65536;
    const header_len = std.mem.alignForward(usize, 8 + hdr.written().len, align_to) - 8;
    const size = 8 + header_len + n * tensor_bytes;
    const image = try std.heap.page_allocator.alloc(u8, size);
    defer std.heap.page_allocator.free(image);
    std.mem.writeInt(u64, image[0..8], header_len, .little);
    @memset(image[8..][0..header_len], ' ');
    @memcpy(image[8..][0..hdr.written().len], hdr.written());
    for (image[8 + header_len ..], 0..) |*b, i| b.* = @truncate(i *% 2654435761 >> 7);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    if (std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)) != 0) return error.NoCacheFcntl;
    var off: usize = 0;
    while (off < size) {
        const k = std.c.write(fd, image.ptr + off, @min(size - off, 1 << 20));
        if (k <= 0) return error.WriteFailed;
        off += @intCast(k);
    }
    return size;
}

test "weights load: a pack read through the weight reader leaves none of its pages in the page cache" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/model.safetensors", .{dir}, 0);
    defer t.allocator.free(path);
    const n = 16;
    const size = try writeUncachedFixtureForTest(path, n);
    const page = std.heap.pageSize();
    // The tensor data's first page. The header's pages are the reader's own (it reads the header with `read`), and
    // another process may read them (see the fixture), so the test checks the data's pages only.
    const data = (size - n * 256 * 4096 * 4) / page;
    {
        const found = try residentPagesForTest(path, false);
        defer t.allocator.free(found);
        _ = cachedPagesForTest("after the write, before any read here", found, 0);
    }
    // A pack directory (the served path), one file (sidecars and drafters, kit.weights.load), one file as stored (media).
    for (0..3) |which| {
        // Each reader starts from a fixture with no data page cached: a data page found after it is its own.
        const before = try residentPagesForTest(path, true);
        defer t.allocator.free(before);
        if (cachedPagesForTest("data still cached after the eviction", before, data) > 0) return error.FixtureCachedBeforeRead;
        var w = switch (which) {
            0 => try loadWeightsOpt(io, t.allocator, dir, .{}),
            1 => try loadWeightsSingleFile(t.allocator, path),
            else => try resident.loadWeightsFile(t.allocator, dir, "model.safetensors"),
        };
        defer w.deinit();
        try t.expectEqual(@as(u32, n), w.count());
        var it = w.map.valueIterator();
        while (it.next()) |x| try mlx.check(mlx.mlx_array_eval(x.*));
        const after = try residentPagesForTest(path, false);
        defer t.allocator.free(after);
        var label: [64]u8 = undefined;
        const left = cachedPagesForTest(try std.fmt.bufPrint(&label, "reader {d}'s data pages", .{which}), after, data);
        if (left > 0) std.debug.print("weights load test: reader {d} left {d} B of tensor data cached\n", .{ which, left * page });
        try t.expectEqual(@as(usize, 0), left);
    }
    // The frozen DeepSeek runner's reader is MLX's cached one: the probe sees what a cached read leaves.
    var w = Weights.init(t.allocator);
    defer w.deinit();
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    try loadSafetensorsFile(t.allocator, &w, path, s, .{ .frozen_deepseek = true });
    try t.expect(w.frozen_deepseek);
    var it = w.map.valueIterator();
    while (it.next()) |x| try mlx.check(mlx.mlx_array_eval(x.*));
    try t.expect(try residentBytesForTest(path) >= size / 2);
}

test "weights load: a truncated shard fails its load by name instead of panicking at the first read" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    // The header names 2 MiB of data; the file holds 1 MiB of it (a copy cut short).
    const header = "{\"t\":{\"dtype\":\"U8\",\"shape\":[2097152],\"data_offsets\":[0,2097152]}}";
    const cut = try t.allocator.alloc(u8, 8 + header.len + (1 << 20));
    defer t.allocator.free(cut);
    @memset(cut, 0);
    std.mem.writeInt(u64, cut[0..8], header.len, .little);
    @memcpy(cut[8..][0..header.len], header);
    try td.dir.writeFile(io, .{ .sub_path = "cut.safetensors", .data = cut });
    // The header's own length runs past the end of the file.
    var long: [8 + 2]u8 = undefined;
    std.mem.writeInt(u64, long[0..8], 1 << 30, .little);
    @memcpy(long[8..], "{}");
    try td.dir.writeFile(io, .{ .sub_path = "long.safetensors", .data = &long });
    for ([_][]const u8{ "cut.safetensors", "long.safetensors" }) |name| {
        const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ dir, name }, 0);
        defer t.allocator.free(path);
        try t.expectError(error.TruncatedShard, loadWeightsSingleFile(t.allocator, path));
        try t.expectError(error.TruncatedShard, resident.loadWeightsFile(t.allocator, dir, name));
    }
}
