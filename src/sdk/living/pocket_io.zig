//! Living Weights checkpoint persistence:
//!   - Rollback snapshots (`.mlx-slide-original/`) via APFS copy-on-write clone on macOS (copy fallback elsewhere)
//!   - In-place safetensors pocket read/write (`pwrite` on POSIX) for already-widened checkpoints
//!   - Fact graph JSON ledger (`FactGraph`) tracking learned facts, neuron placements, and deletions
//!
//! Ported in concept from TensorFold (Apache-2.0): zig/src/living/shards.zig + memory/

const std = @import("std");
const builtin = @import("builtin");
const slide = @import("../weights/slide.zig");
const affine = @import("affine.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;

pub const snapshot_dir_name = ".mlx-slide-original";
pub const default_graph_name = ".mlx-slide-graph.json";
pub const lock_file_name = ".mlx-slide.lock";

/// POSIX advisory exclusive flock on `<model-dir>/.mlx-slide.lock` (one-teacher folder lock).
/// Both CLI and HTTP teachers acquire this lock, and `Scheduler.ensureLoaded` refuses to load
/// a model directory while `isFolderLocked` returns true.
pub const FolderLock = struct {
    fd: if (builtin.os.tag != .windows) std.posix.fd_t else void,

    pub fn acquire(allocator: Allocator, dir: []const u8) !FolderLock {
        if (comptime builtin.os.tag == .windows) return .{ .fd = {} };
        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, lock_file_name }, 0);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.LockOpenFailed;
        errdefer _ = std.c.close(fd);
        const LOCK_EX: c_int = 2;
        const LOCK_NB: c_int = 4;
        if (std.c.flock(fd, LOCK_EX | LOCK_NB) != 0) return error.FolderLocked;
        return .{ .fd = fd };
    }

    pub fn release(self: FolderLock) void {
        if (comptime builtin.os.tag == .windows) return;
        const LOCK_UN: c_int = 8;
        _ = std.c.flock(self.fd, LOCK_UN);
        _ = std.c.close(self.fd);
    }
};

/// Non-blocking probe: returns true iff a Living Weights teacher currently holds the folder lock
/// on `dir` (never creates the lock file if it does not exist).
pub fn isFolderLocked(allocator: Allocator, dir: []const u8) bool {
    if (comptime builtin.os.tag == .windows) return false;
    const path_z = std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, lock_file_name }, 0) catch return false;
    defer allocator.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    const LOCK_UN: c_int = 8;
    if (std.c.flock(fd, LOCK_EX | LOCK_NB) != 0) return true;
    _ = std.c.flock(fd, LOCK_UN);
    return false;
}

// macOS APFS copy-on-write clonefile(2) — zero extra disk space until mutated.
const clonefile_fn = if (builtin.os.tag == .macos) struct {
    extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: u32) c_int;
}.clonefile else null;

/// Ensures `.mlx-slide-original/` exists with unmodified copies of `config.json`,
/// `model.safetensors.index.json` (if present), and all `.safetensors` shards.
/// No-op if the snapshot already exists.
pub fn ensureSnapshot(gpa: Allocator, io: Io, dir_path: []const u8) !bool {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);

    if (dir.statFile(io, snapshot_dir_name, .{ .follow_symlinks = false })) |_| {
        return false; // snapshot already taken
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return e,
    }

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    // Stage into a temp dir first, then rename so a partial snapshot is never mistaken for complete.
    const tmp_snap = ".mlx-slide-original.tmp";
    dir.deleteTree(io, tmp_snap) catch {};
    var snap = try dir.createDirPathOpen(io, tmp_snap, .{});
    errdefer {
        snap.close(io);
        dir.deleteTree(io, tmp_snap) catch {};
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const keep = std.mem.endsWith(u8, entry.name, ".safetensors") or
            std.mem.eql(u8, entry.name, slide.index_name) or
            std.mem.eql(u8, entry.name, slide.config_name);
        if (!keep) continue;
        try cloneOrCopyFile(a, io, dir_path, entry.name, tmp_snap);
    }
    snap.close(io);
    try dir.rename(tmp_snap, dir, snapshot_dir_name, io);
    return true;
}

/// Restores all files from `.mlx-slide-original/` back into `dir_path`, removes the
/// snapshot directory, any save-pending marker, and the default fact graph.
pub fn rollback(gpa: Allocator, io: Io, dir_path: []const u8) !usize {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    var snap = dir.openDir(io, snapshot_dir_name, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound => return error.NoSnapshot,
        else => return e,
    };
    defer snap.close(io);

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var names: std.ArrayList([]const u8) = .empty;
    var it = snap.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        try names.append(a, try a.dupe(u8, entry.name));
    }
    if (names.items.len == 0) return error.NoSnapshot;

    for (names.items) |name| {
        const tmp_restore = try std.fmt.allocPrint(a, "{s}.mlx-restore.tmp", .{name});
        try copyBetweenDirs(a, io, snap, name, dir, tmp_restore);
        try dir.rename(tmp_restore, dir, name, io);
    }

    dir.deleteFile(io, slide.save_pending_name) catch {};
    dir.deleteFile(io, default_graph_name) catch {};
    try dir.deleteTree(io, snapshot_dir_name);
    return names.items.len;
}

fn cloneOrCopyFile(arena: Allocator, io: Io, dir_path: []const u8, file_name: []const u8, sub_dir: []const u8) !void {
    if (comptime builtin.os.tag == .macos) {
        const src_z = try std.fmt.allocPrintSentinel(arena, "{s}/{s}", .{ dir_path, file_name }, 0);
        const dst_z = try std.fmt.allocPrintSentinel(arena, "{s}/{s}/{s}", .{ dir_path, sub_dir, file_name }, 0);
        if (clonefile_fn(src_z.ptr, dst_z.ptr, 0) == 0) return;
    }
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var dst_dir = try dir.openDir(io, sub_dir, .{});
    defer dst_dir.close(io);
    try copyBetweenDirs(arena, io, dir, file_name, dst_dir, file_name);
}

fn copyBetweenDirs(arena: Allocator, io: Io, src_dir: Io.Dir, src_name: []const u8, dst_dir: Io.Dir, dst_name: []const u8) !void {
    var src = try src_dir.openFile(io, src_name, .{});
    defer src.close(io);
    var dst = try dst_dir.createFile(io, dst_name, .{ .truncate = true });
    defer dst.close(io);

    const buf = try arena.alloc(u8, 1 << 20);
    var pos: u64 = 0;
    while (true) {
        const n = try src.readPositionalAll(io, buf, pos);
        if (n == 0) break;
        try dst.writeStreamingAll(io, buf[0..n]);
        pos += n;
        if (n < buf.len) break;
    }
    try dst.sync(io);
}

// ── in-place pocket tensor read & write ─────────────────────────────────────────────────────

pub const LayerPocket = struct {
    /// Expert index in discovery order (matches layer order).
    expert_idx: usize,
    /// Optional SwiGLU gate rows: `[neurons * hidden]` (null for relu^2 single-input).
    gate: ?[]f32 = null,
    /// Up projection rows as written: `[neurons * hidden]`.
    up: []f32,
    /// Down projection columns: `[neurons * hidden]` (row `k` is neuron `k`'s `[hidden]` output vector).
    down: []f32,
};

/// Reads the pocket slices (`[own .. own + neurons]`) of `layer_indices` from a widened checkpoint
/// into caller-provided `out` buffers (`gate`, `up`, `down`), dequantized to f32.
pub fn readLayerPocket(
    gpa: Allocator,
    io: Io,
    dir_path: []const u8,
    expert_idx: usize,
    hidden: usize,
    gate_out: ?[]f32,
    up_out: []f32,
    down_out: []f32,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const cfg = try slide.inspectConfig(a, io, dir_path);
    const neurons = cfg.learned_neurons orelse return error.NotWidened;
    const own = cfg.width - neurons;
    const disc = try slide.discoverExperts(a, io, dir_path, cfg);
    if (expert_idx >= disc.experts.len) return error.InvalidExpertIndex;
    const ex = disc.experts[expert_idx];
    const q = ex.quant;
    const pw = q.perWord();
    const g = q.group;

    // Input projections (gate_proj / up_proj)
    for (ex.inputs) |proj| {
        const is_gate = std.mem.eql(u8, proj, "gate_proj") or std.mem.eql(u8, proj, "w1");
        const dst = if (is_gate) (gate_out orelse continue) else up_out;
        const w_name = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ ex.base, proj });
        const s_name = try std.fmt.allocPrint(a, "{s}{s}.scales", .{ ex.base, proj });
        const b_name = try std.fmt.allocPrint(a, "{s}{s}.biases", .{ ex.base, proj });

        const w_shard = shardFor(disc, w_name) orelse return error.MissingTensor;
        const s_shard = shardFor(disc, s_name) orelse return error.MissingTensor;
        const b_shard = shardFor(disc, b_name) orelse return error.MissingTensor;

        const w_hdr = try slide.readShardHeader(a, io, dir_path, w_shard);
        const s_hdr = if (std.mem.eql(u8, s_shard, w_shard)) w_hdr else try slide.readShardHeader(a, io, dir_path, s_shard);
        const b_hdr = if (std.mem.eql(u8, b_shard, w_shard)) w_hdr else try slide.readShardHeader(a, io, dir_path, b_shard);

        const w_meta = slide.findTensor(w_hdr, w_name) orelse return error.MissingTensor;
        const s_meta = slide.findTensor(s_hdr, s_name) orelse return error.MissingTensor;
        const b_meta = slide.findTensor(b_hdr, b_name) orelse return error.MissingTensor;
        const kind: affine.Float16Kind = if (std.mem.eql(u8, s_meta.dtype, "F16")) .f16 else .bf16;

        const w_row_bytes = (hidden / pw) * 4;
        const sb_row_bytes = (hidden / g) * 2;
        const w_pocket = try a.alloc(u8, neurons * w_row_bytes);
        const s_pocket = try a.alloc(u8, neurons * sb_row_bytes);
        const b_pocket = try a.alloc(u8, neurons * sb_row_bytes);

        try readRange(io, dir_path, w_shard, w_hdr.data_start + w_meta.begin + own * w_row_bytes, w_pocket);
        try readRange(io, dir_path, s_shard, s_hdr.data_start + s_meta.begin + own * sb_row_bytes, s_pocket);
        try readRange(io, dir_path, b_shard, b_hdr.data_start + b_meta.begin + own * sb_row_bytes, b_pocket);

        const w_words = std.mem.bytesAsSlice(u32, w_pocket);
        const s_halves = std.mem.bytesAsSlice(u16, s_pocket);
        const b_halves = std.mem.bytesAsSlice(u16, b_pocket);
        for (0..neurons) |k| {
            affine.dequantize(
                q,
                kind,
                w_words[k * (hidden / pw) ..][0 .. hidden / pw],
                s_halves[k * (hidden / g) ..][0 .. hidden / g],
                b_halves[k * (hidden / g) ..][0 .. hidden / g],
                dst[k * hidden ..][0..hidden],
            );
        }
    }

    // Output projection (down_proj): [hidden, wide] -> pocket columns [own .. wide]
    {
        const wide = cfg.width;
        const w_name = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ ex.base, ex.output });
        const s_name = try std.fmt.allocPrint(a, "{s}{s}.scales", .{ ex.base, ex.output });
        const b_name = try std.fmt.allocPrint(a, "{s}{s}.biases", .{ ex.base, ex.output });

        const w_shard = shardFor(disc, w_name) orelse return error.MissingTensor;
        const s_shard = shardFor(disc, s_name) orelse return error.MissingTensor;
        const b_shard = shardFor(disc, b_name) orelse return error.MissingTensor;

        const w_hdr = try slide.readShardHeader(a, io, dir_path, w_shard);
        const s_hdr = if (std.mem.eql(u8, s_shard, w_shard)) w_hdr else try slide.readShardHeader(a, io, dir_path, s_shard);
        const b_hdr = if (std.mem.eql(u8, b_shard, w_shard)) w_hdr else try slide.readShardHeader(a, io, dir_path, b_shard);

        const w_meta = slide.findTensor(w_hdr, w_name) orelse return error.MissingTensor;
        const s_meta = slide.findTensor(s_hdr, s_name) orelse return error.MissingTensor;
        const b_meta = slide.findTensor(b_hdr, b_name) orelse return error.MissingTensor;
        const kind: affine.Float16Kind = if (std.mem.eql(u8, s_meta.dtype, "F16")) .f16 else .bf16;

        const dw_all = try a.alloc(u8, w_meta.end - w_meta.begin);
        const ds_all = try a.alloc(u8, s_meta.end - s_meta.begin);
        const db_all = try a.alloc(u8, b_meta.end - b_meta.begin);
        try slide.readTensorBytes(io, dir_path, w_shard, w_hdr.data_start, w_meta, dw_all);
        try slide.readTensorBytes(io, dir_path, s_shard, s_hdr.data_start, s_meta, ds_all);
        try slide.readTensorBytes(io, dir_path, b_shard, b_hdr.data_start, b_meta, db_all);

        const w_words = std.mem.bytesAsSlice(u32, dw_all);
        const s_halves = std.mem.bytesAsSlice(u16, ds_all);
        const b_halves = std.mem.bytesAsSlice(u16, db_all);
        const col = try a.alloc(f32, neurons);
        for (0..hidden) |o| {
            affine.dequantize(
                q,
                kind,
                w_words[o * (wide / pw) + (own / pw) ..][0 .. neurons / pw],
                s_halves[o * (wide / g) + (own / g) ..][0 .. neurons / g],
                b_halves[o * (wide / g) + (own / g) ..][0 .. neurons / g],
                col,
            );
            for (col, 0..) |val, k| down_out[k * hidden + o] = val;
        }
    }
}

/// Quantizes `pockets` and writes them IN-PLACE into an already-widened checkpoint's shards
/// using positional writes (`pwrite` on POSIX). Updates `pockets` in place with the exact
/// dequantized values written to disk so caller memory matches disk bit-for-bit.
pub fn writePocketsInPlace(gpa: Allocator, io: Io, dir_path: []const u8, hidden: usize, pockets: []const LayerPocket) !usize {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    if (try slide.hasSavePending(io, dir_path)) return error.CheckpointSaveUncertain;
    const cfg = try slide.inspectConfig(a, io, dir_path);
    const neurons = cfg.learned_neurons orelse return error.NotWidened;
    const own = cfg.width - neurons;
    const wide = cfg.width;
    const disc = try slide.discoverExperts(a, io, dir_path, cfg);

    var hdr_cache: std.StringArrayHashMapUnmanaged(slide.ShardHeader) = .empty;
    var total_bytes: usize = 0;

    for (pockets) |lp| {
        if (lp.expert_idx >= disc.experts.len) return error.InvalidExpertIndex;
        const ex = disc.experts[lp.expert_idx];
        const q = ex.quant;
        const pw = q.perWord();
        const g = q.group;

        // Input projections: write rows [own .. wide] directly at their byte offset in the shard!
        for (ex.inputs) |proj| {
            const is_gate = std.mem.eql(u8, proj, "gate_proj") or std.mem.eql(u8, proj, "w1");
            const src = if (is_gate) (lp.gate orelse continue) else lp.up;

            const w_name = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ ex.base, proj });
            const s_name = try std.fmt.allocPrint(a, "{s}{s}.scales", .{ ex.base, proj });
            const b_name = try std.fmt.allocPrint(a, "{s}{s}.biases", .{ ex.base, proj });

            const w_shard = shardFor(disc, w_name) orelse return error.MissingTensor;
            const s_shard = shardFor(disc, s_name) orelse return error.MissingTensor;
            const b_shard = shardFor(disc, b_name) orelse return error.MissingTensor;

            const w_hdr = try cachedHeader(a, io, dir_path, w_shard, &hdr_cache);
            const s_hdr = try cachedHeader(a, io, dir_path, s_shard, &hdr_cache);
            const b_hdr = try cachedHeader(a, io, dir_path, b_shard, &hdr_cache);

            const w_meta = slide.findTensor(w_hdr, w_name) orelse return error.MissingTensor;
            const s_meta = slide.findTensor(s_hdr, s_name) orelse return error.MissingTensor;
            const b_meta = slide.findTensor(b_hdr, b_name) orelse return error.MissingTensor;
            const kind: affine.Float16Kind = if (std.mem.eql(u8, s_meta.dtype, "F16")) .f16 else .bf16;

            const w_row_words = hidden / pw;
            const sb_row_groups = hidden / g;
            const w_buf = try a.alloc(u32, neurons * w_row_words);
            const s_buf = try a.alloc(u16, neurons * sb_row_groups);
            const b_buf = try a.alloc(u16, neurons * sb_row_groups);

            for (0..neurons) |k| {
                const row = src[k * hidden ..][0..hidden];
                const rw = w_buf[k * w_row_words ..][0..w_row_words];
                const rs = s_buf[k * sb_row_groups ..][0..sb_row_groups];
                const rb = b_buf[k * sb_row_groups ..][0..sb_row_groups];
                affine.quantize(q, kind, row, rw, rs, rb);
                affine.dequantize(q, kind, rw, rs, rb, row);
            }

            const w_bytes = std.mem.sliceAsBytes(w_buf);
            const s_bytes = std.mem.sliceAsBytes(s_buf);
            const b_bytes = std.mem.sliceAsBytes(b_buf);

            try pwriteAll(a, io, dir_path, w_shard, w_hdr.data_start + w_meta.begin + own * w_row_words * 4, w_bytes);
            try pwriteAll(a, io, dir_path, s_shard, s_hdr.data_start + s_meta.begin + own * sb_row_groups * 2, s_bytes);
            try pwriteAll(a, io, dir_path, b_shard, b_hdr.data_start + b_meta.begin + own * sb_row_groups * 2, b_bytes);
            total_bytes += w_bytes.len + s_bytes.len + b_bytes.len;
        }

        // Output projection: read existing [hidden, wide], overwrite pocket columns [own .. wide], pwrite whole tensor.
        {
            const w_name = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ ex.base, ex.output });
            const s_name = try std.fmt.allocPrint(a, "{s}{s}.scales", .{ ex.base, ex.output });
            const b_name = try std.fmt.allocPrint(a, "{s}{s}.biases", .{ ex.base, ex.output });

            const w_shard = shardFor(disc, w_name) orelse return error.MissingTensor;
            const s_shard = shardFor(disc, s_name) orelse return error.MissingTensor;
            const b_shard = shardFor(disc, b_name) orelse return error.MissingTensor;

            const w_hdr = try cachedHeader(a, io, dir_path, w_shard, &hdr_cache);
            const s_hdr = try cachedHeader(a, io, dir_path, s_shard, &hdr_cache);
            const b_hdr = try cachedHeader(a, io, dir_path, b_shard, &hdr_cache);

            const w_meta = slide.findTensor(w_hdr, w_name) orelse return error.MissingTensor;
            const s_meta = slide.findTensor(s_hdr, s_name) orelse return error.MissingTensor;
            const b_meta = slide.findTensor(b_hdr, b_name) orelse return error.MissingTensor;
            const kind: affine.Float16Kind = if (std.mem.eql(u8, s_meta.dtype, "F16")) .f16 else .bf16;

            const dw_all = try a.alloc(u8, w_meta.end - w_meta.begin);
            const ds_all = try a.alloc(u8, s_meta.end - s_meta.begin);
            const db_all = try a.alloc(u8, b_meta.end - b_meta.begin);
            try slide.readTensorBytes(io, dir_path, w_shard, w_hdr.data_start, w_meta, dw_all);
            try slide.readTensorBytes(io, dir_path, s_shard, s_hdr.data_start, s_meta, ds_all);
            try slide.readTensorBytes(io, dir_path, b_shard, b_hdr.data_start, b_meta, db_all);

            const dw_words = std.mem.bytesAsSlice(u32, dw_all);
            const ds_halves = std.mem.bytesAsSlice(u16, ds_all);
            const db_halves = std.mem.bytesAsSlice(u16, db_all);

            const col = try a.alloc(f32, neurons);
            for (0..hidden) |o| {
                for (col, 0..) |*x, k| x.* = lp.down[k * hidden + o];
                const cw = dw_words[o * (wide / pw) + (own / pw) ..][0 .. neurons / pw];
                const cs = ds_halves[o * (wide / g) + (own / g) ..][0 .. neurons / g];
                const cb = db_halves[o * (wide / g) + (own / g) ..][0 .. neurons / g];
                affine.quantize(q, kind, col, cw, cs, cb);
                affine.dequantize(q, kind, cw, cs, cb, col);
                for (col, 0..) |x, k| lp.down[k * hidden + o] = x;
            }

            try pwriteAll(a, io, dir_path, w_shard, w_hdr.data_start + w_meta.begin, dw_all);
            try pwriteAll(a, io, dir_path, s_shard, s_hdr.data_start + s_meta.begin, ds_all);
            try pwriteAll(a, io, dir_path, b_shard, b_hdr.data_start + b_meta.begin, db_all);
            total_bytes += dw_all.len + ds_all.len + db_all.len;
        }
    }

    return total_bytes;
}

fn shardFor(disc: slide.Discovery, name: []const u8) ?[]const u8 {
    if (!disc.has_index) return slide.single_name;
    const wm = disc.weight_map orelse return null;
    const v = wm.get(name) orelse return null;
    return if (v == .string) v.string else null;
}

fn cachedHeader(a: Allocator, io: Io, dir_path: []const u8, shard_name: []const u8, cache: *std.StringArrayHashMapUnmanaged(slide.ShardHeader)) !slide.ShardHeader {
    if (cache.get(shard_name)) |h| return h;
    const h = try slide.readShardHeader(a, io, dir_path, shard_name);
    try cache.put(a, shard_name, h);
    return h;
}

fn readRange(io: Io, dir_path: []const u8, shard_name: []const u8, offset: usize, out: []u8) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var file = try dir.openFile(io, shard_name, .{});
    defer file.close(io);
    if (try file.readPositionalAll(io, out, @intCast(offset)) != out.len) return error.BadSafetensors;
}

fn pwriteAll(arena: Allocator, io: Io, dir_path: []const u8, shard_name: []const u8, offset: usize, bytes: []const u8) !void {
    if (comptime builtin.os.tag != .windows) {
        const path_z = try std.fmt.allocPrintSentinel(arena, "{s}/{s}", .{ dir_path, shard_name }, 0);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY });
        if (fd < 0) return error.ShardWrite;
        defer _ = std.c.close(fd);
        var done: usize = 0;
        while (done < bytes.len) {
            const chunk = @min(bytes.len - done, 1 << 30);
            const n = std.c.pwrite(fd, bytes.ptr + done, chunk, @intCast(offset + done));
            if (n <= 0) return error.ShardWrite;
            done += @intCast(n);
        }
        if (std.c.fsync(fd) != 0) return error.ShardWrite;
    } else {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        var f = try dir.openFile(io, shard_name, .{ .mode = .read_write });
        defer f.close(io);
        try f.writePositionalAll(io, bytes, @intCast(offset));
        try f.sync(io);
    }
}

// ── FactGraph JSON ledger ───────────────────────────────────────────────────────────────────

pub const Placement = struct {
    layer: usize,
    neuron: usize,
};

pub const FactEntry = struct {
    id: u32,
    text: []u8,
    subject: []u8,
    expected_value: []u8 = &.{},
    questions: [][]u8 = &.{},
    recalled: bool,
    created_at: i64,
    placements: []Placement,

    pub fn deinit(self: *FactEntry, gpa: Allocator) void {
        gpa.free(self.text);
        gpa.free(self.subject);
        if (self.expected_value.len > 0) gpa.free(self.expected_value);
        for (self.questions) |q| gpa.free(q);
        if (self.questions.len > 0) gpa.free(self.questions);
        gpa.free(self.placements);
    }
};

pub const FactGraph = struct {
    next_id: u32 = 1,
    facts: std.ArrayList(FactEntry) = .empty,

    pub fn deinit(self: *FactGraph, gpa: Allocator) void {
        for (self.facts.items) |*f| f.deinit(gpa);
        self.facts.deinit(gpa);
    }

    pub fn load(gpa: Allocator, io: Io, path: []const u8) !FactGraph {
        var g: FactGraph = .{};
        const raw = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20)) catch |e| switch (e) {
            error.FileNotFound => return g,
            else => return e,
        };
        defer gpa.free(raw);

        var parsed = try std.json.parseFromSlice(Value, gpa, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return g;

        if (parsed.value.object.get("next_id")) |nid| {
            if (nid == .integer and nid.integer > 0) g.next_id = @intCast(nid.integer);
        }
        if (parsed.value.object.get("facts")) |arr| {
            if (arr == .array) {
                for (arr.array.items) |item| {
                    if (item != .object) continue;
                    const o = item.object;
                    const id_v = o.get("id") orelse continue;
                    const text_v = o.get("text") orelse continue;
                    if (id_v != .integer or text_v != .string) continue;
                    const subj_s = if (o.get("subject")) |sv| (if (sv == .string) sv.string else "") else "";
                    const val_s = if (o.get("expected_value")) |vv| (if (vv == .string) vv.string else "") else "";
                    const rec = if (o.get("recalled")) |rv| (if (rv == .bool) rv.bool else true) else true;
                    const ts = if (o.get("created_at")) |tv| (if (tv == .integer) tv.integer else 0) else 0;

                    var qs: std.ArrayList([]u8) = .empty;
                    errdefer {
                        for (qs.items) |q| gpa.free(q);
                        qs.deinit(gpa);
                    }
                    if (o.get("questions")) |qv| {
                        if (qv == .array) {
                            for (qv.array.items) |qi| {
                                if (qi == .string and qi.string.len > 0) try qs.append(gpa, try gpa.dupe(u8, qi.string));
                            }
                        }
                    }

                    var pls: std.ArrayList(Placement) = .empty;
                    errdefer pls.deinit(gpa);
                    if (o.get("placements")) |pv| {
                        if (pv == .array) {
                            for (pv.array.items) |pitem| {
                                if (pitem != .object) continue;
                                const l = pitem.object.get("layer") orelse continue;
                                const n = pitem.object.get("neuron") orelse continue;
                                if (l == .integer and n == .integer) {
                                    try pls.append(gpa, .{ .layer = @intCast(l.integer), .neuron = @intCast(n.integer) });
                                }
                            }
                        }
                    }

                    const id: u32 = @intCast(id_v.integer);
                    if (id >= g.next_id) g.next_id = id + 1;
                    try g.facts.append(gpa, .{
                        .id = id,
                        .text = try gpa.dupe(u8, text_v.string),
                        .subject = try gpa.dupe(u8, subj_s),
                        .expected_value = if (val_s.len > 0) try gpa.dupe(u8, val_s) else &.{},
                        .questions = try qs.toOwnedSlice(gpa),
                        .recalled = rec,
                        .created_at = ts,
                        .placements = try pls.toOwnedSlice(gpa),
                    });
                }
            }
        }
        return g;
    }

    pub fn save(self: *const FactGraph, gpa: Allocator, io: Io, path: []const u8) !void {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        const json_bytes = try self.toJson(a);
        const dir_name = std.fs.path.dirname(path) orelse ".";
        const base_name = std.fs.path.basename(path);
        var dir = try Io.Dir.cwd().openDir(io, dir_name, .{});
        defer dir.close(io);
        try slide.writeAtomic(a, io, dir, base_name, json_bytes);
    }

    pub fn toJson(self: *const FactGraph, a: Allocator) ![]u8 {
        var buf: std.ArrayList(u8) = .empty;
        try buf.print(a, "{{\"next_id\":{d},\"facts\":[", .{self.next_id});
        for (self.facts.items, 0..) |f, i| {
            if (i > 0) try buf.append(a, ',');
            const tj = try std.json.Stringify.valueAlloc(a, f.text, .{});
            const sj = try std.json.Stringify.valueAlloc(a, f.subject, .{});
            const vj = try std.json.Stringify.valueAlloc(a, f.expected_value, .{});
            try buf.print(a, "{{\"id\":{d},\"text\":{s},\"subject\":{s},\"expected_value\":{s},\"recalled\":{},\"created_at\":{d},\"questions\":[", .{
                f.id, tj, sj, vj, f.recalled, f.created_at,
            });
            for (f.questions, 0..) |q, qi| {
                if (qi > 0) try buf.append(a, ',');
                try buf.appendSlice(a, try std.json.Stringify.valueAlloc(a, q, .{}));
            }
            try buf.appendSlice(a, "],\"placements\":[");
            for (f.placements, 0..) |p, pi| {
                if (pi > 0) try buf.append(a, ',');
                try buf.print(a, "{{\"layer\":{d},\"neuron\":{d}}}", .{ p.layer, p.neuron });
            }
            try buf.appendSlice(a, "]}");
        }
        try buf.appendSlice(a, "]}");
        return buf.items;
    }

    pub fn isOccupied(self: *const FactGraph, layer: usize, neuron: usize) bool {
        for (self.facts.items) |f| {
            for (f.placements) |p| {
                if (p.layer == layer and p.neuron == neuron) return true;
            }
        }
        return false;
    }

    pub fn addFact(self: *FactGraph, gpa: Allocator, text: []const u8, subject: []const u8, expected_value: []const u8, questions: []const []const u8, recalled: bool, created_at: i64, placements: []const Placement) !u32 {
        const id = self.next_id;
        self.next_id += 1;
        const qs = try gpa.alloc([]u8, questions.len);
        for (questions, 0..) |q, i| qs[i] = try gpa.dupe(u8, q);
        try self.facts.append(gpa, .{
            .id = id,
            .text = try gpa.dupe(u8, text),
            .subject = try gpa.dupe(u8, subject),
            .expected_value = try gpa.dupe(u8, expected_value),
            .questions = qs,
            .recalled = recalled,
            .created_at = created_at,
            .placements = try gpa.dupe(Placement, placements),
        });
        return id;
    }

    pub fn removeFact(self: *FactGraph, gpa: Allocator, id: u32) ?[]Placement {
        for (self.facts.items, 0..) |*f, i| {
            if (f.id == id) {
                const pls = f.placements;
                gpa.free(f.text);
                gpa.free(f.subject);
                if (f.expected_value.len > 0) gpa.free(f.expected_value);
                for (f.questions) |q| gpa.free(q);
                if (f.questions.len > 0) gpa.free(f.questions);
                _ = self.facts.orderedRemove(i);
                return pls;
            }
        }
        return null;
    }
};

// ── unit tests ──────────────────────────────────────────────────────────────────────────────

test "snapshot, in-place pocket write/read round-trip, and rollback restore original bytes" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const d: usize = 128;
    const own: usize = 64;
    const neurons: usize = 64;
    const pw: usize = 8;
    const g: usize = 64;

    const cfg_json =
        \\{
        \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        \\  "text_config": {"hidden_size": 128, "shared_expert_intermediate_size": 64}
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = slide.config_name, .data = cfg_json });

    const z_in_w = try a.alloc(u8, own * (d / pw) * 4);
    @memset(z_in_w, 0x12);
    const z_in_sb = try a.alloc(u8, own * (d / g) * 2);
    @memset(z_in_sb, 0x34);
    const z_dn_w = try a.alloc(u8, d * (own / pw) * 4);
    @memset(z_dn_w, 0x56);
    const z_dn_sb = try a.alloc(u8, d * (own / g) * 2);
    @memset(z_dn_sb, 0x78);

    // Build minimal safetensors file.
    var header_obj: std.json.ObjectMap = .empty;
    const items = [_]struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 }{
        .{ .name = "layers.0.mlp.shared_expert.gate_proj.weight", .dtype = "U32", .shape = &.{ own, d / pw }, .bytes = z_in_w },
        .{ .name = "layers.0.mlp.shared_expert.gate_proj.scales", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = z_in_sb },
        .{ .name = "layers.0.mlp.shared_expert.gate_proj.biases", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = z_in_sb },
        .{ .name = "layers.0.mlp.shared_expert.up_proj.weight", .dtype = "U32", .shape = &.{ own, d / pw }, .bytes = z_in_w },
        .{ .name = "layers.0.mlp.shared_expert.up_proj.scales", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = z_in_sb },
        .{ .name = "layers.0.mlp.shared_expert.up_proj.biases", .dtype = "BF16", .shape = &.{ own, d / g }, .bytes = z_in_sb },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.weight", .dtype = "U32", .shape = &.{ d, own / pw }, .bytes = z_dn_w },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.scales", .dtype = "BF16", .shape = &.{ d, own / g }, .bytes = z_dn_sb },
        .{ .name = "layers.0.mlp.shared_expert.down_proj.biases", .dtype = "BF16", .shape = &.{ d, own / g }, .bytes = z_dn_sb },
    };
    var off: usize = 0;
    for (items) |it| {
        var dims = std.json.Array.init(a);
        for (it.shape) |dim| try dims.append(.{ .integer = @intCast(dim) });
        var offs = std.json.Array.init(a);
        try offs.appendSlice(&.{ .{ .integer = @intCast(off) }, .{ .integer = @intCast(off + it.bytes.len) } });
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "dtype", .{ .string = it.dtype });
        try o.put(a, "shape", .{ .array = dims });
        try o.put(a, "data_offsets", .{ .array = offs });
        try header_obj.put(a, it.name, .{ .object = o });
        off += it.bytes.len;
    }
    const hdr_json = try std.json.Stringify.valueAlloc(a, Value{ .object = header_obj }, .{});
    const padded = std.mem.alignForward(usize, hdr_json.len, 8);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(padded), .little);
    const spaces = try a.alloc(u8, padded - hdr_json.len);
    @memset(spaces, ' ');
    {
        var f = try tmp.dir.createFile(io, slide.single_name, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, &len_le);
        try f.writeStreamingAll(io, hdr_json);
        try f.writeStreamingAll(io, spaces);
        for (items) |it| try f.writeStreamingAll(io, it.bytes);
    }

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 1. Snapshot original before widening.
    try testing.expect(try ensureSnapshot(testing.allocator, io, dir_path));
    try testing.expect(!(try ensureSnapshot(testing.allocator, io, dir_path))); // idempotent

    // 2. Widen pocket.
    _ = try slide.init(testing.allocator, io, dir_path, .{ .neurons = neurons });

    // 3. Write non-zero neuron 0 in-place and read it back bit-exact.
    const gate = try a.alloc(f32, neurons * d);
    const up = try a.alloc(f32, neurons * d);
    const down = try a.alloc(f32, neurons * d);
    @memset(gate, 0);
    @memset(up, 0);
    @memset(down, 0);
    for (0..d) |i| {
        gate[i] = @sin(@as(f32, @floatFromInt(i)) * 0.2) * 0.5;
        up[i] = @cos(@as(f32, @floatFromInt(i)) * 0.2) * 0.05;
        down[i] = (@as(f32, @floatFromInt(i)) - 64.0) * 0.003;
    }
    const written = try writePocketsInPlace(testing.allocator, io, dir_path, d, &.{.{
        .expert_idx = 0,
        .gate = gate,
        .up = up,
        .down = down,
    }});
    try testing.expect(written > 0);

    const r_gate = try a.alloc(f32, neurons * d);
    const r_up = try a.alloc(f32, neurons * d);
    const r_down = try a.alloc(f32, neurons * d);
    try readLayerPocket(testing.allocator, io, dir_path, 0, d, r_gate, r_up, r_down);
    for (gate, r_gate) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);
    for (up, r_up) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);
    for (down, r_down) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);

    // 4. Rollback restores original unwidened config!
    const restored = try rollback(testing.allocator, io, dir_path);
    try testing.expectEqual(@as(usize, 2), restored);
    const st_after = try slide.status(a, io, dir_path);
    try testing.expectEqual(@as(usize, own), st_after.width);
    try testing.expect(st_after.learned_neurons == null);
}

test "FactGraph save, load, and removeFact round-trip" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const graph_path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir_path, default_graph_name });
    defer testing.allocator.free(graph_path);

    var g: FactGraph = .{};
    defer g.deinit(testing.allocator);
    const id1 = try g.addFact(testing.allocator, "Our warehouse robot is called Pebble.", "robot", "Pebble", &.{"What is our warehouse robot called?"}, true, 1700000000, &.{
        .{ .layer = 10, .neuron = 0 },
        .{ .layer = 14, .neuron = 0 },
    });
    try testing.expectEqual(@as(u32, 1), id1);
    try g.save(testing.allocator, io, graph_path);

    var g2 = try FactGraph.load(testing.allocator, io, graph_path);
    defer g2.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), g2.facts.items.len);
    try testing.expectEqualStrings("robot", g2.facts.items[0].subject);
    try testing.expectEqualStrings("Pebble", g2.facts.items[0].expected_value);
    try testing.expectEqual(@as(usize, 1), g2.facts.items[0].questions.len);
    try testing.expectEqual(@as(usize, 2), g2.facts.items[0].placements.len);

    const removed = g2.removeFact(testing.allocator, id1).?;
    defer testing.allocator.free(removed);
    try testing.expectEqual(@as(usize, 2), removed.len);
    try testing.expectEqual(@as(usize, 0), g2.facts.items.len);
}

test "FolderLock blocks concurrent lock and isFolderLocked reflects active teacher" {
    if (comptime builtin.os.tag == .windows) return;
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    try testing.expect(!isFolderLocked(testing.allocator, dir_path));
    const lock = try FolderLock.acquire(testing.allocator, dir_path);
    try testing.expect(isFolderLocked(testing.allocator, dir_path));
    try testing.expectError(error.FolderLocked, FolderLock.acquire(testing.allocator, dir_path));
    lock.release();
    try testing.expect(!isFolderLocked(testing.allocator, dir_path));
}
