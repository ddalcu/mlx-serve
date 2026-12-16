//! The n-gram table embedded in the pack's own shards (oMLX's affine, NVIDIA's NVFP4): index and header reading,
//! geometry and overlap checks, the payload it bills, and the region reads the gather uses.
const std = @import("std");
const crt = @import("../../sdk/util/crt.zig");

pub const max_heads = 32;
/// `head_rows[0..n_heads]`: each n-gram head's own vocabulary, in order, for a pack that stores one shard per head
/// (mlx-lm); a split pack's `shards` equal slices of the padded table ignore it.
pub const EmbeddedSpec = struct { rows: u64, dim: u32, shards: u32, layer_index: u32 = 1, n_heads: u32 = 0, head_rows: [max_heads]u64 = @splat(0) };
pub const EmbeddedInfo = struct { payload_bytes: u64 };
const prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.";
/// oMLX's affine shards and NVIDIA ModelOpt's NVFP4 shards (e2m1 codes, e4m3 scale per 16); `ggml` is a GGUF's
/// table read in place (whole ggml blocks per row, `NgramTable.openGguf`).
/// `trellis`: an `exl3_ngram_trellis` table file (`NgramTable.parseTrellis`), never embedded.
/// `bf16`: shards of plain BF16 rows, weights only (Qwen's release, mlx-lm's unquantized conversion).
/// `fp8`: F8_E4M3 `shard_N.weight` rows plus a BF16 or F32 `weight_scale`; read in place.
pub const Format = enum { affine, nvfp4, ggml, trellis, bf16, fp8 };
const Spelling = struct { layer_prefix: []const u8, shard_marker: []const u8, scale_marker: []const u8, alt_scale_marker: []const u8 = "", fmt: Format, per_head: bool = false };
const spellings = [_]Spelling{
    .{ .layer_prefix = "language_model.model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shards.", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine },
    // `shard_` under `model.language_model.` is NVFP4 (per-shard `weight_scale` + `weight_scale_2`),
    // community FP8 (`weight_scale`) or dense BF16: the weight tensor's dtype classifies it.
    .{ .layer_prefix = "model.language_model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shard_", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale_2", .alt_scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .nvfp4 },
    .{ .layer_prefix = "language_model.model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.shard_", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine },
    // mlx-lm: one embedding per n-gram head, the head's unpadded vocabulary each.
    .{ .layer_prefix = "model.layers.", .shard_marker = ".ple.ple_embedding.ngram_embedding.", .scale_marker = ".ple.ple_embedding.ngram_embedding.weight_scale", .fmt = .affine, .per_head = true },
};
const Part = enum(u2) { weight, scales, biases };

const Key = struct { layer: u32, shard: u32, part: Part, fmt: Format, per_head: bool };

fn parseKey(name: []const u8) ?Key {
    for (spellings) |sp| if (parseKeyAs(name, sp)) |k| return k;
    return null;
}

const ScaleMatch = struct { layer_prefix: []const u8, marker: []const u8, fmt: Format, per_head: bool };

fn isScaleName(name: []const u8) ?ScaleMatch {
    for (spellings) |sp| {
        if (!std.mem.startsWith(u8, name, sp.layer_prefix)) continue;
        if (std.mem.endsWith(u8, name, sp.scale_marker)) return .{ .layer_prefix = sp.layer_prefix, .marker = sp.scale_marker, .fmt = sp.fmt, .per_head = sp.per_head };
        if (sp.alt_scale_marker.len != 0 and std.mem.endsWith(u8, name, sp.alt_scale_marker)) return .{ .layer_prefix = sp.layer_prefix, .marker = sp.alt_scale_marker, .fmt = sp.fmt, .per_head = sp.per_head };
    }
    return null;
}

/// A decimal index as a writer prints it: digits only, no sign, separator or leading zero.
fn canonicalIndex(text: []const u8) ?u32 {
    if (text.len == 0 or (text.len > 1 and text[0] == '0')) return null;
    for (text) |ch| if (!std.ascii.isDigit(ch)) return null;
    return std.fmt.parseInt(u32, text, 10) catch null;
}

fn parseKeyAs(name: []const u8, sp: Spelling) ?Key {
    const layer_prefix = sp.layer_prefix;
    const shard_marker = sp.shard_marker;
    if (!std.mem.startsWith(u8, name, layer_prefix)) return null;
    const tail = name[layer_prefix.len..];
    const marker = std.mem.indexOf(u8, tail, shard_marker) orelse return null;
    const layer = canonicalIndex(tail[0..marker]) orelse return null;
    const rest = tail[marker + shard_marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const shard = canonicalIndex(rest[0..dot]) orelse return null;
    const leaf = rest[dot + 1 ..];
    const part: Part = if (std.mem.eql(u8, leaf, "weight")) .weight else if (std.mem.eql(u8, leaf, if (sp.fmt == .nvfp4) "weight_scale" else "scales")) .scales else if (sp.fmt == .affine and std.mem.eql(u8, leaf, "biases")) .biases else return null;
    return .{ .layer = layer, .shard = shard, .part = part, .fmt = sp.fmt, .per_head = sp.per_head };
}

pub fn embeddedTensorName(name: []const u8) bool {
    return parseKey(name) != null or isScaleName(name) != null;
}

/// Bytes of one scale (bf16 affine, e4m3 nvfp4) and the parts each row has.
pub fn scaleBytes(fmt: Format) usize {
    return if (fmt == .nvfp4) 1 else 2;
}

pub fn partCount(fmt: Format) usize {
    return switch (fmt) {
        .affine => 3,
        .nvfp4 => 2,
        .ggml, .trellis, .bf16, .fp8 => 1,
    };
}

/// The width `wcols` u32 words pack `dim` values at: any affine width `mx.quantize` writes
/// (the table's dim is known, so the words alone decide it), NVFP4 always 4, FP8 always 8.
fn packedBits(form: Format, wcols: u32, dim: u32) ?u32 {
    const total = @as(u64, wcols) * 32;
    if (dim == 0 or total % dim != 0) return null;
    return switch (total / dim) {
        4 => if (form == .bf16) null else 4,
        2, 3, 5, 6 => |b| if (form == .affine) @intCast(b) else null,
        8 => if (form == .affine or form == .fp8) 8 else null,
        16 => if (form == .bf16) 16 else null,
        else => null,
    };
}

pub fn regionsOverlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) bool {
    return a_start < b_end and b_start < a_end;
}

/// F8_E4M3 byte to the bf16 bit pattern, exact because e4m3's 3 mantissa bits fit bf16's 8.
/// null on the NaN encodings (e = 15, m = 7): a table element must be a real value.
pub fn f8e4m3ToBf16(b: u8) ?u16 {
    const sign: u16 = @as(u16, b >> 7) << 15;
    const e: u16 = (b >> 3) & 0xf;
    const m: u16 = b & 7;
    if (e != 0) {
        if (e == 15 and m == 7) return null;
        return sign | (e + 120) << 7 | m << 4;
    }
    if (m == 0) return sign;
    const k: u4 = @intCast(7 - @clz(@as(u8, @intCast(m))));
    return sign | (118 + @as(u16, k)) << 7 | (m - (@as(u16, 1) << k)) << (7 - k);
}

pub const HeaderRegion = struct {
    rows: u64,
    cols: u64,
    start: u64,
    end: u64,

    pub fn overlaps(a: HeaderRegion, b: HeaderRegion) bool {
        return regionsOverlap(a.start, a.end, b.start, b.end);
    }
};

pub const RegionShape = enum { matrix, scalar };

pub fn headerRegion(obj: std.json.ObjectMap, name: []const u8, dtype: []const u8, elem: u64, map_len: usize, data_off: usize, shape_kind: RegionShape) !HeaderRegion {
    const v = obj.get(name) orelse return error.TensorHeader;
    if (v != .object) return error.TensorHeader;
    const dt = v.object.get("dtype") orelse return error.TensorHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.TensorDtype;
    const shape = v.object.get("shape") orelse return error.TensorHeader;
    const offsets = v.object.get("data_offsets") orelse return error.TensorHeader;
    if (shape != .array or offsets != .array or offsets.array.items.len != 2) return error.TensorHeader;
    const dims = shape.array.items;
    if (shape_kind == .matrix and dims.len != 2) return error.TensorHeader;
    if (shape_kind == .scalar and dims.len != 0 and dims.len != 1) return error.TensorHeader;
    const o = offsets.array.items;
    for (o) |x| if (x != .integer) return error.TensorHeader;
    for (dims) |x| if (x != .integer) return error.TensorHeader;
    const rows_i: i64 = if (shape_kind != .matrix) 1 else dims[0].integer;
    const cols_i: i64 = if (shape_kind == .scalar and dims.len == 0) 1 else if (shape_kind != .matrix) dims[0].integer else dims[1].integer;
    if (rows_i <= 0 or cols_i <= 0 or o[0].integer < 0 or o[1].integer < o[0].integer) return error.TensorRegion;
    if (shape_kind == .scalar and cols_i != 1) return error.TensorRegion;
    const r: HeaderRegion = .{ .rows = @intCast(rows_i), .cols = @intCast(cols_i), .start = @intCast(o[0].integer), .end = @intCast(o[1].integer) };
    const need = std.math.mul(u64, std.math.mul(u64, r.rows, r.cols) catch return error.TensorRegion, elem) catch return error.TensorRegion;
    if (r.end - r.start != need) return error.TensorRegion;
    const abs_end = std.math.add(u64, data_off, r.end) catch return error.TensorTruncated;
    if (abs_end > map_len) return error.TensorTruncated;
    return r;
}

const Candidate = struct {
    names: [3]?[]const u8 = .{ null, null, null },
    files: [3]?[]const u8 = .{ null, null, null },
};

const Tensor = struct {
    file: usize,
    off: usize,
    len: usize,
    rows: u64,
    cols: u32,
};

const Shard = struct {
    first: u64,
    rows: u64,
    parts: [3]Tensor,
};

const File = struct {
    fd: c_int,
    map: []align(std.heap.page_size_min) const u8,
    obj: std.json.ObjectMap,
    data_off: usize,
};

pub const RowParts = struct {
    weight: []const u8,
    scales: []const u8,
    biases: []const u8,
};

pub const Region = struct { fd: c_int, off: u64, len: u64 };

pub const EmbeddedTable = struct {
    arena: std.heap.ArenaAllocator,
    files: []File,
    shards: []Shard,
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    wcols: u32,
    scols: u32,
    payload_bytes: u64,
    /// The pack's global `weight_scale`: oMLX stores the table unscaled and
    /// multiplies every gathered row by it (1.0 when absent).
    scale: f32 = 1.0,
    fmt: Format = .affine,
    /// True when an `.affine` table stores `scales`/`biases` as IEEE F16 instead of BF16.
    scale_f16: bool = false,

    pub fn close(self: *EmbeddedTable) void {
        for (self.files) |f| {
            if (!(comptime @import("builtin").os.tag == .windows)) std.posix.munmap(f.map); // never mapped on Windows
            crt.close(f.fd);
        }
        self.arena.deinit();
    }

    fn locate(self: *const EmbeddedTable, row: u64) struct { shard: *const Shard, local: u64 } {
        std.debug.assert(row < self.rows);
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.shards[mid].first <= row) lo = mid else hi = mid;
        }
        return .{ .shard = &self.shards[lo], .local = row - self.shards[lo].first };
    }

    pub fn rowParts(self: *const EmbeddedTable, row: u64) RowParts {
        const where = self.locate(row);
        const p = where.shard.parts;
        const wlen: usize = self.wcols * 4;
        const slen: usize = self.scols * scaleBytes(self.fmt);
        return .{
            .weight = self.files[p[0].file].map[p[0].off + where.local * wlen ..][0..wlen],
            .scales = if (self.fmt == .bf16 or self.fmt == .fp8) &.{} else self.files[p[1].file].map[p[1].off + where.local * slen ..][0..slen],
            .biases = if (self.fmt != .affine) &.{} else self.files[p[2].file].map[p[2].off + where.local * slen ..][0..slen],
        };
    }

    /// The `i`-th byte range a gather reads (each shard's three parts), null past the last.
    pub fn region(self: *const EmbeddedTable, i: usize) ?Region {
        const n = partCount(self.fmt);
        if (i >= self.shards.len * n) return null;
        const t = self.shards[i / n].parts[i % n];
        return .{ .fd = self.files[t.file].fd, .off = t.off, .len = t.len };
    }

    /// Bytes of the contiguous `weight | scales | biases` layout `repackInto` writes.
    pub fn repackedLen(self: *const EmbeddedTable) u64 {
        return self.rows * (@as(u64, self.wcols) * 4 + @as(u64, self.scols) * scaleBytes(self.fmt) * (partCount(self.fmt) - 1));
    }

    /// Copy every shard into `dst` as one `weight | scales | biases` table by global row, the
    /// layout of `ngram_table.bin`. Reads bypass the page cache: the copy is the resident one.
    pub fn repackInto(self: *const EmbeddedTable, dst: []u8) !void {
        if (dst.len < self.repackedLen()) return error.EmbeddedPleRepackShort;
        const wl: u64 = @as(u64, self.wcols) * 4;
        const sl: u64 = @as(u64, self.scols) * scaleBytes(self.fmt);
        const base = [3]u64{ 0, self.rows * wl, self.rows * (wl + sl) };
        const row_len = [3]u64{ wl, sl, sl };
        for (self.shards) |shard| for (shard.parts[0..partCount(self.fmt)], 0..) |t, p| {
            const fd = self.files[t.file].fd;
            const out = dst[@intCast(base[p] + shard.first * row_len[p])..][0..t.len];
            // F_NOCACHE is Darwin-only; Linux reads through the page cache.
            const nocache = comptime @import("builtin").os.tag.isDarwin();
            if (nocache) _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            defer if (nocache) {
                _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 0));
            };
            var done: usize = 0;
            while (done < out.len) {
                const want = @min(out.len - done, 1 << 30);
                const got = crt.pread(fd, out[done..].ptr, want, @intCast(t.off + done));
                if (got <= 0) return error.EmbeddedPleRead;
                done += @intCast(got);
            }
        };
    }

    pub fn preadPart(self: *const EmbeddedTable, row: u64, part: usize, dst: []u8) bool {
        const where = self.locate(row);
        const t = where.shard.parts[part];
        if (dst.len != t.len / t.rows) return false;
        const off = t.off + where.local * dst.len;
        return crt.pread(self.files[t.file].fd, dst.ptr, dst.len, @intCast(off)) == @as(isize, @intCast(dst.len));
    }
};

/// A shard the index names: a relative path, a subdirectory allowed (NVIDIA's `tensors/`).
fn validFileName(name: []const u8) bool {
    return name.len > 0 and std.mem.endsWith(u8, name, ".safetensors") and name[0] != '/' and std.mem.indexOfScalar(u8, name, '\\') == null and std.mem.indexOf(u8, name, "..") == null;
}

fn openFile(a: std.mem.Allocator, model_dir: []const u8, name: []const u8) !File {
    if (!validFileName(name)) return error.EmbeddedPleIndex;
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const full = std.fmt.bufPrint(&path, "{s}/{s}", .{ model_dir, name }) catch return error.NameTooLong;
    if (full.len >= path.len) return error.NameTooLong;
    path[full.len] = 0;
    const fd = crt.openRead(path[0..full.len :0]);
    if (fd < 0) return error.FileNotFound;
    errdefer crt.close(fd);
    const end = crt.seekEnd(fd);
    if (end < 8) return error.EmbeddedPleHeader;
    const size: usize = @intCast(end);
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    errdefer std.posix.munmap(map);
    const hlen = std.mem.readInt(u64, map[0..8], .little);
    if (hlen == 0 or hlen > 64 * 1024 * 1024 or hlen > size - 8) return error.EmbeddedPleHeader;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, map[8 .. 8 + @as(usize, @intCast(hlen))], .{}) catch return error.EmbeddedPleHeader;
    if (parsed != .object) return error.EmbeddedPleHeader;
    return .{ .fd = fd, .map = map, .obj = parsed.object, .data_off = 8 + @as(usize, @intCast(hlen)) };
}

fn tensor(file: File, file_id: usize, name: []const u8, dtype: []const u8, elem: u64) !Tensor {
    const region = headerRegion(file.obj, name, dtype, elem, file.map.len, file.data_off, .matrix) catch |err| return switch (err) {
        error.TensorHeader => error.EmbeddedPleHeader,
        error.TensorDtype => error.EmbeddedPleDtype,
        error.TensorRegion, error.TensorTruncated => error.EmbeddedPleRegion,
    };
    if (region.cols > std.math.maxInt(u32)) return error.EmbeddedPleRegion;
    return .{ .file = file_id, .off = file.data_off + @as(usize, @intCast(region.start)), .len = @intCast(region.end - region.start), .rows = region.rows, .cols = @intCast(region.cols) };
}

fn tensorDtype(file: File, name: []const u8) ![]const u8 {
    const v = file.obj.get(name) orelse return error.EmbeddedPleHeader;
    if (v != .object) return error.EmbeddedPleHeader;
    const dt = v.object.get("dtype") orelse return error.EmbeddedPleHeader;
    if (dt != .string) return error.EmbeddedPleHeader;
    return dt.string;
}

pub fn openEmbedded(model_dir: []const u8, expected: EmbeddedSpec) !?EmbeddedTable {
    if (comptime @import("builtin").os.tag == .windows) return null; // pread/mmap gather is POSIX-only
    if (expected.rows == 0 or expected.dim == 0 or expected.shards == 0 or expected.shards > 1024 or expected.n_heads > max_heads) return error.EmbeddedPleSpec;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    const index = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 * 1024 * 1024)) catch return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, index, .{}) catch return error.EmbeddedPleIndex;
    if (parsed != .object) return error.EmbeddedPleIndex;
    const weights = parsed.object.get("weight_map") orelse return error.EmbeddedPleIndex;
    if (weights != .object) return error.EmbeddedPleIndex;
    const candidates = try a.alloc(Candidate, @max(expected.shards, expected.n_heads));
    for (candidates) |*c| c.* = .{};
    var fmt: ?Format = null;
    var per_head = false;
    var scale_name: []const u8 = "";
    var scale_file: ?[]const u8 = null;
    var found: usize = 0;
    var scale_parts: usize = 0;
    var it = weights.object.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (isScaleName(name)) |m| {
            if (fmt != null and (fmt.? != m.fmt or per_head != m.per_head)) return error.EmbeddedPleIndex;
            fmt = m.fmt;
            per_head = m.per_head;
            if (!std.mem.eql(u8, name, try std.fmt.allocPrint(a, "{s}{d}{s}", .{ m.layer_prefix, expected.layer_index, m.marker })) or entry.value_ptr.* != .string) return error.EmbeddedPleIndex;
            if (scale_file != null) return error.EmbeddedPleDuplicate;
            scale_name = name;
            scale_file = entry.value_ptr.string;
            continue;
        }
        const key = parseKey(name) orelse {
            for (spellings) |sp| if (std.mem.startsWith(u8, name, sp.layer_prefix) and std.mem.indexOf(u8, name, sp.shard_marker) != null) return error.EmbeddedPleIndex;
            continue;
        };
        if (fmt != null and (fmt.? != key.fmt or per_head != key.per_head)) return error.EmbeddedPleIndex;
        fmt = key.fmt;
        per_head = key.per_head;
        const bound = if (per_head) expected.n_heads else expected.shards;
        if (key.layer != expected.layer_index or key.shard >= bound or entry.value_ptr.* != .string) return error.EmbeddedPleIndex;
        const part = @backingInt(key.part);
        if (key.part != .weight) scale_parts += 1;
        const c = &candidates[key.shard];
        if (c.names[part] != null) return error.EmbeddedPleDuplicate;
        c.names[part] = name;
        c.files[part] = entry.value_ptr.string;
        found += 1;
    }
    if (found == 0) {
        arena.deinit();
        return null;
    }
    const nshards: usize = if (per_head) expected.n_heads else expected.shards;
    var files: std.ArrayList(File) = .empty;
    errdefer for (files.items) |file| {
        std.posix.munmap(file.map);
        crt.close(file.fd);
    };
    var file_ids: std.StringHashMapUnmanaged(usize) = .empty;
    const openNamed = struct {
        fn call(fs: *std.ArrayList(File), ids: *std.StringHashMapUnmanaged(usize), aa: std.mem.Allocator, model_dir_: []const u8, file_name: []const u8) !usize {
            if (ids.get(file_name)) |existing| return existing;
            const f = try openFile(aa, model_dir_, file_name);
            const next = fs.items.len;
            try fs.append(aa, f);
            try ids.put(aa, file_name, next);
            return next;
        }
    }.call;
    // `shard_N.weight` names NVFP4, community F8_E4M3 and dense BF16 tables alike;
    // per-shard scale parts pin NVFP4, else the weight tensor's own dtype classifies it.
    var form = fmt.?;
    if (form == .nvfp4 and scale_parts == 0) {
        const id = try openNamed(&files, &file_ids, a, model_dir, candidates[0].files[0] orelse return error.EmbeddedPleMissing);
        const dt = try tensorDtype(files.items[id], candidates[0].names[0] orelse return error.EmbeddedPleMissing);
        form = if (std.mem.eql(u8, dt, "F8_E4M3")) .fp8 else if (std.mem.eql(u8, dt, "BF16")) .bf16 else if (std.mem.eql(u8, dt, "U8")) .nvfp4 else return error.EmbeddedPleDtype;
    }
    const nparts = partCount(form);
    if (found != nshards * nparts) return error.EmbeddedPleMissing;
    const shards = try a.alloc(Shard, nshards);
    var first: u64 = 0;
    var payload: u64 = 0;
    var wcols: u32 = 0;
    var scols: u32 = 0;
    var group_size: u32 = 0;
    var affine_scale_dtype: ?[]const u8 = null;
    for (candidates[0..nshards], 0..) |c, i| {
        var parts: [3]Tensor = undefined;
        for (0..nparts) |p| {
            const name = c.names[p] orelse return error.EmbeddedPleMissing;
            const file_name = c.files[p] orelse return error.EmbeddedPleMissing;
            const id = try openNamed(&files, &file_ids, a, model_dir, file_name);
            parts[p] = switch (form) {
                .nvfp4 => try tensor(files.items[id], id, name, if (p == 0) "U8" else "F8_E4M3", 1),
                .bf16 => try tensor(files.items[id], id, name, "BF16", 2),
                .fp8 => try tensor(files.items[id], id, name, "F8_E4M3", 1),
                else => blk: {
                    if (p == 0) break :blk try tensor(files.items[id], id, name, "U32", 4);
                    if (affine_scale_dtype) |dt| break :blk try tensor(files.items[id], id, name, dt, 2);
                    if (tensor(files.items[id], id, name, "BF16", 2)) |t| {
                        affine_scale_dtype = "BF16";
                        break :blk t;
                    } else |err| {
                        if (err != error.EmbeddedPleDtype) return err;
                        const t = try tensor(files.items[id], id, name, "F16", 2);
                        affine_scale_dtype = "F16";
                        break :blk t;
                    }
                },
            };
            payload = std.math.add(u64, payload, parts[p].len) catch return error.EmbeddedPleRegion;
        }
        // Rows are read as u32 words: NVFP4 packs 4 bytes, BF16 2 values per word.
        const none: Tensor = .{ .file = parts[0].file, .off = parts[0].off, .len = 0, .rows = parts[0].rows, .cols = 0 };
        if (form == .nvfp4) {
            if (parts[0].cols % 4 != 0) return error.EmbeddedPleGeometry;
            parts[0].cols /= 4;
            parts[2] = none;
        } else if (form == .bf16) {
            if (parts[0].cols != expected.dim or parts[0].cols % 2 != 0) return error.EmbeddedPleGeometry;
            parts[0].cols /= 2;
            parts[1] = none;
            parts[2] = none;
        } else if (form == .fp8) {
            // One byte an element: a row is `dim` bytes, `dim / 4` u32 words.
            if (parts[0].cols != expected.dim or parts[0].cols % 4 != 0) return error.EmbeddedPleGeometry;
            parts[0].cols /= 4;
            parts[1] = none;
            parts[2] = none;
        }
        if (parts[0].rows != parts[1].rows or parts[0].rows != parts[2].rows or (form == .affine and parts[1].cols != parts[2].cols)) return error.EmbeddedPleRegion;
        if (packedBits(form, parts[0].cols, expected.dim) == null) return error.EmbeddedPleGeometry;
        const gs: u32 = if (form == .bf16 or form == .fp8) 0 else blk: {
            if (parts[1].cols == 0 or expected.dim % parts[1].cols != 0) return error.EmbeddedPleGeometry;
            break :blk expected.dim / parts[1].cols;
        };
        // The NVFP4 readers (CPU dequant, GPU gather) are written for 16-value groups only.
        if ((form != .bf16 and form != .fp8 and (gs == 0 or gs > 1024)) or (form == .nvfp4 and gs != 16) or (i != 0 and (parts[0].cols != wcols or parts[1].cols != scols or gs != group_size))) return error.EmbeddedPleGeometry;
        for (parts[0..nparts], 0..) |p, x| for (parts[0..x]) |q| {
            if (p.file == q.file and regionsOverlap(p.off, p.off + p.len, q.off, q.off + q.len)) return error.EmbeddedPleOverlap;
        };
        if (per_head and parts[0].rows != expected.head_rows[i]) return error.EmbeddedPleGeometry;
        shards[i] = .{ .first = first, .rows = parts[0].rows, .parts = parts };
        first = std.math.add(u64, first, parts[0].rows) catch return error.EmbeddedPleRegion;
        wcols = parts[0].cols;
        scols = parts[1].cols;
        group_size = gs;
    }
    // A per-head pack drops the padded tail no hash reaches.
    if (if (per_head) first > expected.rows else first != expected.rows) return error.EmbeddedPleGeometry;
    for (shards, 0..) |shard, i| for (shard.parts[0..nparts]) |p| {
        for (shards[0..i]) |prior| for (prior.parts[0..nparts]) |q| {
            if (p.file == q.file and regionsOverlap(p.off, p.off + p.len, q.off, q.off + q.len)) return error.EmbeddedPleOverlap;
        };
    };
    var scale: f32 = 1.0;
    if (scale_file) |file_name| {
        if (form == .fp8 and std.mem.endsWith(u8, scale_name, ".weight_scale_2")) return error.EmbeddedPleIndex;
        const id = try openNamed(&files, &file_ids, a, model_dir, file_name);
        const file = files.items[id];
        const scale_f32 = form == .nvfp4 or (form == .fp8 and std.mem.eql(u8, try tensorDtype(file, scale_name), "F32"));
        const region = headerRegion(file.obj, scale_name, if (scale_f32) "F32" else "BF16", if (scale_f32) 4 else 2, file.map.len, file.data_off, .scalar) catch |err| return switch (err) {
            error.TensorHeader => error.EmbeddedPleHeader,
            error.TensorDtype => error.EmbeddedPleDtype,
            error.TensorRegion, error.TensorTruncated => error.EmbeddedPleRegion,
        };
        for (shards) |shard| for (shard.parts[0..nparts]) |part| {
            if (part.file == id and regionsOverlap(region.start, region.end, part.off - file.data_off, part.off + part.len - file.data_off)) return error.EmbeddedPleOverlap;
        };
        const off = file.data_off + @as(usize, @intCast(region.start));
        scale = if (scale_f32) @bitCast(std.mem.readInt(u32, file.map[off..][0..4], .little)) else @bitCast(@as(u32, std.mem.readInt(u16, file.map[off..][0..2], .little)) << 16);
        if (!std.math.isFinite(scale) or scale <= 0) return error.EmbeddedPleWeightScale;
        payload = std.math.add(u64, payload, region.end - region.start) catch return error.EmbeddedPleRegion;
    }
    return .{ .arena = arena, .files = files.items, .shards = shards, .rows = first, .dim = expected.dim, .bits = packedBits(form, wcols, expected.dim).?, .group_size = group_size, .wcols = wcols, .scols = scols, .payload_bytes = payload, .scale = scale, .fmt = form, .scale_f16 = if (affine_scale_dtype) |dt| std.mem.eql(u8, dt, "F16") else false };
}

pub fn inspectEmbedded(model_dir: []const u8, expected: EmbeddedSpec) !?EmbeddedInfo {
    var table = (try openEmbedded(model_dir, expected)) orelse return null;
    defer table.close();
    return .{ .payload_bytes = table.payload_bytes };
}

pub const FixtureVariant = enum { valid, missing, duplicate, extra, dtype, bounds, overlap, scale_unit, scale_scalar, scale_nonunit, scale_dtype, scale_shape, scale_overlap };

pub fn writeFixture(td: *std.testing.TmpDir, variant: FixtureVariant) !void {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}2.biases\":\"a.safetensors\",\"{s}0.weight\":\"a.safetensors\",\"{s}1.weight\":\"b.safetensors\",\"{s}2.weight\":\"a.safetensors\",\"{s}0.scales\":\"a.safetensors\",\"{s}1.scales\":\"b.safetensors\",\"{s}0.biases\":\"a.safetensors\",\"{s}2.scales\":\"a.safetensors\"{s}}}}}", .{ prefix, prefix, prefix, prefix, prefix, prefix, prefix, prefix, if (variant == .missing) "" else if (variant == .duplicate) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight\":\"a.safetensors\",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases\":\"b.safetensors\"" else if (variant == .extra) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases\":\"b.safetensors\",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.3.weight\":\"a.safetensors\"" else if (@backingInt(variant) >= @backingInt(FixtureVariant.scale_unit)) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases\":\"b.safetensors\",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"a.safetensors\"" else ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases\":\"b.safetensors\"" });
    defer a.free(index);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    const header_a = try std.fmt.allocPrint(a, "{{\"{s}2.biases\":{{\"dtype\":\"BF16\",\"shape\":[3,1],\"data_offsets\":[0,6]}}," ++
        "\"{s}0.weight\":{{\"dtype\":\"{s}\",\"shape\":[2,4],\"data_offsets\":[6,38]}}," ++
        "\"{s}2.weight\":{{\"dtype\":\"U32\",\"shape\":[3,4],\"data_offsets\":[{d},{d}]}}," ++
        "\"{s}0.scales\":{{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[86,90]}}," ++
        "\"{s}0.biases\":{{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[{d},{d}]}}," ++
        "\"{s}2.scales\":{{\"dtype\":\"BF16\",\"shape\":[3,1],\"data_offsets\":[94,100]}}{s}}}", .{ prefix, prefix, if (variant == .dtype) "F32" else "U32", prefix, if (variant == .bounds) @as(u32, 999) else 38, if (variant == .bounds) @as(u32, 1047) else 86, prefix, prefix, if (variant == .overlap) @as(u32, 88) else 90, if (variant == .overlap) @as(u32, 92) else 94, prefix, if (@backingInt(variant) >= @backingInt(FixtureVariant.scale_unit)) if (variant == .scale_dtype) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[100,102]}" else if (variant == .scale_shape) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[100,102]}" else if (variant == .scale_scalar) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[],\"data_offsets\":[100,102]}" else if (variant == .scale_overlap) ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[98,100]}" else ",\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[100,102]}" else "" });
    defer a.free(header_a);
    const header_b = try std.fmt.allocPrint(a, "{{\"{s}1.scales\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[0,2]}}," ++
        "\"{s}1.weight\":{{\"dtype\":\"U32\",\"shape\":[1,4],\"data_offsets\":[2,18]}}," ++
        "\"{s}1.biases\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[18,20]}}}}", .{ prefix, prefix, prefix });
    defer a.free(header_b);
    var data_a: [102]u8 = @splat(0);
    @memset(data_a[6..22], 0x00);
    @memset(data_a[22..38], 0x11);
    @memset(data_a[38..54], 0x33);
    @memset(data_a[54..70], 0x44);
    @memset(data_a[70..86], 0x55);
    for ([_]usize{ 86, 88, 94, 96, 98 }) |off| std.mem.writeInt(u16, data_a[off..][0..2], 0x3f80, .little);
    std.mem.writeInt(u16, data_a[100..102], if (variant == .scale_nonunit) 0x4000 else 0x3f80, .little);
    var data_b: [20]u8 = @splat(0);
    std.mem.writeInt(u16, data_b[0..2], 0x3f80, .little);
    @memset(data_b[2..18], 0x22);
    try writeSafetensors(td, "a.safetensors", header_a, data_a[0..if (@backingInt(variant) >= @backingInt(FixtureVariant.scale_unit)) 102 else 100]);
    try writeSafetensors(td, "b.safetensors", header_b, &data_b);
}

/// One affine shard of two rows at dim 32, group 32, packed at `bits`: row 0 mixed codes (values
/// straddle words at 3/5/6 bits), row 1 all ones, scale 1.0, bias 0.
pub fn writeAffineFixture(td: *std.testing.TmpDir, bits: u32) !void {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ prefix ++ "0.weight\":\"a.safetensors\",\"" ++ prefix ++ "0.scales\":\"a.safetensors\",\"" ++ prefix ++ "0.biases\":\"a.safetensors\"}}" });
    const wbytes = 2 * bits * 4;
    const header = try std.fmt.allocPrint(a, "{{\"{s}0.weight\":{{\"dtype\":\"U32\",\"shape\":[2,{d}],\"data_offsets\":[0,{d}]}}," ++
        "\"{s}0.scales\":{{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[{d},{d}]}}," ++
        "\"{s}0.biases\":{{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[{d},{d}]}}}}", .{ prefix, bits, wbytes, prefix, wbytes, wbytes + 4, prefix, wbytes + 4, wbytes + 8 });
    defer a.free(header);
    const data = try a.alloc(u8, wbytes + 8);
    defer a.free(data);
    for (data[0 .. wbytes / 2], 0..) |*b, i| b.* = @truncate(i *% 0x9d +% 0x35);
    @memset(data[wbytes / 2 .. wbytes], 0xff);
    @memset(data[wbytes..], 0);
    for (0..2) |r| std.mem.writeInt(u16, data[wbytes + r * 2 ..][0..2], 0x3f80, .little);
    try writeSafetensors(td, "a.safetensors", header, data);
}

/// Qwen's release: a dense BF16 table in `shard_N.weight` rows, no scales. Rows 0-1 in shard 0, row 2 in shard 1,
/// dim 4; row r holds r + 1, -(r + 1), 0.5, 2.
pub fn writeBf16Fixture(td: *std.testing.TmpDir) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "0.weight\":\"a.safetensors\",\"" ++ p ++ "1.weight\":\"b.safetensors\"}}" });
    const bf16 = [_]u16{ 0x3f80, 0xbf80, 0x3f00, 0x4000, 0x4000, 0xc000, 0x3f00, 0x4000, 0x4040, 0xc040, 0x3f00, 0x4000 };
    var bytes: [24]u8 = undefined;
    for (bf16, 0..) |v, i| std.mem.writeInt(u16, bytes[i * 2 ..][0..2], v, .little);
    try writeSafetensors(td, "a.safetensors", "{\"" ++ p ++ "0.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}", bytes[0..16]);
    try writeSafetensors(td, "b.safetensors", "{\"" ++ p ++ "1.weight\":{\"dtype\":\"BF16\",\"shape\":[1,4],\"data_offsets\":[0,8]}}", bytes[16..24]);
}

/// Community FP8 packs: the same `shard_N.weight` table stored as F8_E4M3 elements with one
/// file-level BF16 `weight_scale` scalar (0.5). Rows 0-1 in shard 0, row 2 in shard 1, dim 4:
/// [1,-1,0.5,2], [3,0.25,-0.5,4], [0.75,1.5,-2,8]. `nan = true` puts e4m3's NaN code in row 0.
pub fn writeFp8Fixture(td: *std.testing.TmpDir, nan: bool) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
    const f8 = [_]u8{ 0x38, 0xb8, 0x30, 0x40, 0x44, 0x28, 0xb0, 0x48, 0x34, 0x3c, 0xc0, 0x50 };
    var bytes: [10]u8 = undefined;
    @memcpy(bytes[0..8], if (nan) [1]u8{0x7f} ++ f8[1..8] else f8[0..8]);
    std.mem.writeInt(u16, bytes[8..10], 0x3f00, .little);
    var row2: [4]u8 = undefined;
    @memcpy(&row2, f8[8..12]);
    try writeSafetensors(td, "a.safetensors", "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]},\"" ++ p ++ "weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[8,10]}}", &bytes);
    try writeSafetensors(td, "b.safetensors", "{\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,4],\"data_offsets\":[0,4]}}", &row2);
}

/// A two-shard F8_E4M3 pack of `rows` x `dim` codes plus a BF16 `weight_scale` of `scale` (bf16 bits; any
/// value — the gather multiplies it back, so a contract fixture scales every row). Row r element i cycles a
/// code set with signs, a subnormal and the top exponent; `nan_rows` get the NaN code 0x7f in element 0.
pub fn writeFp8FixtureSized(td: *std.testing.TmpDir, rows: u64, dim: u32, scale: u16, nan_rows: []const u64) !void {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
    const codes = [_]u8{ 0x38, 0xb8, 0x30, 0x40, 0x44, 0x28, 0xb0, 0x48, 0x34, 0x3c, 0xc0, 0x50, 0x00, 0x80, 0x01, 0x7e, 0xfe, 0x04 };
    const half = rows / 2;
    const wb_a: usize = @intCast(half * dim + 2);
    const wb_b: usize = @intCast((rows - half) * dim);
    const data_a = try a.alloc(u8, wb_a);
    defer a.free(data_a);
    const data_b = try a.alloc(u8, wb_b);
    defer a.free(data_b);
    for (0..@intCast(rows)) |r| {
        const dst = if (r < half) data_a[r * dim ..][0..dim] else data_b[(r - half) * dim ..][0..dim];
        for (dst, 0..) |*b, i| b.* = codes[(r *% 7 +% i) % codes.len];
        for (nan_rows) |nr| if (nr == r) {
            dst[0] = 0x7f;
        };
    }
    std.mem.writeInt(u16, data_a[wb_a - 2 ..][0..2], scale, .little);
    var hbuf: [1024]u8 = undefined;
    const header_a = try std.fmt.bufPrint(hbuf[0..512], "{{\"{s}shard_0.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}weight_scale\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}}}", .{ p, half, dim, half * dim, p, half * dim, wb_a });
    const header_b = try std.fmt.bufPrint(hbuf[512..], "{{\"{s}shard_1.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ p, rows - half, dim, wb_b });
    try writeSafetensors(td, "a.safetensors", header_a, data_a);
    try writeSafetensors(td, "b.safetensors", header_b, data_b);
}

/// A ModelOpt NVFP4 table under `tensors/`: rows 0-1 in shard 0, row 2 in shard 1, dim 32. Row r's
/// codes are all `r + 1`, its two e4m3 group scales 1.0 and 2.0, the global scale 0.5.
pub fn writeNvfp4Fixture(td: *std.testing.TmpDir) !void {
    return writeNvfp4FixtureGroups(td, false);
}

/// `wide`: one scale per 32-value row, i.e. a group of 32 the NVFP4 readers cannot take.
pub fn writeNvfp4FixtureGroups(td: *std.testing.TmpDir, comptime wide: bool) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"tensors/a.safetensors\",\"" ++ p ++ "shard_0.weight_scale\":\"tensors/a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"tensors/a.safetensors\",\"" ++ p ++ "shard_1.weight_scale\":\"tensors/a.safetensors\",\"" ++ p ++ "weight_scale_2\":\"tensors/a.safetensors\"}}" });
    const header = "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"U8\",\"shape\":[2,16],\"data_offsets\":[0,32]}," ++
        "\"" ++ p ++ "shard_0.weight_scale\":{\"dtype\":\"F8_E4M3\",\"" ++ (if (wide) "shape\":[2,1],\"data_offsets\":[32,34]" else "shape\":[2,2],\"data_offsets\":[32,36]") ++ "}," ++
        "\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"U8\",\"shape\":[1,16],\"data_offsets\":[36,52]}," ++
        "\"" ++ p ++ "shard_1.weight_scale\":{\"dtype\":\"F8_E4M3\",\"" ++ (if (wide) "shape\":[1,1],\"data_offsets\":[52,53]" else "shape\":[1,2],\"data_offsets\":[52,54]") ++ "}," ++
        "\"" ++ p ++ "weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[56,60]}}";
    var data: [60]u8 = @splat(0);
    for (0..3) |r| {
        const w_off: usize = if (r < 2) r * 16 else 36;
        const s_off: usize = if (r < 2) 32 + r * 2 else 52;
        const c: u8 = @intCast(r + 1);
        @memset(data[w_off..][0..16], c | c << 4);
        data[s_off] = 0x38;
        data[s_off + 1] = 0x40;
    }
    std.mem.writeInt(u32, data[56..60], @bitCast(@as(f32, 0.5)), .little);
    try td.dir.createDirPath(io, "tensors");
    try writeSafetensors(td, "tensors/a.safetensors", header, &data);
}

fn writeSafetensors(td: *std.testing.TmpDir, name: []const u8, header: []const u8, data: []const u8) !void {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    if (header.len > 2048) return error.TestHeaderTooLarge;
    const buf = try a.alloc(u8, 8 + 2048 + data.len);
    defer a.free(buf);
    std.mem.writeInt(u64, buf[0..8], 2048, .little);
    @memset(buf[8..2056], ' ');
    @memcpy(buf[8 .. 8 + header.len], header);
    @memcpy(buf[2056..], data);
    try td.dir.writeFile(io, .{ .sub_path = name, .data = buf });
}

test "embedded PLE reads unequal numbered shards across mixed files" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try writeFixture(&td, .valid);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    const spec: EmbeddedSpec = .{ .rows = 6, .dim = 32, .shards = 3 };
    const info = (try inspectEmbedded(path_buf[0..path_len], spec)).?;
    try std.testing.expectEqual(@as(u64, 120), info.payload_bytes);
    var t = (try openEmbedded(path_buf[0..path_len], spec)).?;
    defer t.close();
    for ([_]u64{ 5, 1, 2, 0, 3, 5, 4 }) |r| {
        const parts = t.rowParts(r);
        try std.testing.expectEqual(@as(u8, @intCast(r * 0x11)), parts.weight[0]);
        try std.testing.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, parts.scales[0..2], .little));
        var w: [16]u8 = undefined;
        var s: [2]u8 = undefined;
        var b: [2]u8 = undefined;
        try std.testing.expect(t.preadPart(r, 0, &w));
        try std.testing.expect(t.preadPart(r, 1, &s));
        try std.testing.expect(t.preadPart(r, 2, &b));
        try std.testing.expectEqualSlices(u8, parts.weight, &w);
        try std.testing.expectEqualSlices(u8, parts.scales, &s);
        try std.testing.expectEqualSlices(u8, parts.biases, &b);
    }
    try std.testing.expect(!embeddedTensorName(prefix ++ "00.weight"));
    try std.testing.expect(!embeddedTensorName("language_model.model.layers.1.ple.ple_embedding.layer_multipliers"));
    try std.testing.expect(embeddedTensorName("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
}

test "embedded PLE repacks every shard into one weight | scales | biases table by global row" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try writeFixture(&td, .valid);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    var t = (try openEmbedded(path_buf[0..path_len], .{ .rows = 6, .dim = 32, .shards = 3 })).?;
    defer t.close();
    try std.testing.expectEqual(@as(u64, 6 * (16 + 4)), t.repackedLen());
    var buf: [120]u8 = undefined;
    try std.testing.expectError(error.EmbeddedPleRepackShort, t.repackInto(buf[0..119]));
    try t.repackInto(&buf);
    for (0..6) |r| {
        const parts = t.rowParts(r);
        try std.testing.expectEqualSlices(u8, parts.weight, buf[r * 16 ..][0..16]);
        try std.testing.expectEqualSlices(u8, parts.scales, buf[96 + r * 2 ..][0..2]);
        try std.testing.expectEqualSlices(u8, parts.biases, buf[108 + r * 2 ..][0..2]);
    }
}

test "embedded PLE rejects partial and corrupt shard layouts" {
    const spec: EmbeddedSpec = .{ .rows = 6, .dim = 32, .shards = 3 };
    inline for (.{ .missing, .duplicate, .extra, .dtype, .bounds, .overlap }) |variant| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try writeFixture(&td, variant);
        const io = std.Io.Threaded.global_single_threaded.io();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        try std.testing.expectError(switch (variant) {
            .missing => error.EmbeddedPleMissing,
            .duplicate, .extra => error.EmbeddedPleIndex,
            .dtype => error.EmbeddedPleDtype,
            .bounds => error.EmbeddedPleRegion,
            .overlap => error.EmbeddedPleOverlap,
            else => unreachable,
        }, openEmbedded(path_buf[0..path_len], spec));
    }
}

test "embedded PLE reads the optional global weight scale and validates its tensor" {
    const spec: EmbeddedSpec = .{ .rows = 6, .dim = 32, .shards = 3 };
    inline for (.{ .valid, .scale_unit, .scale_scalar, .scale_nonunit, .scale_dtype, .scale_shape, .scale_overlap }) |variant| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try writeFixture(&td, variant);
        const io = std.Io.Threaded.global_single_threaded.io();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        const path = path_buf[0..path_len];
        if (variant == .valid or variant == .scale_unit or variant == .scale_scalar or variant == .scale_nonunit) {
            const info = (try inspectEmbedded(path, spec)).?;
            try std.testing.expectEqual(@as(u64, if (variant == .valid) 120 else 122), info.payload_bytes);
            var table = (try openEmbedded(path, spec)).?;
            defer table.close();
            try std.testing.expectEqual(@as(f32, if (variant == .scale_nonunit) 2.0 else 1.0), table.scale);
        } else {
            try std.testing.expectError(switch (variant) {
                .scale_dtype => error.EmbeddedPleDtype,
                .scale_shape => error.EmbeddedPleRegion,
                .scale_overlap => error.EmbeddedPleOverlap,
                else => unreachable,
            }, openEmbedded(path, spec));
        }
    }
}

test "embedded PLE reads an F8_E4M3 table in place, its rows dequantized on read" {
    const spec: EmbeddedSpec = .{ .rows = 3, .dim = 4, .shards = 2 };
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]bool{ false, true }) |nan| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try writeFp8Fixture(&td, nan);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        const path = path_buf[0..path_len];
        const info = (try inspectEmbedded(path, spec)).?;
        try std.testing.expectEqual(@as(u64, 14), info.payload_bytes);
        var table = (try openEmbedded(path, spec)).?;
        defer table.close();
        try std.testing.expectEqual(Format.fp8, table.fmt);
        try std.testing.expectEqual(@as(u32, 8), table.bits);
        try std.testing.expectEqual(@as(f32, 0.5), table.scale);
        var f8 = [_]u8{ 0x38, 0xb8, 0x30, 0x40, 0x44, 0x28, 0xb0, 0x48, 0x34, 0x3c, 0xc0, 0x50 };
        if (nan) f8[0] = 0x7f;
        for (0..3) |r| {
            const parts = table.rowParts(r);
            try std.testing.expectEqual(@as(usize, 0), parts.scales.len);
            try std.testing.expectEqualSlices(u8, f8[r * 4 ..][0..4], parts.weight);
            var row: [4]u8 = undefined;
            try std.testing.expect(table.preadPart(r, 0, &row));
            try std.testing.expectEqualSlices(u8, parts.weight, &row);
        }
        const region = table.region(0).?;
        try std.testing.expect(region.fd >= 0 and region.len == 8);
        try std.testing.expectEqual(@as(?Region, null), table.region(2));
        try std.testing.expectEqual(@as(u64, 12), table.repackedLen());
        var repacked: [12]u8 = undefined;
        try table.repackInto(&repacked);
        try std.testing.expectEqualSlices(u8, &f8, &repacked);
    }
}

test "embedded PLE accepts F32 global weight scale on F8_E4M3 tables and rejects bad dtype or value" {
    const spec: EmbeddedSpec = .{ .rows = 3, .dim = 4, .shards = 2 };
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const f8 = [_]u8{ 0x38, 0xb8, 0x30, 0x40, 0x44, 0x28, 0xb0, 0x48, 0x34, 0x3c, 0xc0, 0x50 };
    // ModelOpt FP8 tables store weight_scale as F32 with shape [1] or []; all 32 bits must survive.
    const want_scale: f32 = 0.3;
    inline for (.{ "[1]", "[]" }) |shape| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
        var bytes: [12]u8 = undefined;
        @memcpy(bytes[0..8], f8[0..8]);
        std.mem.writeInt(u32, bytes[8..12], @bitCast(want_scale), .little);
        try writeSafetensors(&td, "a.safetensors", "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]},\"" ++ p ++ "weight_scale\":{\"dtype\":\"F32\",\"shape\":" ++ shape ++ ",\"data_offsets\":[8,12]}}", &bytes);
        try writeSafetensors(&td, "b.safetensors", "{\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,4],\"data_offsets\":[0,4]}}", f8[8..12]);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = path_buf[0..try td.dir.realPath(io, &path_buf)];
        const info = (try inspectEmbedded(path, spec)).?;
        try std.testing.expectEqual(@as(u64, 16), info.payload_bytes);
        var table = (try openEmbedded(path, spec)).?;
        defer table.close();
        try std.testing.expectEqual(Format.fp8, table.fmt);
        try std.testing.expectEqual(@as(u32, 8), table.bits);
        try std.testing.expectEqual(want_scale, table.scale);
    }
    // Non-BF16/F32 weight_scale dtype on an FP8 table is refused.
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
        var bytes: [10]u8 = undefined;
        @memcpy(bytes[0..8], f8[0..8]);
        std.mem.writeInt(u16, bytes[8..10], 0x3800, .little);
        try writeSafetensors(&td, "a.safetensors", "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]},\"" ++ p ++ "weight_scale\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[8,10]}}", &bytes);
        try writeSafetensors(&td, "b.safetensors", "{\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,4],\"data_offsets\":[0,4]}}", f8[8..12]);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = path_buf[0..try td.dir.realPath(io, &path_buf)];
        try std.testing.expectError(error.EmbeddedPleDtype, openEmbedded(path, spec));
    }
    // Non-positive or non-finite F32 weight_scale is refused.
    for ([_]f32{ 0.0, -1.0, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
        var bytes: [12]u8 = undefined;
        @memcpy(bytes[0..8], f8[0..8]);
        std.mem.writeInt(u32, bytes[8..12], @bitCast(bad), .little);
        try writeSafetensors(&td, "a.safetensors", "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]},\"" ++ p ++ "weight_scale\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}", &bytes);
        try writeSafetensors(&td, "b.safetensors", "{\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,4],\"data_offsets\":[0,4]}}", f8[8..12]);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = path_buf[0..try td.dir.realPath(io, &path_buf)];
        try std.testing.expectError(error.EmbeddedPleWeightScale, openEmbedded(path, spec));
    }
    // NVFP4-only weight_scale_2 is refused on an FP8 table, as is a duplicate global scale.
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale_2\":\"a.safetensors\"}}" });
        var bytes: [12]u8 = undefined;
        @memcpy(bytes[0..8], f8[0..8]);
        std.mem.writeInt(u32, bytes[8..12], @bitCast(want_scale), .little);
        try writeSafetensors(&td, "a.safetensors", "{\"" ++ p ++ "shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]},\"" ++ p ++ "weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}", &bytes);
        try writeSafetensors(&td, "b.safetensors", "{\"" ++ p ++ "shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,4],\"data_offsets\":[0,4]}}", f8[8..12]);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = path_buf[0..try td.dir.realPath(io, &path_buf)];
        try std.testing.expectError(error.EmbeddedPleIndex, openEmbedded(path, spec));
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shard_0.weight\":\"a.safetensors\",\"" ++ p ++ "shard_1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\",\"" ++ p ++ "weight_scale_2\":\"a.safetensors\"}}" });
        try std.testing.expectError(error.EmbeddedPleDuplicate, openEmbedded(path, spec));
    }
}

test "global weight scale without shards leaves external table layout available" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try writeFixture(&td, .scale_unit);
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"a.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    try std.testing.expect((try inspectEmbedded(path_buf[0..path_len], .{ .rows = 6, .dim = 32, .shards = 3 })) == null);
}

test "embedded PLE: a live F8_E4M3 pack reads in place (QWEN4_EMBEDDED_FP8_TEST_MODEL)" {
    const raw = std.c.getenv("QWEN4_EMBEDDED_FP8_TEST_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.sliceTo(raw, 0);
    // Override for subset packs: "rows,dim,shards". Default is Qwen4-35B-A3B-FP8.
    var spec: EmbeddedSpec = .{ .rows = 160_003_584, .dim = 128, .shards = 128 };
    if (std.c.getenv("QWEN4_EMBEDDED_FP8_TEST_SPEC")) |sraw| {
        var it = std.mem.splitScalar(u8, std.mem.sliceTo(sraw, 0), ',');
        spec.rows = try std.fmt.parseInt(u64, it.next().?, 10);
        spec.dim = try std.fmt.parseInt(u32, it.next().?, 10);
        spec.shards = try std.fmt.parseInt(u32, it.next().?, 10);
    }
    const info = (try inspectEmbedded(path, spec)).?;
    try std.testing.expectEqual(spec.rows * spec.dim, info.payload_bytes);
    var t = (try openEmbedded(path, spec)).?;
    defer t.close();
    try std.testing.expectEqual(Format.fp8, t.fmt);
    try std.testing.expectEqual(@as(u32, 8), t.bits);
    for ([_]u64{ 0, 1, spec.rows / 2, spec.rows - 1 }) |r| {
        const parts = t.rowParts(r);
        try std.testing.expectEqual(@as(usize, 0), parts.scales.len);
        try std.testing.expectEqual(@as(usize, spec.dim), parts.weight.len);
        for (0..spec.dim) |i| {
            const v = f8e4m3ToBf16(parts.weight[i]);
            try std.testing.expect(v != null);
        }
    }
    std.debug.print("fp8 live: scale={d} rows checked\n", .{t.scale});
}

test "embedded PLE indexed checkpoint metadata validates without tensor reads" {
    const raw = std.c.getenv("QWEN4_EMBEDDED_TEST_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.sliceTo(raw, 0);
    const info = (try inspectEmbedded(path, .{ .rows = 320_001_536, .dim = 160, .shards = 128 })).?;
    try std.testing.expectEqual(@as(u64, 32_000_153_602), info.payload_bytes);
}

// The fixture's three shards hold 2, 1 and 3 rows.
const fixture_heads: EmbeddedSpec = blk: {
    var spec: EmbeddedSpec = .{ .rows = 8, .dim = 32, .shards = 3, .n_heads = 3 };
    spec.head_rows[0..3].* = .{ 2, 1, 3 };
    break :blk spec;
};

test "embedded PLE reads TensorFold's shard_ names and mlx-lm's per-head shards with the same rows and scale" {
    // TensorFold: `.shards.N` -> `.shard_N`, the padded table in equal slices.
    try expectRenamedFixtureReads(.{ .{ ".shards.", ".shard_" }, .{ "", "" } }, .{ .rows = 6, .dim = 32, .shards = 3 });
    // mlx-lm: the flat `model.layers.` trunk, one `ngram_embedding.N` per head, the padded tail (rows 6..8) dropped.
    try expectRenamedFixtureReads(.{ .{ ".shards.", "." }, .{ "language_model.model.layers.", "model.layers." } }, fixture_heads);
}

test "embedded PLE refuses an mlx-lm per-head shard whose rows are not its head's vocabulary" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    var spec = fixture_heads;
    spec.head_rows[0..3].* = .{ 1, 2, 3 };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeRenamedFixture(&td, .{ .{ ".shards.", "." }, .{ "language_model.model.layers.", "model.layers." } }, &path_buf);
    try std.testing.expectError(error.EmbeddedPleGeometry, openEmbedded(path, spec));
}

fn expectRenamedFixtureReads(rename: [2][2][]const u8, spec: EmbeddedSpec) !void {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var table = (try openEmbedded(try writeRenamedFixture(&td, rename, &path_buf), spec)).?;
    defer table.close();
    try std.testing.expectEqual(Format.affine, table.fmt);
    try std.testing.expectEqual(@as(f32, 2), table.scale);
    try std.testing.expectEqual(@as(u64, 122), table.payload_bytes);
    try std.testing.expectEqual(@as(u64, 6), table.rows);
    for (0..6) |r| try std.testing.expectEqual(@as(u8, @intCast(r * 0x11)), table.rowParts(r).weight[0]);
}

/// The `.scale_nonunit` fixture with every header and index name renamed (`rename[1]` skipped when empty).
fn writeRenamedFixture(td: *std.testing.TmpDir, rename: [2][2][]const u8, path_buf: []u8) ![]const u8 {
    try writeFixture(td, .scale_nonunit);
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_][]const u8{ "model.safetensors.index.json", "a.safetensors", "b.safetensors" }) |name| {
        const original = try td.dir.readFileAlloc(io, name, a, .limited(16384));
        defer a.free(original);
        const is_index = std.mem.endsWith(u8, name, ".json");
        const header_len: usize = if (is_index) original.len else @intCast(std.mem.readInt(u64, original[0..8], .little));
        const header = if (is_index) original else original[8 .. 8 + header_len];
        const once = try std.mem.replaceOwned(u8, a, header, rename[0][0], rename[0][1]);
        defer a.free(once);
        const renamed = if (rename[1][0].len == 0) try a.dupe(u8, once) else try std.mem.replaceOwned(u8, a, once, rename[1][0], rename[1][1]);
        defer a.free(renamed);
        if (is_index) {
            try td.dir.writeFile(io, .{ .sub_path = name, .data = renamed });
        } else {
            try writeSafetensors(td, name, renamed, original[8 + header_len ..]);
        }
    }
    return path_buf[0..try td.dir.realPath(io, path_buf)];
}

test "embedded PLE names: each spelling's shard keys, never a non-canonical number or the trunk's own PLE weights" {
    try std.testing.expect(embeddedTensorName("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"));
    try std.testing.expect(parseKey("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_01.weight") == null);
    try std.testing.expect(embeddedTensorName("model.layers.1.ple.ple_embedding.ngram_embedding.127.scales"));
    try std.testing.expect(parseKey("model.layers.1.ple.ple_embedding.ngram_embedding.07.weight") == null);
    try std.testing.expect(!embeddedTensorName("model.layers.1.ple.key_proj.weight"));
    var buf: [256]u8 = undefined;
    for (spellings) |sp| {
        for ([_][]const u8{ "+3", "1_0", "-0", "+03", "", "4294967296", "3x" }) |bad| {
            const as_shard = try std.fmt.bufPrint(&buf, "{s}1{s}{s}.weight", .{ sp.layer_prefix, sp.shard_marker, bad });
            try std.testing.expect(parseKeyAs(as_shard, sp) == null);
            const as_layer = try std.fmt.bufPrint(&buf, "{s}{s}{s}3.weight", .{ sp.layer_prefix, bad, sp.shard_marker });
            try std.testing.expect(parseKeyAs(as_layer, sp) == null);
        }
    }
}

test "embedded PLE accepts F16 affine scales and biases and rejects mixed BF16/F16" {
    const spec: EmbeddedSpec = .{ .rows = 6, .dim = 32, .shards = 3 };
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // Uniform F16 across all shards succeeds with scale_f16 == true.
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try writeFixture(&td, .valid);
        for ([_][]const u8{ "a.safetensors", "b.safetensors" }) |name| {
            const orig = try td.dir.readFileAlloc(io, name, a, .limited(16384));
            defer a.free(orig);
            const hlen: usize = @intCast(std.mem.readInt(u64, orig[0..8], .little));
            const rewritten = try std.mem.replaceOwned(u8, a, orig[8 .. 8 + hlen], "\"BF16\"", "\"F16\"");
            defer a.free(rewritten);
            try writeSafetensors(&td, name, rewritten, orig[8 + hlen ..]);
        }
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const path = pbuf[0..try td.dir.realPath(io, &pbuf)];
        var table = (try openEmbedded(path, spec)).?;
        defer table.close();
        try std.testing.expectEqual(Format.affine, table.fmt);
        try std.testing.expect(table.scale_f16);
        try std.testing.expectEqual(@as(u64, 120), table.payload_bytes);
    }
    // Mixing F16 in shard 0 (a.safetensors) with BF16 in shard 1 (b.safetensors) fails with EmbeddedPleDtype.
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try writeFixture(&td, .valid);
        const orig = try td.dir.readFileAlloc(io, "a.safetensors", a, .limited(16384));
        defer a.free(orig);
        const hlen: usize = @intCast(std.mem.readInt(u64, orig[0..8], .little));
        const rewritten = try std.mem.replaceOwned(u8, a, orig[8 .. 8 + hlen], "\"BF16\"", "\"F16\"");
        defer a.free(rewritten);
        try writeSafetensors(&td, "a.safetensors", rewritten, orig[8 + hlen ..]);
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const path = pbuf[0..try td.dir.realPath(io, &pbuf)];
        try std.testing.expectError(error.EmbeddedPleDtype, openEmbedded(path, spec));
    }
}
