//! DeepSeek-V4.1 Engram: the n-gram hash of DeepSeek's `inference/engram.py`,
//! the on-disk tables it indexes, and the gated add into the residual stream.
//! The codes stay on disk. A split MXFP8 table can keep its scales in RAM for prompt reads.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const crt = @import("../../sdk/util/crt.zig");
const mlx = @import("../../mlx/ffi.zig");
const Config = @import("config.zig").Config;
const weights_load = @import("../../sdk/weights/load.zig");
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;
const qwen4_ple = @import("../qwen4_exp/ple_table.zig");
/// the tables read past the page cache through their blocks.
const eg_read = @import("prompt/engram_read.zig");
const edir = @import("prompt/engram_direct.zig");
/// the Engram LRU a decode read takes its rows from, its misses
/// read on a pool; a prompt grid's rows and the rounds' bonus rows go into it.
const edec = @import("decode/engram_decode.zig");
const gguf_claim = @import("../../sdk/quant/gguf/claim.zig");
const gguf_root = @import("../../sdk/quant/gguf/root.zig");
const ds41_gguf = @import("../../sdk/quant/gguf/arch/deepseek41.zig");

pub const MAX_LAYERS = 4;
pub const MAX_NGRAM = 8;
pub const MAX_HEADS = 16;
pub const MAX_COLS = (MAX_NGRAM - 1) * MAX_HEADS;

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64
/// (XSL-RR), and `integers()`'s Lemire draw. The hash multipliers come from it;
/// any other generator rehashes the whole table.
pub const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    pub fn init(seed: u32) NumpyRng {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const hashmix = struct {
            fn f(value: u32, hash_const: *u32) u32 {
                var v = value ^ hash_const.*;
                hash_const.* *%= MULT_A;
                v *%= hash_const.*;
                return v ^ (v >> 16);
            }
        }.f;
        const mix = struct {
            fn f(x: u32, y: u32) u32 {
                const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
                return r ^ (r >> 16);
            }
        }.f;
        var pool: [4]u32 = undefined;
        var hc = INIT_A;
        for (&pool, 0..) |*p, i| p.* = hashmix(if (i == 0) seed else 0, &hc);
        for (0..4) |src| for (0..4) |dst| {
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], &hc));
        };
        var words: [8]u32 = undefined;
        var hb = INIT_B;
        for (&words, 0..) |*w, i| {
            var v = pool[i % 4] ^ hb;
            hb *%= MULT_B;
            v *%= hb;
            w.* = v ^ (v >> 16);
        }
        var u: [4]u64 = undefined;
        for (&u, 0..) |*x, k| x.* = @as(u64, words[2 * k]) | (@as(u64, words[2 * k + 1]) << 32);
        var r: NumpyRng = .{ .state = 0, .inc = ((@as(u128, u[2]) << 64 | u[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, u[0]) << 64 | u[1];
        r.step();
        return r;
    }

    fn step(self: *NumpyRng) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn next64(self: *NumpyRng) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        return std.math.rotr(u64, x, @as(u32, @truncate(self.state >> 122)));
    }

    /// A draw in [0, n): numpy's 64-bit Lemire arm, the one `integers` takes
    /// for any range wider than 32 bits.
    pub fn below(self: *NumpyRng, n: u64) u64 {
        std.debug.assert(n > 1 << 32);
        var m: u128 = @as(u128, self.next64()) * n;
        var leftover: u64 = @truncate(m);
        if (leftover < n) {
            const threshold = (std.math.maxInt(u64) - (n - 1)) % n;
            while (leftover < threshold) {
                m = @as(u128, self.next64()) * n;
                leftover = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var i: u64 = 3;
    while (i * i <= n) : (i += 2) {
        if (n % i == 0) return false;
    }
    return true;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime
/// bucket per (n-gram size, head), and each bucket's first row.
pub const Hash = struct {
    /// The compressed id of a token that takes no part in an n-gram (an image span's): every n-gram
    /// reaching back to or past it hashes as all-pad, as the release's `engram_hash` blocks them.
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [MAX_LAYERS][MAX_NGRAM]u64 = @splat(@splat(0)),
    primes: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    offsets: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),

    /// `pad` is the compressed id of the config's pad token. Refuses a config
    /// whose prime buckets do not add up to its declared table rows.
    pub fn init(cfg: *const Config, pad: u32) !Hash {
        const n_layers = cfg.dsv41_n_engram_layers;
        var h: Hash = .{ .n_layers = n_layers, .max_ngram = cfg.dsv41_engram_max_ngram, .heads = cfg.dsv41_engram_n_heads, .pad = pad };
        if (n_layers > MAX_LAYERS or h.max_ngram < 2 or h.max_ngram > MAX_NGRAM or h.heads == 0 or h.heads > MAX_HEADS) return error.EngramGeometry;
        const bound = (@as(u64, std.math.maxInt(i64)) / cfg.dsv41_engram_compressed_vocab) / 2;
        if (bound <= 1 << 32) return error.EngramGeometry;
        var p = cfg.dsv41_engram_vocab_size - 1;
        for (0..n_layers) |l| {
            var rng = NumpyRng.init(10007 * @as(u32, cfg.dsv41_engram_layers[l]));
            for (0..h.max_ngram) |k| h.mult[l][k] = rng.below(bound) * 2 + 1;
            var off: u64 = 0;
            for (0..h.cols()) |c| {
                p += 1;
                while (!isPrime(p)) p += 1;
                h.primes[l][c] = p;
                h.offsets[l][c] = off;
                off += p;
            }
            if (off != cfg.dsv41_engram_rows[l]) return error.EngramTableRows;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    /// Row ids of the n-grams ending at each of `ids`, which follow `hist` (the
    /// request's earlier compressed ids). `out` is `[ids.len][n_layers][cols]`.
    /// Look-back stops at the sequence start, where the slots read `pad`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * self.n_layers * nc);
        for (ids, 0..) |_, i| {
            const pos = hist.len + i;
            var toks: [MAX_NGRAM]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            for (0..self.n_layers) |l| {
                const dst = out[(i * self.n_layers + l) * nc ..][0..nc];
                var rolling = toks[0] *% self.mult[l][0];
                for (1..self.max_ngram) |k| {
                    rolling ^= toks[k] *% self.mult[l][k];
                    for (0..self.heads) |hd| {
                        const c = (k - 1) * self.heads + hd;
                        dst[c] = @intCast(rolling % self.primes[l][c] + self.offsets[l][c]);
                    }
                }
            }
        }
    }
};

/// Token id to compressed id: raw little-endian u32s (`engram-token-map.u32`,
/// the repack), a JSON list (`engram_token_map.json`, pipenetwork packs), or,
/// for a pack that ships none (oMLX's), the one DeepSeek's `engram.py` derives
/// from V4.1's tokenizer.
pub fn loadTokenMap(gpa: std.mem.Allocator, dir_path: []const u8, vocab: u32, compressed: u32) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    // A GGUF picked by its file (`--mlx-gguf`) is the pack of its folder.
    const root = if (std.mem.endsWith(u8, dir_path, ".gguf")) std.fs.path.dirname(dir_path) orelse dir_path else dir_path;
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{});
    defer dir.close(io);
    const map = try gpa.alloc(u32, vocab);
    errdefer gpa.free(map);
    if (dir.readFileAlloc(io, "engram-token-map.u32", gpa, .limited(64 << 20))) |raw| {
        defer gpa.free(raw);
        if (raw.len != @as(usize, vocab) * 4) return error.EngramTokenMap;
        for (map, 0..) |*v, i| v.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    } else |_| {
        if (dir.readFileAlloc(io, "engram_token_map.json", gpa, .limited(64 << 20))) |raw| {
            defer gpa.free(raw);
            const parsed = std.json.parseFromSlice([]const u32, gpa, raw, .{}) catch return error.EngramTokenMap;
            defer parsed.deinit();
            if (parsed.value.len != vocab) return error.EngramTokenMap;
            @memcpy(map, parsed.value);
        } else |_| {
            unpackTokenMap(map, v41_token_map) catch return error.EngramTokenMapMissing;
            if (std.mem.max(u32, map) + 1 != compressed) return error.EngramTokenMapMissing;
        }
    }
    var hi: u32 = 0;
    for (map) |v| hi = @max(hi, v);
    // Every multiplier derives from the compressed vocab: a map built for
    // another tokenizer would silently rehash the whole table.
    if (hi + 1 != compressed) return error.EngramTokenMap;
    return map;
}

/// V4.1's map (`tests/dump_dsv41_token_map.py`): one bit per token id, set where
/// the token opens the next compressed id, then every other token's id as a u32.
const v41_token_map = @embedFile("../../fixtures/dsv41_engram_token_map.bin");

fn unpackTokenMap(map: []u32, raw: []const u8) !void {
    const bits = (map.len + 7) / 8;
    if (raw.len < bits) return error.EngramTokenMap;
    var next: u32 = 0;
    var at = bits;
    for (map, 0..) |*v, t| {
        if ((raw[t / 8] >> @intCast(t % 8)) & 1 != 0) {
            v.* = next;
            next += 1;
        } else {
            if (at + 4 > raw.len) return error.EngramTokenMap;
            v.* = std.mem.readInt(u32, raw[at..][0..4], .little);
            at += 4;
        }
    }
    if (at != raw.len) return error.EngramTokenMap;
}

/// One layer's table, read per lookup from disk: the repack's flat mxfp8
/// records (code bytes, then one e8m0 scale per 32), or an MLX affine
/// table inside a safetensors shard (weight / scales / biases tensors).
pub const Table = struct {
    uploads: [6]Upload = @splat(.{}),
    fd: c_int,
    rows: u64,
    head_dim: u32,
    mode: QuantMode,
    bits: u32,
    group_size: u32,
    w_off: u64,
    w_stride: u64,
    wlen: usize,
    s_off: u64,
    s_stride: u64,
    slen: usize,
    b_off: u64 = 0,
    /// The table sits in a shard the preflight bills (`preflight.modelDiskBytes`), so `shardBytes` takes it back out.
    in_shards: bool = false,
    /// A streamed bank's grid reads the entire table selection past the page cache.
    direct: bool = false,
    /// The codes' own descriptor, which reads past the page cache (`openCodes`); -1: none.
    cfd: c_int = -1,
    /// Set while the page cache has no room for the codes (`pastCache`): they are read through `cfd`.
    past_cache: std.atomic.Value(bool) = .init(false),
    scales: []const u8 = &.{},
    /// The first table's optional pageable view, owned from load until all readers join at unload.
    first_mapping: ?eg_read.Mapping = null,

    pub fn mapFirstCodes(self: *Table) void {
        if (!self.direct and self.first_mapping == null)
            self.first_mapping = eg_read.Mapping.open(self.fd, @intCast(fileSize(self.fd)));
    }

    /// A second descriptor for the codes of a resident pack's table, read past the page cache while `pastCache` says
    /// so; the scales stay on `fd`. A row's codes sit in a table far larger than memory and are seldom read twice,
    /// its scales a page of a few thousand that every chunk reads again: with no memory to spare the cache evicted
    /// the scales to hold the codes, and every row cost two reads.
    pub fn openCodes(self: *Table) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        if (self.records() or self.mode == .gguf or self.cfd >= 0) return;
        var path: [std.c.PATH_MAX]u8 = undefined;
        if (std.c.fcntl(self.fd, std.c.F.GETPATH, &path) == -1) return;
        const fd = crt.openRead(@ptrCast(&path));
        if (fd < 0) return;
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
        edir.register(fd);
        self.cfd = fd;
    }

    pub fn pastCache(self: *Table, on: bool) void {
        self.past_cache.store(on and self.cfd >= 0, .release);
    }

    /// Sample the longest n-grams across the chunk before deciding whether to overlap reads
    /// with an extra encoder pass. A miss changes only the schedule, never the gathered rows.
    pub fn promptWarm(self: *const Table, h: *const Hash, map: []const u32, ids: []const u32) bool {
        if (self.cfd < 0 or self.mode != .mxfp8 or self.wlen != 256 or self.slen != 8 or ids.len < grid_rows) return false;
        var sample: [16]u32 = undefined;
        for (&sample, 0..) |*id, i| {
            const end = (2 * i + 1) * ids.len / (2 * sample.len);
            var comp: [MAX_NGRAM]u32 = undefined;
            for (ids[end - h.max_ngram .. end], 0..) |t, j| comp[j] = if (t < map.len) map[t] else return false;
            var rows: [MAX_LAYERS * MAX_COLS]u32 = undefined;
            const last = h.max_ngram - 1;
            h.rows(comp[0..last], comp[last..][0..1], rows[0 .. h.n_layers * h.cols()]);
            id.* = rows[h.cols() - 1];
        }
        var w: [sample.len * 256]u8 = undefined;
        var s: [sample.len * 8]u8 = undefined;
        var held: [sample.len]bool = undefined;
        return edec.take(self.fd, &sample, 256, 8, 0, &w, &s, &.{}, &held) == sample.len;
    }

    fn wfd(self: *const Table) c_int {
        return if (self.past_cache.load(.acquire)) self.cfd else self.fd;
    }

    /// The table read past the page cache: a streamed bank's slot rows hold the memory the cache would (on a resident
    /// pack the cache serves a warm prompt's rows faster).
    pub fn readDirect(self: *Table) void {
        edir.register(self.fd);
        self.direct = true;
    }

    const Upload = struct {
        w: mlx.mlx_array = .{ .ctx = null },
        s: mlx.mlx_array = .{ .ctx = null },
    };

    pub fn dropUploads(self: *Table) void {
        for (&self.uploads) |*u| {
            if (u.w.ctx != null) _ = mlx.mlx_array_free(u.w);
            if (u.s.ctx != null) _ = mlx.mlx_array_free(u.s);
            u.* = .{};
        }
    }

    /// Only split MXFP8 has a separate contiguous scale tensor and no biases.
    pub fn scaleBytes(self: *const Table) usize {
        if (self.mode != .mxfp8 or self.slen == 0 or self.s_stride != self.slen or self.records()) return 0;
        return std.math.cast(usize, std.math.mul(u64, self.rows, self.slen) catch return 0) orelse 0;
    }

    pub fn keepScales(self: *Table) !void {
        if (comptime builtin.os.tag == .windows) return;
        const n = self.scaleBytes();
        if (n == 0 or self.scales.len != 0) return;
        const buf = try std.heap.page_allocator.alloc(u8, n);
        errdefer std.heap.page_allocator.free(buf);
        const file: std.Io.File = .{ .handle = self.fd, .flags = .{ .nonblocking = false } };
        const io = std.Io.Threaded.global_single_threaded.io();
        var pos: usize = 0;
        while (pos < n) {
            const len = @min(n - pos, 8 << 20);
            if (try file.readPositionalAll(io, buf[pos..][0..len], self.s_off + pos) != len) return error.EngramRead;
            pos += len;
        }
        self.scales = buf;
    }

    fn readScales(self: *const Table, block: *edir.Block, dst: []u8, row: u64) bool {
        const off = row * self.s_stride;
        if (self.scales.len == 0) return block.read(self.fd, dst, self.s_off + off);
        @memcpy(dst, self.scales[@intCast(off)..][0..dst.len]);
        return true;
    }

    pub fn close(self: *Table) void {
        self.dropUploads();
        // the LRU let go of (its early reads in flight waited for).
        edec.forget(self.fd);
        if (self.first_mapping) |m| m.close();
        std.heap.page_allocator.free(self.scales);
        // The direct Engram reads: the descriptor's block registration dropped with it.
        edir.unregister(self.fd);
        crt.close(self.fd);
        if (self.cfd >= 0) {
            edir.unregister(self.cfd);
            crt.close(self.cfd);
        }
    }

    /// A repacked table (`engram/engram-manifest.json`): a row's codes then its scales, one record a row, read with
    /// one call (`edir.readRecord`).
    pub fn records(self: *const Table) bool {
        return self.mode != .affine and self.w_stride == self.s_stride and self.s_off == self.w_off + self.wlen and
            self.wlen + self.slen <= edir.max_record;
    }
    /// Bytes this table occupies inside the pack's billed safetensors shards (read by
    /// pread, never resident); a repack table lives outside them.
    pub fn shardBytes(self: *const Table) u64 {
        if (!self.in_shards) return 0;
        return self.rows * (self.w_stride + self.s_stride * @as(u64, if (self.mode == .affine) 2 else 1));
    }

    /// Layer `layer`'s table in `dir`; `index` is its position among the
    /// config's Engram layers.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !Table {
        if (comptime @import("builtin").os.tag == .windows) return error.EngramUnsupportedOnWindows; // its tables open through std.c.open
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        if (try openGgufTable(a, io, dir_path, index, layer, rows, head_dim)) |t| return t;
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "engram/engram-manifest.json", a, .limited(16 << 20))) |raw| {
            const Layer = struct { layer_id: u32, file: []const u8, rows: u64, record_bytes: u32, quant: struct { bits: u32, group_size: u32, mode: []const u8, head_dim: u32 } };
            const M = struct { layers: []const Layer };
            const man = std.json.parseFromSliceLeaky(M, a, raw, .{ .ignore_unknown_fields = true }) catch return error.EngramManifest;
            for (man.layers) |ly| {
                if (ly.layer_id != layer) continue;
                const rec: u32 = head_dim + head_dim / 32;
                if (ly.rows != rows or ly.record_bytes != rec or ly.quant.bits != 8 or ly.quant.group_size != 32 or
                    !std.mem.eql(u8, ly.quant.mode, "mxfp8") or ly.quant.head_dim != head_dim) return error.EngramManifest;
                if (std.mem.indexOfAny(u8, ly.file, "/\\") != null) return error.EngramManifest;
                const path = try std.fmt.allocPrint(a, "engram/{s}", .{ly.file});
                const fd = try openAt(a, dir_path, path);
                errdefer crt.close(fd);
                if (fileSize(fd) != rows * rec) return error.EngramTableSize;
                return mxfp8Records(fd, rows, head_dim, 0);
            }
            return error.EngramManifest;
        } else |_| {}
        if (try openRawTable(a, dir, dir_path, layer, rows, head_dim)) |t| return t;
        // An MLX pack: the three tensors in one shard named by the index.
        const index_raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch return error.EngramTableMissing;
        const idx = std.json.parseFromSliceLeaky(std.json.Value, a, index_raw, .{}) catch return error.EngramTableMissing;
        const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return error.EngramTableMissing;
        if (wm != .object) return error.EngramTableMissing;
        var names: [3][]const u8 = undefined;
        var file: ?[]const u8 = null;
        for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |part, i| {
            names[i] = try std.fmt.allocPrint(a, "layers.{d}.engram.embed.{s}", .{ layer, part });
            if (wm.object.get(names[i]) == null) names[i] = try std.fmt.allocPrint(a, "{s}{s}", .{ weights_load.dsv41_text_prefix, names[i] });
            const f = wm.object.get(names[i]) orelse return error.EngramTableMissing;
            if (f != .string or std.mem.indexOfAny(u8, f.string, "/\\") != null) return error.EngramTableMissing;
            if (file) |prev| if (!std.mem.eql(u8, prev, f.string)) return error.EngramTableSplit;
            file = f.string;
        }
        const fd = try openAt(a, dir_path, file.?);
        errdefer crt.close(fd);
        var hl: [8]u8 = undefined;
        if (crt.pread(fd, &hl, 8, 0) != 8) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (crt.pread(fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const size = fileSize(fd);
        var regions: [3]qwen4_ple.HeaderRegion = undefined;
        for (names, 0..) |name, i| {
            regions[i] = qwen4_ple.headerRegion(hdr.object, name, if (i == 0) "U32" else "BF16", if (i == 0) 4 else 2, @intCast(size), @intCast(8 + hlen), .matrix) catch return error.EngramTableHeader;
            if (regions[i].rows != rows) return error.EngramTableSize;
        }
        const wcols = regions[0].cols;
        const scols = regions[1].cols;
        if (regions[2].cols != scols or scols == 0 or head_dim % scols != 0 or (wcols * 32) % head_dim != 0) return error.EngramTableGeometry;
        const base = 8 + hlen;
        return .{
            .fd = fd,
            .rows = rows,
            .head_dim = head_dim,
            .mode = .affine,
            .bits = @intCast(wcols * 32 / head_dim),
            .group_size = @intCast(head_dim / scols),
            .w_off = base + regions[0].start,
            .w_stride = wcols * 4,
            .wlen = @intCast(wcols * 4),
            .s_off = base + regions[1].start,
            .s_stride = scols * 2,
            .slen = @intCast(scols * 2),
            .b_off = base + regions[2].start,
            .in_shards = true,
        };
    }

    /// A `--mlx-gguf` set's Engram (`ggufTable`), null when `dir_path` is not a GGUF we serve.
    fn openGgufTable(a: std.mem.Allocator, io: std.Io, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !?Table {
        const shard = gguf_claim.servablePath(io, a, dir_path) orelse return null;
        var set = try gguf_root.gguf.File.open(a, shard);
        defer set.deinit();
        return try ggufTable(a, &set, index, layer, rows, head_dim);
    }

    /// Engram table `index` (layer `layer`) of the GGUF `set`, read in place. IQ4_NL rows with the block scales inside
    /// each row (`slen` 0): in their own file beside the first shard (`deepseek41.engram_file_key`), or the re-split's
    /// shard 6, a run of the one `ple_table`. The DS4 layout keeps the release's fp8 records in the set as I8.
    fn ggufTable(a: std.mem.Allocator, set: *const gguf_root.gguf.File, index: usize, layer: usize, rows: u64, head_dim: u32) !Table {
        var nb: [64]u8 = undefined;
        const leaf = try std.fmt.bufPrint(&nb, "blk.{d}." ++ ds41_gguf.engram_leaf, .{layer});
        if (set.getString(ds41_gguf.engram_file_key)) |name| {
            if (std.mem.indexOfAny(u8, name, "/\\") != null) return error.EngramTableMissing;
            const dir = std.fs.path.dirname(set.paths[0]) orelse return error.EngramTableMissing;
            const path = try std.fs.path.join(a, &.{ dir, name });
            var f = gguf_root.gguf.File.open(a, path) catch return error.EngramTableMissing;
            defer f.deinit();
            const loc = f.locate(leaf) orelse return error.EngramTableMissing;
            const t = loc.tensor;
            if (t.ty != .iq4_nl or t.n_dims != 2 or t.dims[0] != head_dim or t.dims[1] != rows) return error.EngramTableGeometry;
            const row = t.data.len / rows;
            const fd = try openAt(a, dir, name);
            return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = loc.offset, .w_stride = row, .wlen = row, .s_off = 0, .s_stride = 0, .slen = 0 };
        }
        if (set.locate(leaf)) |loc| {
            const t = loc.tensor;
            const rec = head_dim + head_dim / 32;
            if (t.ty != ds41_gguf.engram_row_type or t.n_dims != 2 or t.dims[0] != rec or t.dims[1] != rows) return error.EngramTableGeometry;
            const fd = try openAt(a, std.fs.path.dirname(loc.path) orelse ".", std.fs.path.basename(loc.path));
            errdefer crt.close(fd);
            if (fileSize(fd) < loc.offset + rows * rec) return error.EngramTableSize;
            return mxfp8Records(fd, rows, head_dim, loc.offset);
        }
        const loc = set.locate(ds41_gguf.ple_table) orelse return error.EngramTableMissing;
        const t = loc.tensor;
        const start = try ds41_gguf.pleRowStart(set, index);
        if (t.ty != .iq4_nl or t.n_dims != 2 or t.dims[0] != head_dim or t.dims[1] < start + rows) return error.EngramTableGeometry;
        const row = t.data.len / t.dims[1];
        const fd = try openAt(a, std.fs.path.dirname(loc.path) orelse ".", std.fs.path.basename(loc.path));
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = loc.offset + start * row, .w_stride = row, .wlen = row, .s_off = 0, .s_stride = 0, .slen = 0 };
    }

    /// named apart from the method `records`, the plugin's.
    /// `rows` mxfp8 records from `base`: `head_dim` e4m3 codes, then one e8m0 scale per 32.
    fn mxfp8Records(fd: c_int, rows: u64, head_dim: u32, base: u64) Table {
        const rec: u64 = head_dim + head_dim / 32;
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = base, .w_stride = rec, .wlen = head_dim, .s_off = base + head_dim, .s_stride = rec, .slen = head_dim / 32 };
    }

    /// oMLX's lossless layout: `omlx_deepseek_v41.engram_tables` names the
    /// release's own shard, its table e4m3 with one e8m0 scale per 32 (mxfp8).
    fn openRawTable(a: std.mem.Allocator, dir: std.Io.Dir, dir_path: []const u8, layer: usize, rows: u64, head_dim: u32) !?Table {
        const io = std.Io.Threaded.global_single_threaded.io();
        const raw = dir.readFileAlloc(io, "config.json", a, .limited(64 << 20)) catch return null;
        const Spec = struct { weight_file: []const u8, weight_key: []const u8, scale_file: ?[]const u8 = null, scale_key: ?[]const u8 = null, bits: ?u32 = null };
        const cfg = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return null;
        const fmt = (if (cfg == .object) cfg.object.get("omlx_deepseek_v41") else null) orelse return null;
        const tables = (if (fmt == .object) fmt.object.get("engram_tables") else null) orelse return null;
        if (tables != .object) return null;
        const name = try std.fmt.allocPrint(a, "{s}layers.{d}.engram.embed", .{ weights_load.dsv41_text_prefix, layer });
        const v = tables.object.get(name) orelse return null;
        const spec = std.json.parseFromValueLeaky(Spec, a, v, .{ .ignore_unknown_fields = true }) catch return error.EngramTableHeader;
        if (spec.bits != null) return null; // a requantized table rides the index arm
        const scale_key = spec.scale_key orelse return error.EngramTableHeader;
        if (spec.scale_file) |sf| if (!std.mem.eql(u8, sf, spec.weight_file)) return error.EngramTableSplit;
        if (std.mem.indexOf(u8, spec.weight_file, "..") != null or std.fs.path.isAbsolute(spec.weight_file)) return error.EngramTableMissing;
        const fd = try openAt(a, dir_path, spec.weight_file);
        errdefer crt.close(fd);
        var hl: [8]u8 = undefined;
        if (crt.pread(fd, &hl, 8, 0) != 8) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (crt.pread(fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const size: usize = @intCast(fileSize(fd));
        const base = 8 + hlen;
        const w = qwen4_ple.headerRegion(hdr.object, spec.weight_key, "F8_E4M3", 1, size, @intCast(base), .matrix) catch return error.EngramTableHeader;
        const s = qwen4_ple.headerRegion(hdr.object, scale_key, "F8_E8M0", 1, size, @intCast(base), .matrix) catch return error.EngramTableHeader;
        if (w.rows != rows or s.rows != rows) return error.EngramTableSize;
        if (w.cols != head_dim or s.cols * 32 != head_dim) return error.EngramTableGeometry;
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = base + w.start, .w_stride = head_dim, .wlen = head_dim, .s_off = base + s.start, .s_stride = s.cols, .slen = s.cols, .in_shards = billedShard(a, io, dir, spec.weight_file) };
    }

    /// Whether the preflight bills `file` (`preflight.modelDiskBytes`): a shard the index names, or with no index a
    /// top-level one.
    fn billedShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8) bool {
        const top = std.mem.indexOfScalar(u8, file, '/') == null;
        const raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch return top;
        const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return top;
        const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return top;
        if (wm != .object) return top;
        for (wm.object.values()) |v| if (v == .string and std.mem.eql(u8, v.string, file)) return true;
        return false;
    }

    /// Rows `ids` as they sit on disk (host only, any thread).
    pub const Raw = struct {
        w: []align(4) u8,
        s: []align(4) u8,
        b: []align(4) u8,

        pub fn deinit(self: Raw, gpa: std.mem.Allocator) void {
            gpa.free(self.w);
            gpa.free(self.s);
            gpa.free(self.b);
        }
    };

    fn allocRaw(self: *const Table, gpa: std.mem.Allocator, n: usize) !Raw {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.wlen);
        errdefer gpa.free(w);
        const s = try gpa.alignedAlloc(u8, .@"4", n * self.slen);
        errdefer gpa.free(s);
        const b = try gpa.alignedAlloc(u8, .@"4", if (self.mode == .affine) n * self.slen else 0);
        return .{ .w = w, .s = s, .b = b };
    }

    fn copyRow(self: *const Table, dst: Raw, to: usize, src: Raw, from: usize) void {
        @memcpy(dst.w[to * self.wlen ..][0..self.wlen], src.w[from * self.wlen ..][0..self.wlen]);
        @memcpy(dst.s[to * self.slen ..][0..self.slen], src.s[from * self.slen ..][0..self.slen]);
        if (dst.b.len > 0) @memcpy(dst.b[to * self.slen ..][0..self.slen], src.b[from * self.slen ..][0..self.slen]);
    }

    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        return self.readCounted(gpa, ids, null);
    }

    fn readCounted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !Raw {
        // A prompt's spans repeat rows (common n-grams): each distinct row is read once.
        if (ids.len > GCD_ROWS) if (try self.readDistinct(gpa, ids, hits)) |r| return r;
        return self.readAll(gpa, ids, false, hits);
    }

    /// `read` of the distinct ids, copied out to every position; null when no id repeats.
    fn readDistinct(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !?Raw {
        const n = ids.len;
        const uniq = try gpa.alloc(u32, n);
        defer gpa.free(uniq);
        const slot = try gpa.dupe(u32, ids);
        defer gpa.free(slot);
        const nu = try distinctSlots(gpa, slot, uniq);
        if (nu == n) return null;
        const u = try self.readAll(gpa, uniq[0..nu], false, hits);
        defer u.deinit(gpa);
        return try Prefetch.spanRows(gpa, self, u, slot);
    }

    /// Replace each id with its index in the sorted unique rows, so copying spans needs no binary searches.
    fn distinctSlots(gpa: std.mem.Allocator, slot: []u32, uniq: []u32) !usize {
        const n = slot.len;
        const order = try gpa.alloc(u64, n);
        defer gpa.free(order);
        for (order, slot, 0..) |*o, id, i| o.* = (@as(u64, id) << 32) | i;
        radixSortAsc(u64, 32, gpa, order);
        var nu: usize = 0;
        for (order) |o| {
            const id: u32 = @intCast(o >> 32);
            if (nu == 0 or uniq[nu - 1] != id) {
                uniq[nu] = id;
                nu += 1;
            }
            slot[@as(u32, @truncate(o))] = @intCast(nu - 1);
        }
        return nu;
    }

    // Cache hits start ready. A worker marks each miss ready after reading all its parts.
    const Lookup = struct { ok: []bool, hits: *usize, pooled: bool = false, method: eg_read.Method = .off, used: ?*eg_read.Method = null, mapping: ?eg_read.Mapping = null };

    /// Whole grids share decode's LRU. A pair's deadline reads leave misses local to the grid.
    fn readCachedSorted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize) !Raw {
        if (ids.len > 0 and ids[ids.len - 1] >= self.rows) return error.EngramRead;
        const held = try gpa.alloc(bool, ids.len);
        defer gpa.free(held);
        return self.readRuns(gpa, ids, cap, null, held);
    }

    /// Each thread reads a run of file offsets. A grid lookup marks the individual rows it could supply.
    fn readSorted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize, lookup: ?Lookup) !Raw {
        return self.readRuns(gpa, ids, cap, lookup, null);
    }

    fn readRuns(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize, lookup: ?Lookup, held: ?[]bool) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        const bl = if (self.mode == .affine) self.slen else 0;
        const cache_hits = if (held) |h| edec.take(self.fd, ids, self.wlen, self.slen, bl, raw.w, raw.s, raw.b, h) else 0;
        if (cache_hits == n) return raw;
        if (lookup) |l| {
            var valid = n;
            while (valid > 0 and ids[valid - 1] >= self.rows) valid -= 1;
            @memset(l.ok[valid..], false);
            const hits = edec.take(self.fd, ids[0..valid], self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, raw.w, raw.s, raw.b, l.ok[0..valid]);
            l.hits.* += hits;
            if (hits == valid) return raw;
        }
        const method = if (lookup) |l| l.method else .off;
        const kept = if (lookup) |l| l.mapping else null;
        const temporary = if (kept == null and (method == .mmap or method == .willneed))
            eg_read.Mapping.open(self.fd, @intCast(fileSize(self.fd)))
        else
            null;
        defer if (temporary) |m| m.close();
        const mapped = kept orelse temporary;
        const actual = if (mapped == null and (method == .mmap or method == .willneed)) eg_read.Method.layer else method;
        if (lookup) |l| {
            if (l.used) |used| used.* = actual;
        }
        const Runs = struct {
            t: *const Table,
            ids: []const u32,
            raw: Raw,
            ok: ?[]bool,
            held: ?[]const bool,
            bad: std.atomic.Value(bool) = .init(false),
            parts: usize,
            mapped: ?eg_read.Mapping,
            method: eg_read.Method,
            fn part(ctx: ?*anyopaque, k: usize) callconv(.c) void {
                const r: *@This() = @ptrCast(@alignCast(ctx.?));
                r.go(k * r.ids.len / r.parts, (k + 1) * r.ids.len / r.parts);
            }
            fn go(r: *@This(), first: usize, last: usize) void {
                var sb: edir.Block = .{};
                var bb: edir.Block = .{};
                const tb = r.t;
                const rec = tb.records();
                const codes_fd = tb.wfd();
                const read_scales = tb.slen > 0 or r.ok == null;
                var page: eg_read.Page = .{};
                const len = tb.wlen + (if (rec) tb.slen else 0);
                if (r.method == .willneed) r.mapped.?.advise(r.ids[first..last], tb.w_off, tb.w_stride, len, tb.rows);
                for (first..last) |i| {
                    if (r.held) |h| if (h[i]) continue;
                    if (r.ok) |ok| if (ok[i]) continue;
                    const row: u64 = r.ids[i];
                    const w = r.raw.w[i * tb.wlen ..][0..tb.wlen];
                    const s = r.raw.s[i * tb.slen ..][0..tb.slen];
                    const good = row < tb.rows and blk: {
                        const off = tb.w_off + row * tb.w_stride;
                        const src = if (r.mapped) |m| m.row(off, len) else if (r.method == .pages) pages: {
                            const next = if (i + 1 < last and r.ids[i + 1] < tb.rows) tb.w_off + r.ids[i + 1] * tb.w_stride else null;
                            break :pages page.row(codes_fd, off, len, next);
                        } else null;
                        if (src) |bytes| {
                            @memcpy(w, bytes[0..w.len]);
                            if (rec) {
                                @memcpy(s, bytes[w.len..]);
                                break :blk true;
                            }
                        } else if (rec) {
                            break :blk edir.readRecord(tb.fd, w, s, off);
                        } else if (!edir.readRow(codes_fd, w, off)) break :blk false;
                        break :blk (!read_scales or tb.readScales(&sb, s, row)) and
                            (tb.mode != .affine or bb.read(tb.fd, r.raw.b[i * tb.slen ..][0..tb.slen], tb.b_off + row * tb.s_stride));
                    };
                    if (r.ok) |ok| {
                        ok[i] = good;
                    } else if (!good) {
                        r.bad.store(true, .release);
                        return;
                    }
                }
            }
        };
        const parts = std.math.clamp((n - cache_hits) / PAR_ROWS_PER_THREAD, 1, @min(cap, @as(usize, edec.pool_threads)));
        var runs: Runs = .{ .t = self, .held = held, .ids = ids, .raw = raw, .ok = if (lookup) |l| l.ok else null, .parts = parts, .mapped = mapped, .method = actual };
        // Reuse dispatch workers for the first table's short deadlines. Each run owns its row status and bytes.
        if (builtin.os.tag.isDarwin() and parts > 1 and lookup != null and lookup.?.pooled) {
            dispatch_apply_f(parts, dispatch_get_global_queue(qos_user_initiated, 0), &runs, Runs.part);
            return raw;
        }
        var threads: [edec.pool_threads]?std.Thread = @splat(null);
        for (threads[1..parts], 1..) |*slot, k| slot.* = std.Thread.spawn(.{}, Runs.go, .{ &runs, k * n / parts, (k + 1) * n / parts }) catch null;
        runs.go(0, n / parts);
        for (threads[1..parts], 1..) |th, k| {
            if (th) |thread| thread.join() else runs.go(k * n / parts, (k + 1) * n / parts);
        }
        if (runs.bad.load(.acquire)) return error.EngramRead;
        if (held) |h| edec.putMisses(self.fd, ids, h, self.wlen, self.slen, bl, raw.w, raw.s, raw.b);
        return raw;
    }
    fn readAll(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cached_only: bool, hits: ?*usize) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        if (builtin.os.tag.isDarwin() and n <= GCD_ROWS) {
            // a decode token's or verify's rows wait at the first Engram layer while the GPU idles: the
            // rows the LRU holds copied out of it, the others read on its pool.
            try self.readHeld(&job, cached_only, hits);
            return raw;
        }
        // A DSpark verify's 6 x 24 rows wait at the first Engram layer: 16 rows per thread, this one included.
        // A direct read takes the drive's thread count (`PAR_THREADS_DIRECT`), a page-cache one `PAR_THREADS`.
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, @as(usize, if (self.direct) PAR_THREADS_DIRECT else PAR_THREADS));
        if (parts > 1) {
            var threads: [@max(PAR_THREADS, PAR_THREADS_DIRECT)]?std.Thread = @splat(null);
            for (threads[1..parts], 1..) |*t, k| t.* = std.Thread.spawn(.{}, Job.runVoid, .{ &job, k, parts }) catch null;
            var failed = !job.run(0, parts);
            for (threads[1..parts], 1..) |t, k| {
                if (t) |th| th.join() else failed = !job.run(k, parts) or failed;
            }
            if (failed or job.bad.load(.acquire)) return error.EngramRead;
        } else if (!job.run(0, 1)) return error.EngramRead;
        return raw;
    }

    /// `job`'s rows (at most `GCD_ROWS`) the LRU holds copied out of it, the others read on the LRU's
    /// pool, each read (a repacked table's record, else a row's codes, scales or biases) a work item, then put in the LRU.
    fn readHeld(self: *const Table, job: *Job, cached_only: bool, hits: ?*usize) !void {
        const n = job.ids.len;
        const bl: usize = if (self.mode == .affine) self.slen else 0;
        const parts: usize = if (self.records()) 1 else if (self.mode == .affine) 3 else 2;
        var held: [GCD_ROWS]bool = undefined;
        var pos: [GCD_ROWS]u32 = undefined;
        var np: usize = 0;
        const nh = edec.take(self.fd, job.ids, self.wlen, self.slen, bl, job.w, job.s, job.b, held[0..n]);
        if (hits) |h| h.* += nh;
        if (nh == n) return;
        if (cached_only) return error.CacheMiss;
        for (held[0..n], 0..) |h, i| if (!h) {
            pos[np] = @intCast(i);
            np += 1;
        };
        const rest: Job.Parts = .{ .job = job, .pos = pos[0..np], .parts = parts };
        edec.parallel(&rest, np * parts, Job.Parts.one);
        if (job.bad.load(.acquire)) return error.EngramRead;
        edec.putMisses(self.fd, job.ids, held[0..n], self.wlen, self.slen, bl, job.w, job.s, job.b);
    }
    /// `ids`' rows read on a GCD worker into the LRU, for the verify that reads them next
    /// (engram_decode.zig `early`, the table's own slot `slot`); returns at once.
    pub fn readEarly(self: *const Table, slot: usize, ids: []const u32) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        edec.early(slot, self, readInto, self.fd, self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, ids);
    }
    /// `ids`' rows into `w`, `s` and `b` (`Table.read`'s layout), a row a GCD work item; false on a failed read.
    fn readInto(ctx: *const anyopaque, ids: []const u32, w: []u8, s: []u8, b: []u8) bool {
        if (comptime !builtin.os.tag.isDarwin()) return false;
        const self: *const Table = @ptrCast(@alignCast(ctx));
        var job: Job = .{ .t = self, .ids = ids, .w = w, .s = s, .b = b };
        dispatch_apply_f(ids.len, dispatch_get_global_queue(qos_user_initiated, 0), &job, Job.applyOne);
        return !job.bad.load(.acquire);
    }
    /// Only a synchronous greedy verify may borrow these shared buffers. Its argmax
    /// consumes every Engram row before the next verify can overwrite the inputs.
    pub fn decodeRows(self: *Table, raw: Raw, n: usize, width: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        if (width == 0 or width > self.uploads.len or self.mode != .mxfp8) return self.dequant(raw, n, s);
        const u = &self.uploads[width - 1];
        if (u.w.ctx == null) {
            const rows: c_int = @intCast(n);
            u.w = mlx.mlx_array_new_data(raw.w.ptr, &[_]c_int{ rows, @intCast(self.wlen / 4) }, 2, .uint32);
            u.s = mlx.mlx_array_new_data(raw.s.ptr, &[_]c_int{ rows, @intCast(self.slen) }, 2, .uint8);
            if (u.w.ctx == null or u.s.ctx == null) {
                self.dropUploads();
                return error.OutOfMemory;
            }
        } else {
            if (mlx.mlx_array_size(u.w) != n * self.wlen / 4) return self.dequant(raw, n, s);
            const w = @constCast(mlx.mlx_array_data_uint32(u.w) orelse return error.NoData);
            const scales = @constCast(mlx.mlx_array_data_uint8(u.s) orelse return error.NoData);
            @memcpy(std.mem.sliceAsBytes(w[0 .. n * self.wlen / 4]), raw.w[0 .. n * self.wlen]);
            @memcpy(scales[0 .. n * self.slen], raw.s[0 .. n * self.slen]);
        }
        return self.dequantArrays(u.w, u.s, .{ .ctx = null }, s);
    }

    /// The first `n` rows of `raw` dequantized: f32 `[n, head_dim]` (caller frees).
    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        if (self.mode == .gguf) {
            // IQ4_NL blocks in the kernels' split row layout.
            const kernels = gguf_root.kernels;
            const rb = kernels.rowBytes(.iq4_nl, self.head_dim);
            const tmp = try std.heap.page_allocator.alloc(u8, n * rb);
            defer std.heap.page_allocator.free(tmp);
            kernels.packRows(.iq4_nl, self.head_dim, tmp, raw.w[0 .. n * self.wlen]);
            const wa = mlx.mlx_array_new_data(tmp.ptr, &[_]c_int{ @intCast(n), @intCast(rb) }, 2, .uint8);
            defer _ = mlx.mlx_array_free(wa);
            return kernels.dequantize(.iq4_nl, wa, .float32, s);
        }
        const wcols: c_int = @intCast(self.wlen / 4);
        const scols: c_int = @intCast(if (self.mode == .affine) self.slen / 2 else self.slen);
        const rows: c_int = @intCast(n);
        const wa = mlx.mlx_array_new_data(raw.w.ptr, &[_]c_int{ rows, wcols }, 2, .uint32);
        defer _ = mlx.mlx_array_free(wa);
        const sdt: mlx.mlx_dtype = if (self.mode == .affine) .bfloat16 else .uint8;
        const sa = mlx.mlx_array_new_data(raw.s.ptr, &[_]c_int{ rows, scols }, 2, sdt);
        defer _ = mlx.mlx_array_free(sa);
        const ba: mlx.mlx_array = if (self.mode == .affine) mlx.mlx_array_new_data(raw.b.ptr, &[_]c_int{ rows, scols }, 2, .bfloat16) else .{ .ctx = null };
        defer if (ba.ctx != null) {
            _ = mlx.mlx_array_free(ba);
        };
        return self.dequantArrays(wa, sa, ba, s);
    }

    fn dequantArrays(self: *const Table, wa: mlx.mlx_array, sa: mlx.mlx_array, ba: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(&out, wa, sa, ba, mlx.mlx_optional_int.some(@intCast(self.group_size)), mlx.mlx_optional_int.some(@intCast(self.bits)), self.mode.cstr(), .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
        return out;
    }

    /// Rows `ids`, dequantized: f32 `[ids.len, head_dim]` (caller frees).
    pub fn gather(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
        const raw = try self.read(gpa, ids);
        defer raw.deinit(gpa);
        return self.dequant(raw, ids.len, s);
    }

    /// Asks the kernel to read every `stride`-th of `ids` from `first` into the page cache now
    /// (`F_RDADVISE`: asynchronous, no copy), so the preads behind it find the rows cached or in
    /// flight and a batch of random rows costs about one SSD latency, not one per row. An
    /// out-of-range id is left for `read` to refuse.
    fn advise(self: *const Table, ids: []const u32, first: usize, stride: usize) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        var i = first;
        while (i < ids.len) : (i += stride) {
            const r: u64 = ids[i];
            if (r >= self.rows) continue;
            rdadvise(self.fd, self.w_off + r * self.w_stride, self.wlen);
            if (self.slen > 0) rdadvise(self.fd, self.s_off + r * self.s_stride, self.slen);
            if (self.mode == .affine) rdadvise(self.fd, self.b_off + r * self.s_stride, self.slen);
        }
    }

    /// How many of `ids`' code rows the page cache holds, asked of the kernel (`mincore` over a mapping of the codes):
    /// nothing is read and no page is brought in. A table read past the cache holds none. Null when the kernel
    /// cannot be asked.
    pub fn cached(self: *const Table, ids: []const u32) ?usize {
        if (comptime builtin.os.tag == .windows) return null;
        if (self.direct or self.past_cache.load(.acquire)) return 0;
        const page = std.heap.pageSize();
        const lo = self.w_off / page * page;
        const len = std.math.cast(usize, self.w_off + self.rows * self.w_stride - lo) orelse return null;
        if (len == 0) return 0;
        const map = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, self.fd, @intCast(lo));
        if (map == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(map));
        defer _ = std.c.munmap(base, len);
        var held: usize = 0;
        for (ids) |id| {
            if (id >= self.rows) continue;
            const at: usize = @intCast(self.w_off + id * self.w_stride - lo);
            const first = at / page * page;
            // A row's codes can lie across a page boundary.
            var in: [8]u8 = @splat(0);
            const pages = (at + self.wlen - first + page - 1) / page;
            if (pages > in.len) continue;
            const from: [*]align(std.heap.page_size_min) u8 = @alignCast(base + first);
            if (std.c.mincore(from, pages * page, &in) != 0) return null;
            var all = true;
            for (in[0..pages]) |p| all = all and p & 1 != 0;
            held += @intFromBool(all);
        }
        return held;
    }

    /// Rows `ids` (sorted, in range) read through the page cache on up to `threads` threads and dropped: the page cache
    /// keeps them for a later prompt (`MLX_SERVE_DSV41_PLAN`).
    pub fn warmRows(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, threads: usize) !void {
        const raw = try self.readSorted(gpa, ids, threads, null);
        raw.deinit(gpa);
    }

    /// `cached`, a row the Engram LRU holds counted too: the prompt plan's tests hold their rows there. `spare` is at
    /// least `ids.len` long.
    pub fn cachedOrKept(self: *const Table, ids: []const u32, spare: []u32) ?usize {
        const rest = edec.missing(self.fd, ids, spare);
        return (self.cached(rest) orelse return null) + (ids.len - rest.len);
    }

    const Job = struct {
        t: *const Table,
        ids: []const u32,
        w: []u8,
        s: []u8,
        b: []u8,
        bad: std.atomic.Value(bool) = .init(false),

        fn applyOne(ctx: ?*anyopaque, i: usize) callconv(.c) void {
            const job: *Job = @ptrCast(@alignCast(ctx.?));
            _ = job.run(i, job.ids.len);
        }

        fn runVoid(self: *Job, first: usize, stride: usize) void {
            _ = self.run(first, stride);
        }
        /// one read of the job's rows at `pos`, a work item of the LRU's pool: item `i` is
        /// row `pos[i / parts]`'s record (a repacked table, `parts` 1), else its codes, scales or biases (`i % parts`).
        const Parts = struct {
            job: *Job,
            pos: []const u32,
            parts: usize,
            fn one(ctx: *const anyopaque, i: usize) void {
                const p: *const Parts = @ptrCast(@alignCast(ctx));
                const j = p.job;
                const t = j.t;
                const k: usize = p.pos[i / p.parts];
                const r: u64 = j.ids[k];
                const part = i % p.parts;
                if (!(r < t.rows and readPart(t, j, k, r, part))) j.bad.store(true, .release);
            }
            /// Row `r`'s read `part` into the job's row `k`: a repacked table's record (`records`), its codes then its
            /// scales, in one read; else its codes, scales or biases.
            fn readPart(t: *const Table, j: *const Job, k: usize, r: u64, part: usize) bool {
                if (t.records()) return edir.readRecord(t.fd, j.w[k * t.wlen ..][0..t.wlen], j.s[k * t.slen ..][0..t.slen], t.w_off + r * t.w_stride);
                return switch (part) {
                    0 => edir.readRow(t.wfd(), j.w[k * t.wlen ..][0..t.wlen], t.w_off + r * t.w_stride),
                    1 => edir.readRow(t.fd, j.s[k * t.slen ..][0..t.slen], t.s_off + r * t.s_stride),
                    else => edir.readRow(t.fd, j.b[k * t.slen ..][0..t.slen], t.b_off + r * t.s_stride),
                };
            }
        };
        /// Every `stride`-th row from `first`, read past the page cache: preads run in parallel where faults on one
        /// mapping would serialize.
        fn run(self: *Job, first: usize, stride: usize) bool {
            const t = self.t;
            const rec = t.records();
            var i = first;
            while (i < self.ids.len) : (i += stride) {
                const r: u64 = self.ids[i];
                if (rec) {
                    // a repacked table: the row's record, its codes then its scales, in one read
                    if (r >= t.rows or !edir.readRecord(t.fd, self.w[i * t.wlen ..][0..t.wlen], self.s[i * t.slen ..][0..t.slen], t.w_off + r * t.w_stride)) {
                        self.bad.store(true, .release);
                        return false;
                    }
                    continue;
                }
                if (r >= t.rows or
                    !edir.readRow(t.wfd(), self.w[i * t.wlen ..][0..t.wlen], t.w_off + r * t.w_stride) or
                    !edir.readRow(t.fd, self.s[i * t.slen ..][0..t.slen], t.s_off + r * t.s_stride) or
                    (t.mode == .affine and !edir.readRow(t.fd, self.b[i * t.slen ..][0..t.slen], t.b_off + r * t.s_stride)))
                {
                    self.bad.store(true, .release);
                    return false;
                }
            }
            return true;
        }
    };
};

/// Whether the page cache has no room for a prompt's Engram codes: under an eighth of RAM free or reclaimable, a
/// chunk's code pages (16 KiB a row read) push the tables' scales out of it.
pub fn cacheTight(available: u64, total: u64) bool {
    return available < total / 8;
}

pub fn scaleCopyFits(bytes: u64, available: u64, total: u64) bool {
    return bytes != 0 and total != 0 and available >= bytes and !cacheTight(available - bytes, total);
}

pub const ReadOrder = enum {
    off,
    half,
    @"half-map",

    pub fn configured() ReadOrder {
        return std.meta.stringToEnum(ReadOrder, env.span(.MLX_SERVE_DSV41_EG_ORDER) orelse if (edec.ps().pair_line) @as([]const u8, "half-map") else "") orelse .off;
    }
};

/// Engram rows read ahead on a thread of its own: per grid (a run of `len` tokens from position `at`),
/// layer by layer and span by span, the order the forward asks for them, so the SSD reads hide behind
/// the GPU work of the spans, layers and chunks before.
pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    tables: []const *const Table,
    grids: []Grid,
    span: usize,
    nc: usize,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    grid_reader: bool,
    first_read: eg_read.Options = .{},
    order: ReadOrder = .off,
    /// `MLX_SERVE_DSV41_EG_WARM`: once its reads are done, a prompt's first prefetch touches its first grid's
    /// first-table rows through the table's kept mapping (`warmFirstMapping`).
    warm_map: bool = false,
    trace: bool,
    /// A batch's grids (one a state, `startBatch`) read a layer at a time across all of them, as its forward asks.
    across: bool = false,
    /// What `take` spent waiting for rows the drive had not handed over yet: the forward's time at an Engram layer
    /// with nothing for the GPU to do.
    waited_ms: i64 = 0,
    /// When the reader thread began and ended (`crt.monotonicMs`; 0: not yet), for the chunk's wait line.
    read_t0_ms: std.atomic.Value(i64) = .init(0),
    read_t1_ms: std.atomic.Value(i64) = .init(0),

    /// `ids` is `[len][tables.len][nc]` row ids. A non-null rank identifies a prompt chunk.
    pub const Spec = struct { at: usize, len: usize, ids: []const u32, prompt_rank: ?u32 = null, first: bool = false, lead_spans: usize = 1 };

    const Grid = struct {
        at: usize,
        len: usize,
        ids: []u32,
        items: []Item,
        prompt_rank: ?u32,
        first: bool,
        /// Spans consumed by half A, or the first span of a prompt without scheduled halves.
        lead_spans: usize,
        stats: [MAX_LAYERS]Stats = @splat(.{}),
    };
    const Stats = struct {
        method: eg_read.Method = .off,
        prepare_ms: i64 = 0,
        lookup_ms: i64 = 0,
        distinct: usize = 0,
        lead_distinct: usize = 0,
        order: ReadOrder = .off,
        threads: usize = 0,
        lead_ready_ms: i64 = 0,
        hits: usize = 0,
        finished_ms: i64 = 0,
        read_ms: ?i64 = null,
        wait_ms: i64 = 0,
        taken: usize = 0,
        /// Rows touched through the kept mapping after a read through the descriptor (`warmFirstMapping`).
        warmed: usize = 0,
    };
    const Item = struct {
        raw: ?Table.Raw = null,
        bad_row: bool = false,
        state: std.atomic.Value(u8) = .init(pending),
    };
    const pending = 0;
    const done = 1;
    const failed = 2;

    /// Reads `specs` in order. Copies what it is given; the returned value must not move (the thread holds it).
    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startOrdered(gpa, tables, specs, nc, span, false);
    }

    /// `start` for a batch of states, one grid each: every grid's rows of a layer before the next layer's.
    pub fn startBatch(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startOrdered(gpa, tables, specs, nc, span, true);
    }

    fn startOrdered(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, across: bool) !*Prefetch {
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const own_tables = try gpa.dupe(*const Table, tables);
        errdefer gpa.free(own_tables);
        const grids = try gpa.alloc(Grid, specs.len);
        var made: usize = 0;
        errdefer {
            for (grids[0..made]) |g| freeGrid(gpa, g);
            gpa.free(grids);
        }
        var prompt = false;
        for (specs, grids) |sp, *g| {
            prompt = prompt or sp.prompt_rank != null;
            const ids = try gpa.dupe(u32, sp.ids);
            errdefer gpa.free(ids);
            const items = try gpa.alloc(Item, tables.len * ((sp.len + span - 1) / span));
            @memset(items, .{});
            g.* = .{ .at = sp.at, .len = sp.len, .ids = ids, .items = items, .prompt_rank = sp.prompt_rank, .first = sp.first, .lead_spans = sp.lead_spans };
            made += 1;
        }
        self.* = .{
            .gpa = gpa, .tables = own_tables, .grids = grids, .span = span, .nc = nc, .across = across,
            .grid_reader = prompt and env.onOr(.MLX_SERVE_DSV41_ENGRAM_GRID, edec.ps().pair_line),
            .trace = prompt and env.on(.DSV41_ENGRAM_TRACE),
            .order = if (prompt and specs[0].at == 0) ReadOrder.configured() else .off,
            .first_read = if (prompt and specs.len != 0 and specs[0].at == 0) eg_read.Options.parse(env.span(.MLX_SERVE_DSV41_EG_READ) orelse if (edec.ps().pair_line) @as([]const u8, "layer/1") else "") else .{},
            .warm_map = prompt and !across and specs.len != 0 and specs[0].at == 0 and env.onOr(.MLX_SERVE_DSV41_EG_WARM, edec.ps().pair_line),
        };
        // A hot verify can hand its rows straight to the caller. On the first miss
        // leave that table and the rest to the reader, keeping the completed prefix.
        if (comptime builtin.os.tag.isDarwin()) {
            if (!across and grids.len == 1 and grids[0].len <= @min(span, 6) and grids[0].len * nc <= GCD_ROWS) {
                for (tables, grids[0].items, 0..) |table, *item, layer| {
                    item.raw = self.readSpan(&grids[0], table, layer, 0, true, null) catch |err| switch (err) {
                        error.CacheMiss => break,
                        else => return err,
                    };
                    item.state.store(done, .release);
                } else return self;
            }
        }
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        return self;
    }

    fn freeGrid(gpa: std.mem.Allocator, g: Grid) void {
        for (g.items) |*item| if (item.raw) |r| r.deinit(gpa);
        gpa.free(g.items);
        gpa.free(g.ids);
    }

    fn run(self: *Prefetch) void {
        self.read_t0_ms.store(crt.monotonicMs(), .release);
        const read = self.readGrids();
        self.read_t1_ms.store(crt.monotonicMs(), .release);
        if (read and self.warm_map) self.warmFirstMapping();
    }

    fn readGrids(self: *Prefetch) bool {
        if (self.across) {
            for (0..self.tables.len) |layer| for (self.grids) |*g| if (!self.readGrid(g, layer)) return false;
        } else for (self.grids) |*g| for (0..self.tables.len) |layer| if (!self.readGrid(g, layer)) return false;
        return true;
    }

    /// Touches the first table's code pages of the first grid's rows through the kept mapping, behind the descriptor's
    /// read: a page's first touch through a mapping faults, so a prompt that starts with these rows again then reads
    /// them through the mapping without faults. Nothing is copied: the forward's rows are the reads' own.
    fn warmFirstMapping(self: *Prefetch) void {
        if (self.grids.len == 0 or self.tables.len == 0) return;
        const g = &self.grids[0];
        const t = self.tables[0];
        const map = t.first_mapping orelse return;
        // A read through the mapping touched the pages itself. Codes read past the page cache stay out of it.
        if (g.at != 0 or g.stats[0].method == .mmap or t.direct or t.past_cache.load(.acquire)) return;
        const len = t.wlen + (if (t.records()) t.slen else 0);
        if (len == 0) return;
        const stride = self.tables.len * self.nc;
        var seen: u8 = 0;
        var warmed: usize = 0;
        for (0..g.len) |tok| {
            if (self.stop.load(.acquire)) break;
            for (g.ids[tok * stride ..][0..self.nc]) |id| {
                if (id >= t.rows) continue;
                const bytes = map.row(t.w_off + @as(u64, id) * t.w_stride, len) orelse continue;
                seen +%= bytes[0] +% bytes[len - 1];
                warmed += 1;
            }
        }
        std.mem.doNotOptimizeAway(seen);
        g.stats[0].warmed = warmed;
    }

    /// Every span of `layer` in `g`, false once stopped.
    fn readGrid(self: *Prefetch, g: *Grid, layer: usize) bool {
        const n_spans = g.items.len / self.tables.len;
        if (self.stop.load(.acquire)) return false;
        const prompt = g.prompt_rank != null;
        const stats = &g.stats[layer];
        const timed = self.trace and prompt;
        const start_ms = if (timed) crt.monotonicMs() else 0;
        defer if (timed) {
            stats.finished_ms = crt.monotonicMs();
            stats.read_ms = stats.finished_ms - start_ms;
        };
        if (self.grid_reader and prompt) {
            self.readDeadlines(g, layer, n_spans) catch |err| {
                if (err == error.Canceled) return false;
                failTable(g, layer, n_spans);
                return true;
            };
        } else if (readsWhole(g.len, self.tables[layer])) {
            self.readGridTable(g, self.tables[layer], layer, n_spans);
        } else for (0..n_spans) |k| {
            if (self.stop.load(.acquire)) return false;
            const item = &g.items[layer * n_spans + k];
            if (item.state.load(.acquire) == done) continue;
            item.raw = self.readSpan(g, self.tables[layer], layer, k, false, if (timed) &stats.hits else null) catch null;
            item.state.store(if (item.raw != null) done else failed, .release);
        }
        return true;
    }

    /// Resident MXFP8 grids reuse the same row cache whether or not the OS has room for code pages.
    fn readsWhole(len: usize, table: *const Table) bool {
        return len >= grid_rows and (table.direct or table.past_cache.load(.acquire) or (table.mode == .mxfp8 and table.cfd >= 0));
    }

    /// Keep the admission reader on a cold first grid. Sample code pages before choosing a whole-table read.
    fn firstReader(self: *const Prefetch, g: *const Grid, layer: usize, order: bool) eg_read.Options {
        const table = self.tables[layer];
        var requested = self.first_read;
        if (order and requested.method == .off) requested = .{ .method = .layer, .threads = 1 };
        if (order and self.order == .@"half-map") requested.method = if (table.first_mapping != null) .mmap else .layer;
        if (requested.method == .off or g.at != 0 or g.len == 0 or table.direct or table.past_cache.load(.acquire)) return .{};
        var ids: [32]u32 = undefined;
        const n = @min(ids.len, g.len);
        for (ids[0..n], 0..) |*id, i| {
            const tok = i * g.len / n;
            id.* = g.ids[(tok * self.tables.len + layer) * self.nc + i % self.nc];
        }
        return if ((table.cached(ids[0..n]) orelse 0) == n) requested else .{};
    }

    /// References sort by file row, then position. The first position gives the span that needs the read.
    fn readDeadlines(self: *Prefetch, g: *Grid, layer: usize, n_spans: usize) !void {
        const a = self.gpa;
        const table = self.tables[layer];
        const items = g.items[layer * n_spans ..][0..n_spans];
        const stats = &g.stats[layer];
        const width = self.span * self.nc;
        if (n_spans == 0) return;
        const started = if (self.trace) crt.monotonicMs() else 0;
        const order = self.order != .off and g.at == 0 and layer == 0 and g.lead_spans > 0 and g.lead_spans < n_spans;
        const reader = self.firstReader(g, layer, order);
        const half = order and reader.method != .off;
        if (half) stats.order = if (self.order == .@"half-map" and table.first_mapping == null) .half else self.order;
        stats.method = reader.method;
        stats.threads = if (reader.method != .off) reader.threads else if (table.direct) GRID_THREADS else PAR_THREADS;
        if (half and env.one(.PREFILL_TRACE)) log.info("[dsv41-engram] rank={d} pos={d} order={s} lead_spans={d}/{d} reader={s} workers={d}\n", .{
            g.prompt_rank.?, g.at, @tagName(stats.order), g.lead_spans, n_spans, @tagName(reader.method), reader.threads,
        });
        const refs = try a.alloc(u64, g.len * self.nc);
        defer a.free(refs);
        for (0..g.len) |tok| {
            const ids = g.ids[(tok * self.tables.len + layer) * self.nc ..][0..self.nc];
            for (ids, tok * self.nc..) |id, pos| refs[pos] = (@as(u64, id) << 32) | pos;
        }
        std.mem.sort(u64, refs, {}, std.sort.asc(u64));
        if (reader.method != .off and !half) return self.readFirstTable(table, items, refs, width, reader, stats, started, g.lead_spans);
        const deadlines = try a.alloc(std.ArrayList(u32), if (half) 2 else n_spans);
        defer a.free(deadlines);
        @memset(deadlines, .empty);
        defer for (deadlines) |*d| d.deinit(a);
        for (refs, 0..) |ref, i| {
            if (i > 0 and refs[i - 1] >> 32 == ref >> 32) continue;
            const first: u32 = @truncate(ref);
            const span = first / width;
            const batch = if (half) @intFromBool(span >= g.lead_spans) else span;
            try deadlines[batch].append(a, @intCast(i));
            stats.distinct += 1;
        }
        // Each read fills all future uses before publishing its first span.
        for (items, 0..) |*item, k| item.raw = try table.allocRaw(a, @min(width, refs.len - k * width));
        const cap = if (half) @max(deadlines[0].items.len, deadlines[1].items.len) else @min(width, refs.len);
        const ids = try a.alloc(u32, cap);
        defer a.free(ids);
        const ok = try a.alloc(bool, cap);
        defer a.free(ok);
        if (self.trace) stats.prepare_ms = crt.monotonicMs() - started;
        var published: usize = 0;
        for (deadlines, 0..) |d, batch| {
            if (self.stop.load(.acquire)) return error.Canceled;
            for (d.items, 0..) |first, i| ids[i] = @intCast(refs[first] >> 32);
            const n = d.items.len;
            // Prompt misses stay local to the grid so they cannot evict decode rows.
            const t0 = if (self.trace) crt.monotonicMs() else 0;
            const u = try table.readSorted(a, ids[0..n], stats.threads, .{
                .ok = ok[0..n], .hits = &stats.hits, .pooled = half or (g.first and layer == 0), .method = reader.method, .used = &stats.method,
                .mapping = if (stats.order == .@"half-map") table.first_mapping else null,
            });
            if (self.trace) stats.lookup_ms += crt.monotonicMs() - t0;
            defer u.deinit(a);
            for (d.items, ids[0..n], 0..) |first, id, i| {
                for (refs[first..]) |ref| {
                    if (ref >> 32 != id) break;
                    const pos: u32 = @truncate(ref);
                    const dst = &items[pos / width];
                    if (!ok[i]) {
                        dst.bad_row = true;
                        continue;
                    }
                    table.copyRow(dst.raw.?, pos % width, u, i);
                }
            }
            const end = if (!half) batch + 1 else if (batch == 0) g.lead_spans else items.len;
            for (items[published..end]) |*item| item.state.store(if (item.bad_row) failed else done, .release);
            published = end;
            if (end == g.lead_spans and self.trace) stats.lead_ready_ms = crt.monotonicMs();
            if (half and batch == 0) stats.lead_distinct = n;
        }
    }

    /// One dispatch per table. Publish in forward order so layer 1 can consume a span while the next is copied.
    fn readFirstTable(self: *Prefetch, t: *const Table, items: []Item, refs: []const u64, width: usize, reader: eg_read.Options, stats: *Stats, started: i64, lead_spans: usize) !void {
        const a = self.gpa;
        const ids = try a.alloc(u32, refs.len);
        defer a.free(ids);
        const slots = try a.alloc(u32, refs.len);
        defer a.free(slots);
        var n: usize = 0;
        for (refs) |ref| {
            const id: u32 = @intCast(ref >> 32);
            if (n == 0 or ids[n - 1] != id) {
                ids[n] = id;
                n += 1;
            }
            slots[@as(u32, @truncate(ref))] = @intCast(n - 1);
        }
        stats.distinct = n;
        const ok = try a.alloc(bool, n);
        defer a.free(ok);
        if (self.stop.load(.acquire)) return error.Canceled;
        const t0 = if (self.trace) crt.monotonicMs() else 0;
        if (self.trace) stats.prepare_ms = t0 - started;
        const u = try t.readSorted(a, ids[0..n], reader.threads, .{
            .ok = ok, .hits = &stats.hits, .pooled = true, .method = reader.method, .used = &stats.method,
        });
        defer u.deinit(a);
        if (self.trace) stats.lookup_ms = crt.monotonicMs() - t0;
        for (items, 0..) |*item, k| {
            if (self.stop.load(.acquire)) return error.Canceled;
            const span_slots = slots[k * width .. @min((k + 1) * width, refs.len)];
            const raw = try t.allocRaw(a, span_slots.len);
            item.raw = raw;
            for (span_slots, 0..) |slot, i| {
                if (!ok[slot]) {
                    item.bad_row = true;
                    break;
                }
                t.copyRow(raw, i, u, slot);
            }
            item.state.store(if (item.bad_row) failed else done, .release);
            if (k + 1 == lead_spans and self.trace) stats.lead_ready_ms = crt.monotonicMs();
        }
    }

    /// The direct Engram reads: table `layer`'s rows of the whole grid: its ids sorted and made distinct, read once
    /// (`Table.readSorted`), then each span's rows copied out of them; every span of the table done together (the layer
    /// reads them all before its eval). A failed read fails every span of the table, as a failed span read fails that
    /// span.
    fn readGridTable(self: *Prefetch, g: *Grid, table: *const Table, layer: usize, n_spans: usize) void {
        const nc = self.nc;
        const nt = self.tables.len;
        const all = self.gpa.alloc(u32, g.len * nc) catch return failTable(g, layer, n_spans);
        defer self.gpa.free(all);
        for (0..g.len) |tok| @memcpy(all[tok * nc ..][0..nc], g.ids[(tok * nt + layer) * nc ..][0..nc]);
        const uniq = self.gpa.alloc(u32, all.len) catch return failTable(g, layer, n_spans);
        defer self.gpa.free(uniq);
        const nu = Table.distinctSlots(self.gpa, all, uniq) catch return failTable(g, layer, n_spans);
        // Resident tables on the bypass descriptor issue independent code reads alongside cached scales.
        const cap = if (table.mode == .mxfp8 and table.past_cache.load(.acquire)) @as(usize, edec.pool_threads) else GRID_THREADS;
        const u = table.readCachedSorted(self.gpa, uniq[0..nu], cap) catch return failTable(g, layer, n_spans);
        defer u.deinit(self.gpa);
        for (0..n_spans) |k| {
            const lo = k * self.span;
            const hi = @min(g.len, lo + self.span);
            const item = &g.items[layer * n_spans + k];
            item.raw = spanRows(self.gpa, table, u, all[lo * nc .. hi * nc]) catch null;
            item.state.store(if (item.raw != null) done else failed, .release);
        }
    }
    fn failTable(g: *Grid, layer: usize, n_spans: usize) void {
        for (g.items[layer * n_spans ..][0..n_spans]) |*item| {
            if (item.state.load(.acquire) == pending) item.state.store(failed, .release);
        }
    }
    /// Scatter the distinct rows back into prompt order.
    fn spanRows(gpa: std.mem.Allocator, table: *const Table, u: Table.Raw, slots: []const u32) !Table.Raw {
        const raw = try table.allocRaw(gpa, slots.len);
        for (slots, 0..) |lo, i| table.copyRow(raw, i, u, lo);
        return raw;
    }
    fn readSpan(self: *Prefetch, g: *const Grid, table: *const Table, layer: usize, k: usize, cached_only: bool, hits: ?*usize) !Table.Raw {
        const lo = k * self.span;
        const hi = @min(g.len, lo + self.span);
        const mine = try self.gpa.alloc(u32, (hi - lo) * self.nc);
        defer self.gpa.free(mine);
        for (lo..hi) |t| @memcpy(mine[(t - lo) * self.nc ..][0..self.nc], g.ids[(t * self.tables.len + layer) * self.nc ..][0..self.nc]);
        if (cached_only) return table.readAll(self.gpa, mine, true, null);
        return table.readCounted(self.gpa, mine, hits);
    }

    /// Does a grid start at `at` and cover `len` tokens? A position check only: `matches` decides what is handed over.
    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        for (self.grids) |*g| if (g.at == at and g.len >= len) return true;
        return false;
    }

    /// Does the grid `take` reads at `at` begin with `rows` (`Hash.rows` of a chunk) in spans of `span`, and no more
    /// than a span wider? Then each span hands over the rows a read of `rows` would; a position alone can carry another
    /// history's ids.
    pub fn matches(self: *const Prefetch, at: usize, rows: []const u32, span: usize) bool {
        if (self.span != span) return false;
        for (self.grids) |*g| if (g.at == at) {
            const per_token = if (g.len == 0) 0 else g.ids.len / g.len;
            return g.ids.len >= rows.len and g.ids.len - rows.len <= span * per_token and std.mem.eql(u32, g.ids[0..rows.len], rows);
        };
        return false;
    }

    /// The rows of `layer`'s span `k` of the grid at `at`, once read (the caller frees them).
    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        for (self.grids) |*g| if (g.at == at) {
            const item = &g.items[layer * (g.items.len / self.tables.len) + k];
            if (item.state.load(.acquire) == pending) {
                const t0 = crt.monotonicMs();
                while (item.state.load(.acquire) == pending) std.Thread.yield() catch {};
                const wait = crt.monotonicMs() - t0;
                self.waited_ms += wait;
                if (self.trace) g.stats[layer].wait_ms += wait;
            }
            if (item.state.load(.acquire) == failed) return error.EngramRead;
            const raw = item.raw orelse return error.EngramRead;
            item.raw = null;
            if (self.trace) g.stats[layer].taken += 1;
            return raw;
        };
        return error.EngramRead;
    }

    fn distinctRows(self: *const Prefetch, g: *const Grid, layer: usize) !usize {
        var seen = std.AutoHashMap(u32, void).init(self.gpa);
        defer seen.deinit();
        for (0..g.len) |tok| {
            for (g.ids[(tok * self.tables.len + layer) * self.nc ..][0..self.nc]) |id| try seen.put(id, {});
        }
        return seen.count();
    }

    fn report(self: *const Prefetch, g: *const Grid) void {
        for (g.stats[0..self.tables.len], 0..) |st, layer| {
            const ms = st.read_ms orelse continue;
            const distinct = if (self.grid_reader) st.distinct else self.distinctRows(g, layer) catch continue;
            log.info("[dsv41-engram-trace] rank={d} pos={d} rows={d} table={d} grid={d} refs={d} distinct={d} lru_hits={d} read_ms={d} take_wait_ms={d} taken={d}/{d} resident_scale_bytes={d} reader={s} worker_limit={d} ready_ms={d} prepare_ms={d} lookup_ms={d} order={s} lead_spans={d} lead_distinct={d} lead_ready_ms={d}\n", .{
                g.prompt_rank.?, g.at, g.len, layer, @intFromBool(self.grid_reader), g.len * self.nc,
                distinct, st.hits, ms, st.wait_ms, st.taken, g.items.len / self.tables.len, self.tables[layer].scales.len, @tagName(st.method),
                if (st.threads > 0) st.threads else if (self.tables[layer].direct) @as(usize, GRID_THREADS) else PAR_THREADS,
                st.finished_ms - self.read_t0_ms.load(.acquire), st.prepare_ms, st.lookup_ms, @tagName(st.order),
                g.lead_spans, st.lead_distinct, if (st.lead_ready_ms != 0) st.lead_ready_ms - self.read_t0_ms.load(.acquire) else 0,
            });
        }
    }

    /// Stops the thread, frees what was never taken and the prefetch itself.
    pub fn finish(self: *Prefetch) void {
        self.stop.store(true, .release);
        if (self.thread) |t| t.join();
        for (self.grids) |*g| {
            if (self.trace) self.report(g);
            freeGrid(self.gpa, g.*);
        }
        self.gpa.free(self.grids);
        self.gpa.free(self.tables);
        self.gpa.destroy(self);
    }
};

/// The most rows read a row a GCD work item (`Table.read`).
const GCD_ROWS = 512;

/// Below this length the 2048-bucket histogram passes cost more than `std.mem.sort`.
const RADIX_MIN_LEN: usize = 512;

/// 11-bit LSD radix sort ascending on the upper bits starting at `start_shift` (stable for lower bits).
fn radixSortAsc(comptime T: type, comptime start_shift: u7, gpa: std.mem.Allocator, items: []T) void {
    if (items.len < RADIX_MIN_LEN) return std.mem.sort(T, items, {}, std.sort.asc(T));
    const buf = gpa.alloc(T, items.len) catch return std.mem.sort(T, items, {}, std.sort.asc(T));
    defer gpa.free(buf);
    const bits = 11;
    const mask: T = (1 << bits) - 1;
    var max_key: u32 = 0;
    for (items) |v| max_key = @max(max_key, @as(u32, @truncate(v >> start_shift)));
    if (max_key == 0) return;
    var src: []T = items;
    var dst: []T = buf;
    var shift: u7 = start_shift;
    while (shift < @bitSizeOf(T) and (max_key >> @intCast(shift - start_shift)) != 0) : (shift += bits) {
        var count: [1 << bits]u32 = @splat(0);
        for (src) |v| count[@intCast((v >> @intCast(shift)) & mask)] += 1;
        var sum: u32 = 0;
        for (&count) |*c| {
            const k = c.*;
            c.* = sum;
            sum += k;
        }
        for (src) |v| {
            const d: usize = @intCast((v >> @intCast(shift)) & mask);
            dst[count[d]] = v;
            count[d] += 1;
        }
        std.mem.swap([]T, &src, &dst);
    }
    if (src.ptr != items.ptr) @memcpy(items, src);
}
const qos_user_initiated: isize = 0x19;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn dispatch_apply_f(iterations: usize, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;

const PAR_ROWS_PER_THREAD = 16;
const PAR_THREADS = 32;

/// The direct Engram reads: a prompt span's read threads when the reads go past the cache.
const PAR_THREADS_DIRECT = 20;
/// A prompt grid's table read's threads: one direct 4 KB pread a row. Past ~20 the drive gives no more reads while the
/// kernel's contention multiplies each read's CPU. Exact: the same rows into the same buffers; only how many threads
/// read them.
const GRID_THREADS = 20;
comptime {
    if (GRID_THREADS < PAR_THREADS_DIRECT) @compileError("GRID_THREADS below PAR_THREADS_DIRECT");
}
/// The direct Engram reads: a grid of at least this many tokens (a prompt's) reads each table whole.
const grid_rows = 1024;
fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    return crt.pread(fd, dst.ptr, dst.len, @intCast(off)) == @as(isize, @intCast(dst.len));
}

/// macOS `struct radvisory`.
const Radvisory = extern struct { ra_offset: i64, ra_count: c_int };

fn rdadvise(fd: c_int, off: u64, len: usize) void {
    var ra: Radvisory = .{ .ra_offset = @intCast(off), .ra_count = @intCast(len) };
    _ = std.c.fcntl(fd, std.c.F.RDADVISE, &ra);
}

fn fileSize(fd: c_int) u64 {
    return @intCast(@max(crt.seekEnd(fd), 0));
}

fn openAt(a: std.mem.Allocator, dir_path: []const u8, name: []const u8) !c_int {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
    const fd = crt.openRead(path);
    if (fd < 0) return error.FileNotFound;
    // Rows are read at random: read-ahead would pull their neighbours in.
    if (comptime builtin.os.tag.isDarwin()) _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    return fd;
}

const testing = std.testing;

fn releaseConfig() Config {
    var cfg: Config = .{};
    cfg.model_type = "deepseek_v41";
    cfg.dsv41_n_engram_layers = 2;
    cfg.dsv41_engram_layers[0] = 1;
    cfg.dsv41_engram_layers[1] = 14;
    cfg.dsv41_engram_rows[0] = 384006168;
    cfg.dsv41_engram_rows[1] = 384016682;
    cfg.dsv41_engram_max_ngram = 4;
    cfg.dsv41_engram_vocab_size = 16000000;
    cfg.dsv41_engram_n_heads = 8;
    cfg.dsv41_engram_compressed_vocab = 99092;
    return cfg;
}

test "dsv41 engram: hash multipliers are numpy default_rng(10007 * layer) draws" {
    // The integers DeepSeek's engram.py derives for the release (also shipped
    // verbatim in the OpensourceWTF repack's engram-manifest.json).
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const want = [2][4]u64{
        .{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 },
        .{ 67716810739261, 51510806800915, 30921347202721, 82619226485591 },
    };
    for (want, 0..) |row, l| try testing.expectEqualSlices(u64, &row, h.mult[l][0..4]);
}

test "dsv41 engram: prime buckets continue across layers and fill the declared tables" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    try testing.expectEqualSlices(u64, &.{ 16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183 }, h.primes[0][0..8]);
    try testing.expectEqualSlices(u64, &.{ 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889 }, h.primes[1][16..24]);
    try testing.expectEqualSlices(u64, &.{ 0, 16000477, 32000964, 48001463, 64001970 }, h.offsets[1][0..5]);
    var bad = cfg;
    bad.dsv41_engram_rows[1] += 1;
    try testing.expectError(error.EngramTableRows, Hash.init(&bad, 2));
}

test "dsv41 engram: row ids match DeepSeek's NgramHashState across prefill and decode" {
    // inference/engram.py over compressed ids [3, 99091, 2, 77, 77, 1024], then
    // one decode step [5] at position 6 (identity token map, pad = 2).
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const prompt = [_]u32{ 3, 99091, 2, 77, 77, 1024 };
    var pre: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &prompt, &pre);
    try testing.expectEqualSlices(u32, &.{ 7010988, 29651738, 47710115, 48176674, 72877570, 81111450, 101228567, 120693201, 143450283, 146576661, 168605081, 191902092, 196072724, 214158605, 233287660, 246388310, 261549600, 286523983, 293659617, 313227845, 320939872, 340508126, 357771274, 372619255 }, pre[0..24]);
    try testing.expectEqualSlices(u32, &.{ 11344931, 28156158, 45201617, 61942444, 78326219, 85383927, 106445668, 125242217, 129707946, 158452422, 167536917, 177080926, 202551179, 221735906, 238090062, 254314270, 259798390, 277434364, 301936998, 307898224, 335252679, 339837629, 352557585, 368186488 }, pre[(5 * 2 + 1) * 24 ..][0..24]);
    var dec: [2 * 24]u32 = undefined;
    h.rows(&prompt, &.{5}, &dec);
    try testing.expectEqualSlices(u32, &.{ 14359625, 17064925, 34766379, 48382691, 68824895, 91643820, 111054239, 121732398, 132594636, 146910113, 174982973, 181797503, 206306954, 210573457, 224988242, 243323351, 267856496, 279543941, 298892988, 316569280, 333687525, 351365567, 362014820, 382511691 }, dec[0..24]);
    // A chunk boundary anywhere hashes the same rows.
    var split: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, prompt[0..2], split[0 .. 2 * 48]);
    h.rows(prompt[0..2], prompt[2..], split[2 * 48 ..]);
    try testing.expectEqualSlices(u32, &pre, &split);
}

test "dsv41 engram: a dead token (an image span's) makes every n-gram across it the all-pad one" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    // ... 3 [image] 77: the image's own row and 77's shifts past it read pad.
    const ids = [_]u32{ 3, Hash.DEAD, 77 };
    var got: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &ids, &got);
    var want: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &.{2}, want[48..96]); // the image's own row: every slot pad
    try testing.expectEqualSlices(u32, want[48..96], got[48..96]);
    h.rows(&.{ 2, 2 }, &.{77}, want[96..]); // 77 with only pad behind it
    try testing.expectEqualSlices(u32, want[96..], got[96..]);
    // The token before the image hashes as if nothing followed it (no look-ahead).
    h.rows(&.{}, &.{3}, want[0..48]);
    try testing.expectEqualSlices(u32, want[0..48], got[0..48]);
}

test "dsv41 engram: a read-ahead matches only the ids hashed from its own history, not its position and tokens alone" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const nc = h.cols();
    const chunk = [_]u32{ 77, 5, 1024 };
    var mine: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 99091, 2 }, &chunk, &mine);
    var other: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 41, 9 }, &chunk, &other);
    // Read ahead at 3 from the first history; a chunk of the same tokens at 3 after another history.
    const pf = try Prefetch.start(testing.allocator, &.{}, &.{.{ .at = 3, .len = 3, .ids = &mine }}, nc, 2);
    defer pf.finish();
    try testing.expect(pf.covers(3, 3));
    try testing.expect(!pf.matches(3, &other, 2));
    try testing.expect(pf.matches(3, &mine, 2));
    // A narrower chunk adopts the grid's first rows; another position or span partition does not.
    try testing.expect(pf.matches(3, mine[0 .. 2 * 2 * nc], 2));
    try testing.expect(!pf.matches(4, &mine, 2));
    try testing.expect(!pf.matches(3, &mine, 4));
}

test "dsv41 engram: a chunk adopts a read-ahead at most one span wider than itself" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const nc = h.cols();
    var ids: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 99091, 2 }, &.{ 77, 5, 1024 }, &ids);
    // A grid of three tokens in spans of one.
    const pf = try Prefetch.start(testing.allocator, &.{}, &.{.{ .at = 3, .len = 3, .ids = &ids }}, nc, 1);
    defer pf.finish();
    try testing.expect(pf.matches(3, &ids, 1));
    try testing.expect(pf.matches(3, ids[0 .. 2 * 2 * nc], 1));
    // One token would wait behind the reads of two spans it never takes.
    try testing.expect(!pf.matches(3, ids[0 .. 2 * nc], 1));
}

/// An MLX pack's layer-1 table in one shard: 4 rows, head_dim 64, 8-bit g32
/// (weight [4, 16] U32, scales/biases [4, 2] BF16 = 288 bytes); `prefix` nests
/// its names (oMLX's packs: `language_model.`).
pub fn writeAffineFixture(io: std.Io, dir: std.Io.Dir, comptime prefix: []const u8) !void {
    const n = prefix ++ "layers.1.engram.embed.";
    const hdr = "{\"" ++ n ++ "weight\":{\"dtype\":\"U32\",\"shape\":[4,16],\"data_offsets\":[0,256]}," ++
        "\"" ++ n ++ "scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[256,272]}," ++
        "\"" ++ n ++ "biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[272,288]}}";
    var shard: [8 + hdr.len + 288]u8 = @splat(0);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    try dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{" ++
        "\"" ++ n ++ "weight\":\"model-00001.safetensors\",\"" ++ n ++ "scales\":\"model-00001.safetensors\"," ++
        "\"" ++ n ++ "biases\":\"model-00001.safetensors\"}}" });
}

test "dsv41 engram: a table nested under language_model. (oMLX's packs) opens like a bare one" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeAffineFixture(io, td.dir, weights_load.dsv41_text_prefix);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 288), t.shardBytes());
}

/// oMLX's lossless layout: 4 rows of head_dim 64 as raw e4m3 codes (1.0) with row r's first scale 2^r, its second 0.5.
pub fn writeRawFp8Fixture(io: std.Io, dir: std.Io.Dir) !void {
    return writeRawFp8FixtureAt(io, dir, "engram/model-00002-of-00002.safetensors");
}

/// `writeRawFp8Fixture` with the table in `file`; a top-level `file` is a shard the index names.
fn writeRawFp8FixtureAt(io: std.Io, dir: std.Io.Dir, comptime file: []const u8) !void {
    const hdr = "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,64],\"data_offsets\":[0,256]}," ++
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,2],\"data_offsets\":[256,264]}}";
    var shard: [8 + hdr.len + 264]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    @memset(data[0..256], 0x38); // e4m3 1.0
    for (0..4) |r| {
        data[256 + 2 * r] = @intCast(127 + r); // 2^r for the first 32 columns
        data[256 + 2 * r + 1] = 126; // 0.5 for the rest
    }
    const top = comptime std.mem.indexOfScalar(u8, file, '/') == null;
    if (!top) try dir.createDirPath(io, std.fs.path.dirname(file).?);
    try dir.writeFile(io, .{ .sub_path = file, .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"omlx_deepseek_v41\":{\"version\":1,\"engram_tables\":{" ++
        "\"language_model.layers.1.engram.embed\":{\"weight_key\":\"layers.1.engram.embed.weight\",\"weight_file\":\"" ++ file ++ "\"," ++
        "\"scale_key\":\"layers.1.engram.embed.scale\",\"scale_file\":\"" ++ file ++ "\",\"bias_key\":null,\"bits\":null,\"group_size\":null}}}}" });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = if (top)
        "{\"weight_map\":{\"layers.1.engram.embed.weight\":\"" ++ file ++ "\",\"layers.1.engram.embed.scale\":\"" ++ file ++ "\"}}"
    else
        "{\"weight_map\":{}}" });
}

test "dsv41 engram: oMLX's raw fp8 table inside a shard the index names bills its bytes there" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8FixtureAt(io, td.dir, "model-00002-of-00002.safetensors");
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 4 * 64 + 4 * 2), t.shardBytes());
}

test "dsv41 engram: oMLX's lossless pack reads the release's raw fp8 table from the shard its config names" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 0), t.shardBytes());
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    try testing.expectEqual(@as(f32, 8), v[0]);
    try testing.expectEqual(@as(f32, 0.5), v[63]);
    try testing.expectEqual(@as(f32, 1), v[64]);
    try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
}

/// The DS4 layout's GGUF: an F32 tensor, then layer 1's table as I8 [66, 4] records of head_dim 64 holding
/// `writeRawFp8Fixture`'s rows (codes 1.0, row r's first scale 2^r, its second 0.5).
fn writeDs4Fixture(io: std.Io, dir: std.Io.Dir) !void {
    const a = testing.allocator;
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(a);
    try b.appendSlice(a, "GGUF" ++ std.mem.toBytes(@as(u32, 3)) ++ std.mem.toBytes(@as(u64, 2)) ++ std.mem.toBytes(@as(u64, 0)));
    const tensors = [_]struct { []const u8, []const u64, u32, u64 }{
        .{ "x", &.{8}, 0, 0 },
        .{ "blk.1." ++ ds41_gguf.engram_leaf, &.{ 66, 4 }, @backingInt(ds41_gguf.engram_row_type), 32 },
    };
    for (tensors) |t| {
        try b.appendSlice(a, &std.mem.toBytes(@as(u64, t[0].len)));
        try b.appendSlice(a, t[0]);
        try b.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(t[1].len))));
        for (t[1]) |d| try b.appendSlice(a, &std.mem.toBytes(d));
        try b.appendSlice(a, &std.mem.toBytes(t[2]));
        try b.appendSlice(a, &std.mem.toBytes(t[3]));
    }
    while (b.items.len % 32 != 0) try b.append(a, 0);
    try b.appendNTimes(a, 0, 32);
    for (0..4) |r| {
        try b.appendNTimes(a, 0x38, 64);
        try b.appendSlice(a, &.{ @intCast(127 + r), 126 });
    }
    try dir.writeFile(io, .{ .sub_path = "m.gguf", .data = b.items });
}

test "dsv41 engram: the DS4 layout's I8 table reads the release's fp8 records in place; another geometry is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeDs4Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/m.gguf", .{buf[0..try td.dir.realPath(io, &buf)]});
    defer testing.allocator.free(path);
    var set = try gguf_root.gguf.File.open(testing.allocator, path);
    defer set.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var t = try Table.ggufTable(arena.allocator(), &set, 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 0), t.shardBytes());
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    try testing.expectEqual(@as(f32, 8), v[0]);
    try testing.expectEqual(@as(f32, 0.5), v[63]);
    try testing.expectEqual(@as(f32, 1), v[64]);
    try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
    try testing.expectError(error.EngramTableGeometry, Table.ggufTable(arena.allocator(), &set, 0, 1, 5, 64));
    try testing.expectError(error.EngramTableGeometry, Table.ggufTable(arena.allocator(), &set, 0, 1, 4, 32));
}

test "dsv41 engram: a DS4 GGUF's hash constants are the ones the plugin derives, its rows read in place (a real GGUF, env-gated)" {
    const path = std.mem.span(@import("../../env.zig").get(.MLX_SERVE_GGUF_TEST_MODEL) orelse return error.SkipZigTest);
    var set = try gguf_root.gguf.File.open(testing.allocator, path);
    defer set.deinit();
    if (set.getString("deepseek41.engram.encoding") == null) return error.SkipZigTest;
    const hp = try ds41_gguf.Hparams.read(&set);
    var cfg = releaseConfig();
    cfg.dsv41_n_engram_layers = hp.n_engram;
    cfg.dsv41_engram_max_ngram = hp.engram_ngram;
    cfg.dsv41_engram_n_heads = hp.engram_heads;
    cfg.dsv41_engram_vocab_size = hp.engram_vocab;
    cfg.dsv41_engram_compressed_vocab = hp.engram_compressed;
    for (0..hp.n_engram) |k| {
        cfg.dsv41_engram_layers[k] = @intCast(hp.engram_layers[k]);
        cfg.dsv41_engram_rows[k] = hp.engram_rows[k];
    }
    const map = try loadTokenMap(testing.allocator, path, hp.vocab, hp.engram_compressed);
    defer testing.allocator.free(map);
    const file_map = set.getArray("deepseek41.engram.token_map").?;
    try testing.expectEqual(map.len, file_map.len);
    for (map, 0..) |v, i| try testing.expectEqual(@as(i64, v), file_map.int(i));
    const h = try Hash.init(&cfg, map[hp.engram_pad]);
    const primes = set.getArray("deepseek41.engram.primes").?;
    const mults = set.getArray("deepseek41.engram.multipliers").?;
    for (0..hp.n_engram) |l| {
        for (0..h.cols()) |c| try testing.expectEqual(primes.int(l * h.cols() + c), @as(i64, @intCast(h.primes[l][c])));
        for (0..h.max_ngram) |k| try testing.expectEqual(mults.int(l * h.max_ngram + k), @as(i64, @intCast(h.mult[l][k])));
    }

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for (0..hp.n_engram) |k| {
        var t = try Table.ggufTable(arena.allocator(), &set, k, hp.engram_layers[k], hp.engram_rows[k], hp.engram_dim);
        defer t.close();
        const rows = try t.gather(testing.allocator, &.{ 0, @intCast(hp.engram_rows[k] / 2), @intCast(hp.engram_rows[k] - 1) }, s);
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_array_eval(rows));
        var sq: f64 = 0;
        for (mlx.mlx_array_data_float32(rows).?[0 .. 3 * hp.engram_dim]) |v| {
            try testing.expect(std.math.isFinite(v));
            sq += v * v;
        }
        try testing.expect(sq > 0);
    }
}

test "dsv41 engram: rows asked of the kernel ahead read as a plain gather does; an out-of-range id is skipped there and refused by the read" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const ids = [_]u32{ 3, 1, 3, 0, 7 };
    t.advise(&ids, 0, 1);
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &ids));
    const rows = try t.gather(testing.allocator, ids[0..4], s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    for (ids[0..4], 0..) |id, i| {
        try testing.expectEqual(@as(f32, @floatFromInt(@as(u32, 1) << @intCast(id))), v[i * 64]);
        try testing.expectEqual(@as(f32, 0.5), v[i * 64 + 63]);
    }
}

test "dsv41 engram: the page cache's hold on a table's rows is counted without reading them" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const wlen = 256;
    const rows: u64 = 1 << 18;
    // The first 64 KiB is written, so the cache holds its pages. The rest of the file is a hole nothing has read.
    var head: [64 << 10]u8 = undefined;
    @memset(&head, 0x38);
    try td.dir.writeFile(io, .{ .sub_path = "codes", .data = &head });
    const f = try td.dir.openFile(io, "codes", .{ .mode = .read_write });
    defer f.close(io);
    try testing.expectEqual(@as(c_int, 0), std.c.ftruncate(f.handle, @intCast(rows * wlen)));
    var t: Table = .{ .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = rows * wlen, .s_stride = 1, .slen = 1 };
    const written = [_]u32{ 0, 1, 63, 64, 255 };
    const hole = [_]u32{ 1 << 17, (1 << 17) + 5000, (1 << 18) - 1 };
    // A Linux guest's view of a host directory (virtiofs) keeps no page cache the kernel reports.
    if (!builtin.os.tag.isDarwin() and t.cached(&written) == 0) return error.SkipZigTest;
    try testing.expectEqual(@as(?usize, written.len), t.cached(&written));
    try testing.expectEqual(@as(?usize, 0), t.cached(&hole));
    try testing.expectEqual(@as(?usize, written.len), t.cached(&(written ++ hole)));
    // An id past the table is not held.
    try testing.expectEqual(@as(?usize, 0), t.cached(&.{1 << 18}));
    // Records of 264 bytes: rows 15 and 62 lie across a 4 KiB and a 16 KiB page, both written. Row 248 ends in the hole.
    const records: Table = .{ .fd = f.handle, .rows = 1 << 17, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = 264, .wlen = wlen, .s_off = wlen, .s_stride = 264, .slen = 8 };
    try testing.expectEqual(@as(?usize, 2), records.cached(&.{ 15, 62, 248 }));
    // A table read past the cache holds none of its rows.
    t.direct = true;
    try testing.expectEqual(@as(?usize, 0), t.cached(&written));
}

test "dsv41 engram: a read split over threads lands every row where one thread puts it, and still refuses a bad id" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    // A 6-row verify's 144 rows of one table.
    var ids: [144]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    const raw = try t.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    for (ids, 0..) |id, i| {
        try testing.expectEqual(@as(u8, @intCast(127 + id)), raw.s[2 * i]);
        try testing.expectEqual(@as(u8, 126), raw.s[2 * i + 1]);
        try testing.expect(std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38));
    }
    ids[100] = 7;
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &ids));
}

test "dsv41 dec engram: upload ubench" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !@import("decode/decode.zig").ubenchOn()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var table = Table.mxfp8Records(-1, 1024, 256, 0);
    defer table.dropUploads();
    var w: [5 * 24 * 256]u8 align(4) = @splat(0x39);
    var sc: [5 * 24 * 8]u8 align(4) = @splat(127);
    const raw: Table.Raw = .{ .w = &w, .s = &sc, .b = &.{} };
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]bool{ false, true }) |reuse| {
        var times: [101]i64 = undefined;
        for (0..times.len + 8) |i| {
            const t = std.Io.Timestamp.now(io, .awake).toNanoseconds();
            const got = if (reuse) try table.decodeRows(raw, 120, 5, s) else try table.dequant(raw, 120, s);
            defer _ = mlx.mlx_array_free(got);
            if (i >= 8) times[i - 8] = @intCast(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t);
            try mlx.check(mlx.mlx_array_eval(got));
        }
        std.mem.sort(i64, &times, {}, std.sort.asc(i64));
        std.debug.print("Engram upload CPU reuse={} p50={d} ns p95={d} ns\n", .{ reuse, times[50], times[95] });
    }
}

test "dsv41 dec engram: repeated verifies reuse the uploads and see the new codes and scales" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var table = Table.mxfp8Records(-1, 1024, 256, 0);
    defer table.dropUploads();
    var w: [6 * 24 * 256]u8 align(4) = undefined;
    var sc: [6 * 24 * 8]u8 align(4) = undefined;
    var first: ?*anyopaque = null;
    for ([_]usize{ 5, 1, 6, 5 }, 0..) |width, i| {
        const n = width * 24;
        @memset(&w, @intCast(0x38 + i));
        @memset(&sc, @intCast(126 + i));
        const raw: Table.Raw = .{ .w = w[0 .. n * 256], .s = sc[0 .. n * 8], .b = &.{} };
        const want = try table.dequant(raw, n, s);
        defer _ = mlx.mlx_array_free(want);
        const got = try table.decodeRows(raw, n, width, s);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));
        try mlx.check(mlx.mlx_array_eval(want));
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0 .. n * 256], mlx.mlx_array_data_float32(got).?[0 .. n * 256]);
        const slot = table.uploads[width - 1];
        try testing.expect(slot.w.ctx != null and slot.s.ctx != null);
        if (i == 0) first = slot.w.ctx;
        if (i == 3) try testing.expectEqual(first, slot.w.ctx);
    }
}

test "dsv41 engram: a prefetch hands each span's rows as a gather of the same ids would" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // 5 tokens, 2 layers, 2 columns: ids [(token * 2 + layer) * 2 + column]; spans of 2 leave a ragged last one.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    // The second grid starts at token 5 and reads ids[0..8] again: a lookahead behind the first.
    var pf = try Prefetch.start(testing.allocator, &tables, &.{ .{ .at = 0, .len = 5, .ids = &ids }, .{ .at = 5, .len = 2, .ids = ids[0..8] } }, 2, 2);
    defer pf.finish();
    try testing.expect(pf.covers(5, 2) and pf.covers(0, 3) and !pf.covers(0, 6) and !pf.covers(4, 1));
    for (0..2) |layer| for (0..3) |k| {
        const lo = k * 2;
        const hi = @min(5, lo + 2);
        var mine: [4]u32 = undefined;
        for (lo..hi) |tok| @memcpy(mine[(tok - lo) * 2 ..][0..2], ids[(tok * 2 + layer) * 2 ..][0..2]);
        const want = try t.gather(testing.allocator, mine[0 .. (hi - lo) * 2], s);
        defer _ = mlx.mlx_array_free(want);
        const raw = try pf.take(0, layer, k);
        defer raw.deinit(testing.allocator);
        const got = try t.dequant(raw, (hi - lo) * 2, s);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const n = (hi - lo) * 2 * 64;
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(got).?[0..n]);
    };
    // With both layers resident, decode needs no reader thread.
    if (builtin.os.tag.isDarwin()) {
        const hit = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 0, .len = 2, .ids = ids[0..8] }}, 2, 2);
        defer hit.finish();
        try testing.expect(hit.thread == null);
        const cached = try hit.take(0, 1, 0);
        defer cached.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 4 * t.wlen), cached.w.len);
    }
    // The lookahead grid is the same rows as a gather of its ids; the grid that was not asked for is freed unread.
    const ahead = try pf.take(5, 1, 0);
    defer ahead.deinit(testing.allocator);
    var mine: [4]u32 = undefined;
    for (0..2) |tok| @memcpy(mine[tok * 2 ..][0..2], ids[(tok * 2 + 1) * 2 ..][0..2]);
    const want = try t.gather(testing.allocator, &mine, s);
    defer _ = mlx.mlx_array_free(want);
    const got = try t.dequant(ahead, 4, s);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0 .. 4 * 64], mlx.mlx_array_data_float32(got).?[0 .. 4 * 64]);
}

test "dsv41 engram: codes read past the page cache are the rows read through it" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer plain.close();
    const ids = [_]u32{ 3, 0, 2, 2, 1 };
    const through = try plain.read(testing.allocator, &ids);
    defer through.deinit(testing.allocator);
    // A table of its own: the rows the first one read sit in the LRU under that one's descriptor.
    var t = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer t.close();
    // Without its own descriptor the table stays on the cache whatever it is told.
    t.pastCache(true);
    try testing.expectEqual(t.fd, t.wfd());
    t.openCodes();
    try testing.expect(t.cfd >= 0 and t.cfd != t.fd);
    try testing.expectEqual(t.fd, t.wfd());
    t.pastCache(true);
    try testing.expectEqual(t.cfd, t.wfd());
    const past = try t.read(testing.allocator, &ids);
    defer past.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, through.w, past.w);
    try testing.expectEqualSlices(u8, through.s, past.s);
    t.pastCache(false);
    try testing.expectEqual(t.fd, t.wfd());
    try testing.expect(cacheTight(24 << 30, 256 << 30) and !cacheTight(130 << 30, 256 << 30));
}

test "dsv41 engram: a prompt grid read whole past the cache (a streamed bank's table) hands each span the span read's rows" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer plain.close();
    var direct = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer direct.close();
    direct.readDirect();
    try testing.expect(!plain.direct and direct.direct);
    // One layer, two columns, a grid of `grid_rows` tokens in spans of 256.
    const ids = try testing.allocator.alloc(u32, grid_rows * 2);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % 4);
    var pfs: [2]*Prefetch = undefined;
    for (&pfs, [_]*const Table{ &plain, &direct }) |*pf, t| pf.* = try Prefetch.start(testing.allocator, &.{t}, &.{.{ .at = 0, .len = grid_rows, .ids = ids }}, 2, 256);
    defer for (pfs) |pf| pf.finish();
    for (0..grid_rows / 256) |k| {
        const a = try pfs[0].take(0, 0, k);
        defer a.deinit(testing.allocator);
        const b = try pfs[1].take(0, 0, k);
        defer b.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, a.w, b.w);
        try testing.expectEqualSlices(u8, a.s, b.s);
    }
}

test "dsv41 engram: a resident table read past the cache reads a prompt grid whole, and hands each span the span read's rows" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer plain.close();
    var past = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer past.close();
    past.openCodes();
    try testing.expect(Prefetch.readsWhole(grid_rows, &past));
    past.pastCache(true);
    try testing.expect(Prefetch.readsWhole(grid_rows, &past) and !Prefetch.readsWhole(grid_rows - 1, &past));
    try testing.expect(!Prefetch.readsWhole(grid_rows, &plain));
    const ids = try testing.allocator.alloc(u32, grid_rows * 2);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 5 + 1) % 4);
    var pfs: [2]*Prefetch = undefined;
    for (&pfs, [_]*const Table{ &plain, &past }) |*pf, t| pf.* = try Prefetch.start(testing.allocator, &.{t}, &.{.{ .at = 0, .len = grid_rows, .ids = ids }}, 2, 256);
    defer for (pfs) |pf| pf.finish();
    for (0..grid_rows / 256) |k| {
        const a = try pfs[0].take(0, 0, k);
        defer a.deinit(testing.allocator);
        const b = try pfs[1].take(0, 0, k);
        defer b.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, a.w, b.w);
        try testing.expectEqualSlices(u8, a.s, b.s);
    }
}

test "dsv41 engram: sorted prompt reads only fetch missing rows" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(std.Io.Threaded.global_single_threaded.io(), td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(a, buf[0..try td.dir.realPath(std.Io.Threaded.global_single_threaded.io(), &buf)], 0, 1, 4, 64);
    defer t.close();
    t.openCodes();
    // A held row has no readable backing bytes. The other two still come from disk.
    edec.keep(t.fd, 64, 2, 0, &.{4}, &@as([64]u8, @splat(42)), &.{ 7, 8 }, &.{});
    t.rows = 5;
    const got = try t.readCachedSorted(a, &.{ 0, 2, 4 }, GRID_THREADS);
    defer got.deinit(a);
    try testing.expectEqualSlices(u8, &.{ 127, 126, 129, 126, 7, 8 }, got.s);
    try testing.expect(std.mem.allEqual(u8, got.w[128..], 42));
    try testing.expectError(error.EngramRead, t.readCachedSorted(a, &.{5}, GRID_THREADS));
}

test "dsv41 engram: the lead is unnecessary when the first table holds the prompt's n-grams" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const t = Table{ .fd = -1, .cfd = 1, .rows = cfg.dsv41_engram_rows[0], .head_dim = 256, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = 256, .wlen = 256, .s_off = 0, .s_stride = 8, .slen = 8 };
    defer edec.forget(t.fd);
    const map = [_]u32{ 11, 22 };
    const ids: [4096]u32 = @splat(0);
    try testing.expect(!t.promptWarm(&h, &map, &ids));
    var rows: [48]u32 = undefined;
    h.rows(&.{ 11, 11, 11 }, &.{11}, &rows);
    edec.keep(t.fd, 256, 8, 0, rows[0..24], &@as([24 * 256]u8, @splat(0)), &@as([24 * 8]u8, @splat(0)), &.{});
    try testing.expect(t.promptWarm(&h, &map, &ids));
    var changed = ids;
    @memset(changed[2048..], 1);
    try testing.expect(!t.promptWarm(&h, &map, &changed));
}

test "dsv41 engram: a pack with no token map (oMLX's) gets V4.1's own tokenizer's" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const map = try loadTokenMap(testing.allocator, dir, 129280, 99092);
    defer testing.allocator.free(map);
    // the, The, " the", " The", THE, " THE" normalize alike (engram.py's ids for the release tokenizer).
    for ([_]u32{ 1805, 671, 270, 455, 20852, 6367 }) |id| try testing.expectEqual(@as(u32, 237), map[id]);
    try testing.expectEqual(@as(u32, 2), map[2]);
    try testing.expectEqual(@as(u32, 99091), map[129279]);
    // Another tokenizer's sizes: the pack must ship its own.
    try testing.expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 129280, 99000));
    try testing.expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 151936, 99092));
}

test "dsv41 engram: an affine table bills the shard bytes it occupies, a repack table none" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeAffineFixture(io, td.dir, "");
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 288), t.shardBytes());

    try td.dir.createDirPath(io, "engram");
    try td.dir.writeFile(io, .{ .sub_path = "engram/engram-manifest.json", .data = "{\"layers\":[{\"layer_id\":1,\"file\":\"engram-L1.bin\",\"rows\":4,\"record_bytes\":66," ++
        "\"quant\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\",\"head_dim\":64}}]}" });
    try td.dir.writeFile(io, .{ .sub_path = "engram/engram-L1.bin", .data = &@as([4 * 66]u8, @splat(0)) });
    var r = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer r.close();
    try testing.expectEqual(@as(u64, 0), r.shardBytes());
}

test "dsv41 engram: 11-bit LSD radix sort matches std.mem.sort across edge cases and high bits" {
    const gpa = testing.allocator;
    var empty: [0]u32 = .{};
    radixSortAsc(u32, 0, gpa, &empty);

    var one = [_]u32{42};
    radixSortAsc(u32, 0, gpa, &one);
    try testing.expectEqual(@as(u32, 42), one[0]);

    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    const rng = prng.random();
    const got = try gpa.alloc(u32, 4096);
    defer gpa.free(got);
    const want = try gpa.alloc(u32, 4096);
    defer gpa.free(want);
    for ([_]u32{ 0x7ff, 4095, 0x3f_ffff, 0xffff_ffff }) |mask| {
        for (got, 0..) |*v, i| v.* = if (i % 7 == 0) mask else if (i % 5 == 0) 17 else rng.int(u32) & mask;
        @memcpy(want, got);
        radixSortAsc(u32, 0, gpa, got);
        std.mem.sort(u32, want, {}, std.sort.asc(u32));
        try testing.expectEqualSlices(u32, want, got);
    }

    // Cover both sides of the radix cutover (`RADIX_MIN_LEN - 1` fallback and `RADIX_MIN_LEN` radix).
    for ([_]usize{ RADIX_MIN_LEN - 1, RADIX_MIN_LEN, 1024 }) |n| {
        const got64 = try gpa.alloc(u64, n);
        defer gpa.free(got64);
        const want64 = try gpa.alloc(u64, n);
        defer gpa.free(want64);
        for (got64, 0..) |*v, i| v.* = (@as(u64, rng.int(u32) & 0x8000_00ff) << 32) | i;
        @memcpy(want64, got64);
        radixSortAsc(u64, 32, gpa, got64);
        std.mem.sort(u64, want64, {}, std.sort.asc(u64));
        try testing.expectEqualSlices(u64, want64, got64);
    }
}

test "dsv41 engram grid reader hands over the span reader's bytes on both tables, including a cached short read" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 521;
    const wlen = 32;
    const stride = wlen + 1;
    var disk: [rows * stride]u8 = undefined;
    for (&disk, 0..) |*b, i| b.* = @truncate(i * 19 + i / 13);
    try td.dir.writeFile(io, .{ .sub_path = "split", .data = &disk });
    try td.dir.writeFile(io, .{ .sub_path = "records", .data = &disk });
    const split = try td.dir.openFile(io, "split", .{});
    defer split.close(io);
    const records = try td.dir.openFile(io, "records", .{ .mode = .read_write });
    defer records.close(io);
    const mb = edec.ps().lru_mb;
    edec.ps().lru_mb = 1;
    defer edec.ps().lru_mb = mb;
    defer edec.forget(records.handle);
    var tables = [_]Table{
        .{ .fd = split.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = rows * wlen, .s_stride = 1, .slen = 1 },
        .{ .fd = records.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = stride, .wlen = wlen, .s_off = wlen, .s_stride = stride, .slen = 1 },
    };
    tables[1].readDirect();
    defer edir.unregister(records.handle);
    const ts = [_]*const Table{ &tables[0], &tables[1] };
    const width = rows;
    const len = 2 * width + 5;
    var ids: [len * ts.len]u32 = undefined;
    for (0..len) |i| {
        ids[i * 2] = @intCast((3 * i + 1) % rows);
        ids[i * 2 + 1] = @intCast((rows - 1 + 7 * i) % rows);
    }
    ids[width * 2] = rows;
    const specs = [_]Prefetch.Spec{.{ .at = 17, .len = len, .ids = &ids, .first = true, .prompt_rank = 1 }};
    const trace = env.override(.MLX_SERVE_DIAG, "dsv41-engram-trace");
    defer trace.restore();
    const old = blk: {
        const off = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "0");
        defer off.restore();
        break :blk try Prefetch.start(a, &ts, &specs, 1, width);
    };
    defer old.finish();
    old.thread.?.join();
    old.thread = null;

    // Only the LRU can supply the last record after truncation. All other misses still come from disk.
    edec.forget(records.handle);
    const last = disk[(rows - 1) * stride ..];
    edec.keep(records.handle, wlen, 1, 0, &.{rows - 1}, last[0..wlen], last[wlen..], &.{});
    try records.setLength(io, disk.len - 1);
    const on = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer on.restore();
    const pf = try Prefetch.start(a, &ts, &specs, 1, width);
    defer pf.finish();
    for (0..ts.len) |layer| for (0..3) |k| {
        if (layer == 0 and k == 1) {
            try testing.expectError(error.EngramRead, old.take(17, layer, k));
            try testing.expectError(error.EngramRead, pf.take(17, layer, k));
            continue;
        }
        const want = try old.take(17, layer, k);
        defer want.deinit(a);
        const got = try pf.take(17, layer, k);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
        try testing.expectEqualSlices(u8, want.b, got.b);
    };
    for ([_]*Prefetch{ old, pf }) |reader| {
        const stats = &reader.grids[0].stats;
        try testing.expectEqual(@as(usize, 2), stats[0].taken);
        try testing.expectEqual(@as(usize, 3), stats[1].taken);
        try testing.expectEqual(reader.waited_ms, stats[0].wait_ms + stats[1].wait_ms);
    }
    try testing.expectEqual(@as(usize, rows + 1), pf.grids[0].stats[0].distinct);
    try testing.expectEqual(@as(usize, rows), pf.grids[0].stats[1].distinct);
    try testing.expectEqual(@as(usize, 0), pf.grids[0].stats[0].hits);
    try testing.expectEqual(@as(usize, 1), pf.grids[0].stats[1].hits);
    try testing.expectEqual(@as(u64, 1), edec.size().rows);
}

test "dsv41 engram grid reader preserves affine biases and packed IQ4_NL rows" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var data: [4 * 20]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @intCast(i);
    try td.dir.writeFile(io, .{ .sub_path = "table", .data = &data });
    const on = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer on.restore();
    const mb = edec.ps().lru_mb;
    edec.ps().lru_mb = 1;
    defer edec.ps().lru_mb = mb;
    for ([_]QuantMode{ .affine, .gguf }) |mode| {
        const file = try td.dir.openFile(io, "table", .{});
        const wlen: usize = if (mode == .affine) 16 else 18;
        const slen: usize = if (mode == .affine) 2 else 0;
        var t: Table = .{
            .fd = file.handle, .rows = 4, .head_dim = 32, .mode = mode, .bits = 4, .group_size = 32,
            .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = 4 * wlen, .s_stride = slen, .slen = slen, .b_off = 4 * (wlen + slen),
        };
        defer t.close();
        t.readDirect();
        const ids = [_]u32{ 2, 0, 0, 1, 2, 3, 2, 3, 0, 1 };
        const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = 5, .ids = &ids, .prompt_rank = 0 }}, 2, 2);
        defer pf.finish();
        for (0..3) |k| {
            const got = try pf.take(0, 0, k);
            defer got.deinit(a);
            const mine = ids[k * 4 .. @min(ids.len, (k + 1) * 4)];
            try testing.expectEqual(mine.len * slen, got.s.len);
            try testing.expectEqual(mine.len * slen, got.b.len);
            for (mine, 0..) |id, j| {
                try testing.expectEqualSlices(u8, data[id * wlen ..][0..wlen], got.w[j * wlen ..][0..wlen]);
                try testing.expectEqualSlices(u8, data[t.s_off + id * slen ..][0..slen], got.s[j * slen ..][0..slen]);
                try testing.expectEqualSlices(u8, data[t.b_off + id * slen ..][0..slen], got.b[j * slen ..][0..slen]);
            }
        }
    }
}

test "dsv41 engram resident scales give both prompt tables the file reader's bytes after removing the file scales" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 71;
    const wlen = 64;
    const slen = 2;
    var tables: [2]Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, [_][]const u8{ "first", "second" }, 0..) |*t, name, layer| {
        var data: [1 + rows * (wlen + slen)]u8 = undefined;
        for (&data, 0..) |*b, i| b.* = @truncate(i * 19 + layer * 43);
        try td.dir.writeFile(io, .{ .sub_path = name, .data = &data });
        const f = try td.dir.openFile(io, name, .{ .mode = .read_write });
        t.* = .{
            .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32,
            .w_off = 1, .w_stride = wlen, .wlen = wlen, .s_off = 1 + rows * wlen, .s_stride = slen, .slen = slen,
        };
        opened += 1;
    }
    const width = 64;
    const len = 2 * width + 3;
    var ids: [len * 2]u32 = undefined;
    for (0..len) |i| {
        ids[2 * i] = @intCast((3 * i + 6) % rows);
        ids[2 * i + 1] = @intCast((5 * i + 2) % rows);
    }
    ids[2 * width] = rows;
    const ts = [_]*const Table{ &tables[0], &tables[1] };
    const specs = [_]Prefetch.Spec{.{ .at = 0, .len = len, .ids = &ids, .prompt_rank = 0 }};
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const old = try Prefetch.start(a, &ts, &specs, 1, width);
    defer old.finish();
    old.thread.?.join();
    old.thread = null;

    for (&tables) |*t| {
        try t.keepScales();
        const f: std.Io.File = .{ .handle = t.fd, .flags = .{ .nonblocking = false } };
        try f.setLength(io, t.s_off);
        try t.keepScales();
    }
    const pf = try Prefetch.start(a, &ts, &specs, 1, width);
    defer pf.finish();
    for (0..ts.len) |layer| for (0..3) |k| {
        if (layer == 0 and k == 1) {
            try testing.expectError(error.EngramRead, old.take(0, layer, k));
            try testing.expectError(error.EngramRead, pf.take(0, layer, k));
            continue;
        }
        const want = try old.take(0, layer, k);
        defer want.deinit(a);
        const got = try pf.take(0, layer, k);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    };
}

test "dsv41 engram resident scales install only a complete split tensor" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(testing.io, .{ .sub_path = "short", .data = "01234" });
    const f = try td.dir.openFile(testing.io, "short", .{});
    var t = Table.mxfp8Records(f.handle, 4, 64, 0);
    defer t.close();
    try testing.expectEqual(0, t.scaleBytes());
    t.s_stride = t.slen;
    t.s_off = 1;
    t.w_stride = t.wlen;
    try testing.expectEqual(8, t.scaleBytes());
    try testing.expectError(error.EngramRead, t.keepScales());
    try testing.expectEqual(0, t.scales.len);
    for ([_]QuantMode{ .affine, .gguf }) |mode| {
        t.mode = mode;
        try testing.expectEqual(0, t.scaleBytes());
    }

    const GiB: u64 = 1 << 30;
    try testing.expect(scaleCopyFits(6 * GiB, 38 * GiB, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 38 * GiB - 1, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 0, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 38 * GiB, 0));
}

test "dsv41 engram resident scales dequantize to the same Metal words as a gather" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(testing.io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(a, buf[0..try td.dir.realPath(testing.io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const ids = [_]u32{ 3, 1, 0, 3, 2 };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const want = try t.gather(a, &ids, s);
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_array_eval(want));
    edec.forget(t.fd);
    try t.keepScales();
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = ids.len, .ids = &ids, .prompt_rank = 0 }}, 1, ids.len);
    defer pf.finish();
    const raw = try pf.take(0, 0, 0);
    defer raw.deinit(a);
    const got = try t.dequant(raw, ids.len, s);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(got));
    const n = ids.len * t.head_dim;
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(want).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(got).?[0..n]));
}

test "dsv41 engram pack bench reads the same 8192 prompt tokens twice" {
    const dir = env.span(.DSV41_BENCH_ENGRAM) orelse return error.SkipZigTest;
    const mode = env.span(.MLX_SERVE_DSV41_ENGRAM_RESIDENT_SCALES) orelse return error.SelectResidentScalesArm;
    const resident = std.mem.eql(u8, mode, "1");
    if (!resident and !std.mem.eql(u8, mode, "0")) return error.SelectResidentScalesArm;
    const a = testing.allocator;
    const cfg = releaseConfig();
    const hash = try Hash.init(&cfg, 2);
    var tables: [2]Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, 0..) |*t, k| {
        t.* = try Table.open(a, dir, k, cfg.dsv41_engram_layers[k], cfg.dsv41_engram_rows[k], 256);
        opened += 1;
        if (t.scaleBytes() == 0) return error.ExpectedSplitMxfp8Table;
        t.openCodes();
    }
    const start = crt.monotonicMs();
    if (resident) for (&tables) |*t| try t.keepScales();
    std.debug.print("resident_scale_bytes={d} scale_load_ms={d}\n", .{ tables[0].scales.len + tables[1].scales.len, crt.monotonicMs() - start });
    const len = 8192;
    const span = 256;
    var prng = std.Random.DefaultPrng.init(41);
    var tokens: [len]u32 = undefined;
    for (&tokens) |*t| t.* = prng.random().uintLessThan(u32, cfg.dsv41_engram_compressed_vocab);
    const ids = try a.alloc(u32, len * tables.len * hash.cols());
    defer a.free(ids);
    hash.rows(&.{}, &tokens, ids);
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    for ([_][]const u8{ "first", "repeat" }) |pass| {
        const t0 = crt.monotonicMs();
        const pf = try Prefetch.start(a, &.{ &tables[0], &tables[1] }, &.{.{ .at = 0, .len = len, .ids = ids, .prompt_rank = 0 }}, hash.cols(), span);
        defer pf.finish();
        for (0..tables.len) |layer| for (0..len / span) |k| (try pf.take(0, layer, k)).deinit(a);
        std.debug.print("pass={s} grid_ms={d}\n", .{ pass, crt.monotonicMs() - t0 });
    }
}

test "dsv41 EG2 first grid returns identical span bytes for every reader" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 911;
    var bytes: [17 + rows * 66]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i * 19 + i / 13);
    try td.dir.writeFile(testing.io, .{ .sub_path = "table", .data = &bytes });
    const f = try td.dir.openFile(testing.io, "table", .{});
    var split = Table{ .fd = f.handle, .rows = rows, .head_dim = 64, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 17, .w_stride = 64, .wlen = 64, .s_off = 17 + rows * 64, .s_stride = 2, .slen = 2 };
    defer split.close();
    try split.keepScales();
    const f2 = try td.dir.openFile(testing.io, "table", .{});
    var records = Table.mxfp8Records(f2.handle, rows, 64, 17);
    defer records.close();
    const f3 = try td.dir.openFile(testing.io, "table", .{});
    var affine = Table{ .fd = f3.handle, .rows = rows, .head_dim = 64, .mode = .affine, .bits = 4, .group_size = 32, .w_off = 17, .w_stride = 32, .wlen = 32, .s_off = 17 + rows * 32, .s_stride = 4, .slen = 4, .b_off = 17 + rows * 36 };
    defer affine.close();
    const f4 = try td.dir.openFile(testing.io, "table", .{});
    var iq = Table{ .fd = f4.handle, .rows = rows, .head_dim = 64, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = 17, .w_stride = 36, .wlen = 36, .s_off = 0, .s_stride = 0, .slen = 0 };
    defer iq.close();
    const layers = [_]*const Table{ &split, &records, &affine, &iq };
    // Some guest filesystems expose no page residency, even for freshly written files.
    if (!builtin.os.tag.isDarwin() and (split.cached(&.{0}) orelse 0) == 0) return error.SkipZigTest;
    const tokens = 1031;
    const span = 128;
    var ids: [tokens * layers.len]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 43 + i / 7) % rows);
    ids[129 * layers.len] = rows;
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    for ([_][:0]const u8{ "layer/1", "mmap/8", "willneed/8", "pages/8" }) |arm| {
        const setting = env.override(.MLX_SERVE_DSV41_EG_READ, arm);
        defer setting.restore();
        const pf = try Prefetch.start(a, &layers, &.{
            .{ .at = 0, .len = tokens, .ids = &ids, .prompt_rank = 1, .first = true },
            .{ .at = tokens, .len = 1, .ids = ids[0..layers.len], .prompt_rank = 1 },
        }, 1, span);
        defer pf.finish();
        for (layers, 0..) |t, l| {
            for (0..(tokens + span - 1) / span) |k| {
                if (l == 0 and k == 1) {
                    try testing.expectError(error.EngramRead, pf.take(0, l, k));
                    continue;
                }
                const raw = try pf.take(0, l, k);
                defer raw.deinit(a);
                const start = k * span;
                for (start..@min(tokens, start + span), 0..) |token, j| {
                    const id = ids[layers.len * token + l];
                    try testing.expectEqualSlices(u8, bytes[t.w_off + id * t.w_stride ..][0..t.wlen], raw.w[j * t.wlen ..][0..t.wlen]);
                    try testing.expectEqualSlices(u8, bytes[t.s_off + id * t.s_stride ..][0..t.slen], raw.s[j * t.slen ..][0..t.slen]);
                    if (t.mode == .affine) try testing.expectEqualSlices(u8, bytes[t.b_off + id * t.s_stride ..][0..t.slen], raw.b[j * t.slen ..][0..t.slen]);
                }
            }
            try testing.expectEqual(eg_read.Options.parse(arm).method, pf.grids[0].stats[l].method);
        }
        for (0..layers.len) |l| {
            (try pf.take(tokens, l, 0)).deinit(a);
            try testing.expectEqual(eg_read.Method.off, pf.grids[1].stats[l].method);
        }
    }
}

test "dsv41 EG3 releases the first warm spans with exact rows and leaves later tables on their reader" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var bytes: [128][33]u8 = undefined;
    for (&bytes, 0..) |*row, i| @memset(row, @intCast(i));
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = std.mem.asBytes(&bytes) });
    const f = try td.dir.openFile(testing.io, "rows", .{});
    var t = Table.mxfp8Records(f.handle, bytes.len, 32, 0);
    defer t.close();
    if (!builtin.os.tag.isDarwin() and (t.cached(&.{0}) orelse 0) == 0) return error.SkipZigTest;
    for ([_]ReadOrder{ .half, .@"half-map", .@"half-map" }, 0..) |variant, i| {
        if (i == 2) t.mapFirstCodes();
        const order = env.override(.MLX_SERVE_DSV41_EG_ORDER, @tagName(variant));
        defer order.restore();
        const reader = env.override(.MLX_SERVE_DSV41_EG_READ, "off");
        defer reader.restore();
        const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
        defer grid.restore();
        const span = 8;
        var ids: [39 * 2]u32 = undefined;
        for (&ids, 0..) |*id, pos| id.* = @intCast(pos % 23);
        ids[11 * 2] = bytes.len;
        const pf = try Prefetch.start(a, &.{ &t, &t }, &.{
            .{ .at = 0, .len = 39, .ids = &ids, .prompt_rank = 1 },
            .{ .at = 39, .len = 16, .ids = ids[0..32], .prompt_rank = 1 },
        }, 1, span);
        defer pf.finish();
        for (0..2) |layer| for (0..5) |k| {
            if (layer == 0 and k == 1) {
                try testing.expectError(error.EngramRead, pf.take(0, layer, k));
                continue;
            }
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(a);
            for (k * span..@min((k + 1) * span, 39), 0..) |tok, j| {
                const row = bytes[ids[2 * tok + layer]];
                try testing.expectEqualSlices(u8, row[0..32], raw.w[j * 32 ..][0..32]);
                try testing.expectEqual(row[32], raw.s[j]);
            }
        };
        pf.thread.?.join();
        pf.thread = null;
        const st = pf.grids[0].stats[0];
        try testing.expectEqual(@as(eg_read.Method, if (i == 2) .mmap else .layer), st.method);
        try testing.expectEqual(if (i == 1) .half else variant, st.order);
        try testing.expectEqual(8, st.lead_distinct);
        try testing.expectEqual(24, st.distinct);
        try testing.expectEqual(eg_read.Method.off, pf.grids[0].stats[1].method);
        try testing.expectEqual(eg_read.Method.off, pf.grids[1].stats[0].method);
    }
}

test "dsv41 EG warm: a first grid read through the descriptor leaves its first-table rows touched through the kept mapping" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var bytes: [128][33]u8 = undefined;
    for (&bytes, 0..) |*row, i| @memset(row, @intCast(i));
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = std.mem.asBytes(&bytes) });
    const f = try td.dir.openFile(testing.io, "rows", .{});
    var t = Table.mxfp8Records(f.handle, bytes.len, 32, 0);
    defer t.close();
    // The mapped reader takes the first table only where the kernel reports its pages cached.
    const mapped_reader = builtin.os.tag.isDarwin() or (t.cached(&.{0}) orelse 0) != 0;
    t.mapFirstCodes();
    try testing.expect(t.first_mapping != null);
    const reader = env.override(.MLX_SERVE_DSV41_EG_READ, "off");
    defer reader.restore();
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const span = 8;
    var ids: [39 * 2]u32 = undefined;
    for (&ids, 0..) |*id, pos| id.* = @intCast(pos % 23);
    ids[11 * 2] = bytes.len;
    // The switch, the read order, the reader it gives the first table, and the rows touched through the mapping: the
    // first grid's 38 valid ones behind a descriptor read, none behind a read through the mapping or with the switch off.
    const Case = struct { warm: ?[*:0]const u8, order: [*:0]const u8, method: eg_read.Method, warmed: usize };
    for ([_]Case{
        .{ .warm = null, .order = "off", .method = .off, .warmed = 0 },
        .{ .warm = "1", .order = "off", .method = .off, .warmed = 38 },
        .{ .warm = "1", .order = "half-map", .method = .mmap, .warmed = 0 },
    }) |c| {
        if (c.method == .mmap and !mapped_reader) continue;
        const warm = env.override(.MLX_SERVE_DSV41_EG_WARM, c.warm);
        defer warm.restore();
        const order = env.override(.MLX_SERVE_DSV41_EG_ORDER, c.order);
        defer order.restore();
        const pf = try Prefetch.start(a, &.{ &t, &t }, &.{
            .{ .at = 0, .len = 39, .ids = &ids, .prompt_rank = 1 },
            .{ .at = 39, .len = 16, .ids = ids[0..32], .prompt_rank = 1 },
        }, 1, span);
        defer pf.finish();
        // The rows handed over are the file's with the switch on or off.
        for (0..2) |layer| for (0..5) |k| {
            if (layer == 0 and k == 1) {
                try testing.expectError(error.EngramRead, pf.take(0, layer, k));
                continue;
            }
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(a);
            for (k * span..@min((k + 1) * span, 39), 0..) |tok, j| {
                const row = bytes[ids[2 * tok + layer]];
                try testing.expectEqualSlices(u8, row[0..32], raw.w[j * 32 ..][0..32]);
                try testing.expectEqual(row[32], raw.s[j]);
            }
        };
        pf.thread.?.join();
        pf.thread = null;
        try testing.expectEqual(c.method, pf.grids[0].stats[0].method);
        try testing.expectEqual(c.warmed, pf.grids[0].stats[0].warmed);
        // Only the first grid's first table: a later chunk never reads through the mapping.
        try testing.expectEqual(@as(usize, 0), pf.grids[0].stats[1].warmed);
        try testing.expectEqual(@as(usize, 0), pf.grids[1].stats[0].warmed);
    }
}

test "dsv41 EG2 a cold first table keeps the admission reader" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const f = try td.dir.createFile(testing.io, "cold", .{ .read = true });
    const rows = 1 << 18;
    try f.setLength(testing.io, rows * 32);
    var t: Table = .{ .fd = f.handle, .rows = rows, .head_dim = 32, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = 0, .w_stride = 32, .wlen = 32, .s_off = 0, .s_stride = 0, .slen = 0 };
    defer t.close();
    const order = env.override(.MLX_SERVE_DSV41_EG_ORDER, "half-map");
    defer order.restore();
    t.mapFirstCodes();
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * (rows / ids.len));
    const grid = env.override(.MLX_SERVE_DSV41_ENGRAM_GRID, "1");
    defer grid.restore();
    const arm = env.override(.MLX_SERVE_DSV41_EG_READ, "mmap/8");
    defer arm.restore();
    const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = ids.len, .ids = &ids, .first = true, .prompt_rank = 0 }}, 1, 16);
    defer pf.finish();
    const zero: [16 * 32]u8 = @splat(0);
    for (0..4) |k| {
        const raw = try pf.take(0, 0, k);
        defer raw.deinit(a);
        try testing.expectEqualSlices(u8, &zero, raw.w);
    }
    try testing.expectEqual(eg_read.Method.off, pf.grids[0].stats[0].method);
    try testing.expectEqual(ReadOrder.off, pf.grids[0].stats[0].order);
}

test "dsv41 EG2 real prompt reader bench" {
    try @import("prompt/engram_read_bench.zig").run(false);
}

test "dsv41 EG3 real prompt first half reader bench" {
    try @import("prompt/engram_read_bench.zig").run(true);
}
