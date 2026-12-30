//! A standard MLX pack's routed experts streamed as downloaded (mlx-lm / mlx-community layout): every tensor named
//! `<prefix>.{switch_mlp,experts}.{gate,up,down}_proj.{weight,scales,biases}` (experts stacked on axis 0) or
//! `<prefix>.experts.<e>.{gate,up,down}_proj.*` (one tensor per expert) is located in its shard through the
//! safetensors headers and read part by part into the expert stream's slot rows (`scatter`: an expert's parts live in
//! separate tensors, possibly separate shards). Affine experts have nine parts; MXFP4 ones (DeepSeek V4's release: U8
//! E8M0 scales, no biases) six, the format read off the pack. The MTP head's experts are not routed layers here. The
//! stream, its residency policy and the read pool are `expert.zig`'s; the MoE math stays the trunk's.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const expert = @import("expert.zig");
const io = expert.io;

pub const Dtype = enum { U32, BF16, U8 };
pub const Segment = struct { dtype: Dtype, rank: u8 = 2, shape: [2]u64, offset: u64, length: u64 };

fn dtypeOf(d: Dtype) mlx.mlx_dtype {
    return switch (d) {
        .U32 => .uint32,
        .BF16 => .bfloat16,
        .U8 => .uint8,
    };
}

/// One projection's slot arrays; an MXFP4 bank has no biases (`ctx` null).
pub const Proj = struct { w: mlx.mlx_array, scales: mlx.mlx_array, biases: mlx.mlx_array };
pub const Arrays = struct { gate: Proj, up: Proj, down: Proj };

pub const Affine = Format(false);
pub const Mxfp4 = Format(true);
/// Distinct experts one fetch makes resident, either format.
pub const max_route_ids = Affine.S.max_route_ids;

/// One expert format's stream module: affine (each projection's weight, scales and biases) or MXFP4 (its weight and
/// E8M0 scales).
fn Format(comptime mx: bool) type {
    return struct {
        const F = @This();
        /// A projection's parts.
        const per = if (mx) 2 else 3;
        pub const n_components = 3 * per;
        pub const gu_components = 2 * per;
        pub const Records = io.Records(n_components, gu_components);
        pub const scatter = true;
        /// mlx-lm's mixed recipes give a pack at most two expert geometries (a layer at the higher width).
        pub const per_geometry_transients = true;
        /// Used by the scatter lookahead selector when rows < n_experts.
        pub const routed_top_k = 8;
        pub const mlxDtype = dtypeOf;
        pub const BankArrays = Arrays;

        pub const Component = if (mx)
            enum(u8) { gate_weight, gate_scales, up_weight, up_scales, down_weight, down_scales }
        else
            enum(u8) { gate_weight, gate_scales, gate_biases, up_weight, up_scales, up_biases, down_weight, down_scales, down_biases };

        /// One routed layer: its slot rows' segments (an expert's parts back to back in a virtual record) and, per
        /// expert, where each part lies in the pack.
        pub const Layer = struct {
            segments: [n_components]Segment,
            logical_bytes: u64,
            parts: [][n_components]Records.Part,
            prefix: []const u8,
            /// True for affine scale/bias components stored as F16 on disk; converted in-place to BF16 on read miss.
            disk_f16: [n_components]bool = @splat(false),
            any_disk_f16: bool = false,
        };

        pub fn bankArraysOf(a: [n_components]mlx.mlx_array) Arrays {
            return .{ .gate = projOf(a, 0), .up = projOf(a, per), .down = projOf(a, 2 * per) };
        }

        fn projOf(a: [n_components]mlx.mlx_array, at: usize) Proj {
            return .{ .w = a[at], .scales = a[at + 1], .biases = if (mx) .{ .ctx = null } else a[at + 2] };
        }

        pub const S = expert.stream.StreamOf(F, false);

        /// The pack's routed layers in layer order, its shards opened past the page cache.
        pub const Bank = struct {
            arena: std.heap.ArenaAllocator,
            layers: []Layer,
            n_experts: u32,
            /// The first shard: unread (a scatter bank reads part by part).
            sidecar: io.UncachedFd,
            fds: []io.UncachedFd,
            /// The routed experts' bytes in the pack.
            expert_bytes: u64,
            first_layer: u32 = 0,

            /// Keep exactly the worker's contiguous trunk layers. Each routed call uses the
            /// checkpoint's layer number, while the slot store is indexed from zero.
            fn workerRows(b: *Bank, lo: u32, hi: u32, budget: u64) !?u32 {
                if (lo >= hi) return error.StreamedWorkerRange;
                var first: usize = 0;
                while (first < b.layers.len and layerNumber(b.layers[first].prefix) < lo) : (first += 1) {}
                const end = first + (hi - lo);
                if (end > b.layers.len) return error.StreamedWorkerRange;
                for (b.layers[first..end], lo..) |layer, li|
                    if (layerNumber(layer.prefix) != li) return error.StreamedWorkerRange;
                if (end < b.layers.len and layerNumber(b.layers[end].prefix) < hi) return error.StreamedWorkerRange;
                b.first_layer = lo;
                b.layers = b.layers[first..end];
                var row_bytes: u64 = 0;
                for (b.layers) |layer| row_bytes += layer.logical_bytes;
                if (row_bytes == 0) return error.StreamedPackShape;
                b.expert_bytes = row_bytes * b.n_experts;
                if (b.expert_bytes <= budget) return null;
                const rows = (budget -| b.slotBytes(0, false)) / row_bytes;
                if (rows == 0) return error.StreamedWorkerBudget;
                return @intCast(rows);
            }

            /// The layers of a scan in this format; the bank owns the scan's arena and shards from here.
            fn of(sc: *Scan) !Bank {
                const ar = sc.arena.allocator();
                const layers = try ar.alloc(Layer, sc.found.count());
                var n_experts: u32 = 0;
                for (sc.found.keys(), sc.found.values(), layers) |prefix, *f, *l| {
                    l.* = try f.layer(mx, ar, prefix, sc.fds);
                    if (n_experts == 0) n_experts = @intCast(l.parts.len);
                    if (l.parts.len != n_experts) return error.StreamedPackExperts;
                }
                std.sort.pdq(Layer, layers, {}, struct {
                    fn lt(_: void, x: Layer, y: Layer) bool {
                        const lx = layerNumber(x.prefix);
                        const ly = layerNumber(y.prefix);
                        return if (lx != ly) lx < ly else std.mem.lessThan(u8, x.prefix, y.prefix);
                    }
                }.lt);
                return .{ .arena = sc.arena, .layers = layers, .n_experts = n_experts, .sidecar = sc.fds[0], .fds = sc.fds, .expert_bytes = sc.expert_bytes };
            }

            /// After the stream over the bank is gone.
            pub fn deinit(b: *Bank) void {
                for (b.fds) |f| f.close();
                b.arena.deinit();
            }

            /// The routed layer whose tensors sit under `prefix` (e.g. `language_model.model.layers.3.mlp`).
            pub fn layerOf(b: *const Bank, prefix: []const u8) ?u32 {
                for (b.layers, b.first_layer..) |l, i| if (std.mem.eql(u8, l.prefix, prefix)) return @intCast(i);
                return null;
            }

            /// A virtual record order (layer, expert): the stream cuts its reads into parts by it.
            pub fn recordOffset(b: *const Bank, layer: u32, e: u32) u64 {
                return (@as(u64, layer) * b.n_experts + e) * b.layers[layer].logical_bytes;
            }

            pub fn spans(b: *const Bank, layer: u32, e: u32) struct { gu_offset: u64, down_offset: u64 } {
                const off = b.recordOffset(layer, e);
                return .{ .gu_offset = off, .down_offset = off + b.layers[layer].segments[gu_components].offset };
            }

            pub fn parts(b: *const Bank, layer: u32, e: u32) [n_components]Records.Part {
                return b.layers[layer].parts[e];
            }

            /// Transient windows allocated for this pack: 2 when the caller opts into double-buffering on a
            /// multi-group pack (`n_experts > max_route_ids`), else 1. Independent of `rows` so billing stays linear.
            fn prefetchDepth(n_experts: u32, double_buffer: bool) u8 {
                return if (double_buffer and n_experts > S.max_route_ids) 2 else 1;
            }

            /// The slot rows a stream over the bank holds with `rows` per layer: every layer's rows and the transient
            /// scratch at each geometry.
            pub fn slotBytes(b: *const Bank, rows: u32, double_buffer: bool) u64 {
                var n: u64 = 0;
                var geoms: [S.max_geoms]?*const Layer = @splat(null);
                for (b.layers) |*l| {
                    n += @as(u64, rows) * l.logical_bytes;
                    for (&geoms) |*g| {
                        if (g.*) |x| if (S.sameGeometry(x, l)) break;
                        if (g.* == null) {
                            g.* = l;
                            break;
                        }
                    }
                }
                const depth: u64 = prefetchDepth(b.n_experts, double_buffer);
                for (geoms) |g| if (g) |x| {
                    n += depth * @as(u64, S.max_route_ids) * x.logical_bytes;
                };
                return n;
            }
        };

        /// Top-K plus two runner-ups so near-tie predictions still fill the lookahead budget when top-K are resident.
        const lookahead_top_k: u32 = routed_top_k + 2;
        /// `Pool.demandFirst` mode 2: demand workers help read untaken scatter parts of claimed records instead of blocking.
        const demand_first_cooperative: u32 = 2;

        /// The stream over a pack's routed experts: a layer call's distinct experts (at most `S.max_route_ids`) made
        /// resident in slot rows, each routed pair's bank and row; in the decode phase from the start, as the
        /// experts.bin source runs.
        pub const Source = struct {
            a: std.mem.Allocator,
            bank: Bank,
            stream: *S.Stream,
            rows: []u32,
            kind: [max_call_ids]u8 = undefined,
            row: [max_call_ids]u32 = undefined,
            cur: ?*S.Route = null,
            pending: ?*S.Route = null,
            pending_layer: u32 = 0,
            pending_n: usize = 0,
            pending_ids: [S.max_route_ids]u16 = undefined,

            /// The stream over `bank` (closed with the source, or here when the open fails) with `rows` slot rows per
            /// layer (null: every expert), slot arrays on `s`. Takes the process's one expert reader (refused by name
            /// while another holds it).
            fn open(a: std.mem.Allocator, bank: Bank, s: mlx.mlx_stream, rows: ?u32, enable_lookahead: bool, double_buffer: bool) !*Source {
                var b = bank;
                errdefer b.deinit();
                try expert.takeReader();
                errdefer expert.giveReader();
                const per_layer = rows orelse b.n_experts;
                if (per_layer == 0 or per_layer > b.n_experts) return error.StreamedRows;
                const self = try a.create(Source);
                errdefer a.destroy(self);
                self.* = .{ .a = a, .bank = b, .stream = undefined, .rows = try a.alloc(u32, b.layers.len) };
                errdefer a.free(self.rows);
                @memset(self.rows, per_layer);
                const use_lookahead = enable_lookahead and b.layers.len >= 2 and per_layer < b.n_experts and b.n_experts >= F.routed_top_k;
                // Reuses `S.Lookahead` defaults (tau=inf, budget=2, chunks=4, idle_busy=0); scatter parts disable contiguous preread.
                const la_opt: ?S.Lookahead = if (use_lookahead) .{
                    .k = @min(b.n_experts, lookahead_top_k),
                    .preread = false,
                } else null;
                const depth = Bank.prefetchDepth(b.n_experts, double_buffer);
                self.stream = try S.Stream.init(a, &self.bank, .{
                    .rows = self.rows,
                    .transient_rows = @as(u32, depth) * S.max_route_ids,
                    .wide_depth = depth,
                    .decode_wide_depth = depth,
                    .records_per_part = 2,
                    .pool = .{ .workers = 4, .tickets = 512 },
                    .staging_from_bank = true,
                    .lookahead = la_opt,
                    .slot_memory = .{ .mlx = s },
                });
                errdefer self.stream.deinit();
                try self.stream.grow(self.rows);
                if (use_lookahead) self.stream.demandFirst(demand_first_cooperative);
                return self;
            }

            pub fn deinit(self: *Source) void {
                self.settle() catch {};
                self.stream.deinit();
                self.bank.deinit();
                self.a.free(self.rows);
                self.a.destroy(self);
                expert.giveReader();
            }

            fn releaseCur(self: *Source) !void {
                if (self.cur) |c| {
                    self.stream.release(c);
                    self.cur = null;
                }
                try self.stream.flush();
            }

            fn waitAndConvert(self: *Source, layer: u32, r: *S.Route) !void {
                for (0..r.n_parts) |part| {
                    try self.stream.waitGu(r, @intCast(part));
                    try self.stream.waitDown(r, @intCast(part));
                }
                if (comptime !mx) {
                    const lm = &self.bank.layers[layer];
                    if (lm.any_disk_f16) {
                        for (r.plan.loads[0..r.plan.n_loads], 0..) |ld, li| {
                            if (!r.reads[li]) continue;
                            for (0..n_components) |c| {
                                if (!lm.disk_f16[c]) continue;
                                const bytes = self.stream.slotRow(layer, ld.slot, @fromBackingInt(@intCast(c)));
                                convertF16ToBf16InPlace(bytes[0..@intCast(lm.segments[c].length)]);
                            }
                        }
                    }
                }
            }

            fn cancelPending(self: *Source) !void {
                const p = self.pending orelse return;
                const layer = self.pending_layer;
                self.pending = null;
                self.pending_n = 0;
                defer {
                    self.stream.release(p);
                    self.stream.flush() catch {};
                }
                try self.waitAndConvert(layer, p);
            }

            // Layer numbers in the checkpoint are global, the worker's slot table starts at zero.
            fn localLayer(self: *const Source, global: u32) !u32 {
                if (global < self.bank.first_layer) return error.StreamedWorkerRange;
                const local = global - self.bank.first_layer;
                if (local >= self.bank.layers.len) return error.StreamedWorkerRange;
                return local;
            }

            /// Issue async SSD reads for `layer`'s next distinct expert group into the spare transient window
            /// while the currently fetched group (`self.cur`) stays pinned for GPU execution.
            pub fn prefetch(self: *Source, global: u32, ids: []const u16) !void {
                const layer = try self.localLayer(global);
                if (ids.len == 0 or ids.len > S.max_route_ids) return;
                for (ids) |e| if (e >= self.bank.n_experts) return error.StreamedExpertId;
                try self.cancelPending();
                const r = try self.stream.routeHeld(layer, ids);
                self.pending = r;
                self.pending_layer = layer;
                self.pending_n = ids.len;
                @memcpy(self.pending_ids[0..ids.len], ids);
            }

            /// Routed layer `layer`'s pairs `ids` (the router's flat order) made resident, their reads waited on the
            /// host. The previous call's slots are released first (`ids` came from an eval that consumed them). `scores`
            /// carries optional next-layer router logits (`rows x n_experts` f32) to prefetch predicted non-resident
            /// experts while GPU runs.
            pub fn fetch(self: *Source, global_layer: u32, ids: []const u16, scores: []const f32) !Fetched {
                const layer = try self.localLayer(global_layer);
                if (ids.len > max_call_ids) return error.StreamedCallTooWide;
                try self.releaseCur();
                var distinct: [S.max_route_ids]u16 = undefined;
                var at: [1 << 16]u8 = undefined;
                var n: usize = 0;
                for (ids) |e| {
                    if (e >= self.bank.n_experts) return error.StreamedExpertId;
                    if (std.mem.indexOfScalar(u16, distinct[0..n], e) != null) continue;
                    if (n == distinct.len) return error.StreamedCallTooWide;
                    distinct[n] = e;
                    n += 1;
                }
                const r = if (scores.len == 0 and self.pending != null and self.pending_layer == layer and std.mem.eql(u16, self.pending_ids[0..self.pending_n], distinct[0..n])) blk: {
                    const p = self.pending.?;
                    self.pending = null;
                    self.pending_n = 0;
                    break :blk p;
                } else blk: {
                    try self.cancelPending();
                    break :blk try self.stream.route(layer, distinct[0..n], scores);
                };
                errdefer self.stream.release(r);
                var refs: [S.max_route_ids]expert.SlotRef = undefined;
                const rf = self.stream.refsOf(r, &refs);
                try self.waitAndConvert(layer, r);
                for (distinct[0..n], 0..) |e, i| at[e] = @intCast(i);
                for (ids, 0..) |e, i| {
                    self.kind[i] = @backingInt(rf[at[e]].bank);
                    self.row[i] = rf[at[e]].row;
                }
                // Keep every depth-2 route live until the next fetch/settle so a subsequent `prefetch` protects its slots.
                if (self.stream.wide_depth >= 2) {
                    self.cur = r;
                } else {
                    self.stream.release(r);
                }
                var banks: [3]?Arrays = @splat(null);
                for ([_]expert.BankKind{ .base, .ext, .transient }, &banks) |k, *bk| bk.* = self.stream.bankArrays(layer, k);
                return .{ .kind = self.kind[0..ids.len], .row = self.row[0..ids.len], .banks = banks };
            }

            /// After the eval that consumed the last call's slots.
            pub fn settle(self: *Source) !void {
                const cancel_err: ?anyerror = blk: {
                    self.cancelPending() catch |e| break :blk e;
                    break :blk null;
                };
                try self.releaseCur();
                if (cancel_err) |e| return e;
            }

            pub fn stats(self: *Source) expert.Stats {
                return self.stream.stats();
            }
        };
    };
}

/// A pack's routed experts in the format its tensors carry.
pub const AnyBank = union(enum) {
    affine: Affine.Bank,
    mxfp4: Mxfp4.Bank,

    pub fn open(a: std.mem.Allocator, dir: []const u8) !AnyBank {
        var sc = try Scan.open(a, dir);
        errdefer sc.deinit();
        return if (sc.mxfp4()) .{ .mxfp4 = try .of(&sc) } else .{ .affine = try .of(&sc) };
    }

    pub fn deinit(b: *AnyBank) void {
        switch (b.*) {
            inline else => |*x| x.deinit(),
        }
    }

    pub fn workerRows(self: *AnyBank, lo: u32, hi: u32, budget: u64) !?u32 {
        return switch (self.*) {
            inline else => |*b| b.workerRows(lo, hi, budget),
        };
    }
};

/// The stream over a pack's routed experts in their format.
pub const AnySource = union(enum) {
    affine: *Affine.Source,
    mxfp4: *Mxfp4.Source,

    /// The pack in `dir` with `rows` slot rows per layer (null: every expert), slot arrays on `s`.
    pub fn open(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, rows: ?u32, enable_lookahead: bool, double_buffer: bool) !AnySource {
        return fromBank(a, try AnyBank.open(a, dir), s, rows, enable_lookahead, double_buffer);
    }

    /// Null if the assigned routed weights fit resident. Use the normal loader in that case.
    pub fn openWorker(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, lo: u32, hi: u32, budget: u64) !?AnySource {
        var bank = try AnyBank.open(a, dir);
        const rows = bank.workerRows(lo, hi, budget) catch |err| {
            bank.deinit();
            return err;
        } orelse {
            bank.deinit();
            return null;
        };
        return try fromBank(a, bank, s, rows, false, false);
    }

    fn fromBank(a: std.mem.Allocator, bank: AnyBank, s: mlx.mlx_stream, rows: ?u32, enable_lookahead: bool, double_buffer: bool) !AnySource {
        return switch (bank) {
            .affine => |b| .{ .affine = try Affine.Source.open(a, b, s, rows, enable_lookahead, double_buffer) },
            .mxfp4 => |b| .{ .mxfp4 = try Mxfp4.Source.open(a, b, s, rows, enable_lookahead, double_buffer) },
        };
    }

    pub fn deinit(self: AnySource) void {
        switch (self) {
            inline else => |x| x.deinit(),
        }
    }

    pub fn layerOf(self: AnySource, prefix: []const u8) ?u32 {
        return switch (self) {
            inline else => |x| x.bank.layerOf(prefix),
        };
    }

    pub fn stats(self: AnySource) expert.Stats {
        return switch (self) {
            inline else => |x| x.stats(),
        };
    }
};

/// The shards a pack's index names, opened, and their routed tensors, before a format reads its layers.
const Scan = struct {
    arena: std.heap.ArenaAllocator,
    fds: []io.UncachedFd,
    found: std.StringArrayHashMapUnmanaged(Found),
    expert_bytes: u64,

    fn open(a: std.mem.Allocator, dir: []const u8) !Scan {
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const ar = arena.allocator();
        const names = try shardNames(ar, dir);
        var fds: std.ArrayList(io.UncachedFd) = .empty;
        errdefer for (fds.items) |f| f.close();
        var found: std.StringArrayHashMapUnmanaged(Found) = .empty;
        var expert_bytes: u64 = 0;
        for (names) |name| {
            const path = try std.fmt.allocPrintSentinel(ar, "{s}/{s}", .{ dir, name }, 0);
            const fd = io.openUncachedFollowing(path, null) catch return error.StreamedPackShard;
            fds.append(ar, fd) catch |e| {
                fd.close();
                return e;
            };
            expert_bytes += try scanShard(ar, fd, @intCast(fds.items.len - 1), &found);
        }
        if (found.count() == 0) return error.StreamedPackNoExperts;
        return .{ .arena = arena, .fds = fds.items, .found = found, .expert_bytes = expert_bytes };
    }

    fn deinit(sc: *Scan) void {
        for (sc.fds) |f| f.close();
        sc.arena.deinit();
    }

    /// MXFP4 experts: U8 (E8M0) scales.
    fn mxfp4(sc: *const Scan) bool {
        const f = &sc.found.values()[0];
        const t = f.stacked[1] orelse f.per.get(1) orelse return false;
        return std.mem.eql(u8, t.dtype, "U8");
    }
};

/// One tensor's bytes in a shard.
const Tensor = struct { file: u32, start: u64, len: u64, dtype: []const u8, shape: []const u64 };

/// A tensor name's parts (`routedOf`'s component: projection * 3 + weight, scales or biases).
const name_parts = 9;

/// A prefix's routed tensors as found: the stacked ones, or each expert's.
const Found = struct {
    stacked: [name_parts]?Tensor = @splat(null),
    per: std.AutoArrayHashMapUnmanaged(u64, Tensor) = .empty,

    fn layer(f: *const Found, comptime mx: bool, a: std.mem.Allocator, prefix: []const u8, fds: []const io.UncachedFd) !Format(mx).Layer {
        const F = Format(mx);
        const stacked = f.per.count() == 0;
        if (!stacked) for (f.stacked) |t| if (t != null) return error.StreamedPackLayout;
        const n_experts: usize = if (stacked) blk: {
            const t = f.stacked[0] orelse return error.StreamedPackParts;
            if (t.shape.len != 3) return error.StreamedPackShape;
            break :blk @intCast(t.shape[0]);
        } else std.mem.max(u64, f.per.keys()) / name_parts + 1;
        if (n_experts == 0 or n_experts >= std.math.maxInt(u16)) return error.StreamedPackExperts;
        if (!stacked and f.per.count() != n_experts * F.n_components) return error.StreamedPackParts;
        // An MXFP4 pack has no biases: one beside its U8 scales is a layout neither format reads.
        if (mx) for (0..3) |p| if (f.stacked[p * 3 + 2] != null) return error.StreamedPackLayout;
        var l: F.Layer = .{ .segments = undefined, .logical_bytes = 0, .parts = try a.alloc([F.n_components]F.Records.Part, n_experts), .prefix = prefix };
        for (0..F.n_components) |c| {
            const part = c % F.per;
            const key = c / F.per * 3 + part;
            const dt: Dtype = if (part == 0) .U32 else if (mx) .U8 else .BF16;
            const elem: u64 = switch (dt) {
                .U32 => 4,
                .BF16 => 2,
                .U8 => 1,
            };
            for (0..n_experts) |e| {
                const t = (if (stacked) f.stacked[key] else f.per.get(e * name_parts + key)) orelse return error.StreamedPackParts;
                const is_f16 = !mx and part != 0 and std.mem.eql(u8, t.dtype, "F16");
                const dtype_ok = std.mem.eql(u8, t.dtype, @tagName(dt)) or is_f16;
                if (!dtype_ok) return error.StreamedPackDtype;
                if (stacked and (t.shape.len != 3 or t.shape[0] != n_experts)) return error.StreamedPackShape;
                const sh = if (stacked) t.shape[1..] else t.shape;
                if (sh.len != 2) return error.StreamedPackShape;
                // A downloaded header's dims: the slot arrays take them as `c_int`, and their product must not wrap.
                if (sh[0] == 0 or sh[1] == 0 or sh[0] > std.math.maxInt(c_int) or sh[1] > std.math.maxInt(c_int)) return error.StreamedPackShape;
                const one = std.math.mul(u64, sh[0] * sh[1], elem) catch return error.StreamedPackShape;
                if (t.len != (std.math.mul(u64, one, if (stacked) n_experts else 1) catch return error.StreamedPackShape)) return error.StreamedPackShape;
                if (e == 0) {
                    l.segments[c] = .{ .dtype = dt, .shape = .{ sh[0], sh[1] }, .offset = l.logical_bytes, .length = one };
                    l.logical_bytes += one;
                    l.disk_f16[c] = is_f16;
                    if (is_f16) l.any_disk_f16 = true;
                } else {
                    if (!std.mem.eql(u64, &l.segments[c].shape, sh)) return error.StreamedPackShape;
                    if (l.disk_f16[c] != is_f16) return error.StreamedPackDtype;
                }
                l.parts[e][c] = .{ .fd = fds[t.file], .offset = t.start + if (stacked) e * one else 0 };
            }
        }
        if (comptime !mx) {
            // Validate affine weight/scale/bias geometry jointly against `(inter, hidden)` so preflight bill and open agree.
            const inter = l.segments[0].shape[0];
            const hidden = l.segments[6].shape[0];
            if (l.segments[3].shape[0] != inter) return error.StreamedPackShape;
            for (0..3) |p| {
                const ws = l.segments[p * 3].shape;
                const ss = l.segments[p * 3 + 1].shape;
                const bs = l.segments[p * 3 + 2].shape;
                if (ss[0] != ws[0] or bs[0] != ws[0] or bs[1] != ss[1]) return error.StreamedPackShape;
                const in_dim = if (p == 2) inter else hidden;
                if (in_dim % ss[1] != 0) return error.StreamedPackShape;
                const gs = in_dim / ss[1];
                if (gs != 32 and gs != 64 and gs != 128) return error.StreamedPackShape;
                const w_bits = std.math.mul(u64, ws[1], 32) catch return error.StreamedPackShape;
                if (w_bits % in_dim != 0) return error.StreamedPackShape;
                switch (w_bits / in_dim) {
                    2, 3, 4, 5, 6, 8 => {},
                    else => return error.StreamedPackShape,
                }
            }
        }
        return l;
    }
};

/// The shards the index names (a single `model.safetensors` without one).
fn shardNames(a: std.mem.Allocator, dir: []const u8) ![]const []const u8 {
    const sio = std.Io.Threaded.global_single_threaded.io();
    var d = std.Io.Dir.openDirAbsolute(sio, dir, .{}) catch return error.StreamedPackShard;
    defer d.close(sio);
    const raw = d.readFileAlloc(sio, "model.safetensors.index.json", a, .limited(64 << 20)) catch
        return a.dupe([]const u8, &.{"model.safetensors"});
    const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.StreamedPackIndex;
    const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return error.StreamedPackIndex;
    if (wm != .object) return error.StreamedPackIndex;
    var set: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (wm.object.values()) |v| {
        if (v != .string or v.string.len == 0 or v.string[0] == '/' or std.mem.indexOf(u8, v.string, "..") != null) return error.StreamedPackIndex;
        try set.put(a, v.string, {});
    }
    return set.keys();
}

/// Records the routed tensors of the shard behind `fd` in `found`; returns their bytes. A header that does not parse,
/// or a tensor past the end of the file, is refused by name.
fn scanShard(a: std.mem.Allocator, fd: io.UncachedFd, file: u32, found: *std.StringArrayHashMapUnmanaged(Found)) !u64 {
    var lenb: [8]u8 = undefined;
    if (fd.size < 8 or std.c.pread(fd.fd, &lenb, 8, 0) != 8) return error.StreamedPackTruncated;
    const hlen = std.mem.readInt(u64, &lenb, .little);
    if (hlen > fd.size - 8 or hlen > 256 << 20) return error.StreamedPackTruncated;
    const hbuf = try a.alloc(u8, @intCast(hlen));
    if (std.c.pread(fd.fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.StreamedPackTruncated;
    const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.StreamedPackHeader;
    if (hdr != .object) return error.StreamedPackHeader;
    const base = 8 + hlen;
    var bytes: u64 = 0;
    var it = hdr.object.iterator();
    while (it.next()) |kv| {
        const r = routedOf(kv.key_ptr.*) orelse continue;
        const v = kv.value_ptr.*;
        if (v != .object) return error.StreamedPackHeader;
        const dt = v.object.get("dtype") orelse return error.StreamedPackHeader;
        const shape = v.object.get("shape") orelse return error.StreamedPackHeader;
        const offs = v.object.get("data_offsets") orelse return error.StreamedPackHeader;
        if (dt != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.StreamedPackHeader;
        const dims = try a.alloc(u64, shape.array.items.len);
        for (shape.array.items, dims) |x, *d| d.* = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return error.StreamedPackHeader;
        const o = offs.array.items;
        if (o[0] != .integer or o[1] != .integer or o[0].integer < 0 or o[1].integer < o[0].integer) return error.StreamedPackHeader;
        const start = base + @as(u64, @intCast(o[0].integer));
        const len: u64 = @intCast(o[1].integer - o[0].integer);
        if (start + len > fd.size) return error.StreamedPackTruncated;
        const t: Tensor = .{ .file = file, .start = start, .len = len, .dtype = dt.string, .shape = dims };
        const gop = try found.getOrPut(a, r.prefix);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        if (r.expert) |e| {
            if (try gop.value_ptr.per.fetchPut(a, @as(u64, e) * name_parts + r.comp, t) != null) return error.StreamedPackLayout;
        } else gop.value_ptr.stacked[r.comp] = t;
        bytes += len;
    }
    return bytes;
}

/// A routed expert tensor's layer prefix, expert (null: stacked) and component; null for any other tensor (the MTP
/// head's included).
pub fn routedOf(key: []const u8) ?struct { prefix: []const u8, expert: ?u32, comp: u8 } {
    if (std.mem.startsWith(u8, key, "mtp.") or std.mem.indexOf(u8, key, ".mtp.") != null) return null;
    const parts = [_][]const u8{ ".weight", ".scales", ".biases" };
    const projs = [_][]const u8{ ".gate_proj", ".up_proj", ".down_proj" };
    // DeepSeek V4's spelling of gate, up, down.
    const v4_projs = [_][]const u8{ ".w1", ".w3", ".w2" };
    var rest = key;
    const part = for (parts, 0..) |p, i| {
        if (std.mem.endsWith(u8, rest, p)) break i;
    } else return null;
    rest = rest[0 .. rest.len - parts[part].len];
    const proj, const v4 = for (projs, v4_projs, 0..) |p, q, i| {
        if (std.mem.endsWith(u8, rest, p)) break .{ i, false };
        if (std.mem.endsWith(u8, rest, q)) break .{ i, true };
    } else return null;
    rest = rest[0 .. rest.len - (if (v4) v4_projs else projs)[proj].len];
    const comp: u8 = @intCast(proj * 3 + part);
    if (v4) return if (std.mem.endsWith(u8, rest, ".experts")) .{ .prefix = rest[0 .. rest.len - ".experts".len], .expert = null, .comp = comp } else null;
    for ([_][]const u8{ ".switch_mlp", ".experts" }) |c| if (std.mem.endsWith(u8, rest, c)) return .{ .prefix = rest[0 .. rest.len - c.len], .expert = null, .comp = comp };
    const at = std.mem.lastIndexOf(u8, rest, ".experts.") orelse return null;
    const e = std.fmt.parseInt(u32, rest[at + ".experts.".len ..], 10) catch return null;
    return .{ .prefix = rest[0..at], .expert = e, .comp = comp };
}

/// The number after `layers.` in `prefix` (max when none).
fn layerNumber(prefix: []const u8) u64 {
    const at = std.mem.lastIndexOf(u8, prefix, "layers.") orelse return std.math.maxInt(u64);
    var end = at + "layers.".len;
    while (end < prefix.len and std.ascii.isDigit(prefix[end])) end += 1;
    return std.fmt.parseInt(u64, prefix[at + "layers.".len .. end], 10) catch std.math.maxInt(u64);
}

/// Routed pairs a call takes at most.
pub const max_call_ids = @import("../routed.zig").max_call_ids;

/// One call's slots: per routed pair its bank (`expert.BankKind` order) and row, and each bank's arrays. Valid until
/// the next `fetch`.
pub const Fetched = struct { kind: []const u8, row: []const u32, banks: [3]?Arrays };

/// In-place IEEE-754 round-to-nearest-even conversion of F16 scale/bias bytes to BF16 (matches `narrowsLoadedF16`).
fn convertF16ToBf16InPlace(bytes: []u8) void {
    const words: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
    for (words) |*w| {
        const f: f32 = @floatCast(@as(f16, @bitCast(w.*)));
        const bits: u32 = @bitCast(f);
        const exp = bits & 0x7f800000;
        const rounded: u32 = if (exp == 0x7f800000 and (bits & 0x007fffff) != 0)
            bits | 0x00400000
        else
            bits +% (0x7fff +% ((bits >> 16) & 1));
        w.* = @truncate(rounded >> 16);
    }
}

// ── tests ──

const testing = std.testing;

test "mlx pack: convertF16ToBf16InPlace round-to-nearest-even matches IEEE bf16" {
    // Bar: IEEE-754 round-to-nearest-even from F16 to BF16 across ties, carries, subnormals, infinities and NaNs.
    var raw = [_]u16{
        @bitCast(@as(f16, 0.0)),
        @bitCast(@as(f16, -0.0)),
        @bitCast(@as(f16, 1.0)),
        @bitCast(@as(f16, -2.5)),
        @bitCast(@as(f16, 0.00390625)),
        @bitCast(@as(f16, std.math.inf(f16))),
        0x3c03, // 1 + 3/1024  (< half)  -> round down to 0x3f80
        0x3c04, // 1 + 4/1024  (tie, even lsb) -> 0x3f80
        0x3c05, // 1 + 5/1024  (> half)  -> round up to 0x3f81
        0x3c0c, // 1 + 12/1024 (tie, odd lsb)  -> round to even 0x3f82
        0xbc04, // -1 - 4/1024 (neg tie, even) -> 0xbf80
        0xbc0c, // -1 - 12/1024 (neg tie, odd) -> 0xbf82
        0x3ffc, // mantissa carry into exponent -> 2.0 (0x4000)
        0x7bff, // max finite f16 (65504) -> 65536.0 (0x4780)
        0x0001, // smallest f16 subnormal (2^-24) -> exact bf16 0x3380
        0x7e00, // quiet NaN -> stays quiet NaN
        0x7c01, // signaling NaN -> quieted NaN
    };
    convertF16ToBf16InPlace(std.mem.sliceAsBytes(&raw));
    try testing.expectEqual(@as(u16, 0x0000), raw[0]);
    try testing.expectEqual(@as(u16, 0x8000), raw[1]);
    try testing.expectEqual(@as(u16, 0x3f80), raw[2]);
    try testing.expectEqual(@as(u16, 0xc020), raw[3]);
    try testing.expectEqual(@as(u16, 0x3b80), raw[4]);
    try testing.expectEqual(@as(u16, 0x7f80), raw[5]);
    try testing.expectEqual(@as(u16, 0x3f80), raw[6]);
    try testing.expectEqual(@as(u16, 0x3f80), raw[7]);
    try testing.expectEqual(@as(u16, 0x3f81), raw[8]);
    try testing.expectEqual(@as(u16, 0x3f82), raw[9]);
    try testing.expectEqual(@as(u16, 0xbf80), raw[10]);
    try testing.expectEqual(@as(u16, 0xbf82), raw[11]);
    try testing.expectEqual(@as(u16, 0x4000), raw[12]);
    try testing.expectEqual(@as(u16, 0x4780), raw[13]);
    try testing.expectEqual(@as(u16, 0x3380), raw[14]);
    try testing.expectEqual(@as(u16, 0x7fc0), raw[15] & 0x7fc0);
    try testing.expectEqual(@as(u16, 0x7fc0), raw[16] & 0x7fc0);
    try testing.expect((raw[16] & 0x007f) != 0);
}

test "mlx pack: a header whose expert dims pass c_int or whose bytes wrap u64 is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fds = [_]io.UncachedFd{.{ .fd = -1, .size = 0 }};
    const big: u64 = std.math.maxInt(c_int);
    // The stacked bytes at [2, big, big] wrap u64; the claimed lengths are the wrapped products.
    inline for (.{ [_]u64{ 2, big, big }, [_]u64{ 2, big + 1, 1 } }) |shape| {
        var f: Found = .{};
        for (&f.stacked, 0..) |*x, c| {
            const elem: u64 = if (c % 3 == 0) 4 else 2;
            x.* = .{ .file = 0, .start = 0, .len = shape[1] *% shape[2] *% elem *% 2, .dtype = if (c % 3 == 0) "U32" else "BF16", .shape = &shape };
        }
        try testing.expectError(error.StreamedPackShape, f.layer(false, arena.allocator(), "p", &fds));
    }
}

test "mlx pack: routed expert names, stacked and per expert; the MTP head's and other tensors are not" {
    const st = routedOf("language_model.model.layers.3.mlp.switch_mlp.down_proj.biases").?;
    try testing.expectEqualStrings("language_model.model.layers.3.mlp", st.prefix);
    try testing.expectEqual(@as(?u32, null), st.expert);
    try testing.expectEqual(@as(u8, 8), st.comp);
    const pe = routedOf("model.layers.12.mlp.experts.41.up_proj.scales").?;
    try testing.expectEqualStrings("model.layers.12.mlp", pe.prefix);
    try testing.expectEqual(@as(?u32, 41), pe.expert);
    try testing.expectEqual(@as(u8, 4), pe.comp);
    const ds = routedOf("language_model.layers.5.ffn.experts.w3.scales").?;
    try testing.expectEqualStrings("language_model.layers.5.ffn", ds.prefix);
    try testing.expectEqual(@as(?u32, null), ds.expert);
    try testing.expectEqual(@as(u8, 4), ds.comp);
    try testing.expectEqual(@as(u8, 6), routedOf("language_model.layers.5.ffn.experts.w2.weight").?.comp);
    const ox = routedOf("model.layers.2.mlp.experts.gate_proj.weight").?;
    try testing.expectEqualStrings("model.layers.2.mlp", ox.prefix);
    try testing.expectEqual(@as(?u32, null), ox.expert);
    for ([_][]const u8{ "model.layers.0.mlp.shared_experts.gate_proj.weight", "language_model.layers.5.ffn.shared_experts.w1.weight", "language_model.mtp.0.ffn.experts.w1.weight", "mtp.layers.0.mlp.switch_mlp.gate_proj.weight", "model.layers.0.mlp.shared_expert.gate_proj.weight", "model.layers.0.mlp.gate.weight", "model.layers.0.mlp.switch_mlp.gate_proj.bias" }) |k|
        try testing.expect(routedOf(k) == null);
    try testing.expectEqual(@as(u64, 12), layerNumber("model.layers.12.mlp"));
}
