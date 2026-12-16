//! Opt-in Qwen4-35B prompt projections. Every original stays live for decode and verification.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const w8 = @import("../../sdk/blocks/dit/w8a8.zig");
const Mode = w8.Qwen4Mode;
const A = mlx.mlx_array;
const Trunk = @import("trunk.zig").Trunk;
const Config = @import("config.zig").Config;
const log = @import("../../sdk/util/log.zig");
const gather = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
const rk = @import("../../sdk/blocks/moe/router_kernel.zig");

const h = 2048;
const mid = 512;
const experts = 256;

pub fn requested(c: *const Config, settings: []const u8) Mode {
    var mode = w8.w8a8State().qwen4;
    if (c.hidden_size != h or c.num_hidden_layers != 40 or c.num_experts != experts or c.num_experts_per_tok != 8 or
        c.full_attention_interval != 4 or c.num_attention_heads != 16 or c.num_key_value_heads != 2 or c.head_dim != 256 or
        c.linear_num_key_heads != 16 or c.linear_num_value_heads != 32 or c.linear_key_head_dim != 128 or c.linear_value_head_dim != 128 or
        c.shared_expert_intermediate_size != mid or c.moe_intermediate_size != mid or
        c.quant_mode != .affine or c.trunk_quant or c.expert_quant or c.modelopt) return .off;
    if (settings.len > 0) {
        const S = struct { accel: bool = true, int8_prefill: bool = true, qwen4_w8a8: ?Mode = null };
        const parsed = std.json.parseFromSlice(S, std.heap.c_allocator, settings, .{ .ignore_unknown_fields = true }) catch return .off;
        defer parsed.deinit();
        if (!parsed.value.accel or !parsed.value.int8_prefill) return .off;
        mode = parsed.value.qwen4_w8a8 orelse mode;
    }
    if (mode == .off or !w8.nax()) return .off;
    const pol = rk.resolveMoeTopK(c.num_experts > 0, c.num_experts_per_tok, c.num_experts, rk.moeTopKFromSettings(settings));
    if (pol.overridden) {
        const cli = rk.moeTopKCli();
        if (!cli.warned_w8a8) {
            cli.warned_w8a8 = true;
            log.warn("[qwen4-w8a8] ignoring {s}: incompatible with moe_topk={d} (k_train={d})\n", .{ @tagName(mode), pol.k, pol.k_train });
        }
        return .off;
    }
    return mode;
}

fn size(n: u64, k: u64) u64 {
    return n * (k + @sizeOf(f32));
}

pub fn resident(mode: Mode) u64 {
    if (mode == .off) return 0;
    const gdn = size(8192 + 4096, h) + size(h, 4096);
    const attn = size(8192 + 2 * 512, h) + size(h, 4096);
    const mlp = size(2 * mid, h) + size(h, mid);
    const copies: u64 = if (mode == .experts) 1 + experts else 1;
    return 30 * gdn + 10 * attn + 40 * copies * mlp;
}

fn promptMode(mode: Mode, batch: c_int, seq: c_int, capture: bool) Mode {
    if (batch != 1 or seq < 256 or capture) return .off;
    if (mode == .experts and seq < 2048) return .linears;
    return mode;
}

fn convert(k: c_int, n: c_int, e: c_int, w: A, sc: A, bi: A, s: mlx.mlx_stream) !w8.Weight {
    if (w.ctx == null) return error.UnsupportedW8a8Weight;
    const sh = mlx.getShape(w);
    if (sh.len != @as(usize, if (e == 1) 2 else 3) or sh[sh.len - 2] != n or (e > 1 and sh[0] != e)) return error.UnsupportedW8a8Weight;
    var g = @import("../../mlx/ops.zig").Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const mat = try g.reshape(w, &.{ e * n, sh[sh.len - 1] });
    if (sc.ctx == null) {
        if (sh[sh.len - 1] != k or bi.ctx != null or (mlx.mlx_array_dtype(w) != .bfloat16 and mlx.mlx_array_dtype(w) != .float16 and mlx.mlx_array_dtype(w) != .float32)) return error.UnsupportedW8a8Weight;
        return w8.Weight.fromDense(mat, s);
    }
    if (bi.ctx == null or mlx.mlx_array_dtype(w) != .uint32) return error.UnsupportedW8a8Weight;
    const ss = mlx.getShape(sc);
    if (ss.len != sh.len or !std.mem.eql(c_int, sh[0 .. sh.len - 1], ss[0 .. ss.len - 1]) or !std.mem.eql(c_int, ss, mlx.getShape(bi))) return error.UnsupportedW8a8Weight;
    const qp = @import("../../sdk/quant/params.zig").affineParamsFromGeometry(w, sc, @intCast(k)) orelse return error.UnsupportedW8a8Weight;
    const flat = [_]c_int{ e * n, ss[ss.len - 1] };
    return w8.Weight.fromAffine(mat, try g.reshape(sc, &flat), try g.reshape(bi, &flat), qp.bits, qp.group_size, s);
}

pub const Bank = struct {
    mode: Mode = .off,
    active: Mode = .off,
    map: std.AutoHashMapUnmanaged(usize, w8.Weight) = .empty,
    bytes: u64 = 0,
    expert_announced: bool = false,

    pub fn deinit(self: *Bank, a: std.mem.Allocator) void {
        var it = self.map.valueIterator();
        while (it.next()) |w| w.deinit();
        self.map.deinit(a);
        self.* = .{};
    }

    fn put(self: *Bank, a: std.mem.Allocator, w: A, owned: w8.Weight) !void {
        var copy = owned;
        errdefer copy.deinit();
        const entry = try self.map.getOrPut(a, @intFromPtr(w.ctx));
        if (entry.found_existing) return error.UnsupportedW8a8Layout;
        entry.value_ptr.* = copy;
        self.bytes += size(@intCast(copy.n), @intCast(copy.k));
    }

    pub fn init(t: *const Trunk, mode: Mode) !Bank {
        if (mode == .off) return .{};
        if (t.moe_layers.len != 40 or t.tp != null or t.dist_peer != null or !mlx.streamIsGpu(t.s)) return error.UnsupportedW8a8Layout;
        const a = t.allocator;
        const s = t.s;
        var bank = Bank{ .mode = mode };
        errdefer bank.deinit(a);
        for (t.moe_layers) |*layer| {
            switch (layer.attn) {
                .linear => |la| {
                    try bank.put(a, la.qkv_w, try convert(h, 8192, 1, la.qkv_w, la.qkv_s, la.qkv_b, s));
                    try bank.put(a, la.z_w, try convert(h, 4096, 1, la.z_w, la.z_s, la.z_b, s));
                    try bank.put(a, la.out_w, try convert(4096, h, 1, la.out_w, la.out_s, la.out_b, s));
                },
                .full => |fa| {
                    try bank.put(a, fa.q_w, try convert(h, 8192, 1, fa.q_w, fa.q_s, fa.q_b, s));
                    try bank.put(a, fa.k_w, try convert(h, 512, 1, fa.k_w, fa.k_s, fa.k_b, s));
                    try bank.put(a, fa.v_w, try convert(h, 512, 1, fa.v_w, fa.v_s, fa.v_b, s));
                    try bank.put(a, fa.o_w, try convert(4096, h, 1, fa.o_w, fa.o_s, fa.o_b, s));
                },
            }
            if (layer.mlp != .moe) return error.UnsupportedW8a8Layout;
            const mw = &layer.mlp.moe;
            try bank.put(a, mw.shared_gate_w, try convert(h, mid, 1, mw.shared_gate_w, mw.shared_gate_s, mw.shared_gate_b, s));
            try bank.put(a, mw.shared_up_w, try convert(h, mid, 1, mw.shared_up_w, mw.shared_up_s, mw.shared_up_b, s));
            try bank.put(a, mw.shared_down_w, try convert(mid, h, 1, mw.shared_down_w, mw.shared_down_s, mw.shared_down_b, s));
            if (mode == .experts) {
                if (mw.gate_expert_scale.ctx != null or mw.up_expert_scale.ctx != null or mw.per_expert_scale != null) return error.UnsupportedW8a8Layout;
                var gate = try convert(h, mid, experts, mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, s);
                defer gate.deinit();
                var up = try convert(h, mid, experts, mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, s);
                defer up.deinit();
                try bank.put(a, mw.switch_gate_w, try w8.Weight.interleave(&gate, &up, s));
                try bank.put(a, mw.switch_down_w, try convert(mid, h, experts, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, s));
            }
        }
        if (bank.bytes != resident(mode)) return error.W8a8ResidentMismatch;
        return bank;
    }

    pub fn begin(self: *Bank, batch: c_int, seq: c_int, capture: bool) void {
        self.active = promptMode(self.mode, batch, seq, capture);
    }

    pub fn end(self: *Bank) void {
        if (self.active != .off) w8.dropMemo();
        self.active = .off;
    }

    pub fn project(self: *const Bank, x: A, w: A, s: mlx.mlx_stream) !?A {
        if (self.active == .off) return null;
        const copy = self.map.getPtr(@intFromPtr(w.ctx)) orelse return null;
        const dt = mlx.mlx_array_dtype(x);
        if (dt != .bfloat16 and dt != .float16) return null;
        return try w8.forwardPrompt(x, copy, s);
    }

    pub fn scan(self: *Bank, sorted: A, s: mlx.mlx_stream) !?gather.Tiles {
        if (self.active != .experts or mlx.mlx_array_dtype(sorted) != .uint32) return null;
        const m: c_int = @intCast(mlx.mlx_array_size(sorted));
        const tiles = try gather.scanTiles(sorted, m, experts, w8.gemmTile(m, .expert)[0], s);
        if (!self.expert_announced) {
            self.expert_announced = true;
            log.info("[qwen4-w8a8] routed experts engaged (assignments={d})\n", .{m});
        }
        return tiles;
    }

    pub fn expert(self: *const Bank, x: A, key: A, row_map: ?A, tiles: gather.Tiles, s: mlx.mlx_stream) !A {
        const w = self.map.getPtr(@intFromPtr(key.ctx)) orelse return error.MissingW8a8Expert;
        var act = try w8.quantizePrompt(x, s);
        defer act.deinit();
        var g = @import("../../mlx/ops.zig").Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        // Gate and up share one quantization per token before the fan-out to routed experts.
        const sorted: w8.Act = if (row_map) |ids| .{ .xq = try g.take(act.xq, ids, 0), .xs = try g.take(act.xs, ids, 0) } else act;
        return w8.promptGemm(sorted, w, mlx.mlx_array_dtype(x), row_map != null, s, .{ .tiles = tiles.tiles, .count = tiles.count, .max_tiles = tiles.max_tiles, .experts = experts });
    }
};

test "qwen4 W8A8 keeps decode, verify, batched and short chunks on their packed weights" {
    const t = std.testing;
    try t.expectEqual(Mode.off, promptMode(.off, 1, 8192, false));
    for ([_]c_int{ 1, 8, 64, 255 }) |seq| try t.expectEqual(Mode.off, promptMode(.experts, 1, seq, false));
    try t.expectEqual(Mode.off, promptMode(.linears, 2, 4096, false));
    try t.expectEqual(Mode.off, promptMode(.experts, 1, 4096, true));
    try t.expectEqual(Mode.linears, promptMode(.experts, 1, 256, false));
    try t.expectEqual(Mode.linears, promptMode(.experts, 1, 2047, false));
    try t.expectEqual(Mode.linears, promptMode(.linears, 1, 8192, false));
    try t.expectEqual(Mode.experts, promptMode(.experts, 1, 2048, false));
}

test "qwen4 W8A8 copies the declared projection layout and releases its own weights" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const t = std.testing;
    const x = try w8.randn(&.{ 1, 257, 512 }, 400, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x);
    const weight = try w8.randn(&.{ 256, 512 }, 401, .bfloat16, s);
    defer _ = mlx.mlx_array_free(weight);
    const empty = A{ .ctx = null };
    var bank: Bank = .{};
    defer bank.deinit(t.allocator);
    try t.expectError(error.UnsupportedW8a8Weight, convert(256, 512, 1, weight, empty, empty, s));
    try bank.put(t.allocator, weight, try convert(512, 256, 1, weight, empty, empty, s));
    try t.expectError(error.UnsupportedW8a8Layout, bank.put(t.allocator, weight, try convert(512, 256, 1, weight, empty, empty, s)));
    try t.expectEqual(256 * (512 + 4), bank.bytes);
    try t.expect(try bank.project(x, weight, s) == null);
    bank.active = .linears;
    defer bank.end();
    const y = (try bank.project(x, weight, s)).?;
    defer _ = mlx.mlx_array_free(y);
    const plain = try w8.forward(x, bank.map.getPtr(@intFromPtr(weight.ctx)).?, s);
    defer _ = mlx.mlx_array_free(plain);
    try t.expectEqual(@as(f32, 0), try w8.relRms(y, plain, s));
    bank.end();
    try t.expect(try bank.project(x, weight, s) == null);
}
