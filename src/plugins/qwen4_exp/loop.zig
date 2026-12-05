//! MLX-free manifest and safetensors validator for Qwen4 looped-depth adapters (`mlx_serve_looped_qwen4_exp_v1`).
//! Handles both `mlx/` (`*_tanh` gates + `delta_rms_match`) and `sushi/` (`sushi_compat` pre-folded) bundles.

const std = @import("std");
const abi_common = @import("../../abi/common.zig");
pub const CdRef = @import("../../sdk/weights/loop_spec.zig").CdRef;

pub const format = "mlx_serve_looped_qwen4_exp_v1";
pub const manifest_filename = "loop_adapter_mlx.json";
pub const weights_filename = "loop_adapter_mlx.safetensors";

pub const max_manifest_bytes: usize = 1 << 20;
pub const max_header_bytes: usize = 1 << 20;
pub const max_weights_bytes: usize = 2 * 1024 * 1024 * 1024;
pub const max_depth: u32 = 8;
pub const max_visits: u32 = 128;
pub const max_mixer_layers: usize = 128;

pub const MixerSource = enum {
    core_exit,
    layer_tap,
};

pub const SHatMode = enum {
    mul_ref_rms,
    rms_match,
};

pub const CdRmsMode = enum {
    global,
    per_stream,
};

pub const WeightDtype = enum {
    bfloat16,
    float16,

    pub fn safetensorsTag(self: WeightDtype) []const u8 {
        return switch (self) {
            .bfloat16 => "BF16",
            .float16 => "F16",
        };
    }

    pub fn isFiniteWord(self: WeightDtype, bits: u16) bool {
        return switch (self) {
            .bfloat16 => (bits & 0x7F80) != 0x7F80,
            .float16 => (bits & 0x7C00) != 0x7C00,
        };
    }
};

pub const Error = error{
    LoopManifestTooLarge,
    LoopManifestInvalid,
    LoopFormatUnsupported,
    LoopWeightsTooLarge,
    LoopHeaderInvalid,
    LoopSha256Mismatch,
    LoopDepthInvalid,
    LoopVisitsExceedLimit,
    LoopBoundsInvalid,
    LoopGeometryMismatch,
    LoopTensorMissing,
    LoopShapeMismatch,
    LoopKeyUnexpected,
    LoopNonFinite,
    LoopLoraUnsupportedInV1,
    LoopDistributedUnsupported,
    OutOfMemory,
};

pub const Geometry = struct {
    layers: u32,
    hc_count: u32,
    hidden_size: u32,
};

pub const VisitInfo = struct {
    layer: u32,
    pass: u32,
};

pub const Meta = struct {
    sha256: [32]u8 = @splat(0),
    num_passes: u32 = 0,
    core_start: u32 = 0,
    core_end: u32 = 0,
    hc_count: u32 = 0,
    hidden_size: u32 = 0,
    mixer_layers_buf: [max_mixer_layers]u32 = @splat(0),
    mixer_layers_len: usize = 0,
    mixer_source: MixerSource = .core_exit,
    s_hat_mode: SHatMode = .rms_match,
    coda_lora_layers: u32 = 0,
    loop_cd_omega: f32 = 0.0,
    loop_cd_ref: CdRef = .prev,
    loop_cd_rms_mode: CdRmsMode = .global,
    has_dflash_bridges: bool = false,
    delta_rms_match: bool = false,
    sushi_compat: bool = false,
    dtype: WeightDtype = .bfloat16,
    tensor_count: u32 = 0,

    pub fn coreLen(self: Meta) u32 {
        return self.core_end - self.core_start;
    }

    pub fn mixerLayers(self: *const Meta) []const u32 {
        return self.mixer_layers_buf[0..self.mixer_layers_len];
    }

    pub fn mixerIndexOf(self: *const Meta, lid: u32) ?usize {
        for (self.mixerLayers(), 0..) |m, idx| {
            if (m == lid) return idx;
        }
        return null;
    }

    pub fn passSlot(self: Meta, pass: usize) usize {
        std.debug.assert(pass >= 1 and self.num_passes >= 2);
        return @min(pass, self.num_passes - 1) - 1;
    }

    pub fn digest(self: Meta) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(format ++ "\x00");
        h.update(&self.sha256);
        h.update(std.mem.asBytes(&self.core_start));
        h.update(std.mem.asBytes(&self.core_end));
        h.update(std.mem.asBytes(&self.num_passes));
        h.update(std.mem.asBytes(&self.coda_lora_layers));
        h.update(@tagName(self.mixer_source));
        h.update(@tagName(self.s_hat_mode));
        h.update(@tagName(self.dtype));
        const omega: f32 = if (self.loop_cd_omega == 0.0) 0.0 else self.loop_cd_omega;
        h.update(std.mem.asBytes(&@as(u32, @bitCast(omega))));
        h.update(@tagName(self.loop_cd_ref));
        h.update(@tagName(self.loop_cd_rms_mode));
        const drm: u8 = @intFromBool(self.delta_rms_match);
        const sc: u8 = @intFromBool(self.delta_rms_match and self.sushi_compat);
        h.update(&.{ drm, sc });
        for (self.mixerLayers()) |lid| h.update(std.mem.asBytes(&lid));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

pub const WorkspaceEntry = struct {
    norm_s: []f32 = &.{},
    norm_a: []f32 = &.{},
    entry_a_t: []u16 = &.{},
    entry_b_t: []u16 = &.{},
    rank: u32 = 0,
    gs_tanh: [][]f32 = &.{},
    gm: [][]f32 = &.{},

    pub fn residentBytes(self: *const WorkspaceEntry) u64 {
        var total: u64 = (@as(u64, self.norm_s.len) + self.norm_a.len) * @sizeOf(f32);
        total += (@as(u64, self.entry_a_t.len) + self.entry_b_t.len) * @sizeOf(u16);
        for (self.gs_tanh) |g| total += @as(u64, g.len) * @sizeOf(f32);
        for (self.gm) |g| total += @as(u64, g.len) * @sizeOf(f32);
        return total;
    }

    pub fn deinit(self: *WorkspaceEntry, a: std.mem.Allocator) void {
        if (self.norm_s.len > 0) a.free(self.norm_s);
        if (self.norm_a.len > 0) a.free(self.norm_a);
        if (self.entry_a_t.len > 0) a.free(self.entry_a_t);
        if (self.entry_b_t.len > 0) a.free(self.entry_b_t);
        for (self.gs_tanh) |g| if (g.len > 0) a.free(g);
        if (self.gs_tanh.len > 0) a.free(self.gs_tanh);
        for (self.gm) |g| if (g.len > 0) a.free(g);
        if (self.gm.len > 0) a.free(self.gm);
        self.* = .{};
    }
};

pub const CrossMixer = struct {
    layer_id: u32 = 0,
    norm: []f32 = &.{},
    mix_a_t: []u16 = &.{},
    mix_b_t: []u16 = &.{},
    rank: u32 = 0,
    one_plus_dkappa: [][]f32 = &.{},
    gamma: [][]f32 = &.{},

    pub fn residentBytes(self: *const CrossMixer) u64 {
        var total: u64 = @as(u64, self.norm.len) * @sizeOf(f32);
        total += (@as(u64, self.mix_a_t.len) + self.mix_b_t.len) * @sizeOf(u16);
        for (self.one_plus_dkappa) |g| total += @as(u64, g.len) * @sizeOf(f32);
        for (self.gamma) |g| total += @as(u64, g.len) * @sizeOf(f32);
        return total;
    }

    pub fn deinit(self: *CrossMixer, a: std.mem.Allocator) void {
        if (self.norm.len > 0) a.free(self.norm);
        if (self.mix_a_t.len > 0) a.free(self.mix_a_t);
        if (self.mix_b_t.len > 0) a.free(self.mix_b_t);
        for (self.one_plus_dkappa) |g| if (g.len > 0) a.free(g);
        if (self.one_plus_dkappa.len > 0) a.free(self.one_plus_dkappa);
        for (self.gamma) |g| if (g.len > 0) a.free(g);
        if (self.gamma.len > 0) a.free(self.gamma);
        self.* = .{};
    }
};

pub const LoadedHost = struct {
    allocator: std.mem.Allocator,
    meta: Meta,
    entry: WorkspaceEntry = .{},
    mixers: []CrossMixer = &.{},

    pub fn deinit(self: *LoadedHost) void {
        self.entry.deinit(self.allocator);
        for (self.mixers) |*m| m.deinit(self.allocator);
        if (self.mixers.len > 0) self.allocator.free(self.mixers);
        self.* = undefined;
    }

    pub fn mixerFor(self: *const LoadedHost, lid: u32) ?*const CrossMixer {
        const idx = self.meta.mixerIndexOf(lid) orelse return null;
        return &self.mixers[idx];
    }

    pub fn residentBytes(self: *const LoadedHost) u64 {
        var total = self.entry.residentBytes();
        for (self.mixers) |*m| total += m.residentBytes();
        return total;
    }

    /// Exact GPU byte footprint once uploaded to `LoopRuntime` (every array stored in F32).
    pub fn gpuResidentBytes(self: *const LoadedHost) u64 {
        var elems: u64 = self.entry.norm_s.len + self.entry.norm_a.len + self.entry.entry_a_t.len + self.entry.entry_b_t.len;
        for (self.entry.gs_tanh) |g| elems += g.len;
        for (self.entry.gm) |g| elems += g.len;
        for (self.mixers) |*m| {
            elems += m.norm.len + m.mix_a_t.len + m.mix_b_t.len;
            for (m.one_plus_dkappa) |g| elems += g.len;
            for (m.gamma) |g| elems += g.len;
        }
        return elems * @sizeOf(f32);
    }

    pub fn digest(self: *const LoadedHost) u64 {
        return self.meta.digest();
    }

    pub fn digestAt(self: *const LoadedHost, depth: u32) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        const base = self.digest();
        h.update(std.mem.asBytes(&base));
        h.update(std.mem.asBytes(&depth));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

pub fn parseManifest(a: std.mem.Allocator, json_bytes: []const u8, geom: Geometry) Error!Meta {
    if (json_bytes.len > max_manifest_bytes) return error.LoopManifestTooLarge;
    const p = std.json.parseFromSlice(std.json.Value, a, json_bytes, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopManifestInvalid,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoopManifestInvalid;
    const o = p.value.object;

    const fmt_v = o.get("format") orelse return error.LoopManifestInvalid;
    if (fmt_v != .string) return error.LoopManifestInvalid;
    if (!std.mem.eql(u8, fmt_v.string, format)) return error.LoopFormatUnsupported;

    const sha_v = o.get("sha256") orelse return error.LoopManifestInvalid;
    if (sha_v != .string or sha_v.string.len != 64) return error.LoopManifestInvalid;
    var sha: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&sha, sha_v.string) catch return error.LoopManifestInvalid;

    const np_v = o.get("num_passes") orelse return error.LoopManifestInvalid;
    if (np_v != .integer) return error.LoopManifestInvalid;
    if (np_v.integer < 1 or np_v.integer > max_depth) return error.LoopDepthInvalid;
    const num_passes: u32 = @intCast(np_v.integer);

    const core_start = jsonU32(o.get("core_start")) orelse return error.LoopManifestInvalid;
    const core_end = jsonU32(o.get("core_end")) orelse return error.LoopManifestInvalid;
    if (core_start >= core_end or core_end > geom.layers) return error.LoopBoundsInvalid;

    const hc_count = jsonU32(o.get("hc_count")) orelse return error.LoopManifestInvalid;
    const hidden_size = jsonU32(o.get("hidden_size")) orelse return error.LoopManifestInvalid;
    if (hc_count == 0 or hidden_size == 0) return error.LoopManifestInvalid;
    if (hc_count != geom.hc_count or hidden_size != geom.hidden_size) return error.LoopGeometryMismatch;

    var mixer_buf: [max_mixer_layers]u32 = @splat(0);
    var mixer_len: usize = 0;
    const ml_v = o.get("mixer_layers") orelse return error.LoopManifestInvalid;
    if (ml_v != .array or ml_v.array.items.len > max_mixer_layers) return error.LoopManifestInvalid;
    for (ml_v.array.items) |item| {
        const lid = jsonU32(item) orelse return error.LoopManifestInvalid;
        if (lid < core_start or lid >= core_end) return error.LoopBoundsInvalid;
        for (mixer_buf[0..mixer_len]) |prev| {
            if (prev == lid) return error.LoopBoundsInvalid;
        }
        mixer_buf[mixer_len] = lid;
        mixer_len += 1;
    }

    const ms_v = o.get("mixer_source") orelse return error.LoopManifestInvalid;
    if (ms_v != .string) return error.LoopManifestInvalid;
    const mixer_source = std.meta.stringToEnum(MixerSource, ms_v.string) orelse return error.LoopManifestInvalid;

    const sh_v = o.get("s_hat_mode") orelse return error.LoopManifestInvalid;
    if (sh_v != .string) return error.LoopManifestInvalid;
    const s_hat_mode = std.meta.stringToEnum(SHatMode, sh_v.string) orelse return error.LoopManifestInvalid;

    const coda_lora_layers = jsonU32(o.get("coda_lora_layers")) orelse return error.LoopManifestInvalid;
    if (coda_lora_layers > 0) return error.LoopLoraUnsupportedInV1;

    var cd_omega: f32 = 0.0;
    if (o.get("loop_cd_omega")) |ov| {
        const f = jsonF64(ov) orelse return error.LoopManifestInvalid;
        if (!std.math.isFinite(f) or f < 0) return error.LoopManifestInvalid;
        const w: f32 = @floatCast(f);
        if (!std.math.isFinite(w) or w < 0) return error.LoopManifestInvalid;
        cd_omega = w;
    }

    var cd_ref: CdRef = .prev;
    if (o.get("loop_cd_ref")) |rv| {
        if (rv != .string) return error.LoopManifestInvalid;
        cd_ref = std.meta.stringToEnum(CdRef, rv.string) orelse return error.LoopManifestInvalid;
    }

    var cd_rms_mode: CdRmsMode = .global;
    if (o.get("loop_cd_rms_mode")) |mv| {
        if (mv != .string) return error.LoopManifestInvalid;
        cd_rms_mode = std.meta.stringToEnum(CdRmsMode, mv.string) orelse return error.LoopManifestInvalid;
    }

    const has_dflash_bridges = try optionalBool(o, "has_dflash_bridges");
    const delta_rms_match = try optionalBool(o, "delta_rms_match");
    const sushi_compat = try optionalBool(o, "sushi_compat");

    inline for (.{ "strip_zero_loras", "loop_cd_rms_match" }) |opt_bool_key| {
        _ = try optionalBool(o, opt_bool_key);
    }
    inline for (.{ "max_trained_passes", "gate_lora_rank", "coda_gate_lora_rank" }) |opt_u32_key| {
        if (o.get(opt_u32_key)) |uv| {
            if (jsonU32(uv) == null) return error.LoopManifestInvalid;
        }
    }
    inline for (.{ "source_ckpt", "source_schema" }) |opt_str_key| {
        if (o.get(opt_str_key)) |sv| {
            if (sv != .string) return error.LoopManifestInvalid;
        }
    }

    const dt_v = o.get("dtype") orelse return error.LoopManifestInvalid;
    if (dt_v != .string) return error.LoopManifestInvalid;
    const dtype = std.meta.stringToEnum(WeightDtype, dt_v.string) orelse return error.LoopManifestInvalid;

    const tensor_count = jsonU32(o.get("tensor_count")) orelse return error.LoopManifestInvalid;
    if (tensor_count == 0) return error.LoopManifestInvalid;

    return .{
        .sha256 = sha,
        .num_passes = num_passes,
        .core_start = core_start,
        .core_end = core_end,
        .hc_count = hc_count,
        .hidden_size = hidden_size,
        .mixer_layers_buf = mixer_buf,
        .mixer_layers_len = mixer_len,
        .mixer_source = mixer_source,
        .s_hat_mode = s_hat_mode,
        .coda_lora_layers = coda_lora_layers,
        .loop_cd_omega = cd_omega,
        .loop_cd_ref = cd_ref,
        .loop_cd_rms_mode = cd_rms_mode,
        .has_dflash_bridges = has_dflash_bridges,
        .delta_rms_match = delta_rms_match,
        .sushi_compat = sushi_compat,
        .dtype = dtype,
        .tensor_count = tensor_count,
    };
}

pub fn totalVisits(meta: Meta, n_layers: u32, depth: u32) Error!u32 {
    if (depth < 1 or depth > max_depth or depth > meta.num_passes) return error.LoopDepthInvalid;
    const visits: u32 = if (depth <= 1) n_layers else blk: {
        const core_len = meta.coreLen();
        const extra = std.math.mul(u32, depth - 1, core_len) catch return error.LoopVisitsExceedLimit;
        break :blk std.math.add(u32, n_layers, extra) catch return error.LoopVisitsExceedLimit;
    };
    if (visits > max_visits) return error.LoopVisitsExceedLimit;
    return visits;
}

pub fn visitInfo(meta: Meta, n_layers: u32, depth: u32, visit_idx: u32) VisitInfo {
    if (depth <= 1) {
        std.debug.assert(visit_idx < n_layers);
        return .{ .layer = visit_idx, .pass = 0 };
    }
    const core_len = meta.coreLen();
    std.debug.assert(visit_idx < n_layers + (depth - 1) * core_len);
    if (visit_idx < meta.core_start) return .{ .layer = visit_idx, .pass = 0 };
    const core_visits = depth * core_len;
    if (visit_idx < meta.core_start + core_visits) {
        const rel = visit_idx - meta.core_start;
        return .{ .layer = meta.core_start + (rel % core_len), .pass = rel / core_len };
    }
    return .{ .layer = visit_idx - (depth - 1) * core_len, .pass = 0 };
}

pub fn parseWeightsHost(a: std.mem.Allocator, meta: Meta, payload: []const u8, geom: Geometry) Error!LoadedHost {
    if (meta.core_start >= meta.core_end or meta.core_end > geom.layers) return error.LoopBoundsInvalid;
    if (meta.hc_count != geom.hc_count or meta.hidden_size != geom.hidden_size) return error.LoopGeometryMismatch;
    if (meta.num_passes < 1 or meta.num_passes > max_depth) return error.LoopDepthInvalid;
    if (meta.coda_lora_layers > 0) return error.LoopLoraUnsupportedInV1;
    if (payload.len > max_weights_bytes) return error.LoopWeightsTooLarge;

    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    if (!std.mem.eql(u8, &sha, &meta.sha256)) return error.LoopSha256Mismatch;

    if (payload.len < 8) return error.LoopHeaderInvalid;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn == 0 or hn > max_header_bytes or hn > payload.len - 8) return error.LoopHeaderInvalid;
    const data_start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, a, payload[8..data_start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopHeaderInvalid,
    };
    defer hp.deinit();
    if (hp.value != .object) return error.LoopHeaderInvalid;
    const hdr_obj = hp.value.object;
    if (hdr_obj.get("__metadata__")) |md| {
        if (md != .object and md != .null) return error.LoopHeaderInvalid;
    }
    const actual_count = hdr_obj.count() - @as(usize, if (hdr_obj.contains("__metadata__")) 1 else 0);

    const data = payload[data_start..];
    const pass_slots: usize = meta.num_passes - 1;
    const hc: usize = meta.hc_count;
    const dim: usize = meta.hidden_size;
    const hc_d = std.math.mul(usize, hc, dim) catch return error.LoopShapeMismatch;
    const two_hc_d = std.math.mul(usize, 2, hc_d) catch return error.LoopShapeMismatch;

    var out: LoadedHost = .{ .allocator = a, .meta = meta };
    errdefer out.deinit();

    if (pass_slots > 0) {
        out.entry.gs_tanh = try a.alloc([]f32, pass_slots);
        @memset(out.entry.gs_tanh, &.{});
        out.entry.gm = try a.alloc([]f32, pass_slots);
        @memset(out.entry.gm, &.{});
    }

    const entry_gm_tanh = try a.alloc([]f32, pass_slots);
    @memset(entry_gm_tanh, &.{});
    defer {
        for (entry_gm_tanh) |g| if (g.len > 0) a.free(g);
        a.free(entry_gm_tanh);
    }

    var mix_dk_tanh: [][]f32 = &.{};
    var mix_gamma_tanh: [][]f32 = &.{};
    defer {
        for (mix_dk_tanh) |g| if (g.len > 0) a.free(g);
        if (mix_dk_tanh.len > 0) a.free(mix_dk_tanh);
        for (mix_gamma_tanh) |g| if (g.len > 0) a.free(g);
        if (mix_gamma_tanh.len > 0) a.free(mix_gamma_tanh);
    }

    if (meta.mixer_layers_len > 0) {
        const mix_slots = std.math.mul(usize, meta.mixer_layers_len, pass_slots) catch return error.LoopShapeMismatch;
        if (mix_slots > 0) {
            mix_dk_tanh = try a.alloc([]f32, mix_slots);
            @memset(mix_dk_tanh, &.{});
            mix_gamma_tanh = try a.alloc([]f32, mix_slots);
            @memset(mix_gamma_tanh, &.{});
        }
        out.mixers = try a.alloc(CrossMixer, meta.mixer_layers_len);
        @memset(out.mixers, .{});
        for (out.mixers, meta.mixerLayers()) |*m, lid| {
            m.* = .{ .layer_id = lid };
            if (pass_slots > 0) {
                m.one_plus_dkappa = try a.alloc([]f32, pass_slots);
                @memset(m.one_plus_dkappa, &.{});
                m.gamma = try a.alloc([]f32, pass_slots);
                @memset(m.gamma, &.{});
            }
        }
    }

    var it = hdr_obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        const hdr = try parseTensorHeader(kv.value_ptr.*, data.len);

        if (isLoraKey(key)) return error.LoopLoraUnsupportedInV1;
        if (std.mem.startsWith(u8, key, "dflash_bridges.")) return error.LoopKeyUnexpected;

        if (std.mem.eql(u8, key, "workspace_entry.norm_s.weight")) {
            if (out.entry.norm_s.len > 0) return error.LoopKeyUnexpected;
            out.entry.norm_s = try readF32Tensor(a, hdr, data, hc, dim);
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.norm_a.weight")) {
            if (out.entry.norm_a.len > 0) return error.LoopKeyUnexpected;
            out.entry.norm_a = try readF32Tensor(a, hdr, data, hc, dim);
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.entry_a_t")) {
            if (out.entry.entry_a_t.len > 0) return error.LoopKeyUnexpected;
            const t = try readRank2WordTensor(a, hdr, data, meta.dtype);
            errdefer a.free(t.words);
            if (t.d0 != two_hc_d or t.d1 == 0 or t.d1 > std.math.maxInt(u32)) return error.LoopShapeMismatch;
            if (out.entry.rank != 0 and out.entry.rank != t.d1) return error.LoopShapeMismatch;
            out.entry.rank = @intCast(t.d1);
            out.entry.entry_a_t = t.words;
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.entry_b_t")) {
            if (out.entry.entry_b_t.len > 0) return error.LoopKeyUnexpected;
            const t = try readRank2WordTensor(a, hdr, data, meta.dtype);
            errdefer a.free(t.words);
            if (t.d1 != hc_d or t.d0 == 0 or t.d0 > std.math.maxInt(u32)) return error.LoopShapeMismatch;
            if (out.entry.rank != 0 and out.entry.rank != t.d0) return error.LoopShapeMismatch;
            out.entry.rank = @intCast(t.d0);
            out.entry.entry_b_t = t.words;
            continue;
        }

        if (std.mem.startsWith(u8, key, "mixer.")) {
            const rest = key["mixer.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.LoopKeyUnexpected;
            const lid = parseUintDec(rest[0..dot]) orelse return error.LoopKeyUnexpected;
            const midx = meta.mixerIndexOf(lid) orelse return error.LoopKeyUnexpected;
            const m = &out.mixers[midx];
            const field = rest[dot + 1 ..];
            if (std.mem.eql(u8, field, "norm.weight")) {
                if (m.norm.len > 0) return error.LoopKeyUnexpected;
                m.norm = try readF32Tensor(a, hdr, data, hc, dim);
            } else if (std.mem.eql(u8, field, "mix_a_t")) {
                if (m.mix_a_t.len > 0) return error.LoopKeyUnexpected;
                const t = try readRank2WordTensor(a, hdr, data, meta.dtype);
                errdefer a.free(t.words);
                if (t.d0 != hc_d or t.d1 == 0 or t.d1 > std.math.maxInt(u32)) return error.LoopShapeMismatch;
                if (m.rank != 0 and m.rank != t.d1) return error.LoopShapeMismatch;
                m.rank = @intCast(t.d1);
                m.mix_a_t = t.words;
            } else if (std.mem.eql(u8, field, "mix_b_t")) {
                if (m.mix_b_t.len > 0) return error.LoopKeyUnexpected;
                const t = try readRank2WordTensor(a, hdr, data, meta.dtype);
                errdefer a.free(t.words);
                if (t.d1 != hc_d or t.d0 == 0 or t.d0 > std.math.maxInt(u32)) return error.LoopShapeMismatch;
                if (m.rank != 0 and m.rank != t.d0) return error.LoopShapeMismatch;
                m.rank = @intCast(t.d0);
                m.mix_b_t = t.words;
            } else return error.LoopKeyUnexpected;
            continue;
        }

        if (std.mem.startsWith(u8, key, "pass.")) {
            const after_pass = key["pass.".len..];
            const dot1 = std.mem.indexOfScalar(u8, after_pass, '.') orelse return error.LoopKeyUnexpected;
            const p_num = parseUintDec(after_pass[0..dot1]) orelse return error.LoopKeyUnexpected;
            if (p_num < 1 or p_num >= meta.num_passes) return error.LoopKeyUnexpected;
            const p_slot: usize = p_num - 1;
            const rest = after_pass[dot1 + 1 ..];

            if (std.mem.eql(u8, rest, "workspace_entry.gs_tanh")) {
                if (out.entry.gs_tanh[p_slot].len > 0) return error.LoopKeyUnexpected;
                out.entry.gs_tanh[p_slot] = try readF32Tensor(a, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.eql(u8, rest, "workspace_entry.gm")) {
                if (out.entry.gm[p_slot].len > 0) return error.LoopKeyUnexpected;
                out.entry.gm[p_slot] = try readF32Tensor(a, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.eql(u8, rest, "workspace_entry.gm_tanh")) {
                if (!meta.delta_rms_match or entry_gm_tanh[p_slot].len > 0) return error.LoopKeyUnexpected;
                entry_gm_tanh[p_slot] = try readF32Tensor(a, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.startsWith(u8, rest, "mixer.")) {
                const mrest = rest["mixer.".len..];
                const mdot = std.mem.indexOfScalar(u8, mrest, '.') orelse return error.LoopKeyUnexpected;
                const lid = parseUintDec(mrest[0..mdot]) orelse return error.LoopKeyUnexpected;
                const midx = meta.mixerIndexOf(lid) orelse return error.LoopKeyUnexpected;
                const m = &out.mixers[midx];
                const mslot = midx * pass_slots + p_slot;
                const field = mrest[mdot + 1 ..];
                if (std.mem.eql(u8, field, "one_plus_dkappa")) {
                    if (m.one_plus_dkappa[p_slot].len > 0) return error.LoopKeyUnexpected;
                    m.one_plus_dkappa[p_slot] = try readF32Tensor(a, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "one_plus_dkappa_tanh")) {
                    if (!meta.delta_rms_match or mix_dk_tanh[mslot].len > 0) return error.LoopKeyUnexpected;
                    mix_dk_tanh[mslot] = try readF32Tensor(a, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "gamma")) {
                    if (m.gamma[p_slot].len > 0) return error.LoopKeyUnexpected;
                    m.gamma[p_slot] = try readF32Tensor(a, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "gamma_tanh")) {
                    if (!meta.delta_rms_match or mix_gamma_tanh[mslot].len > 0) return error.LoopKeyUnexpected;
                    mix_gamma_tanh[mslot] = try readF32Tensor(a, hdr, data, hc, dim);
                } else return error.LoopKeyUnexpected;
                continue;
            }
        }

        return error.LoopKeyUnexpected;
    }

    if (out.entry.norm_s.len == 0 or out.entry.norm_a.len == 0 or
        out.entry.entry_a_t.len == 0 or out.entry.entry_b_t.len == 0 or out.entry.rank == 0)
    {
        return error.LoopTensorMissing;
    }
    for (0..pass_slots) |ps| {
        if (out.entry.gs_tanh[ps].len == 0) return error.LoopTensorMissing;
        try resolveBoundedGate(a, &out.entry.gm[ps], &entry_gm_tanh[ps], meta.delta_rms_match, meta.sushi_compat, false);
    }
    for (out.mixers, 0..) |*m, midx| {
        if (m.norm.len == 0 or m.mix_a_t.len == 0 or m.mix_b_t.len == 0 or m.rank == 0) return error.LoopTensorMissing;
        for (0..pass_slots) |ps| {
            const mslot = midx * pass_slots + ps;
            try resolveBoundedGate(a, &m.one_plus_dkappa[ps], &mix_dk_tanh[mslot], meta.delta_rms_match, meta.sushi_compat, true);
            try resolveBoundedGate(a, &m.gamma[ps], &mix_gamma_tanh[mslot], meta.delta_rms_match, meta.sushi_compat, false);
        }
    }

    if (actual_count != meta.tensor_count) return error.LoopHeaderInvalid;
    return out;
}

pub fn loadManifestHost(io: std.Io, a: std.mem.Allocator, dir_path: []const u8, geom: Geometry) !Meta {
    var d = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer d.close(io);
    const raw_json = try readBoundedFile(io, a, d, manifest_filename, max_manifest_bytes, error.LoopManifestTooLarge, error.LoopManifestInvalid);
    defer a.free(raw_json);
    return try parseManifest(a, raw_json, geom);
}

pub fn loadSidecarHost(io: std.Io, a: std.mem.Allocator, dir_path: []const u8, geom: Geometry) !LoadedHost {
    var d = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer d.close(io);

    const raw_json = try readBoundedFile(io, a, d, manifest_filename, max_manifest_bytes, error.LoopManifestTooLarge, error.LoopManifestInvalid);
    defer a.free(raw_json);
    const meta = try parseManifest(a, raw_json, geom);

    const payload = try readBoundedFile(io, a, d, weights_filename, max_weights_bytes, error.LoopWeightsTooLarge, error.LoopHeaderInvalid);
    defer a.free(payload);

    return try parseWeightsHost(a, meta, payload, geom);
}

pub fn loadManifestFromPackDir(a: std.mem.Allocator, dir: *const abi_common.PackDir, geom: Geometry) Error!Meta {
    const raw_json = try readPackFile(a, dir, "loop/" ++ manifest_filename, max_manifest_bytes, error.LoopManifestTooLarge, error.LoopManifestInvalid);
    defer a.free(raw_json);
    return try parseManifest(a, raw_json, geom);
}

pub fn loadSidecarFromPackDir(a: std.mem.Allocator, dir: *const abi_common.PackDir, geom: Geometry) Error!LoadedHost {
    const meta = try loadManifestFromPackDir(a, dir, geom);
    const payload = try readPackFile(a, dir, "loop/" ++ weights_filename, max_weights_bytes, error.LoopWeightsTooLarge, error.LoopHeaderInvalid);
    defer a.free(payload);
    return try parseWeightsHost(a, meta, payload, geom);
}

fn readPackFile(
    a: std.mem.Allocator,
    dir: *const abi_common.PackDir,
    rel: []const u8,
    max_bytes: usize,
    too_large_err: Error,
    not_file_err: Error,
) Error![]u8 {
    if (!dir.has(rel)) return not_file_err;
    const sz_u64 = dir.fileBytes(rel);
    if (sz_u64 == 0) return not_file_err;
    if (sz_u64 > max_bytes) return too_large_err;
    const size: usize = @intCast(sz_u64);
    const buf = try a.alloc(u8, size);
    errdefer a.free(buf);
    var why: abi_common.Verdict = .{};
    const got = dir.readFile(rel, buf, &why) orelse return if (why.code == .too_large) too_large_err else not_file_err;
    if (got.len != size) {
        const dup = try a.dupe(u8, got);
        a.free(buf);
        return dup;
    }
    return buf;
}

fn readBoundedFile(
    io: std.Io,
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    filename: []const u8,
    max_bytes: usize,
    too_large_err: Error,
    not_file_err: Error,
) ![]u8 {
    const f = try dir.openFile(io, filename, .{});
    defer f.close(io);
    const st = try f.stat(io);
    if (st.kind != .file) return not_file_err;
    if (st.size > max_bytes) return too_large_err;
    const size: usize = @intCast(st.size);
    const buf = try a.alloc(u8, size);
    errdefer a.free(buf);
    const got = try f.readPositionalAll(io, buf, 0);
    if (got != size) return not_file_err;
    return buf;
}

fn resolveBoundedGate(
    a: std.mem.Allocator,
    raw_slot: *[]f32,
    tanh_slot: *[]f32,
    delta_rms_match: bool,
    sushi_compat: bool,
    comptime is_dkappa: bool,
) Error!void {
    if (!delta_rms_match) {
        if (raw_slot.len == 0) return error.LoopTensorMissing;
        return;
    }
    if (tanh_slot.len > 0) {
        if (raw_slot.len > 0) a.free(raw_slot.*);
        raw_slot.* = tanh_slot.*;
        tanh_slot.* = &.{};
        return;
    }
    if (raw_slot.len == 0) return error.LoopTensorMissing;
    if (!sushi_compat) {
        for (raw_slot.*) |*v| {
            v.* = if (is_dkappa) 1.0 + std.math.tanh(v.* - 1.0) else std.math.tanh(v.*);
        }
    }
}

fn jsonU32(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

fn jsonF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn optionalBool(o: std.json.ObjectMap, key: []const u8) Error!bool {
    const v = o.get(key) orelse return false;
    if (v != .bool) return error.LoopManifestInvalid;
    return v.bool;
}

fn parseUintDec(s: []const u8) ?u32 {
    if (s.len == 0) return null;
    if (s.len > 1 and s[0] == '0') return null;
    for (s) |c| if (c < '0' or c > '9') return null;
    return std.fmt.parseInt(u32, s, 10) catch null;
}

const lora_target_suffixes = [_][]const u8{
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate.lora_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
};

fn isLoraKey(key: []const u8) bool {
    var rest = key;
    if (std.mem.startsWith(u8, rest, "pass.")) {
        rest = rest["pass.".len..];
        const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
        if (parseUintDec(rest[0..dot1]) == null) return false;
        rest = rest[dot1 + 1 ..];
    } else if (std.mem.startsWith(u8, rest, "coda.")) {
        rest = rest["coda.".len..];
    } else return false;

    if (!std.mem.startsWith(u8, rest, "layers.")) return false;
    rest = rest["layers.".len..];
    const dot2 = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    if (parseUintDec(rest[0..dot2]) == null) return false;
    rest = rest[dot2 + 1 ..];

    const target_str = if (std.mem.endsWith(u8, rest, ".a_t"))
        rest[0 .. rest.len - ".a_t".len]
    else if (std.mem.endsWith(u8, rest, ".b_eff_t"))
        rest[0 .. rest.len - ".b_eff_t".len]
    else
        return false;

    for (lora_target_suffixes) |sfx| {
        if (std.mem.eql(u8, target_str, sfx)) return true;
    }
    return false;
}

const TensorHeader = struct {
    dtype: []const u8,
    shape: [4]usize = @splat(0),
    ndim: usize = 0,
    start: usize,
    end: usize,
};

fn parseTensorHeader(val: std.json.Value, data_len: u64) Error!TensorHeader {
    if (val != .object) return error.LoopHeaderInvalid;
    const o = val.object;
    const dt_v = o.get("dtype") orelse return error.LoopHeaderInvalid;
    if (dt_v != .string) return error.LoopHeaderInvalid;
    const sh_v = o.get("shape") orelse return error.LoopHeaderInvalid;
    if (sh_v != .array or sh_v.array.items.len == 0 or sh_v.array.items.len > 4) return error.LoopShapeMismatch;
    var shape: [4]usize = @splat(0);
    var elems: usize = 1;
    for (sh_v.array.items, 0..) |dim_v, i| {
        if (dim_v != .integer or dim_v.integer <= 0) return error.LoopShapeMismatch;
        const dim = std.math.cast(usize, dim_v.integer) orelse return error.LoopHeaderInvalid;
        shape[i] = dim;
        elems = std.math.mul(usize, elems, dim) catch return error.LoopHeaderInvalid;
    }
    const off_v = o.get("data_offsets") orelse return error.LoopHeaderInvalid;
    if (off_v != .array or off_v.array.items.len != 2) return error.LoopHeaderInvalid;
    if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.LoopHeaderInvalid;
    if (off_v.array.items[0].integer < 0 or off_v.array.items[1].integer < 0) return error.LoopHeaderInvalid;
    const start_u64 = std.math.cast(u64, off_v.array.items[0].integer) orelse return error.LoopHeaderInvalid;
    const end_u64 = std.math.cast(u64, off_v.array.items[1].integer) orelse return error.LoopHeaderInvalid;
    if (start_u64 > end_u64 or end_u64 > data_len) return error.LoopHeaderInvalid;
    const elem_bytes: usize = if (std.mem.eql(u8, dt_v.string, "F32"))
        4
    else if (std.mem.eql(u8, dt_v.string, "BF16") or std.mem.eql(u8, dt_v.string, "F16"))
        2
    else if (std.mem.eql(u8, dt_v.string, "U8") or std.mem.eql(u8, dt_v.string, "I8"))
        1
    else if (std.mem.eql(u8, dt_v.string, "I32") or std.mem.eql(u8, dt_v.string, "U32"))
        4
    else if (std.mem.eql(u8, dt_v.string, "I64") or std.mem.eql(u8, dt_v.string, "U64") or std.mem.eql(u8, dt_v.string, "F64"))
        8
    else
        return error.LoopShapeMismatch;
    const expected_bytes = std.math.mul(usize, elems, elem_bytes) catch return error.LoopHeaderInvalid;
    const span = std.math.cast(usize, end_u64 - start_u64) orelse return error.LoopHeaderInvalid;
    if (span != expected_bytes) return error.LoopHeaderInvalid;
    return .{
        .dtype = dt_v.string,
        .shape = shape,
        .ndim = sh_v.array.items.len,
        .start = std.math.cast(usize, start_u64) orelse return error.LoopHeaderInvalid,
        .end = std.math.cast(usize, end_u64) orelse return error.LoopHeaderInvalid,
    };
}

fn readF32Tensor(a: std.mem.Allocator, hdr: TensorHeader, data: []const u8, exp0: usize, exp1: usize) Error![]f32 {
    if (!std.mem.eql(u8, hdr.dtype, "F32")) return error.LoopShapeMismatch;
    if (hdr.ndim != 2 or hdr.shape[0] != exp0 or hdr.shape[1] != exp1) return error.LoopShapeMismatch;
    const n = std.math.mul(usize, exp0, exp1) catch return error.LoopShapeMismatch;
    const bytes = data[hdr.start..hdr.end];
    if (bytes.len != n * 4) return error.LoopShapeMismatch;
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    for (out, 0..) |*dst, i| {
        const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        const f: f32 = @bitCast(bits);
        if (!std.math.isFinite(f)) return error.LoopNonFinite;
        dst.* = f;
    }
    return out;
}

fn readWordTensor(a: std.mem.Allocator, hdr: TensorHeader, data: []const u8, wdt: WeightDtype, exp0: usize, exp1: usize) Error![]u16 {
    if (!std.mem.eql(u8, hdr.dtype, wdt.safetensorsTag())) return error.LoopShapeMismatch;
    if (hdr.ndim != 2 or hdr.shape[0] != exp0 or hdr.shape[1] != exp1) return error.LoopShapeMismatch;
    const n = std.math.mul(usize, exp0, exp1) catch return error.LoopShapeMismatch;
    const bytes = data[hdr.start..hdr.end];
    if (bytes.len != n * 2) return error.LoopShapeMismatch;
    const out = try a.alloc(u16, n);
    errdefer a.free(out);
    for (out, 0..) |*dst, i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        if (!wdt.isFiniteWord(bits)) return error.LoopNonFinite;
        dst.* = bits;
    }
    return out;
}

fn readRank2WordTensor(a: std.mem.Allocator, hdr: TensorHeader, data: []const u8, wdt: WeightDtype) Error!struct { d0: usize, d1: usize, words: []u16 } {
    if (!std.mem.eql(u8, hdr.dtype, wdt.safetensorsTag())) return error.LoopShapeMismatch;
    if (hdr.ndim != 2 or hdr.shape[0] == 0 or hdr.shape[1] == 0) return error.LoopShapeMismatch;
    const words = try readWordTensor(a, hdr, data, wdt, hdr.shape[0], hdr.shape[1]);
    return .{ .d0 = hdr.shape[0], .d1 = hdr.shape[1], .words = words };
}

// ── Tests ──

const testing = std.testing;

const TestTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

fn buildSafetensors(a: std.mem.Allocator, tensors: []const TestTensor) ![]u8 {
    return buildSafetensorsWithMeta(a, tensors, null);
}

fn buildSafetensorsWithMeta(a: std.mem.Allocator, tensors: []const TestTensor, metadata_json: ?[]const u8) ![]u8 {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var first = true;
    if (metadata_json) |md| {
        try hdr.print(a, "\"__metadata__\":{s}", .{md});
        first = false;
    }
    var offset: usize = 0;
    for (tensors) |t| {
        if (!first) try hdr.append(a, ',');
        first = false;
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, j| {
            if (j > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + t.bytes.len });
        offset += t.bytes.len;
    }
    try hdr.append(a, '}');

    const total = 8 + hdr.items.len + offset;
    const out = try a.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var pos: usize = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(out[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    return out;
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate(bits >> 16);
}

fn f32Bytes(a: std.mem.Allocator, n: usize, val: f32) ![]u8 {
    const out = try a.alloc(u8, n * 4);
    const bits: u32 = @bitCast(val);
    for (0..n) |i| std.mem.writeInt(u32, out[i * 4 ..][0..4], bits, .little);
    return out;
}

fn wordBytes(a: std.mem.Allocator, n: usize, w: u16) ![]u8 {
    const out = try a.alloc(u8, n * 2);
    for (0..n) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], w, .little);
    return out;
}

fn testGeom() Geometry {
    return .{
        .layers = 40,
        .hc_count = 4,
        .hidden_size = 8,
    };
}

const SyntheticBundleOpts = struct {
    num_passes: u32 = 3,
    core_start: u32 = 12,
    core_end: u32 = 28,
    mixer_layers: []const u32 = &.{ 15, 19, 23, 27 },
    mixer_source: MixerSource = .core_exit,
    s_hat_mode: SHatMode = .rms_match,
    delta_rms_match: bool = true,
    sushi_compat: bool = false,
    emit_raw: bool = true,
    emit_tanh: bool = true,
    tanh_first: bool = false,
    coda_lora_layers: u32 = 0,
    loop_cd_omega: f32 = 0.0,
    loop_cd_ref: CdRef = .first,
    loop_cd_rms_mode: CdRmsMode = .per_stream,
    wdt: WeightDtype = .bfloat16,
    metadata_json: ?[]const u8 = null,
    extra_tensor: ?TestTensor = null,
    omit_tensor: ?[]const u8 = null,
    override_tensor: ?TestTensor = null,
};

fn makeSyntheticBundle(a: std.mem.Allocator, geom: Geometry, opts: SyntheticBundleOpts) !struct { json: []u8, st: []u8 } {
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| a.free(s);
        owned_names.deinit(a);
    }
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| a.free(b);
        owned_bufs.deinit(a);
    }
    var owned_shapes = std.ArrayList([2]usize).empty;
    defer owned_shapes.deinit(a);
    var tensors = std.ArrayList(TestTensor).empty;
    defer tensors.deinit(a);

    const addF32 = struct {
        fn f(
            alloc: std.mem.Allocator,
            names: *std.ArrayList([]u8),
            bufs: *std.ArrayList([]u8),
            shapes: *std.ArrayList([2]usize),
            ts: *std.ArrayList(TestTensor),
            o: SyntheticBundleOpts,
            name: []const u8,
            d0: usize,
            d1: usize,
            v: f32,
        ) !void {
            if (o.omit_tensor) |om| if (std.mem.eql(u8, om, name)) return;
            if (o.override_tensor) |ov| if (std.mem.eql(u8, ov.name, name)) {
                try ts.append(alloc, ov);
                return;
            };
            const n = try alloc.dupe(u8, name);
            try names.append(alloc, n);
            const b = try f32Bytes(alloc, d0 * d1, v);
            try bufs.append(alloc, b);
            try shapes.append(alloc, .{ d0, d1 });
            try ts.append(alloc, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const addW = struct {
        fn f(
            alloc: std.mem.Allocator,
            names: *std.ArrayList([]u8),
            bufs: *std.ArrayList([]u8),
            shapes: *std.ArrayList([2]usize),
            ts: *std.ArrayList(TestTensor),
            o: SyntheticBundleOpts,
            name: []const u8,
            d0: usize,
            d1: usize,
            w: u16,
        ) !void {
            if (o.omit_tensor) |om| if (std.mem.eql(u8, om, name)) return;
            if (o.override_tensor) |ov| if (std.mem.eql(u8, ov.name, name)) {
                try ts.append(alloc, ov);
                return;
            };
            const n = try alloc.dupe(u8, name);
            try names.append(alloc, n);
            const b = try wordBytes(alloc, d0 * d1, w);
            try bufs.append(alloc, b);
            try shapes.append(alloc, .{ d0, d1 });
            try ts.append(alloc, .{ .name = n, .dtype = o.wdt.safetensorsTag(), .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const hc: usize = geom.hc_count;
    const d: usize = geom.hidden_size;
    const r: usize = 4;
    const w_val: u16 = if (opts.wdt == .bfloat16) bf16FromF32(0.0625) else 0x2C00;

    try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, "workspace_entry.norm_s.weight", hc, d, 0.0);
    try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, "workspace_entry.norm_a.weight", hc, d, 0.0);
    try addW(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, "workspace_entry.entry_a_t", 2 * hc * d, r, w_val);
    try addW(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, "workspace_entry.entry_b_t", r, hc * d, w_val);

    const raw_gm: f32 = 0.5;
    const tanh_gm: f32 = std.math.tanh(raw_gm);
    const raw_gamma: f32 = -0.35;
    const tanh_gamma: f32 = std.math.tanh(raw_gamma);
    const raw_dk: f32 = 1.4;
    const tanh_dk: f32 = 1.0 + std.math.tanh(raw_dk - 1.0);

    var p: u32 = 1;
    while (p < opts.num_passes) : (p += 1) {
        var kb: [128]u8 = undefined;
        try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gs_tanh", .{p}) catch unreachable, hc, d, 0.12);
        if (opts.tanh_first and opts.emit_tanh) {
            try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm_tanh", .{p}) catch unreachable, hc, d, tanh_gm);
        }
        if (opts.emit_raw) {
            const v = if (opts.sushi_compat) tanh_gm else raw_gm;
            try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, v);
        }
        if (!opts.tanh_first and opts.emit_tanh) {
            try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm_tanh", .{p}) catch unreachable, hc, d, tanh_gm);
        }
    }

    for (opts.mixer_layers) |lid| {
        var kb: [128]u8 = undefined;
        try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "mixer.{d}.norm.weight", .{lid}) catch unreachable, hc, d, 0.0);
        try addW(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "mixer.{d}.mix_a_t", .{lid}) catch unreachable, hc * d, r, w_val);
        try addW(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "mixer.{d}.mix_b_t", .{lid}) catch unreachable, r, hc * d, w_val);
        p = 1;
        while (p < opts.num_passes) : (p += 1) {
            if (opts.tanh_first and opts.emit_tanh) {
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_dk);
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_gamma);
            }
            if (opts.emit_raw) {
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p, lid }) catch unreachable, hc, d, if (opts.sushi_compat) tanh_dk else raw_dk);
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma", .{ p, lid }) catch unreachable, hc, d, if (opts.sushi_compat) tanh_gamma else raw_gamma);
            }
            if (!opts.tanh_first and opts.emit_tanh) {
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_dk);
                try addF32(a, &owned_names, &owned_bufs, &owned_shapes, &tensors, opts, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_gamma);
            }
        }
    }

    if (opts.extra_tensor) |et| {
        try tensors.append(a, et);
    }

    // Fix up shape slices for tensors backed by owned_shapes.
    var shape_idx: usize = 0;
    for (tensors.items) |*t| {
        if (opts.override_tensor) |ov| if (std.mem.eql(u8, ov.name, t.name)) continue;
        if (opts.extra_tensor) |et| if (std.mem.eql(u8, et.name, t.name)) continue;
        t.shape = &owned_shapes.items[shape_idx];
        shape_idx += 1;
    }

    const st = try buildSafetensorsWithMeta(a, tensors.items, opts.metadata_json);
    errdefer a.free(st);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var jbuf = std.ArrayList(u8).empty;
    errdefer jbuf.deinit(a);
    try jbuf.print(a,
        \\{{"format":"{s}","source_ckpt":"ckpt_best.safetensors","source_schema":"looped_qwen4_exp_v1","sha256":"{s}","num_passes":{d},"core_start":{d},"core_end":{d},"hc_count":{d},"hidden_size":{d},"mixer_layers":[
    , .{ format, sha_hex, opts.num_passes, opts.core_start, opts.core_end, geom.hc_count, geom.hidden_size });
    for (opts.mixer_layers, 0..) |m, idx| {
        if (idx > 0) try jbuf.append(a, ',');
        try jbuf.print(a, "{d}", .{m});
    }
    try jbuf.print(a,
        \\],"mixer_source":"{s}","s_hat_mode":"{s}","delta_rms_match":{s},"sushi_compat":{s},"strip_zero_loras":true,"coda_lora_layers":{d},"loop_cd_omega":{d},"loop_cd_ref":"{s}","loop_cd_rms_mode":"{s}","has_dflash_bridges":false,"dtype":"{s}","tensor_count":{d}}}
    , .{
        @tagName(opts.mixer_source),
        @tagName(opts.s_hat_mode),
        if (opts.delta_rms_match) "true" else "false",
        if (opts.sushi_compat) "true" else "false",
        opts.coda_lora_layers,
        opts.loop_cd_omega,
        @tagName(opts.loop_cd_ref),
        @tagName(opts.loop_cd_rms_mode),
        @tagName(opts.wdt),
        tensors.items.len,
    });
    return .{ .json = try jbuf.toOwnedSlice(a), .st = st };
}

test "qwen4 loop manifest: valid v4 and sushi_compat bundles parse and map visits" {
    const a = testing.allocator;
    const io = testing.io;
    const geom = testGeom();

    // 1. mlx/default_t3 style (delta_rms_match=true, sushi_compat=false, raw + *_tanh keys).
    const b_mlx = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = false, .emit_raw = true, .emit_tanh = true });
    defer a.free(b_mlx.json);
    defer a.free(b_mlx.st);
    const m_mlx = try parseManifest(a, b_mlx.json, geom);
    try testing.expectEqual(@as(u32, 3), m_mlx.num_passes);
    try testing.expectEqual(@as(u32, 12), m_mlx.core_start);
    try testing.expectEqual(@as(u32, 28), m_mlx.core_end);
    try testing.expectEqual(@as(u32, 4), m_mlx.hc_count);
    try testing.expectEqual(@as(u32, 8), m_mlx.hidden_size);
    try testing.expectEqualSlices(u32, &.{ 15, 19, 23, 27 }, m_mlx.mixerLayers());
    try testing.expectEqual(MixerSource.core_exit, m_mlx.mixer_source);
    try testing.expectEqual(SHatMode.rms_match, m_mlx.s_hat_mode);
    try testing.expect(m_mlx.delta_rms_match);
    try testing.expect(!m_mlx.sushi_compat);
    try testing.expectEqual(@as(u32, 0), m_mlx.coda_lora_layers);

    // 2. sushi/default_t3 style (delta_rms_match=true, sushi_compat=true, pre-folded raw keys, no *_tanh).
    const b_sushi = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = true, .emit_raw = true, .emit_tanh = false });
    defer a.free(b_sushi.json);
    defer a.free(b_sushi.st);
    const m_sushi = try parseManifest(a, b_sushi.json, geom);
    try testing.expect(m_sushi.sushi_compat);
    try testing.expect(m_sushi.delta_rms_match);
    try testing.expectEqual(@as(u32, 0), m_sushi.coda_lora_layers);

    // 3. Reversed key order (*_tanh before raw) and raw-only v4 (!sushi_compat folds tanh on load) all agree.
    const b_rev = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = false, .emit_raw = true, .emit_tanh = true, .tanh_first = true });
    defer a.free(b_rev.json);
    defer a.free(b_rev.st);
    const b_raw = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = false, .emit_raw = true, .emit_tanh = false });
    defer a.free(b_raw.json);
    defer a.free(b_raw.st);

    // Disk load for both mlx and sushi bundles + float16 bundle.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "mlx_t3");
    try tmp.dir.createDirPath(io, "sushi_t3");
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx_t3/" ++ manifest_filename, .data = b_mlx.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx_t3/" ++ weights_filename, .data = b_mlx.st });
    try tmp.dir.writeFile(io, .{ .sub_path = "sushi_t3/" ++ manifest_filename, .data = b_sushi.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "sushi_t3/" ++ weights_filename, .data = b_sushi.st });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const mlx_dir = try std.fs.path.join(a, &.{ root, "mlx_t3" });
    defer a.free(mlx_dir);
    const sushi_dir = try std.fs.path.join(a, &.{ root, "sushi_t3" });
    defer a.free(sushi_dir);

    var l_mlx = try loadSidecarHost(io, a, mlx_dir, geom);
    defer l_mlx.deinit();
    var l_sushi = try loadSidecarHost(io, a, sushi_dir, geom);
    defer l_sushi.deinit();
    var l_rev = try parseWeightsHost(a, try parseManifest(a, b_rev.json, geom), b_rev.st, geom);
    defer l_rev.deinit();
    var l_raw = try parseWeightsHost(a, try parseManifest(a, b_raw.json, geom), b_raw.st, geom);
    defer l_raw.deinit();

    try testing.expectEqual(l_sushi.residentBytes(), l_mlx.residentBytes());
    try testing.expectEqual(l_sushi.residentBytes(), l_rev.residentBytes());
    try testing.expectEqual(l_sushi.residentBytes(), l_raw.residentBytes());
    try testing.expect(l_sushi.digest() != l_mlx.digest());
    try testing.expect(l_mlx.digestAt(2) != l_mlx.digestAt(3));
    for (0..2) |ps| {
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_mlx.entry.gm[ps]);
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_rev.entry.gm[ps]);
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_raw.entry.gm[ps]);
        for (l_sushi.mixers, l_mlx.mixers, l_rev.mixers, l_raw.mixers) |ms, mm, mr, mraw| {
            try testing.expectEqualSlices(f32, ms.gamma[ps], mm.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.gamma[ps], mr.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.gamma[ps], mraw.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mm.one_plus_dkappa[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mr.one_plus_dkappa[ps]);
            for (ms.one_plus_dkappa[ps], mraw.one_plus_dkappa[ps]) |av, bv| {
                try testing.expectApproxEqAbs(av, bv, 1e-6);
            }
        }
    }

    // 4. Float16 bundle and num_passes == 1 bundle.
    const b_f16 = try makeSyntheticBundle(a, geom, .{ .num_passes = 2, .delta_rms_match = false, .emit_tanh = false, .wdt = .float16 });
    defer a.free(b_f16.json);
    defer a.free(b_f16.st);
    var l_f16 = try parseWeightsHost(a, try parseManifest(a, b_f16.json, geom), b_f16.st, geom);
    defer l_f16.deinit();
    try testing.expectEqual(WeightDtype.float16, l_f16.meta.dtype);

    const b_t1 = try makeSyntheticBundle(a, geom, .{ .num_passes = 1, .delta_rms_match = false, .emit_tanh = false, .metadata_json = "{\"format\":\"pt\"}" });
    defer a.free(b_t1.json);
    defer a.free(b_t1.st);
    var l_t1 = try parseWeightsHost(a, try parseManifest(a, b_t1.json, geom), b_t1.st, geom);
    defer l_t1.deinit();

    // 5. Visit mapping: 40 layers, core=[12, 28), T=3 -> 72 visits; T=1 -> 40 visits.
    try testing.expectEqual(@as(u32, 40), try totalVisits(m_mlx, 40, 1));
    try testing.expectEqual(@as(u32, 72), try totalVisits(m_mlx, 40, 3));
    for (0..40) |v| {
        const vi = visitInfo(m_mlx, 40, 1, @intCast(v));
        try testing.expectEqual(@as(u32, @intCast(v)), vi.layer);
        try testing.expectEqual(@as(u32, 0), vi.pass);
    }
    // Prelude: 0..11 -> (v, 0)
    try testing.expectEqual(VisitInfo{ .layer = 0, .pass = 0 }, visitInfo(m_mlx, 40, 3, 0));
    try testing.expectEqual(VisitInfo{ .layer = 11, .pass = 0 }, visitInfo(m_mlx, 40, 3, 11));
    // Core pass 0: 12..27 -> (12..27, 0)
    try testing.expectEqual(VisitInfo{ .layer = 12, .pass = 0 }, visitInfo(m_mlx, 40, 3, 12));
    try testing.expectEqual(VisitInfo{ .layer = 27, .pass = 0 }, visitInfo(m_mlx, 40, 3, 27));
    // Core pass 1: 28..43 -> (12..27, 1)
    try testing.expectEqual(VisitInfo{ .layer = 12, .pass = 1 }, visitInfo(m_mlx, 40, 3, 28));
    try testing.expectEqual(VisitInfo{ .layer = 27, .pass = 1 }, visitInfo(m_mlx, 40, 3, 43));
    // Core pass 2: 44..59 -> (12..27, 2)
    try testing.expectEqual(VisitInfo{ .layer = 12, .pass = 2 }, visitInfo(m_mlx, 40, 3, 44));
    try testing.expectEqual(VisitInfo{ .layer = 27, .pass = 2 }, visitInfo(m_mlx, 40, 3, 59));
    // Coda: 60..71 -> (28..39, 0)
    try testing.expectEqual(VisitInfo{ .layer = 28, .pass = 0 }, visitInfo(m_mlx, 40, 3, 60));
    try testing.expectEqual(VisitInfo{ .layer = 39, .pass = 0 }, visitInfo(m_mlx, 40, 3, 71));
}

test "qwen4 loop manifest: hostile inputs refuse by name" {
    const a = testing.allocator;
    const io = testing.io;
    const geom = testGeom();
    const valid = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = false, .emit_raw = true, .emit_tanh = true });
    defer a.free(valid.json);
    defer a.free(valid.st);
    const valid_meta = try parseManifest(a, valid.json, geom);

    // 1. Manifest > 1 MiB -> LoopManifestTooLarge (in-memory and on disk).
    const big_json = try a.alloc(u8, max_manifest_bytes + 1);
    defer a.free(big_json);
    @memset(big_json, ' ');
    try testing.expectError(error.LoopManifestTooLarge, parseManifest(a, big_json, geom));

    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = big_json });
        try tmp.dir.writeFile(io, .{ .sub_path = weights_filename, .data = valid.st });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try testing.expectError(error.LoopManifestTooLarge, loadSidecarHost(io, a, dir_path, geom));
    }

    // 2. Invalid JSON, duplicate JSON keys (top-level and nested), missing required fields -> LoopManifestInvalid.
    try testing.expectError(error.LoopManifestInvalid, parseManifest(a, "{not json", geom));
    try testing.expectError(error.LoopManifestInvalid, parseManifest(a, "[]", geom));
    try testing.expectError(error.LoopManifestInvalid, parseManifest(a, "{\"format\":\"" ++ format ++ "\",\"format\":\"" ++ format ++ "\"}", geom));
    try testing.expectError(error.LoopManifestInvalid, parseManifest(a, "{\"format\":\"" ++ format ++ "\",\"nested\":{\"a\":1,\"a\":2}}", geom));
    try testing.expectError(error.LoopManifestInvalid, parseManifest(a, "{}", geom));

    // 3. Wrong format -> LoopFormatUnsupported.
    try testing.expectError(error.LoopFormatUnsupported, parseManifest(a, "{\"format\":\"wrong_format_v99\"}", geom));

    // 4. Safetensors > 2 GiB -> LoopWeightsTooLarge (sparse file on disk).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = valid.json });
        const f = try tmp.dir.createFile(io, weights_filename, .{ .read = true });
        defer f.close(io);
        try f.setLength(io, max_weights_bytes + 1);
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try testing.expectError(error.LoopWeightsTooLarge, loadSidecarHost(io, a, dir_path, geom));
    }

    // 5. SHA-256 mismatch -> LoopSha256Mismatch.
    {
        const bad_st = try a.dupe(u8, valid.st);
        defer a.free(bad_st);
        bad_st[bad_st.len - 1] ^= 0xFF;
        try testing.expectError(error.LoopSha256Mismatch, parseWeightsHost(a, valid_meta, bad_st, geom));
    }

    // 6. Malformed safetensors header: header_len == 0, > 1 MiB, > file_len - 8, duplicate keys, bad data_offsets -> LoopHeaderInvalid.
    {
        const header_cases = [_][]const u8{
            "short", // < 8 bytes
            "\x00\x00\x00\x00\x00\x00\x00\x00{}", // header_len == 0
        };
        for (header_cases) |hc_bytes| {
            var mt = valid_meta;
            std.crypto.hash.sha2.Sha256.hash(hc_bytes, &mt.sha256, .{});
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt, hc_bytes, geom));
        }
        // header_len > 1 MiB
        {
            var buf: [16]u8 = undefined;
            std.mem.writeInt(u64, buf[0..8], max_header_bytes + 1, .little);
            @memset(buf[8..], ' ');
            var mt = valid_meta;
            std.crypto.hash.sha2.Sha256.hash(&buf, &mt.sha256, .{});
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt, &buf, geom));
        }
        // header_len > file_len - 8
        {
            var buf: [16]u8 = undefined;
            std.mem.writeInt(u64, buf[0..8], 100, .little);
            @memset(buf[8..], ' ');
            var mt = valid_meta;
            std.crypto.hash.sha2.Sha256.hash(&buf, &mt.sha256, .{});
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt, &buf, geom));
        }
        // Duplicate JSON keys (top-level and nested) and non-object __metadata__ in safetensors header -> LoopHeaderInvalid.
        for ([_][]const u8{
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]},\"a\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}",
            "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
            "{\"__metadata__\":\"bad\",\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
            "{\"__metadata__\":123,\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
        }) |bad_hdr| {
            var buf = try a.alloc(u8, 8 + bad_hdr.len + 128);
            defer a.free(buf);
            std.mem.writeInt(u64, buf[0..8], bad_hdr.len, .little);
            @memcpy(buf[8 .. 8 + bad_hdr.len], bad_hdr);
            @memset(buf[8 + bad_hdr.len ..], 0);
            var mt = valid_meta;
            std.crypto.hash.sha2.Sha256.hash(buf, &mt.sha256, .{});
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt, buf, geom));
        }
        // tensor_count mismatch on an otherwise valid safetensors bundle -> LoopHeaderInvalid.
        {
            var mt_tc = valid_meta;
            mt_tc.tensor_count += 1;
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt_tc, valid.st, geom));
        }
        // Overflowing / reversed / out-of-bounds data_offsets
        for ([_][]const u8{
            "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[16,8]}}",
            "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,999999]}}",
            "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[10000000000,10000000000],\"data_offsets\":[0,128]}}",
            "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,64]}}",
        }) |bad_hdr| {
            var buf = try a.alloc(u8, 8 + bad_hdr.len + 128);
            defer a.free(buf);
            std.mem.writeInt(u64, buf[0..8], bad_hdr.len, .little);
            @memcpy(buf[8 .. 8 + bad_hdr.len], bad_hdr);
            @memset(buf[8 + bad_hdr.len ..], 0);
            var mt = valid_meta;
            mt.tensor_count = 1;
            std.crypto.hash.sha2.Sha256.hash(buf, &mt.sha256, .{});
            try testing.expectError(error.LoopHeaderInvalid, parseWeightsHost(a, mt, buf, geom));
        }
    }

    // 7. Depth invalid: num_passes=0 / 9 in manifest, depth=0 / 9 / > num_passes in totalVisits.
    {
        const b_p0 = try makeSyntheticBundle(a, geom, .{ .num_passes = 0 });
        defer a.free(b_p0.json);
        defer a.free(b_p0.st);
        try testing.expectError(error.LoopDepthInvalid, parseManifest(a, b_p0.json, geom));

        const b_p9 = try makeSyntheticBundle(a, geom, .{ .num_passes = 9 });
        defer a.free(b_p9.json);
        defer a.free(b_p9.st);
        try testing.expectError(error.LoopDepthInvalid, parseManifest(a, b_p9.json, geom));

        try testing.expectError(error.LoopDepthInvalid, totalVisits(valid_meta, 40, 0));
        try testing.expectError(error.LoopDepthInvalid, totalVisits(valid_meta, 40, 4));
        try testing.expectError(error.LoopDepthInvalid, totalVisits(valid_meta, 40, 9));
    }

    // 8. Visits > 128 -> LoopVisitsExceedLimit.
    {
        var m_big = valid_meta;
        m_big.num_passes = 8;
        m_big.core_start = 0;
        m_big.core_end = 20;
        try testing.expectError(error.LoopVisitsExceedLimit, totalVisits(m_big, 40, 8));
    }

    // 9. Bounds invalid: core_start >= core_end, core_end > layers, mixer out of range, duplicated mixer -> LoopBoundsInvalid.
    {
        const b_ge = try makeSyntheticBundle(a, geom, .{ .core_start = 28, .core_end = 28, .mixer_layers = &.{} });
        defer a.free(b_ge.json);
        defer a.free(b_ge.st);
        try testing.expectError(error.LoopBoundsInvalid, parseManifest(a, b_ge.json, geom));

        const b_past = try makeSyntheticBundle(a, .{ .layers = 20, .hc_count = 4, .hidden_size = 8 }, .{ .core_start = 12, .core_end = 28, .mixer_layers = &.{15} });
        defer a.free(b_past.json);
        defer a.free(b_past.st);
        try testing.expectError(error.LoopBoundsInvalid, parseManifest(a, b_past.json, .{ .layers = 20, .hc_count = 4, .hidden_size = 8 }));

        const b_mx_out = try makeSyntheticBundle(a, geom, .{ .mixer_layers = &.{11} });
        defer a.free(b_mx_out.json);
        defer a.free(b_mx_out.st);
        try testing.expectError(error.LoopBoundsInvalid, parseManifest(a, b_mx_out.json, geom));

        const b_mx_dup = try makeSyntheticBundle(a, geom, .{ .mixer_layers = &.{ 15, 15 } });
        defer a.free(b_mx_dup.json);
        defer a.free(b_mx_dup.st);
        try testing.expectError(error.LoopBoundsInvalid, parseManifest(a, b_mx_dup.json, geom));
    }

    // 10. Geometry mismatch: hc_count or hidden_size mismatch -> LoopGeometryMismatch.
    try testing.expectError(error.LoopGeometryMismatch, parseManifest(a, valid.json, .{ .layers = 40, .hc_count = 2, .hidden_size = 8 }));
    try testing.expectError(error.LoopGeometryMismatch, parseManifest(a, valid.json, .{ .layers = 40, .hc_count = 4, .hidden_size = 16 }));

    // 11. LoRA unsupported in v1: coda_lora_layers > 0 or LoRA keys in safetensors -> LoopLoraUnsupportedInV1.
    {
        const b_coda = try makeSyntheticBundle(a, geom, .{ .coda_lora_layers = 2 });
        defer a.free(b_coda.json);
        defer a.free(b_coda.st);
        try testing.expectError(error.LoopLoraUnsupportedInV1, parseManifest(a, b_coda.json, geom));

        const dummy_w = try wordBytes(a, 16, 0);
        defer a.free(dummy_w);
        for ([_][]const u8{
            "pass.1.layers.15.self_attn.q_proj.a_t",
            "coda.layers.28.mlp.gate.lora_proj.b_eff_t",
        }) |lora_key| {
            const b_lk = try makeSyntheticBundle(a, geom, .{
                .extra_tensor = .{ .name = lora_key, .dtype = "BF16", .shape = &.{ 8, 2 }, .bytes = dummy_w },
            });
            defer a.free(b_lk.json);
            defer a.free(b_lk.st);
            try testing.expectError(error.LoopLoraUnsupportedInV1, parseWeightsHost(a, try parseManifest(a, b_lk.json, geom), b_lk.st, geom));
        }
    }

    // 12. Unexpected keys (incl. dflash_bridges.* and *_tanh when delta_rms_match=false) -> LoopKeyUnexpected.
    {
        const dummy_f = try f32Bytes(a, geom.hc_count * geom.hidden_size, 0.0);
        defer a.free(dummy_f);
        for ([_][]const u8{ "dflash_bridges.0.weight", "pass.1.workspace_entry.bogus" }) |uk| {
            const b_uk = try makeSyntheticBundle(a, geom, .{
                .extra_tensor = .{ .name = uk, .dtype = "F32", .shape = &.{ geom.hc_count, geom.hidden_size }, .bytes = dummy_f },
            });
            defer a.free(b_uk.json);
            defer a.free(b_uk.st);
            try testing.expectError(error.LoopKeyUnexpected, parseWeightsHost(a, try parseManifest(a, b_uk.json, geom), b_uk.st, geom));
        }

        const b_v3_tanh = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = false, .emit_raw = true, .emit_tanh = true });
        defer a.free(b_v3_tanh.json);
        defer a.free(b_v3_tanh.st);
        try testing.expectError(error.LoopKeyUnexpected, parseWeightsHost(a, try parseManifest(a, b_v3_tanh.json, geom), b_v3_tanh.st, geom));
    }

    // 13. Missing required tensor -> LoopTensorMissing.
    {
        const b_miss = try makeSyntheticBundle(a, geom, .{ .omit_tensor = "pass.1.workspace_entry.gs_tanh" });
        defer a.free(b_miss.json);
        defer a.free(b_miss.st);
        try testing.expectError(error.LoopTensorMissing, parseWeightsHost(a, try parseManifest(a, b_miss.json, geom), b_miss.st, geom));
    }

    // 14. Wrong shape / wrong dtype -> LoopShapeMismatch.
    {
        const bad_shape_f = try f32Bytes(a, geom.hc_count * (geom.hidden_size - 1), 0.0);
        defer a.free(bad_shape_f);
        const b_sh = try makeSyntheticBundle(a, geom, .{
            .override_tensor = .{ .name = "workspace_entry.norm_s.weight", .dtype = "F32", .shape = &.{ geom.hc_count, geom.hidden_size - 1 }, .bytes = bad_shape_f },
        });
        defer a.free(b_sh.json);
        defer a.free(b_sh.st);
        try testing.expectError(error.LoopShapeMismatch, parseWeightsHost(a, try parseManifest(a, b_sh.json, geom), b_sh.st, geom));

        const bad_dt_w = try wordBytes(a, geom.hc_count * geom.hidden_size, 0);
        defer a.free(bad_dt_w);
        const b_dt = try makeSyntheticBundle(a, geom, .{
            .override_tensor = .{ .name = "workspace_entry.norm_s.weight", .dtype = "BF16", .shape = &.{ geom.hc_count, geom.hidden_size }, .bytes = bad_dt_w },
        });
        defer a.free(b_dt.json);
        defer a.free(b_dt.st);
        try testing.expectError(error.LoopShapeMismatch, parseWeightsHost(a, try parseManifest(a, b_dt.json, geom), b_dt.st, geom));
    }

    // 15. Non-finite weights in F32 (NaN/Inf), BF16 (NaN/Inf), and F16 (NaN/Inf) -> LoopNonFinite.
    {
        const nan_f32 = try f32Bytes(a, geom.hc_count * geom.hidden_size, std.math.nan(f32));
        defer a.free(nan_f32);
        const b_nan_f32 = try makeSyntheticBundle(a, geom, .{
            .override_tensor = .{ .name = "workspace_entry.norm_s.weight", .dtype = "F32", .shape = &.{ geom.hc_count, geom.hidden_size }, .bytes = nan_f32 },
        });
        defer a.free(b_nan_f32.json);
        defer a.free(b_nan_f32.st);
        try testing.expectError(error.LoopNonFinite, parseWeightsHost(a, try parseManifest(a, b_nan_f32.json, geom), b_nan_f32.st, geom));

        const inf_f32 = try f32Bytes(a, geom.hc_count * geom.hidden_size, std.math.inf(f32));
        defer a.free(inf_f32);
        const b_inf_f32 = try makeSyntheticBundle(a, geom, .{
            .override_tensor = .{ .name = "pass.1.workspace_entry.gm_tanh", .dtype = "F32", .shape = &.{ geom.hc_count, geom.hidden_size }, .bytes = inf_f32 },
        });
        defer a.free(b_inf_f32.json);
        defer a.free(b_inf_f32.st);
        try testing.expectError(error.LoopNonFinite, parseWeightsHost(a, try parseManifest(a, b_inf_f32.json, geom), b_inf_f32.st, geom));

        for ([_]u16{ 0x7FC0, 0x7F80, 0xFF80 }) |bad_bf16| {
            const bad_bytes = try wordBytes(a, 2 * geom.hc_count * geom.hidden_size * 4, bad_bf16);
            defer a.free(bad_bytes);
            const b_bad_bf16 = try makeSyntheticBundle(a, geom, .{
                .override_tensor = .{ .name = "workspace_entry.entry_a_t", .dtype = "BF16", .shape = &.{ 2 * geom.hc_count * geom.hidden_size, 4 }, .bytes = bad_bytes },
            });
            defer a.free(b_bad_bf16.json);
            defer a.free(b_bad_bf16.st);
            try testing.expectError(error.LoopNonFinite, parseWeightsHost(a, try parseManifest(a, b_bad_bf16.json, geom), b_bad_bf16.st, geom));
        }

        for ([_]u16{ 0x7C00, 0xFC00, 0x7E00 }) |bad_f16| {
            const bad_bytes = try wordBytes(a, 2 * geom.hc_count * geom.hidden_size * 4, bad_f16);
            defer a.free(bad_bytes);
            const b_bad_f16 = try makeSyntheticBundle(a, geom, .{
                .wdt = .float16,
                .delta_rms_match = false,
                .emit_tanh = false,
                .override_tensor = .{ .name = "workspace_entry.entry_a_t", .dtype = "F16", .shape = &.{ 2 * geom.hc_count * geom.hidden_size, 4 }, .bytes = bad_bytes },
            });
            defer a.free(b_bad_f16.json);
            defer a.free(b_bad_f16.st);
            try testing.expectError(error.LoopNonFinite, parseWeightsHost(a, try parseManifest(a, b_bad_f16.json, geom), b_bad_f16.st, geom));
        }
    }
}

test "qwen4 loop manifest: real Looped-Qwen4-35B-A3B bundles validate when present" {
    const a = testing.allocator;
    const io = testing.io;
    const mlx_path = "/private/tmp/Looped-Qwen4-35B-A3B/mlx/default_t3";
    const sushi_path = "/private/tmp/Looped-Qwen4-35B-A3B/sushi/default_t3";

    std.Io.Dir.cwd().access(io, mlx_path ++ "/" ++ manifest_filename, .{}) catch return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, sushi_path ++ "/" ++ manifest_filename, .{}) catch return error.SkipZigTest;

    const geom: Geometry = .{ .layers = 40, .hc_count = 4, .hidden_size = 2048 };

    var l_mlx = try loadSidecarHost(io, a, mlx_path, geom);
    defer l_mlx.deinit();
    try testing.expectEqual(@as(u32, 3), l_mlx.meta.num_passes);
    try testing.expectEqual(@as(u32, 12), l_mlx.meta.core_start);
    try testing.expectEqual(@as(u32, 28), l_mlx.meta.core_end);
    try testing.expectEqualSlices(u32, &.{ 15, 19, 23, 27 }, l_mlx.meta.mixerLayers());
    try testing.expectEqual(MixerSource.core_exit, l_mlx.meta.mixer_source);
    try testing.expectEqual(SHatMode.rms_match, l_mlx.meta.s_hat_mode);
    try testing.expect(l_mlx.meta.delta_rms_match);
    try testing.expect(!l_mlx.meta.sushi_compat);
    try testing.expectEqual(@as(u32, 72), try totalVisits(l_mlx.meta, 40, 3));

    var l_sushi = try loadSidecarHost(io, a, sushi_path, geom);
    defer l_sushi.deinit();
    try testing.expect(l_sushi.meta.sushi_compat);
    try testing.expect(l_sushi.meta.delta_rms_match);
    try testing.expectEqual(l_sushi.residentBytes(), l_mlx.residentBytes());
    for (0..2) |ps| {
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_mlx.entry.gm[ps]);
        for (l_sushi.mixers, l_mlx.mixers) |ms, mm| {
            try testing.expectEqualSlices(f32, ms.gamma[ps], mm.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mm.one_plus_dkappa[ps]);
        }
    }
}

test "qwen4 loop manifest: parseWeightsHost handles OOM cleanly across all allocations" {
    const a = testing.allocator;
    const geom = testGeom();
    const b = try makeSyntheticBundle(a, geom, .{ .delta_rms_match = true, .sushi_compat = false, .emit_raw = true, .emit_tanh = true });
    defer a.free(b.json);
    defer a.free(b.st);
    const mt = try parseManifest(a, b.json, geom);

    try testing.checkAllAllocationFailures(a, struct {
        fn run(alloc: std.mem.Allocator, m: Meta, payload: []const u8, g: Geometry) !void {
            var loaded = try parseWeightsHost(alloc, m, payload, g);
            defer loaded.deinit();
            try testing.expect(loaded.residentBytes() > 0);
        }
    }.run, .{ mt, b.st, geom });
}
