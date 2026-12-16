//! Linear residual-stream probe loader and scorer for DeepSeek-V4.1.
//!
//! A probe file is a versioned, config-digest-pinned JSON profile:
//! `{ "version": 1, "config_digest": "<64-hex sha256 of config.json>", "hidden_size": D, "layers": [...],`
//! `  "weights": [...], "bias": b, "threshold": t, "flag_above": false }`
//! where `weights` is flattened `[layers.len, hidden_size]` in f32 row-major order.
//!
//! Scoring computes `logit = w · x + b` in f64 across the selected layers' residual vectors,
//! `prob = sigmoid(logit)`, and `flagged = if (flag_above) prob >= threshold else prob < threshold`.
//! When `flag_above == false` (the default for correctness probes), `prob` estimates P(correct)
//! and rollouts below `threshold` are flagged for resampling.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");

pub const format_version: u32 = 1;
pub const max_file_bytes: usize = 64 * 1024 * 1024;
const max_config_bytes: usize = 4 * 1024 * 1024;

pub const ScoreError = error{
    MissingLayerResidual,
    ResidualShapeMismatch,
    NonFiniteResidual,
};

pub const Score = struct {
    logit: f32,
    prob: f32,
    flagged: bool,
};

const RawProbe = struct {
    version: u32,
    config_digest: []const u8,
    hidden_size: usize,
    layers: []const usize,
    weights: []const f32,
    bias: f32,
    threshold: f32,
    flag_above: bool = false,
};

pub const LinearProbe = struct {
    gpa: std.mem.Allocator,
    hidden_size: usize,
    layers: []usize,
    weights: []f32,
    bias: f32,
    threshold: f32,
    flag_above: bool,

    pub fn load(
        gpa: std.mem.Allocator,
        path: []const u8,
        expected_config_digest: []const u8,
        n_sites: usize,
        hidden_size: usize,
    ) !LinearProbe {
        if (!isHexDigest(expected_config_digest)) return error.InvalidConfigDigest;
        if (hidden_size == 0) return error.HiddenSizeMismatch;

        const io = std.Io.Threaded.global_single_threaded.io();
        var file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size > max_file_bytes) return error.ProbeTooLarge;

        const bytes = try gpa.alloc(u8, @intCast(stat.size));
        defer gpa.free(bytes);
        var reader = file.reader(io, &.{});
        try reader.interface.readSliceAll(bytes);

        return loadFromBytes(gpa, bytes, expected_config_digest, n_sites, hidden_size);
    }

    pub fn loadFromBytes(
        gpa: std.mem.Allocator,
        bytes: []const u8,
        expected_config_digest: []const u8,
        n_sites: usize,
        hidden_size: usize,
    ) !LinearProbe {
        if (!isHexDigest(expected_config_digest)) return error.InvalidConfigDigest;
        if (hidden_size == 0) return error.HiddenSizeMismatch;
        if (bytes.len > max_file_bytes) return error.ProbeTooLarge;

        const parsed = std.json.parseFromSlice(RawProbe, gpa, bytes, .{
            .ignore_unknown_fields = true,
        }) catch return error.InvalidProbeJson;
        defer parsed.deinit();
        const raw = parsed.value;

        if (raw.version != format_version) return error.UnsupportedProbeVersion;
        if (!isHexDigest(raw.config_digest)) return error.InvalidConfigDigest;
        if (!std.ascii.eqlIgnoreCase(raw.config_digest, expected_config_digest)) return error.ConfigDigestMismatch;
        if (raw.hidden_size != hidden_size) return error.HiddenSizeMismatch;
        if (raw.layers.len == 0) return error.EmptyProbeLayers;

        const seen = try gpa.alloc(bool, n_sites);
        defer gpa.free(seen);
        @memset(seen, false);
        for (raw.layers) |layer_idx| {
            if (layer_idx >= n_sites) return error.LayerIndexOutOfBounds;
            if (seen[layer_idx]) return error.DuplicateProbeLayer;
            seen[layer_idx] = true;
        }

        const expected_weights = std.math.mul(usize, raw.layers.len, hidden_size) catch return error.WeightShapeMismatch;
        if (raw.weights.len != expected_weights) return error.WeightShapeMismatch;

        if (!std.math.isFinite(raw.bias) or !std.math.isFinite(raw.threshold)) return error.NonFiniteProbeValue;
        if (raw.threshold < 0.0 or raw.threshold > 1.0) return error.InvalidThreshold;
        for (raw.weights) |w| {
            if (!std.math.isFinite(w)) return error.NonFiniteProbeValue;
        }

        const layers = try gpa.dupe(usize, raw.layers);
        errdefer gpa.free(layers);
        const weights = try gpa.dupe(f32, raw.weights);
        errdefer gpa.free(weights);

        return .{
            .gpa = gpa,
            .hidden_size = hidden_size,
            .layers = layers,
            .weights = weights,
            .bias = raw.bias,
            .threshold = raw.threshold,
            .flag_above = raw.flag_above,
        };
    }

    pub fn deinit(self: *LinearProbe) void {
        self.gpa.free(self.layers);
        self.gpa.free(self.weights);
    }

    /// Scores `residuals_by_layer` (indexed by layer index; each entry must have length `hidden_size`).
    pub fn score(self: *const LinearProbe, residuals_by_layer: []const []const f32) ScoreError!Score {
        var acc: f64 = @floatCast(self.bias);
        for (self.layers, 0..) |layer_idx, li| {
            if (layer_idx >= residuals_by_layer.len) return error.MissingLayerResidual;
            const vec = residuals_by_layer[layer_idx];
            if (vec.len != self.hidden_size) return error.ResidualShapeMismatch;
            const w_slice = self.weights[li * self.hidden_size ..][0..self.hidden_size];
            for (vec, w_slice) |x, w| {
                if (!std.math.isFinite(x)) return error.NonFiniteResidual;
                acc += @as(f64, x) * @as(f64, w);
            }
        }
        const logit: f32 = @floatCast(acc);
        const prob = sigmoidF32(acc);
        const flagged = if (self.flag_above) prob >= self.threshold else prob < self.threshold;
        return .{ .logit = logit, .prob = prob, .flagged = flagged };
    }
};

fn sigmoidF32(z: f64) f32 {
    if (z >= 0.0) {
        return @floatCast(1.0 / (1.0 + @exp(-z)));
    }
    const ez = @exp(z);
    return @floatCast(ez / (1.0 + ez));
}

fn isHexDigest(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
        if (!ok) return false;
    }
    return true;
}

/// Computes the lowercase 64-char SHA-256 hex digest of `config_json_bytes`.
pub fn configDigestHex(config_json_bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(config_json_bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Reads `<model_dir>/config.json` and returns its SHA-256 hex digest.
pub fn configDigestOfDir(gpa: std.mem.Allocator, model_dir: []const u8) ![64]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    const bytes = try dir.readFileAlloc(io, "config.json", gpa, .limited(max_config_bytes));
    defer gpa.free(bytes);
    return configDigestHex(bytes);
}

/// Reads `config.json` from `pd` and returns its SHA-256 hex digest.
pub fn configDigestOfPackDir(gpa: std.mem.Allocator, pd: *const abi.PackDir) ![64]u8 {
    const size = pd.fileBytes("config.json");
    if (size == 0 or size > max_config_bytes) return error.ConfigReadFailed;
    const buf = try gpa.alloc(u8, @intCast(size));
    defer gpa.free(buf);
    var why: abi.Verdict = .{};
    const bytes = pd.readFile("config.json", buf, &why) orelse return error.ConfigReadFailed;
    return configDigestHex(bytes);
}

// ── tests ──

const testing = std.testing;

test "deepseek_v41 probe: valid load and exact dot+sigmoid scoring parity" {
    const cfg = "{\"model_type\":\"deepseek_v41\",\"hidden_size\":4}";
    const digest = configDigestHex(cfg);

    const json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":4,\"layers\":[1,3],\"weights\":[0.5,-1.0,2.0,0.0, 1.5,0.5,-0.5,1.0],\"bias\":-0.25,\"threshold\":0.6,\"flag_above\":false}}",
        .{digest},
    );
    defer testing.allocator.free(json);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "probe.json", .data = json });
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const probe_path = try std.fmt.allocPrint(testing.allocator, "{s}/probe.json", .{dir_path});
    defer testing.allocator.free(probe_path);

    var p = try LinearProbe.load(testing.allocator, probe_path, &digest, 5, 4);
    defer p.deinit();

    const r0 = [_]f32{ 9, 9, 9, 9 };
    const r1 = [_]f32{ 1.0, 2.0, 0.5, -3.0 }; // dot = 0.5 - 2.0 + 1.0 + 0 = -0.5
    const r2 = [_]f32{ 0, 0, 0, 0 };
    const r3 = [_]f32{ 2.0, -1.0, 4.0, 0.5 }; // dot = 3.0 - 0.5 - 2.0 + 0.5 = 1.0
    const residuals = [_][]const f32{ &r0, &r1, &r2, &r3 };

    // total logit = -0.5 + 1.0 + (-0.25) = 0.25; sigmoid(0.25) ~= 0.5621765
    const s1 = try p.score(&residuals);
    try testing.expectApproxEqAbs(@as(f32, 0.25), s1.logit, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5621765), s1.prob, 1e-6);
    try testing.expect(s1.flagged); // 0.562 < 0.6 with flag_above=false

    // Negative logit test + flag_above=true
    p.flag_above = true;
    p.threshold = 0.5;
    const s2 = try p.score(&residuals);
    try testing.expect(s2.flagged); // 0.562 >= 0.5

    const r1_neg = [_]f32{ -2.0, 1.0, -1.0, 0.0 }; // dot = -1 - 1 - 2 = -4.0
    const residuals_neg = [_][]const f32{ &r0, &r1_neg, &r2, &r3 };
    // total logit = -4.0 + 1.0 - 0.25 = -3.25; sigmoid(-3.25) ~= 0.037326887
    const s3 = try p.score(&residuals_neg);
    try testing.expectApproxEqAbs(@as(f32, -3.25), s3.logit, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.037326887), s3.prob, 1e-6);
    try testing.expect(!s3.flagged);
}

test "deepseek_v41 probe: refuses config digest mismatch, bad version, NaN/Inf, and bad shapes" {
    const digest = configDigestHex("{\"model_type\":\"deepseek_v41\"}");
    const wrong_digest = configDigestHex("{\"model_type\":\"deepseek_v4\"}");

    const bad_digest_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{wrong_digest},
    );
    defer testing.allocator.free(bad_digest_json);
    try testing.expectError(error.ConfigDigestMismatch, LinearProbe.loadFromBytes(testing.allocator, bad_digest_json, &digest, 4, 2));

    const bad_ver_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":2,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(bad_ver_json);
    try testing.expectError(error.UnsupportedProbeVersion, LinearProbe.loadFromBytes(testing.allocator, bad_ver_json, &digest, 4, 2));

    const inf_weight_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1e999,2.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(inf_weight_json);
    try testing.expectError(error.NonFiniteProbeValue, LinearProbe.loadFromBytes(testing.allocator, inf_weight_json, &digest, 4, 2));

    const bad_shape_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(bad_shape_json);
    try testing.expectError(error.WeightShapeMismatch, LinearProbe.loadFromBytes(testing.allocator, bad_shape_json, &digest, 4, 2));

    const oob_layer_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[4],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(oob_layer_json);
    try testing.expectError(error.LayerIndexOutOfBounds, LinearProbe.loadFromBytes(testing.allocator, oob_layer_json, &digest, 4, 2));

    const dup_layer_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[1,1],\"weights\":[1.0,2.0,3.0,4.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(dup_layer_json);
    try testing.expectError(error.DuplicateProbeLayer, LinearProbe.loadFromBytes(testing.allocator, dup_layer_json, &digest, 4, 2));

    const valid_json = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":0.5}}",
        .{digest},
    );
    defer testing.allocator.free(valid_json);
    var p = try LinearProbe.loadFromBytes(testing.allocator, valid_json, &digest, 4, 2);
    defer p.deinit();
    const nan_res = [_]f32{ std.math.nan(f32), 1.0 };
    try testing.expectError(error.NonFiniteResidual, p.score(&.{&nan_res}));
    try testing.expectError(error.MissingLayerResidual, p.score(&.{}));
    const bad_res = [_]f32{1.0};
    try testing.expectError(error.ResidualShapeMismatch, p.score(&.{&bad_res}));

    const bad_hidden = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":3,\"layers\":[0],\"weights\":[1.0,2.0,3.0],\"bias\":0.0,\"threshold\":0.5}}", .{digest});
    defer testing.allocator.free(bad_hidden);
    try testing.expectError(error.HiddenSizeMismatch, LinearProbe.loadFromBytes(testing.allocator, bad_hidden, &digest, 4, 2));

    const empty_layers = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[],\"weights\":[],\"bias\":0.0,\"threshold\":0.5}}", .{digest});
    defer testing.allocator.free(empty_layers);
    try testing.expectError(error.EmptyProbeLayers, LinearProbe.loadFromBytes(testing.allocator, empty_layers, &digest, 4, 2));

    const bad_thresh_hi = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":1.5}}", .{digest});
    defer testing.allocator.free(bad_thresh_hi);
    try testing.expectError(error.InvalidThreshold, LinearProbe.loadFromBytes(testing.allocator, bad_thresh_hi, &digest, 4, 2));

    const bad_thresh_lo = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":-0.1}}", .{digest});
    defer testing.allocator.free(bad_thresh_lo);
    try testing.expectError(error.InvalidThreshold, LinearProbe.loadFromBytes(testing.allocator, bad_thresh_lo, &digest, 4, 2));

    const inf_bias = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":1e999,\"threshold\":0.5}}", .{digest});
    defer testing.allocator.free(inf_bias);
    try testing.expectError(error.NonFiniteProbeValue, LinearProbe.loadFromBytes(testing.allocator, inf_bias, &digest, 4, 2));

    const inf_thresh = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"config_digest\":\"{s}\",\"hidden_size\":2,\"layers\":[0],\"weights\":[1.0,2.0],\"bias\":0.0,\"threshold\":1e999}}", .{digest});
    defer testing.allocator.free(inf_thresh);
    try testing.expectError(error.NonFiniteProbeValue, LinearProbe.loadFromBytes(testing.allocator, inf_thresh, &digest, 4, 2));

    var tmp_lim = testing.tmpDir(.{});
    defer tmp_lim.cleanup();
    const io = std.testing.io;
    var big_file = try tmp_lim.dir.createFile(io, "big.json", .{});
    defer big_file.close(io);
    try big_file.setLength(io, max_file_bytes + 1);
    var lbuf: [512]u8 = undefined;
    const ldir = lbuf[0..try tmp_lim.dir.realPath(io, &lbuf)];
    const lpath = try std.fmt.allocPrint(testing.allocator, "{s}/big.json", .{ldir});
    defer testing.allocator.free(lpath);
    try testing.expectError(error.ProbeTooLarge, LinearProbe.load(testing.allocator, lpath, &digest, 4, 2));
}

test "deepseek_v41 probe: fitter-emitted profile fixture loads and scores across boundary in LinearProbe" {
    const cfg_bytes = "{\"model_type\":\"deepseek_v41\",\"num_hidden_layers\":2,\"hidden_size\":4}";
    const digest = configDigestHex(cfg_bytes);
    // Profile emitted by scripts/dsv41_residual_probe.py fit on 8 synthetic rollouts (site 2 dim 0 = +/-2).
    const fixture_json =
        \\{
        \\  "version": 1,
        \\  "config_digest": "d1ea2fa3480854ce09142ece820059648d5111cc3d1ed3da039f53d8fba85e0f",
        \\  "hidden_size": 4,
        \\  "layers": [2],
        \\  "weights": [0.7407737970352173, 0.0, 0.0, 0.0],
        \\  "bias": -8.487717470763358e-17,
        \\  "threshold": 0.33245445695194775,
        \\  "flag_above": false,
        \\  "metrics": {
        \\    "cv_roc_auc": 1.0,
        \\    "length_baseline_roc_auc": 0.625,
        \\    "plain_acc": 0.5,
        \\    "probe_3x_acc": 0.875,
        \\    "length_3x_acc": 0.5703125,
        \\    "gain_vs_plain": 0.375,
        \\    "gain_vs_length": 0.3046875
        \\  }
        \\}
    ;

    var loaded = try LinearProbe.loadFromBytes(testing.allocator, fixture_json, &digest, 3, 4);
    defer loaded.deinit();

    const pos_r = [_]f32{ 2.0, 0.2, -0.1, 0.0 };
    const neg_r = [_]f32{ -2.0, 0.2, -0.1, 0.0 };
    const zero_r = [_]f32{ 0, 0, 0, 0 };
    const pos_score = try loaded.score(&.{ &zero_r, &zero_r, &pos_r });
    const neg_score = try loaded.score(&.{ &zero_r, &zero_r, &neg_r });
    try testing.expect(!pos_score.flagged);
    try testing.expect(neg_score.flagged);
    try testing.expect(pos_score.prob > neg_score.prob);
}
