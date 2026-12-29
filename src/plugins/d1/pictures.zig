//! D1-3B's pictures, as the card's processor (`runner.cap_pixels`, then `Lfm2VlImageProcessor`) and chat template lay
//! them out: each one capped at a megapixel, cut into tiles and a thumbnail past the one-tile budget, its markers and
//! placeholders at the head of the user turn, its pieces through LFM2-VL's own tower. The processor resamples BICUBIC
//! here, where the chat model's is bilinear.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const dtrunk = @import("../../sdk/decision/trunk.zig");
const model_mod = @import("../../sdk/config/model.zig");
const weights_load = @import("../../sdk/weights/load.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const vision = @import("../lfm2/vision.zig");
const Image = @import("d1.zig").Image;

const A = mlx.mlx_array;
const free = dtrunk.free;

/// `runner.MAX_PIXELS`.
const MAX_PIXELS = 1024 * 1024;
pub const PLACEHOLDER = "<image>";

/// How one picture is cut: `tiles` of `tile_size` pixels a side (none = the whole picture alone) and the whole
/// picture at `whole`.
const Cut = struct {
    tiles: vision.TileGrid = .{ .cols = 0, .rows = 0 },
    whole: ?vision.Resized,
};

fn capped(w: u32, h: u32) struct { w: u32, h: u32 } {
    const px = @as(f64, @floatFromInt(w)) * @as(f64, @floatFromInt(h));
    if (px <= MAX_PIXELS) return .{ .w = w, .h = h };
    const scale = @sqrt(MAX_PIXELS / px);
    return .{ .w = @max(1, @as(u32, @intFromFloat(@as(f64, @floatFromInt(w)) * scale))), .h = @max(1, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * scale))) };
}

fn cutOf(c: *const model_mod.ModelConfig, w: u32, h: u32) Cut {
    const p = c.vision_patch_size;
    const whole = vision.smartResize(h, w, p, c.lv_downsample, c.lv_min_image_tokens, c.lv_max_image_tokens);
    if (!c.lv_split_images or c.lv_max_tiles <= 1 or !vision.isImageTooLarge(h, w, p, c.lv_downsample, c.lv_max_image_tokens, c.lv_pixels_tolerance)) return .{ .whole = whole };
    const tiles = vision.gridLayout(h, w, c.lv_min_tiles, c.lv_max_tiles, c.lv_tile_size);
    return .{ .tiles = tiles, .whole = if (c.lv_use_thumbnail and tiles.cols * tiles.rows != 1) whole else null };
}

/// A piece's rows: one per `downsample` x `downsample` block of patches.
fn rowsOf(c: *const model_mod.ModelConfig, h: u32, w: u32) usize {
    const f = c.vision_patch_size * c.lv_downsample;
    return @as(usize, h / f) * (w / f);
}

pub const Tower = struct {
    config: model_mod.ModelConfig,
    /// The tower's tensors, which `encoder` borrows.
    weights: weights_load.Weights,
    encoder: vision.Lfm2Vision,

    /// Null for a pack whose weights hold no tower. `config_json` is the pack's config.json.
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, config_json: []const u8) !?Tower {
        var config = try model_mod.parseConfigFromJson(a, config_json);
        errdefer config.deinit(a);
        const only: weights_load.KeepKey = .{ .ctx = "", .keep = struct {
            fn keep(_: *const anyopaque, key: []const u8) bool {
                return weights_load.isVisionWeightKey(key);
            }
        }.keep };
        var weights = try weights_load.loadWeightsOpt(io, a, dir, .{ .vision = true, .keep_key = only });
        errdefer weights.deinit();
        if (!config.lfm2_vision or weights.count() == 0) {
            weights.deinit();
            config.deinit(a);
            return null;
        }
        // LiquidAI's MLX packs store the tower f16; beside the encoder's bf16 activations that promotes to f32.
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        var it = weights.map.valueIterator();
        while (it.next()) |w| if (mlx.mlx_array_dtype(w.*) == .float16) {
            const narrow = try dtrunk.astype(w.*, .bfloat16, s);
            free(w.*);
            w.* = narrow;
        };
        return .{ .config = config, .weights = weights, .encoder = try vision.Lfm2Vision.init(a, config, &weights) };
    }

    pub fn deinit(self: *Tower, a: std.mem.Allocator) void {
        self.encoder.deinit();
        self.weights.deinit();
        self.config.deinit(a);
    }

    /// Appends the markup of a `w` x `h` picture; returns the rows it stands for.
    pub fn markup(self: *const Tower, a: std.mem.Allocator, out: *std.ArrayList(u8), w: u32, h: u32) !usize {
        return appendMarkup(&self.config, a, out, w, h);
    }

    /// The rows `[1, n, hidden]` of `images`, in the order `markup` lays them out, each piece evaluated on its own.
    pub fn encode(self: *Tower, a: std.mem.Allocator, images: []const Image) !A {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var parts: std.ArrayList(A) = .empty;
        defer {
            for (parts.items) |p| free(p);
            parts.deinit(a);
        }
        for (images) |im| {
            defer _ = arena.reset(.retain_capacity);
            const ar = arena.allocator();
            const cap = capped(im.w, im.h);
            const rgb = if (cap.w == im.w and cap.h == im.h) im.rgb else try qwen_vision.resizeInterleavedPil(ar, im.rgb, im.h, im.w, cap.h, cap.w, 3, .bicubic);
            const src: Image = .{ .rgb = rgb, .w = cap.w, .h = cap.h };
            const cut = cutOf(&self.config, cap.w, cap.h);
            const side = self.config.lv_tile_size;
            if (cut.tiles.cols > 0) try self.pieces(ar, a, &parts, src, .{ .h = side * cut.tiles.rows, .w = side * cut.tiles.cols }, side, side);
            if (cut.whole) |r| try self.pieces(ar, a, &parts, src, r, r.h, r.w);
        }
        const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        errdefer free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, self.encoder.s));
        return cat;
    }

    /// `src` resized once onto `canvas`, then each `h` x `w` window of it through the tower, row by row.
    fn pieces(self: *Tower, ar: std.mem.Allocator, a: std.mem.Allocator, parts: *std.ArrayList(A), src: Image, canvas: vision.Resized, h: u32, w: u32) !void {
        const patch = self.config.vision_patch_size;
        const chw = try ar.alloc(f32, @as(usize, canvas.h) * canvas.w * 3);
        try qwen_vision.resizeRgbNormalizedChw(ar, chw, src.rgb, src.h, src.w, canvas.h, canvas.w, .bicubic);
        const px = try ar.alloc(f32, @as(usize, h) * w * 3);
        const shape = [_]c_int{ @intCast((h / patch) * (w / patch)), @intCast(3 * patch * patch) };
        for (0..canvas.h / h) |row| for (0..canvas.w / w) |col| {
            vision.buildPixelValuesRegion(px, chw, 3, canvas.h, canvas.w, patch, @intCast(row * h), @intCast(col * w), h, w);
            const patches = mlx.mlx_array_new_data(px.ptr, &shape, 2, .float32);
            defer free(patches);
            const rows = try self.encoder.forward(patches, h / patch, w / patch);
            errdefer free(rows);
            try mlx.check(mlx.mlx_array_eval(rows));
            try parts.append(a, rows);
        };
    }
};

fn appendMarkup(c: *const model_mod.ModelConfig, a: std.mem.Allocator, out: *std.ArrayList(u8), w: u32, h: u32) !usize {
    const cap = capped(w, h);
    const cut = cutOf(c, cap.w, cap.h);
    var rows: usize = 0;
    try out.appendSlice(a, "<|image_start|>");
    for (0..cut.tiles.rows) |r| for (0..cut.tiles.cols) |col| {
        try out.print(a, "<|img_row_{d}_col_{d}|>", .{ r + 1, col + 1 });
        const n = rowsOf(c, c.lv_tile_size, c.lv_tile_size);
        for (0..n) |_| try out.appendSlice(a, PLACEHOLDER);
        rows += n;
    };
    if (cut.whole) |r| {
        if (cut.tiles.cols > 0) try out.appendSlice(a, "<|img_thumbnail|>");
        const n = rowsOf(c, r.h, r.w);
        for (0..n) |_| try out.appendSlice(a, PLACEHOLDER);
        rows += n;
    }
    try out.appendSlice(a, "<|image_end|>");
    return rows;
}

// ── tests ──

const testing = std.testing;

// Bar: the counts and marker order LiquidAI's own processor gives these sizes, the last one past the megapixel cap.
test "d1 pictures: one piece, tiles with a thumbnail, and a capped picture lay out as the reference does" {
    const a = testing.allocator;
    const c: model_mod.ModelConfig = .{ .vision_patch_size = 16 };
    for ([_][3]u32{ .{ 448, 448, 196 }, .{ 640, 480, 234 }, .{ 480, 480, 240 }, .{ 1120, 480, 2800 }, .{ 2240, 960, 2800 } }) |x| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try testing.expectEqual(@as(usize, x[2]), try appendMarkup(&c, a, &out, x[0], x[1]));
        try testing.expectEqual(@as(usize, x[2]), std.mem.count(u8, out.items, PLACEHOLDER));
        try testing.expect(std.mem.startsWith(u8, out.items, "<|image_start|>") and std.mem.endsWith(u8, out.items, "<image><|image_end|>"));
        var at: usize = 0;
        const tiled = x[2] == 2800;
        for ([_][]const u8{ "<|img_row_1_col_1|>", "<|img_row_1_col_5|>", "<|img_row_2_col_1|>", "<|img_row_2_col_5|>", "<|img_thumbnail|>" }) |m| {
            const found = std.mem.indexOf(u8, out.items, m);
            try testing.expectEqual(tiled, found != null);
            if (found) |i| {
                try testing.expect(i > at);
                at = i;
            }
        }
    }
    try testing.expectEqual(@as(u32, 1564), capped(2240, 960).w);
    try testing.expectEqual(@as(u32, 670), capped(2240, 960).h);
}
