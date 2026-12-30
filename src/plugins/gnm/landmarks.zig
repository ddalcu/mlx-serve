//! GLR-small uses the same single-thread CPU implementation as the capture
//! oracle. Even a subpixel change can change the next integer crop.
const std = @import("std");
const crop = @import("crop.zig");
const gmr = @import("gmr.zig");
const gpa = std.heap.c_allocator;
const H = ?*anyopaque;
const Destroy = *const fn (H) callconv(.c) void;
const Get = *const fn (H, usize, *H) callconv(.c) c_int;

pub const digest = "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174";
pub const runtime_digest = "e46868dcb5f2254075ec7bcf631acad4c826eb70c94fe96e9c91faa2b4d12a01";

pub const Api = struct {
    CreateEnvironment: *const fn (c_int, H, *H) callconv(.c) c_int,
    DestroyEnvironment: Destroy,
    CreateModelFromBuffer: *const fn (H, [*]const u8, usize, *H) callconv(.c) c_int,
    DestroyModel: Destroy,
    CreateOptions: *const fn (*H) callconv(.c) c_int,
    DestroyOptions: Destroy,
    SetOptionsHardwareAccelerators: *const fn (H, c_int) callconv(.c) c_int,
    CreateCompiledModel: *const fn (H, H, H, *H) callconv(.c) c_int,
    DestroyCompiledModel: Destroy,
    GetModelSubgraph: Get,
    GetSubgraphInput: Get,
    GetSubgraphOutput: Get,
    GetRankedTensorType: *const fn (H, *anyopaque) callconv(.c) c_int,
    CreateTensorBufferFromHostMemory: *const fn (*const anyopaque, *anyopaque, usize, H, *H) callconv(.c) c_int,
    DestroyTensorBuffer: Destroy,
    RunCompiledModel: *const fn (H, usize, usize, [*]H, usize, [*]H) callconv(.c) c_int,

    pub fn bind(handle: *anyopaque) !Api {
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |name| {
            const sym = std.c.dlsym(handle, "LiteRt" ++ name) orelse return error.BadDetectorRuntime;
            @field(api, name) = @ptrCast(@alignCast(sym));
        }
        return api;
    }
};
fn check(rc: c_int) !void {
    if (rc != 0) return error.DetectorFailed;
}

pub const Detector = struct {
    api: *const Api,
    env: H = null,
    model: H = null,
    compiled: H = null,
    buffers: [3]H = @splat(null),
    pixels: [448 * 448 * 3]u8 align(64) = undefined,
    landmarks: [729][2]f32 align(64) = undefined,
    variances: [729]f32 align(64) = undefined,

    pub fn init(api: *const Api, bytes: []const u8) !*Detector {
        const d = try gpa.create(Detector);
        d.* = .{ .api = api };
        errdefer d.deinit();
        try check(api.CreateEnvironment(0, null, &d.env));
        try check(api.CreateModelFromBuffer(d.env, bytes.ptr, bytes.len, &d.model));
        var opts: H = null;
        try check(api.CreateOptions(&opts));
        defer api.DestroyOptions(opts);
        try check(api.SetOptionsHardwareAccelerators(opts, 1));
        try check(api.CreateCompiledModel(d.env, d.model, opts, &d.compiled));
        var graph: H = null;
        try check(api.GetModelSubgraph(d.model, 0, &graph));
        inline for (.{ &d.pixels, &d.landmarks, &d.variances }, 0..) |buf, i| {
            var tensor: H = null;
            const get = if (i == 0) api.GetSubgraphInput else api.GetSubgraphOutput;
            try check(get(graph, i -| 1, &tensor));
            var desc: [256]u8 align(16) = undefined;
            try check(api.GetRankedTensorType(tensor, &desc));
            try check(api.CreateTensorBufferFromHostMemory(&desc, buf, @sizeOf(@TypeOf(buf.*)), null, &d.buffers[i]));
        }
        return d;
    }

    pub fn deinit(d: *Detector) void {
        for (d.buffers) |b| if (b != null) d.api.DestroyTensorBuffer(b);
        if (d.compiled != null) d.api.DestroyCompiledModel(d.compiled);
        if (d.model != null) d.api.DestroyModel(d.model);
        if (d.env != null) d.api.DestroyEnvironment(d.env);
        gpa.destroy(d);
    }

    pub fn detect(d: *Detector, im: crop.Image, out: *gmr.Crop) !void {
        const full = im.box();
        var roi = full.square(1);
        var previous: ?crop.Box = null;
        for (0..3) |_| {
            try im.extract(gpa, roi, 448, &d.pixels);
            try check(d.api.RunCompiledModel(d.compiled, 0, 1, &d.buffers, 2, d.buffers[1..].ptr));
            var lo: crop.Vec = @splat(std.math.inf(f32));
            var hi: crop.Vec = -lo;
            const factor = roi.size / @as(crop.Vec, @splat(448));
            for (d.landmarks, d.variances) |p, v| {
                if (!std.math.isFinite(p[0]) or !std.math.isFinite(p[1]) or !(v >= 0)) return error.NoFace;
                const xy = @as(crop.Vec, p) * factor + roi.origin;
                lo = @min(lo, xy);
                hi = @max(hi, xy);
            }
            const box = crop.Box{ .origin = lo, .size = hi - lo };
            if (@reduce(.Min, box.size) < 1 or @reduce(.Min, hi) <= 0 or @reduce(.Min, full.size - lo) <= 0 or @reduce(.Max, box.size) > 32767) return error.NoFace;
            roi = box.square(1.2);
            if (previous) |prev| if (prev.iou(box) >= 0.95) break;
            previous = box;
        }
        try im.extract(gpa, roi, 252, &out.rgb);
        const scale = 252 / roi.size[0];
        const diag = @sqrt(@reduce(.Add, full.size * full.size));
        const focal: f32 = @floatCast(@as(f64, diag) * 0.8660254037844386);
        const f: f32 = @floatCast(@as(f64, scale) * focal);
        inline for (0..2) |j| {
            const center: f32 = @floatCast(0.5 * @as(f64, full.size[j]) * scale - @as(f64, roi.origin[j] * scale));
            out.camera[j] = (126 - center) / f;
        }
        out.camera[2] = 252 / f;
    }
};
