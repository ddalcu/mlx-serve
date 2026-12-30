//! A loaded media plugin on `LoadedModel.media_plugin`: its table, its handle and the pack it read, plus the bills and
//! the machine facts the table's bill functions take. Load, job and unload run on the inference thread.

const std = @import("std");
const abi = @import("../../../abi/media.zig");
const mlx = @import("../../../mlx/ffi.zig");
const w8a8 = @import("../../../sdk/blocks/dit/w8a8.zig");
const mxfp8 = @import("../../../sdk/blocks/linear/mxfp8_cuda.zig");
const ane = @import("../../../sdk/ane/offload.zig");
const log = @import("../../../sdk/util/log.zig");
const system = @import("../../../sdk/util/system.zig");
const served = @import("served.zig");
const low_mem = @import("../low_mem.zig");
const status = @import("../../status.zig");
const gen = @import("../gen.zig");
const FsPackDir = @import("../../registry/pack_dir.zig").FsPackDir;

pub const MediaTable = abi.MediaTable;

/// The launch and machine facts a bill reads.
pub fn machine() abi.Machine {
    return .{
        .gpu_working_set = system.deviceWorkingSet(),
        .w8a8 = w8a8.w8a8State().enabled and w8a8.nax(),
        .ane_image = ane.aneState().media_offload.image,
        .ane_video = ane.aneState().media_offload.video,
        .ane_audio = ane.aneState().media_offload.audio,
        .low_mem = low_mem.default(),
        .ram_total = status.getTotalMemBytes(),
        .ram_available = status.getAvailableMemBytes(),
        .mxfp8 = mxfp8.enabled(),
    };
}

/// The plugin's own name for the last load it refused on this thread (an `@errorName`, static).
threadlocal var refused_load: ?[]const u8 = null;

/// The name a failed load reports (registry `error_name`, the named 503): the plugin's own for a refused plugin load.
pub fn loadErrorName(err: anyerror) []const u8 {
    if (err == error.MediaPluginLoadFailed) if (refused_load) |n| return n;
    return @errorName(err);
}

/// `t`'s load peak for the pack in `dir`.
pub fn billLoad(io: std.Io, dir: std.Io.Dir, t: *const MediaTable) u64 {
    const fs: FsPackDir = .{ .io = io, .root = dir };
    const m = machine();
    return t.bill_load(&fs.packDir(), &m);
}

/// `t`'s caps for the pack in `dir`.
pub fn caps(io: std.Io, dir: std.Io.Dir, t: *const MediaTable) abi.MediaCaps {
    const fs: FsPackDir = .{ .io = io, .root = dir };
    var out: abi.MediaCaps = .{};
    t.caps(&fs.packDir(), &out);
    return out;
}

pub const Engine = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    table: *const MediaTable,
    handle: *anyopaque,
    /// The pack's folder, open for the plugin's lifetime: request bills and jobs read it (`pack`).
    dir: std.Io.Dir,
    fs: FsPackDir,
    pack: abi.PackDir,
    caps: abi.MediaCaps = .{},
    /// Read at load, on the inference thread: request bills reuse it off that thread.
    machine: abi.Machine = .{},
    /// Decision plugins: how long a pass waits for more requests to merge.
    batch_window_us: u32 = 0,

    /// Loads the pack at `model_dir` through `t` on stream `s`; a refusal is logged with the plugin's reason.
    pub fn load(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, t: *const MediaTable, s: mlx.mlx_stream) !*Engine {
        if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.FileNotFound; // openDirAbsolute UB class
        var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
        errdefer dir.close(io);
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        const fs: FsPackDir = .{ .io = io, .root = dir };
        const pd = fs.packDir();
        const m = machine();
        const window = if (t.modality == .decision) gen.decisionBatchWindowUs() else 0;
        var settings_buf: [128]u8 = undefined;
        const settings = if (t.modality == .decision) gen.decisionSettingsJson(&settings_buf, window) else "";
        var why: abi.Verdict = .{};
        const handle = t.load(&.{
            .model_dir = .of(model_dir),
            .dir = &pd,
            .settings_json = .of(settings),
            .stream = .{ .ctx = s.ctx },
            .host = @import("../../../sdk/host_process.zig").process() catch null,
            .machine = &m,
        }, &why) orelse {
            log.err("[gen] {s} does not load: {s}\n", .{ t.name.slice(), why.why.slice() });
            if (why.code == .busy) return error.OutOfMemory;
            refused_load = why.why.slice();
            return error.MediaPluginLoadFailed;
        };
        self.* = .{ .allocator = allocator, .io = io, .table = t, .handle = handle, .dir = dir, .fs = fs, .pack = undefined, .machine = m, .batch_window_us = window };
        self.pack = self.fs.packDir();
        t.caps(&pd, &self.caps);
        log.info("[gen] {s} ready through its plugin table\n", .{t.name.slice()});
        if (t.modality == .decision) log.info("[decision] {s} engine ready\n", .{t.name.slice()});
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.table.unload(self.handle);
        self.dir.close(self.io);
        self.allocator.destroy(self);
    }

    /// The scheduler's reserve for one request (`GenRequest.peak_bytes`): the request's whole peak, or 0 (the load
    /// bill covers it).
    pub fn requestPeak(self: *const Engine, body: []const u8) u64 {
        return self.table.bill_request(&self.pack, &self.machine, .of(body));
    }

    /// Whether `e` (a model's plugin slot) serves modality `m` (the host's `Modality`).
    pub fn serves(e: ?*const Engine, m: anytype) bool {
        const p = e orelse return false;
        return served.modalityAs(@TypeOf(m), p.table) == m;
    }

    /// Whether `e` serves the audio route named `route` ("speech", "music" or "sound").
    pub fn servesRoute(e: ?*const Engine, comptime route: []const u8) bool {
        const p = e orelse return false;
        return p.table.modality == .audio and @field(p.caps.routes, route);
    }
};

// Bar: a media plugin's load gets the process's `Host` table, so an outside decision plugin can ask it for a trunk.
test "media engine: a plugin's load is handed the published Host table" {
    const host_abi = @import("../../../abi/host.zig");
    const host_process = @import("../../../sdk/host_process.zig");
    const Fake = struct {
        var seen: ?*const host_abi.Host = null;
        var byte: u8 = 0;
        fn claims(_: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
            return .no;
        }
        fn capsOf(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
            out.* = .{};
        }
        fn bill(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
            return 1;
        }
        fn billReq(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
            return 0;
        }
        fn load(ctx: *const abi.LoadCtx, _: *abi.Verdict) callconv(.c) ?*anyopaque {
            seen = ctx.host;
            return &byte;
        }
        fn unload(_: *anyopaque) callconv(.c) void {}
        fn step(_: *anyopaque, _: *const abi.Request, _: *const abi.Progress) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn encode(_: *anyopaque, _: *abi.Str) callconv(.c) abi.Verdict {
            return .ok;
        }
        const table: MediaTable = .{ .name = .of("fake"), .claims = &claims, .required_file = .{}, .modality = .audio, .caps = &capsOf, .bill_load = &bill, .bill_request = &billReq, .load = &load, .unload = &unload, .step = &step, .encode = &encode };
    };
    var b: host_process.Builtin = undefined;
    b.init(.{ .allocator = std.testing.allocator });
    defer b.deinit();
    const saved = host_process.published.get().host;
    defer host_process.published.get().host = saved;
    host_process.published.get().host = b.host();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    const e = try Engine.load(std.testing.io, std.testing.allocator, dir, &Fake.table, mlx.gpuStream());
    defer e.deinit();
    try std.testing.expectEqual(@as(?*const host_abi.Host, b.host()), Fake.seen);
}
