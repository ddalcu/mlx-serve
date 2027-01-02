//! A media plugin's fixture staged on disk and loaded through its table on the CPU stream, for plugin tests: run a
//! job and read what `encode` returns.

const std = @import("std");
const media_abi = @import("../../abi/media.zig");
const fixture = @import("fixture.zig");
const lora = @import("../weights/lora.zig");
const mlx = @import("../../mlx/ffi.zig");

const testing = std.testing;

/// Whether this machine has less RAM than plugin root `M`'s fixture job needs (`pub const test_min_ram_gib`); says so
/// by name when it does, so the caller skips.
pub fn ramShort(comptime M: type) bool {
    if (!@hasDecl(M, "test_min_ram_gib")) return false;
    const ram = std.process.totalSystemMemory() catch return false;
    if (ram >= @as(u64, M.test_min_ram_gib) << 30) return false;
    std.debug.print("skip: {s}'s fixture job needs {d} GiB of RAM, this machine has {d}\n", .{ M.plugin.name, M.test_min_ram_gib, ram >> 30 });
    return true;
}

pub fn MediaPack(comptime M: type) type {
    return struct {
        tmp: testing.TmpDir,
        mem: fixture.MemDir,
        stream: mlx.mlx_stream,
        engine: *anyopaque,
        fx: fixture.Fixture,

        /// `a` must outlive the pack (an arena).
        pub fn open(a: std.mem.Allocator) !@This() {
            return openFixture(a, try M.conformanceFixture(a));
        }

        /// The same, on a fixture the test built (a variant of the conformance pack).
        pub fn openFixture(a: std.mem.Allocator, fx: fixture.Fixture) !@This() {
            if (ramShort(M)) return error.SkipZigTest;
            var tmp = testing.tmpDir(.{});
            errdefer tmp.cleanup();
            for (fx.files) |f| {
                if (std.fs.path.dirname(f.name)) |d| try tmp.dir.createDirPath(testing.io, d);
                try tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
            }
            const buf = try a.alloc(u8, std.fs.max_path_bytes);
            const path = buf[0..try tmp.dir.realPath(testing.io, buf)];
            var self: @This() = .{ .tmp = tmp, .mem = .{ .files = fx.files }, .stream = mlx.mlx_default_cpu_stream_new(), .engine = undefined, .fx = fx };
            const dir = self.mem.packDir();
            var why: media_abi.Verdict = .{};
            self.engine = M.table.load(&.{ .model_dir = .of(path), .dir = &dir, .stream = .{ .ctx = self.stream.ctx } }, &why) orelse {
                std.debug.print("media pack {s}: load: {s}\n", .{ M.plugin.name, why.why.slice() });
                _ = mlx.mlx_stream_free(self.stream);
                return error.LoadFailed;
            };
            return self;
        }

        pub fn close(self: *@This()) void {
            M.table.unload(self.engine);
            _ = mlx.mlx_stream_free(self.stream);
            self.tmp.cleanup();
        }

        /// One job on `body`; the encoded result (owned by the plugin until its next job), or the refusal.
        pub fn run(self: *@This(), body: []const u8) !Outcome {
            return self.runInputs(body, &.{});
        }

        pub const Outcome = union(enum) { ok: []const u8, refused: media_abi.Verdict };

        pub const PreviewCapture = struct {
            a: std.mem.Allocator,
            count: u32 = 0,
            plain_count: u32 = 0,
            last_w: u32 = 0,
            last_h: u32 = 0,
            last_step: u32 = 0,
            last_total: u32 = 0,
            last_mime: []u8 = &.{},
            last_jpeg: []u8 = &.{},

            pub fn deinit(self: *@This()) void {
                self.a.free(self.last_mime);
                self.a.free(self.last_jpeg);
                self.* = .{ .a = self.a };
            }

            fn report(ctx: ?*anyopaque, stage: media_abi.Str, _: u32, _: u32) callconv(.c) void {
                if (std.mem.eql(u8, stage.slice(), "Generating")) {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    self.plain_count += 1;
                }
            }

            fn boundary(_: ?*anyopaque) callconv(.c) bool {
                return false;
            }

            fn preview(ctx: ?*anyopaque, _: media_abi.Str, step: u32, total: u32, frame: *const media_abi.PreviewFrame) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(ctx.?));
                self.count += 1;
                self.last_w = frame.w;
                self.last_h = frame.h;
                self.last_step = step;
                self.last_total = total;
                self.a.free(self.last_mime);
                self.last_mime = self.a.dupe(u8, frame.mime.slice()) catch &.{};
                self.a.free(self.last_jpeg);
                self.last_jpeg = self.a.dupe(u8, frame.bytes.slice()) catch &.{};
            }
        };

        /// A job with uploads (`media.Request.inputs`).
        pub fn runInputs(self: *@This(), body: []const u8, inputs: []const media_abi.Str) !Outcome {
            const Quiet = struct {
                fn report(_: ?*anyopaque, _: media_abi.Str, _: u32, _: u32) callconv(.c) void {}
                fn boundary(_: ?*anyopaque) callconv(.c) bool {
                    return false;
                }
            };
            const progress: media_abi.Progress = .{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary };
            return self.runWithProgress(body, inputs, &progress);
        }

        /// A job with uploads and per-step preview capture enabled.
        pub fn runInputsWithPreview(self: *@This(), body: []const u8, inputs: []const media_abi.Str, opts: media_abi.PreviewOpts, capture: *PreviewCapture) !Outcome {
            const progress: media_abi.Progress = .{
                .ctx = capture,
                .report = PreviewCapture.report,
                .boundary = PreviewCapture.boundary,
                .preview_opts = opts,
                .preview = PreviewCapture.preview,
            };
            return self.runWithProgress(body, inputs, &progress);
        }

        /// The client leaves `polls` boundary checks after `stage` is first reported ("" is the report that opens the
        /// response): the job must end as its leaving, having reported nothing past `stage`.
        pub fn expectLeaves(self: *@This(), body: []const u8, inputs: []const media_abi.Str, stage: []const u8, polls: u32) !void {
            const Client = struct {
                stage: []const u8,
                polls: u32,
                seen: bool = false,
                gone: bool = false,
                reports_after: u32 = 0,
                fn report(ctx: ?*anyopaque, name: media_abi.Str, _: u32, _: u32) callconv(.c) void {
                    const c: *@This() = @ptrCast(@alignCast(ctx.?));
                    if (c.seen) c.reports_after += 1;
                    if (std.mem.eql(u8, name.slice(), c.stage)) c.seen = true;
                }
                fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
                    const c: *@This() = @ptrCast(@alignCast(ctx.?));
                    if (!c.seen or c.gone) return c.gone;
                    if (c.polls == 0) c.gone = true else c.polls -= 1;
                    return c.gone;
                }
            };
            var client: Client = .{ .stage = stage, .polls = polls };
            const progress: media_abi.Progress = .{ .ctx = &client, .report = Client.report, .boundary = Client.boundary };
            const outcome = try self.runWithProgress(body, inputs, &progress);
            try testing.expect(outcome == .refused);
            try testing.expectEqualStrings("the client left", outcome.refused.why.slice());
            try testing.expectEqual(0, client.reports_after);
        }

        /// Opt-in per-step preview contract: enabled produces valid JPEGs on every Generating step; disabled emits none.
        pub fn expectLivePreview(self: *@This(), body: []const u8) !void {
            var cap_on = PreviewCapture{ .a = testing.allocator };
            defer cap_on.deinit();
            _ = (try self.runInputsWithPreview(body, &.{}, .{ .enabled = true, .max_side = 128 }, &cap_on)).ok;
            try testing.expect(cap_on.count > 0);
            try testing.expectEqual(@as(u32, 0), cap_on.plain_count);
            try testing.expect(cap_on.last_jpeg.len > 2 and cap_on.last_jpeg[0] == 0xFF and cap_on.last_jpeg[1] == 0xD8);
            try testing.expectEqualStrings("image/jpeg", cap_on.last_mime);
            try testing.expect(cap_on.last_w > 0 and cap_on.last_h > 0 and @max(cap_on.last_w, cap_on.last_h) <= 128);

            var cap_off = PreviewCapture{ .a = testing.allocator };
            defer cap_off.deinit();
            _ = (try self.runInputsWithPreview(body, &.{}, .{ .enabled = false, .max_side = 128 }, &cap_off)).ok;
            try testing.expectEqual(@as(u32, 0), cap_off.count);
            try testing.expectEqual(cap_on.count, cap_off.plain_count);
        }

        /// A rank-1 adapter on the square `module` (`dim` wide), in the pack's folder. `a` is the pack's arena.
        pub fn writeAdapter(self: *@This(), a: std.mem.Allocator, comptime module: []const u8, comptime dim: c_int) ![]const u8 {
            const row: [dim]f32 = @splat(0.3);
            var pbuf: [std.fs.max_path_bytes]u8 = undefined;
            const path = try std.fs.path.join(a, &.{ pbuf[0..try self.tmp.dir.realPath(testing.io, &pbuf)], "adapter.safetensors" });
            try lora.writeTestAdapter(a, path, &.{
                .{ .key = module ++ ".lora_A.weight", .vals = &row, .shape = &.{ 1, dim } },
                .{ .key = module ++ ".lora_B.weight", .vals = &row, .shape = &.{ dim, 1 } },
            });
            return path;
        }

        /// `lora_start_steps` on the fixture's two-step job, with an adapter on `module`.
        pub fn expectLoraStarts(self: *@This(), a: std.mem.Allocator, comptime module: []const u8, comptime dim: c_int) !void {
            const path = try self.writeAdapter(a, module, dim);
            const Job = struct {
                fn body(al: std.mem.Allocator, base: []const u8, p: []const u8, start: u32) ![]const u8 {
                    return std.fmt.allocPrint(al, "{s},\"lora_paths\":[\"{s}\"],\"lora_start_steps\":[{d}]}}", .{ base[0 .. base.len - 1], p, start });
                }
            };
            const set: []const media_abi.Lora = &.{.{ .path = .of(path), .scale = 1 }};
            const off = try a.dupe(u8, (try self.run(self.fx.body)).ok);
            try testing.expect(M.table.set_loras.?(self.engine, .of(set)).isOk());
            const on = try a.dupe(u8, (try self.run(self.fx.body)).ok);
            try testing.expect(!std.mem.eql(u8, off, on));
            try testing.expectEqualSlices(u8, on, (try self.run(try Job.body(a, self.fx.body, path, 0))).ok);

            const late_body = try Job.body(a, self.fx.body, path, 1);
            const late = try a.dupe(u8, (try self.run(late_body)).ok);
            try testing.expect(!std.mem.eql(u8, late, off) and !std.mem.eql(u8, late, on));
            try testing.expect((try self.run(try Job.body(a, self.fx.body, path, 2))).refused.code == .unsupported);

            // The host's next `set_loras` reuses the stack, so a job that ends early must leave it attached.
            try self.expectLeaves(late_body, &.{}, "Generating", 0);
            try testing.expect(M.table.set_loras.?(self.engine, .of(set)).isOk());
            try testing.expectEqualSlices(u8, on, (try self.run(self.fx.body)).ok);
            try testing.expect(M.table.set_loras.?(self.engine, .{}).isOk());
            try testing.expectEqualSlices(u8, off, (try self.run(self.fx.body)).ok);
        }

        pub fn runWithProgress(self: *@This(), body: []const u8, inputs: []const media_abi.Str, progress: *const media_abi.Progress) !Outcome {
            const dir = self.mem.packDir();
            var message: [256]u8 = undefined;
            var len: usize = 0;
            const req: media_abi.Request = .{
                .body = .of(body),
                .inputs = .{ .ptr = inputs.ptr, .len = inputs.len },
                .dir = &dir,
                .message = .{ .ptr = &message, .cap = message.len, .len = &len },
            };
            const v = M.table.step(self.engine, &req, progress);
            if (!v.isOk()) return .{ .refused = v };
            try testing.expectEqualStrings("", message[0..len]);
            var out: media_abi.Str = .{};
            const e = M.table.encode(self.engine, &out);
            if (!e.isOk()) return .{ .refused = e };
            return .{ .ok = out.slice() };
        }
    };
}
