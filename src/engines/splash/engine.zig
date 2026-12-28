//! Splash (github.com/incoai/splash, Apache-2.0) behind `abi/engine.zig`: drives Splash's native Metal 4 + DFlash2
//! runtime (`splash serve-native`) over stdin/stdout binary frames (protocol v21). No Python, no MLX calls; the
//! host keeps HTTP, Jinja templates, tokenizers, tool-call parsing and admission.

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../../abi/engine.zig");
const log = @import("../../sdk/util/log.zig");
const proto = @import("protocol.zig");
const families = @import("families.zig");

const gpa = std.heap.smp_allocator;

/// Load-time settings passed via `abi.Open.settings_json` from `engine_load.zig`.
pub const Settings = struct {
    drafter: ?[]const u8 = null,
    /// Model discovery directories searched for a family's DFlash2 draft beside `~/.mlx-serve/drafters/`.
    search_roots: []const []const u8 = &.{},
    /// Optional `--kv-format` override (`"int8"`, `"bf16"`, `"nvfp4"`). Empty = Splash default (`int8`).
    kv_format: []const u8 = "",
    /// Optional `--activations` override (`"auto"` or `"bf16"`). Empty = Splash default (`auto`).
    activations: []const u8 = "",
    /// Optional `--ple-memory` byte count (0 = Splash auto).
    ple_memory_bytes: u64 = 0,
    /// Whether to load the checkpoint's vision tower (matches `--no-vision`).
    load_vision: bool = true,
};

pub const table: abi.Engine = .{
    .probe = probe,
    .load_bytes = loadBytes,
    .open = open,
    .close = close,
    .submit = submit,
    .cancel = cancel,
    .step = null,
    .status = status,
    .memory = memory,
    .report_json = null,
    .trim = trim,
    .media_rows = mediaRows,
    .embed = null,
    .decide = null,
    .tokenize = null,
    .token_bytes = null,
    .chat_template = null,
    .render = null,
    .context_for = contextFor,
};

/// Fast probe (no per-model subprocess): macOS M3+/26.4+ with staged `splash`, matching one of Splash's 8 families,
/// supported quantization, and a DFlash2 draft on disk (in `~/.mlx-serve/drafters/`, model dirs, or HF cache).
pub fn probe(model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool {
    return probeWithRoots(abi.items(u8, model_dir), abi.items(u8, config_json), null, &.{}, out);
}

pub fn probeWithRoots(
    dir: []const u8,
    config_json: []const u8,
    explicit_drafter: ?[]const u8,
    search_roots: []const []const u8,
    out: *abi.Verdict,
) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    if (!families.available(io, gpa)) {
        out.* = abi.Verdict.refuse(.unsupported, "Splash requires macOS 26.4+ on M3+ with staged splash binary");
        return false;
    }
    const fam = families.matchDir(io, gpa, dir, config_json) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "model architecture or quantization is not served by Splash");
        return false;
    };
    const draft = families.findDraft(io, gpa, fam, dir, explicit_drafter, search_roots) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "no matching DFlash2 draft found on disk for Splash");
        return false;
    };
    gpa.free(draft);
    return true;
}

fn dirSafetensorsBytes(io: std.Io, dir: []const u8) u64 {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |e| {
        if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        const st = d.statFile(io, e.name, .{}) catch continue;
        total += st.size;
    }
    return total;
}

fn loadBytes(o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = abi.items(u8, o.model_dir);
    const cfg = abi.items(u8, o.config_json);
    const fam = families.matchDir(io, gpa, dir, cfg) orelse
        return abi.Verdict.refuse(.unsupported, "model architecture is not served by Splash");
    var settings_parsed = parseSettings(abi.items(u8, o.settings_json));
    defer if (settings_parsed) |*p| p.deinit();
    const s = if (settings_parsed) |p| p.value else Settings{};
    const draft = families.findDraft(io, gpa, fam, dir, s.drafter, s.search_roots) orelse
        return abi.Verdict.refuse(.unsupported, "no matching DFlash2 draft found on disk for Splash");
    defer gpa.free(draft);
    bytes.* = dirSafetensorsBytes(io, dir) + dirSafetensorsBytes(io, draft);
    return .{};
}

fn contextFor(o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict {
    const io = std.Io.Threaded.global_single_threaded.io();
    const fam = families.matchDir(io, gpa, abi.items(u8, o.model_dir), abi.items(u8, o.config_json)) orelse
        return abi.Verdict.refuse(.unsupported, "model architecture is not served by Splash");
    const cap = fam.maxContext();
    out.* = if (o.context > 0) @min(o.context, cap) else cap;
    return .{};
}

fn parseSettings(json: []const u8) ?std.json.Parsed(Settings) {
    if (json.len == 0) return null;
    return std.json.parseFromSlice(Settings, gpa, json, .{ .ignore_unknown_fields = true }) catch null;
}

const LiveReq = struct {
    sink: abi.Sink,
    started: bool = false,
    stopped: bool = false,
    progress_reported: u32 = 0,
    eos_buf: [16]u32 = undefined,
    eos_len: u8 = 0,
    /// Prepared uint8 RGB pixel buffers per image span; freed when the request finishes or errors.
    span_pixels: [][]u8 = &.{},

    fn eosSlice(self: *const LiveReq) []const u32 {
        return self.eos_buf[0..self.eos_len];
    }

    fn freeSpanPixels(self: *LiveReq) void {
        for (self.span_pixels) |px| gpa.free(px);
        if (self.span_pixels.len > 0) gpa.free(self.span_pixels);
        self.span_pixels = &.{};
    }
};

const EosTrim = struct {
    emit: []const u32,
    hit_eos: bool,
};

/// Truncates `tokens` before the first EOS token id; Splash appends the stop token to its final `Tokens`
/// frame whereas `abi.Engine` omits EOS tokens from `.tokens` events.
fn trimAtEos(tokens: []const u32, eos: []const u32) EosTrim {
    if (eos.len == 0) return .{ .emit = tokens, .hit_eos = false };
    for (tokens, 0..) |tok, i| {
        for (eos) |e| {
            if (tok == e) return .{ .emit = tokens[0..i], .hit_eos = true };
        }
    }
    return .{ .emit = tokens, .hit_eos = false };
}

const State = struct {
    threaded: std.Io.Threaded,
    io: std.Io,
    child: std.process.Child,
    assembly_dir: []u8,
    family: families.Family,
    host: abi.Host,
    caps: abi.Caps,
    eos: []u32,
    startup_buf: [192]u8 = undefined,
    startup_len: usize = 0,

    write_mu: std.Io.Mutex = .init,
    write_buf: std.ArrayList(u8) = .empty,

    mu: std.Io.Mutex = .init,
    active: std.AutoHashMapUnmanaged(u64, LiveReq) = .empty,
    closing: bool = false,
    unhealthy: bool = false,

    resident_bytes: std.atomic.Value(u64) = .init(0),
    next_salt: std.atomic.Value(u64) = .init(1),
    next_corr: std.atomic.Value(u64) = .init(1),

    reader_thread: ?std.Thread = null,
    stderr_thread: ?std.Thread = null,
};

fn stateOf(h: *anyopaque) *State {
    return @ptrCast(@alignCast(h));
}

fn readExact(file: std.Io.File, io: std.Io, buf: []u8) !void {
    var off: usize = 0;
    while (off < buf.len) {
        const n = try file.readStreaming(io, &.{buf[off..]});
        if (n == 0) return error.EndOfStream;
        off += n;
    }
}

fn writeAll(file: std.Io.File, io: std.Io, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = try file.writeStreaming(io, &.{}, &.{data[off..]}, 1);
        if (n == 0) return error.BrokenPipe;
        off += n;
    }
}

fn readOneFrame(file: std.Io.File, io: std.Io, payload_buf: *std.ArrayList(u8)) !proto.Header {
    var hbuf: [proto.HEADER_BYTES]u8 = undefined;
    try readExact(file, io, &hbuf);
    const hdr = try proto.decodeHeader(&hbuf);
    const len: usize = @intCast(hdr.payload_len);
    try payload_buf.resize(gpa, len);
    if (len > 0) try readExact(file, io, payload_buf.items);
    return hdr;
}

fn stderrPump(st: *State) void {
    const file = st.child.stderr orelse return;
    var chunk: [2048]u8 = undefined;
    var line: std.ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    while (true) {
        const n = file.readStreaming(st.io, &.{&chunk}) catch break;
        if (n == 0) break;
        for (chunk[0..n]) |c| {
            if (c == '\n') {
                if (line.items.len > 0) {
                    const is_err = std.mem.startsWith(u8, line.items, "error:");
                    st.host.log(st.host.ctx, if (is_err) 0 else 1, abi.span(u8, line.items));
                    line.clearRetainingCapacity();
                }
            } else if (c != '\r' and line.items.len < 4096) {
                line.append(gpa, c) catch {};
            }
        }
    }
    if (line.items.len > 0) st.host.log(st.host.ctx, 1, abi.span(u8, line.items));
}

fn failAllActive(st: *State, comptime why: []const u8) void {
    var drained: std.ArrayList(struct { id: u64, sink: abi.Sink }) = .empty;
    defer drained.deinit(gpa);
    st.mu.lockUncancelable(st.io);
    st.unhealthy = true;
    var it = st.active.iterator();
    while (it.next()) |e| {
        e.value_ptr.freeSpanPixels();
        drained.append(gpa, .{ .id = e.key_ptr.*, .sink = e.value_ptr.sink }) catch {};
    }
    st.active.clearRetainingCapacity();
    st.mu.unlock(st.io);

    const ev: abi.Event = .{
        .kind = .finished,
        .reason = .failed,
        .verdict = abi.Verdict.refuse(.failed, why),
    };
    for (drained.items) |item| _ = item.sink.event(item.sink.ctx, item.id, &ev);
}

fn sendControl(st: *State, frame_type: proto.FrameType, value: u64) void {
    const frame = proto.encodeU64Frame(frame_type, value);
    st.write_mu.lockUncancelable(st.io);
    defer st.write_mu.unlock(st.io);
    if (st.child.stdin) |f| writeAll(f, st.io, &frame) catch {};
}

fn readerLoop(st: *State) void {
    const stdout = st.child.stdout orelse return;
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(gpa);

    while (true) {
        const hdr = readOneFrame(stdout, st.io, &payload) catch |err| {
            st.mu.lockUncancelable(st.io);
            const closing = st.closing;
            st.mu.unlock(st.io);
            if (!closing) {
                log.err("[splash] native transport read ended: {s}\n", .{@errorName(err)});
                failAllActive(st, "Splash native process exited unexpectedly");
            }
            return;
        };
        const ev = proto.decodeEvent(hdr.frame_type, payload.items, &scratch, gpa) catch |err| {
            log.err("[splash] protocol decode error: {s}\n", .{@errorName(err)});
            failAllActive(st, "Splash protocol decode error");
            return;
        };
        switch (ev) {
            .start => |s| {
                st.mu.lockUncancelable(st.io);
                const sink_opt: ?abi.Sink = if (st.active.getPtr(s.request_id)) |r| blk: {
                    r.started = true;
                    break :blk r.sink;
                } else null;
                st.mu.unlock(st.io);
                if (sink_opt) |sink| {
                    const out_ev: abi.Event = .{ .kind = .prefilled, .cached = s.matched_prompt_tokens };
                    if (sink.event(sink.ctx, s.request_id, &out_ev) == .stop) sendControl(st, .cancel, s.request_id);
                }
            },
            .prompt_progress => |pp| {
                var delta: u32 = 0;
                st.mu.lockUncancelable(st.io);
                if (st.active.getPtr(pp.request_id)) |r| {
                    if (pp.processed_tokens > r.progress_reported) {
                        delta = pp.processed_tokens - r.progress_reported;
                        r.progress_reported = pp.processed_tokens;
                    }
                }
                st.mu.unlock(st.io);
                if (delta > 0) {
                    if (st.host.progress) |pf| pf(st.host.ctx, .prefill_done, @intCast(delta));
                }
            },
            .pixels_request => |pr| {
                const SpanSlice = struct { idx: u32, pixels: []const u8 };
                var to_send: std.ArrayList(SpanSlice) = .empty;
                defer to_send.deinit(gpa);
                st.mu.lockUncancelable(st.io);
                if (st.active.getPtr(pr.request_id)) |r| {
                    for (pr.spans) |idx| {
                        if (idx < r.span_pixels.len) {
                            to_send.append(gpa, .{ .idx = idx, .pixels = r.span_pixels[idx] }) catch {};
                        }
                    }
                }
                st.mu.unlock(st.io);
                // Safe without holding st.mu: `span_pixels` is only freed on `.done`/`.err` in this thread
                // or in `close` after joining this thread.
                for (to_send.items) |item| {
                    st.write_mu.lockUncancelable(st.io);
                    st.write_buf.clearRetainingCapacity();
                    const enc_ok = if (proto.appendImagePixelsFrame(gpa, &st.write_buf, pr.request_id, item.idx, item.pixels)) true else |_| false;
                    if (enc_ok) {
                        if (st.child.stdin) |f| writeAll(f, st.io, st.write_buf.items) catch {};
                    }
                    st.write_mu.unlock(st.io);
                }
            },
            .tokens => |t| {
                var sink_opt: ?abi.Sink = null;
                var trim_res: EosTrim = .{ .emit = &.{}, .hit_eos = false };
                st.mu.lockUncancelable(st.io);
                if (st.active.getPtr(t.request_id)) |r| {
                    if (!r.stopped) {
                        trim_res = trimAtEos(t.tokens, r.eosSlice());
                        if (trim_res.hit_eos) r.stopped = true;
                        sink_opt = r.sink;
                    }
                }
                st.mu.unlock(st.io);
                if (sink_opt) |sink| {
                    var want_stop = trim_res.hit_eos;
                    if (trim_res.emit.len > 0) {
                        const out_ev: abi.Event = .{
                            .kind = .tokens,
                            .tokens = abi.span(u32, trim_res.emit),
                        };
                        if (sink.event(sink.ctx, t.request_id, &out_ev) == .stop) want_stop = true;
                    }
                    if (want_stop) sendControl(st, .stop, t.request_id);
                }
            },
            .done => |d| {
                st.mu.lockUncancelable(st.io);
                const removed = st.active.fetchRemove(d.request_id);
                st.mu.unlock(st.io);
                if (removed) |kv| {
                    var val = kv.value;
                    val.freeSpanPixels();
                    const stats: abi.Stats = .{
                        .rounds = d.draft_cycles,
                        .drafted = d.drafted_tokens,
                        .accepted = d.accepted_draft_tokens,
                        .prefill_ns = d.prefill_micros * 1000,
                        .decode_ns = d.decode_micros * 1000,
                        .spec_mode = abi.span(u8, "dflash"),
                    };
                    const reason: abi.Reason = switch (d.reason) {
                        .stop => .stop,
                        .length => .length,
                        .cancelled => .cancelled,
                        else => .stop,
                    };
                    const out_ev: abi.Event = .{
                        .kind = .finished,
                        .reason = reason,
                        .stats = &stats,
                    };
                    _ = val.sink.event(val.sink.ctx, d.request_id, &out_ev);
                }
            },
            .err => |e| {
                if (e.failure_class == .request_error and e.request_id != 0) {
                    st.mu.lockUncancelable(st.io);
                    const removed = st.active.fetchRemove(e.request_id);
                    st.mu.unlock(st.io);
                    if (removed) |kv| {
                        var val = kv.value;
                        val.freeSpanPixels();
                        log.err("[splash] request {d} error ({s}): {s}\n", .{ e.request_id, e.code, e.message });
                        const out_ev: abi.Event = .{
                            .kind = .finished,
                            .reason = .failed,
                            .verdict = abi.Verdict.refuse(.failed, "Splash request failed"),
                        };
                        _ = val.sink.event(val.sink.ctx, e.request_id, &out_ev);
                    }
                } else {
                    log.err("[splash] engine error ({s}): {s}\n", .{ e.code, e.message });
                    failAllActive(st, "Splash engine unhealthy");
                    return;
                }
            },
            .status_json => |sj| updateResidentFromStatus(st, sj.json),
            else => {},
        }
    }
}

fn updateResidentFromStatus(st: *State, json: []const u8) void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json, .{}) catch return;
    if (parsed != .object) return;
    const mem = parsed.object.get("memory") orelse return;
    if (mem != .object) return;
    const keys = [_][]const u8{ "metal_allocated_bytes", "allocated_bytes", "resident_bytes", "plan_bytes" };
    for (keys) |k| {
        if (mem.object.get(k)) |v| switch (v) {
            .integer => |n| if (n > 0) {
                st.resident_bytes.store(@intCast(n), .monotonic);
                return;
            },
            else => {},
        };
    }
}

fn open(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = abi.items(u8, o.model_dir);
    const cfg = abi.items(u8, o.config_json);
    const bin = families.findBinary(io, gpa) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "Splash binary not staged");
        return null;
    };
    defer gpa.free(bin);
    if (!families.available(io, gpa)) {
        out.* = abi.Verdict.refuse(.unsupported, "Splash requires macOS 26.4+ on M3+");
        return null;
    }
    const fam = families.matchDir(io, gpa, dir, cfg) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "model architecture is not served by Splash");
        return null;
    };
    var settings_parsed = parseSettings(abi.items(u8, o.settings_json));
    defer if (settings_parsed) |*p| p.deinit();
    const s = if (settings_parsed) |p| p.value else Settings{};
    const draft = families.findDraft(io, gpa, fam, dir, s.drafter, s.search_roots) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "no matching DFlash2 draft found on disk for Splash");
        return null;
    };
    defer gpa.free(draft);

    const model_name = std.fs.path.basename(dir);
    const want_vision = s.load_vision and families.hasVisionWeights(io, gpa, fam, dir, cfg);
    const asm_dir = families.createAssembly(io, gpa, model_name, dir, draft, want_vision) catch {
        out.* = abi.Verdict.refuse(.failed, "failed to create Splash assembly directory");
        return null;
    };
    var asm_owned = false;
    defer if (!asm_owned) {
        families.removeAssembly(io, asm_dir);
        gpa.free(asm_dir);
    };

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    var alloc_args: std.ArrayList([]u8) = .empty;
    defer {
        for (alloc_args.items) |a| gpa.free(a);
        alloc_args.deinit(gpa);
    }

    const ctx_arg: []const u8 = if (o.context > 0) blk: {
        const str = std.fmt.allocPrint(gpa, "{d}", .{o.context}) catch return failAlloc(out);
        alloc_args.append(gpa, str) catch return failAlloc(out);
        break :blk str;
    } else "auto";
    const mem_arg: []const u8 = if (o.memory_budget > 0) blk: {
        const str = std.fmt.allocPrint(gpa, "{d}", .{o.memory_budget}) catch return failAlloc(out);
        alloc_args.append(gpa, str) catch return failAlloc(out);
        break :blk str;
    } else "auto";
    const conc = @max(@as(u32, 1), @min(o.max_concurrent, 64));
    const conc_arg = std.fmt.allocPrint(gpa, "{d}", .{conc}) catch return failAlloc(out);
    alloc_args.append(gpa, conc_arg) catch return failAlloc(out);

    argv.appendSlice(gpa, &.{
        bin,
        "serve-native",
        asm_dir,
        ctx_arg,
        mem_arg,
        "--max-concurrent-requests",
        conc_arg,
        "--idle-release",
        "off",
        "--idle-sleep",
        "allow",
    }) catch return failAlloc(out);

    if (s.kv_format.len > 0) {
        argv.appendSlice(gpa, &.{ "--kv-format", s.kv_format }) catch return failAlloc(out);
    }
    if (s.activations.len > 0) {
        argv.appendSlice(gpa, &.{ "--activations", s.activations }) catch return failAlloc(out);
    }
    if (s.ple_memory_bytes > 0) {
        const ple_arg = std.fmt.allocPrint(gpa, "{d}", .{s.ple_memory_bytes}) catch return failAlloc(out);
        alloc_args.append(gpa, ple_arg) catch return failAlloc(out);
        argv.appendSlice(gpa, &.{ "--ple-memory", ple_arg }) catch return failAlloc(out);
    }

    const st = gpa.create(State) catch return failAlloc(out);
    st.* = .{
        .threaded = std.Io.Threaded.init(gpa, .{}),
        .io = undefined,
        .child = undefined,
        .assembly_dir = asm_dir,
        .family = fam,
        .host = o.host.*,
        .caps = .{
            .penalties = true,
            .batches = true,
            .drafts = true,
            .prefix_cache = true,
        },
        .eos = &.{},
    };
    st.io = st.threaded.io();
    st.child = std.process.spawn(st.io, .{
        .argv = argv.items,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch {
        st.threaded.deinit();
        gpa.destroy(st);
        out.* = abi.Verdict.refuse(.failed, "failed to spawn Splash native process");
        return null;
    };
    asm_owned = true;
    st.resident_bytes.store(dirSafetensorsBytes(st.io, dir) + dirSafetensorsBytes(st.io, draft), .monotonic);

    // Pump stderr on its own thread while waiting for Ready so Splash never stalls on a full pipe.
    st.stderr_thread = std.Thread.spawn(.{}, stderrPump, .{st}) catch null;

    // Wait for Warming* -> Ready | StartFailed.
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(gpa);
    var ready_ev: ?proto.Ready = null;
    var warm_total_sent = false;
    var warm_done: u32 = 0;

    while (ready_ev == null) {
        const hdr = readOneFrame(st.child.stdout.?, st.io, &payload) catch {
            out.* = abi.Verdict.refuse(.failed, "Splash exited before reporting ready");
            teardownFailedOpen(st);
            return null;
        };
        const ev = proto.decodeEvent(hdr.frame_type, payload.items, &scratch, gpa) catch {
            out.* = abi.Verdict.refuse(.failed, "Splash sent invalid startup frame");
            teardownFailedOpen(st);
            return null;
        };
        switch (ev) {
            .warming => |w| {
                if (st.host.progress) |pf| {
                    if (!warm_total_sent and w.steps > 0) {
                        pf(st.host.ctx, .load_total, @intCast(w.steps));
                        warm_total_sent = true;
                    }
                    if (w.steps_done > warm_done) {
                        pf(st.host.ctx, .load_done, @intCast(w.steps_done - warm_done));
                        warm_done = w.steps_done;
                    }
                }
            },
            .ready => |r| {
                st.eos = gpa.dupe(u32, r.stop_tokens) catch {
                    teardownFailedOpen(st);
                    return failAlloc(out);
                };
                ready_ev = r;
            },
            .start_failed => |sf| {
                log.err("[splash] start failed (kind={d}): {s}\n", .{ sf.kind, sf.message });
                out.* = abi.Verdict.refuse(.failed, "Splash refused model start");
                teardownFailedOpen(st);
                return null;
            },
            else => {},
        }
    }

    const r = ready_ev.?;
    st.caps.images = r.vision;
    st.reader_thread = std.Thread.spawn(.{}, readerLoop, .{st}) catch {
        out.* = abi.Verdict.refuse(.failed, "failed to start Splash reader thread");
        teardownFailedOpen(st);
        return null;
    };

    // Ask once for live memory accounting.
    sendControl(st, .status_request, st.next_corr.fetchAdd(1, .monotonic));

    const vis_str: []const u8 = if (r.vision) " · vision" else "";
    const startup = std.fmt.bufPrint(&st.startup_buf, "Splash ({s}) · DFlash2{s} · ctx {d} · max_concurrent {d}", .{
        fam.name(), vis_str, r.max_context, r.max_concurrent,
    }) catch "Splash (Metal 4 + DFlash2)";
    st.startup_len = startup.len;

    info.* = .{
        .name = abi.span(u8, "splash"),
        .version = abi.span(u8, "1.9.2"),
        .caps = st.caps,
        .threading = .own_thread,
        .context_window = r.max_context,
        .max_concurrent = r.max_concurrent,
        .embedding_dims = 0,
        .eos = abi.span(u32, st.eos),
        .startup = abi.span(u8, st.startup_buf[0..st.startup_len]),
        .vocab_size = r.vocab_size,
    };
    return st;
}

fn failAlloc(out: *abi.Verdict) ?*anyopaque {
    out.* = abi.Verdict.refuse(.failed, "OutOfMemory");
    return null;
}

fn teardownFailedOpen(st: *State) void {
    st.closing = true;
    if (st.child.stdin) |f| {
        f.close(st.io);
        st.child.stdin = null;
    }
    st.child.kill(st.io);
    if (st.stderr_thread) |t| t.join();
    families.removeAssembly(st.io, st.assembly_dir);
    gpa.free(st.assembly_dir);
    gpa.free(st.eos);
    st.write_buf.deinit(gpa);
    st.active.deinit(gpa);
    st.threaded.deinit();
    gpa.destroy(st);
}

fn close(h: *anyopaque) callconv(.c) void {
    const st = stateOf(h);
    st.mu.lockUncancelable(st.io);
    st.closing = true;
    st.mu.unlock(st.io);

    // Closing stdin requests a clean EOF shutdown in Splash (`FdTransport`).
    st.write_mu.lockUncancelable(st.io);
    if (st.child.stdin) |f| {
        f.close(st.io);
        st.child.stdin = null;
    }
    st.write_mu.unlock(st.io);

    if (st.reader_thread) |t| t.join();
    _ = st.child.wait(st.io) catch {
        st.child.kill(st.io);
    };
    if (st.stderr_thread) |t| t.join();

    failAllActive(st, "engine closed");
    families.removeAssembly(st.io, st.assembly_dir);
    gpa.free(st.assembly_dir);
    gpa.free(st.eos);
    st.write_buf.deinit(gpa);
    st.active.deinit(gpa);
    st.threaded.deinit();
    gpa.destroy(st);
}

fn nowUnixMicros(io: std.Io) u64 {
    const ns = std.Io.Timestamp.now(io, .real).nanoseconds;
    return if (ns > 0) @intCast(@divTrunc(ns, 1000)) else 1;
}

fn submit(h: *anyopaque, id: u64, r: *const abi.Request, sink: abi.Sink) callconv(.c) abi.Verdict {
    const st = stateOf(h);
    if (abi.refusal(st.caps, abi.needs(r))) |v| return v;
    if (id == 0) return abi.Verdict.refuse(.failed, "request id must be non-zero");

    const prompt = abi.items(u32, r.prompt);
    if (prompt.len == 0) return abi.Verdict.refuse(.failed, "empty prompt");

    // Prepare image spans + resized RGB8 pixels off-lock so concurrent requests resize in parallel.
    const media_items = abi.items(abi.Media, r.media);
    var spans: []proto.ImageSpan = &.{};
    defer if (spans.len > 0) gpa.free(spans);
    var span_pixels: [][]u8 = &.{};
    var pixels_owned = false;
    defer if (!pixels_owned and span_pixels.len > 0) {
        for (span_pixels) |px| gpa.free(px);
        gpa.free(span_pixels);
    };
    if (media_items.len > 0) {
        spans = gpa.alloc(proto.ImageSpan, media_items.len) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
        span_pixels = gpa.alloc([]u8, media_items.len) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
        @memset(span_pixels, &.{});
        for (media_items, 0..) |m, idx| {
            if (m.kind != .image) return abi.Verdict.refuse(.unsupported, "Splash only supports image media");
            const prep = families.prepareVisionImage(gpa, st.family, abi.items(u8, m.data), m.height, m.width) catch
                return abi.Verdict.refuse(.failed, "Splash failed to prepare image pixels");
            span_pixels[idx] = prep.pixels;
            spans[idx] = .{
                .offset = m.at,
                .tokens = prep.geom.tokens,
                .grid_height = prep.geom.grid_h,
                .grid_width = prep.geom.grid_w,
                .content_height = prep.geom.content_h,
                .content_width = prep.geom.content_w,
                .digest_lo = prep.digest_lo,
                .digest_hi = prep.digest_hi,
            };
        }
    }

    var live: LiveReq = .{ .sink = sink, .span_pixels = span_pixels };
    const req_eos = abi.items(u32, r.eos);
    if (req_eos.len > 0) {
        for (req_eos) |tok| {
            if (live.eos_len < live.eos_buf.len) {
                live.eos_buf[live.eos_len] = tok;
                live.eos_len += 1;
            }
        }
        for (st.eos) |tok| {
            if (live.eos_len >= live.eos_buf.len) break;
            if (std.mem.indexOfScalar(u32, live.eosSlice(), tok) == null) {
                live.eos_buf[live.eos_len] = tok;
                live.eos_len += 1;
            }
        }
    }

    st.mu.lockUncancelable(st.io);
    if (st.closing or st.unhealthy) {
        st.mu.unlock(st.io);
        return abi.Verdict.refuse(.failed, "Splash engine is closed or unhealthy");
    }
    st.active.put(gpa, id, live) catch {
        st.mu.unlock(st.io);
        return abi.Verdict.refuse(.failed, "OutOfMemory");
    };
    pixels_owned = true;
    st.mu.unlock(st.io);

    const now_us = nowUnixMicros(st.io);
    const budget_us: u64 = 3600 * 1_000_000;
    var flags: u32 = proto.RequestFlags.return_progress;
    if (r.eos.len == 0) flags |= proto.RequestFlags.ignore_eos;

    const salt_lo: u64 = if (r.cache.cold) st.next_salt.fetchAdd(1, .monotonic) else r.cache.key;
    const salt_hi: u64 = if (r.cache.cold) 0x5350_4C41_5348_0001 else 0;
    const temp = @max(r.sampling.temperature, 0.0);
    const top_p = if (r.sampling.top_p > 0.0 and r.sampling.top_p <= 1.0) r.sampling.top_p else 1.0;
    const rep = if (r.sampling.repeat_penalty > 0.0) r.sampling.repeat_penalty else 1.0;
    const seed: u64 = if (r.sampling.seeded) r.sampling.seed else st.next_salt.fetchAdd(1, .monotonic) ^ now_us;

    st.write_mu.lockUncancelable(st.io);
    defer st.write_mu.unlock(st.io);
    st.write_buf.clearRetainingCapacity();
    proto.appendRequestFrame(gpa, &st.write_buf, .{
        .request_id = id,
        .priority = if (r.background) .background else .normal,
        .absolute_deadline_unix_micros = now_us + budget_us,
        .remaining_deadline_micros = budget_us,
        .max_output_tokens = @max(r.max_tokens, 1),
        .prompt_tokens = prompt,
        .image_spans = spans,
        .temperature = temp,
        .top_p = top_p,
        .top_k = r.sampling.top_k,
        .presence_penalty = r.sampling.presence_penalty,
        .frequency_penalty = r.sampling.frequency_penalty,
        .repetition_penalty = rep,
        .min_p = @max(r.sampling.min_p, 0.0),
        .seed = seed,
        .flags = flags,
        .cache_salt_lo = salt_lo,
        .cache_salt_hi = salt_hi,
    }) catch {
        st.mu.lockUncancelable(st.io);
        if (st.active.fetchRemove(id)) |kv| {
            var val = kv.value;
            val.freeSpanPixels();
        }
        st.mu.unlock(st.io);
        return abi.Verdict.refuse(.failed, "OutOfMemory");
    };

    const stdin = st.child.stdin orelse {
        st.mu.lockUncancelable(st.io);
        if (st.active.fetchRemove(id)) |kv| {
            var val = kv.value;
            val.freeSpanPixels();
        }
        st.mu.unlock(st.io);
        return abi.Verdict.refuse(.failed, "Splash stdin closed");
    };
    writeAll(stdin, st.io, st.write_buf.items) catch {
        st.mu.lockUncancelable(st.io);
        if (st.active.fetchRemove(id)) |kv| {
            var val = kv.value;
            val.freeSpanPixels();
        }
        st.mu.unlock(st.io);
        return abi.Verdict.refuse(.failed, "Splash pipe write failed");
    };
    return .{};
}

fn mediaRows(h: *anyopaque, m: *const abi.Media) callconv(.c) u32 {
    const st = stateOf(h);
    if (!st.caps.images or m.kind != .image) return 0;
    const g = families.visionGeometry(st.family, m.height, m.width) orelse return 0;
    return g.tokens;
}

fn cancel(h: *anyopaque, id: u64) callconv(.c) void {
    sendControl(stateOf(h), .cancel, id);
}

fn status(h: *anyopaque, out: *abi.Status) callconv(.c) void {
    const st = stateOf(h);
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    out.* = .{ .running = @intCast(st.active.count()), .waiting = 0 };
}

fn memory(h: *anyopaque, out: *abi.Memory) callconv(.c) void {
    const st = stateOf(h);
    out.* = .{ .active = st.resident_bytes.load(.monotonic) };
}

fn trim(h: *anyopaque, _: u64) callconv(.c) u64 {
    const st = stateOf(h);
    sendControl(st, .release_request, st.next_corr.fetchAdd(1, .monotonic));
    return 0;
}

// ── tests ──

const testing = std.testing;

test "splash: table satisfies abi.Engine version and own_thread contract" {
    try testing.expectEqual(abi.version, table.version);
    try testing.expect(table.step == null);
    try testing.expect(table.context_for != null);
    try testing.expect(table.trim != null);
    try testing.expect(table.media_rows != null);
}

test "splash: mediaRows reports family-specific merged tokens when vision is active and 0 when disabled" {
    var st: State = undefined;
    st.family = .qwen4_35b;
    st.caps = .{ .images = true };
    const m: abi.Media = .{ .kind = .image, .at = 0, .width = 730, .height = 487, .data = .{}, .hash = 0 };
    try testing.expectEqual(@as(u32, 345), mediaRows(&st, &m));
    st.caps.images = false;
    try testing.expectEqual(@as(u32, 0), mediaRows(&st, &m));
}

test "splash: updateResidentFromStatus parses memory JSON" {
    var st: State = undefined;
    st.resident_bytes = .init(0);
    updateResidentFromStatus(&st, "{\"memory\":{\"metal_allocated_bytes\":12345678}}");
    try testing.expectEqual(@as(u64, 12_345_678), st.resident_bytes.load(.monotonic));
}

test "splash: trimAtEos strips trailing and mid-batch EOS tokens and respects ignore_eos" {
    const eos = [_]u32{ 248044, 248046 };
    const r1 = trimAtEos(&.{ 19, 248046 }, &eos);
    try testing.expect(r1.hit_eos);
    try testing.expectEqualSlices(u32, &.{19}, r1.emit);

    const r2 = trimAtEos(&.{ 10, 248044, 99 }, &eos);
    try testing.expect(r2.hit_eos);
    try testing.expectEqualSlices(u32, &.{10}, r2.emit);

    const r3 = trimAtEos(&.{ 10, 20 }, &eos);
    try testing.expect(!r3.hit_eos);
    try testing.expectEqualSlices(u32, &.{ 10, 20 }, r3.emit);

    // Empty EOS (ignore_eos): pass all tokens through untouched.
    const r4 = trimAtEos(&.{ 19, 248046 }, &.{});
    try testing.expect(!r4.hit_eos);
    try testing.expectEqualSlices(u32, &.{ 19, 248046 }, r4.emit);
}
