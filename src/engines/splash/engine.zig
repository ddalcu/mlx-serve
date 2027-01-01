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
    /// Optional `--kv-format` override (`"int8"`, `"bf16"`, `"nvfp4"`, `"q4_gs32_zpf16"`). Empty = Splash default (`int8`).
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
    .alive = alive,
};

/// Fast probe (no per-model subprocess): macOS M3+/26.4+ with staged `splash`, matching one of Splash's 9 families,
/// supported quantization, and a DFlash2 draft on disk (in `~/.mlx-serve/drafters/`, model dirs, or HF cache).
pub fn probe(model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = abi.items(u8, model_dir);
    if (!families.available(io, gpa)) {
        out.* = abi.Verdict.refuse(.unsupported, "Splash requires macOS 26.4+ on M3+ with staged splash binary");
        return false;
    }
    const fam = families.matchDir(io, gpa, dir, abi.items(u8, config_json)) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "model architecture or quantization is not served by Splash");
        return false;
    };
    const draft = families.findDraft(io, gpa, fam, dir, null, &.{}) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "no matching DFlash2 draft found on disk for Splash");
        return false;
    };
    gpa.free(draft);
    return true;
}

/// The weight bytes a load of `dir` bills (`loadBytes`).
pub fn dirSafetensorsBytes(io: std.Io, dir: []const u8) u64 {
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
    progress: abi.ProgressSink = .{},
    total: u64 = 0,
    cached: u64 = 0,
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
    exit_ms: u32,
    eos: []u32 = &.{},
    startup_buf: [192]u8 = undefined,

    /// A reader borrowing a live sink holds this through its callback. A pipe failure
    /// detaches the requests under mu, then waits here before delivering finished.
    /// Never acquire callbacks while holding mu. Submit and cancel only need mu.
    callbacks: std.Io.Mutex = .init,

    /// Guards the fields up to `reaped`.
    mu: std.Io.Mutex = .init,
    active: std.AutoHashMapUnmanaged(u64, LiveReq) = .empty,
    /// Frames for the writer thread, which alone writes the pipe: no caller waits on a busy child.
    outbox: std.ArrayList([]u8) = .empty,
    outbox_cond: std.Io.Condition = .init,
    closing: bool = false,
    unhealthy: bool = false,
    reaped: bool = false,

    resident_bytes: std.atomic.Value(u64) = .init(0),
    status_seen: std.atomic.Value(bool) = .init(false),
    next_salt: std.atomic.Value(u64) = .init(1),
    next_corr: std.atomic.Value(u64) = .init(1),

    reader_thread: ?std.Thread = null,
    writer_thread: ?std.Thread = null,
    stderr_thread: ?std.Thread = null,
};

fn stateOf(h: *anyopaque) *State {
    return @ptrCast(@alignCast(h));
}

/// Fails after `ms` without a byte to read (-1 = no limit).
fn waitReadable(file: std.Io.File, ms: i32) !void {
    if (comptime builtin.os.tag != .macos) return;
    if (ms < 0) return;
    var fds = [_]std.posix.pollfd{.{ .fd = file.handle, .events = std.posix.POLL.IN, .revents = 0 }};
    if (try std.posix.poll(&fds, ms) == 0) return error.Timeout;
}

fn readExact(file: std.Io.File, io: std.Io, buf: []u8, silence_ms: i32) !void {
    var off: usize = 0;
    while (off < buf.len) {
        try waitReadable(file, silence_ms);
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

fn readOneFrame(file: std.Io.File, io: std.Io, payload_buf: *std.ArrayList(u8), silence_ms: i32) !proto.Header {
    var hbuf: [proto.HEADER_BYTES]u8 = undefined;
    try readExact(file, io, &hbuf, silence_ms);
    const hdr = try proto.decodeHeader(&hbuf);
    const len: usize = @intCast(hdr.payload_len);
    try payload_buf.resize(gpa, len);
    if (len > 0) try readExact(file, io, payload_buf.items, silence_ms);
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

/// SIGKILL, unless already reaped: its pid may be another process's by then.
fn killChild(st: *State) void {
    if (comptime builtin.os.tag != .macos) return;
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    if (!st.reaped) if (st.child.id) |pid| {
        _ = std.c.kill(pid, .KILL);
    };
}

/// Waits for the child to exit, killing it after `ms`, and reaps it.
fn reapWithin(st: *State, ms: u32) void {
    if (comptime builtin.os.tag != .macos) return;
    const pid = st.child.id orelse return;
    var waited: u32 = 0;
    while (true) : (waited +|= 10) {
        st.mu.lockUncancelable(st.io);
        if (std.c.waitpid(pid, null, std.c.W.NOHANG) != 0) {
            st.reaped = true;
        } else if (waited >= ms) {
            _ = std.c.kill(pid, .KILL);
        }
        const reaped = st.reaped;
        st.mu.unlock(st.io);
        if (reaped) return;
        st.io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
}

/// The native process is lost: it is killed and every request fails; `alive` then has the host load it again.
fn lose(st: *State, comptime why: []const u8) void {
    st.mu.lockUncancelable(st.io);
    const closing = st.closing;
    st.mu.unlock(st.io);
    if (closing) return;
    killChild(st);
    failAllActive(st, why);
}

fn failAllActive(st: *State, comptime why: []const u8) void {
    st.mu.lockUncancelable(st.io);
    st.unhealthy = true;
    var drained = st.active;
    st.active = .empty;
    st.outbox_cond.broadcast(st.io);
    st.mu.unlock(st.io);
    defer drained.deinit(gpa);

    st.callbacks.lockUncancelable(st.io);
    defer st.callbacks.unlock(st.io);

    const ev: abi.Event = .{
        .kind = .finished,
        .reason = .failed,
        .verdict = abi.Verdict.refuse(.failed, why),
    };
    var it = drained.iterator();
    while (it.next()) |e| {
        e.value_ptr.freeSpanPixels();
        const sink = e.value_ptr.sink;
        _ = sink.event(sink.ctx, e.key_ptr.*, &ev);
    }
}

/// Hands `frame` (owned, freed on failure) to the writer; caller holds `mu`.
fn pushLocked(st: *State, frame: []u8) !void {
    st.outbox.append(gpa, frame) catch |err| {
        gpa.free(frame);
        return err;
    };
    st.outbox_cond.signal(st.io);
}

fn sendControl(st: *State, frame_type: proto.FrameType, value: u64) void {
    const frame = gpa.dupe(u8, &proto.encodeU64Frame(frame_type, value)) catch return;
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    pushLocked(st, frame) catch {};
}

/// Ends a running request: its `Done` finishes it as `stop`.
fn stopRequest(st: *State, id: u64) void {
    st.mu.lockUncancelable(st.io);
    if (st.active.getPtr(id)) |r| r.stopped = true;
    st.mu.unlock(st.io);
    sendControl(st, .stop, id);
}

/// Writes queued frames until the engine closes, then closes the pipe: end of input asks Splash to exit.
fn writerLoop(st: *State) void {
    const stdin = st.child.stdin orelse return;
    st.mu.lockUncancelable(st.io);
    while (true) {
        while (st.outbox.items.len == 0 and !st.closing and !st.unhealthy) st.outbox_cond.waitUncancelable(st.io, &st.mu);
        if (st.outbox.items.len == 0) break;
        const frame = st.outbox.orderedRemove(0);
        st.mu.unlock(st.io);
        const sent = writeAll(stdin, st.io, frame);
        gpa.free(frame);
        sent catch lose(st, "Splash pipe write failed");
        st.mu.lockUncancelable(st.io);
    }
    st.mu.unlock(st.io);
    stdin.close(st.io);
}

fn readerLoop(st: *State) void {
    const stdout = st.child.stdout orelse return;
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(gpa);

    while (true) {
        const hdr = readOneFrame(stdout, st.io, &payload, -1) catch |err| {
            st.mu.lockUncancelable(st.io);
            const closing = st.closing;
            st.mu.unlock(st.io);
            if (!closing) log.err("[splash] native transport read ended: {s}\n", .{@errorName(err)});
            return lose(st, "Splash native process exited unexpectedly");
        };
        const ev = proto.decodeEvent(hdr.frame_type, payload.items, &scratch, gpa) catch |err| {
            log.err("[splash] protocol decode error: {s}\n", .{@errorName(err)});
            return lose(st, "Splash protocol decode error");
        };
        switch (ev) {
            .start => |s| {
                st.callbacks.lockUncancelable(st.io);
                defer st.callbacks.unlock(st.io);
                st.mu.lockUncancelable(st.io);
                const sink_opt: ?abi.Sink = if (st.active.getPtr(s.request_id)) |r| blk: {
                    r.started = true;
                    r.cached = s.matched_prompt_tokens;
                    // Its progress counts the matched tokens too, which nobody reads.
                    r.progress_reported = s.matched_prompt_tokens;
                    break :blk r.sink;
                } else null;
                st.mu.unlock(st.io);
                if (sink_opt) |sink| {
                    // This `prefilled` comes before the prompt is read: the progress after it is what counts.
                    if (st.host.progress) |pf| pf(st.host.ctx, .prefill_done, 0);
                    const out_ev: abi.Event = .{ .kind = .prefilled, .cached = s.matched_prompt_tokens };
                    if (sink.event(sink.ctx, s.request_id, &out_ev) == .stop) sendControl(st, .cancel, s.request_id);
                }
            },
            .prompt_progress => |pp| {
                st.callbacks.lockUncancelable(st.io);
                defer st.callbacks.unlock(st.io);
                var delta: u32 = 0;
                var progress_sink: ?abi.ProgressSink = null;
                var update: abi.ProgressUpdate = .{};
                st.mu.lockUncancelable(st.io);
                if (st.active.getPtr(pp.request_id)) |r| {
                    if (pp.processed_tokens > r.progress_reported) {
                        delta = pp.processed_tokens - r.progress_reported;
                        r.progress_reported = pp.processed_tokens;
                        if (r.progress.event != null) {
                            progress_sink = r.progress;
                            update = .{
                                .processed = @intCast(pp.processed_tokens),
                                .total = r.total,
                                .cached = r.cached,
                                .elapsed_micros = pp.elapsed_micros,
                            };
                        }
                    }
                }
                st.mu.unlock(st.io);
                if (delta > 0) {
                    if (progress_sink) |ps| ps.event.?(ps.ctx, &update);
                    if (st.host.progress) |pf| pf(st.host.ctx, .prefill_done, @intCast(delta));
                }
            },
            .pixels_request => |pr| {
                st.mu.lockUncancelable(st.io);
                if (st.active.getPtr(pr.request_id)) |r| for (pr.spans) |idx| {
                    if (idx >= r.span_pixels.len) continue;
                    var frame: std.ArrayList(u8) = .empty;
                    defer frame.deinit(gpa);
                    proto.appendImagePixelsFrame(gpa, &frame, pr.request_id, idx, r.span_pixels[idx]) catch continue;
                    const owned = frame.toOwnedSlice(gpa) catch continue;
                    pushLocked(st, owned) catch {};
                };
                st.mu.unlock(st.io);
            },
            .tokens => |t| {
                st.callbacks.lockUncancelable(st.io);
                defer st.callbacks.unlock(st.io);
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
                    if (want_stop) stopRequest(st, t.request_id);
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
                    // A request we stopped is `stop`, also where Splash calls it cancelled.
                    const reason: abi.Reason = switch (d.reason) {
                        .length => .length,
                        .cancelled => if (val.stopped) .stop else .cancelled,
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
                    return lose(st, "Splash engine unhealthy");
                }
            },
            .status_json => |sj| {
                updateResidentFromStatus(st, sj.json);
                st.status_seen.store(true, .release);
            },
            else => {},
        }
    }
}

/// `memory_actual.current_bytes` of Splash's status report (`runtime/engine/Status.cpp`).
fn updateResidentFromStatus(st: *State, json: []const u8) void {
    const Report = struct { memory_actual: struct { current_bytes: u64 = 0 } = .{} };
    const parsed = std.json.parseFromSlice(Report, gpa, json, .{ .ignore_unknown_fields = true }) catch return;
    defer parsed.deinit();
    const bytes = parsed.value.memory_actual.current_bytes;
    if (bytes > 0) st.resident_bytes.store(bytes, .monotonic);
}

fn open(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const bin = families.findBinary(io, gpa) orelse {
        out.* = abi.Verdict.refuse(.unsupported, "Splash binary not staged");
        return null;
    };
    defer gpa.free(bin);
    if (!families.available(io, gpa)) {
        out.* = abi.Verdict.refuse(.unsupported, "Splash requires macOS 26.4+ on M3+");
        return null;
    }
    return openBinary(bin, o, info, out, .{});
}

/// Deadlines on the native process.
const Limits = struct {
    /// The longest silence while it loads before the load is given up.
    ready_silence_ms: i32 = 600_000,
    /// How long it may take to report its memory after Ready.
    status_ms: u32 = 30_000,
    /// How long it may take to exit once its input closes before it is killed.
    exit_ms: u32 = 10_000,
};

fn openBinary(bin: []const u8, o: *const abi.Open, info: *abi.Info, out: *abi.Verdict, limits: Limits) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = abi.items(u8, o.model_dir);
    const cfg = abi.items(u8, o.config_json);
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

    var environ = families.childEnviron(gpa) catch return failAlloc(out);
    defer environ.deinit();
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
        .exit_ms = limits.exit_ms,
    };
    st.io = st.threaded.io();
    st.child = std.process.spawn(st.io, .{
        .argv = argv.items,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
        .environ_map = &environ,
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

    const r = awaitReady(st, limits.ready_silence_ms, out) orelse {
        destroy(st);
        return null;
    };
    st.caps.images = r.vision;
    st.writer_thread = std.Thread.spawn(.{}, writerLoop, .{st}) catch null;
    st.reader_thread = std.Thread.spawn(.{}, readerLoop, .{st}) catch null;
    if (st.writer_thread == null or st.reader_thread == null) {
        out.* = abi.Verdict.refuse(.failed, "failed to start Splash's pipe threads");
        destroy(st);
        return null;
    }

    // The host bills `memory` as soon as the model is published: wait for Splash's own figure.
    sendControl(st, .status_request, st.next_corr.fetchAdd(1, .monotonic));
    var waited: u32 = 0;
    while (!st.status_seen.load(.acquire) and alive(st) and waited < limits.status_ms) : (waited += 5) {
        st.io.sleep(.fromMilliseconds(5), .awake) catch {};
    }

    const vis_str: []const u8 = if (r.vision) " · vision" else "";
    const startup = std.fmt.bufPrint(&st.startup_buf, "Splash ({s}) · DFlash2{s} · ctx {d} · max_concurrent {d}", .{
        fam.name(), vis_str, r.max_context, r.max_concurrent,
    }) catch "Splash (Metal 4 + DFlash2)";

    info.* = .{
        .name = abi.span(u8, "splash"),
        .version = abi.span(u8, "1.9.3"),
        .caps = st.caps,
        .threading = .own_thread,
        .context_window = r.max_context,
        .max_concurrent = r.max_concurrent,
        .embedding_dims = 0,
        .eos = abi.span(u32, st.eos),
        .startup = abi.span(u8, startup),
        .vocab_size = r.vocab_size,
    };
    return st;
}

const Ready = struct { vision: bool, max_context: u32, max_concurrent: u32, vocab_size: u32 };

/// Reads `Warming`* up to `Ready`; null with `out` set when Splash refuses, dies or stays silent.
fn awaitReady(st: *State, silence_ms: i32, out: *abi.Verdict) ?Ready {
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(gpa);
    var warm_total_sent = false;
    var warm_done: u32 = 0;
    while (true) {
        const hdr = readOneFrame(st.child.stdout.?, st.io, &payload, silence_ms) catch |err| {
            out.* = if (err == error.Timeout)
                abi.Verdict.refuse(.failed, "Splash went silent while loading")
            else
                abi.Verdict.refuse(.failed, "Splash exited before reporting ready");
            return null;
        };
        const ev = proto.decodeEvent(hdr.frame_type, payload.items, &scratch, gpa) catch {
            out.* = abi.Verdict.refuse(.failed, "Splash sent invalid startup frame");
            return null;
        };
        switch (ev) {
            .warming => |w| if (st.host.progress) |pf| {
                if (!warm_total_sent and w.steps > 0) {
                    pf(st.host.ctx, .load_total, @intCast(w.steps));
                    warm_total_sent = true;
                }
                if (w.steps_done > warm_done) {
                    pf(st.host.ctx, .load_done, @intCast(w.steps_done - warm_done));
                    warm_done = w.steps_done;
                }
            },
            .ready => |r| {
                st.eos = gpa.dupe(u32, r.stop_tokens) catch {
                    out.* = abi.Verdict.refuse(.failed, "OutOfMemory");
                    return null;
                };
                return .{ .vision = r.vision, .max_context = r.max_context, .max_concurrent = r.max_concurrent, .vocab_size = r.vocab_size };
            },
            .start_failed => |sf| {
                log.err("[splash] start failed (kind={d}): {s}\n", .{ sf.kind, sf.message });
                out.* = abi.Verdict.refuse(.failed, "Splash refused model start");
                return null;
            },
            else => {},
        }
    }
}

fn failAlloc(out: *abi.Verdict) ?*anyopaque {
    out.* = abi.Verdict.refuse(.failed, "OutOfMemory");
    return null;
}

/// Ends the process (a clean exit where it takes one within `exit_ms`), fails what is left and frees `st`.
fn destroy(st: *State) void {
    st.mu.lockUncancelable(st.io);
    st.closing = true;
    st.outbox_cond.broadcast(st.io);
    st.mu.unlock(st.io);
    // The writer closes the pipe once drained; without one it is closed here.
    if (st.writer_thread == null) if (st.child.stdin) |f| f.close(st.io);
    reapWithin(st, st.exit_ms);
    if (st.writer_thread) |t| t.join();
    if (st.reader_thread) |t| t.join();
    if (st.stderr_thread) |t| t.join();
    if (st.child.stdout) |f| f.close(st.io);
    if (st.child.stderr) |f| f.close(st.io);

    failAllActive(st, "engine closed");
    families.removeAssembly(st.io, st.assembly_dir);
    gpa.free(st.assembly_dir);
    gpa.free(st.eos);
    for (st.outbox.items) |frame| gpa.free(frame);
    st.outbox.deinit(gpa);
    st.active.deinit(gpa);
    st.threaded.deinit();
    gpa.destroy(st);
}

fn close(h: *anyopaque) callconv(.c) void {
    destroy(stateOf(h));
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
    var own_prompt: []u32 = &.{};
    defer gpa.free(own_prompt);
    if (media_items.len > 0) {
        own_prompt = gpa.dupe(u32, prompt) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
        spans = gpa.alloc(proto.ImageSpan, media_items.len) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
        span_pixels = gpa.alloc([]u8, media_items.len) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
        @memset(span_pixels, &.{});
        for (media_items, 0..) |m, idx| {
            if (m.kind != .image) return abi.Verdict.refuse(.unsupported, "Splash only supports image media");
            const prep = families.prepareVisionImage(gpa, st.family, abi.items(u8, m.data), m.height, m.width) catch
                return abi.Verdict.refuse(.failed, "Splash failed to prepare image pixels");
            span_pixels[idx] = prep.pixels;
            if (prep.geom.row_ends) markRowEnds(own_prompt, m.at, prep.geom);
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

    var live: LiveReq = .{
        .sink = sink,
        .span_pixels = span_pixels,
        .progress = if (r.progressSink()) |ps| ps.* else .{},
        .total = @intCast(prompt.len),
    };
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

    const now_us = nowUnixMicros(st.io);
    const budget_us: u64 = 3600 * 1_000_000;
    var flags: u32 = proto.RequestFlags.return_progress;
    if (r.eos.len == 0) flags |= proto.RequestFlags.ignore_eos;

    // Splash shares kept prefixes within a salt: the host's isolation salt, or a new one for a cold read.
    const salt_lo: u64 = if (r.cache.cold) st.next_salt.fetchAdd(1, .monotonic) else r.salt;
    const salt_hi: u64 = if (r.cache.cold) 0x5350_4C41_5348_0001 else 0;
    const temp = @max(r.sampling.temperature, 0.0);
    const top_p = if (r.sampling.top_p > 0.0 and r.sampling.top_p <= 1.0) r.sampling.top_p else 1.0;
    const rep = if (r.sampling.repeat_penalty > 0.0) r.sampling.repeat_penalty else 1.0;
    const seed: u64 = if (r.sampling.seeded) r.sampling.seed else st.next_salt.fetchAdd(1, .monotonic) ^ now_us;

    // The frame holds the request's copy, so nothing reads `r` once a sink can be called.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    proto.appendRequestFrame(gpa, &buf, .{
        .request_id = id,
        .priority = if (r.background) .background else .normal,
        .absolute_deadline_unix_micros = now_us + budget_us,
        .remaining_deadline_micros = budget_us,
        .max_output_tokens = @max(r.max_tokens, 1),
        .prompt_tokens = if (media_items.len > 0) own_prompt else prompt,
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
    }) catch return abi.Verdict.refuse(.failed, "OutOfMemory");
    const frame = buf.toOwnedSlice(gpa) catch return abi.Verdict.refuse(.failed, "OutOfMemory");

    // A refusal means no sink call: the request is in `active` only if its frame is queued.
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    if (st.closing or st.unhealthy) {
        gpa.free(frame);
        return abi.Verdict.refuse(.failed, "Splash engine is closed or unhealthy");
    }
    st.active.put(gpa, id, live) catch {
        gpa.free(frame);
        return abi.Verdict.refuse(.failed, "OutOfMemory");
    };
    pushLocked(st, frame) catch {
        _ = st.active.remove(id);
        return abi.Verdict.refuse(.failed, "OutOfMemory");
    };
    pixels_owned = true;
    return .{};
}

fn mediaRows(h: *anyopaque, m: *const abi.Media) callconv(.c) u32 {
    const st = stateOf(h);
    if (!st.caps.images or m.kind != .image) return 0;
    const g = families.visionGeometry(st.family, m.height, m.width) orelse return 0;
    return g.tokens + @intFromBool(g.row_ends);
}

/// Mistral's `[IMG_BREAK]` and `[IMG_END]`, which close an image's rows and its last one.
const IMG_BREAK: u32 = 12;
const IMG_END: u32 = 13;

/// Puts the row ends into the run of image tokens the host expanded from `mediaRows` at `at`.
fn markRowEnds(prompt: []u32, at: u32, g: families.VisionGeom) void {
    const row = g.grid_w / 2 + 1;
    const run = prompt[at..][0 .. g.tokens + 1];
    var end = row - 1;
    while (end < run.len) : (end += row) run[end] = if (end + 1 == run.len) IMG_END else IMG_BREAK;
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

fn alive(h: *anyopaque) callconv(.c) bool {
    const st = stateOf(h);
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    return !st.unhealthy;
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


test "splash: a NemoChonk image's rows end in break tokens and its last one in the end token" {
    var st: State = undefined;
    st.family = .nemochonk_95b;
    st.caps = .{ .images = true };
    const m: abi.Media = .{ .kind = .image, .at = 1, .width = 84, .height = 56, .data = .{}, .hash = 0 };
    try testing.expectEqual(@as(u32, 8), mediaRows(&st, &m));
    var prompt = [_]u32{ 1, 10, 10, 10, 10, 10, 10, 10, 10, 2 };
    markRowEnds(&prompt, 1, families.visionGeometry(.nemochonk_95b, 56, 84).?);
    try testing.expectEqualSlices(u32, &.{ 1, 10, 10, 10, 12, 10, 10, 10, 13, 2 }, &prompt);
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

// ── the native process, faked (src/testing/fake_splash.py) ──

const TEST_LIMITS: Limits = .{ .ready_silence_ms = 5_000, .status_ms = 5_000, .exit_ms = 1_000 };

const Fake = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    bin: []const u8 = "",
    model: []const u8 = "",
    settings: []const u8 = "",
    handle: ?*anyopaque = null,
    info: abi.Info = undefined,
    host: abi.Host = .{ .ctx = undefined, .log = hostLog, .wake = hostWake },
    mu: std.Io.Mutex = .init,
    finished: std.ArrayList(struct { id: u64, reason: abi.Reason }) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    /// Prompt tokens reported as read, and at `prefilled` the matched ones, negated.
    prompt: std.ArrayList(i64) = .empty,

    fn hostProgress(ctx: *anyopaque, what: abi.Progress, n: i64) callconv(.c) void {
        if (what != .prefill_done) return;
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.mu.lockUncancelable(testing.io);
        defer f.mu.unlock(testing.io);
        f.prompt.append(testing.allocator, n) catch {};
    }
    fn hostLog(_: *anyopaque, _: u8, _: abi.Str) callconv(.c) void {}
    fn hostWake(_: *anyopaque) callconv(.c) void {}

    fn event(ctx: *anyopaque, id: u64, ev: *const abi.Event) callconv(.c) abi.Action {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.mu.lockUncancelable(testing.io);
        defer f.mu.unlock(testing.io);
        switch (ev.kind) {
            .tokens => f.tokens.appendSlice(testing.allocator, abi.items(u32, ev.tokens)) catch {},
            .finished => f.finished.append(testing.allocator, .{ .id = id, .reason = ev.reason }) catch {},
            .prefilled => f.prompt.append(testing.allocator, -@as(i64, ev.cached)) catch {},
            else => {},
        }
        return .go;
    }

    /// A model dir the fake reads its `script` from, beside a draft and the fake binary.
    fn init(f: *Fake, script: []const u8) !void {
        if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
        f.* = .{ .tmp = testing.tmpDir(.{}), .arena = .init(testing.allocator) };
        const a = f.arena.allocator();
        const io = testing.io;
        try f.tmp.dir.createDirPath(io, "model");
        try f.tmp.dir.createDirPath(io, "draft");
        try f.tmp.dir.writeFile(io, .{ .sub_path = "splash", .data = @embedFile("../../testing/fake_splash.py"), .flags = .{ .permissions = .executable_file } });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_experts\":256,\"vocab_size\":248320}}" });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "model/fake.json", .data = script });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "draft/config.json", .data = "{}" });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "draft/model.safetensors", .data = "x" });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const base = try a.dupe(u8, buf[0..try f.tmp.dir.realPath(io, &buf)]);
        f.bin = try std.fs.path.join(a, &.{ base, "splash" });
        f.model = try std.fs.path.join(a, &.{ base, "model" });
        f.settings = try std.json.Stringify.valueAlloc(a, Settings{ .drafter = try std.fs.path.join(a, &.{ base, "draft" }) }, .{});
    }

    fn deinit(f: *Fake) void {
        if (f.handle) |h| close(h);
        f.finished.deinit(testing.allocator);
        f.tokens.deinit(testing.allocator);
        f.prompt.deinit(testing.allocator);
        f.arena.deinit();
        f.tmp.cleanup();
    }

    fn open_(f: *Fake, context: u32, budget: u64, limits: Limits) !void {
        const o: abi.Open = .{ .model_dir = .of(f.model), .model_type = .{}, .config_json = .{}, .context = context, .max_concurrent = 4, .memory_budget = budget, .settings_json = .of(f.settings), .options_json = .{}, .host = &f.host };
        var v: abi.Verdict = .{};
        f.handle = openBinary(f.bin, &o, &f.info, &v, limits) orelse return error.OpenRefused;
    }

    fn request(f: *Fake, id: u64, prompt: []const u32, eos: []const u32) abi.Verdict {
        const r: abi.Request = .{ .prompt = abi.span(u32, prompt), .max_tokens = 16, .eos = abi.span(u32, eos) };
        return submit(f.handle.?, id, &r, .{ .ctx = f, .event = event });
    }

    fn finishedCount(f: *Fake) usize {
        f.mu.lockUncancelable(testing.io);
        defer f.mu.unlock(testing.io);
        return f.finished.items.len;
    }

    fn waitFinished(f: *Fake, n: usize) !void {
        for (0..1000) |_| {
            if (f.finishedCount() >= n) return;
            try testing.io.sleep(.fromMilliseconds(5), .awake);
        }
        return error.NeverFinished;
    }

    /// What the fake recorded of how it was started.
    fn seen(f: *Fake) !Seen {
        const a = f.arena.allocator();
        const bytes = try f.tmp.dir.readFileAlloc(testing.io, "model/seen.json", a, .limited(1 << 20));
        return std.json.parseFromSliceLeaky(Seen, a, bytes, .{});
    }
};

const Seen = struct { argv: []const []const u8, env: []const []const u8, pid: i64 };

fn msSince(start: std.Io.Timestamp) i64 {
    return start.untilNow(testing.io, .awake).toMilliseconds();
}

test "splash process: a request runs to its tokens and one terminator" {
    var f: Fake = undefined;
    try f.init("{\"tokens\":[11,12,7]}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    try testing.expect(f.request(1, &.{ 1, 2, 3 }, &.{7}).isOk());
    try f.waitFinished(1);
    try testing.expectEqualSlices(u32, &.{ 11, 12 }, f.tokens.items);
}

// Bar: only what Splash reads is reported, and the host knows that reports come before the prompt counts as read.
test "splash process: a prompt's progress leaves out the matched tokens and is announced first" {
    var f: Fake = undefined;
    try f.init("{\"matched\":100,\"progress_at\":[100,160,200]}");
    defer f.deinit();
    f.host.ctx = &f;
    f.host.progress = Fake.hostProgress;
    try f.open_(0, 0, TEST_LIMITS);
    try testing.expect(f.request(1, &.{ 1, 2, 3 }, &.{}).isOk());
    try f.waitFinished(1);
    try testing.expectEqualSlices(i64, &.{ 0, -100, 60, 40 }, f.prompt.items);
}

test "splash process: native prompt progress reaches the request sink" {
    var updates: std.ArrayList(abi.ProgressUpdate) = .empty;
    defer updates.deinit(testing.allocator);
    var f: Fake = undefined;
    try f.init("{\"progress\":true,\"matched\":2,\"processed\":4,\"elapsed\":1234,\"tokens\":[11]}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    const Sink = struct {
        fn event(ctx: ?*anyopaque, update: *const abi.ProgressUpdate) callconv(.c) void {
            const list: *std.ArrayList(abi.ProgressUpdate) = @ptrCast(@alignCast(ctx.?));
            list.append(testing.allocator, update.*) catch {};
        }
    };
    const prompt = [_]u32{ 1, 2, 3, 4, 5 };
    const r: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 16,
        .progress = .{ .ctx = &updates, .event = &Sink.event },
    };
    try testing.expect(submit(f.handle.?, 1, &r, .{ .ctx = &f, .event = Fake.event }).isOk());
    try f.waitFinished(1);
    try testing.expectEqual(@as(usize, 1), updates.items.len);
    try testing.expectEqual(@as(u64, 4), updates.items[0].processed);
    try testing.expectEqual(@as(u64, 5), updates.items[0].total);
    try testing.expectEqual(@as(u64, 2), updates.items[0].cached);
    try testing.expectEqual(@as(u64, 1234), updates.items[0].elapsed_micros);
}

test "splash process: transport failure waits for a borrowed progress sink before finished" {
    const Held = struct {
        entered: std.Io.Event = .unset,
        release: std.Io.Event = .unset,

        fn progress(ctx: ?*anyopaque, _: *const abi.ProgressUpdate) callconv(.c) void {
            const held: *@This() = @ptrCast(@alignCast(ctx.?));
            held.entered.set(testing.io);
            held.release.waitTimeout(testing.io, .{ .duration = .{ .raw = .fromSeconds(10), .clock = .awake } }) catch {};
        }

        fn fail(st: *State) void {
            failAllActive(st, "test transport failure");
        }
    };
    var held: Held = .{};
    var failure: ?std.Thread = null;
    var f: Fake = undefined;
    try f.init("{\"mode\":\"hold\",\"progress\":true,\"processed\":1}");
    defer {
        held.release.set(testing.io);
        if (failure) |t| t.join();
        f.deinit();
    }
    try f.open_(0, 0, TEST_LIMITS);
    const h = f.handle.?;
    const r: abi.Request = .{
        .prompt = abi.span(u32, &.{ 1, 2, 3 }),
        .max_tokens = 1,
        .progress = .{ .ctx = &held, .event = &Held.progress },
    };
    try testing.expect(submit(h, 1, &r, .{ .ctx = &f, .event = Fake.event }).isOk());
    try held.entered.waitTimeout(testing.io, .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } });
    cancel(h, 1);
    failure = try std.Thread.spawn(.{}, Held.fail, .{stateOf(h)});
    for (0..1000) |_| {
        if (!alive(h)) break;
        try testing.io.sleep(.fromMilliseconds(5), .awake);
    }
    try testing.expect(!alive(h));
    try testing.expectEqual(@as(usize, 0), f.finishedCount());
    held.release.set(testing.io);
    try f.waitFinished(1);
    try testing.expectEqual(@as(usize, 1), f.finishedCount());
    try testing.expectEqual(abi.Reason.failed, f.finished.items[0].reason);
}

test "splash process: the engine bills what Splash reports it holds, known once open" {
    var f: Fake = undefined;
    try f.init("{}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    var m: abi.Memory = .{};
    memory(f.handle.?, &m);
    try testing.expectEqual(@as(u64, 123456), m.active);
}

test "splash process: it gets the decided context, the memory budget, the request limit and no secrets" {
    const env = @import("../../env.zig");
    var saved = env.override(.HF_TOKEN, "hf_secret");
    defer saved.restore();
    var f: Fake = undefined;
    try f.init("{}");
    defer f.deinit();
    try f.open_(32768, 9_000_000_000, TEST_LIMITS);
    const s = try f.seen();
    try testing.expectEqualStrings("serve-native", s.argv[0]);
    try testing.expectEqualStrings("32768", s.argv[2]);
    try testing.expectEqualStrings("9000000000", s.argv[3]);
    try testing.expectEqualStrings("--max-concurrent-requests", s.argv[4]);
    try testing.expectEqualStrings("4", s.argv[5]);
    var home = false;
    for (s.env) |name| {
        try testing.expect(!std.mem.eql(u8, name, "HF_TOKEN"));
        if (std.mem.eql(u8, name, "HOME")) home = true;
    }
    try testing.expect(home);
}

test "splash process: it gets the KV format and activations a model's settings chose, none by default" {
    for ([_]bool{ false, true }) |chosen| {
        var f: Fake = undefined;
        try f.init("{}");
        defer f.deinit();
        var o = try std.json.parseFromSliceLeaky(Settings, f.arena.allocator(), f.settings, .{});
        if (chosen) {
            o.kv_format = "bf16";
            o.activations = "bf16";
        }
        f.settings = try std.json.Stringify.valueAlloc(f.arena.allocator(), o, .{});
        try f.open_(0, 0, TEST_LIMITS);
        const line = try std.mem.join(f.arena.allocator(), " ", (try f.seen()).argv);
        try testing.expectEqual(chosen, std.mem.endsWith(u8, line, "--kv-format bf16 --activations bf16"));
        try testing.expectEqual(chosen, std.mem.indexOf(u8, line, "--kv-format") != null);
    }
}

test "splash process: kept state is salted by the request's salt, not its workload key" {
    var f: Fake = undefined;
    try f.init("{}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    const r: abi.Request = .{ .prompt = abi.span(u32, &.{1}), .max_tokens = 4, .salt = 77, .cache = .{ .key = 5 } };
    try testing.expect(submit(f.handle.?, 1, &r, .{ .ctx = &f, .event = Fake.event }).isOk());
    try testing.expect(f.request(2, &.{1}, &.{}).isOk());
    try f.waitFinished(2);
    const salts = try f.tmp.dir.readFileAlloc(testing.io, "model/salts.txt", f.arena.allocator(), .limited(256));
    try testing.expectEqualStrings("77 0\n0 0\n", salts);
}

test "splash process: a stop the host asked for finishes as stop, whatever Splash calls it" {
    var f: Fake = undefined;
    try f.init("{\"mode\":\"cancels_on_stop\",\"tokens\":[11,7]}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    try testing.expect(f.request(1, &.{ 1, 2 }, &.{7}).isOk());
    try f.waitFinished(1);
    try testing.expectEqual(abi.Reason.stop, f.finished.items[0].reason);
}

test "splash process: a child that dies or talks garbage is killed, fails each request once, and is not alive" {
    for ([_][]const u8{ "die_on_request", "garbage_on_request", "die_after_ready" }) |mode| {
        var f: Fake = undefined;
        var script: [64]u8 = undefined;
        try f.init(try std.fmt.bufPrint(&script, "{{\"mode\":\"{s}\"}}", .{mode}));
        defer f.deinit();
        try f.open_(0, 0, TEST_LIMITS);
        var prompt: [64]u32 = undefined;
        @memset(&prompt, 1);
        var refused: usize = 0;
        for (1..4) |id| if (!f.request(id, &prompt, &.{}).isOk()) {
            refused += 1;
        };
        try f.waitFinished(3 - refused);
        try testing.io.sleep(.fromMilliseconds(50), .awake);
        try testing.expectEqual(3 - refused, f.finishedCount());
        for (f.finished.items) |x| try testing.expectEqual(abi.Reason.failed, x.reason);
        try testing.expect(!alive(f.handle.?));
    }
}

test "splash process: a load that stalls is given up" {
    var f: Fake = undefined;
    try f.init("{\"mode\":\"hang_ready\"}");
    defer f.deinit();
    const start = std.Io.Timestamp.now(testing.io, .awake);
    try testing.expectError(error.OpenRefused, f.open_(0, 0, .{ .ready_silence_ms = 1_500, .exit_ms = 500 }));
    try testing.expect(msSince(start) < 8_000);
}

test "splash process: a child that stops reading blocks no submit, and close still returns" {
    var f: Fake = undefined;
    try f.init("{\"mode\":\"stall_stdin\"}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    const prompt = try testing.allocator.alloc(u32, 1 << 20);
    defer testing.allocator.free(prompt);
    @memset(prompt, 1);
    const start = std.Io.Timestamp.now(testing.io, .awake);
    try testing.expect(f.request(1, prompt, &.{}).isOk());
    cancel(f.handle.?, 1);
    try testing.expect(msSince(start) < 500);
    close(f.handle.?);
    f.handle = null;
    try testing.expect(msSince(start) < 8_000);
    try testing.expectEqual(@as(usize, 1), f.finishedCount());
}

test "splash process: a child that outlives its input is killed at close" {
    var f: Fake = undefined;
    try f.init("{\"mode\":\"ignore_eof\"}");
    defer f.deinit();
    try f.open_(0, 0, TEST_LIMITS);
    const pid: std.c.pid_t = @intCast((try f.seen()).pid);
    const start = std.Io.Timestamp.now(testing.io, .awake);
    close(f.handle.?);
    f.handle = null;
    try testing.expect(msSince(start) < 8_000);
    try testing.expect(std.c.kill(pid, @enumFromInt(0)) != 0);
}
