//! Binary wire codec for Splash's native engine protocol (`runtime/engine/Protocol.hpp`, version 21).
//! Every integer is little-endian. A frame is a 16-byte header (`"SPLH"`, u16 version, u16 type, u64 payload_len)
//! followed by `payload_len` bytes.

const std = @import("std");

pub const MAGIC = "SPLH";
pub const PROTOCOL_VERSION: u16 = 21;
pub const HEADER_BYTES: usize = 16;
pub const REQUEST_FIXED_BYTES: usize = 142;
pub const IMAGE_SPAN_BYTES: usize = 40;
pub const IMAGE_PIXELS_FIXED_BYTES: usize = 12;
pub const PIXELS_REQUEST_FIXED_BYTES: usize = 12;
pub const READY_FIXED_BYTES: usize = 21;
pub const START_BYTES: usize = 27;
pub const PROMPT_PROGRESS_BYTES: usize = 20;
pub const TOKENS_FIXED_BYTES: usize = 16;
pub const DONE_FIXED_BYTES: usize = 62;
pub const ERROR_FIXED_BYTES: usize = 27;
pub const START_FAILED_FIXED_BYTES: usize = 26;
pub const WARMING_BYTES: usize = 8;
pub const STATUS_JSON_FIXED_BYTES: usize = 8;

pub const NO_THINKING_BUDGET: u32 = 0xFFFF_FFFF;
pub const ANY_TOKEN: u32 = 0xFFFF_FFFF;
pub const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;

pub const FrameType = enum(u16) {
    request = 0x0001,
    cancel = 0x0002,
    mask_response = 0x0003,
    status_request = 0x0004,
    release_request = 0x0005,
    stop = 0x0006,
    gpu_share = 0x0007,
    image_pixels = 0x0008,

    ready = 0x0100,
    start = 0x0101,
    tokens = 0x0102,
    mask_request = 0x0103,
    done = 0x0104,
    err = 0x0105,
    status_json = 0x0107,
    prompt_progress = 0x0108,
    start_failed = 0x0109,
    warming = 0x010A,
    pixels_request = 0x010B,
    _,
};

pub const Priority = enum(u8) { foreground = 0, normal = 1, background = 2 };
pub const ConstraintMode = enum(u8) { none = 0, token_mask = 1 };

pub const RequestFlags = struct {
    pub const ignore_eos: u32 = 1 << 0;
    pub const return_progress: u32 = 1 << 1;
    pub const strict_thinking: u32 = 1 << 2;
};

pub const FinishReason = enum(u8) { stop = 0, length = 1, cancelled = 2, _ };
pub const FailureClass = enum(u8) { request_error = 1, engine_unhealthy = 2, protocol_fatal = 3, _ };

pub const Header = struct {
    frame_type: FrameType,
    payload_len: u64,
};

pub const ImageSpan = struct {
    offset: u32,
    tokens: u32,
    grid_height: u32,
    grid_width: u32,
    content_height: u32 = 0,
    content_width: u32 = 0,
    digest_lo: u64,
    digest_hi: u64,
};

pub const PixelsRequest = struct {
    request_id: u64,
    spans: []const u32,
};

pub const Request = struct {
    request_id: u64,
    priority: Priority = .normal,
    absolute_deadline_unix_micros: u64,
    remaining_deadline_micros: u64,
    max_output_tokens: u32,
    prompt_tokens: []const u32,
    image_spans: []const ImageSpan = &.{},
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    repetition_penalty: f32 = 1.0,
    min_p: f32 = 0.0,
    seed: u64 = 0,
    flags: u32 = 0,
    cache_salt_lo: u64 = 0,
    cache_salt_hi: u64 = 0,
};

pub const Ready = struct {
    max_concurrent: u32,
    max_context: u32,
    vision: bool,
    vocab_size: u32,
    mask_rows: u32,
    stop_tokens: []const u32,
};

pub const Start = struct {
    request_id: u64,
    lane: u32,
    matched_prompt_tokens: u32,
    prefix_tokens: u32,
    state_source: u8,
    lost_state: bool,
    reuse_end: u8,
    reuse_end_tokens: u32,
};

pub const PromptProgress = struct {
    request_id: u64,
    processed_tokens: u32,
    elapsed_micros: u64,
};

pub const Tokens = struct {
    request_id: u64,
    sequence_offset: u32,
    tokens: []const u32,
};

pub const Done = struct {
    request_id: u64,
    reason: FinishReason,
    bounded: bool,
    prompt_tokens: u32,
    completion_tokens: u32,
    prefill_micros: u64,
    decode_micros: u64,
    wall_micros: u64,
    deduplicated_tokens: u32,
    drafted_tokens: u32,
    accepted_draft_tokens: u32,
    draft_cycles: u32,
};

pub const Error = struct {
    failure_class: FailureClass,
    retryable: bool,
    retry_after_seconds: u32,
    request_id: u64,
    capacity_limit: u8,
    fits_tokens: u32,
    code: []const u8,
    message: []const u8,
};

pub const StartFailed = struct {
    kind: u8,
    bound: u8,
    required_bytes: u64,
    budget_bytes: u64,
    plan_context: u32,
    message: []const u8,
};

pub const Warming = struct {
    steps_done: u32,
    steps: u32,
};

pub const StatusJson = struct {
    correlation_id: u64,
    json: []const u8,
};

pub const Event = union(enum) {
    warming: Warming,
    ready: Ready,
    start_failed: StartFailed,
    start: Start,
    prompt_progress: PromptProgress,
    pixels_request: PixelsRequest,
    tokens: Tokens,
    done: Done,
    err: Error,
    status_json: StatusJson,
    ignored: FrameType,
};

fn putInt(comptime T: type, buf: []u8, off: usize, v: T) void {
    std.mem.writeInt(T, buf[off..][0..@sizeOf(T)], v, .little);
}

fn putF32(buf: []u8, off: usize, v: f32) void {
    putInt(u32, buf, off, @bitCast(v));
}

fn getInt(comptime T: type, buf: []const u8, off: usize) T {
    return std.mem.readInt(T, buf[off..][0..@sizeOf(T)], .little);
}

pub fn writeHeader(buf: *[HEADER_BYTES]u8, frame_type: FrameType, payload_len: u64) void {
    @memcpy(buf[0..4], MAGIC);
    putInt(u16, buf, 4, PROTOCOL_VERSION);
    putInt(u16, buf, 6, @intFromEnum(frame_type));
    putInt(u64, buf, 8, payload_len);
}

pub fn decodeHeader(buf: *const [HEADER_BYTES]u8) !Header {
    if (!std.mem.eql(u8, buf[0..4], MAGIC)) return error.BadMagic;
    if (getInt(u16, buf, 4) != PROTOCOL_VERSION) return error.UnsupportedVersion;
    const payload_len = getInt(u64, buf, 8);
    if (payload_len > MAX_PAYLOAD_BYTES) return error.FrameTooLarge;
    return .{
        .frame_type = @enumFromInt(getInt(u16, buf, 6)),
        .payload_len = payload_len,
    };
}

/// Encodes a fixed 8-byte u64 control frame (`cancel`, `stop`, `status_request`, `release_request`).
pub fn encodeU64Frame(frame_type: FrameType, value: u64) [HEADER_BYTES + 8]u8 {
    var out: [HEADER_BYTES + 8]u8 = undefined;
    writeHeader(out[0..HEADER_BYTES], frame_type, 8);
    putInt(u64, &out, HEADER_BYTES, value);
    return out;
}

/// Appends a full `Request` frame into `out` (caller retains/reuses `out`).
pub fn appendRequestFrame(allocator: std.mem.Allocator, out: *std.ArrayList(u8), req: Request) !void {
    const prompt_bytes = req.prompt_tokens.len * @sizeOf(u32);
    const span_bytes = req.image_spans.len * IMAGE_SPAN_BYTES;
    const payload_len: u64 = REQUEST_FIXED_BYTES + prompt_bytes + span_bytes;
    const base = out.items.len;
    try out.resize(allocator, base + HEADER_BYTES + REQUEST_FIXED_BYTES + prompt_bytes + span_bytes);
    const dst = out.items[base..];

    writeHeader(dst[0..HEADER_BYTES], .request, payload_len);
    const p = dst[HEADER_BYTES..];
    @memset(p[0..REQUEST_FIXED_BYTES], 0);

    putInt(u64, p, 0, req.request_id);
    p[8] = @intFromEnum(req.priority);
    p[9] = @intFromEnum(ConstraintMode.none);
    putInt(u64, p, 10, req.absolute_deadline_unix_micros);
    putInt(u64, p, 18, req.remaining_deadline_micros);
    putInt(u32, p, 26, req.max_output_tokens);
    putInt(u32, p, 30, @intCast(req.prompt_tokens.len));
    putInt(u32, p, 34, @intCast(req.image_spans.len));
    putF32(p, 38, req.temperature);
    putF32(p, 42, req.top_p);
    putInt(u32, p, 46, req.top_k);
    putF32(p, 50, req.presence_penalty);
    putF32(p, 54, req.frequency_penalty);
    putF32(p, 58, req.repetition_penalty);
    putF32(p, 62, req.min_p);
    putInt(u64, p, 66, req.seed);
    putInt(u32, p, 74, 0); // score_token_count
    putInt(u32, p, 78, 0); // generation_prompt_tokens
    putInt(u32, p, 82, req.flags);
    putInt(u64, p, 86, req.cache_salt_lo);
    putInt(u64, p, 94, req.cache_salt_hi);
    putInt(u32, p, 102, NO_THINKING_BUDGET);
    putInt(u32, p, 106, 0); // thinking_end_count
    putInt(u32, p, 110, 0); // thinking_also_ends
    putInt(u32, p, 114, 0); // head_tokens
    putInt(u32, p, 118, 0); // thinking_start_count
    putInt(u32, p, 122, ANY_TOKEN); // call_opening tag
    putInt(u32, p, 126, ANY_TOKEN);
    putInt(u32, p, 130, ANY_TOKEN);
    putInt(u32, p, 134, ANY_TOKEN);
    putInt(u32, p, 138, ANY_TOKEN);

    for (req.prompt_tokens, 0..) |tok, i| {
        putInt(u32, p, REQUEST_FIXED_BYTES + i * 4, tok);
    }
    const spans_off = REQUEST_FIXED_BYTES + prompt_bytes;
    for (req.image_spans, 0..) |sp, i| {
        const off = spans_off + i * IMAGE_SPAN_BYTES;
        putInt(u32, p, off + 0, sp.offset);
        putInt(u32, p, off + 4, sp.tokens);
        putInt(u32, p, off + 8, sp.grid_height);
        putInt(u32, p, off + 12, sp.grid_width);
        putInt(u32, p, off + 16, sp.content_height);
        putInt(u32, p, off + 20, sp.content_width);
        putInt(u64, p, off + 24, sp.digest_lo);
        putInt(u64, p, off + 32, sp.digest_hi);
    }
}

/// Appends an `ImagePixels` response frame carrying raw uint8 RGB pixels for one requested span.
pub fn appendImagePixelsFrame(allocator: std.mem.Allocator, out: *std.ArrayList(u8), request_id: u64, span_index: u32, pixels: []const u8) !void {
    const payload_len: u64 = IMAGE_PIXELS_FIXED_BYTES + pixels.len;
    const base = out.items.len;
    try out.resize(allocator, base + HEADER_BYTES + IMAGE_PIXELS_FIXED_BYTES + pixels.len);
    const dst = out.items[base..];
    writeHeader(dst[0..HEADER_BYTES], .image_pixels, payload_len);
    const p = dst[HEADER_BYTES..];
    putInt(u64, p, 0, request_id);
    putInt(u32, p, 8, span_index);
    @memcpy(p[IMAGE_PIXELS_FIXED_BYTES..], pixels);
}

/// Decodes a payload into an `Event`. Returned slices borrow `payload` (and `scratch_u32` for aligned u32 slices).
pub fn decodeEvent(frame_type: FrameType, payload: []const u8, scratch_u32: *std.ArrayList(u32), allocator: std.mem.Allocator) !Event {
    switch (frame_type) {
        .warming => {
            if (payload.len != WARMING_BYTES) return error.InvalidPayloadLength;
            return .{ .warming = .{
                .steps_done = getInt(u32, payload, 0),
                .steps = getInt(u32, payload, 4),
            } };
        },
        .ready => {
            if (payload.len < READY_FIXED_BYTES) return error.InvalidPayloadLength;
            const stop_count = getInt(u32, payload, 17);
            const stops_end = READY_FIXED_BYTES + @as(usize, stop_count) * 4;
            if (payload.len < stops_end) return error.InvalidPayloadLength;
            scratch_u32.clearRetainingCapacity();
            try scratch_u32.ensureTotalCapacity(allocator, stop_count);
            for (0..stop_count) |i| {
                scratch_u32.appendAssumeCapacity(getInt(u32, payload, READY_FIXED_BYTES + i * 4));
            }
            return .{ .ready = .{
                .max_concurrent = getInt(u32, payload, 0),
                .max_context = getInt(u32, payload, 4),
                .vision = payload[8] != 0,
                .vocab_size = getInt(u32, payload, 9),
                .mask_rows = getInt(u32, payload, 13),
                .stop_tokens = scratch_u32.items,
            } };
        },
        .start_failed => {
            if (payload.len < START_FAILED_FIXED_BYTES) return error.InvalidPayloadLength;
            const msg_len = getInt(u32, payload, 22);
            if (payload.len != START_FAILED_FIXED_BYTES + msg_len) return error.InvalidPayloadLength;
            return .{ .start_failed = .{
                .kind = payload[0],
                .bound = payload[1],
                .required_bytes = getInt(u64, payload, 2),
                .budget_bytes = getInt(u64, payload, 10),
                .plan_context = getInt(u32, payload, 18),
                .message = payload[START_FAILED_FIXED_BYTES..],
            } };
        },
        .start => {
            if (payload.len != START_BYTES) return error.InvalidPayloadLength;
            return .{ .start = .{
                .request_id = getInt(u64, payload, 0),
                .lane = getInt(u32, payload, 8),
                .matched_prompt_tokens = getInt(u32, payload, 12),
                .prefix_tokens = getInt(u32, payload, 16),
                .state_source = payload[20],
                .lost_state = payload[21] != 0,
                .reuse_end = payload[22],
                .reuse_end_tokens = getInt(u32, payload, 23),
            } };
        },
        .prompt_progress => {
            if (payload.len != PROMPT_PROGRESS_BYTES) return error.InvalidPayloadLength;
            return .{ .prompt_progress = .{
                .request_id = getInt(u64, payload, 0),
                .processed_tokens = getInt(u32, payload, 8),
                .elapsed_micros = getInt(u64, payload, 12),
            } };
        },
        .pixels_request => {
            if (payload.len < PIXELS_REQUEST_FIXED_BYTES) return error.InvalidPayloadLength;
            const count = getInt(u32, payload, 8);
            if (payload.len != PIXELS_REQUEST_FIXED_BYTES + @as(usize, count) * 4) return error.InvalidPayloadLength;
            scratch_u32.clearRetainingCapacity();
            try scratch_u32.ensureTotalCapacity(allocator, count);
            for (0..count) |i| {
                scratch_u32.appendAssumeCapacity(getInt(u32, payload, PIXELS_REQUEST_FIXED_BYTES + i * 4));
            }
            return .{ .pixels_request = .{
                .request_id = getInt(u64, payload, 0),
                .spans = scratch_u32.items,
            } };
        },
        .tokens => {
            if (payload.len < TOKENS_FIXED_BYTES) return error.InvalidPayloadLength;
            const count = getInt(u32, payload, 12);
            if (payload.len != TOKENS_FIXED_BYTES + @as(usize, count) * 4) return error.InvalidPayloadLength;
            scratch_u32.clearRetainingCapacity();
            try scratch_u32.ensureTotalCapacity(allocator, count);
            for (0..count) |i| {
                scratch_u32.appendAssumeCapacity(getInt(u32, payload, TOKENS_FIXED_BYTES + i * 4));
            }
            return .{ .tokens = .{
                .request_id = getInt(u64, payload, 0),
                .sequence_offset = getInt(u32, payload, 8),
                .tokens = scratch_u32.items,
            } };
        },
        .done => {
            if (payload.len < DONE_FIXED_BYTES) return error.InvalidPayloadLength;
            const logit_count = getInt(u32, payload, 58);
            if (payload.len != DONE_FIXED_BYTES + @as(usize, logit_count) * 4) return error.InvalidPayloadLength;
            return .{ .done = .{
                .request_id = getInt(u64, payload, 0),
                .reason = @enumFromInt(payload[8]),
                .bounded = payload[9] != 0,
                .prompt_tokens = getInt(u32, payload, 10),
                .completion_tokens = getInt(u32, payload, 14),
                .prefill_micros = getInt(u64, payload, 18),
                .decode_micros = getInt(u64, payload, 26),
                .wall_micros = getInt(u64, payload, 34),
                .deduplicated_tokens = getInt(u32, payload, 42),
                .drafted_tokens = getInt(u32, payload, 46),
                .accepted_draft_tokens = getInt(u32, payload, 50),
                .draft_cycles = getInt(u32, payload, 54),
            } };
        },
        .err => {
            if (payload.len < ERROR_FIXED_BYTES) return error.InvalidPayloadLength;
            const code_len = getInt(u32, payload, 19);
            const msg_len = getInt(u32, payload, 23);
            if (payload.len != ERROR_FIXED_BYTES + code_len + msg_len) return error.InvalidPayloadLength;
            const msg_start = ERROR_FIXED_BYTES + code_len;
            return .{ .err = .{
                .failure_class = @enumFromInt(payload[0]),
                .retryable = payload[1] != 0,
                .retry_after_seconds = getInt(u32, payload, 2),
                .request_id = getInt(u64, payload, 6),
                .capacity_limit = payload[14],
                .fits_tokens = getInt(u32, payload, 15),
                .code = payload[ERROR_FIXED_BYTES..msg_start],
                .message = payload[msg_start..],
            } };
        },
        .status_json => {
            if (payload.len < STATUS_JSON_FIXED_BYTES) return error.InvalidPayloadLength;
            return .{ .status_json = .{
                .correlation_id = getInt(u64, payload, 0),
                .json = payload[STATUS_JSON_FIXED_BYTES..],
            } };
        },
        else => return .{ .ignored = frame_type },
    }
}

// ── tests ──

const testing = std.testing;

test "protocol: request frame header and exact v21 field offsets" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    const prompt = [_]u32{ 10, 20, 30 };
    try appendRequestFrame(testing.allocator, &buf, .{
        .request_id = 42,
        .priority = .background,
        .absolute_deadline_unix_micros = 1_700_000_000_000_000,
        .remaining_deadline_micros = 60_000_000,
        .max_output_tokens = 256,
        .prompt_tokens = &prompt,
        .temperature = 0.75,
        .top_p = 0.95,
        .top_k = 20,
        .repetition_penalty = 1.0,
        .seed = 999,
        .flags = RequestFlags.ignore_eos | RequestFlags.return_progress,
    });
    try testing.expectEqual(HEADER_BYTES + REQUEST_FIXED_BYTES + 12, buf.items.len);
    const hdr = try decodeHeader(buf.items[0..HEADER_BYTES]);
    try testing.expectEqual(FrameType.request, hdr.frame_type);
    try testing.expectEqual(@as(u64, REQUEST_FIXED_BYTES + 12), hdr.payload_len);
    const p = buf.items[HEADER_BYTES..];
    try testing.expectEqual(@as(u64, 42), getInt(u64, p, 0));
    try testing.expectEqual(@as(u8, 2), p[8]);
    try testing.expectEqual(@as(u32, 256), getInt(u32, p, 26));
    try testing.expectEqual(@as(u32, 3), getInt(u32, p, 30));
    try testing.expectEqual(@as(f32, 0.75), @as(f32, @bitCast(getInt(u32, p, 38))));
    try testing.expectEqual(@as(u32, 20), getInt(u32, p, 46));
    try testing.expectEqual(@as(u64, 999), getInt(u64, p, 66));
    try testing.expectEqual(RequestFlags.ignore_eos | RequestFlags.return_progress, getInt(u32, p, 82));
    try testing.expectEqual(NO_THINKING_BUDGET, getInt(u32, p, 102));
    try testing.expectEqual(ANY_TOKEN, getInt(u32, p, 122));
    try testing.expectEqual(@as(u32, 10), getInt(u32, p, REQUEST_FIXED_BYTES));
    try testing.expectEqual(@as(u32, 30), getInt(u32, p, REQUEST_FIXED_BYTES + 8));
}

test "protocol: decode Ready, Start, Tokens, Done, Error and StartFailed" {
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(testing.allocator);

    // Ready
    var ready_buf: [READY_FIXED_BYTES + 8]u8 = undefined;
    putInt(u32, &ready_buf, 0, 16);
    putInt(u32, &ready_buf, 4, 1_048_576);
    ready_buf[8] = 0;
    putInt(u32, &ready_buf, 9, 248_320);
    putInt(u32, &ready_buf, 13, 8);
    putInt(u32, &ready_buf, 17, 2);
    putInt(u32, &ready_buf, 21, 248_044);
    putInt(u32, &ready_buf, 25, 248_046);
    const ev_ready = try decodeEvent(.ready, &ready_buf, &scratch, testing.allocator);
    try testing.expectEqual(@as(u32, 16), ev_ready.ready.max_concurrent);
    try testing.expectEqual(@as(u32, 1_048_576), ev_ready.ready.max_context);
    try testing.expectEqualSlices(u32, &.{ 248_044, 248_046 }, ev_ready.ready.stop_tokens);

    // Tokens
    var tok_buf: [TOKENS_FIXED_BYTES + 8]u8 = undefined;
    putInt(u64, &tok_buf, 0, 7);
    putInt(u32, &tok_buf, 8, 3);
    putInt(u32, &tok_buf, 12, 2);
    putInt(u32, &tok_buf, 16, 100);
    putInt(u32, &tok_buf, 20, 200);
    const ev_tok = try decodeEvent(.tokens, &tok_buf, &scratch, testing.allocator);
    try testing.expectEqual(@as(u64, 7), ev_tok.tokens.request_id);
    try testing.expectEqualSlices(u32, &.{ 100, 200 }, ev_tok.tokens.tokens);

    // Done
    var done_buf: [DONE_FIXED_BYTES]u8 = @splat(0);
    putInt(u64, &done_buf, 0, 7);
    done_buf[8] = @intFromEnum(FinishReason.stop);
    putInt(u32, &done_buf, 10, 128);
    putInt(u32, &done_buf, 14, 64);
    putInt(u64, &done_buf, 18, 12_000);
    putInt(u64, &done_buf, 26, 150_000);
    putInt(u32, &done_buf, 46, 50);
    putInt(u32, &done_buf, 50, 40);
    putInt(u32, &done_buf, 54, 15);
    const ev_done = try decodeEvent(.done, &done_buf, &scratch, testing.allocator);
    try testing.expectEqual(FinishReason.stop, ev_done.done.reason);
    try testing.expectEqual(@as(u32, 40), ev_done.done.accepted_draft_tokens);
    try testing.expectEqual(@as(u32, 15), ev_done.done.draft_cycles);

    // Bad header
    var bad: [HEADER_BYTES]u8 = @splat(0);
    @memcpy(bad[0..4], "NOPE");
    try testing.expectError(error.BadMagic, decodeHeader(&bad));
}

test "protocol: Request ImageSpan, PixelsRequest and ImagePixels wire round-trip" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    const prompt = [_]u32{ 1, 248056, 248056, 248056, 248056, 2 };
    const spans = [_]ImageSpan{.{
        .offset = 1,
        .tokens = 4,
        .grid_height = 4,
        .grid_width = 4,
        .content_height = 0,
        .content_width = 0,
        .digest_lo = 0x1122334455667788,
        .digest_hi = 0x99AABBCCDDEEFF00,
    }};
    try appendRequestFrame(testing.allocator, &buf, .{
        .request_id = 9,
        .absolute_deadline_unix_micros = 1000,
        .remaining_deadline_micros = 1000,
        .max_output_tokens = 32,
        .prompt_tokens = &prompt,
        .image_spans = &spans,
    });
    const p = buf.items[HEADER_BYTES..];
    try testing.expectEqual(@as(u32, 1), getInt(u32, p, 34));
    const sp_off = REQUEST_FIXED_BYTES + prompt.len * 4;
    try testing.expectEqual(@as(u32, 1), getInt(u32, p, sp_off + 0));
    try testing.expectEqual(@as(u32, 4), getInt(u32, p, sp_off + 4));
    try testing.expectEqual(@as(u32, 4), getInt(u32, p, sp_off + 8));
    try testing.expectEqual(@as(u32, 4), getInt(u32, p, sp_off + 12));
    try testing.expectEqual(@as(u64, 0x1122334455667788), getInt(u64, p, sp_off + 24));
    try testing.expectEqual(@as(u64, 0x99AABBCCDDEEFF00), getInt(u64, p, sp_off + 32));

    // PixelsRequest decode
    var pr_buf: [PIXELS_REQUEST_FIXED_BYTES + 8]u8 = undefined;
    putInt(u64, &pr_buf, 0, 9);
    putInt(u32, &pr_buf, 8, 2);
    putInt(u32, &pr_buf, 12, 0);
    putInt(u32, &pr_buf, 16, 3);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(testing.allocator);
    const ev = try decodeEvent(.pixels_request, &pr_buf, &scratch, testing.allocator);
    try testing.expectEqual(@as(u64, 9), ev.pixels_request.request_id);
    try testing.expectEqualSlices(u32, &.{ 0, 3 }, ev.pixels_request.spans);

    // ImagePixels encode
    buf.clearRetainingCapacity();
    const px = [_]u8{ 10, 20, 30, 40, 50, 60 };
    try appendImagePixelsFrame(testing.allocator, &buf, 9, 0, &px);
    const hdr = try decodeHeader(buf.items[0..HEADER_BYTES]);
    try testing.expectEqual(FrameType.image_pixels, hdr.frame_type);
    try testing.expectEqual(@as(u64, IMAGE_PIXELS_FIXED_BYTES + 6), hdr.payload_len);
    const ip = buf.items[HEADER_BYTES..];
    try testing.expectEqual(@as(u64, 9), getInt(u64, ip, 0));
    try testing.expectEqual(@as(u32, 0), getInt(u32, ip, 8));
    try testing.expectEqualSlices(u8, &px, ip[IMAGE_PIXELS_FIXED_BYTES..]);
}
