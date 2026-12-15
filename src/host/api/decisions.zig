//! The decision contracts a chat model answers on its own trunk (`mlx.Facts.decisions`): Jev-Style `POST /predict`,
//! OpenAI's `POST /v1/decisions` (`questions` an array) and SystemOne's (`questions` an object; `/v1/systemone` too).
//! Every question is a coded choice after one shared state header, its answer a softmax over its options' code
//! logits, each code's bare and space-prefixed tokens combined (`logaddexp`). A request's images (`images`, OpenAI
//! `input_image` parts) sit between the header and the state.

const std = @import("std");
const djson = @import("../../sdk/decision/json.zig");

pub const Route = enum { predict, decisions };
pub const Schema = enum { predict, openai, systemone };
pub const QType = enum { predicate, choice, score };

/// Option codes: the letters `A`..`Z`, then the two-letter codes the tokenizer spells in one token (`Labels`).
pub const MAX_OPTIONS = 255;
pub const MAX_LETTERS = 26;
pub const MAX_SCORE_LEVELS = 10;
pub const MAX_QUESTIONS = 1024;
pub const MAX_IMAGES = 16;
/// The shortest prefix the trunk keeps a snapshot of (`plugins/qwen4_exp/decision.zig` `MIN_CACHED_PREFIX`).
pub const MIN_SHARED_PREFIX = 16;

const HEADER_OPEN = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
    "<|im_start|>system\nYou are a decision function. Read the state, then answer the question by choosing exactly one option. ";
const HEADER_CLOSE = "<|im_end|>\n<|im_start|>user\n[State]\n";
/// The prompt up to the state; the answer is the token after the empty think block (no `Answer:` cue).
pub const HEADER = HEADER_OPEN ++ "Reply with only the option letter." ++ HEADER_CLOSE;
/// The header of a request with a question past `MAX_LETTERS` options, whose codes run to two letters.
pub const HEADER_CODES = HEADER_OPEN ++ "Reply with only the option code." ++ HEADER_CLOSE;
const QUESTION_OPEN = "\n\n[Question]\n";
const OPTIONS_OPEN = "\n\n[Options]\n";
const ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think></think>";

/// What an option answers as: an OpenAI choice's value (string or boolean), else its text.
pub const Value = union(enum) { text: []const u8, boolean: bool };

pub const Question = struct {
    qtype: QType,
    /// OpenAI's `name` (null when absent) or SystemOne's question id.
    name: ?[]const u8 = null,
    instructions: []const u8,
    /// The option lines the prompt lists, in request order.
    options: []const []const u8,
    /// Each option's answer value: a choice's value or label, a score level's label; empty for a predicate.
    values: []const Value = &.{},
};

pub const Request = struct {
    json: std.json.Parsed(std.json.Value),
    arena: std.heap.ArenaAllocator,
    schema: Schema,
    state: []const u8,
    questions: []const Question,
    /// Base64 images or `data:` URLs, top-level `images` first, then `input_image` parts in transcript order.
    images: []const []const u8 = &.{},
    temperature: f64 = 1.0,
    /// Each question is also asked with its options reversed, and the two answers averaged.
    permutation_average: bool = false,

    pub fn deinit(self: *Request) void {
        self.arena.deinit();
        self.json.deinit();
    }

    /// Prompts per question: one, or one per option order.
    pub fn orders(self: *const Request) usize {
        return if (self.permutation_average) 2 else 1;
    }

    /// A request's share of a merged pass (`GenRequest.merge.weight`): its prompt count.
    pub fn weight(self: *const Request) usize {
        return self.questions.len * self.orders();
    }

    /// The most options any question has.
    pub fn maxOptions(self: *const Request) usize {
        var m: usize = 0;
        for (self.questions) |q| m = @max(m, q.options.len);
        return m;
    }

    /// `HEADER`, or `HEADER_CODES` when a question's codes run past the letters.
    pub fn header(self: *const Request) []const u8 {
        return if (self.maxOptions() > MAX_LETTERS) HEADER_CODES else HEADER;
    }
};

pub const Refusal = struct {
    status: u16,
    buf: [384]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Refusal) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn of(status: u16, comptime fmt: []const u8, args: anytype) Refusal {
        var r: Refusal = .{ .status = status };
        const text: []const u8 = std.fmt.bufPrint(&r.buf, fmt, args) catch &r.buf;
        r.len = text.len;
        return r;
    }
};

pub const Parsed = union(enum) { ok: Request, bad: Refusal };

const Parser = struct {
    a: std.mem.Allocator,
    status: u16,
    refusal: Refusal = .{ .status = 400 },
    images: std.ArrayList([]const u8) = .empty,

    fn fail(p: *Parser, comptime fmt: []const u8, args: anytype) error{Refused} {
        p.refusal = Refusal.of(p.status, fmt, args);
        return error.Refused;
    }

    /// One image for the prefix; a remote URL is refused, never fetched.
    fn addImage(p: *Parser, s: []const u8, comptime what: []const u8, args: anytype) Error!void {
        if (std.mem.startsWith(u8, s, "http://") or std.mem.startsWith(u8, s, "https://"))
            return p.fail(what ++ " is a remote URL, which is not fetched: send base64 or a data:image/...;base64, URL", args);
        if (p.images.items.len == MAX_IMAGES) return p.fail("a request takes at most {d} images", .{MAX_IMAGES});
        try p.images.append(p.a, s);
    }
};

const Error = error{ Refused, OutOfMemory };

/// The body of a decision request on `route`, every refusal named: 422 on `/predict` (its clients' contract), 400 on
/// `/v1/decisions`.
pub fn parse(gpa: std.mem.Allocator, body: []const u8, route: Route) error{OutOfMemory}!Parsed {
    const status: u16 = if (route == .predict) 422 else 400;
    djson.checkJsonDepth(body) catch return .{ .bad = .of(status, "{s}", .{djson.errorMessage(error.NestingTooDeep).?}) };
    var json = djson.parseRequestJson(gpa, body) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .bad = .of(status, "the request body is not valid JSON", .{}) },
    };
    var req: Request = .{ .json = json, .arena = .init(gpa), .schema = .predict, .state = "", .questions = &.{} };
    var p: Parser = .{ .a = req.arena.allocator(), .status = status };
    fill(&p, &req, route) catch |e| {
        req.arena.deinit();
        json.deinit();
        return switch (e) {
            error.Refused => .{ .bad = p.refusal },
            error.OutOfMemory => error.OutOfMemory,
        };
    };
    req.images = p.images.items;
    return .{ .ok = req };
}

fn fill(p: *Parser, req: *Request, route: Route) Error!void {
    if (req.json.value != .object) return p.fail("the request body must be a JSON object", .{});
    const obj = req.json.value.object;
    if (field(obj, "temperature")) |v| {
        const t = number(v) orelse return p.fail("'temperature' must be a number above 0", .{});
        if (!(t > 0) or !std.math.isFinite(t)) return p.fail("'temperature' must be a number above 0", .{});
        req.temperature = t;
    }
    if (field(obj, "permutation_average")) |v| {
        if (v != .bool) return p.fail("'permutation_average' must be a boolean", .{});
        req.permutation_average = v.bool;
    }
    // Read before `input`, so an `input_image` part's `[image N]` counts after these.
    if (field(obj, "images")) |v| {
        if (v != .array) return p.fail("'images' must be an array of base64 strings or data URLs", .{});
        for (v.array.items, 0..) |x, k| {
            if (x != .string or x.string.len == 0) return p.fail("images[{d}] must be a non-empty base64 string or data URL", .{k});
            try p.addImage(x.string, "images[{d}]", .{k});
        }
    }
    switch (route) {
        .predict => try fillPredict(p, req, obj),
        .decisions => {
            const qs = field(obj, "questions") orelse return p.fail("'questions' is required", .{});
            switch (qs) {
                .array => |arr| try fillOpenAi(p, req, obj, arr.items),
                .object => |m| try fillSystemOne(p, req, obj, m),
                else => return p.fail("'questions' must be an array (OpenAI) or an object of questions by id (SystemOne)", .{}),
            }
        },
    }
}

/// `obj[key]`, with a JSON null read as absent.
fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

fn fillPredict(p: *Parser, req: *Request, obj: std.json.ObjectMap) Error!void {
    req.schema = .predict;
    const state = field(obj, "state") orelse return p.fail("'state' is required", .{});
    if (state != .string) return p.fail("'state' must be a string", .{});
    const question = field(obj, "question") orelse return p.fail("'question' is required", .{});
    if (question != .string) return p.fail("'question' must be a string", .{});
    const ov = field(obj, "options") orelse return p.fail("'options' is required", .{});
    if (ov != .array) return p.fail("'options' must be an array of strings", .{});
    const items = ov.array.items;
    if (items.len < 2 or items.len > MAX_OPTIONS) return p.fail("'options' must have 2 to {d} entries, got {d}", .{ MAX_OPTIONS, items.len });
    const options = try p.a.alloc([]const u8, items.len);
    const values = try p.a.alloc(Value, items.len);
    for (items, options, values, 0..) |item, *o, *v, i| {
        if (item != .string) return p.fail("options[{d}] must be a string", .{i});
        for (options[0..i], 0..) |prev, j| if (std.mem.eql(u8, prev, item.string)) return p.fail("options[{d}] repeats options[{d}]", .{ i, j });
        o.* = item.string;
        v.* = .{ .text = item.string };
    }
    const qs = try p.a.alloc(Question, 1);
    qs[0] = .{ .qtype = .choice, .instructions = question.string, .options = options, .values = values };
    req.state = state.string;
    req.questions = qs;
}

fn fillOpenAi(p: *Parser, req: *Request, obj: std.json.ObjectMap, items: []const std.json.Value) Error!void {
    req.schema = .openai;
    const input = field(obj, "input") orelse return p.fail("'input' is required", .{});
    req.state = switch (input) {
        .string => |s| s,
        .array => |arr| try transcript(p, arr.items),
        else => return p.fail("'input' must be a string or an array of input items", .{}),
    };
    if (items.len < 1 or items.len > MAX_QUESTIONS) return p.fail("'questions' must have 1 to {d} entries, got {d}", .{ MAX_QUESTIONS, items.len });
    const qs = try p.a.alloc(Question, items.len);
    for (items, qs, 0..) |v, *q, i| q.* = try openAiQuestion(p, v, i);
    req.questions = qs;
}

fn openAiQuestion(p: *Parser, v: std.json.Value, i: usize) Error!Question {
    if (v != .object) return p.fail("questions[{d}] must be an object", .{i});
    const o = v.object;
    const tv = field(o, "type") orelse return p.fail("questions[{d}].type is required", .{i});
    const qtype = if (tv == .string) std.meta.stringToEnum(QType, tv.string) else null;
    const kind = qtype orelse return p.fail("questions[{d}].type must be predicate, choice or score", .{i});
    const name: ?[]const u8 = if (field(o, "name")) |n| switch (n) {
        .string => |s| s,
        else => return p.fail("questions[{d}].name must be a string", .{i}),
    } else null;
    const instructions = try instructionText(p, field(o, "instructions"), i);
    switch (kind) {
        .predicate => return .{ .qtype = .predicate, .name = name, .instructions = instructions, .options = &YES_NO },
        .choice => {
            const cv = field(o, "choices") orelse return p.fail("questions[{d}].choices is required", .{i});
            if (cv != .array or cv.array.items.len < 2 or cv.array.items.len > MAX_OPTIONS)
                return p.fail("questions[{d}].choices must have 2 to {d} entries", .{ i, MAX_OPTIONS });
            const items = cv.array.items;
            const options = try p.a.alloc([]const u8, items.len);
            const values = try p.a.alloc(Value, items.len);
            for (items, options, values, 0..) |c, *line, *val_out, j| {
                const val = if (c == .object) field(c.object, "value") else null;
                val_out.* = switch (val orelse .null) {
                    .string => |s| .{ .text = s },
                    .bool => |b| .{ .boolean = b },
                    else => return p.fail("questions[{d}].choices[{d}].value must be a string or a boolean", .{ i, j }),
                };
                const text = valueText(val_out.*);
                // The model reads only the text, so `true` and "true" would be one option.
                for (values[0..j], 0..) |prev, k| if (std.mem.eql(u8, valueText(prev), text))
                    return p.fail("questions[{d}].choices[{d}].value repeats choices[{d}] as text", .{ i, j, k });
                line.* = try optionLine(p, text, field(c.object, "description"), i);
            }
            return .{ .qtype = .choice, .name = name, .instructions = instructions, .options = options, .values = values };
        },
        .score => {
            const lv = field(o, "levels") orelse return p.fail("questions[{d}].levels is required", .{i});
            if (lv != .array or lv.array.items.len < 2 or lv.array.items.len > MAX_SCORE_LEVELS)
                return p.fail("questions[{d}].levels must have 2 to {d} entries", .{ i, MAX_SCORE_LEVELS });
            const items = lv.array.items;
            const options = try p.a.alloc([]const u8, items.len);
            const values = try p.a.alloc(Value, items.len);
            for (items, options, values, 0..) |l, *line, *val_out, j| {
                const label = if (l == .object) field(l.object, "label") else null;
                if (label == null or label.? != .string) return p.fail("questions[{d}].levels[{d}].label must be a string", .{ i, j });
                val_out.* = .{ .text = label.?.string };
                line.* = try optionLine(p, label.?.string, field(l.object, "description"), i);
            }
            return .{ .qtype = .score, .name = name, .instructions = instructions, .options = options, .values = values };
        },
    }
}

const YES_NO = [_][]const u8{ "yes", "no" };

fn valueText(v: Value) []const u8 {
    return switch (v) {
        .text => |s| s,
        .boolean => |b| if (b) "true" else "false",
    };
}

/// `text`, or `text: description` when the description is a non-empty string.
fn optionLine(p: *Parser, text: []const u8, desc: ?std.json.Value, i: usize) Error![]const u8 {
    const d = desc orelse return text;
    if (d != .string) return p.fail("questions[{d}]: a description must be a string", .{i});
    if (d.string.len == 0) return text;
    return std.fmt.allocPrint(p.a, "{s}: {s}", .{ text, d.string });
}

/// SystemOne criteria value: a string or any structured JSON value serialized via `jsonText`.
fn criteriaLine(p: *Parser, text: []const u8, desc: ?std.json.Value) Error![]const u8 {
    const d = desc orelse return text;
    return switch (d) {
        .null => text,
        .string => |s| if (s.len == 0) text else std.fmt.allocPrint(p.a, "{s}: {s}", .{ text, s }),
        else => std.fmt.allocPrint(p.a, "{s}: {s}", .{ text, try jsonText(p, d) }),
    };
}

/// A question's instructions: a string, or content parts (text and JSON; every question sees the request's images).
fn instructionText(p: *Parser, v: ?std.json.Value, i: usize) Error![]const u8 {
    const x = v orelse return "";
    return switch (x) {
        .string => |s| s,
        .array => |arr| contentText(p, arr.items, "questions[].instructions", i, false),
        else => p.fail("questions[{d}].instructions must be a string or an array of content parts", .{i}),
    };
}

/// Content parts as lines of text: text parts as they are, a refusal marked, JSON data serialized, an image (where
/// `images_ok`) taken for the prefix and marked `[image N]`, N its 1-based place among the request's images.
fn contentText(p: *Parser, parts: []const std.json.Value, comptime what: []const u8, i: usize, images_ok: bool) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (parts, 0..) |part, j| {
        if (j > 0) try out.append(p.a, '\n');
        const kind = if (part == .object) field(part.object, "type") else null;
        const k = if (kind != null and kind.? == .string) kind.?.string else "";
        if (std.mem.eql(u8, k, "input_text") or std.mem.eql(u8, k, "output_text")) {
            const t = field(part.object, "text") orelse std.json.Value{ .string = "" };
            if (t != .string) return p.fail(what ++ " #{d}: part {d}'s text must be a string", .{ i, j });
            try out.appendSlice(p.a, t.string);
        } else if (std.mem.eql(u8, k, "refusal")) {
            const t = field(part.object, "refusal") orelse std.json.Value{ .string = "" };
            if (t != .string) return p.fail(what ++ " #{d}: part {d}'s refusal must be a string", .{ i, j });
            try out.print(p.a, "(refusal) {s}", .{t.string});
        } else if (std.mem.eql(u8, k, "input_json")) {
            const data = field(part.object, "data") orelse return p.fail(what ++ " #{d}: part {d} needs 'data'", .{ i, j });
            if (data != .object and data != .array) return p.fail(what ++ " #{d}: part {d}'s data must be an object or an array", .{ i, j });
            djson.pyJson(p.a, &out, data, false) catch |e| return jsonFail(p, e);
        } else if (std.mem.eql(u8, k, "input_image")) {
            if (!images_ok) return p.fail(what ++ " #{d}: part {d} is an image; send images in 'input' or 'images'", .{ i, j });
            const url = field(part.object, "image_url") orelse std.json.Value{ .string = "" };
            if (url != .string or url.string.len == 0) return p.fail(what ++ " #{d}: part {d}'s image_url must be a data URL", .{ i, j });
            try p.addImage(url.string, what ++ " #{d}: part {d}'s image_url", .{ i, j });
            try out.print(p.a, "[image {d}]", .{p.images.items.len});
        } else return p.fail(what ++ " #{d}: part {d} must be input_text, output_text, refusal, input_json or input_image", .{ i, j });
    }
    return out.items;
}

fn jsonFail(p: *Parser, e: anyerror) Error {
    if (e == error.OutOfMemory) return error.OutOfMemory;
    return p.fail("{s}", .{djson.errorMessage(e) orelse "a value in the request cannot be serialized"});
}

/// OpenAI's input items as a plain-text transcript, one line per item: messages as `role: text` (system read as
/// developer), tool calls and their outputs by `call_id`.
fn transcript(p: *Parser, items: []const std.json.Value) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var calls: std.StringHashMapUnmanaged(void) = .empty;
    for (items, 0..) |item, i| {
        if (item != .object) return p.fail("input[{d}] must be an object", .{i});
        const o = item.object;
        if (i > 0) try out.append(p.a, '\n');
        const tv = field(o, "type") orelse std.json.Value{ .string = "message" };
        if (tv != .string) return p.fail("input[{d}].type must be a string", .{i});
        const kind = tv.string;
        if (std.mem.eql(u8, kind, "message")) {
            const rv = field(o, "role") orelse .null;
            const role = if (rv == .string) rv.string else "";
            const roles = [_][]const u8{ "user", "developer", "system", "assistant" };
            for (roles) |r| {
                if (std.mem.eql(u8, r, role)) break;
            } else return p.fail("input[{d}].role must be user, developer, system or assistant", .{i});
            const text = switch (field(o, "content") orelse .null) {
                .string => |s| s,
                .array => |arr| try contentText(p, arr.items, "input[].content", i, true),
                else => return p.fail("input[{d}].content must be a string or an array of content parts", .{i}),
            };
            try out.print(p.a, "{s}: {s}", .{ if (std.mem.eql(u8, role, "system")) "developer" else role, text });
        } else if (std.mem.eql(u8, kind, "function_call") or std.mem.eql(u8, kind, "custom_tool_call")) {
            const id = try nonEmpty(p, o, "call_id", i);
            const name = try nonEmpty(p, o, "name", i);
            try calls.put(p.a, id, {});
            const ns = if (field(o, "namespace")) |n| (if (n == .string and n.string.len > 0) n.string else null) else null;
            const full = if (ns) |n| try std.fmt.allocPrint(p.a, "{s}.{s}", .{ n, name }) else name;
            if (kind[0] == 'f') {
                try out.print(p.a, "function call {s}: {s}({s})", .{ id, full, try optString(p, o, "arguments", i) });
            } else try out.print(p.a, "custom tool call {s}: {s}: {s}", .{ id, full, try optString(p, o, "input", i) });
        } else if (std.mem.eql(u8, kind, "function_call_output") or std.mem.eql(u8, kind, "custom_tool_call_output")) {
            const id = try nonEmpty(p, o, "call_id", i);
            if (!calls.contains(id)) return p.fail("input[{d}].call_id names no earlier call", .{i});
            const text = switch (field(o, "output") orelse std.json.Value{ .string = "" }) {
                .string => |s| s,
                .array => |arr| try contentText(p, arr.items, "input[].output", i, true),
                else => return p.fail("input[{d}].output must be a string or an array of content parts", .{i}),
            };
            try out.print(p.a, "{s} call {s} output: {s}", .{ if (kind[0] == 'f') "function" else "custom tool", id, text });
        } else return p.fail("input[{d}].type is not a supported input item", .{i});
    }
    return out.items;
}

fn nonEmpty(p: *Parser, o: std.json.ObjectMap, key: []const u8, i: usize) Error![]const u8 {
    const v = field(o, key) orelse return p.fail("input[{d}]: '{s}' is required", .{ i, key });
    if (v != .string or v.string.len == 0) return p.fail("input[{d}]: '{s}' must be a non-empty string", .{ i, key });
    return v.string;
}

fn optString(p: *Parser, o: std.json.ObjectMap, key: []const u8, i: usize) Error![]const u8 {
    const v = field(o, key) orelse return "";
    if (v != .string) return p.fail("input[{d}]: '{s}' must be a string", .{ i, key });
    return v.string;
}

/// `v` on one line, as Python's `json.dumps` writes it.
fn jsonText(p: *Parser, v: std.json.Value) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    djson.pyJson(p.a, &out, v, false) catch |e| return jsonFail(p, e);
    return out.items;
}

fn fillSystemOne(p: *Parser, req: *Request, obj: std.json.ObjectMap, qmap: std.json.ObjectMap) Error!void {
    req.schema = .systemone;
    // A JSON null state is an empty one, as `""` is.
    const state = obj.get("state") orelse return p.fail("'state' is required", .{});
    req.state = switch (state) {
        .string => |s| s,
        .null => "",
        else => try jsonText(p, state),
    };
    const n = qmap.count();
    if (n < 1 or n > MAX_QUESTIONS) return p.fail("'questions' must hold 1 to {d} questions, got {d}", .{ MAX_QUESTIONS, n });
    const qs = try p.a.alloc(Question, n);
    for (qmap.keys(), qmap.values(), qs, 0..) |id, v, *q, i| q.* = try systemOneQuestion(p, id, v, i);
    req.questions = qs;
}

fn systemOneQuestion(p: *Parser, id: []const u8, v: std.json.Value, i: usize) Error!Question {
    if (v != .object) return p.fail("question #{d} must be an object", .{i});
    const o = v.object;
    const tv = field(o, "type") orelse return p.fail("question #{d}: \"type\" is required", .{i});
    const t = if (tv == .string) tv.string else "";
    const kind: QType = if (std.mem.eql(u8, t, "noul")) .predicate else if (std.mem.eql(u8, t, "choice")) .choice else if (std.mem.eql(u8, t, "score")) .score else
        return p.fail("question #{d}: \"type\" must be one of: noul, choice, score", .{i});
    const iv = field(o, "instructions") orelse std.json.Value{ .string = "" };
    const instructions = switch (iv) {
        .string => |s| s,
        .object, .array => try jsonText(p, iv),
        else => return p.fail("question #{d}: \"instructions\" must be a string, an object or an array", .{i}),
    };
    const crit = field(o, "criteria");
    switch (kind) {
        .predicate => {
            const c = crit orelse return .{ .qtype = .predicate, .name = id, .instructions = instructions, .options = &YES_NO };
            if (c != .object) return p.fail("question #{d}: noul \"criteria\" must be an object with \"true\" and \"false\" entries", .{i});
            const options = try p.a.alloc([]const u8, 2);
            for (options, [_][]const u8{ "true", "false" }, YES_NO) |*line, key, word| line.* = try criteriaLine(p, word, field(c.object, key));
            return .{ .qtype = .predicate, .name = id, .instructions = instructions, .options = options };
        },
        .choice => {
            const c = crit orelse return p.fail("question #{d}: choice \"criteria\" must be an object of labels or a list of unique labels", .{i});
            const n = switch (c) {
                .array => |arr| arr.items.len,
                .object => |m| m.count(),
                else => 0,
            };
            if (n < 2 or n > MAX_OPTIONS) return p.fail("question #{d}: choice \"criteria\" must hold 2 to {d} labels", .{ i, MAX_OPTIONS });
            const options = try p.a.alloc([]const u8, n);
            const values = try p.a.alloc(Value, n);
            for (options, values, 0..) |*line, *val_out, j| {
                var label: []const u8 = undefined;
                var desc: ?std.json.Value = null;
                switch (c) {
                    .array => |arr| {
                        if (arr.items[j] != .string) return p.fail("question #{d}: choice labels must be strings", .{i});
                        label = arr.items[j].string;
                    },
                    else => {
                        label = c.object.keys()[j];
                        desc = field(c.object, label);
                    },
                }
                for (values[0..j]) |prev| if (std.mem.eql(u8, prev.text, label)) return p.fail("question #{d}: choice labels must be unique", .{i});
                val_out.* = .{ .text = label };
                line.* = try criteriaLine(p, label, desc);
            }
            return .{ .qtype = .choice, .name = id, .instructions = instructions, .options = options, .values = values };
        },
        .score => {
            const c = crit orelse return p.fail("question #{d}: score \"criteria\" must be a list of 2 to {d} levels", .{ i, MAX_SCORE_LEVELS });
            if (c != .array or c.array.items.len < 2 or c.array.items.len > MAX_SCORE_LEVELS)
                return p.fail("question #{d}: score \"criteria\" must be a list of 2 to {d} levels", .{ i, MAX_SCORE_LEVELS });
            const options = try p.a.alloc([]const u8, c.array.items.len);
            const values = try p.a.alloc(Value, c.array.items.len);
            for (c.array.items, options, values) |x, *line, *val_out| {
                const text = switch (x) {
                    .string => |s| s,
                    .object, .array => try jsonText(p, x),
                    else => return p.fail("question #{d}: score levels must be strings, objects or arrays", .{i}),
                };
                line.* = text;
                val_out.* = .{ .text = text };
            }
            return .{ .qtype = .score, .name = id, .instructions = instructions, .options = options, .values = values };
        },
    }
}

/// The prompt's shared part: the header (`Request.header`) and the state.
pub fn renderPrefix(a: std.mem.Allocator, header: []const u8, state: []const u8) ![]u8 {
    return std.mem.concat(a, u8, &.{ header, state });
}

/// One question's part after the state, its options coded (`Labels.code`) in request order or reversed.
pub fn renderSuffix(a: std.mem.Allocator, q: *const Question, reversed: bool, labels: *const Labels) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, QUESTION_OPEN);
    try out.appendSlice(a, q.instructions);
    try out.appendSlice(a, OPTIONS_OPEN);
    const n = q.options.len;
    for (0..n) |k| {
        if (k > 0) try out.append(a, '\n');
        try out.print(a, "{s}. {s}", .{ labels.code(k), q.options[if (reversed) n - 1 - k else k] });
    }
    try out.appendSlice(a, ASSISTANT_OPEN);
    return out.toOwnedSlice(a);
}

const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// The option codes and their vocabulary ids: `bare[k]` is the one token of code k, `spaced[k]` of the code after a
/// space. Codes 0..25 are `A`..`Z`; past them, the two-letter codes `AA`..`ZZ` in order whose bare and spaced forms
/// are each one token, or, when fewer than the 229 needed are, those whose bare form is (`spaced_ok` false where the
/// spaced form is not: `spaced[k]` repeats `bare[k]`, its logit dropped by `maskUnspaced`).
pub const Labels = struct {
    bare: [MAX_OPTIONS]u32 = undefined,
    spaced: [MAX_OPTIONS]u32 = undefined,
    spaced_ok: [MAX_OPTIONS]bool = undefined,
    pairs: [MAX_OPTIONS - MAX_LETTERS][2]u8 = undefined,
    /// The codes resolved: the letters, or, once a request needs more, every two-letter code found.
    count: usize = 0,

    /// Through `tok.encode(a, text) ![]u32`, the two-letter codes only when `options` runs past the letters; a
    /// letter that is not one token is `error.LabelNotOneToken`.
    pub fn resolve(tok: anytype, a: std.mem.Allocator, options: usize) !Labels {
        var l: Labels = .{};
        for (0..MAX_LETTERS) |k| {
            const bare = try oneToken(tok, a, LETTERS[k..][0..1], false) orelse return error.LabelNotOneToken;
            const spaced = try oneToken(tok, a, LETTERS[k..][0..1], true) orelse return error.LabelNotOneToken;
            l.set(k, bare, spaced);
        }
        l.count = MAX_LETTERS;
        if (options <= MAX_LETTERS) return l;
        for ([_]bool{ true, false }) |need_spaced| {
            l.count = MAX_LETTERS;
            for (0..LETTERS.len * LETTERS.len) |p| {
                if (l.count == MAX_OPTIONS) break;
                const pair = [2]u8{ LETTERS[p / LETTERS.len], LETTERS[p % LETTERS.len] };
                const bare = try oneToken(tok, a, &pair, false) orelse continue;
                const spaced = try oneToken(tok, a, &pair, true);
                if (need_spaced and spaced == null) continue;
                l.pairs[l.count - MAX_LETTERS] = pair;
                l.set(l.count, bare, spaced);
                l.count += 1;
            }
            if (l.count == MAX_OPTIONS) break;
        }
        return l;
    }

    fn set(l: *Labels, k: usize, bare: u32, spaced: ?u32) void {
        l.bare[k] = bare;
        l.spaced[k] = spaced orelse bare;
        l.spaced_ok[k] = spaced != null;
    }

    /// The one id `text` (after a space, when `spaced`) encodes to, or null when it takes more.
    fn oneToken(tok: anytype, a: std.mem.Allocator, text: []const u8, spaced: bool) !?u32 {
        var buf: [3]u8 = undefined;
        buf[0] = ' ';
        @memcpy(buf[1..][0..text.len], text);
        const ids = try tok.encode(a, if (spaced) buf[0 .. text.len + 1] else buf[1 .. text.len + 1]);
        defer a.free(ids);
        return if (ids.len == 1) ids[0] else null;
    }

    /// Option k's code as the prompt lists it.
    pub fn code(self: *const Labels, k: usize) []const u8 {
        return if (k < MAX_LETTERS) LETTERS[k..][0..1] else &self.pairs[k - MAX_LETTERS];
    }

    /// The candidate rows a pass reads for options up to `m` codes: `m` bare, then `m` spaced.
    pub fn candidates(self: *const Labels, m: usize, out: []u32) []u32 {
        @memcpy(out[0..m], self.bare[0..m]);
        @memcpy(out[m .. 2 * m], self.spaced[0..m]);
        return out[0 .. 2 * m];
    }

    /// A prompt's candidate logits `row` (`candidates(m)`) with each code that has no spaced token read bare alone.
    pub fn maskUnspaced(self: *const Labels, m: usize, row: []f32) void {
        for (self.spaced_ok[0..m], row[m .. 2 * m]) |ok, *x| {
            if (!ok) x.* = -std.math.inf(f32);
        }
    }
};

pub fn logaddexp(x: f64, y: f64) f64 {
    const hi = @max(x, y);
    if (hi == -std.math.inf(f64)) return hi;
    return hi + std.math.log1p(@exp(-@abs(x - y)));
}

/// A question's option probabilities from its prompts' candidate logits (`rows[0]` in request order, `rows[1]`, when
/// present, reversed), each row `2 * m` wide (`Labels.candidates`): per order a softmax at `temperature` over the
/// options' codes, then the orders averaged option by option.
pub fn questionProbs(rows: []const []const f32, m: usize, n: usize, temperature: f64, out: []f64) void {
    @memset(out[0..n], 0);
    for (rows, 0..) |row, order| {
        var z: [MAX_OPTIONS]f64 = undefined;
        var hi = -std.math.inf(f64);
        for (z[0..n], 0..) |*zk, k| {
            zk.* = logaddexp(row[k], row[m + k]) / temperature;
            hi = @max(hi, zk.*);
        }
        var sum: f64 = 0;
        for (z[0..n]) |*zk| {
            zk.* = @exp(zk.* - hi);
            sum += zk.*;
        }
        for (z[0..n], 0..) |zk, k| out[if (order == 1) n - 1 - k else k] += zk / sum;
    }
    for (out[0..n]) |*x| x.* /= @floatFromInt(rows.len);
}

/// How many leading tokens all of `prompts` share, short of the shortest one's last token (each keeps one to score).
pub fn commonPrefix(prompts: []const []const u32) usize {
    if (prompts.len == 0) return 0;
    var n = prompts[0].len;
    for (prompts) |pr| n = @min(n, pr.len);
    n -|= 1;
    for (prompts[1..]) |pr| n = @min(n, std.mem.indexOfDiff(u32, prompts[0][0..n], pr[0..n]) orelse n);
    return n;
}

pub const Usage = struct { input_tokens: u64, cached_tokens: u64 };

fn argmax(p: []const f64) usize {
    var best: usize = 0;
    for (p, 0..) |x, i| if (x > p[best]) {
        best = i;
    };
    return best;
}

fn expected(p: []const f64) f64 {
    var s: f64 = 0;
    for (p, 0..) |x, i| s += @as(f64, @floatFromInt(i)) * x;
    return s;
}

/// The response body for `req` given each question's option probabilities, unrounded (Python's shortest float): four
/// decimals over 255 options could put the sum 0.01 off 1, where a client's check refuses it. `id` names an OpenAI
/// decision.
pub fn formatResponse(a: std.mem.Allocator, req: *const Request, probs: []const []const f64, model: []const u8, id: []const u8, usage: Usage) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    switch (req.schema) {
        .predict => {
            const q = &req.questions[0];
            const pr = probs[0];
            const best = argmax(pr);
            try out.appendSlice(a, "{\"prediction\":");
            try djson.wireString(a, &out, q.options[best]);
            try out.print(a, ",\"prediction_index\":{d},\"confidence\":", .{best});
            try djson.pyFloat(a, &out, pr[best]);
            try out.appendSlice(a, ",\"probabilities\":[");
            for (pr, 0..) |x, i| {
                if (i > 0) try out.append(a, ',');
                try djson.pyFloat(a, &out, x);
            }
            try out.appendSlice(a, "]}");
        },
        .openai => {
            try out.print(a, "{{\"id\":\"{s}\",\"object\":\"decision\",\"model\":", .{id});
            try djson.wireString(a, &out, model);
            try out.appendSlice(a, ",\"answers\":[");
            for (req.questions, probs, 0..) |*q, pr, i| {
                if (i > 0) try out.append(a, ',');
                try out.print(a, "{{\"type\":\"{s}\",\"name\":", .{@tagName(q.qtype)});
                if (q.name) |n| try djson.wireString(a, &out, n) else try out.appendSlice(a, "null");
                switch (q.qtype) {
                    .predicate => {
                        try out.appendSlice(a, ",\"probability\":");
                        try prob(a, &out, pr[0]);
                    },
                    .choice, .score => {
                        const best = argmax(pr);
                        if (q.qtype == .choice) {
                            try out.appendSlice(a, ",\"choice\":");
                            try value(a, &out, q.values[best]);
                        } else {
                            try out.appendSlice(a, ",\"score\":");
                            try prob(a, &out, expected(pr));
                        }
                        try out.appendSlice(a, ",\"probabilities\":[");
                        for (q.values, pr, 0..) |v, x, k| {
                            if (k > 0) try out.append(a, ',');
                            if (q.qtype == .choice) {
                                try out.appendSlice(a, "{\"value\":");
                                try value(a, &out, v);
                            } else {
                                try out.print(a, "{{\"value\":{d},\"label\":", .{k});
                                try value(a, &out, v);
                            }
                            try out.appendSlice(a, ",\"probability\":");
                            try prob(a, &out, x);
                            try out.append(a, '}');
                        }
                        try out.appendSlice(a, "],\"confidence\":");
                        try prob(a, &out, pr[best]);
                    },
                }
                try out.append(a, '}');
            }
            try out.print(a, "],\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":0}}}}", .{ usage.input_tokens, usage.cached_tokens });
        },
        .systemone => {
            try out.appendSlice(a, "{\"model\":");
            try djson.wireString(a, &out, model);
            try out.appendSlice(a, ",\"answers\":{");
            for (req.questions, probs, 0..) |*q, pr, i| {
                if (i > 0) try out.append(a, ',');
                try djson.wireString(a, &out, q.name.?);
                switch (q.qtype) {
                    .predicate => {
                        try out.appendSlice(a, ":{\"type\":\"noul\",\"noul\":");
                        try prob(a, &out, pr[0]);
                    },
                    .choice => {
                        const best = argmax(pr);
                        try out.appendSlice(a, ":{\"type\":\"choice\",\"choice\":");
                        try value(a, &out, q.values[best]);
                        try out.appendSlice(a, ",\"confidence\":");
                        try prob(a, &out, pr[best]);
                        try out.appendSlice(a, ",\"probabilities\":{");
                        for (q.values, pr, 0..) |v, x, k| {
                            if (k > 0) try out.append(a, ',');
                            try value(a, &out, v);
                            try out.append(a, ':');
                            try prob(a, &out, x);
                        }
                        try out.append(a, '}');
                    },
                    .score => {
                        try out.appendSlice(a, ":{\"type\":\"score\",\"score\":");
                        try prob(a, &out, expected(pr));
                        try out.appendSlice(a, ",\"confidence\":");
                        try prob(a, &out, pr[argmax(pr)]);
                        try out.appendSlice(a, ",\"probabilities\":{");
                        for (pr, 0..) |x, k| {
                            if (k > 0) try out.append(a, ',');
                            try out.print(a, "\"{d}\":", .{k});
                            try prob(a, &out, x);
                        }
                        try out.appendSlice(a, "},\"legend\":{");
                        for (q.values, 0..) |v, k| {
                            if (k > 0) try out.append(a, ',');
                            try out.print(a, "\"{d}\":", .{k});
                            try value(a, &out, v);
                        }
                        try out.append(a, '}');
                    },
                }
                try out.append(a, '}');
            }
            try out.print(a, "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}", .{usage.input_tokens});
        },
    }
    return out.toOwnedSlice(a);
}

fn prob(a: std.mem.Allocator, out: *std.ArrayList(u8), x: f64) !void {
    return djson.pyFloat(a, out, x);
}

fn value(a: std.mem.Allocator, out: *std.ArrayList(u8), v: Value) !void {
    switch (v) {
        .text => |s| try djson.wireString(a, out, s),
        .boolean => |b| try out.appendSlice(a, if (b) "true" else "false"),
    }
}

// ── tests ──

const testing = std.testing;

fn expectRefused(route: Route, body: []const u8, status: u16, msg: []const u8) !void {
    var r = try parse(testing.allocator, body, route);
    switch (r) {
        .ok => |*req| {
            req.deinit();
            return error.TestExpectedRefusal;
        },
        .bad => |b| {
            try testing.expectEqual(status, b.status);
            try testing.expectEqualStrings(msg, b.message());
        },
    }
}

test "decisions /predict: options are 2 to 255 unique strings, every refusal a 422 naming the field" {
    const r = try parse(testing.allocator, "{\"state\":\"Task: t\",\"question\":\"Relevant?\",\"options\":[\"yes\",\"no\"],\"model\":\"m\"}", .predict);
    var req = r.ok;
    defer req.deinit();
    try testing.expectEqual(Schema.predict, req.schema);
    try testing.expectEqualStrings("Task: t", req.state);
    try testing.expectEqual(@as(usize, 2), req.questions[0].options.len);
    try testing.expectEqual(@as(usize, 1), req.weight());

    try expectRefused(.predict, "{\"state\":\"s\",\"question\":\"q\",\"options\":[\"a\"]}", 422, "'options' must have 2 to 255 entries, got 1");
    try expectRefused(.predict, "{\"state\":\"s\",\"question\":\"q\",\"options\":[\"a\",\"b\",\"a\"]}", 422, "options[2] repeats options[0]");
    try expectRefused(.predict, "{\"question\":\"q\",\"options\":[\"a\",\"b\"]}", 422, "'state' is required");
    try expectRefused(.predict, "{\"state\":\"s\",\"question\":\"q\",\"options\":[\"a\",\"b\"],\"temperature\":0}", 422, "'temperature' must be a number above 0");
    try expectRefused(.predict, "{nope", 422, "the request body is not valid JSON");
    // 255 options are taken; one more is refused.
    for ([_]usize{ 255, 256 }) |n| {
        var many: std.ArrayList(u8) = .empty;
        defer many.deinit(testing.allocator);
        try many.appendSlice(testing.allocator, "{\"state\":\"s\",\"question\":\"q\",\"options\":[");
        for (0..n) |i| try many.print(testing.allocator, "{s}\"o{d}\"", .{ if (i > 0) "," else "", i });
        try many.appendSlice(testing.allocator, "]}");
        if (n == 256) {
            try expectRefused(.predict, many.items, 422, "'options' must have 2 to 255 entries, got 256");
        } else {
            var ok = (try parse(testing.allocator, many.items, .predict)).ok;
            defer ok.deinit();
            try testing.expectEqual(@as(usize, 255), ok.maxOptions());
        }
    }
}

test "decisions OpenAI: predicate, choice (boolean values kept) and score questions; refusals are 400s" {
    const body =
        \\{"model":"m","input":"Ticket: refund twice","prompt_cache_key":"k","safety_identifier":"u",
        \\ "questions":[{"type":"predicate","name":"dup","instructions":"Duplicate charge?"},
        \\  {"type":"choice","name":"ok","instructions":"Valid?","choices":[{"value":true,"description":"valid"},{"value":false}]},
        \\  {"type":"score","instructions":"How bad?","levels":[{"label":"low"},{"label":"high","description":"blocked"}]}],
        \\ "permutation_average":true,"temperature":2}
    ;
    const r = try parse(testing.allocator, body, .decisions);
    var req = r.ok;
    defer req.deinit();
    try testing.expectEqual(Schema.openai, req.schema);
    try testing.expectEqual(@as(f64, 2), req.temperature);
    try testing.expectEqual(@as(usize, 6), req.weight());
    try testing.expectEqualStrings("yes", req.questions[0].options[0]);
    try testing.expectEqual(Value{ .boolean = true }, req.questions[1].values[0]);
    try testing.expectEqualStrings("true: valid", req.questions[1].options[0]);
    try testing.expectEqualStrings("false", req.questions[1].options[1]);
    try testing.expectEqualStrings("high: blocked", req.questions[2].options[1]);
    try testing.expect(req.questions[2].name == null);

    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":[]}", 400, "'questions' must have 1 to 1024 entries, got 0");
    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":[{\"type\":\"choice\",\"choices\":[{\"value\":true},{\"value\":\"true\"}]}]}", 400, "questions[0].choices[1].value repeats choices[0] as text");
    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":[{\"type\":\"score\",\"levels\":[{\"label\":\"a\"}]}]}", 400, "questions[0].levels must have 2 to 10 entries");
    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":[{\"type\":\"rank\"}]}", 400, "questions[0].type must be predicate, choice or score");
    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":7}", 400, "'questions' must be an array (OpenAI) or an object of questions by id (SystemOne)");
}

test "decisions OpenAI: an input array is a transcript of messages, JSON parts and tool calls" {
    const body =
        \\{"input":[{"role":"system","content":"Be strict."},
        \\ {"type":"message","role":"user","content":[{"type":"input_text","text":"Order:"},{"type":"input_json","data":{"charges":[49,49]}}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","namespace":"orders","arguments":"{\"id\":7}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"paid"}],
        \\ "questions":[{"type":"predicate"}]}
    ;
    const r = try parse(testing.allocator, body, .decisions);
    var req = r.ok;
    defer req.deinit();
    try testing.expectEqualStrings(
        "developer: Be strict.\nuser: Order:\n{\"charges\": [49, 49]}\nfunction call c1: orders.lookup({\"id\":7})\nfunction call c1 output: paid",
        req.state,
    );
    try expectRefused(.decisions, "{\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"x\"}],\"questions\":[{\"type\":\"predicate\"}]}", 400, "input[0].call_id names no earlier call");
}

test "decisions OpenAI: input_image parts join the request's images after the top-level ones, each marked where it was" {
    // The prefix lays the images out in `req.images` order, so a marker must count the top-level images first.
    const body =
        \\{"images":["AAAA"],
        \\ "input":[{"role":"user","content":[{"type":"input_text","text":"Board:"},{"type":"input_image","image_url":"data:image/png;base64,QQ=="}]},
        \\  {"type":"function_call","call_id":"c1","name":"shot"},
        \\  {"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"data:image/jpeg;base64,Qg=="}]}],
        \\ "questions":[{"type":"predicate"}]}
    ;
    const r = try parse(testing.allocator, body, .decisions);
    var req = r.ok;
    defer req.deinit();
    try testing.expectEqual(@as(usize, 3), req.images.len);
    try testing.expectEqualStrings("AAAA", req.images[0]);
    try testing.expectEqualStrings("data:image/png;base64,QQ==", req.images[1]);
    try testing.expectEqualStrings("data:image/jpeg;base64,Qg==", req.images[2]);
    try testing.expectEqualStrings("user: Board:\n[image 2]\nfunction call c1: shot()\nfunction call c1 output: [image 3]", req.state);

    const remote = "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"https://x/y.png\"}]}],\"questions\":[{\"type\":\"predicate\"}]}";
    try expectRefused(.decisions, remote, 400, "input[].content #0: part 0's image_url is a remote URL, which is not fetched: send base64 or a data:image/...;base64, URL");
    try expectRefused(.decisions, "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\"}]}],\"questions\":[{\"type\":\"predicate\"}]}", 400, "input[].content #0: part 0's image_url must be a data URL");
    try expectRefused(.decisions, "{\"input\":\"s\",\"questions\":[{\"type\":\"predicate\",\"instructions\":[{\"type\":\"input_image\",\"image_url\":\"data:,\"}]}]}", 400, "questions[].instructions #0: part 0 is an image; send images in 'input' or 'images'");

    // 16 top-level images fill the request; one more inline is refused.
    var many: std.ArrayList(u8) = .empty;
    defer many.deinit(testing.allocator);
    try many.appendSlice(testing.allocator, "{\"images\":[");
    for (0..MAX_IMAGES) |i| try many.appendSlice(testing.allocator, if (i > 0) ",\"AAAA\"" else "\"AAAA\"");
    try many.appendSlice(testing.allocator, "],\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,QQ==\"}]}],\"questions\":[{\"type\":\"predicate\"}]}");
    try expectRefused(.decisions, many.items, 400, "a request takes at most 16 images");
}

test "decisions images: every schema takes top-level base64 or data URLs; remote URLs and other values are refused" {
    const bodies = [_]struct { route: Route, schema: Schema, body: []const u8, status: u16 }{
        .{ .route = .predict, .schema = .predict, .body = "{\"state\":\"s\",\"question\":\"q\",\"options\":[\"a\",\"b\"],\"images\":[\"AAAA\",\"data:image/png;base64,QQ==\"]", .status = 422 },
        .{ .route = .decisions, .schema = .openai, .body = "{\"input\":\"s\",\"questions\":[{\"type\":\"predicate\"}],\"images\":[\"AAAA\",\"data:image/png;base64,QQ==\"]", .status = 400 },
        .{ .route = .decisions, .schema = .systemone, .body = "{\"state\":\"s\",\"questions\":{\"a\":{\"type\":\"noul\"}},\"images\":[\"AAAA\",\"data:image/png;base64,QQ==\"]", .status = 400 },
    };
    var buf: [256]u8 = undefined;
    for (bodies) |c| {
        const ok = try std.fmt.bufPrint(&buf, "{s}}}", .{c.body});
        const r = try parse(testing.allocator, ok, c.route);
        var req = r.ok;
        defer req.deinit();
        try testing.expectEqual(c.schema, req.schema);
        try testing.expectEqual(@as(usize, 2), req.images.len);
        try testing.expectEqualStrings("data:image/png;base64,QQ==", req.images[1]);
        // The state is the client's text: a top-level image adds no marker.
        try testing.expectEqualStrings("s", req.state);

        const head = c.body[0 .. std.mem.indexOf(u8, c.body, "\"images\"").? - 1];
        for ([_]struct { images: []const u8, msg: []const u8 }{
            .{ .images = "[\"http://x/a.png\"]", .msg = "images[0] is a remote URL, which is not fetched: send base64 or a data:image/...;base64, URL" },
            .{ .images = "[\"AAAA\",\"https://x/a.png\"]", .msg = "images[1] is a remote URL, which is not fetched: send base64 or a data:image/...;base64, URL" },
            .{ .images = "[\"\"]", .msg = "images[0] must be a non-empty base64 string or data URL" },
            .{ .images = "\"AAAA\"", .msg = "'images' must be an array of base64 strings or data URLs" },
        }) |bad| {
            const body = try std.fmt.bufPrint(&buf, "{s},\"images\":{s}}}", .{ head, bad.images });
            try expectRefused(c.route, body, c.status, bad.msg);
        }
    }
}

test "decisions SystemOne: a JSON state is serialized as Python does; noul, choice (list or object) and score" {
    const body =
        \\{"state":{"order":"arrived broken","n":2},
        \\ "questions":{"stuck":{"type":"noul","instructions":"Stuck?","criteria":{"true":"keeps failing"}},
        \\  "hint":{"type":"choice","instructions":"Which?","criteria":{"grapple":"hook","none":null}},
        \\  "team":{"type":"choice","instructions":"Team?","criteria":["billing","sales"]},
        \\  "mood":{"type":"score","instructions":"How?","criteria":["calm","angry","rage"]}}}
    ;
    const r = try parse(testing.allocator, body, .decisions);
    var req = r.ok;
    defer req.deinit();
    try testing.expectEqual(Schema.systemone, req.schema);
    try testing.expectEqualStrings("{\"order\": \"arrived broken\", \"n\": 2}", req.state);
    try testing.expectEqualStrings("stuck", req.questions[0].name.?);
    try testing.expectEqualStrings("yes: keeps failing", req.questions[0].options[0]);
    try testing.expectEqualStrings("no", req.questions[0].options[1]);
    try testing.expectEqualStrings("grapple: hook", req.questions[1].options[0]);
    try testing.expectEqualStrings("none", req.questions[1].values[1].text);
    try testing.expectEqualStrings("sales", req.questions[2].options[1]);
    try testing.expectEqual(QType.score, req.questions[3].qtype);
    try expectRefused(.decisions, "{\"state\":\"s\",\"questions\":{\"a\":{\"type\":\"number\"}}}", 400, "question #0: \"type\" must be one of: noul, choice, score");
    try expectRefused(.decisions, "{\"state\":\"s\",\"questions\":{\"a\":{\"type\":\"choice\",\"criteria\":[\"x\",\"x\"]}}}", 400, "question #0: choice labels must be unique");
}

test "decisions SystemOne: an empty or null state, and instructions as an object or array serialized as Python does" {
    const a = testing.allocator;
    const body =
        \\{"state":"","questions":{"q":{"type":"choice","instructions":{"ask":"Which?","lang":"en"},"criteria":["a","b"]},
        \\ "r":{"type":"noul","instructions":["one",2]}}}
    ;
    var req = (try parse(a, body, .decisions)).ok;
    defer req.deinit();
    try testing.expectEqualStrings("", req.state);
    try testing.expectEqualStrings("{\"ask\": \"Which?\", \"lang\": \"en\"}", req.questions[0].instructions);
    try testing.expectEqualStrings("[\"one\", 2]", req.questions[1].instructions);
    const pre = try renderPrefix(a, req.header(), req.state);
    defer a.free(pre);
    try testing.expectEqualStrings(HEADER, pre);

    var nul = (try parse(a, "{\"state\":null,\"questions\":{\"q\":{\"type\":\"noul\"}}}", .decisions)).ok;
    defer nul.deinit();
    try testing.expectEqualStrings("", nul.state);
    try expectRefused(.decisions, "{\"questions\":{\"q\":{\"type\":\"noul\"}}}", 400, "'state' is required");
    try expectRefused(.decisions, "{\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":7}}}", 400, "question #0: \"instructions\" must be a string, an object or an array");
}

test "decisions SystemOne: 151 and 255 options ask for the option code and answer probabilities that sum to 1" {
    const a = testing.allocator;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"state\":\"I lost my card\",\"questions\":{");
    for ([_][]const u8{ "intent", "wide" }, [_]usize{ 151, 255 }, 0..) |id, n, i| {
        try body.print(a, "{s}\"{s}\":{{\"type\":\"choice\",\"instructions\":\"Which?\",\"criteria\":{{", .{ if (i > 0) "," else "", id });
        for (0..n) |k| try body.print(a, "{s}\"o{d}\":\"option {d}\"", .{ if (k > 0) "," else "", k, k });
        try body.appendSlice(a, "}}");
    }
    try body.appendSlice(a, "}}");
    var req = (try parse(a, body.items, .decisions)).ok;
    defer req.deinit();
    try testing.expectEqual(@as(usize, 151), req.questions[0].options.len);
    try testing.expectEqualStrings("o150: option 150", req.questions[0].options[150]);
    try testing.expectEqual(@as(usize, MAX_OPTIONS), req.maxOptions());
    try testing.expectEqualStrings(HEADER_CODES, req.header());

    // Every loser sits under 0.00005: rounded to four decimals, the 255-option sum would miss 1 by 0.0115.
    const m = MAX_OPTIONS;
    var row: [2 * m]f32 = @splat(-10);
    row[0] = 0;
    row[m] = 0;
    var flat: [151 + 255]f64 = undefined;
    questionProbs(&.{&row}, m, 151, 1.0, flat[0..151]);
    questionProbs(&.{&row}, m, 255, 1.0, flat[151..]);
    const out = try formatResponse(a, &req, &.{ flat[0..151], flat[151..] }, "m", "", .{ .input_tokens = 1, .cached_tokens = 0 });
    defer a.free(out);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
    defer parsed.deinit();
    const answers = parsed.value.object.get("answers").?.object;
    for ([_][]const u8{ "intent", "wide" }, [_]usize{ 151, 255 }) |id, n| {
        const ans = answers.get(id).?.object;
        try testing.expectEqualStrings("o0", ans.get("choice").?.string);
        const probs = ans.get("probabilities").?.object;
        try testing.expectEqual(n, probs.count());
        var sum: f64 = 0;
        for (probs.values()) |v| sum += v.float;
        try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-5);
        try testing.expect(probs.get("o1").?.float > 0);
    }
}

/// Spells a letter code as one token (its bytes as the id, `+ 100000` after a space), a two-letter code as one only
/// where `pair_bare` / `pair_spaced` say so, else as two.
const FakeTok = struct {
    pair_bare: *const fn ([2]u8) bool = &always,
    pair_spaced: *const fn ([2]u8) bool = &always,
    split_letters: bool = false,

    fn always(_: [2]u8) bool {
        return true;
    }

    fn encode(self: FakeTok, a: std.mem.Allocator, text: []const u8) ![]u32 {
        const spaced = text[0] == ' ';
        const c = text[@intFromBool(spaced)..];
        const one = if (c.len == 1) !self.split_letters else if (spaced) self.pair_spaced(c[0..2].*) else self.pair_bare(c[0..2].*);
        if (!one) return a.dupe(u32, &.{ 1, 2 });
        const id: u32 = if (c.len == 1) c[0] else @as(u32, c[0]) * 256 + c[1];
        return a.dupe(u32, &.{id + if (spaced) @as(u32, 100_000) else 0});
    }
};

test "decisions prompt: the header, the state, then the question with lettered options and an empty think block" {
    const a = testing.allocator;
    const pre = try renderPrefix(a, HEADER, "S");
    defer a.free(pre);
    try testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are a decision function. " ++
            "Read the state, then answer the question by choosing exactly one option. Reply with only the option letter." ++
            "<|im_end|>\n<|im_start|>user\n[State]\nS",
        pre,
    );
    const labels = try Labels.resolve(FakeTok{}, a, 3);
    const q: Question = .{ .qtype = .choice, .instructions = "Q?", .options = &.{ "one", "two", "three" } };
    const fwd = try renderSuffix(a, &q, false, &labels);
    defer a.free(fwd);
    try testing.expectEqualStrings("\n\n[Question]\nQ?\n\n[Options]\nA. one\nB. two\nC. three<|im_end|>\n<|im_start|>assistant\n<think></think>", fwd);
    const rev = try renderSuffix(a, &q, true, &labels);
    defer a.free(rev);
    try testing.expectEqualStrings("\n\n[Question]\nQ?\n\n[Options]\nA. three\nB. two\nC. one<|im_end|>\n<|im_start|>assistant\n<think></think>", rev);
}

test "decisions labels: each letter is one token bare and space-prefixed; the candidates list bare then spaced" {
    const a = testing.allocator;
    const l = try Labels.resolve(FakeTok{}, a, 26);
    // Up to 26 options only the letters are resolved: a small request pays for no pair scan.
    try testing.expectEqual(@as(usize, MAX_LETTERS), l.count);
    try testing.expectEqual(@as(u32, 'A'), l.bare[0]);
    try testing.expectEqual(@as(u32, 100_000 + 'Z'), l.spaced[25]);
    var buf: [2 * MAX_OPTIONS]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{ 'A', 'B', 100_000 + 'A', 100_000 + 'B' }, l.candidates(2, &buf));
    try testing.expectError(error.LabelNotOneToken, Labels.resolve(FakeTok{ .split_letters = true }, a, 2));
}

test "decisions labels: 255 codes, A..Z then the two-letter codes spelled in one token bare and spaced" {
    const a = testing.allocator;
    const all = try Labels.resolve(FakeTok{}, a, 255);
    try testing.expectEqual(@as(usize, MAX_OPTIONS), all.count);
    try testing.expectEqualStrings("Z", all.code(25));
    try testing.expectEqualStrings("AA", all.code(26));
    try testing.expectEqualStrings("AZ", all.code(51));
    try testing.expectEqualStrings("BA", all.code(52));
    // Code 254 is pair 228 in AA..ZZ order: I (8), U (20).
    try testing.expectEqualStrings("IU", all.code(254));
    try testing.expectEqual(@as(u32, 'A' * 256 + 'A'), all.bare[26]);
    try testing.expectEqual(@as(u32, 100_000 + 'I' * 256 + 'U'), all.spaced[254]);
    var buf: [2 * MAX_OPTIONS]u32 = undefined;
    const cand = all.candidates(MAX_OPTIONS, &buf);
    try testing.expectEqual(@as(u32, 'I' * 256 + 'U'), cand[254]);
    try testing.expectEqual(@as(u32, 100_000 + 'A'), cand[MAX_OPTIONS]);

    // A pair with no one-token spaced form is skipped while 229 pairs have both: `AQ` gives way to `AR`.
    const no_q = struct {
        fn f(p: [2]u8) bool {
            return p[1] != 'Q';
        }
    };
    const qwen_like = try Labels.resolve(FakeTok{ .pair_spaced = &no_q.f }, a, 27);
    try testing.expectEqual(@as(usize, MAX_OPTIONS), qwen_like.count);
    try testing.expectEqualStrings("AP", qwen_like.code(26 + 15));
    try testing.expectEqualStrings("AR", qwen_like.code(26 + 16));
    for (qwen_like.spaced_ok[0..MAX_OPTIONS]) |ok| try testing.expect(ok);

    // The options' list carries the codes: Z, then AA.
    var opts: [MAX_OPTIONS][]const u8 = undefined;
    for (&opts, 0..) |*o, k| o.* = if (k == 26) "twenty-six" else "x";
    const q: Question = .{ .qtype = .choice, .instructions = "Q?", .options = &opts };
    const text = try renderSuffix(a, &q, false, &all);
    defer a.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "\nZ. x\nAA. twenty-six\nAB. x\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\nIU. x<|im_end|>") != null);
}

test "decisions labels: with fewer than 229 dual pairs the codes fall back to bare ones; a spaced miss is not read" {
    const a = testing.allocator;
    // Only pairs starting A..C (78) are one token after a space: too few, so every bare one-token pair is a code.
    const abc = struct {
        fn f(p: [2]u8) bool {
            return p[0] <= 'C';
        }
    };
    const l = try Labels.resolve(FakeTok{ .pair_spaced = &abc.f }, a, 255);
    try testing.expectEqual(@as(usize, MAX_OPTIONS), l.count);
    try testing.expectEqualStrings("AA", l.code(26));
    try testing.expect(l.spaced_ok[26 + 77]); // CZ
    try testing.expect(!l.spaced_ok[26 + 78]); // DA
    try testing.expectEqualStrings("DA", l.code(26 + 78));
    try testing.expectEqual(l.bare[26 + 78], l.spaced[26 + 78]);

    // DA's spaced column is dropped, so its bare logit alone is its score; CZ keeps both.
    var cand: [2 * MAX_OPTIONS]u32 = undefined;
    const m = 26 + 79;
    _ = l.candidates(m, &cand);
    var row: [2 * m]f32 = @splat(0);
    l.maskUnspaced(m, &row);
    try testing.expectEqual(@as(f32, 0), row[m + 26 + 77]);
    try testing.expectEqual(-std.math.inf(f32), row[m + 26 + 78]);
    var probs: [m]f64 = undefined;
    questionProbs(&.{&row}, m, m, 1.0, &probs);
    try testing.expectApproxEqAbs(probs[26 + 77] / 2, probs[26 + 78], 1e-12);

    // Only the 26 pairs starting with A are one token at all: 52 codes, never a made-up one.
    const a_only = struct {
        fn f(p: [2]u8) bool {
            return p[0] == 'A';
        }
    };
    const short = try Labels.resolve(FakeTok{ .pair_bare = &a_only.f, .pair_spaced = &a_only.f }, a, 255);
    try testing.expectEqual(@as(usize, 52), short.count);
    try testing.expectEqualStrings("AZ", short.code(51));
}

test "decisions math: logaddexp joins a letter's two tokens, softmax by temperature, the reversed order maps back" {
    try testing.expectApproxEqAbs(@log(@exp(1.0) + @exp(2.0)), logaddexp(1, 2), 1e-12);
    const ninf = -std.math.inf(f64);
    try testing.expectEqual(ninf, logaddexp(ninf, ninf));
    try testing.expectEqual(@as(f64, 3), logaddexp(3, ninf));

    // m = 3 candidate letters, a 2-option question: bare A,B,C then spaced A,B,C.
    const row = [_]f32{ 0, -std.math.inf(f32), 9, 0, @log(@as(f32, 2)), 9 };
    var out: [2]f64 = undefined;
    questionProbs(&.{&row}, 3, 2, 1.0, &out);
    // A = logaddexp(0, 0) = ln 2, B = ln 2: even, and the third letter is not an option.
    try testing.expectApproxEqAbs(@as(f64, 0.5), out[0], 1e-6);
    const sharp = [_]f32{ 2, 0, 0, -std.math.inf(f32), -std.math.inf(f32), 0 };
    questionProbs(&.{&sharp}, 3, 2, 2.0, &out);
    try testing.expectApproxEqAbs(1.0 / (1.0 + @exp(-1.0)), out[0], 1e-6);

    // Reversed prompt: letter A is option 1. Averaging an order that says option 0 at 0.8 with one that says it
    // at 0.6 gives 0.7.
    const fwd = [_]f32{ @log(@as(f32, 0.8)), @log(@as(f32, 0.2)), -std.math.inf(f32), -std.math.inf(f32) };
    const rev = [_]f32{ @log(@as(f32, 0.4)), @log(@as(f32, 0.6)), -std.math.inf(f32), -std.math.inf(f32) };
    questionProbs(&.{ &fwd, &rev }, 2, 2, 1.0, &out);
    try testing.expectApproxEqAbs(@as(f64, 0.7), out[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.3), out[1], 1e-6);
}

test "decisions commonPrefix: the shared leading tokens, each prompt keeping its last" {
    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 1, 2, 3, 9, 9 };
    try testing.expectEqual(@as(usize, 3), commonPrefix(&.{ &a, &b }));
    try testing.expectEqual(@as(usize, 3), commonPrefix(&.{ &a, &a }));
    try testing.expectEqual(@as(usize, 3), commonPrefix(&.{&a}));
    const c = [_]u32{7};
    try testing.expectEqual(@as(usize, 0), commonPrefix(&.{ &a, &c }));
}

test "decisions response: /predict, OpenAI and SystemOne bodies" {
    const a = testing.allocator;
    {
        var r = try parse(a, "{\"state\":\"s\",\"question\":\"q\",\"options\":[\"yes\",\"no\"]}", .predict);
        defer r.ok.deinit();
        const body = try formatResponse(a, &r.ok, &.{&.{ 0.25, 0.75 }}, "m", "", .{ .input_tokens = 0, .cached_tokens = 0 });
        defer a.free(body);
        try testing.expectEqualStrings("{\"prediction\":\"no\",\"prediction_index\":1,\"confidence\":0.75,\"probabilities\":[0.25,0.75]}", body);
    }
    {
        var r = try parse(a,
            \\{"input":"s","questions":[{"type":"predicate","name":"p"},
            \\ {"type":"choice","name":"c","choices":[{"value":"x"},{"value":false}]},
            \\ {"type":"score","name":"s","levels":[{"label":"lo"},{"label":"hi"}]}]}
        , .decisions);
        defer r.ok.deinit();
        const body = try formatResponse(a, &r.ok, &.{ &.{ 0.9, 0.1 }, &.{ 0.3, 0.7 }, &.{ 0.25, 0.75 } }, "m", "dec_1", .{ .input_tokens = 40, .cached_tokens = 30 });
        defer a.free(body);
        try testing.expectEqualStrings("{\"id\":\"dec_1\",\"object\":\"decision\",\"model\":\"m\",\"answers\":[" ++
            "{\"type\":\"predicate\",\"name\":\"p\",\"probability\":0.9}," ++
            "{\"type\":\"choice\",\"name\":\"c\",\"choice\":false,\"probabilities\":[{\"value\":\"x\",\"probability\":0.3},{\"value\":false,\"probability\":0.7}],\"confidence\":0.7}," ++
            "{\"type\":\"score\",\"name\":\"s\",\"score\":0.75,\"probabilities\":[{\"value\":0,\"label\":\"lo\",\"probability\":0.25},{\"value\":1,\"label\":\"hi\",\"probability\":0.75}],\"confidence\":0.75}]," ++
            "\"usage\":{\"input_tokens\":40,\"input_tokens_details\":{\"cached_tokens\":30},\"output_tokens\":0}}", body);
    }
    {
        var r = try parse(a,
            \\{"state":"s","questions":{"stuck":{"type":"noul"},"team":{"type":"choice","criteria":["billing","sales"]},
            \\ "mood":{"type":"score","criteria":["calm","angry","rage"]}}}
        , .decisions);
        defer r.ok.deinit();
        const body = try formatResponse(a, &r.ok, &.{ &.{ 0.8, 0.2 }, &.{ 0.7, 0.3 }, &.{ 0.0, 0.5, 0.5 } }, "m", "", .{ .input_tokens = 12, .cached_tokens = 0 });
        defer a.free(body);
        try testing.expectEqualStrings("{\"model\":\"m\",\"answers\":{" ++
            "\"stuck\":{\"type\":\"noul\",\"noul\":0.8}," ++
            "\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.7,\"probabilities\":{\"billing\":0.7,\"sales\":0.3}}," ++
            "\"mood\":{\"type\":\"score\",\"score\":1.5,\"confidence\":0.5,\"probabilities\":{\"0\":0.0,\"1\":0.5,\"2\":0.5},\"legend\":{\"0\":\"calm\",\"1\":\"angry\",\"2\":\"rage\"}}}," ++
            "\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}", body);
    }
}

test "decisions SystemOne: structured object and array criteria values serialize as JSON" {
    const a = testing.allocator;
    var r = try parse(a,
        \\{"state":"fen","questions":{
        \\ "move":{"type":"choice","instructions":"pick","criteria":{"c8e8":{"uci":"c8e8","san":"Re8"},"a1a2":["rook","quiet"]}},
        \\ "rank":{"type":"score","instructions":"rate","criteria":[{"tier":1},{"tier":2}]}}}
    , .decisions);
    defer r.ok.deinit();
    try testing.expectEqualStrings("c8e8: {\"uci\": \"c8e8\", \"san\": \"Re8\"}", r.ok.questions[0].options[0]);
    try testing.expectEqualStrings("a1a2: [\"rook\", \"quiet\"]", r.ok.questions[0].options[1]);
    try testing.expectEqualStrings("{\"tier\": 1}", r.ok.questions[1].options[0]);
    try testing.expectEqualStrings("{\"tier\": 2}", r.ok.questions[1].options[1]);
}

