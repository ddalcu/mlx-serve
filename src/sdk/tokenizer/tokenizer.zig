const std = @import("std");

pub const isWhitespaceCp = @import("pretokenize.zig").isWhitespaceCp;
pub const isLetter = @import("pretokenize.zig").isLetter;
pub const isDigit = @import("pretokenize.zig").isDigit;
pub const isCjkExtended = @import("pretokenize.zig").isCjkExtended;
pub const loadTokenizer = @import("load.zig").loadTokenizer;
pub const loadTekken = @import("load.zig").loadTekken;
pub const parseTekkenContent = @import("load.zig").parseTekkenContent;
pub const loadTiktoken = @import("load.zig").loadTiktoken;
pub const loadTokenizerAny = @import("load.zig").loadTokenizerAny;
const isolatedRunsPreTokenize = @import("pretokenize.zig").isolatedRunsPreTokenize;
const buildBytesToUnicode = @import("pretokenize.zig").buildBytesToUnicode;
const MetaspacePrepend = @import("load.zig").MetaspacePrepend;
const byteTokenValue = @import("load.zig").byteTokenValue;
const flushByteRun = @import("load.zig").flushByteRun;
const nfc = @import("nfc.zig");

pub const TokenizerType = enum { sentencepiece_bpe, byte_level_bpe, wordpiece };

/// An added token flagged `special: true` in tokenizer.json.
pub const FlaggedSpecial = struct { id: u32, content: []const u8 };

/// The ids a sampler must never draw: added tokens flagged `special: true`,
/// MINUS the ones that are legitimate output. Legitimacy is DERIVED, never a
/// hardcoded list (which would break thinking/tool-calling on the next arch):
///   - EOS/stop ids (`exempt_ids`) stay reachable, and
///   - any special whose literal text appears in the chat template source
///     stays reachable — thinking tags, tool markers and role markers all
///     ride their model's own template.
/// An empty `template_source` disables suppression entirely (returns no ids):
/// with no template to consult, "what can this model legitimately emit" has
/// no honest answer, and fallback-formatted models keep pre-change behavior.
/// A reserved marker like `<|fim_hole|>` in chat output is always a bug
/// regardless of what produced it (a collapsed distribution can rank one top-5 at a
/// degenerate position); the substring rule errs toward exemption, which can
/// only ever keep a token reachable.
/// Specials a model legitimately EMITS but that no template ever RENDERS.
///
/// `reservedOutputIds` derives legitimacy from presence in the chat template,
/// which is right for every marker that appears on both sides of the
/// conversation (role markers, think tags, tool wrappers) — the model emits
/// what it was shown. An output-only marker breaks that symmetry: it exists
/// purely in generated text, so the template cannot vouch for it and the
/// derivation files it as reserved. Masking one does not merely drop it; the
/// model substitutes whatever it can still draw, and a malformed structure is
/// worse than a missing token.
///
/// Kept to markers that are unambiguous across families, since this is the one
/// place the derivation is overridden by name.
fn isOutputOnlySpecial(content: []const u8) bool {
    // harmony (gpt_oss): declares a tool call's argument content type inside
    // the header the MODEL writes — `to=functions.x <|constrain|>json`. The
    // template renders tool calls only when replaying history, and omits it.
    if (std.mem.eql(u8, content, "<|constrain|>")) return true;
    // Nemotron Transcribe's speaker, non-speech event and speaking-style tags: the model writes them, no prompt does.
    inline for (.{ "<spk:", "<ev:", "<sty:" }) |prefix| {
        if (std.mem.startsWith(u8, content, prefix)) return true;
    }
    // DeepSeek-V4.1's visual-grounding tags (`special: true` in tokenizer.json, omitted by the chat template):
    // assistant replies emit and replay them, while `markControlTokens` still isolates them in untrusted turns.
    inline for (.{
        "<\xef\xbd\x9cref\xef\xbd\x9c>",
        "<\xef\xbd\x9c/ref\xef\xbd\x9c>",
        "<\xef\xbd\x9cbox\xef\xbd\x9c>",
        "<\xef\xbd\x9c/box\xef\xbd\x9c>",
        "<\xef\xbd\x9cpoint\xef\xbd\x9c>",
        "<\xef\xbd\x9c/point\xef\xbd\x9c>",
        "<\xef\xbd\x9cpolygon\xef\xbd\x9c>",
        "<\xef\xbd\x9c/polygon\xef\xbd\x9c>",
    }) |tag| {
        if (std.mem.eql(u8, content, tag)) return true;
    }
    return false;
}

pub fn reservedOutputIds(
    allocator: std.mem.Allocator,
    flagged: []const FlaggedSpecial,
    template_source: []const u8,
    exempt_ids: []const u32,
    /// Media placeholder ids (0 = none): reserved though the template spells them, only the host places one.
    placeholder_ids: []const u32,
) ![]u32 {
    if (template_source.len == 0) return allocator.alloc(u32, 0);
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(allocator);
    for (placeholder_ids) |id| {
        if (id != 0 and std.mem.indexOfScalar(u32, exempt_ids, id) == null) try out.append(allocator, id);
    }
    outer: for (flagged) |sp| {
        for (exempt_ids) |e| {
            if (sp.id == e) continue :outer;
        }
        if (sp.id != 0 and std.mem.indexOfScalar(u32, placeholder_ids, sp.id) != null) continue;
        if (std.mem.indexOf(u8, template_source, sp.content) != null) continue;
        if (isOutputOnlySpecial(sp.content)) continue;
        try out.append(allocator, sp.id);
    }
    return out.toOwnedSlice(allocator);
}

fn isAllWhitespace(bytes: []const u8) bool {
    const view = std.unicode.Utf8View.init(bytes) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (!isWhitespaceCp(cp)) return false;
    }
    return true;
}

/// DeepSeek's control-token form: `<`, U+FF5C, a name, U+FF5C, `>`. DeepSeek ships some flagged `special: false` that
/// its template never writes (the task and latest-reminder tokens); its reference encoder (`encoding/encoding.py` in
/// `deepseek-ai/DeepSeek-V4.1-Flash`) encodes all message text as text, so here the form is control, flagged or not.
fn isFullwidthBarTag(bytes: []const u8) bool {
    const open = "<\u{FF5C}";
    const close = "\u{FF5C}>";
    return bytes.len > open.len + close.len and std.mem.startsWith(u8, bytes, open) and std.mem.endsWith(u8, bytes, close);
}

/// BPE tokenizer supporting both SentencePiece (Gemma) and byte-level (GPT-2/Qwen3) modes.
/// `.llama3` is Muse-Glimmer's CASED Llama-3 variant; the plain Llama-3 regex is `.gpt2`.
/// `.cased` is Flint's: the same word branches, a punctuation tail of newlines only (no `/`).
/// `.tekken` is Mistral Tekken v15: cased words without English contractions, right-to-left 3-digit grouping.
pub const PretokStyle = enum { gpt2, llama3, cased, tekken };

/// Runs that a tokenizer.json Split entry of their own isolates before the main regex runs (DeepSeek-V4,
/// Hunyuan, Spark-X2.5): `digits` = `\p{N}{1,3}`, `cjk` = their CJK class, U+4E00-9FA5 and U+3040-30FF.
pub const IsolatedRuns = struct { digits: bool = false, cjk: bool = false };

pub const Tokenizer = struct {
    /// Token string -> id
    vocab: std.StringHashMap(u32),
    /// Id -> token string
    id_to_token: std.AutoHashMap(u32, []const u8),
    /// (left_str, right_str) -> merge rank (lower = higher priority)
    merge_ranks: std.HashMap(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage),
    /// `merge_ranks` keyed on the halves' ids, with the merged token's id (`buildIdMerges`); null: merges run on strings.
    id_merges: ?std.HashMapUnmanaged(u64, IdMerge, IdPairContext, std.hash_map.default_max_load_percentage) = null,
    allocator: std.mem.Allocator,
    /// Special tokens (string -> id)
    special_tokens: std.StringHashMap(u32),
    /// Tokenizer type determines encode/decode behavior
    tok_type: TokenizerType,
    /// Digits per pre-token for the byte-level path: 1 (`\p{N}`, Qwen/GPT-2)
    /// or 3 (`\p{N}{1,3}`, DeepSeek-V4/Llama-3) — parsed from tokenizer.json.
    digit_group: u8 = 1,
    /// Pre-tokenizer grammar: .gpt2 (Qwen/GPT-2-style) or .llama3
    /// (Muse-Glimmer/Llama-3-style: case-transition word splits, attached
    /// (?i) contractions, {1,3} digit groups, `/` in the punct tail).
    /// Parsed from the tokenizer.json Split regex.
    pretok_style: PretokStyle = .gpt2,
    isolated_runs: IsolatedRuns = .{},
    /// HF `Metaspace` pre-tokenizer (mmBERT / Gemma-2 class tokenizer.json):
    /// a leading ▁ is prepended when the text does not already start with
    /// one (`prepend_scheme`; `first` = only text at offset 0, never after a
    /// special token), and the text is split at every ▁ (kept with the
    /// following piece) before BPE (`split: true`).
    metaspace_prepend: MetaspacePrepend = .never,
    metaspace_split: bool = false,
    /// HF BPE `byte_fallback`: a character with no vocab entry becomes its
    /// UTF-8 bytes as `<0xNN>` tokens (all must exist, else `unk_token`);
    /// consecutive unks fuse when `fuse_unk`. Gemma / mmBERT class.
    byte_fallback: bool = false,
    fuse_unk: bool = false,
    /// HF BPE `ignore_merges`: a word the vocab holds whole is that one token, before any merge.
    ignore_merges: bool = false,
    /// Tiktoken / Tekken rank-based BPE: adjacent symbols merge iff their concatenation is in `vocab`,
    /// ordered by ascending vocab token id (needs no `merge_ranks` table).
    rank_bpe: bool = false,
    /// HF WordPiece `max_input_chars_per_word`: a longer word is one `[UNK]` (the greedy match is cubic in its length).
    wordpiece_max_chars: usize = 100,
    unk_id: ?u32 = null,
    /// tokenizer.json decoder carries `ByteFallback`: runs of `<0xNN>`
    /// tokens decode as the bytes they spell (U+FFFD per byte when the run
    /// is not valid UTF-8).
    byte_fallback_decode: bool = false,
    /// tokenizer.json `normalizer` is (or holds in a `Sequence`) `NFC`: text between specials is
    /// NFC-normalized before encoding (Qwen2 class). Other normalizers are not applied.
    nfc: bool = false,
    /// The special a `TemplateProcessing` post-processor appends after a single sequence
    /// (Qwen3-Embedding's `<|endoftext|>`); `encode` never adds it, a last-token pooler must.
    appended_special: ?u32 = null,
    /// Decode-only marker aliases (K2-Horizon): the `<ifm|…>` think and tool
    /// markers decode as the canonical `<think>` / GLM tag spellings every
    /// downstream parser reads. Encoding keeps the checkpoint's own bytes.
    marker_aliases: ?std.AutoHashMap(u32, []const u8) = null,
    /// K2 think opener id -> its own closer id (three pairs, one per effort).
    marker_closers: ?std.AutoHashMap(u32, u32) = null,
    /// Byte-to-unicode mapping for byte-level BPE (256 entries, index = byte value)
    byte_to_unicode: [256]u21,
    /// Unicode-to-byte reverse mapping
    unicode_to_byte: std.AutoHashMap(u21, u8),

    // Dynamic token IDs (populated from tokenizer.json added_tokens)
    bos_id: ?u32,
    eos_id: ?u32,

    /// Flat string slab holding every vocab, merge-half, and added-token string
    /// copied out of `tokenizer.json` in one allocation so the parsed JSON DOM
    /// is freed before load returns. Null when maps own per-entry dupes (tests).
    string_slab: ?[]u8 = null,

    /// Added tokens flagged `special: true` in tokenizer.json — the
    /// candidate set for reserved-output suppression. NOT the same as
    /// `special_tokens`, which deliberately holds ALL added tokens
    /// (`special: false` entries like `<think>` are atomic-encode units but
    /// perfectly legitimate output). Content slices borrow `string_slab`;
    /// the slice itself is owned and freed in deinit.
    flagged_specials: []const FlaggedSpecial = &.{},

    /// `special_tokens` bucketed for `encode`, built once by the loader. Null
    /// (a tokenizer assembled by hand): `encode` builds it per call.
    special_index: ?SpecialIndex = null,

    /// Special tokens sorted by first byte, longest first within a byte;
    /// `start[b]..start[b + 1]` are the candidates starting with byte `b`.
    pub const SpecialIndex = struct {
        cands: []Cand,
        start: [257]u32,
        /// The same specials (none empty) in byte order: a prefix's specials are one run, narrowed a byte at a time.
        lex: []Cand,

        pub const Cand = struct { bytes: []const u8, id: u32 };

        pub fn init(allocator: std.mem.Allocator, specials: *const std.StringHashMap(u32)) !SpecialIndex {
            const cands = try allocator.alloc(Cand, specials.count());
            errdefer allocator.free(cands);
            var i: usize = 0;
            var sit = specials.iterator();
            while (sit.next()) |entry| : (i += 1) {
                cands[i] = .{ .bytes = entry.key_ptr.*, .id = entry.value_ptr.* };
            }
            std.mem.sort(Cand, cands, {}, struct {
                fn lessThan(_: void, a: Cand, b: Cand) bool {
                    const ab: u8 = if (a.bytes.len > 0) a.bytes[0] else 0;
                    const bb: u8 = if (b.bytes.len > 0) b.bytes[0] else 0;
                    if (ab != bb) return ab < bb;
                    return a.bytes.len > b.bytes.len;
                }
            }.lessThan);
            var start: [257]u32 = @splat(0);
            var ci: usize = 0;
            for (0..256) |b| {
                start[b] = @intCast(ci);
                while (ci < cands.len and cands[ci].bytes.len > 0 and cands[ci].bytes[0] == b) ci += 1;
            }
            start[256] = @intCast(cands.len);
            var n: usize = 0;
            for (cands) |c| n += @intFromBool(c.bytes.len > 0);
            const lex = try allocator.alloc(Cand, n);
            n = 0;
            for (cands) |c| if (c.bytes.len > 0) {
                lex[n] = c;
                n += 1;
            };
            std.mem.sort(Cand, lex, {}, struct {
                fn lessThan(_: void, a: Cand, b: Cand) bool {
                    return std.mem.order(u8, a.bytes, b.bytes) == .lt;
                }
            }.lessThan);
            return .{ .cands = cands, .start = start, .lex = lex };
        }

        pub fn deinit(self: *SpecialIndex, allocator: std.mem.Allocator) void {
            allocator.free(self.cands);
            allocator.free(self.lex);
        }

        /// The longest special `text` (non-empty) starts with, or null. A short bucket is scanned longest first;
        /// a long one (a vocabulary's placeholder block) is narrowed a byte at a time, O(longest x log specials).
        pub fn longestAt(self: *const SpecialIndex, text: []const u8) ?Cand {
            const bucket = self.candidates(text[0]);
            if (bucket.len <= 64) return for (bucket) |c| {
                if (std.mem.startsWith(u8, text, c.bytes)) break c;
            } else null;
            var run = self.lex;
            var best: ?Cand = null;
            for (text, 0..) |c, d| {
                // `run` shares text[0..d]; the special equal to it, if any, sorts first.
                if (run.len > 0 and run[0].bytes.len == d) run = run[1..];
                const lo = std.sort.partitionPoint(Cand, run, .{ d, c }, struct {
                    fn below(ctx: struct { usize, u8 }, x: Cand) bool {
                        return x.bytes[ctx[0]] < ctx[1];
                    }
                }.below);
                run = run[lo..];
                const hi = std.sort.partitionPoint(Cand, run, .{ d, c }, struct {
                    fn atOrBelow(ctx: struct { usize, u8 }, x: Cand) bool {
                        return x.bytes[ctx[0]] <= ctx[1];
                    }
                }.atOrBelow);
                run = run[0..hi];
                if (run.len == 0) break;
                if (run[0].bytes.len == d + 1) best = run[0];
            }
            return best;
        }

        /// The specials starting with byte `b`, longest first.
        pub fn candidates(self: *const SpecialIndex, b: u8) []const Cand {
            return self.cands[self.start[b]..self.start[@as(usize, b) + 1]];
        }
    };

    pub const MergePair = struct {
        left: []const u8,
        right: []const u8,
    };

    pub const IdMerge = struct { rank: u32, id: u32 };

    pub const IdPairContext = struct {
        pub fn hash(_: IdPairContext, k: u64) u64 { // murmur3's 64-bit finalizer
            var x = k ^ (k >> 33);
            x *%= 0xff51afd7ed558ccd;
            x ^= x >> 33;
            x *%= 0xc4ceb9fe1a85ec53;
            return x ^ (x >> 33);
        }
        pub fn eql(_: IdPairContext, a: u64, b: u64) bool {
            return a == b;
        }
    };

    /// `id_merges` from `merge_ranks` and the vocab. Exact only when every merge's halves and result are tokens and
    /// no two merges share a pair of ids: otherwise it stays null and merges run on strings.
    pub fn buildIdMerges(self: *Tokenizer) !void {
        var m: std.HashMapUnmanaged(u64, IdMerge, IdPairContext, std.hash_map.default_max_load_percentage) = .empty;
        errdefer m.deinit(self.allocator);
        try m.ensureTotalCapacity(self.allocator, self.merge_ranks.count());
        var buf: [512]u8 = undefined;
        var it = self.merge_ranks.iterator();
        while (it.next()) |e| {
            const l = self.vocab.get(e.key_ptr.left);
            const r = self.vocab.get(e.key_ptr.right);
            const n = e.key_ptr.left.len + e.key_ptr.right.len;
            if (l == null or r == null or n > buf.len) return m.deinit(self.allocator);
            @memcpy(buf[0..e.key_ptr.left.len], e.key_ptr.left);
            @memcpy(buf[e.key_ptr.left.len..n], e.key_ptr.right);
            const id = self.vocab.get(buf[0..n]) orelse return m.deinit(self.allocator);
            const got = m.getOrPutAssumeCapacity(@as(u64, l.?) << 32 | r.?);
            if (got.found_existing) return m.deinit(self.allocator);
            got.value_ptr.* = .{ .rank = e.value_ptr.*, .id = id };
        }
        self.id_merges = m;
    }

    pub const MergePairContext = struct {
        pub fn hash(_: MergePairContext, key: MergePair) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(key.left);
            h.update("\x00");
            h.update(key.right);
            return h.final();
        }
        pub fn eql(_: MergePairContext, a: MergePair, b: MergePair) bool {
            return std.mem.eql(u8, a.left, b.left) and std.mem.eql(u8, a.right, b.right);
        }
    };

    /// A decode-capable tokenizer with EMPTY maps, for tests in other modules
    /// that need to turn ids into text without a checkpoint on disk. The caller
    /// owns every map and must `deinit` them; nothing here reads tokenizer.json,
    /// so encode is not meaningfully usable — populate `id_to_token` and decode.
    pub fn initEmptyForTests(allocator: std.mem.Allocator, tok_type: TokenizerType) Tokenizer {
        return .{
            .vocab = std.StringHashMap(u32).init(allocator),
            .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
            .merge_ranks = std.HashMap(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage).init(allocator),
            .allocator = allocator,
            .special_tokens = std.StringHashMap(u32).init(allocator),
            .tok_type = tok_type,
            .byte_to_unicode = buildBytesToUnicode(),
            .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
            .bos_id = null,
            .eos_id = null,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        if (self.id_merges) |*m| m.deinit(self.allocator);
        // Map keys/values either point into `string_slab` (freed in one shot)
        // or were duped per entry when no slab is held (test constructors).
        if (self.flagged_specials.len > 0) self.allocator.free(self.flagged_specials);
        if (self.special_index) |*x| x.deinit(self.allocator);
        if (self.marker_aliases) |*m| m.deinit();
        if (self.marker_closers) |*m| m.deinit();
        if (self.string_slab) |slab| {
            self.vocab.deinit();
            self.id_to_token.deinit();
            self.merge_ranks.deinit();
            self.special_tokens.deinit();
            self.unicode_to_byte.deinit();
            self.allocator.free(slab);
            return;
        }
        var vit = self.vocab.iterator();
        while (vit.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.vocab.deinit();
        self.id_to_token.deinit();

        var mit = self.merge_ranks.iterator();
        while (mit.next()) |entry| {
            self.allocator.free(entry.key_ptr.left);
            self.allocator.free(entry.key_ptr.right);
        }
        self.merge_ranks.deinit();

        var sit = self.special_tokens.iterator();
        while (sit.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.special_tokens.deinit();
        self.unicode_to_byte.deinit();
    }

    /// Encode text to token IDs (no BOS/EOS added, except WordPiece adds [CLS]/[SEP]).
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeFrom(allocator, text, true, null);
    }

    /// A place right behind a special token: `ids` ids stand for the first `text` bytes, whatever follows them.
    pub const Border = struct { text: usize = 0, ids: usize = 0 };

    /// The ids of a chat's text and the borders in it, in order.
    pub const Encoded = struct {
        ids: std.ArrayList(u32) = .empty,
        borders: std.ArrayList(Border) = .empty,

        pub fn deinit(self: *Encoded, allocator: std.mem.Allocator) void {
            self.ids.deinit(allocator);
            self.borders.deinit(allocator);
        }
    };

    /// `encode`; `at_start` false for a piece in the middle of a text (SentencePiece adds no start prefix). `borders`
    /// gets the place behind each special token, counted from this piece.
    fn encodeFrom(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, at_start: bool, borders: ?*std.ArrayList(Border)) ![]u32 {
        // Split text around special tokens, encode segments with BPE, insert special token IDs
        var result = std.ArrayList(u32).empty;
        errdefer result.deinit(allocator);

        // WordPiece (BERT): wrap with [CLS] ... [SEP]
        if (self.tok_type == .wordpiece) {
            if (self.bos_id) |cls_id| try result.append(allocator, cls_id);
            const ids = try self.encodeWordPiece(allocator, text);
            defer allocator.free(ids);
            try result.appendSlice(allocator, ids);
            if (self.eos_id) |sep_id| try result.append(allocator, sep_id);
            return result.toOwnedSlice(allocator);
        }

        // Special-token splitter: specials bucketed by first byte (`SpecialIndex`, built once at load), one
        // left-to-right pass; earliest occurrence wins, longest special at the same position.
        var local_index: ?SpecialIndex = null;
        defer if (local_index) |*x| x.deinit(allocator);
        const index = try self.specialIndex(allocator, &local_index);

        var pos: usize = 0;
        var seg_start: usize = 0;
        while (pos < text.len) {
            const matched = index.longestAt(text[pos..]);
            if (matched) |m| {
                if (pos > seg_start) {
                    const ids = try self.encodeSegment(allocator, text[seg_start..pos], at_start and seg_start == 0);
                    defer allocator.free(ids);
                    try result.appendSlice(allocator, ids);
                }
                try result.append(allocator, m.id);
                pos += m.bytes.len;
                seg_start = pos;
                if (borders) |b| try b.append(allocator, .{ .text = pos, .ids = result.items.len });
            } else {
                pos += 1;
            }
        }
        if (seg_start < text.len) {
            const ids = try self.encodeSegment(allocator, text[seg_start..], at_start and seg_start == 0);
            defer allocator.free(ids);
            try result.appendSlice(allocator, ids);
        }

        return result.toOwnedSlice(allocator);
    }

    fn specialIndex(self: *const Tokenizer, allocator: std.mem.Allocator, local: *?SpecialIndex) !*const SpecialIndex {
        if (self.special_index) |*x| return x;
        local.* = try SpecialIndex.init(allocator, &self.special_tokens);
        return &local.*.?;
    }

    /// Plane-15 private-use code points `markControlTokens` wraps around a control token in message content:
    /// transformers' `mark_control_tokens` markers (`apply_chat_template(sanitize_control_tokens=True)`).
    pub const CONTROL_START = "\u{F0000}";
    pub const CONTROL_END = "\u{F0001}";

    /// A control token: flagged `special: true`, or an added token the chat template writes itself, unless it
    /// is all whitespace (Gemma's "\n" runs are ordinary text). Transformers' `_get_control_tokens` default,
    /// plus DeepSeek's fullwidth-bar form (`isFullwidthBarTag`), flagged or not.
    fn isControlToken(self: *const Tokenizer, token: SpecialIndex.Cand, template: []const u8) bool {
        for (self.flagged_specials) |f| {
            if (f.id == token.id) return true;
        }
        if (isFullwidthBarTag(token.bytes)) return true;
        return !isAllWhitespace(token.bytes) and std.mem.indexOf(u8, template, token.bytes) != null;
    }

    /// What `markControlTokens` wraps: the control tokens of `template` (null = none) and the tokens `ids` names (0 = none).
    pub const Marks = struct { template: ?[]const u8 = null, ids: []const u32 = &.{} };

    /// `content` with every token `marks` names wrapped in CONTROL_START/CONTROL_END for `encodeMarked`, and the markers
    /// already in it dropped so content cannot forge a pair; null when that changes nothing.
    pub fn markControlTokens(self: *const Tokenizer, allocator: std.mem.Allocator, content: []const u8, marks: Marks) !?[]u8 {
        if (marks.template == null and std.mem.allEqual(u32, marks.ids, 0)) return null;
        // Strip first: a marker inside a control spelling would hide the spelling from the scan.
        const stripped = try stripControlMarkers(allocator, content);
        errdefer if (stripped) |s| allocator.free(s);
        const text = stripped orelse content;
        var local_index: ?SpecialIndex = null;
        defer if (local_index) |*x| x.deinit(allocator);
        const index = try self.specialIndex(allocator, &local_index);
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        var copied: usize = 0;
        var pos: usize = 0;
        scan: while (pos < text.len) {
            for (index.candidates(text[pos])) |c| {
                if (!std.mem.startsWith(u8, text[pos..], c.bytes)) continue;
                const marked = (c.id != 0 and std.mem.indexOfScalar(u32, marks.ids, c.id) != null) or
                    if (marks.template) |t| self.isControlToken(c, t) else false;
                if (!marked) continue;
                try out.appendSlice(allocator, text[copied..pos]);
                try out.appendSlice(allocator, CONTROL_START);
                try out.appendSlice(allocator, c.bytes);
                try out.appendSlice(allocator, CONTROL_END);
                pos += c.bytes.len;
                copied = pos;
                continue :scan;
            }
            pos += 1;
        }
        if (copied == 0) return stripped;
        try out.appendSlice(allocator, text[copied..]);
        const result = try out.toOwnedSlice(allocator);
        if (stripped) |s| allocator.free(s);
        return result;
    }

    /// `text` without CONTROL_START/CONTROL_END, also those a drop joins from the bytes around it; null when it holds
    /// none. One pass: the two markers cannot overlap, so dropping each as it completes leaves none in any order.
    fn stripControlMarkers(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
        if (std.mem.indexOf(u8, text, CONTROL_START[0..3]) == null) return null; // both markers share it
        var out = try std.ArrayList(u8).initCapacity(allocator, text.len);
        errdefer out.deinit(allocator);
        for (text) |byte| {
            out.appendAssumeCapacity(byte);
            const tail = out.items[out.items.len -| CONTROL_START.len ..];
            if (std.mem.eql(u8, tail, CONTROL_START) or std.mem.eql(u8, tail, CONTROL_END)) out.shrinkRetainingCapacity(out.items.len - CONTROL_START.len);
        }
        if (out.items.len == text.len) {
            out.deinit(allocator);
            return null;
        }
        return try out.toOwnedSlice(allocator);
    }

    /// `encode` of a chat rendered from `markControlTokens` content (transformers' `encode_marked_chat`): a
    /// marked token encodes as plain text, piece by piece; a lone marker (a template string op split the pair)
    /// is dropped but still ends the piece, so text on either side cannot join into a special.
    pub fn encodeMarked(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: Encoded = .{};
        defer out.deinit(allocator);
        try self.extendMarked(allocator, text, &out);
        return out.ids.toOwnedSlice(allocator);
    }

    /// How far a text must equal another one behind a border for the ids before that border to be the same: no special
    /// token or marker that starts before the border looks further.
    pub fn borderReach(self: *const Tokenizer) usize {
        var longest: usize = 0;
        var it = self.special_tokens.keyIterator();
        while (it.next()) |k| longest = @max(longest, k.len);
        return longest + CONTROL_END.len;
    }

    /// `encodeMarked` of the rest of `text` behind `out`'s last border, where `out`'s ids end; all of it for an empty `out`.
    pub fn extendMarked(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, out: *Encoded) !void {
        const prefix = CONTROL_START[0..3]; // both markers share it; the 4th byte tells them apart
        var local_index: ?SpecialIndex = null;
        defer if (local_index) |*x| x.deinit(allocator);
        const index = try self.specialIndex(allocator, &local_index);
        const from: Border = out.borders.getLastOrNull() orelse .{};
        std.debug.assert(out.ids.items.len == from.ids);
        var piece = from.text;
        var pos = from.text;
        while (std.mem.indexOfPos(u8, text, pos, prefix)) |at| {
            pos = at + 1;
            if (at + CONTROL_START.len > text.len or (text[at + 3] != CONTROL_START[3] and text[at + 3] != CONTROL_END[3])) continue;
            try self.appendEncoded(allocator, out, text, piece, at);
            pos = at + CONTROL_START.len;
            piece = pos;
            if (text[at + 3] != CONTROL_START[3] or pos == text.len) continue;
            const len = for (index.candidates(text[pos])) |c| {
                if (std.mem.startsWith(u8, text[pos..], c.bytes) and std.mem.startsWith(u8, text[pos + c.bytes.len ..], CONTROL_END)) break c.bytes.len;
            } else continue;
            const plain = try self.encodeSegment(allocator, text[pos..][0..len], false);
            defer allocator.free(plain);
            try out.ids.appendSlice(allocator, plain);
            pos += len + CONTROL_END.len;
            piece = pos;
        }
        try self.appendEncoded(allocator, out, text, piece, text.len);
    }

    fn appendEncoded(self: *const Tokenizer, allocator: std.mem.Allocator, out: *Encoded, text: []const u8, start: usize, end: usize) !void {
        if (start == end) return;
        const known = out.borders.items.len;
        const ids = try self.encodeFrom(allocator, text[start..end], start == 0, &out.borders);
        defer allocator.free(ids);
        for (out.borders.items[known..]) |*b| b.* = .{ .text = start + b.text, .ids = out.ids.items.len + b.ids };
        try out.ids.appendSlice(allocator, ids);
    }

    /// Encode a text segment (no special tokens) using the appropriate method.
    fn encodeSegment(self: *const Tokenizer, allocator: std.mem.Allocator, text_in: []const u8, at_start: bool) ![]u32 {
        const normalized = if (self.nfc) try nfc.normalize(allocator, text_in) else null;
        defer if (normalized) |n| allocator.free(n);
        const text = normalized orelse text_in;
        return switch (self.tok_type) {
            .sentencepiece_bpe => self.encodeSentencePiece(allocator, text, at_start),
            .byte_level_bpe => self.encodeByteLevel(allocator, text),
            .wordpiece => self.encodeWordPiece(allocator, text),
        };
    }

    /// Decode token IDs to text.
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32, strip_leading_space: bool) ![]u8 {
        return switch (self.tok_type) {
            .sentencepiece_bpe => self.decodeSentencePiece(allocator, ids, strip_leading_space),
            .byte_level_bpe => self.decodeByteLevel(allocator, ids),
            .wordpiece => self.decodeWordPiece(allocator, ids),
        };
    }

    /// Single-token counterpart to `decode(allocator, &.{id}, false)` that appends directly into
    /// caller-owned `out` (reusing its capacity), avoiding per-token heap allocations once warmed.
    /// A byte token appends its raw byte: the caller joins the character (`Utf8Carry`).
    pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
        switch (self.tok_type) {
            .sentencepiece_bpe => {
                const token = self.id_to_token.get(id) orelse return;
                if (self.byte_fallback_decode) {
                    if (byteTokenValue(token)) |b| return out.append(allocator, b);
                }
                try appendSentencePieceBytes(allocator, out, token);
            },
            .byte_level_bpe => {
                const token = if (self.marker_aliases) |aliases| aliases.get(id) orelse (self.id_to_token.get(id) orelse return) else (self.id_to_token.get(id) orelse return);
                try self.appendByteLevelDecoded(allocator, out, token);
            },
            .wordpiece => {
                const token = self.id_to_token.get(id) orelse return;
                if (token.len > 0 and token[0] == '[') return;
                try out.appendSlice(allocator, if (std.mem.startsWith(u8, token, "##")) token[2..] else token);
            },
        }
    }

    fn appendSentencePieceBytes(allocator: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8) !void {
        try out.ensureUnusedCapacity(allocator, raw.len);
        var i: usize = 0;
        while (i < raw.len) {
            if (i + 2 < raw.len and raw[i] == 0xE2 and raw[i + 1] == 0x96 and raw[i + 2] == 0x81) {
                out.appendAssumeCapacity(' ');
                i += 3;
            } else {
                out.appendAssumeCapacity(raw[i]);
                i += 1;
            }
        }
    }

    fn appendByteLevelDecoded(self: *const Tokenizer, allocator: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8) !void {
        try out.ensureUnusedCapacity(allocator, raw.len);
        var i: usize = 0;
        while (i < raw.len) {
            // Printable ASCII (0x21..0x7E) is its own reverse-map decode: append runs whole.
            if (i + 16 <= raw.len) {
                const pm = printableMask(raw[i..][0..16].*);
                if (pm == 0xFFFF) {
                    out.appendSliceAssumeCapacity(raw[i..][0..16]);
                    i += 16;
                    continue;
                }
                if ((pm & 1) != 0) {
                    const run: usize = @ctz(~pm);
                    out.appendSliceAssumeCapacity(raw[i .. i + run]);
                    i += run;
                }
            }
            if (raw[i] < 0x80) {
                out.appendAssumeCapacity(self.unicode_to_byte.get(raw[i]) orelse raw[i]);
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(raw[i]) catch 1;
            const end = @min(i + cp_len, raw.len);
            const cp = std.unicode.utf8Decode(raw[i..end]) catch {
                out.appendAssumeCapacity(raw[i]);
                i += 1;
                continue;
            };
            if (self.unicode_to_byte.get(cp)) |byte| {
                out.appendAssumeCapacity(byte);
            } else {
                out.appendSliceAssumeCapacity(raw[i..end]);
            }
            i = end;
        }
    }

    /// A token's vocabulary text, null for an added token or a `<0xNN>` byte token (its text is not what it decodes
    /// to): two runs of the remaining tokens with equal spellings decode alike.
    pub fn tokenSpelling(self: *const Tokenizer, id: u32) ?[]const u8 {
        const text = self.id_to_token.get(id) orelse return null;
        if (self.special_tokens.get(text)) |added| if (added == id) return null;
        if (byteTokenValue(text) != null) return null;
        return text;
    }

    /// Look up a special token ID by its string representation.
    pub fn specialTokenId(self: *const Tokenizer, name: []const u8) ?u32 {
        return self.special_tokens.get(name);
    }

    /// K2-Horizon spells the think block and the GLM tool tags with an `ifm|`
    /// prefix, one special token each; three think variants (one per effort)
    /// all read as `<think>`. Installed when the vocabulary carries the family
    /// marker; false otherwise.
    pub fn installMarkerAliases(self: *Tokenizer) bool {
        const family_marker = "<ifm|think>";
        if (self.special_tokens.get(family_marker) == null) return false;
        var map = std.AutoHashMap(u32, []const u8).init(self.allocator);
        errdefer map.deinit();
        const pairs = [_][2][]const u8{
            .{ "<ifm|think>", "<think>" },              .{ "</ifm|think>", "</think>" },
            .{ "<ifm|think_fast>", "<think>" },         .{ "</ifm|think_fast>", "</think>" },
            .{ "<ifm|think_faster>", "<think>" },       .{ "</ifm|think_faster>", "</think>" },
            .{ "<ifm|tool_calls>", "<tool_calls>" },    .{ "</ifm|tool_calls>", "</tool_calls>" },
            .{ "<ifm|tool_call>", "<tool_call>" },      .{ "</ifm|tool_call>", "</tool_call>" },
            .{ "<ifm|arg_key>", "<arg_key>" },          .{ "</ifm|arg_key>", "</arg_key>" },
            .{ "<ifm|arg_value>", "<arg_value>" },      .{ "</ifm|arg_value>", "</arg_value>" },
        };
        for (pairs) |pair| {
            if (self.special_tokens.get(pair[0])) |id| map.put(id, pair[1]) catch return false;
        }
        var closers = std.AutoHashMap(u32, u32).init(self.allocator);
        errdefer closers.deinit();
        for ([_][2][]const u8{
            .{ "<ifm|think>", "</ifm|think>" },
            .{ "<ifm|think_fast>", "</ifm|think_fast>" },
            .{ "<ifm|think_faster>", "</ifm|think_faster>" },
        }) |pair| {
            const open = self.special_tokens.get(pair[0]) orelse continue;
            const close = self.special_tokens.get(pair[1]) orelse continue;
            closers.put(open, close) catch return false;
        }
        self.marker_aliases = map;
        self.marker_closers = closers;
        return true;
    }

    /// The atomic closer paired with a K2 think opener id; null for every other id.
    pub fn markerCloserFor(self: *const Tokenizer, opener_id: u32) ?u32 {
        const m = self.marker_closers orelse return null;
        return m.get(opener_id);
    }

    /// Highest DEFINED id + 1 — the real vocabulary, which is not the config's
    /// `vocab_size`: checkpoints pad the embedding/lm_head rows out to a
    /// friendly multiple (qwen4_exp: 248044 base + 33 added = 248077 defined
    /// against a declared 248320, so 243 rows decode to nothing at all). Those
    /// rows carry whatever the initializer left and a collapsed distribution
    /// can rank one top-1; `installSuppressMask` masks them out of sampling.
    /// 0 when nothing is defined (an `initEmptyForTests` tokenizer) — callers
    /// treat that as "no padding known", never as "suppress everything".
    pub fn definedVocabSize(self: *const Tokenizer) usize {
        var highest: ?u32 = null;
        var it = self.id_to_token.keyIterator();
        while (it.next()) |id| {
            if (highest == null or id.* > highest.?) highest = id.*;
        }
        return if (highest) |h| @as(usize, h) + 1 else 0;
    }

    // ── SentencePiece BPE (Gemma-style) ──

    pub fn encodeSentencePiece(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, at_start: bool) ![]u32 {
        // Normalize: replace spaces with ▁ (U+2581)
        var normalized: std.ArrayList(u8) = .empty;
        defer normalized.deinit(allocator);

        const sep = "\xe2\x96\x81";
        const prepend = switch (self.metaspace_prepend) {
            .never => false,
            .first => at_start,
            .always => true,
        };
        if (prepend and !std.mem.startsWith(u8, text, " ") and !std.mem.startsWith(u8, text, sep)) {
            try normalized.appendSlice(allocator, sep);
        }
        for (text) |c| {
            if (c == ' ') {
                try normalized.appendSlice(allocator, sep);
            } else {
                try normalized.append(allocator, c);
            }
        }

        if (!self.metaspace_split) return self.bpeMerge(allocator, normalized.items);

        // Metaspace `split: true` = SplitDelimiterBehavior::MergedWithNext on
        // ▁: every piece starts at a ▁ (a run of ▁ yields lone "▁" pieces) and
        // BPE never merges across pieces. Each piece merges into its own list
        // (an unk fuses only within its piece), the buffers reused across pieces.
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        var piece_ids: std.ArrayList(u32) = .empty;
        defer piece_ids.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        const n = normalized.items;
        var start: usize = 0;
        var i: usize = if (std.mem.startsWith(u8, n, sep)) sep.len else 0;
        while (i <= n.len) {
            const at_sep = i + sep.len <= n.len and std.mem.eql(u8, n[i .. i + sep.len], sep);
            if (i == n.len or at_sep) {
                if (i > start) {
                    piece_ids.clearRetainingCapacity();
                    try self.bpeMergeInto(allocator, &scratch, n[start..i], &piece_ids);
                    try ids.appendSlice(allocator, piece_ids.items);
                }
                start = i;
                if (i == n.len) break;
                i += sep.len;
            } else {
                i += 1;
            }
        }
        return ids.toOwnedSlice(allocator);
    }

    fn decodeSentencePiece(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32, strip_leading_space: bool) ![]u8 {
        var result: std.ArrayList(u8) = .empty;
        defer result.deinit(allocator);

        // `ByteFallback` decoder: a run of `<0xNN>` tokens is one byte string,
        // appended verbatim when it is valid UTF-8, else U+FFFD per byte.
        var pending: std.ArrayList(u8) = .empty;
        defer pending.deinit(allocator);
        for (ids) |id| {
            const token = self.id_to_token.get(id) orelse continue;
            if (self.byte_fallback_decode) {
                if (byteTokenValue(token)) |b| {
                    try pending.append(allocator, b);
                    continue;
                }
                try flushByteRun(allocator, &result, &pending);
            }
            try result.appendSlice(allocator, token);
        }
        try flushByteRun(allocator, &result, &pending);

        // Replace ▁ (0xE2 0x96 0x81) with space
        var output: std.ArrayList(u8) = .empty;
        defer output.deinit(allocator);
        try appendSentencePieceBytes(allocator, &output, result.items);
        const start: usize = if (strip_leading_space and output.items.len > 0 and output.items[0] == ' ') 1 else 0;
        return allocator.dupe(u8, output.items[start..]);
    }

    // ── Byte-level BPE (GPT-2/Qwen3-style) ──

    fn asciiDigits(word: []const u8) bool {
        for (word) |b| if (!std.ascii.isDigit(b)) return false;
        return word.len != 0;
    }

    fn encodeByteLevel(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        // Pre-tokenize using GPT-2 regex pattern (hand-coded state machine)
        var words = std.ArrayList([]const u8).empty;
        defer {
            for (words.items) |w| allocator.free(w);
            words.deinit(allocator);
        }
        try isolatedRunsPreTokenize(allocator, text, self.pretok_style, self.digit_group, self.isolated_runs, &words);

        // For each word: map bytes to unicode chars, then BPE merge, then look up vocab
        var all_ids = std.ArrayList(u32).empty;
        errdefer all_ids.deinit(allocator);

        var unicode_str = std.ArrayList(u8).empty;
        defer unicode_str.deinit(allocator);

        // A word's ids depend on its bytes alone: a text's repeats copy its first encoding.
        var seen: std.StringHashMapUnmanaged(struct { at: u32, len: u32 }) = .empty;
        defer seen.deinit(allocator);
        // Each word merges into its own list (an unk fuses only within its word), the buffers reused across words.
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        var word_ids: std.ArrayList(u32) = .empty;
        defer word_ids.deinit(allocator);

        for (words.items) |word| {
            // Right-aligned groups can fill the repeat cache with distinct suffixes.
            // ASCII digits survive byte expansion unchanged.
            if (self.pretok_style == .tekken and self.ignore_merges and asciiDigits(word)) {
                if (self.vocab.get(word)) |id| {
                    try all_ids.append(allocator, id);
                    continue;
                }
            }
            const got = try seen.getOrPut(allocator, word);
            if (got.found_existing) {
                const s = got.value_ptr.*;
                try all_ids.ensureUnusedCapacity(allocator, s.len);
                all_ids.appendSliceAssumeCapacity(all_ids.items[s.at..][0..s.len]);
                continue;
            }
            got.value_ptr.* = .{ .at = @intCast(all_ids.items.len), .len = 0 };
            unicode_str.clearRetainingCapacity();
            try unicode_str.ensureTotalCapacity(allocator, word.len * 2);
            const out_len = expandByteLevelWord(unicode_str.allocatedSlice(), word);
            unicode_str.items.len = out_len;

            // BPE merge on the unicode string
            word_ids.clearRetainingCapacity();
            try self.bpeMergeInto(allocator, &scratch, unicode_str.items, &word_ids);
            try all_ids.appendSlice(allocator, word_ids.items);
            got.value_ptr.len = @intCast(word_ids.items.len);
        }

        return all_ids.toOwnedSlice(allocator);
    }

    /// Writes the GPT-2 byte-level expansion of `word` into `dst` (which must hold `word.len * 2`
    /// bytes: every entry of `byte_to_utf8` is 1 or 2 bytes) and returns the bytes written.
    fn expandByteLevelWord(dst: []u8, word: []const u8) usize {
        var out_len: usize = 0;
        var wi: usize = 0;
        // Printable ASCII (0x21..0x7E) maps to itself in byte_to_unicode, so copy 16-byte blocks whole.
        while (wi + 16 <= word.len) {
            const v: Vec16 = word[wi..][0..16].*;
            if (isPrintableBlock(v)) {
                dst[out_len..][0..16].* = word[wi..][0..16].*;
                out_len += 16;
                wi += 16;
                continue;
            }
            const block_end = wi + 16;
            while (wi < block_end) : (wi += 1) {
                const entry = byte_to_utf8[word[wi]];
                dst[out_len..][0..2].* = entry.buf;
                out_len += entry.len;
            }
        }
        while (wi < word.len) : (wi += 1) {
            const entry = byte_to_utf8[word[wi]];
            dst[out_len..][0..2].* = entry.buf;
            out_len += entry.len;
        }
        return out_len;
    }

    fn decodeByteLevel(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        // Collect token strings
        var token_str = std.ArrayList(u8).empty;
        defer token_str.deinit(allocator);

        for (ids) |id| {
            if (self.marker_aliases) |aliases| {
                if (aliases.get(id)) |alias| {
                    try token_str.appendSlice(allocator, alias);
                    continue;
                }
            }
            if (self.id_to_token.get(id)) |token| {
                try token_str.appendSlice(allocator, token);
            }
        }

        // Reverse byte-to-unicode mapping: for each unicode char, map back to the original byte
        var output = std.ArrayList(u8).empty;
        defer output.deinit(allocator);
        try self.appendByteLevelDecoded(allocator, &output, token_str.items);
        return output.toOwnedSlice(allocator);
    }

    // ── WordPiece (BERT) ──

    fn encodeWordPiece(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var result = std.ArrayList(u32).empty;
        errdefer result.deinit(allocator);

        // Lowercase
        var lower = std.ArrayList(u8).empty;
        defer lower.deinit(allocator);
        for (text) |c| {
            try lower.append(allocator, if (c >= 'A' and c <= 'Z') c + 32 else c);
        }

        // Split on whitespace and punctuation
        var words = std.ArrayList([]const u8).empty;
        defer words.deinit(allocator);

        var start: usize = 0;
        var i: usize = 0;
        while (i < lower.items.len) {
            const c = lower.items[i];
            if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
                if (i > start) try words.append(allocator, lower.items[start..i]);
                i += 1;
                start = i;
            } else if (isPunct(c)) {
                if (i > start) try words.append(allocator, lower.items[start..i]);
                try words.append(allocator, lower.items[i .. i + 1]);
                i += 1;
                start = i;
            } else {
                i += 1;
            }
        }
        if (start < lower.items.len) try words.append(allocator, lower.items[start..]);

        const unk_id = self.vocab.get("[UNK]") orelse 0;

        // WordPiece: greedy longest-match with ## prefix
        var candidate = std.ArrayList(u8).empty;
        defer candidate.deinit(allocator);
        for (words.items) |word| {
            if ((std.unicode.utf8CountCodepoints(word) catch word.len) > self.wordpiece_max_chars) {
                try result.append(allocator, unk_id);
                continue;
            }
            var pos: usize = 0;
            while (pos < word.len) {
                var end: usize = word.len;
                var found = false;
                while (end > pos) {
                    // Build candidate: "##substr" for continuations, "substr" for first piece
                    candidate.clearRetainingCapacity();
                    if (pos > 0) try candidate.appendSlice(allocator, "##");
                    try candidate.appendSlice(allocator, word[pos..end]);

                    if (self.vocab.get(candidate.items)) |id| {
                        try result.append(allocator, id);
                        pos = end;
                        found = true;
                        break;
                    }
                    // Shrink by one UTF-8 character from the end
                    end -= 1;
                    while (end > pos and (word[end] & 0xC0) == 0x80) end -= 1;
                }
                if (!found) {
                    try result.append(allocator, unk_id);
                    break;
                }
            }
        }

        return result.toOwnedSlice(allocator);
    }

    fn decodeWordPiece(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        var output = std.ArrayList(u8).empty;
        defer output.deinit(allocator);

        for (ids, 0..) |id, idx| {
            if (self.id_to_token.get(id)) |token| {
                // Skip [CLS], [SEP], [PAD], [UNK] etc.
                if (token.len > 0 and token[0] == '[') continue;
                if (std.mem.startsWith(u8, token, "##")) {
                    try output.appendSlice(allocator, token[2..]);
                } else {
                    if (idx > 0 and output.items.len > 0) try output.append(allocator, ' ');
                    try output.appendSlice(allocator, token);
                }
            }
        }
        return output.toOwnedSlice(allocator);
    }

    pub fn isPunct(c: u8) bool {
        return switch (c) {
            '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~' => true,
            else => false,
        };
    }

    // ── Shared BPE merge logic ──

    /// One symbol in the BPE merge worklist. Symbols are always contiguous
    /// slices `input[start..end]` — merging adjacent symbols just extends the
    /// left node's range and unlinks the right, so no bytes are ever copied.
    /// `ver` invalidates stale heap candidates: any merge touching a node
    /// bumps its version, and a candidate is only applied when both stored
    /// versions still match.
    const BpeNode = struct {
        start: u32,
        end: u32,
        prev: i32,
        next: i32,
        ver: u32,
        id: u32 = no_id, // the symbol's token id, kept by the id merges
    };
    const no_id = std.math.maxInt(u32);

    /// Candidate pair in the merge heap, ordered by (rank, left node index).
    /// Node indices are creation order = text order and merges never create
    /// nodes, so the secondary key reproduces the naive scan's leftmost-wins
    /// tie-break exactly.
    const BpeCand = struct {
        rank: u32,
        left: u32,
        right: u32,
        lver: u32,
        rver: u32,
        merged: u32 = no_id, // the merged token's id (id merges)

        fn order(_: void, a: BpeCand, b: BpeCand) std.math.Order {
            if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
            return std.math.order(a.left, b.left);
        }
    };

    const BpeHeap = std.PriorityQueue(BpeCand, void, BpeCand.order);

    fn bpePushCand(self: *const Tokenizer, allocator: std.mem.Allocator, heap: *BpeHeap, nodes: []const BpeNode, input: []const u8, l: u32, r: u32) !void {
        if (self.rank_bpe) {
            const id = self.vocab.get(input[nodes[l].start..nodes[r].end]) orelse return;
            return heap.push(allocator, .{ .rank = id, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver, .merged = id });
        }
        if (self.id_merges) |m| {
            if (nodes[l].id == no_id or nodes[r].id == no_id) return;
            const got = m.get(@as(u64, nodes[l].id) << 32 | nodes[r].id) orelse return;
            return heap.push(allocator, .{ .rank = got.rank, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver, .merged = got.id });
        }
        const pair = MergePair{
            .left = input[nodes[l].start..nodes[l].end],
            .right = input[nodes[r].start..nodes[r].end],
        };
        if (self.merge_ranks.get(pair)) |rank| {
            try heap.push(allocator, .{ .rank = rank, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver });
        }
    }

    /// Greedy BPE: repeatedly merge the lowest-ranked adjacent pair
    /// (leftmost on ties) until no pair has a rank. Heap + linked-list,
    /// O(n log n); `encodeSentencePiece` feeds entire prompts through here
    /// with no pre-tokenization, so the previous rescan-all-pairs loop was
    /// O(n²) and cost seconds on agent-sized (tens-of-KB) system prompts.
    pub fn bpeMerge(self: *const Tokenizer, allocator: std.mem.Allocator, input: []const u8) ![]u32 {
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        try self.bpeMergeInto(allocator, &scratch, input, &ids);
        return ids.toOwnedSlice(allocator);
    }

    /// `bpeMerge`'s worklist, kept across a text's words so each word allocates nothing.
    const BpeScratch = struct {
        nodes: std.ArrayList(BpeNode) = .empty,
        heap: BpeHeap = .initContext({}),
        fn deinit(s: *BpeScratch, allocator: std.mem.Allocator) void {
            s.nodes.deinit(allocator);
            s.heap.deinit(allocator);
        }
    };

    /// `bpeMerge` of `input` appended to `ids`.
    fn bpeMergeInto(self: *const Tokenizer, allocator: std.mem.Allocator, scratch: *BpeScratch, input: []const u8, ids: *std.ArrayList(u32)) !void {
        if (self.ignore_merges) if (self.vocab.get(input)) |id| return ids.append(allocator, id);
        // Split into individual UTF-8 characters.
        const nodes = &scratch.nodes;
        nodes.clearRetainingCapacity();

        const by_id = self.id_merges != null;
        var idx: usize = 0;
        while (idx < input.len) {
            const char_len = std.unicode.utf8ByteSequenceLength(input[idx]) catch 1;
            const end = @min(idx + char_len, input.len);
            const i: i32 = @intCast(nodes.items.len);
            try nodes.append(allocator, .{
                .start = @intCast(idx),
                .end = @intCast(end),
                .prev = i - 1,
                .next = if (end < input.len) i + 1 else -1,
                .ver = 0,
                .id = if (by_id) self.vocab.get(input[idx..end]) orelse no_id else no_id,
            });
            idx = end;
        }

        const heap = &scratch.heap;
        heap.clearRetainingCapacity();

        if (nodes.items.len > 1) {
            for (0..nodes.items.len - 1) |j| {
                try self.bpePushCand(allocator, heap, nodes.items, input, @intCast(j), @intCast(j + 1));
            }
        }

        while (heap.pop()) |c| {
            const ns = nodes.items;
            if (ns[c.left].ver != c.lver or ns[c.right].ver != c.rver) continue;

            // Merge right into left: extend range, unlink right, invalidate
            // every candidate that referenced either node's old content.
            ns[c.left].end = ns[c.right].end;
            ns[c.left].id = c.merged;
            ns[c.left].ver += 1;
            ns[c.right].ver += 1;
            ns[c.left].next = ns[c.right].next;
            if (ns[c.right].next >= 0) ns[@intCast(ns[c.right].next)].prev = @intCast(c.left);

            if (ns[c.left].prev >= 0) try self.bpePushCand(allocator, heap, ns, input, @intCast(ns[c.left].prev), c.left);
            if (ns[c.left].next >= 0) try self.bpePushCand(allocator, heap, ns, input, c.left, @intCast(ns[c.left].next));
        }

        // Map surviving symbols to vocab IDs.
        var cur: i32 = if (nodes.items.len > 0) 0 else -1;
        while (cur >= 0) : (cur = nodes.items[@intCast(cur)].next) {
            const n = nodes.items[@intCast(cur)];
            const sym = input[n.start..n.end];
            if (if (n.id != no_id) n.id else self.vocab.get(sym)) |id| {
                try ids.append(allocator, id);
            } else if (self.byte_fallback) {
                try self.appendByteFallback(allocator, ids, sym);
            } else {
                // Unknown token — try to encode individual bytes
                for (sym) |byte| {
                    const entry = byte_to_utf8[byte];
                    if (self.vocab.get(entry.slice())) |id| {
                        try ids.append(allocator, id);
                    }
                }
            }
        }
    }

    /// `BPE::merge_word` with `byte_fallback`: `sym` (one character HF found
    /// no vocab entry for) becomes one `<0xNN>` id per byte when every byte
    /// token exists, else the unk id — fused with a directly preceding unk
    /// when `fuse_unk`.
    fn appendByteFallback(self: *const Tokenizer, allocator: std.mem.Allocator, ids: *std.ArrayList(u32), sym: []const u8) !void {
        var byte_ids: [4]u32 = undefined;
        var all = sym.len <= byte_ids.len;
        if (all) for (sym, 0..) |byte, i| {
            var name: [6]u8 = undefined;
            const key = std.fmt.bufPrint(&name, "<0x{X:0>2}>", .{byte}) catch unreachable;
            byte_ids[i] = self.vocab.get(key) orelse {
                all = false;
                break;
            };
        };
        if (all) {
            try ids.appendSlice(allocator, byte_ids[0..sym.len]);
            return;
        }
        const unk = self.unk_id orelse return;
        if (self.fuse_unk and ids.items.len > 0 and ids.items[ids.items.len - 1] == unk) return;
        try ids.append(allocator, unk);
    }
};

test "Tokenizer.decodeAppend matches decode bit-for-bit across all tokenizer types with zero steady-state allocations" {
    const testing = std.testing;
    const a = testing.allocator;

    const addTok = struct {
        fn put(tok: *Tokenizer, al: std.mem.Allocator, id: u32, text: []const u8) !void {
            const dup = try al.dupe(u8, text);
            try tok.id_to_token.put(id, dup);
            try tok.vocab.put(dup, id);
        }
    }.put;

    // 1. Byte-level BPE (ASCII, mapped Ġ/Ċ, marker alias, missing id) + 0 steady-state allocs.
    {
        var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
        defer tok.deinit();
        for (tok.byte_to_unicode, 0..) |cp, byte| try tok.unicode_to_byte.put(cp, @intCast(byte));
        try addTok(&tok, a, 1, "hello_long_printable_token");
        try addTok(&tok, a, 2, "\xc4\xa0world");
        try addTok(&tok, a, 3, "\xc4\x8a");
        try addTok(&tok, a, 4, "<ifm|think>");
        try tok.special_tokens.put(try a.dupe(u8, "<ifm|think>"), 4);
        try testing.expect(tok.installMarkerAliases());

        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.ensureTotalCapacity(a, 64);
        for ([_]u32{ 1, 2, 3, 4, 999 }) |id| {
            const expected = try tok.decode(a, &.{id}, false);
            defer a.free(expected);
            buf.clearRetainingCapacity();
            try tok.decodeAppend(testing.failing_allocator, id, &buf);
            try testing.expectEqualStrings(expected, buf.items);
        }
    }

    // 2. SentencePiece BPE and WordPiece parity.
    {
        var tok = Tokenizer.initEmptyForTests(a, .sentencepiece_bpe);
        defer tok.deinit();
        tok.byte_fallback_decode = true;
        try addTok(&tok, a, 1, "\xe2\x96\x81hello\xe2\x96\x81");
        try addTok(&tok, a, 2, "<0x41>");
        try addTok(&tok, a, 3, "<0xF0>");
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for ([_]u32{ 1, 2, 999 }) |id| {
            const expected = try tok.decode(a, &.{id}, false);
            defer a.free(expected);
            buf.clearRetainingCapacity();
            try tok.decodeAppend(a, id, &buf);
            try testing.expectEqualStrings(expected, buf.items);
        }
        // A byte token is part of a character: it appends raw for the caller to join.
        buf.clearRetainingCapacity();
        try tok.decodeAppend(a, 3, &buf);
        try testing.expectEqualStrings("\xf0", buf.items);
    }
    {
        var tok = Tokenizer.initEmptyForTests(a, .wordpiece);
        defer tok.deinit();
        try addTok(&tok, a, 1, "play");
        try addTok(&tok, a, 2, "##ing");
        try addTok(&tok, a, 3, "[CLS]");
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for ([_]u32{ 1, 2, 3, 999 }) |id| {
            const expected = try tok.decode(a, &.{id}, false);
            defer a.free(expected);
            buf.clearRetainingCapacity();
            try tok.decodeAppend(a, id, &buf);
            try testing.expectEqualStrings(expected, buf.items);
        }
    }
}

const Vec16 = @Vector(16, u8);
/// 16-lane comparison mask (lane `k` is bit `k`); folded to `u16` before bitwise ops.
const Mask16 = u16;

inline fn maskOf(v: @Vector(16, bool)) Mask16 {
    return @bitCast(v);
}

/// Printable ASCII (0x21..0x7E): the identity range of `byte_to_unicode`.
inline fn printableMask(v: Vec16) Mask16 {
    return maskOf(v >= @as(Vec16, @splat('!'))) & maskOf(v <= @as(Vec16, @splat('~')));
}

inline fn isPrintableBlock(v: Vec16) bool {
    return printableMask(v) == 0xFFFF;
}

/// Pre-encoded UTF-8 sequence for one GPT-2 byte-to-unicode mapping entry (always 1 or 2 bytes).
const ByteUtf8 = struct {
    buf: [2]u8,
    len: u2,

    inline fn slice(self: *const ByteUtf8) []const u8 {
        return self.buf[0..self.len];
    }
};

const byte_to_utf8: [256]ByteUtf8 = blk: {
    @setEvalBranchQuota(4000);
    const cp_table = buildBytesToUnicode();
    var table: [256]ByteUtf8 = undefined;
    for (0..256) |b| {
        var tmp: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp_table[b], &tmp) catch unreachable;
        if (n != 1 and n != 2) @compileError("GPT-2 byte_to_unicode codepoint must encode to 1 or 2 UTF-8 bytes");
        table[b] = .{
            .buf = .{ tmp[0], if (n == 2) tmp[1] else 0 },
            .len = @intCast(n),
        };
    }
    break :blk table;
};

test "SpecialIndex.longestAt: the longest special at a position, as the longest-first bucket scan finds it" {
    // Bar: the same pick as walking `candidates(b)` longest first, over shared prefixes and random text.
    const a = std.testing.allocator;
    var specials = std.StringHashMap(u32).init(a);
    defer specials.deinit();
    const names = [_][]const u8{ "<", "<|", "<|im_start|>", "<|im_end|>", "<|im", "<think>", "</think>", "<t", "x", "xy", "xyz", "<\xef\xbd\x9cbegin\xef\xbd\x9c>", "<\xef\xbd\x9c>" };
    for (names, 0..) |n, i| try specials.put(n, @intCast(i));
    // A placeholder block pushes the `<` bucket onto the narrowing path.
    var block: [100][]u8 = undefined;
    for (&block, 0..) |*b, i| {
        b.* = try std.fmt.allocPrint(a, "<|ph_{d}|>", .{i});
        try specials.put(b.*, @intCast(names.len + i));
    }
    defer for (block) |b| a.free(b);
    var index = try Tokenizer.SpecialIndex.init(a, &specials);
    defer index.deinit(a);
    var prng = std.Random.DefaultPrng.init(0x51ec);
    const r = prng.random();
    const alphabet = "<|/>imstarendhkxyz_\xef\xbd\x9cp0159";
    var text: [24]u8 = undefined;
    for (0..20000) |round| {
        for (&text) |*c| c.* = alphabet[r.uintLessThan(usize, alphabet.len)];
        if (round % 3 == 0) {
            const n = if (round % 2 == 0) names[r.uintLessThan(usize, names.len)] else block[r.uintLessThan(usize, block.len)];
            @memcpy(text[0..n.len], n);
        }
        const len = r.uintLessThan(usize, text.len + 1);
        if (len == 0) continue;
        const want: ?Tokenizer.SpecialIndex.Cand = for (index.candidates(text[0])) |c| {
            if (std.mem.startsWith(u8, text[0..len], c.bytes)) break c;
        } else null;
        const got = index.longestAt(text[0..len]);
        try std.testing.expectEqual(want == null, got == null);
        if (want) |w| try std.testing.expectEqualStrings(w.bytes, got.?.bytes);
    }
}

test "Tokenizer: byte-level 16-byte printable-ASCII encode and decode round-trip across edge lengths" {
    const testing = std.testing;
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    for (0..256) |b| {
        try tok.unicode_to_byte.put(tok.byte_to_unicode[b], @intCast(b));
        try tok.id_to_token.put(@intCast(b), try arena.dupe(u8, byte_to_utf8[b].slice()));
    }
    try tok.id_to_token.put(1000, "\xe4\xb8\xad\xe6\x96\x87");
    try tok.id_to_token.put(1001, "\xff\xfe");

    // 1. expandByteLevelWord + decodeByteLevel round-trip across 0..65 and every non-printable tail byte.
    for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 65 }) |n| {
        const word = try a.alloc(u8, n);
        defer a.free(word);
        const dst = try a.alloc(u8, n * 2);
        defer a.free(dst);
        const ids = try a.alloc(u32, n);
        defer a.free(ids);

        for (0..n) |k| {
            word[k] = @intCast((k * 37 + n) % 256);
            ids[k] = word[k];
        }
        const out_len = Tokenizer.expandByteLevelWord(dst, word);
        var dec: std.ArrayList(u8) = .empty;
        defer dec.deinit(a);
        try tok.appendByteLevelDecoded(a, &dec, dst[0..out_len]);
        try testing.expectEqualSlices(u8, word, dec.items);

        const via_decode = try tok.decode(a, ids, false);
        defer a.free(via_decode);
        try testing.expectEqualSlices(u8, word, via_decode);

        if (n > 0) {
            for ([_]u8{ 'q', '!', '~', ' ', '\n', 0x00, 0x7f, 0x80, 0xff }) |tail| {
                @memset(word, 'q');
                word[n - 1] = tail;
                const elen = Tokenizer.expandByteLevelWord(dst, word);
                dec.clearRetainingCapacity();
                try tok.appendByteLevelDecoded(a, &dec, dst[0..elen]);
                try testing.expectEqualSlices(u8, word, dec.items);
            }
        }
    }
    // 2. Unmapped UTF-8 and invalid bytes pass through verbatim.
    const raw_pass = try tok.decode(a, &.{ 1000, 1001 }, false);
    defer a.free(raw_pass);
    try testing.expectEqualStrings("\xe4\xb8\xad\xe6\x96\x87\xff\xfe", raw_pass);
}

test {
    _ = @import("load.zig");
    _ = @import("pretokenize.zig");
    _ = @import("tokenizer_test.zig");
    _ = @import("nfc.zig");
}
