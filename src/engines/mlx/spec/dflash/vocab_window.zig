//! spec/dflash/vocab_window.
//! Adaptive draft-vocabulary window for the DFlash draft lm_head — a port of
//! CerebralCoding/refract's AdaptiveDraftVocabController (Apache-2.0).
//!
//! The draft head only scores a frequent-token prefix plus the
//! special-token tail; verification always runs the full head, so the
//! subset can only change which tokens the drafter PROPOSES — never what
//! the target accepts. Lossless by construction for greedy and stochastic
//! spec-decode alike.
//!
//! Opt-in: engages only under `--dflash-vocab-window`. On the MLX op-graph
//! path the sliced head measured a small net loss on every Mac arm run so
//! far — the row savings do not cover the narrower proposal vocab's
//! acceptance hit — so it stays off unless an operator asks for it.

const std = @import("std");

/// Active vocabulary subset for the draft lm_head: rows `[0 .. prefix_len)`
/// plus `[tail_start .. vocab_size)`. `prefix_len == 0` means the full head.
pub const DraftVocabWindow = struct {
    prefix_len: usize = 0,
    tail_start: usize = 0,

    pub const full: DraftVocabWindow = .{};
};

/// 3-tier controller (`65,536` -> `131,072` -> full `vocab_size`) with a
/// 256-aligned special-token tail so EOS/chat/think tags stay draftable in
/// compact mode. Observes the committed token stream: an out-of-window
/// token escalates a tier at once, SHRINK_STREAK clean tokens shrink one.
///
/// COMPACT_PREFIX, MEDIUM_PREFIX, MIN_SUBSET_VOCAB, the tail row bounds and
/// SHRINK_STREAK are refract's tuned values for its own DFlash drafters,
/// carried verbatim with the port rather than re-measured here.
pub const AdaptiveDraftVocabController = struct {
    pub const COMPACT_PREFIX: usize = 65_536;
    pub const MEDIUM_PREFIX: usize = 131_072;
    pub const MIN_SUBSET_VOCAB: usize = 98_304;
    pub const DEFAULT_TAIL_ROWS: usize = 512;
    pub const MAX_TAIL_ROWS: usize = 4_096;
    pub const PROMPT_TAIL_WINDOW: usize = 64;
    pub const SHRINK_STREAK: usize = 24;

    pub const Tier = enum(u8) {
        compact = 0,
        medium = 1,
        full = 2,
    };

    vocab_size: usize,
    compact_prefix: usize,
    medium_prefix: usize,
    tail_start: usize,
    tier: Tier = .full,
    clean_streak: usize = 0,

    pub fn init(vocab_size: usize, special_tokens: []const u32) AdaptiveDraftVocabController {
        if (vocab_size < MIN_SUBSET_VOCAB) {
            return .{
                .vocab_size = vocab_size,
                .compact_prefix = vocab_size,
                .medium_prefix = vocab_size,
                .tail_start = vocab_size,
                .tier = .full,
            };
        }
        const compact_prefix: usize = COMPACT_PREFIX;
        var tail_start: usize = std.mem.alignBackward(usize, vocab_size -| DEFAULT_TAIL_ROWS, 256);
        for (special_tokens) |sp| {
            const sp_u: usize = sp;
            if (sp_u >= compact_prefix and sp_u < vocab_size and (vocab_size - sp_u) <= MAX_TAIL_ROWS) {
                tail_start = @min(tail_start, std.mem.alignBackward(usize, sp_u, 256));
            }
        }
        if (tail_start < compact_prefix or tail_start >= vocab_size or (vocab_size - tail_start) > MAX_TAIL_ROWS) {
            tail_start = vocab_size;
        }
        const medium_prefix: usize = if (MEDIUM_PREFIX < tail_start and MEDIUM_PREFIX + DEFAULT_TAIL_ROWS < vocab_size)
            MEDIUM_PREFIX
        else
            vocab_size;
        return .{
            .vocab_size = vocab_size,
            .compact_prefix = compact_prefix,
            .medium_prefix = medium_prefix,
            .tail_start = tail_start,
            .tier = .compact,
        };
    }

    pub fn observePromptTail(self: *AdaptiveDraftVocabController, prompt: []const u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        self.tier = .compact;
        self.clean_streak = 0;
        const start = if (prompt.len > PROMPT_TAIL_WINDOW) prompt.len - PROMPT_TAIL_WINDOW else 0;
        for (prompt[start..]) |tok| {
            self.observeToken(tok);
        }
    }

    pub fn observeToken(self: *AdaptiveDraftVocabController, tok: u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        const t: usize = tok;
        const in_tail = (self.tail_start < self.vocab_size) and (t >= self.tail_start and t < self.vocab_size);
        const in_compact = (t < self.compact_prefix) or in_tail;
        const has_medium = self.medium_prefix < self.vocab_size;
        const in_medium = (t < self.medium_prefix) or in_tail;

        switch (self.tier) {
            .compact => {
                if (in_compact) {
                    self.clean_streak = @min(self.clean_streak + 1, 1024);
                } else if (has_medium and in_medium) {
                    self.tier = .medium;
                    self.clean_streak = 0;
                } else {
                    self.tier = .full;
                    self.clean_streak = 0;
                }
            },
            .medium => {
                if (!in_medium) {
                    self.tier = .full;
                    self.clean_streak = 0;
                } else if (in_compact) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
            .full => {
                if (in_compact or (has_medium and in_medium)) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = if (has_medium) .medium else .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
        }
    }

    pub fn currentWindow(self: AdaptiveDraftVocabController) DraftVocabWindow {
        if (self.compact_prefix >= self.vocab_size) return .full;
        return switch (self.tier) {
            .compact => .{ .prefix_len = self.compact_prefix, .tail_start = self.tail_start },
            .medium => if (self.medium_prefix < self.vocab_size)
                .{ .prefix_len = self.medium_prefix, .tail_start = self.tail_start }
            else
                .full,
            .full => .full,
        };
    }
};

test "AdaptiveDraftVocabController tiers, special-token tail, and prompt-tail seeding" {
    const specials = [_]u32{ 248_044, 248_046, 248_070 };
    var ctrl = AdaptiveDraftVocabController.init(248_320, &specials);
    try std.testing.expectEqual(@as(usize, 65_536), ctrl.compact_prefix);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.medium_prefix);
    try std.testing.expectEqual(@as(usize, 247_808), ctrl.tail_start);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Chat prompt ending in <|im_end|>\n<|im_start|>assistant\n<think> stays compact.
    const chat_en = [_]u32{ 120, 450, 9000, 65535, 248_046, 198, 248_045, 512, 198, 248_068 };
    ctrl.observePromptTail(&chat_en);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);
    const w0 = ctrl.currentWindow();
    try std.testing.expectEqual(@as(usize, 65_536), w0.prefix_len);
    try std.testing.expectEqual(@as(usize, 247_808), w0.tail_start);

    // Token in [65536, 131072) escalates immediately to medium, not full.
    ctrl.observeToken(82_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.currentWindow().prefix_len);

    // Clean streak (including a tail-range special token) shrinks back to compact.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK - 1) |i| {
        ctrl.observeToken(if (i == 5) 248_069 else @intCast(100 + i));
        try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    }
    ctrl.observeToken(42);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // CJK/rare token in [131072, 247808) escalates immediately to full.
    ctrl.observeToken(185_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 0), ctrl.currentWindow().prefix_len);

    // Full steps down through medium -> compact after clean streaks.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(500 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(600 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Small vocab stays full (disabled).
    var small = AdaptiveDraftVocabController.init(32_000, &.{});
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, small.tier);
    small.observeToken(10);
    try std.testing.expectEqual(@as(usize, 0), small.currentWindow().prefix_len);
}
