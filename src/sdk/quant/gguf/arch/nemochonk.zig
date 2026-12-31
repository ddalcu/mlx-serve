//! NemoChonk Nano 95B (GGUF arch "nemochonk") and its Pixtral projector, served by Splash alone: `mapTensor` knows no
//! tensor, so the MLX engine never claims the file. Splash compares a header with one fixed layout and refuses any other
//! only once its process runs, so `read` and `checkTower` compare the same values, names, shapes and types first.
const std = @import("std");
const gguf = @import("../gguf.zig");
const arch = @import("../arch.zig");
const GgmlType = @import("../quants.zig").GgmlType;

pub const arch_name = "nemochonk";

const LAYERS = 40;
const VOCAB = 262_144;
/// The layers of each kind, layer 0 the lowest bit: the others mix by linear attention, or have no FFN.
const ATTENTION: u64 = 0x11_0842_1088;
const DENSE: u64 = 0xC0_0000_0003;
const MIXTURE: u64 = 0x37_7BDE_F7B8;

pub const Hparams = struct {
    /// The trained window, whatever it is: `families.opensGgufContext` answers for it.
    ctx_len: u32,
    bos: u32,
    eos: u32,

    pub fn read(f: *const gguf.File) !Hparams {
        const p = arch_name ++ ".";
        if (f.version != 3) return error.BadMetadata;
        try expectInts(f, p, &.{
            .{ "vocab_size", VOCAB },
            .{ "embedding_length", 3072 },
            .{ "attention.head_count", 16 },
            .{ "attention.key_length", 256 },
            .{ "attention.value_length", 256 },
            .{ "attention.indexer.head_count", 4 },
            .{ "attention.indexer.key_length", 128 },
            .{ "attention.indexer.top_k", 2048 },
            .{ "ssm.conv_kernel", 4 },
            .{ "ssm.group_count", 24 },
            .{ "ssm.time_step_rank", 24 },
            .{ "ssm.state_size", 128 },
            .{ "ssm.inner_size", 1536 },
            .{ "hyper_connection.count", 3 },
            .{ "expert_count", 512 },
            .{ "expert_used_count", 10 },
            .{ "expert_shared_count", 1 },
            .{ "expert_gating_func", 2 }, // sigmoid
            .{ "moe_latent_size", 768 },
        });
        try expectFloats(f, p, &.{
            .{ "attention.layer_norm_rms_epsilon", 1e-5 },
            .{ "attention.layer_norm_epsilon", 1e-6 },
            .{ "expert_weights_scale", 3.16 },
        });
        if (f.getBool(p ++ "expert_weights_norm") != true) return error.BadMetadata;
        // Absent, the bias is on the logits: another router.
        const bias_space = f.getString(p ++ "router_bias_space") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, bias_space, "score")) return error.BadMetadata;
        if (f.kv.contains(p ++ "ssm.decay_min")) return error.BadMetadata;

        const heads = f.kv.contains(p ++ "nextn_predict_layers");
        const blocks = std.math.add(u32, LAYERS, if (heads) try arch.u32Key(f, p ++ "nextn_predict_layers") else 0) catch return error.BadMetadata;
        if (try arch.u32Key(f, p ++ "block_count") != blocks) return error.BadMetadata;
        try expectLayers(f, p ++ "attention.head_count_kv", blocks, 1, ATTENTION);
        try expectLayers(f, p ++ "feed_forward_length", blocks, 12288, DENSE);
        try expectLayers(f, p ++ "expert_feed_forward_length", blocks, 4096, MIXTURE);

        try expectTensors(f, blocks);
        try expectTokenizer(f);
        return .{ .ctx_len = try arch.u32Key(f, p ++ "context_length"), .bos = BOS, .eos = EOS };
    }
};

fn expectInts(f: *const gguf.File, comptime prefix: []const u8, comptime want: []const struct { []const u8, i64 }) !void {
    inline for (want) |w| {
        const got = f.getInt(prefix ++ w[0]) orelse return error.MissingMetadata;
        if (got != w[1]) return error.BadMetadata;
    }
}

/// Compared as f32, which is what a converter writes.
fn expectFloats(f: *const gguf.File, comptime prefix: []const u8, comptime want: []const struct { []const u8, f32 }) !void {
    inline for (want) |w| {
        const got = f.getFloat(prefix ++ w[0]) orelse return error.MissingMetadata;
        if (@as(f32, @floatCast(got)) != w[1]) return error.BadMetadata;
    }
}

/// `key` states one integer per block (`blocks` counts the MTP ones): `size` on the layers of `mask`, 0 on the others.
fn expectLayers(f: *const gguf.File, key: []const u8, blocks: u32, size: i64, mask: u64) !void {
    const arr = f.getArray(key) orelse return error.MissingMetadata;
    switch (arr.elem_type) {
        .u8, .i8, .u16, .i16, .u32, .i32, .i64 => {},
        else => return error.BadMetadata,
    }
    if (arr.len != blocks) return error.BadMetadata;
    for (0..LAYERS) |i| if (arr.int(i) != if (has(mask, i)) size else 0) return error.BadMetadata;
}

fn has(mask: u64, layer: usize) bool {
    return mask >> @intCast(layer) & 1 != 0;
}

const BOS = 1;
const EOS = 2;
/// Tekken's control tokens the host and the chat template name by id or by text.
const control_tokens = [_]struct { u32, []const u8 }{
    .{ BOS, "<s>" },
    .{ EOS, "</s>" },
    .{ 3, "[INST]" },
    .{ 4, "[/INST]" },
    .{ 9, "[TOOL_CALLS]" },
    .{ 10, "[IMG]" },
    .{ 12, "[IMG_BREAK]" },
    .{ 13, "[IMG_END]" },
    .{ 32, "[ARGS]" },
    .{ 34, "[THINK]" },
    .{ 35, "[/THINK]" },
};

/// The host tokenizes and renders for Splash, so another vocabulary, split or merge table would feed the model wrong ids
/// with no error: every part Splash's own installer checks, and the ids of this release.
fn expectTokenizer(f: *const gguf.File) !void {
    const p = "tokenizer.ggml.";
    for ([_][2][]const u8{ .{ p ++ "model", "gpt2" }, .{ p ++ "pre", "tekken-num3" } }) |want| {
        const got = f.getString(want[0]) orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, got, want[1])) return error.BadMetadata;
    }
    try expectInts(f, p, &.{ .{ "bos_token_id", BOS }, .{ "eos_token_id", EOS } });
    if (f.kv.contains(p ++ "add_eos_token") and f.getBool(p ++ "add_eos_token") != false) return error.BadMetadata;
    if (f.kv.contains(p ++ "add_bos_token") and f.getBool(p ++ "add_bos_token") == null) return error.BadMetadata;
    // The host encodes a rendered chat without special tokens: the template writes the BOS a file asks for.
    const template = f.getString("tokenizer.chat_template") orelse return error.MissingMetadata;
    if (std.mem.indexOf(u8, template, "messages") == null) return error.BadMetadata;
    if (f.getBool(p ++ "add_bos_token") != false and std.mem.indexOf(u8, template, "bos_token") == null) return error.BadMetadata;

    const tokens = f.getArray(p ++ "tokens") orelse return error.MissingMetadata;
    const types = f.getArray(p ++ "token_type") orelse return error.MissingMetadata;
    const merges = f.getArray(p ++ "merges") orelse return error.MissingMetadata;
    if (tokens.elem_type != .string or tokens.len != VOCAB) return error.BadMetadata;
    if ((types.elem_type != .i32 and types.elem_type != .u32) or types.len != VOCAB) return error.BadMetadata;
    if (merges.elem_type != .string or merges.len == 0) return error.BadMetadata;
    for (0..VOCAB) |i| switch (types.int(i)) {
        NORMAL, CONTROL, USER_DEFINED, UNUSED => {},
        else => return error.BadMetadata,
    };
    if (f.kv.contains(p ++ "padding_token_id")) {
        const pad = try arch.u32Key(f, p ++ "padding_token_id");
        if (pad >= VOCAB or types.int(pad) != CONTROL) return error.BadMetadata;
    }

    const allocator = f.arena.child_allocator;
    var ids: std.StringHashMapUnmanaged(u32) = .empty;
    defer ids.deinit(allocator);
    try ids.ensureTotalCapacity(allocator, VOCAB);
    var it = tokens.strings();
    var id: u32 = 0;
    while (it.next()) |token| : (id += 1)
        if (token.len == 0 or ids.fetchPutAssumeCapacity(token, id) != null) return error.BadMetadata;
    for (control_tokens) |want| if (ids.get(want[1]) != want[0] or types.int(want[0]) != CONTROL) return error.BadMetadata;
    for (0..256) |byte| {
        var buf: [4]u8 = undefined;
        if (!ids.contains(byteToken(@intCast(byte), &buf))) return error.BadMetadata;
    }
    // Each merge joins two tokens into a third.
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(allocator);
    it = merges.strings();
    while (it.next()) |merge| {
        const space = std.mem.indexOfScalar(u8, merge, ' ') orelse return error.BadMetadata;
        const left, const right = .{ merge[0..space], merge[space + 1 ..] };
        if (std.mem.indexOfScalar(u8, right, ' ') != null or !ids.contains(left) or !ids.contains(right)) return error.BadMetadata;
        joined.clearRetainingCapacity();
        try joined.print(allocator, "{s}{s}", .{ left, right });
        if (!ids.contains(joined.items)) return error.BadMetadata;
    }
}

/// llama.cpp's token types a byte-level vocabulary holds.
const NORMAL = 1;
const CONTROL = 3;
const USER_DEFINED = 4;
const UNUSED = 5;

/// GPT-2's spelling of a byte: a printable one is itself, any other the next code point from 256.
fn byteToken(byte: u8, buf: *[4]u8) []const u8 {
    const cp: u21 = switch (byte) {
        0...' ' => 256 + @as(u21, byte),
        0x7F...0xA0 => 256 + 33 + @as(u21, byte - 0x7F),
        0xAD => 256 + 33 + 34,
        else => byte,
    };
    return buf[0 .. std.unicode.utf8Encode(cp, buf) catch unreachable];
}

/// The types Splash reads a tensor of each role in.
const Role = enum {
    /// A quantized matrix or a half float, never F32.
    matrix,
    /// F32, kept.
    exact,
    /// A float rounded to BF16.
    float,
    any,
    /// The router's rows are kept or quantized, never F16.
    router,
    /// A projector's matrix: a float, or Q8_0 alone.
    tower,

    fn reads(self: Role, ty: GgmlType) bool {
        const half = ty == .f16 or ty == .bf16;
        return switch (self) {
            .matrix => ty.supported() and ty != .f32,
            .exact => ty == .f32,
            .float => half or ty == .f32,
            .any => ty.supported(),
            .router => ty.supported() and ty != .f16,
            .tower => half or ty == .f32 or ty == .q8_0,
        };
    }
};

/// A tensor's name in its block (or in the file), its role, and its shape in ggml order.
const Want = struct { []const u8, Role, []const u64 };

const file_tensors = [_]Want{
    .{ "token_embd.weight", .matrix, &.{ 3072, VOCAB } },
    .{ "output.weight", .matrix, &.{ 3072, VOCAB } },
    .{ "output_norm.weight", .float, &.{3072} },
    .{ "hc_head_read.weight", .exact, &.{3} },
};
const mixer_tensors = [_]Want{
    .{ "attn_norm.weight", .float, &.{3072} },
    .{ "hc_attn_read.weight", .exact, &.{3} },
    .{ "hc_attn_mix.weight", .float, &.{ 3, 3 } },
    .{ "hc_attn_write.weight", .float, &.{3} },
};
const attention_tensors = [_]Want{
    .{ "attn_q.weight", .matrix, &.{ 3072, 4096 } },
    .{ "attn_k.weight", .matrix, &.{ 3072, 256 } },
    .{ "attn_v.weight", .matrix, &.{ 3072, 256 } },
    .{ "attn_output.weight", .matrix, &.{ 4096, 3072 } },
    .{ "indexer.q_norm.weight", .float, &.{3072} },
    .{ "indexer.q_norm.bias", .float, &.{3072} },
    .{ "indexer.k_norm.weight", .float, &.{128} },
    .{ "indexer.k_norm.bias", .float, &.{128} },
    .{ "indexer.attn_q_b.weight", .any, &.{ 3072, 512 } },
    .{ "indexer.attn_k.weight", .any, &.{ 3072, 128 } },
    .{ "indexer.proj.weight", .any, &.{ 3072, 4 } },
};
const linear_tensors = [_]Want{
    .{ "attn_q.weight", .matrix, &.{ 3072, 3072 } },
    .{ "attn_k.weight", .matrix, &.{ 3072, 9216 } },
    .{ "attn_v.weight", .matrix, &.{ 3072, 4608 } },
    .{ "attn_gate.weight", .matrix, &.{ 3072, 1536 } },
    .{ "attn_output.weight", .matrix, &.{ 1536, 3072 } },
    .{ "ssm_alpha.weight", .any, &.{ 3072, 24 } },
    .{ "ssm_beta.weight", .any, &.{ 3072, 72 } },
    .{ "ssm_conv1d.weight", .float, &.{ 4, 16896 } },
    .{ "ssm_a.weight", .exact, &.{24} },
    .{ "ssm_dt.bias", .exact, &.{24} },
    .{ "ssm_norm.weight", .float, &.{1536} },
};
const ffn_tensors = [_]Want{
    .{ "ffn_norm.weight", .float, &.{3072} },
    .{ "hc_ffn_read.weight", .exact, &.{3} },
    .{ "hc_ffn_mix.weight", .float, &.{ 3, 3 } },
    .{ "hc_ffn_write.weight", .float, &.{3} },
};
const dense_tensors = [_]Want{
    .{ "ffn_up.weight", .matrix, &.{ 3072, 12288 } },
    .{ "ffn_down.weight", .matrix, &.{ 12288, 3072 } },
};
const mixture_tensors = [_]Want{
    .{ "ffn_up_shexp.weight", .matrix, &.{ 3072, 4096 } },
    .{ "ffn_down_shexp.weight", .matrix, &.{ 4096, 3072 } },
    .{ "ffn_up_exps.weight", .matrix, &.{ 768, 4096, 512 } },
    .{ "ffn_down_exps.weight", .matrix, &.{ 4096, 768, 512 } },
    .{ "ffn_latent_down.weight", .matrix, &.{ 3072, 768 } },
    .{ "ffn_latent_up.weight", .matrix, &.{ 768, 3072 } },
    .{ "ffn_gate_inp.weight", .router, &.{ 3072, 512 } },
    .{ "exp_probs_b.bias", .exact, &.{512} },
    .{ "ffn_pre_exp_norm.weight", .float, &.{3072} },
    .{ "ffn_routed_norm.weight", .float, &.{768} },
    .{ "hc_moe_read.weight", .exact, &.{3} },
};

fn layerTables(layer: usize) [4][]const Want {
    const ffn = has(DENSE | MIXTURE, layer);
    return .{
        &mixer_tensors,
        if (has(ATTENTION, layer)) &attention_tensors else &linear_tensors,
        if (ffn) &ffn_tensors else &.{},
        if (!ffn) &.{} else if (has(MIXTURE, layer)) &mixture_tensors else &dense_tensors,
    };
}

/// Every tensor of the 40 layers in its shape and a type Splash reads, and none it would leave unread; the MTP blocks'
/// (`LAYERS` to `blocks`) are the file's own, in any type.
fn expectTensors(f: *const gguf.File, blocks: u32) !void {
    var found: usize = 0;
    try expectTable(f, "", &file_tensors, &found);
    for (0..LAYERS) |layer| {
        var buf: [16]u8 = undefined;
        const prefix = std.fmt.bufPrint(&buf, "blk.{d}.", .{layer}) catch unreachable;
        for (layerTables(layer)) |table| try expectTable(f, prefix, table, &found);
    }
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        if (!t.ty.supported()) return error.BadMetadata;
        const mtp = if (arch.splitLayer(name, blocks)) |at| at.layer >= LAYERS else false;
        if (mtp or isScale(f, name, t)) found += 1;
    }
    if (found != f.tensors.count()) return error.BadMetadata;
}

/// Whether `name` holds the F32 scale of a weight Splash reads it with, one value or one per expert: `.scale` of an
/// experts tensor or an NVFP4 one, `.input_scale` of an NVFP4 one.
fn isScale(f: *const gguf.File, name: []const u8, t: gguf.Tensor) bool {
    const input = std.mem.endsWith(u8, name, ".input_scale");
    if (!input and !std.mem.endsWith(u8, name, ".scale")) return false;
    const stem = name[0..std.mem.lastIndexOfScalar(u8, name, '.').?];
    var buf: [64]u8 = undefined;
    const weight = f.tensors.get(std.fmt.bufPrint(&buf, "{s}.weight", .{stem}) catch return false) orelse return false;
    const experts = std.mem.endsWith(u8, stem, "_exps");
    if (weight.ty != .nvfp4 and (input or !experts)) return false;
    return t.ty == .f32 and t.elems() == @as(u64, if (experts) 512 else 1);
}

fn expectTable(f: *const gguf.File, prefix: []const u8, table: []const Want, found: *usize) !void {
    for (table) |want| {
        const leaf, const role, const dims = want;
        var buf: [64]u8 = undefined;
        const t = f.tensors.get(std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, leaf }) catch unreachable) orelse return error.MissingMetadata;
        var shape: [4]u64 = @splat(1);
        @memcpy(shape[0..dims.len], dims);
        if (!std.mem.eql(u64, &shape, &t.dims) or !role.reads(t.ty)) return error.BadMetadata;
    }
    found.* += table.len;
}

const TOWER_BLOCKS = 30;
const image_mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
const image_std = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };
/// The text model's own row for a row break, which a projector may repeat.
const break_row = "v.token_embd.img_break";

const tower_tensors = [_]Want{
    .{ "v.patch_embd.weight", .float, &.{ 14, 14, 3, 2048 } },
    .{ "v.pre_ln.weight", .float, &.{2048} },
    .{ "mm.input_norm.weight", .float, &.{2048} },
    .{ "mm.patch_merger.weight", .tower, &.{ 8192, 2048 } },
    .{ "mm.1.weight", .tower, &.{ 2048, 3072 } },
    .{ "mm.2.weight", .tower, &.{ 3072, 3072 } },
};
const tower_block = [_]Want{
    .{ "ln1.weight", .float, &.{2048} },
    .{ "attn_q.weight", .tower, &.{ 2048, 2048 } },
    .{ "attn_k.weight", .tower, &.{ 2048, 2048 } },
    .{ "attn_v.weight", .tower, &.{ 2048, 2048 } },
    .{ "attn_out.weight", .tower, &.{ 2048, 2048 } },
    .{ "ln2.weight", .float, &.{2048} },
    .{ "ffn_gate.weight", .tower, &.{ 2048, 6144 } },
    .{ "ffn_up.weight", .tower, &.{ 2048, 6144 } },
    .{ "ffn_down.weight", .tower, &.{ 6144, 2048 } },
};

/// Whether `f` is this model's Pixtral projector, by what Splash's loader reads of it.
pub fn checkTower(f: *const gguf.File) !void {
    if (f.version != 3) return error.BadMetadata;
    for ([_][2][]const u8{ .{ "general.architecture", "clip" }, .{ "clip.projector_type", "pixtral" } }) |want| {
        const got = f.getString(want[0]) orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, got, want[1])) return error.BadMetadata;
    }
    if (f.getBool("clip.use_silu") != true) return error.BadMetadata;
    if (f.kv.contains("clip.rope.freq_base")) try expectFloats(f, "clip.rope.", &.{.{ "freq_base", 10000 }});
    try expectInts(f, "clip.vision.", &.{
        .{ "projection_dim", 3072 },
        .{ "image_size", 1540 },
        .{ "patch_size", 14 },
        .{ "embedding_length", 2048 },
        .{ "feed_forward_length", 6144 },
        .{ "block_count", TOWER_BLOCKS },
        .{ "attention.head_count", 16 },
        .{ "spatial_merge_size", 2 },
    });
    try expectFloats(f, "clip.vision.", &.{.{ "attention.layer_norm_epsilon", 1e-5 }});
    for ([_][]const u8{ "clip.vision.image_mean", "clip.vision.image_std" }, [_][3]f32{ image_mean, image_std }) |key, want| {
        const arr = f.getArray(key) orelse return error.MissingMetadata;
        if (arr.elem_type != .f32 or arr.len != want.len) return error.BadMetadata;
        for (want, 0..) |v, i| if (@as(f32, @floatCast(arr.float(i))) != v) return error.BadMetadata;
    }
    var found: usize = @intFromBool(f.tensors.contains(break_row));
    try expectTable(f, "", &tower_tensors, &found);
    for (0..TOWER_BLOCKS) |i| {
        var buf: [16]u8 = undefined;
        try expectTable(f, std.fmt.bufPrint(&buf, "v.blk.{d}.", .{i}) catch unreachable, &tower_block, &found);
    }
    if (found != f.tensors.count()) return error.BadMetadata;
}

/// The config.json of mistralai's checkpoint, as far as Splash and the host read it; `tower`: with the vision keys of a
/// projector `checkTower` passes.
pub fn configJson(allocator: std.mem.Allocator, hp: Hparams, tower: bool) ![]u8 {
    var pattern: [2 * LAYERS]u8 = undefined;
    var n: usize = 0;
    for (0..LAYERS) |i| {
        pattern[n] = if (has(ATTENTION, i)) '*' else 'M';
        n += 1;
        if (!has(DENSE | MIXTURE, i)) continue;
        pattern[n] = if (has(MIXTURE, i)) 'E' else '-';
        n += 1;
    }
    const vision =
        \\"vision_config":{"model_type":"pixtral","num_hidden_layers":30,"hidden_size":2048,"num_attention_heads":16,
        \\"intermediate_size":6144,"patch_size":14,"image_size":1540,"rope_theta":10000.0,"hidden_act":"silu",
        \\"rms_norm_eps":1e-5},"spatial_merge_size":2,"projector_gelu_tanh_approximate":true,
        \\"add_pre_mm_projector_layer_norm":true,"adapter_bias":false,"image_token_index":10,
        \\"image_break_token_id":12,"image_end_token_id":13,
        \\
    ;
    return std.fmt.allocPrint(allocator,
        \\{{"architectures":["MistralLarge5ForConditionalGeneration"],"model_type":"mistral_large5",
        \\"bos_token_id":{[bos]d},"eos_token_id":{[eos]d},"quantization":{{"group_size":32,"mode":"gguf"}},{[vision]s}
        \\"text_config":{{"model_type":"mistral_large5","vocab_size":{[vocab]d},"hidden_size":3072,
        \\"num_hidden_layers":{[layers]d},"num_attention_heads":16,"num_key_value_heads":1,"head_dim":256,
        \\"v_head_dim":256,"intermediate_size":12288,"rms_norm_eps":1e-5,"max_position_embeddings":{[ctx_len]d},
        \\"tie_word_embeddings":false,"hybrid_layer_pattern":"{[pattern]s}","num_residual_streams":3,
        \\"linear_num_key_heads":24,"linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,
        \\"num_experts":512,"n_routed_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":4096,
        \\"moe_latent_size":768,"n_shared_experts":1,"routed_scaling_factor":3.16,"router_bias_space":"score",
        \\"scoring_func":"sigmoid","norm_topk_prob":true,"index_topk":2048,"index_n_heads":4,"index_head_dim":128,
        \\"indexer_norm_eps":1e-6,"bos_token_id":{[bos]d},"eos_token_id":{[eos]d}}}}}
    , .{
        .bos = hp.bos,
        .eos = hp.eos,
        .vision = if (tower) vision else "",
        .vocab = VOCAB,
        .layers = LAYERS,
        .ctx_len = hp.ctx_len,
        .pattern = pattern[0..n],
    });
}

// ── tests ──

const testing = std.testing;

/// A Nano header in memory, whole: the metadata, a vocabulary with the special tokens in place, and every tensor's
/// name, shape and type with no weights behind it.
pub fn testFile(allocator: std.mem.Allocator, ctx_len: u32) !gguf.File {
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(allocator), .version = 3 };
    errdefer f.deinit();
    const a = f.arena.allocator();
    const p = arch_name ++ ".";
    for ([_]struct { []const u8, []const u8 }{
        .{ "general.architecture", arch_name },
        .{ "general.name", "NemoChonk Nano 95B A7B Preview GSQ-RCO" },
        .{ p ++ "router_bias_space", "score" },
        .{ "tokenizer.ggml.model", "gpt2" },
        .{ "tokenizer.ggml.pre", "tekken-num3" },
        .{ "tokenizer.chat_template", "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST]{{ m.content }}[/INST]{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}" },
    }) |kv| try f.kv.put(a, kv[0], .{ .string = kv[1] });
    for ([_]struct { []const u8, u64 }{
        .{ "block_count", LAYERS },
        .{ "context_length", ctx_len },
        .{ "vocab_size", VOCAB },
        .{ "embedding_length", 3072 },
        .{ "attention.head_count", 16 },
        .{ "attention.key_length", 256 },
        .{ "attention.value_length", 256 },
        .{ "attention.indexer.head_count", 4 },
        .{ "attention.indexer.key_length", 128 },
        .{ "attention.indexer.top_k", 2048 },
        .{ "ssm.conv_kernel", 4 },
        .{ "ssm.group_count", 24 },
        .{ "ssm.time_step_rank", 24 },
        .{ "ssm.state_size", 128 },
        .{ "ssm.inner_size", 1536 },
        .{ "hyper_connection.count", 3 },
        .{ "expert_count", 512 },
        .{ "expert_used_count", 10 },
        .{ "expert_shared_count", 1 },
        .{ "expert_gating_func", 2 },
        .{ "moe_latent_size", 768 },
    }) |kv| try f.kv.put(a, try std.mem.concat(a, u8, &.{ p, kv[0] }), .{ .uint = kv[1] });
    for ([_]struct { []const u8, f32 }{
        .{ "attention.layer_norm_rms_epsilon", 1e-5 },
        .{ "attention.layer_norm_epsilon", 1e-6 },
        .{ "expert_weights_scale", 3.16 },
    }) |kv| try f.kv.put(a, try std.mem.concat(a, u8, &.{ p, kv[0] }), .{ .float = kv[1] });
    try f.kv.put(a, p ++ "expert_weights_norm", .{ .bool = true });
    try f.kv.put(a, "tokenizer.ggml.add_bos_token", .{ .bool = true });
    try f.kv.put(a, "tokenizer.ggml.bos_token_id", .{ .uint = 1 });
    try f.kv.put(a, "tokenizer.ggml.eos_token_id", .{ .uint = 2 });
    try f.kv.put(a, "general.sampling.temp", .{ .float = 1 });
    for ([_]struct { []const u8, u32, u64 }{
        .{ "attention.head_count_kv", 1, ATTENTION },
        .{ "feed_forward_length", 12288, DENSE },
        .{ "expert_feed_forward_length", 4096, MIXTURE },
    }) |kv| {
        const sizes = try a.alloc(u32, LAYERS);
        for (sizes, 0..) |*s, i| s.* = if (has(kv[2], i)) kv[1] else 0;
        try f.kv.put(a, try std.mem.concat(a, u8, &.{ p, kv[0] }), .{ .array = .{ .elem_type = .u32, .len = LAYERS, .bytes = std.mem.sliceAsBytes(sizes) } });
    }
    try testVocab(&f);

    for (file_tensors) |want| try testTensor(&f, "", want);
    for (0..LAYERS) |layer| {
        const prefix = try std.fmt.allocPrint(a, "blk.{d}.", .{layer});
        for (layerTables(layer)) |table| for (table) |want| try testTensor(&f, prefix, want);
    }
    // The two IQ2_XXS tensors of the GSQ-RCO IQ3_S file.
    f.tensors.getPtr("blk.4.ffn_up_exps.weight").?.ty = .iq2_xxs;
    f.tensors.getPtr("blk.38.attn_k.weight").?.ty = .iq2_xxs;
    return f;
}

/// Mistral's control tokens at their ids, every byte from 1000 on, then a few words; the rest are fillers.
fn testVocab(f: *gguf.File) !void {
    const a = f.arena.allocator();
    const tokens = try a.alloc([]const u8, VOCAB);
    const types = try a.alloc(i32, VOCAB);
    @memset(types, 1);
    for (tokens, 0..) |*t, i| t.* = try std.fmt.allocPrint(a, "<filler {d}>", .{i});
    for ([_]struct { u32, []const u8 }{
        .{ 0, "<unk>" },     .{ 1, "<s>" },    .{ 2, "</s>" },         .{ 3, "[INST]" },     .{ 4, "[/INST]" }, .{ 9, "[TOOL_CALLS]" },
        .{ 10, "[IMG]" },    .{ 11, "<pad>" }, .{ 12, "[IMG_BREAK]" }, .{ 13, "[IMG_END]" }, .{ 32, "[ARGS]" }, .{ 34, "[THINK]" },
        .{ 35, "[/THINK]" },
    }) |t| {
        tokens[t[0]] = t[1];
        types[t[0]] = 3;
    }
    // GPT-2's byte alphabet: a printable byte is itself, any other the next code point from 256.
    var next: u21 = 256;
    for (0..256) |b| {
        const printable = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or b >= 0xAE;
        const cp: u21 = if (printable) @intCast(b) else next;
        if (!printable) next += 1;
        const buf = try a.alloc(u8, 4);
        tokens[1000 + b] = buf[0..try std.unicode.utf8Encode(cp, buf)];
    }
    for ([_][]const u8{ "don", "'t", "12", "345", "123", "45", "34" }, 1256..) |t, id| tokens[id] = t;
    try f.kv.put(a, "tokenizer.ggml.tokens", .{ .array = try testStrings(a, tokens) });
    try f.kv.put(a, "tokenizer.ggml.token_type", .{ .array = .{ .elem_type = .i32, .len = VOCAB, .bytes = std.mem.sliceAsBytes(types) } });
    try f.kv.put(a, "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{ "1 2", "3 4", "34 5", "12 3", "4 5" }) });
}

/// `f`'s vocabulary with token `id` spelled `text`.
pub fn testTokens(f: *gguf.File, id: usize, text: []const u8) !gguf.Value {
    const a = f.arena.allocator();
    const tokens = try a.alloc([]const u8, VOCAB);
    var it = f.getArray("tokenizer.ggml.tokens").?.strings();
    for (tokens) |*t| t.* = it.next().?;
    tokens[id] = text;
    return .{ .array = try testStrings(a, tokens) };
}

/// `f`'s token types with `id`'s set to `kind`.
fn testTypes(f: *gguf.File, id: usize, kind: i32) !gguf.Value {
    const types = f.getArray("tokenizer.ggml.token_type").?;
    const bytes = try f.arena.allocator().dupe(u8, types.bytes);
    @memcpy(bytes[id * 4 ..][0..4], std.mem.asBytes(&kind));
    return .{ .array = .{ .elem_type = types.elem_type, .len = types.len, .bytes = bytes } };
}

fn testStrings(a: std.mem.Allocator, items: []const []const u8) !gguf.Array {
    var bytes: std.ArrayList(u8) = .empty;
    for (items) |s| {
        try bytes.appendSlice(a, &std.mem.toBytes(@as(u64, s.len)));
        try bytes.appendSlice(a, s);
    }
    return .{ .elem_type = .string, .len = items.len, .bytes = bytes.items };
}

fn testTensor(f: *gguf.File, prefix: []const u8, want: Want) !void {
    const leaf, const role, const dims = want;
    const a = f.arena.allocator();
    var t: gguf.Tensor = .{ .dims = @splat(1), .n_dims = @intCast(dims.len), .ty = switch (role) {
        .matrix => .iq3_s,
        .tower => .bf16,
        else => .f32,
    }, .data = &.{} };
    @memcpy(t.dims[0..dims.len], dims);
    try f.tensors.put(a, try std.mem.concat(a, u8, &.{ prefix, leaf }), t);
}

/// The Pixtral projector of the same release, named `name`.
pub fn testTower(allocator: std.mem.Allocator, name: []const u8) !gguf.File {
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(allocator), .version = 3 };
    errdefer f.deinit();
    const a = f.arena.allocator();
    try f.kv.put(a, "general.architecture", .{ .string = "clip" });
    try f.kv.put(a, "general.name", .{ .string = try a.dupe(u8, name) });
    try f.kv.put(a, "clip.projector_type", .{ .string = "pixtral" });
    try f.kv.put(a, "clip.use_silu", .{ .bool = true });
    try f.kv.put(a, "clip.rope.freq_base", .{ .float = 10000 });
    for ([_]struct { []const u8, u64 }{
        .{ "clip.vision.projection_dim", 3072 },      .{ "clip.vision.image_size", 1540 },
        .{ "clip.vision.patch_size", 14 },            .{ "clip.vision.embedding_length", 2048 },
        .{ "clip.vision.feed_forward_length", 6144 }, .{ "clip.vision.block_count", TOWER_BLOCKS },
        .{ "clip.vision.attention.head_count", 16 },  .{ "clip.vision.spatial_merge_size", 2 },
    }) |kv| try f.kv.put(a, kv[0], .{ .uint = kv[1] });
    try f.kv.put(a, "clip.vision.attention.layer_norm_epsilon", .{ .float = @as(f32, 1e-5) });
    try f.kv.put(a, "clip.vision.image_mean", .{ .array = .{ .elem_type = .f32, .len = 3, .bytes = std.mem.asBytes(&image_mean) } });
    try f.kv.put(a, "clip.vision.image_std", .{ .array = .{ .elem_type = .f32, .len = 3, .bytes = std.mem.asBytes(&image_std) } });
    for (tower_tensors) |want| try testTensor(&f, "", want);
    for (0..TOWER_BLOCKS) |i| for (tower_block) |want| try testTensor(&f, try std.fmt.allocPrint(a, "v.blk.{d}.", .{i}), want);
    try testTensor(&f, "", .{ break_row, .exact, &.{3072} });
    return f;
}

test "a Nano header reads whole, with an MTP block's own sizes and tensors left out" {
    var f = try testFile(testing.allocator, 1_048_576);
    defer f.deinit();
    try testing.expectEqual(Hparams{ .ctx_len = 1_048_576, .bos = 1, .eos = 2 }, try Hparams.read(&f));
    try testing.expectEqual(@as(usize, 1048), f.tensors.count());

    const a = f.arena.allocator();
    try f.kv.put(a, "nemochonk.nextn_predict_layers", .{ .uint = 1 });
    try testing.expectError(error.BadMetadata, Hparams.read(&f));
    try f.kv.put(a, "nemochonk.block_count", .{ .uint = 41 });
    try testing.expectError(error.BadMetadata, Hparams.read(&f)); // the arrays still count 40
    for ([_][]const u8{ "attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length" }) |leaf| {
        const arr = &f.kv.getPtr(try std.mem.concat(a, u8, &.{ "nemochonk.", leaf })).?.array;
        arr.* = .{ .elem_type = .u32, .len = 41, .bytes = try std.mem.concat(a, u8, &.{ arr.bytes, &std.mem.toBytes(@as(u32, 7)) }) };
    }
    try testTensor(&f, "blk.40.", .{ "nextn.eh_proj.weight", .any, &.{ 6144, 3072 } });
    _ = try Hparams.read(&f);
    // Splash's reader knows every type in the directory or refuses the file, a tensor it skips too.
    f.tensors.getPtr("blk.40.nextn.eh_proj.weight").?.ty = @fromBackingInt(@intCast(142));
    try testing.expectError(error.BadMetadata, Hparams.read(&f));
}

test "a header Splash refuses is refused here: any metadata, shape or type off the one layout" {
    var f = try testFile(testing.allocator, 1_048_576);
    defer f.deinit();
    const a = f.arena.allocator();
    const V = gguf.Value;
    for ([_]struct { []const u8, ?V }{
        .{ "nemochonk.expert_count", .{ .uint = 384 } }, // a pruned build
        .{ "nemochonk.expert_count", null },
        .{ "nemochonk.router_bias_space", null },
        .{ "nemochonk.router_bias_space", .{ .string = "logit" } },
        .{ "nemochonk.expert_gating_func", .{ .uint = 1 } },
        .{ "nemochonk.expert_weights_norm", .{ .bool = false } },
        .{ "nemochonk.expert_weights_scale", .{ .float = 1 } },
        .{ "nemochonk.ssm.decay_min", .{ .float = 0.5 } },
        .{ "nemochonk.block_count", .{ .uint = 39 } },
        .{ "nemochonk.vocab_size", .{ .uint = 131_072 } },
        .{ "nemochonk.context_length", null },
        .{ "nemochonk.attention.head_count_kv", .{ .uint = 1 } },
        .{ "nemochonk.feed_forward_length", f.kv.get("nemochonk.expert_feed_forward_length").? },
        // Another tokenizer under this model's name would encode every prompt wrong.
        .{ "tokenizer.ggml.model", .{ .string = "llama" } },
        .{ "tokenizer.ggml.model", null },
        .{ "tokenizer.ggml.pre", .{ .string = "qwen2" } },
        .{ "tokenizer.ggml.pre", .{ .string = "tekken" } },
        .{ "tokenizer.ggml.pre", null },
        .{ "tokenizer.ggml.bos_token_id", .{ .uint = 0 } },
        .{ "tokenizer.ggml.bos_token_id", null },
        .{ "tokenizer.ggml.padding_token_id", .{ .uint = 1000 } }, // no control token
        .{ "tokenizer.ggml.padding_token_id", .{ .uint = VOCAB } },
        .{ "tokenizer.ggml.add_eos_token", .{ .bool = true } },
        .{ "tokenizer.ggml.add_eos_token", .{ .uint = 0 } },
        .{ "tokenizer.ggml.add_bos_token", .{ .uint = 1 } },
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 10, "[IMG_END]x") },
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 34, "[REASON]") },
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 1000 + 'q', "no q") }, // a byte with no token
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 1000 + 0xAD, "no soft hyphen") },
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 5000, "") },
        .{ "tokenizer.ggml.tokens", try testTokens(&f, 5000, "<filler 5001>") },
        .{ "tokenizer.ggml.token_type", try testTypes(&f, 5000, 6) },
        .{ "tokenizer.ggml.token_type", try testTypes(&f, 12, 1) },
        .{ "tokenizer.ggml.merges", null },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{}) } },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{"unsplit"}) } },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{ "1 2", "3 4 5" }) } },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{"1 2 "}) } },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{"1 zz"}) } },
        .{ "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{"1 9"}) } }, // "19" is no token
        .{ "tokenizer.ggml.tokens", .{ .array = try testStrings(a, &.{"a"}) } },
        .{ "tokenizer.ggml.token_type", null },
        .{ "tokenizer.ggml.eos_token_id", .{ .uint = 11 } },
        .{ "tokenizer.chat_template", null },
        .{ "tokenizer.chat_template", .{ .string = "{{ messages }}" } }, // no BOS
    }) |c| {
        const saved = f.kv.get(c[0]);
        if (c[1]) |v| try f.kv.put(a, c[0], v) else _ = f.kv.remove(c[0]);
        testing.expect(if (Hparams.read(&f)) |_| false else |_| true) catch |e| {
            std.debug.print("read a file with another {s}\n", .{c[0]});
            return e;
        };
        if (saved) |v| try f.kv.put(a, c[0], v) else _ = f.kv.remove(c[0]);
    }
    const T = gguf.Tensor;
    for ([_]struct { []const u8, ?T }{
        .{ "blk.4.ffn_up_exps.weight", null },
        .{ "blk.4.ffn_down_exps.weight", .{ .dims = .{ 4096, 768, 384, 1 }, .n_dims = 3, .ty = .iq3_s, .data = &.{} } },
        .{ "blk.4.exp_probs_b.bias", .{ .dims = .{ 512, 1, 1, 1 }, .n_dims = 1, .ty = .bf16, .data = &.{} } },
        .{ "blk.4.ffn_gate_inp.weight", .{ .dims = .{ 3072, 512, 1, 1 }, .n_dims = 2, .ty = .f16, .data = &.{} } },
        .{ "blk.4.attn_q.weight", .{ .dims = .{ 3072, 3072, 1, 1 }, .n_dims = 2, .ty = .f32, .data = &.{} } },
        .{ "blk.4.attn_q.weight", .{ .dims = .{ 3072, 3072, 1, 1 }, .n_dims = 2, .ty = @fromBackingInt(@intCast(142)), .data = &.{} } },
        .{ "blk.4.attn_norm.weight", .{ .dims = .{ 3072, 1, 1, 1 }, .n_dims = 1, .ty = .q8_0, .data = &.{} } },
        .{ "blk.4.attn_norm.bias", .{ .dims = .{ 3072, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} } },
        .{ "blk.40.attn_norm.weight", .{ .dims = .{ 3072, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} } },
    }) |c| {
        const saved = f.tensors.get(c[0]);
        if (c[1]) |t| try f.tensors.put(a, c[0], t) else _ = f.tensors.swapRemove(c[0]);
        testing.expect(if (Hparams.read(&f)) |_| false else |_| true) catch |e| {
            std.debug.print("read a file with another {s}\n", .{c[0]});
            return e;
        };
        if (saved) |t| try f.tensors.put(a, c[0], t) else _ = f.tensors.swapRemove(c[0]);
    }
    // Two control tokens in each other's place are both still there.
    const saved = f.kv.get("tokenizer.ggml.tokens").?;
    try f.kv.put(a, "tokenizer.ggml.tokens", try testTokens(&f, 13, "[IMG]"));
    try f.kv.put(a, "tokenizer.ggml.tokens", try testTokens(&f, 10, "[IMG_END]"));
    try testing.expectError(error.BadMetadata, Hparams.read(&f));
    try f.kv.put(a, "tokenizer.ggml.tokens", saved);
    // What Splash takes besides: no BOS of the header's own, unused and user-defined tokens, a padding token.
    try f.kv.put(a, "tokenizer.ggml.add_bos_token", .{ .bool = false });
    try f.kv.put(a, "tokenizer.ggml.add_eos_token", .{ .bool = false });
    try f.kv.put(a, "tokenizer.ggml.padding_token_id", .{ .uint = 11 });
    try f.kv.put(a, "tokenizer.ggml.token_type", try testTypes(&f, 5000, 4));
    try f.kv.put(a, "tokenizer.ggml.token_type", try testTypes(&f, 5001, 5));
    // Mistral's longest tokens are runs of one character.
    const run: [2048]u8 = @splat('=');
    try f.kv.put(a, "tokenizer.ggml.tokens", try testTokens(&f, 5002, run[0..1024]));
    try f.kv.put(a, "tokenizer.ggml.tokens", try testTokens(&f, 5003, &run));
    try f.kv.put(a, "tokenizer.ggml.merges", .{ .array = try testStrings(a, &.{ "1 2", run[0..1024] ++ " " ++ run[0..1024] }) });
    _ = try Hparams.read(&f);
    f.version = 2;
    try testing.expectError(error.BadMetadata, Hparams.read(&f));
}

test "a weight's scale is read with its weight: one F32, or one per expert; any other is a tensor Splash leaves unread" {
    var f = try testFile(testing.allocator, 1_048_576);
    defer f.deinit();
    const a = f.arena.allocator();
    for ([_][]const u8{ "blk.4.ffn_up_exps.weight", "blk.4.attn_q.weight" }) |name| f.tensors.getPtr(name).?.ty = .nvfp4;
    const Scale = struct { name: []const u8, ty: GgmlType = .f32, n: u64, ok: bool };
    for ([_]Scale{
        .{ .name = "blk.4.ffn_up_exps.scale", .n = 512, .ok = true },
        .{ .name = "blk.4.ffn_up_exps.input_scale", .n = 512, .ok = true },
        .{ .name = "blk.5.ffn_down_exps.scale", .n = 512, .ok = true }, // whatever the experts' type
        .{ .name = "blk.4.attn_q.scale", .n = 1, .ok = true },
        .{ .name = "blk.4.attn_q.input_scale", .n = 1, .ok = true },
        .{ .name = "blk.4.ffn_up_exps.scale", .n = 1, .ok = false },
        .{ .name = "blk.4.ffn_up_exps.scale", .n = 384, .ok = false },
        .{ .name = "blk.4.ffn_up_exps.scale", .ty = .f16, .n = 512, .ok = false },
        .{ .name = "blk.5.ffn_down_exps.input_scale", .n = 512, .ok = false },
        .{ .name = "blk.4.attn_q.scale", .n = 512, .ok = false },
        .{ .name = "blk.4.attn_q.scale", .ty = .bf16, .n = 1, .ok = false },
        .{ .name = "blk.4.attn_k.scale", .n = 1, .ok = false }, // its weight is IQ3_S
        .{ .name = "unused.scale", .n = 1, .ok = false },
        .{ .name = "blk.4.attn_q.weight.scale", .n = 1, .ok = false },
        .{ .name = "scale", .n = 1, .ok = false },
    }) |c| {
        try f.tensors.put(a, c.name, .{ .dims = .{ c.n, 1, 1, 1 }, .n_dims = 1, .ty = c.ty, .data = &.{} });
        errdefer std.debug.print("{s} of {d}\n", .{ c.name, c.n });
        if (c.ok) _ = try Hparams.read(&f) else try testing.expectError(error.BadMetadata, Hparams.read(&f));
        _ = f.tensors.swapRemove(c.name);
    }
}

test "a projector is this model's Pixtral tower or none: another tower, an extra bias, a missing weight, a Q4 matrix" {
    var f = try testTower(testing.allocator, "Nano");
    defer f.deinit();
    const a = f.arena.allocator();
    try checkTower(&f);
    try testing.expectEqual(@as(usize, 277), f.tensors.count());
    f.tensors.getPtr("mm.1.weight").?.ty = .q8_0;
    try checkTower(&f);
    // Both are optional.
    _ = f.kv.remove("clip.rope.freq_base");
    _ = f.tensors.swapRemove(break_row);
    try checkTower(&f);

    const V = gguf.Value;
    for ([_]struct { []const u8, ?V }{
        .{ "general.architecture", .{ .string = "llama" } },
        .{ "clip.projector_type", .{ .string = "qwen3vl_merger" } },
        .{ "clip.use_silu", null },
        .{ "clip.rope.freq_base", .{ .float = 1e6 } },
        .{ "clip.vision.projection_dim", .{ .uint = 5120 } },
        .{ "clip.vision.block_count", .{ .uint = 24 } },
        .{ "clip.vision.spatial_merge_size", null },
        .{ "clip.vision.image_std", f.kv.get("clip.vision.image_mean").? },
    }) |c| {
        const saved = f.kv.get(c[0]);
        if (c[1]) |v| try f.kv.put(a, c[0], v) else _ = f.kv.remove(c[0]);
        try testing.expect(if (checkTower(&f)) |_| false else |_| true);
        if (saved) |v| try f.kv.put(a, c[0], v) else _ = f.kv.remove(c[0]);
    }
    const T = gguf.Tensor;
    for ([_]struct { []const u8, ?T }{
        .{ "v.blk.29.ln2.weight", null },
        .{ "mm.1.bias", .{ .dims = .{ 3072, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} } },
        .{ "mm.patch_merger.weight", .{ .dims = .{ 4096, 2048, 1, 1 }, .n_dims = 2, .ty = .bf16, .data = &.{} } },
        .{ "v.blk.0.attn_q.weight", .{ .dims = .{ 2048, 2048, 1, 1 }, .n_dims = 2, .ty = .q4_k, .data = &.{} } },
        .{ "v.patch_embd.weight", .{ .dims = .{ 14, 14, 3, 2048 }, .n_dims = 4, .ty = .q8_0, .data = &.{} } },
    }) |c| {
        const saved = f.tensors.get(c[0]);
        if (c[1]) |t| try f.tensors.put(a, c[0], t) else _ = f.tensors.swapRemove(c[0]);
        try testing.expect(if (checkTower(&f)) |_| false else |_| true);
        if (saved) |t| try f.tensors.put(a, c[0], t) else _ = f.tensors.swapRemove(c[0]);
    }
    try checkTower(&f);
}

test "configJson: the checkpoint's nested config, its vision keys only with a tower" {
    const a = testing.allocator;
    for ([_]bool{ false, true }) |tower| {
        const json = try configJson(a, .{ .ctx_len = 1_048_576, .bos = 1, .eos = 2 }, tower);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const text = root.get("text_config").?.object;
        try testing.expectEqualStrings("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", text.get("hybrid_layer_pattern").?.string);
        try testing.expectEqual(@as(i64, 1_048_576), text.get("max_position_embeddings").?.integer);
        try testing.expectEqual(tower, root.contains("vision_config"));
        try testing.expectEqual(tower, root.contains("image_token_index"));
        // Splash compares this one as a double: the f32 a header holds would not be 1e-5.
        if (tower) try testing.expectEqual(@as(f64, 1e-5), root.get("vision_config").?.object.get("rms_norm_eps").?.float);
    }
}
