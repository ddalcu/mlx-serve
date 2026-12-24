//! Runtime (unfused) LoRA adapters for the image backends (FLUX.2 / Krea-2 / Qwen-Image 2.1).
//!
//! A LoRA safetensors file carries pairs `<module>.lora_A.weight` [r,in] /
//! `<module>.lora_B.weight` [out,r] (diffusers naming; `lora_down`/`lora_up`,
//! the dotted `lora.down`/`lora.up` variant, and a `.default.` PEFT-adapter
//! infix are all accepted). Its net scale is alpha/rank, declared either per
//! module as a scalar `<module>.alpha` tensor (kohya) or once for the whole
//! file in the safetensors `__metadata__` (`fileAlphaScale` — PEFT, kohya
//! training metadata, plain flat pairs), with 1.0 for a file that declares
//! neither. Adapters are NOT fused into the base
//! weights — each attached linear computes y = base(x) + Σᵢ scaleᵢ·(x@Aᵀᵢ)@Bᵀᵢ
//! at runtime, one term per attached adapter. That keeps quantized
//! checkpoints lossless (no dequant→requant round-trip) and makes detach a
//! pointer clear.
//!
//! `<module>` itself shows up in the wild under several different naming
//! conventions depending on which tool exported the LoRA: mlx-serve's own
//! runtime module names (diffusers-style for FLUX.2, native for Krea-2),
//! BFL/ComfyUI-style names (`double_blocks.N.img_attn.qkv`, `single_blocks.N.linear1`,
//! `img_in`, `time_in.in_layer`, …), and Kohya's flat `lora_unet_...`/
//! `lora_transformer_...` key scheme (dots replaced with underscores). Some
//! of those source tensors are also *fused* where mlx-serve's runtime is
//! *split* (BFL packs Q/K/V for a double-stream block into one `qkv` linear;
//! FLUX.2's own attention keeps them separate) — `ArchTable` maps every
//! accepted spelling onto mlx-serve's own canonical module key, splitting a
//! fused up-projection into thirds when required (mirrors mflux's
//! `LoraTransforms.split_q_up` for the very same tensors). The
//! down-projection is always shared, full-rank, across every target of a
//! fused split — a single adapter trained over the fused linear has one A
//! applied identically to q/k/v. (An earlier version tried to infer a rarer
//! "three independently-packed rank-r/3 adapters" case from the rank being
//! divisible by 3, but that has no real signal behind it — ordinary shared
//! ranks like 24/48/96 hit it too — and silently corrupted those adapters
//! instead of erroring, so it was removed.)
//!
//! Multiple adapters attach simultaneously via `Stack` (mirrors mflux's
//! `lora_paths`/`lora_scales`): each loaded `File` keeps its own module→Ref
//! mapping, `Stack.findAll` collects every file's `Ref` for a given module,
//! and `deltaSum` adds their deltas — the same "sum, don't merge" semantics
//! as mflux's `FusedLoRALinear`.
//!
//! A LoKr module (LyCORIS / PEFT `lokr_w1`, `lokr_w2` or `lokr_w2_a`/`_b`)
//! is the delta `kron(W1, W2)`, applied by `delta` without forming the product.
//! Its scale (`lokrEntry`): its `.alpha` as LyCORIS reads it, else its PEFT config's
//! `alpha / r`, else the file's alpha on a decomposed factor.
//! FLUX.2 and Krea 2 load one; every other arch refuses it by name.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");
const rht = @import("../quant/hadamard/rht.zig");
const row_split = @import("../blocks/dit/row_split.zig");

/// Non-owning adapter reference installed on a linear layer. `at`/`bt` are
/// pre-transposed so the hot path is two plain matmuls: bf16 for the image
/// backends; a text adapter (`textRef`) keeps them in its trunk's
/// activation dtype, `at` as a transposed view of contiguous `[r, in]` rows.
pub const Ref = struct {
    at: mlx.mlx_array, // [in, r]
    bt: mlx.mlx_array, // [r, out]
    scale: f32,
    /// A LoKr's W1ᵀ [q, p]: then `at`/`bt` are W2 [m, n] as W2ᵀ = at·bt, or `at` alone when `bt` is null. Only `delta`
    /// applies it: a caller that builds its own `Ref`s or reaches `addTo`/`stackRanks` refuses a LoKr at load.
    kron: mlx.mlx_array = .{ .ctx = null },
};

/// `w1*` and `w2` are a LoKr's factors; its `lokr_w2_b`/`lokr_w2_a` are W2's down/up, so they parse as `a`/`b`.
pub const Role = enum { a, b, alpha, w1, w1_a, w1_b, w2, tucker, dora };
/// `mlx_lm`: the key is mlx-lm's own (`lora_a` `[in, r]`, `lora_b` `[r, out]`), already in `Ref`'s orientation.
pub const KeyInfo = struct { module: []const u8, role: Role, flat: bool = false, mlx_lm: bool = false, lokr: bool = false };

/// The empty `Ref` a linear's runtime slot holds where no adapter is attached.
pub const no_ref: Ref = .{ .at = .{ .ctx = null }, .bt = .{ .ctx = null }, .scale = 0 };

/// Classify one safetensors key: strip a wrapper prefix and a matrix-role
/// suffix, and report which flavor of prefix was stripped.
///
/// Dotted wrapper prefixes (`base_model.model.`, `transformer.`,
/// `diffusion_model.`) leave a dot-joined module name behind, e.g.
/// `transformer_blocks.3.attn.to_q`. Kohya's flat prefixes (`lora_unet_`,
/// `lora_transformer_`, SimpleTuner's `lycoris_`) leave an underscore-joined module name behind
/// instead (`flat = true`) — those two are never mixed, since a flat
/// export never uses dots in the module portion of the key.
///
/// Suffixes accept diffusers (`lora_A`/`lora_B`), Kohya (`lora_down`/
/// `lora_up`), and the dotted `lora.down`/`lora.up` variant, each with an
/// optional PEFT `.default.` adapter-name infix, and LoKr's `lokr_*` factors. `to_out.0` is normalized to
/// `to_out` (dotted keys) / `to_out_0` is normalized to `to_out` (flat keys)
/// so both forms line up with the single `to_out` linear on every backend.
pub fn parseKey(key: []const u8) ?KeyInfo {
    var k = key;
    var flat = false;
    inline for (.{ "lora_unet_", "lora_transformer_", "lycoris_" }) |fpfx| {
        if (std.mem.startsWith(u8, k, fpfx)) {
            k = k[fpfx.len..];
            flat = true;
        }
    }
    if (!flat) {
        inline for (.{ "base_model.model.", "transformer.", "diffusion_model." }) |pfx| {
            if (std.mem.startsWith(u8, k, pfx)) k = k[pfx.len..];
        }
    }
    const suffixes = .{
        .{ ".lora_A.default.weight", Role.a },
        .{ ".lora_A.weight", Role.a },
        .{ ".lora_down.default.weight", Role.a },
        .{ ".lora_down.weight", Role.a },
        .{ ".lora.down.default.weight", Role.a },
        .{ ".lora.down.weight", Role.a },
        .{ ".lora_B.default.weight", Role.b },
        .{ ".lora_B.weight", Role.b },
        .{ ".lora_up.default.weight", Role.b },
        .{ ".lora_up.weight", Role.b },
        .{ ".lora.up.default.weight", Role.b },
        .{ ".lora.up.weight", Role.b },
        .{ ".alpha", Role.alpha },
        .{ ".dora_scale", Role.dora },
    };
    const lokr_suffixes = .{
        .{ ".lokr_w1", Role.w1 },     .{ ".lokr_w1_a", Role.w1_a }, .{ ".lokr_w1_b", Role.w1_b },
        .{ ".lokr_w2", Role.w2 },     .{ ".lokr_w2_a", Role.b },    .{ ".lokr_w2_b", Role.a },
        .{ ".lokr_t1", Role.tucker }, .{ ".lokr_t2", Role.tucker },
    };
    if (!flat) inline for (.{ .{ ".lora_a", Role.a }, .{ ".lora_b", Role.b } }) |sf| {
        if (std.mem.endsWith(u8, k, sf[0])) return .{ .module = k[0 .. k.len - sf[0].len], .role = sf[1], .mlx_lm = true };
    };
    inline for (lokr_suffixes) |sf| {
        if (std.mem.endsWith(u8, k, sf[0])) return .{ .module = moduleOf(k, sf[0].len, flat), .role = sf[1], .flat = flat, .lokr = true };
    }
    inline for (suffixes) |sf| {
        if (std.mem.endsWith(u8, k, sf[0])) return .{ .module = moduleOf(k, sf[0].len, flat), .role = sf[1], .flat = flat };
    }
    return null;
}

/// `k` less its role suffix, `to_out.0` (`to_out_0` flat) read as `to_out`.
fn moduleOf(k: []const u8, suffix_len: usize, flat: bool) []const u8 {
    const m = k[0 .. k.len - suffix_len];
    return if (std.mem.endsWith(u8, m, if (flat) "_to_out_0" else ".to_out.0")) m[0 .. m.len - 2] else m;
}

// ════════════════════════════════════════════════════════════════════════
// Architecture-aware canonicalization
//
// mlx-serve's own runtime module names (the ones `attachLora` in flux.zig /
// krea.zig actually query) are the "canonical" names below. Every other
// spelling a LoRA file might use is an "alias" that maps onto one (or, for
// a fused source tensor, several) canonical names. See the module doc
// comment above for the taxonomy of naming schemes this covers.
// ════════════════════════════════════════════════════════════════════════

pub const Arch = enum { flux2, krea2, minimax_h3, qwen_image21, inkling2, qwen3_5, qwen4_exp, bailing_hybrid, gemma4, generic };

/// Which piece of a fused up-projection a canonical target draws from, when
/// the source tensor packs several linears together (BFL's fused QKV in
/// thirds, Qwen-Image 2.1's fused `gate_up` in halves: gate first, then proj).
/// `none` means the source and target are already 1:1.
pub const Split = enum { none, third0, third1, third2, half0, half1 };

const AliasRow = struct {
    /// mlx-serve's own module key, e.g. "transformer_blocks.{}.attn.to_q"
    /// or "blocks.{}.attn.wq". At most one "{}" block placeholder.
    canonical: []const u8,
    /// A spelling that should resolve to `canonical` — either mlx-serve's
    /// own name again (a "self row", needed so every canonical target is
    /// also tried against Kohya's flattened key scheme) or a foreign one.
    alias: []const u8,
    split: Split = .none,
};

fn t(canonical: []const u8, alias: []const u8) AliasRow {
    return .{ .canonical = canonical, .alias = alias };
}
fn ts(canonical: []const u8, alias: []const u8, split: Split) AliasRow {
    return .{ .canonical = canonical, .alias = alias, .split = split };
}

// FLUX.2: doubles already use mlx-serve's own diffusers-style names
// 1:1 as canonical (self rows), so only the BFL/Kohya alternates below
// need real translation. Singles are fused in BOTH mlx-serve's runtime
// (`to_qkv_mlp_proj`) and BFL's native checkpoint (`linear1`) — a direct
// 1:1 alias, no splitting required. Doubles' Q/K/V are fused ONLY in the
// BFL/Kohya source (`img_attn.qkv` / `txt_attn.qkv`); mlx-serve keeps them
// split, so those three rows share one alias with different `split`s
// (mirrors mflux's `LoraTransforms.split_q_up`/`split_k_up`/`split_v_up`).
const flux2_table = [_]AliasRow{
    // Globals
    t("x_embedder", "x_embedder"),
    t("x_embedder", "img_in"),
    t("context_embedder", "context_embedder"),
    t("context_embedder", "txt_in"),
    t("time_guidance_embed.linear_1", "time_guidance_embed.linear_1"),
    t("time_guidance_embed.linear_1", "time_in.in_layer"),
    t("time_guidance_embed.linear_2", "time_guidance_embed.linear_2"),
    t("time_guidance_embed.linear_2", "time_in.out_layer"),
    t("double_stream_modulation_img.linear", "double_stream_modulation_img.linear"),
    t("double_stream_modulation_img.linear", "double_stream_modulation_img.lin"),
    t("double_stream_modulation_txt.linear", "double_stream_modulation_txt.linear"),
    t("double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin"),
    t("single_stream_modulation.linear", "single_stream_modulation.linear"),
    t("single_stream_modulation.linear", "single_stream_modulation.lin"),
    t("norm_out.linear", "norm_out.linear"),
    t("proj_out", "proj_out"),
    t("proj_out", "final_layer.linear"),
    // Double-stream blocks
    t("transformer_blocks.{}.attn.to_q", "transformer_blocks.{}.attn.to_q"),
    ts("transformer_blocks.{}.attn.to_q", "double_blocks.{}.img_attn.qkv", .third0),
    t("transformer_blocks.{}.attn.to_k", "transformer_blocks.{}.attn.to_k"),
    ts("transformer_blocks.{}.attn.to_k", "double_blocks.{}.img_attn.qkv", .third1),
    t("transformer_blocks.{}.attn.to_v", "transformer_blocks.{}.attn.to_v"),
    ts("transformer_blocks.{}.attn.to_v", "double_blocks.{}.img_attn.qkv", .third2),
    t("transformer_blocks.{}.attn.to_out", "transformer_blocks.{}.attn.to_out"),
    t("transformer_blocks.{}.attn.to_out", "double_blocks.{}.img_attn.proj"),
    t("transformer_blocks.{}.attn.add_q_proj", "transformer_blocks.{}.attn.add_q_proj"),
    ts("transformer_blocks.{}.attn.add_q_proj", "double_blocks.{}.txt_attn.qkv", .third0),
    t("transformer_blocks.{}.attn.add_k_proj", "transformer_blocks.{}.attn.add_k_proj"),
    ts("transformer_blocks.{}.attn.add_k_proj", "double_blocks.{}.txt_attn.qkv", .third1),
    t("transformer_blocks.{}.attn.add_v_proj", "transformer_blocks.{}.attn.add_v_proj"),
    ts("transformer_blocks.{}.attn.add_v_proj", "double_blocks.{}.txt_attn.qkv", .third2),
    t("transformer_blocks.{}.attn.to_add_out", "transformer_blocks.{}.attn.to_add_out"),
    t("transformer_blocks.{}.attn.to_add_out", "double_blocks.{}.txt_attn.proj"),
    t("transformer_blocks.{}.ff.linear_in", "transformer_blocks.{}.ff.linear_in"),
    t("transformer_blocks.{}.ff.linear_out", "transformer_blocks.{}.ff.linear_out"),
    t("transformer_blocks.{}.ff_context.linear_in", "transformer_blocks.{}.ff_context.linear_in"),
    t("transformer_blocks.{}.ff_context.linear_out", "transformer_blocks.{}.ff_context.linear_out"),
    // BFL-style double-block MLP keys (ai-toolkit exports)
    t("transformer_blocks.{}.ff.linear_in", "double_blocks.{}.img_mlp.0"),
    t("transformer_blocks.{}.ff.linear_out", "double_blocks.{}.img_mlp.2"),
    t("transformer_blocks.{}.ff_context.linear_in", "double_blocks.{}.txt_mlp.0"),
    t("transformer_blocks.{}.ff_context.linear_out", "double_blocks.{}.txt_mlp.2"),
    // Single-stream blocks (fused on both sides — no split)
    t("single_transformer_blocks.{}.attn.to_qkv_mlp_proj", "single_transformer_blocks.{}.attn.to_qkv_mlp_proj"),
    t("single_transformer_blocks.{}.attn.to_qkv_mlp_proj", "single_blocks.{}.linear1"),
    t("single_transformer_blocks.{}.attn.to_out", "single_transformer_blocks.{}.attn.to_out"),
    t("single_transformer_blocks.{}.attn.to_out", "single_blocks.{}.linear2"),
};

// Krea-2: the runtime uses its own module names throughout (`blocks.{}.attn.wq`,
// `txtfusion.layerwise_blocks.{}...`, `first`, `tmlp.0`, …), never diffusers
// naming — every diffusers/community spelling needs an explicit alias. No
// fused source tensors are known for Krea-2, so no `split` rows here.
const krea2_table = [_]AliasRow{
    // Globals
    t("first", "first"),
    t("first", "img_in"),
    t("tmlp.0", "tmlp.0"),
    t("tmlp.0", "tmlp.linear_in"),
    t("tmlp.0", "time_embed.linear_1"),
    t("tmlp.2", "tmlp.2"),
    t("tmlp.2", "tmlp.linear_out"),
    t("tmlp.2", "time_embed.linear_2"),
    t("tproj.1", "tproj.1"),
    t("tproj.1", "tproj.linear"),
    t("tproj.1", "time_mod_proj"),
    t("txtmlp.1", "txtmlp.1"),
    t("txtmlp.1", "txtmlp.linear_in"),
    t("txtmlp.1", "txt_in.linear_1"),
    t("txtmlp.3", "txtmlp.3"),
    t("txtmlp.3", "txtmlp.linear_out"),
    t("txtmlp.3", "txt_in.linear_2"),
    t("txtfusion.projector", "txtfusion.projector"),
    t("txtfusion.projector", "text_fusion.projector"),
    t("last.linear", "last.linear"),
    t("last.linear", "final_layer.linear"),
} ++ kreaBlockRows("blocks.{}", "transformer_blocks.{}") ++
    kreaBlockRows("txtfusion.layerwise_blocks.{}", "text_fusion.layerwise_blocks.{}") ++
    kreaBlockRows("txtfusion.refiner_blocks.{}", "text_fusion.refiner_blocks.{}");

/// The 8 attn/mlp targets Krea-2 repeats identically across its main
/// blocks and both text-fusion groups — factored out so the three block
/// groups above can't drift out of sync with each other.
fn kreaBlockRows(comptime canon_pfx: []const u8, comptime alias_pfx: []const u8) [16]AliasRow {
    return .{
        t(canon_pfx ++ ".attn.wq", canon_pfx ++ ".attn.wq"),
        t(canon_pfx ++ ".attn.wq", alias_pfx ++ ".attn.to_q"),
        t(canon_pfx ++ ".attn.wk", canon_pfx ++ ".attn.wk"),
        t(canon_pfx ++ ".attn.wk", alias_pfx ++ ".attn.to_k"),
        t(canon_pfx ++ ".attn.wv", canon_pfx ++ ".attn.wv"),
        t(canon_pfx ++ ".attn.wv", alias_pfx ++ ".attn.to_v"),
        t(canon_pfx ++ ".attn.gate", canon_pfx ++ ".attn.gate"),
        t(canon_pfx ++ ".attn.gate", alias_pfx ++ ".attn.to_gate"),
        t(canon_pfx ++ ".attn.wo", canon_pfx ++ ".attn.wo"),
        t(canon_pfx ++ ".attn.wo", alias_pfx ++ ".attn.to_out"),
        t(canon_pfx ++ ".mlp.gate", canon_pfx ++ ".mlp.gate"),
        t(canon_pfx ++ ".mlp.gate", alias_pfx ++ ".ff.gate"),
        t(canon_pfx ++ ".mlp.up", canon_pfx ++ ".mlp.up"),
        t(canon_pfx ++ ".mlp.up", alias_pfx ++ ".ff.up"),
        t(canon_pfx ++ ".mlp.down", canon_pfx ++ ".mlp.down"),
        t(canon_pfx ++ ".mlp.down", alias_pfx ++ ".ff.down"),
    };
}

// MiniMax-H3: the checkpoint's own module names ARE mlx-serve's (the converter
// renames nothing and the reference node keys adapters as
// `diffusion_model.<module>.weight`, whose prefix `parseKey` already strips),
// so every row here is a self row. They exist for the FLAT scheme only: a
// Kohya-style export writes `lora_unet_blocks_0_attn_qkv_proj`, and without a
// table there is nothing to translate the underscores back into dots. A dotted
// H3 key needs no row at all — `canonicalize` passes unknown names through
// unchanged — which is why the Turbo file loaded correctly before this table
// existed.
const minimax_h3_table = [_]AliasRow{
    t("blocks.{}.attn.qkv_proj", "blocks.{}.attn.qkv_proj"),
    t("blocks.{}.attn.out_proj", "blocks.{}.attn.out_proj"),
    t("blocks.{}.mlp.fc1", "blocks.{}.mlp.fc1"),
    t("blocks.{}.mlp.fc2", "blocks.{}.mlp.fc2"),
    t("blocks.{}.adaln_proj.linear", "blocks.{}.adaln_proj.linear"),
    t("token_refiner.blocks.{}.attn.qkv_proj", "token_refiner.blocks.{}.attn.qkv_proj"),
    t("token_refiner.blocks.{}.attn.out_proj", "token_refiner.blocks.{}.attn.out_proj"),
    t("token_refiner.blocks.{}.mlp.fc1", "token_refiner.blocks.{}.mlp.fc1"),
    t("token_refiner.blocks.{}.mlp.fc2", "token_refiner.blocks.{}.mlp.fc2"),
    t("final_layer.adaln_proj.linear", "final_layer.adaln_proj.linear"),
};

// Qwen-Image 2.1: the runtime names are the checkpoint's own. ai-toolkit exports
// the MLP up-projection FUSED (`img_mlp.gate_up`, rows = gate_layer ++ proj,
// ComfyUI's `lora.py` reads the halves the same way); the runtime keeps the two
// linears apart. `to_out.0` arrives here already normalized to `to_out`.
const qwen_image21_table = [_]AliasRow{
    t("transformer_blocks.{}.attn.to_q", "transformer_blocks.{}.attn.to_q"),
    t("transformer_blocks.{}.attn.to_k", "transformer_blocks.{}.attn.to_k"),
    t("transformer_blocks.{}.attn.to_v", "transformer_blocks.{}.attn.to_v"),
    t("transformer_blocks.{}.attn.to_out", "transformer_blocks.{}.attn.to_out"),
    t("transformer_blocks.{}.img_mlp.gate_layer", "transformer_blocks.{}.img_mlp.gate_layer"),
    ts("transformer_blocks.{}.img_mlp.gate_layer", "transformer_blocks.{}.img_mlp.gate_up", .half0),
    t("transformer_blocks.{}.img_mlp.proj", "transformer_blocks.{}.img_mlp.proj"),
    ts("transformer_blocks.{}.img_mlp.proj", "transformer_blocks.{}.img_mlp.gate_up", .half1),
    t("transformer_blocks.{}.img_mlp.out", "transformer_blocks.{}.img_mlp.out"),
};

// Inkling 2 (text LLM): the canonical names are the PLUGIN-NEUTRAL projection
// slots (`layers.{}.attn.{q,gate,r,sink,k,v,o}` — one per `layers.Layer` field,
// whatever layout the base pack ships), so the plugin maps a canonical target
// onto its runtime linear without knowing which naming the file spoke. The
// aliases cover the release's own tensors (`base_model.model.model.llm.layers.N.attn.wq_du`
// — `parseKey` strips the PEFT wrapper) and mlx-lm's layout
// (`model.language_model.layers.N.self_attn.q_proj`, or the bare
// `layers.N.self_attn.q_proj`). Expert banks are NOT targets: an adapter that
// reaches them is refused by name (nothing else canonicalizes).
const inkling2_table = blk: {
    const slots = .{
        .{ "q", "wq_du", "q_proj" },
        .{ "gate", "gate_attn", "gate_proj" },
        .{ "r", "wr_du", "r_proj" },
        .{ "sink", "attn_sink_proj", "sink_proj" },
        .{ "k", "wk_dv", "k_proj" },
        .{ "v", "wv_dv", "v_proj" },
        .{ "o", "wo_ud", "o_proj" },
    };
    var rows: [slots.len * 4]AliasRow = undefined;
    var n = 0;
    for (slots) |s| {
        rows[n] = t("layers.{}.attn." ++ s[0], "layers.{}.attn." ++ s[0]); // self row
        n += 1;
        rows[n] = t("layers.{}.attn." ++ s[0], "model.llm.layers.{}.attn." ++ s[1]); // release
        n += 1;
        rows[n] = t("layers.{}.attn." ++ s[0], "model.language_model.layers.{}.self_attn." ++ s[2]); // mlx-lm
        n += 1;
        rows[n] = t("layers.{}.attn." ++ s[0], "layers.{}.self_attn." ++ s[2]); // mlx-lm, bare
        n += 1;
    }
    break :blk rows;
};

// Qwen 3.5 (a dense text trunk, Prism packs included): the canonical names are the trunk's own module paths under
// `layers.{}`. The aliases are mlx-lm's VLM layout (`language_model.model.layers.N`), Hugging Face's
// (`model.language_model.layers.N`, PEFT's wrapper stripped by `parseKey`) and a text-only pack's (`model.layers.N`).
// Routed experts are not targets.
const qwen3_5_table = blk: {
    const modules = .{
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
        "linear_attn.out_proj",    "self_attn.q_proj",      "self_attn.k_proj",      "self_attn.v_proj",
        "self_attn.o_proj",        "mlp.gate_proj",         "mlp.up_proj",           "mlp.down_proj",
    };
    const prefixes = .{ "layers.{}.", "language_model.model.layers.{}.", "model.language_model.layers.{}.", "model.layers.{}." };
    var rows: [modules.len * prefixes.len]AliasRow = undefined;
    var n = 0;
    for (modules) |m| for (prefixes) |pfx| {
        rows[n] = t("layers.{}." ++ m, pfx ++ m);
        n += 1;
    };
    break :blk rows;
};

// Qwen 3.8-Flash-Next / Qwen4 (`qwen4_exp`): the output projection and the full-attention layers' q/k/v/o. The
// prefixes are the bare name, Hugging Face's, mlx-vlm's text tower, mlx-lm's VLM and Hugging Face's VLM. GDN, QSA
// indexer, MLP, expert and MTP projections are not targets: an adapter naming one fails `tableHasCanonical`.
const qwen4_exp_table = blk: {
    const modules = .{
        "lm_head",                    "layers.{}.self_attn.q_proj", "layers.{}.self_attn.k_proj",
        "layers.{}.self_attn.v_proj", "layers.{}.self_attn.o_proj",
    };
    const prefixes = .{ "", "model.", "language_model.", "language_model.model.", "model.language_model." };
    var rows: [modules.len * prefixes.len]AliasRow = undefined;
    var n = 0;
    for (modules) |m| for (prefixes) |pfx| {
        rows[n] = t(m, pfx ++ m);
        n += 1;
    };
    break :blk rows;
};

// Ling 3.0 (`bailing_hybrid`): mlx-lm's module paths under `layers.{}` (`model.layers.N` in its adapter files).
// Routed experts and the router are not targets.
const bailing_hybrid_table = blk: {
    const modules = .{
        "attention.q_proj",           "attention.k_proj",           "attention.v_proj",         "attention.g_proj",
        "attention.f_proj",           "attention.b_proj",           "attention.o_proj",         "attention.q_a_proj",
        "attention.q_b_proj",         "attention.kv_a_proj_with_mqa", "attention.kv_b_proj",    "attention.dense",
        "mlp.gate_proj",              "mlp.up_proj",                "mlp.down_proj",            "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj",
    };
    const prefixes = .{ "layers.{}.", "model.layers.{}." };
    var rows: [modules.len * prefixes.len]AliasRow = undefined;
    var n = 0;
    for (modules) |m| for (prefixes) |pfx| {
        rows[n] = t("layers.{}." ++ m, pfx ++ m);
        n += 1;
    };
    break :blk rows;
};

// Gemma 4 (`gemma4`, `gemma4_text`, `gemma4_unified(_text)`): attention, MLP (shared on 26B-A4B) and per-layer PLE projections under `layers.{}`.
// Routed experts (`experts.switch_glu.*`) and `router.proj` are not targets.
const gemma4_table = blk: {
    const modules = .{
        "self_attn.q_proj",     "self_attn.k_proj", "self_attn.v_proj",     "self_attn.o_proj",
        "mlp.gate_proj",        "mlp.up_proj",      "mlp.down_proj",
        "per_layer_input_gate", "per_layer_projection",
    };
    const prefixes = .{ "layers.{}.", "language_model.model.layers.{}.", "model.language_model.layers.{}.", "model.layers.{}." };
    var rows: [modules.len * prefixes.len]AliasRow = undefined;
    var n = 0;
    for (modules) |m| for (prefixes) |pfx| {
        rows[n] = t("layers.{}." ++ m, pfx ++ m);
        n += 1;
    };
    break :blk rows;
};

fn archTable(arch: Arch) []const AliasRow {
    return switch (arch) {
        .flux2 => &flux2_table,
        .krea2 => &krea2_table,
        .minimax_h3 => &minimax_h3_table,
        .qwen_image21 => &qwen_image21_table,
        .inkling2 => &inkling2_table,
        .qwen3_5 => &qwen3_5_table,
        .qwen4_exp => &qwen4_exp_table,
        .bailing_hybrid => &bailing_hybrid_table,
        .gemma4 => &gemma4_table,
        .generic => &.{},
    };
}

/// Match `candidate` against `template`, which has at most one "{}" block
/// placeholder. Returns the block-number substring on a match (empty slice
/// when the template has no placeholder), null otherwise. Every character
/// in the placeholder position must be a digit — this is what lets a single
/// pass find the right block index without scanning every digit run in the
/// key the way a multi-placeholder scheme would need to.
fn matchTemplate(candidate: []const u8, template: []const u8) ?[]const u8 {
    if (std.mem.indexOf(u8, template, "{}")) |idx| {
        const pre = template[0..idx];
        const suf = template[idx + 2 ..];
        if (candidate.len < pre.len + suf.len) return null;
        if (!std.mem.startsWith(u8, candidate, pre)) return null;
        if (!std.mem.endsWith(u8, candidate, suf)) return null;
        const mid = candidate[pre.len .. candidate.len - suf.len];
        if (mid.len == 0) return null;
        for (mid) |c| {
            if (c < '0' or c > '9') return null;
        }
        return mid;
    }
    return if (std.mem.eql(u8, candidate, template)) template[0..0] else null;
}

/// Copy `s` into `buf`, replacing `.` with `_` (Kohya's flat key scheme).
/// Truncates rather than overflows if `s` doesn't fit — every table entry
/// is well under the caller's buffer size, so truncation never happens in
/// practice; it just avoids ever writing out of bounds.
fn flattenInto(buf: []u8, s: []const u8) []const u8 {
    const n = @min(buf.len, s.len);
    for (s[0..n], 0..) |c, i| buf[i] = if (c == '.') '_' else c;
    return buf[0..n];
}

/// Render `template`'s "{}" placeholder (if any) as `block` into `buf`.
fn formatCanonical(buf: []u8, template: []const u8, block: []const u8) []const u8 {
    if (std.mem.indexOf(u8, template, "{}")) |idx| {
        return std.fmt.bufPrint(buf, "{s}{s}{s}", .{ template[0..idx], block, template[idx + 2 ..] }) catch template;
    }
    return template;
}

pub const MAX_FANOUT = 3; // widest fan-out is a fused QKV source → 3 targets
const CanonBuf = [96]u8;

pub const CanonMatch = struct { canon: []const u8, split: Split };

/// Resolve one classified key's module name to every canonical mlx-serve
/// module it targets. Almost always a single 1:1 match (including the
/// common case where the file already speaks mlx-serve's own naming — that
/// matches a self row directly). Fans out to up to `MAX_FANOUT` matches only
/// for a fused source tensor (BFL's packed QKV). Falls back to treating the
/// classified module name as already canonical when nothing in the arch
/// table recognizes it, so unlisted-but-already-compatible names and
/// genuinely-unknown ones both degrade to today's behavior rather than
/// silently dropping the tensor.
pub fn canonicalize(
    module: []const u8,
    flat: bool,
    arch: Arch,
    bufs: *[MAX_FANOUT]CanonBuf,
    out: *[MAX_FANOUT]CanonMatch,
) []CanonMatch {
    var n: usize = 0;
    var fbuf_alias: [128]u8 = undefined;

    for (archTable(arch)) |row| {
        if (n >= MAX_FANOUT) break;
        // ALIAS only, in both schemes. Every canonical is also listed as its
        // own alias (the self rows, invariant-tested), so a file already
        // speaking mlx-serve's naming resolves through those — and matching
        // the canonical as well would make every ALIAS row fire a second time
        // on its own target, producing a duplicate that for a fused row
        // carries a `.third*` split and a third-width B.
        const block = if (flat) blk: {
            const fa = flattenInto(&fbuf_alias, row.alias);
            break :blk matchTemplate(module, fa) orelse continue;
        } else (matchTemplate(module, row.alias) orelse continue);

        out[n] = .{ .canon = formatCanonical(&bufs[n], row.canonical, block), .split = row.split };
        n += 1;
    }

    if (n == 0) {
        // PEFT wraps a target in a module named `linear` (`...self_attn.q_proj.linear`); some archs
        // also ship real `*.linear` modules (flux2's modulation), which matched above. The strip
        // only rescues a name NOTHING recognized, so the real ones keep matching as themselves.
        if (std.mem.endsWith(u8, module, ".linear")) {
            const bare = module[0 .. module.len - ".linear".len];
            for (archTable(arch)) |row| {
                if (n >= MAX_FANOUT) break;
                const block = if (flat) blk: {
                    const fa = flattenInto(&fbuf_alias, row.alias);
                    break :blk matchTemplate(bare, fa) orelse continue;
                } else (matchTemplate(bare, row.alias) orelse continue);
                out[n] = .{ .canon = formatCanonical(&bufs[n], row.canonical, block), .split = row.split };
                n += 1;
            }
        }
        if (n == 0) {
            out[0] = .{ .canon = formatCanonical(&bufs[0], module, ""), .split = .none };
            n = 1;
        }
    }

    return out[0..n];
}

/// y_delta = scale · (x @ at) @ bt (a LoKr: scale · kron(W1, W2) x), returned in x's dtype.
pub fn delta(x: mlx.mlx_array, ref: Ref, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    const xb = if (ref.kron.ctx != null) try kronApply(x, ref, s) else blk: {
        var xa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa);
        try mlx.check(mlx.mlx_matmul(&xa, x, ref.at, s));
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, xa, ref.bt, s));
        break :blk y;
    };
    defer _ = mlx.mlx_array_free(xb);
    const sc = mlx.mlx_array_new_float(ref.scale);
    defer _ = mlx.mlx_array_free(sc);
    var scaled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, xb, sc, s));
    if (mlx.mlx_array_dtype(scaled) != dt) {
        var back = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(back);
        try mlx.check(mlx.mlx_astype(&back, scaled, dt, s));
        _ = mlx.mlx_array_free(scaled);
        return back;
    }
    return scaled;
}

/// kron(W1, W2) x without the product: x's last axis read as [q, n] (kron's column order j·n + l), W2 takes n to m
/// and W1 takes q to p, so [p, m] flattens onto kron's row order i·m + k.
fn kronApply(x: mlx.mlx_array, ref: Ref, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const nd = xs.len;
    const q = mlx.getShape(ref.kron)[0];
    const p = mlx.getShape(ref.kron)[1];
    const n = mlx.getShape(ref.at)[0];
    const m = mlx.getShape(if (ref.bt.ctx != null) ref.bt else ref.at)[1];
    var sh: [8]c_int = undefined;
    if (nd == 0 or nd >= sh.len or xs[nd - 1] != q * n) return error.BadLoraShape;
    var tmp: [6]mlx.mlx_array = undefined;
    for (&tmp) |*h| h.* = mlx.mlx_array_new();
    defer for (tmp) |h| {
        _ = mlx.mlx_array_free(h);
    };
    @memcpy(sh[0 .. nd - 1], xs[0 .. nd - 1]);
    sh[nd - 1] = q;
    sh[nd] = n;
    const ax: c_int = @intCast(nd);
    try mlx.check(mlx.mlx_reshape(&tmp[0], x, &sh, nd + 1, s));
    try mlx.check(mlx.mlx_matmul(&tmp[1], tmp[0], ref.at, s));
    if (ref.bt.ctx != null) try mlx.check(mlx.mlx_matmul(&tmp[2], tmp[1], ref.bt, s));
    try mlx.check(mlx.mlx_swapaxes(&tmp[3], if (ref.bt.ctx != null) tmp[2] else tmp[1], ax - 1, ax, s));
    try mlx.check(mlx.mlx_matmul(&tmp[4], tmp[3], ref.kron, s));
    try mlx.check(mlx.mlx_swapaxes(&tmp[5], tmp[4], ax - 1, ax, s));
    sh[nd - 1] = p * m;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, tmp[5], &sh, nd, s));
    return out;
}

/// Does any attached adapter contribute (a nonzero scale)? A stack of strength-0 adapters leaves
/// the base forward exactly as it was, fused kernels included.
pub fn anyActive(refs: []const Ref) bool {
    for (refs) |r| if (r.scale != 0) return true;
    return false;
}

/// `y + Σ scaleᵢ·(x @ Aᵀᵢ) @ Bᵀᵢ` in y's dtype, `y` borrowed, the result always a NEW handle. The
/// rank-r activation is tiny, so the adapters are one skinny GEMM and an `addmm` whose epilogue adds
/// onto y: no delta tensor. A stack runs as ONE adapter over the concatenated ranks, so the deltas
/// sum in the GEMM's accumulator and y rounds once. An adapter at scale 0 is skipped: MLX's
/// `addmm` does not return `beta*c` at `alpha == 0`. Caller must ensure `refs.len >= 1`.
pub fn addTo(y: mlx.mlx_array, x: mlx.mlx_array, refs: []const Ref, s: mlx.mlx_stream) !mlx.mlx_array {
    var live: [MAX_LORAS]Ref = undefined;
    var n: usize = 0;
    for (refs) |r| if (r.scale != 0) {
        live[n] = r;
        n += 1;
    };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (n == 0) {
        try mlx.check(mlx.mlx_array_set(&out, y));
        return out;
    }
    const one = if (n == 1) live[0] else try stackRanks(live[0..n], s);
    defer if (n > 1) {
        _ = mlx.mlx_array_free(one.at);
        _ = mlx.mlx_array_free(one.bt);
    };
    // The narrow x@A tiles by row count: a row split's share computes it at the whole sequence's.
    const xa = try row_split.matmulAsWhole(x, one.at, s);
    defer _ = mlx.mlx_array_free(xa);
    try mlx.check(mlx.mlx_addmm(&out, y, xa, one.bt, one.scale, 1.0, s));
    return out;
}

/// The adapters as one: ranks side by side, each `B` scaled in its own dtype (an f32 scalar would
/// widen a bf16 adapter). The returned arrays are new handles.
fn stackRanks(refs: []const Ref, s: mlx.mlx_stream) !Ref {
    var ats: [MAX_LORAS]mlx.mlx_array = undefined;
    var bts: [MAX_LORAS]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (bts[0..n]) |b| {
        _ = mlx.mlx_array_free(b);
    };
    for (refs) |r| {
        ats[n] = r.at;
        const f = mlx.mlx_array_new_float(r.scale);
        defer _ = mlx.mlx_array_free(f);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_astype(&sc, f, mlx.mlx_array_dtype(r.bt), s));
        bts[n] = mlx.mlx_array_new();
        n += 1;
        try mlx.check(mlx.mlx_multiply(&bts[n - 1], r.bt, sc, s));
    }
    const va = mlx.mlx_vector_array_new_data(&ats, n);
    defer _ = mlx.mlx_vector_array_free(va);
    const vb = mlx.mlx_vector_array_new_data(&bts, n);
    defer _ = mlx.mlx_vector_array_free(vb);
    var at = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(at);
    try mlx.check(mlx.mlx_concatenate_axis(&at, va, 1, s));
    var bt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bt);
    try mlx.check(mlx.mlx_concatenate_axis(&bt, vb, 0, s));
    return .{ .at = at, .bt = bt, .scale = 1.0 };
}

/// One `Ref` over a row-joined projection (`[p0 | p1 | ...]` along out, part `i` `widths[i]` wide) from its parts'
/// refs: ranks side by side, `bt` block-diagonal with zero bands where a part has no adapter, so each part's slice of
/// the joined delta is exactly its own. Each `bt` is scaled in its own dtype, as `stackRanks` does. `at` is stacked in
/// its ROW layout (`[R, in]` contiguous, read through a transposed view): at one decode row MLX's row GEMV is far
/// faster than the column reduction an `[in, R]` contiguous `at` takes. Null = no part has an adapter. New handles,
/// evaluated.
pub fn joinRefs(parts: []const ?*const Ref, widths: []const c_int, s: mlx.mlx_stream) !?Ref {
    std.debug.assert(parts.len == widths.len and parts.len <= MAX_LORAS);
    var total: c_int = 0;
    var in: c_int = -1;
    for (parts, widths) |p, w| {
        total += w;
        const q = p orelse continue;
        const sh = mlx.getShape(q.at);
        if (in >= 0 and sh[0] != in) return error.LoraJoinShape;
        in = sh[0];
        if (mlx.getShape(q.bt)[1] != w) return error.LoraJoinShape;
    }
    if (in < 0) return null;
    var rows: [MAX_LORAS]mlx.mlx_array = undefined;
    var bands: [MAX_LORAS]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (rows[0..n], bands[0..n]) |r, b| {
        _ = mlx.mlx_array_free(r);
        _ = mlx.mlx_array_free(b);
    };
    var at_col: c_int = 0;
    for (parts, widths) |p, w| {
        defer at_col += w;
        const q = p orelse continue;
        const dt = mlx.mlx_array_dtype(q.bt);
        const r = mlx.getShape(q.bt)[0];
        rows[n] = mlx.mlx_array_new();
        bands[n] = mlx.mlx_array_new();
        n += 1;
        try mlx.check(mlx.mlx_transpose(&rows[n - 1], q.at, s));
        const f = mlx.mlx_array_new_float(q.scale);
        defer _ = mlx.mlx_array_free(f);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_astype(&sc, f, dt, s));
        var b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b);
        try mlx.check(mlx.mlx_multiply(&b, q.bt, sc, s));
        const row = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(row);
        var lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lo);
        var hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hi);
        if (at_col > 0) {
            try mlx.check(mlx.mlx_zeros(&lo, &[_]c_int{ r, at_col }, 2, dt, s));
            try mlx.check(mlx.mlx_vector_array_append_value(row, lo));
        }
        try mlx.check(mlx.mlx_vector_array_append_value(row, b));
        if (total - at_col - w > 0) {
            try mlx.check(mlx.mlx_zeros(&hi, &[_]c_int{ r, total - at_col - w }, 2, dt, s));
            try mlx.check(mlx.mlx_vector_array_append_value(row, hi));
        }
        try mlx.check(mlx.mlx_concatenate_axis(&bands[n - 1], row, 1, s));
    }
    const va = mlx.mlx_vector_array_new_data(&rows, n);
    defer _ = mlx.mlx_vector_array_free(va);
    var stacked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, va, 0, s));
    const vb = mlx.mlx_vector_array_new_data(&bands, n);
    defer _ = mlx.mlx_vector_array_free(vb);
    var out: Ref = .{ .at = mlx.mlx_array_new(), .bt = mlx.mlx_array_new(), .scale = 1.0 };
    errdefer {
        _ = mlx.mlx_array_free(out.at);
        _ = mlx.mlx_array_free(out.bt);
    }
    try mlx.check(mlx.mlx_transpose(&out.at, stacked, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.bt, vb, 0, s));
    const both = [_]mlx.mlx_array{ out.at, out.bt };
    const v = mlx.mlx_vector_array_new_data(&both, both.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
    return out;
}

/// The runtime `Ref` a text projection serves from a loaded entry's `at` `[in, r]` / `bt` `[r, out]` (borrowed), in the
/// trunk's activation dtype `act`, the scale folded into B. A Hadamard (Prism) projection reads `xr = H(signs⊙x)`, and
/// a fused seam hands it ONLY `xr`; since `H(signs⊙·)` is orthogonal, `x·a = xr·H(signs⊙a)`, so with `signs` set A is
/// rotated once here and the delta reads the activation every path already has. A is kept as contiguous `[r, in]`
/// rows read through a transposed view: at one decode row MLX's row GEMV beats the column reduction an `[in, r]`
/// contiguous A takes. New handles, evaluated.
pub fn textRef(at_in: mlx.mlx_array, bt_in: mlx.mlx_array, signs: ?mlx.mlx_array, block: c_int, scale: f32, act: mlx.mlx_dtype, s: mlx.mlx_stream) !Ref {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    try mlx.check(mlx.mlx_astype(&a32, at_in, .float32, s));
    // Aᵀ `[r, in]`: its rows are A's columns, so a Hadamard projection's rotation runs along `in` as on its input.
    var rows_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows_in);
    try mlx.check(mlx.mlx_transpose(&rows_in, a32, s));
    var atc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(atc);
    try mlx.check(mlx.mlx_contiguous(&atc, rows_in, false, s));
    var a_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_in);
    if (signs) |sg| {
        const rot = try rht.transform(atc, sg, block, false, s);
        defer _ = mlx.mlx_array_free(rot);
        try mlx.check(mlx.mlx_array_set(&a_in, rot));
    } else try mlx.check(mlx.mlx_array_set(&a_in, atc));
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_astype(&rows, a_in, act, s));
    var out: Ref = .{ .at = mlx.mlx_array_new(), .bt = mlx.mlx_array_new(), .scale = 1.0 };
    errdefer {
        _ = mlx.mlx_array_free(out.at);
        _ = mlx.mlx_array_free(out.bt);
    }
    try mlx.check(mlx.mlx_transpose(&out.at, rows, s));
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&b32, bt_in, .float32, s));
    const sc = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(sc);
    var bs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bs);
    try mlx.check(mlx.mlx_multiply(&bs, b32, sc, s));
    try mlx.check(mlx.mlx_astype(&out.bt, bs, act, s));
    const both = [_]mlx.mlx_array{ out.at, out.bt };
    const v = mlx.mlx_vector_array_new_data(&both, both.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
    return out;
}

/// Sum of `scale_i · (x @ Aᵀᵢ) @ Bᵀᵢ` over every attached adapter — the
/// runtime realization of stacking multiple LoRAs on one linear (mirrors
/// mflux's `FusedLoRALinear`, which sums per-adapter deltas rather than
/// merging them into the base weight). Caller must ensure `refs.len >= 1`.
pub fn deltaSum(x: mlx.mlx_array, refs: []const Ref, s: mlx.mlx_stream) !mlx.mlx_array {
    var total = try delta(x, refs[0], s);
    errdefer _ = mlx.mlx_array_free(total);
    for (refs[1..]) |r| {
        const d = try delta(x, r, s);
        defer _ = mlx.mlx_array_free(d);
        var summed = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(summed);
        try mlx.check(mlx.mlx_add(&summed, total, d, s));
        _ = mlx.mlx_array_free(total);
        total = summed;
    }
    return total;
}

/// Max simultaneously-attached LoRA adapters per engine. Bounds the
/// per-linear `Ref` array in the image/video backends and the request-body
/// `lora_paths`/`lora_scales` arrays in gen.zig. mflux has no hard cap;
/// eight covers every practical multi-LoRA stack (style + character + a
/// couple of concept adapters) while keeping the per-linear footprint a
/// fixed-size array instead of a heap allocation on the hot path.
pub const MAX_LORAS: usize = 8;

/// The adapters attached to ONE linear, applied at RUN TIME and never folded into the base weight:
/// merging rounds the delta away in bf16 and requantizes it away on quantized bases. Non-owning: the
/// arrays belong to the `Stack` that produced the refs, which must outlive the slot.
pub const Slot = struct {
    /// Entries past `count` are empty, never stale: walkers that read every field (`mlx.evalFields`) see null arrays.
    refs: [MAX_LORAS]Ref = @splat(empty_ref),
    count: u8 = 0,

    const empty_ref: Ref = .{ .at = .{ .ctx = null }, .bt = .{ .ctx = null }, .scale = 0 };

    pub fn set(self: *Slot, refs: []const Ref) void {
        self.count = @intCast(refs.len);
        @memcpy(self.refs[0..refs.len], refs);
        @memset(self.refs[refs.len..], empty_ref);
    }
    pub fn active(self: *const Slot) []const Ref {
        return self.refs[0..self.count];
    }
    /// Does the slot change the forward (an adapter at a nonzero scale)? A fused route keyed on
    /// this keeps its bytes under a strength-0 stack.
    pub fn isActive(self: *const Slot) bool {
        return anyActive(self.active());
    }
};

/// `y + Σ deltas` when anything is attached, `y` unchanged otherwise. Consumes `y` either way, so a
/// call site is one line around the base linear's output.
pub fn addSlot(y: mlx.mlx_array, x: mlx.mlx_array, slot: *const Slot, s: mlx.mlx_stream) !mlx.mlx_array {
    if (slot.count == 0) return y;
    defer _ = mlx.mlx_array_free(y);
    return addTo(y, x, slot.active(), s);
}

/// One loaded adapter pair, keyed by the module it targets.
pub const Entry = struct {
    module: []u8, // owned
    at: mlx.mlx_array, // [in, r] bf16
    bt: mlx.mlx_array, // [r, out] bf16; null for a LoKr whose W2 is whole
    scale: f32, // the file's own alpha ratio, or the net scaling `loadPeft` stamps on a text adapter
    kron: mlx.mlx_array = .{ .ctx = null }, // a LoKr's W1ᵀ (`Ref.kron`)

    fn deinit(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.module);
        for ([_]mlx.mlx_array{ e.at, e.bt, e.kron }) |h| if (h.ctx != null) {
            _ = mlx.mlx_array_free(h);
        };
    }
};

/// All adapters from one safetensors file. Owns the arrays the installed
/// `Ref`s point at — must outlive every attach until detach.
pub const File = struct {
    allocator: std.mem.Allocator,
    entries: []Entry,
    /// Modules the file names with only one of `lora_A`/`lora_B` (a media
    /// load skips them; a strict text load refuses). An `.alpha` tensor with
    /// no pair counts too: a module with no weights is malformed either way.
    incomplete: u32 = 0,

    pub fn deinit(self: *File) void {
        for (self.entries) |*e| e.deinit(self.allocator);
        self.allocator.free(self.entries);
    }

    pub fn find(self: *const File, module: []const u8) ?*const Entry {
        for (self.entries) |*e| {
            if (std.mem.eql(u8, e.module, module)) return e;
        }
        return null;
    }

    /// Whether any module is a LoKr (`Entry.kron`).
    pub fn hasLokr(self: *const File) bool {
        for (self.entries) |e| if (e.kron.ctx != null) return true;
        return false;
    }
};

/// The named refusal of a LoKr this loader will not serve, or null for any other error.
pub fn lokrRefusal(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LokrUnsupported => "LoKr adapters are served on FLUX.2 and Krea 2 only",
        error.LokrFusedSource => "a LoKr over a fused QKV linear is not supported (export it on split q/k/v)",
        error.LokrPeftPattern => "a PEFT LoKr with per-module rank or alpha patterns is not supported",
        error.LokrTucker => "a LoKr with a Tucker core (conv) is not supported",
        error.LokrDora => "a LoKr with DoRA weight decomposition (dora_scale) is not supported",
        error.LokrBadConfig => "a PEFT LoKr's adapter_config.json must be a readable LOKR config with r and alpha",
        else => null,
    };
}

/// A bounded set of simultaneously-attached LoRA adapters (mflux's
/// `lora_paths`/`lora_scales` lists). Owns every loaded `File` plus a copy
/// of the request paths (for the no-op-reuse check in gen.zig's
/// `setLoras`) and each file's user-requested scale. Fixed-capacity —
/// `MAX_LORAS` — so attach/lookup never allocates on the hot path.
pub const Stack = struct {
    allocator: std.mem.Allocator,
    files: [MAX_LORAS]File = undefined,
    paths: [MAX_LORAS][]u8 = undefined, // owned, for reuse comparison
    scales: [MAX_LORAS]f32 = undefined,
    count: u8 = 0,

    pub fn deinit(self: *Stack) void {
        for (self.files[0..self.count]) |*f| f.deinit();
        for (self.paths[0..self.count]) |p| self.allocator.free(p);
        self.count = 0;
    }

    /// True when `paths`/`scales` are exactly the currently-attached set, in
    /// order — lets `setLoras` no-op on a repeat request (mirrors the
    /// single-adapter path's `cur == p and scale == self.lora_scale` check).
    pub fn matches(self: *const Stack, paths: []const []const u8, scales: []const f32) bool {
        if (paths.len != self.count or scales.len != self.count) return false;
        for (paths, scales, 0..) |p, sc, i| {
            if (!std.mem.eql(u8, self.paths[i], p) or sc != self.scales[i]) return false;
        }
        return true;
    }

    /// Collect every `Ref` across the stack's files that targets `module`,
    /// in attach order. Order does not change the result — deltas are
    /// summed, never fused, so it is not "later file wins" like a merged
    /// weight would be. Writes into `out` (capacity `MAX_LORAS`) and returns
    /// the filled prefix.
    pub fn findAll(self: *const Stack, module: []const u8, out: *[MAX_LORAS]Ref) []Ref {
        var n: usize = 0;
        for (self.files[0..self.count], self.scales[0..self.count]) |*f, user_scale| {
            if (f.find(module)) |e| {
                out[n] = .{ .at = e.at, .bt = e.bt, .kron = e.kron, .scale = e.scale * user_scale };
                n += 1;
            }
        }
        return out[0..n];
    }

    /// Adapter modules loaded across every file — what a full attach matches.
    pub fn entryCount(self: *const Stack) u32 {
        var n: u32 = 0;
        for (self.files[0..self.count]) |f| n += @intCast(f.entries.len);
        return n;
    }
};

const Partial = struct {
    a: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    w1: mlx.mlx_array = .{ .ctx = null },
    w1_a: mlx.mlx_array = .{ .ctx = null },
    w1_b: mlx.mlx_array = .{ .ctx = null },
    w2: mlx.mlx_array = .{ .ctx = null },
    alpha: ?f32 = null,
    flat: bool = false,
    mlx_lm: bool = false,
    lokr: bool = false,
    tucker: bool = false,
    dora: bool = false,

    fn slot(p: *Partial, role: Role) *mlx.mlx_array {
        return switch (role) {
            .a => &p.a,
            .b => &p.b,
            .w1 => &p.w1,
            .w1_a => &p.w1_a,
            .w1_b => &p.w1_b,
            .w2 => &p.w2,
            .alpha, .tucker, .dora => unreachable,
        };
    }

    fn deinit(p: *Partial) void {
        for ([_]mlx.mlx_array{ p.a, p.b, p.w1, p.w1_a, p.w1_b, p.w2 }) |h| if (h.ctx != null) {
            _ = mlx.mlx_array_free(h);
        };
    }
};

fn metaGet(meta: mlx.mlx_map_string_to_string, key: [*:0]const u8) ?[]const u8 {
    var v: [*:0]const u8 = undefined;
    // A missing key returns non-zero WITHOUT raising, so this never reaches
    // the uncatchable mlx error path.
    if (mlx.mlx_map_string_to_string_get(&v, meta, key) != 0) return null;
    return std.mem.span(v);
}

/// alpha/rank. Null when either is missing or is not a usable positive finite
/// number — running an adapter at a scale we had to guess at is the bug this
/// whole thing exists to fix.
fn alphaRatio(alpha: ?f32, rank: ?f32) ?f32 {
    const al = alpha orelse return null;
    const rk = rank orelse return null;
    if (!std.math.isFinite(al) or al <= 0 or !std.math.isFinite(rk) or rk <= 0) return null;
    return al / rk;
}

fn parseNum(text: ?[]const u8) ?f32 {
    const raw = text orelse return null;
    return std.fmt.parseFloat(f32, std.mem.trim(u8, raw, " \t\r\n\"")) catch null;
}

fn jsonNumber(v: std.json.Value) ?f32 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        .number_string, .string => |s| parseNum(s),
        else => null,
    };
}

/// PEFT/diffusers store their whole adapter config as ONE JSON document
/// inside a single `__metadata__` string, with every key prefixed by the
/// pipeline component it configures (`transformer.lora_alpha`, `transformer.r`).
/// Match on the leaf, so the prefix can be anything.
fn alphaScaleFromJson(allocator: std.mem.Allocator, doc: []const u8) ?f32 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, doc, .{}) catch return null;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return null,
    };
    var alpha: ?f32 = null;
    var rank: ?f32 = null;
    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const leaf = if (std.mem.lastIndexOfScalar(u8, key, '.')) |d| key[d + 1 ..] else key;
        if (std.mem.eql(u8, leaf, "lora_alpha")) {
            alpha = jsonNumber(kv.value_ptr.*);
        } else if (std.mem.eql(u8, leaf, "r") or std.mem.eql(u8, leaf, "lora_rank")) {
            rank = jsonNumber(kv.value_ptr.*);
        }
    }
    return alphaRatio(alpha, rank);
}

/// The scale (alpha/rank) the FILE declares for itself, or null when it
/// declares none and 1.0 is therefore the honest answer.
///
/// A LoRA's net strength is alpha/rank, and WHERE that pair lives is per
/// exporter — four real community adapters, four conventions. This loader
/// originally read only kohya's per-module `.alpha` TENSOR, so every
/// PEFT/diffusers export silently ran at 1.0: for the common alpha 4 / r 32
/// pairing that is 8x too strong, which renders pure noise rather than a
/// stronger style. An adapter whose weights happen to be weak survives it and
/// looks fine, which is why "it produced an image" never caught this.
fn fileAlphaScale(allocator: std.mem.Allocator, meta: mlx.mlx_map_string_to_string) ?f32 {
    if (metaGet(meta, "lora_adapter_metadata")) |doc| {
        if (alphaScaleFromJson(allocator, doc)) |sc| return sc;
    }
    if (alphaRatio(
        parseNum(metaGet(meta, "lora_alpha")),
        parseNum(metaGet(meta, "lora_rank") orelse metaGet(meta, "r")),
    )) |sc| return sc;
    if (alphaRatio(
        parseNum(metaGet(meta, "ss_network_alpha")),
        parseNum(metaGet(meta, "ss_network_dim")),
    )) |sc| return sc;
    return null;
}

fn scalarValue(arr: mlx.mlx_array, s: mlx.mlx_stream) ?f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    mlx.check(mlx.mlx_astype(&f, arr, .float32, s)) catch return null;
    _ = mlx.mlx_array_eval(f);
    const d = mlx.mlx_array_data_float32(f) orelse return null;
    return d[0];
}

/// Load every complete A/B pair from a LoRA .safetensors file. A/B are
/// pre-transposed to [in,r]/[r,out], materialized, and cast to bf16.
/// All load-time ops run on a CPU stream — `Load::eval_gpu` is not
/// implemented, exactly like `model.loadWeights` (unified memory makes the
/// arrays GPU-usable afterwards).
/// Prove a client-supplied adapter path is loadable BEFORE mlx sees it.
/// `mlx_load_safetensors` on a missing path raises an MLX error, and an MLX
/// error is not a Zig error — it kills the process. One request with a stale
/// `lora_path` (a moved adapter, a typo) took the whole server down,
/// mid-conversation, for every other client too. Same class as the
/// non-text-model 400-before-prefill rule: validate on OUR side of an
/// uncatchable boundary.
///
/// Exported because a backend that loads its DiT PER REQUEST (MiniMax-H3)
/// reaches `loadFile` only after minutes of staging, far too late for the
/// handler's 400 — so its handler calls this up front. ONE rule either way:
/// a second copy is how the two would drift.
pub fn validatePath(path: []const u8) !void {
    if (path.len == 0 or !std.fs.path.isAbsolute(path)) return error.BadLoraPath;
    const io = std.Io.Threaded.global_single_threaded.io();
    // Kind before open: opening a FIFO blocks until a writer appears, and a
    // directory opens fine.
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return error.BadLoraPath;
    if (st.kind != .file) return error.BadLoraPath;
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadLoraPath;
    f.close(io);
}

pub fn loadFile(allocator: std.mem.Allocator, path: []const u8, arch: Arch) !File {
    try validatePath(path);
    const pathz = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(pathz);
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);

    var tensor_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
    var meta_map = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta_map);
    // The caller turns a bad file into a 400; its latch must not fail the next request.
    const had_error = mlx.errorPending();
    mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, pathz, s)) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        return err;
    };
    const file_scale = fileAlphaScale(allocator, meta_map);
    log.info("[lora] {s}: scale {d:.4}{s}\n", .{
        std.fs.path.basename(path),
        file_scale orelse 1.0,
        if (file_scale == null) " (file declares no alpha)" else " from the file's own alpha",
    });

    var partials = std.StringHashMap(Partial).init(allocator);
    defer {
        var it = partials.iterator();
        while (it.next()) |e| {
            e.value_ptr.deinit();
            allocator.free(e.key_ptr.*);
        }
        partials.deinit();
    }

    const iter = mlx.mlx_map_string_to_array_iterator_new(tensor_map);
    defer _ = mlx.mlx_map_string_to_array_iterator_free(iter);
    while (true) {
        var key: ?[*:0]const u8 = null;
        var value = mlx.mlx_array_new();
        const ret = mlx.mlx_map_string_to_array_iterator_next(&key, &value, iter);
        if (ret != 0 or key == null) {
            _ = mlx.mlx_array_free(value);
            break;
        }
        const info = parseKey(std.mem.span(key.?)) orelse {
            _ = mlx.mlx_array_free(value);
            continue;
        };
        const gop = try partials.getOrPut(info.module);
        if (!gop.found_existing) {
            gop.key_ptr.* = try allocator.dupe(u8, info.module);
            gop.value_ptr.* = .{ .flat = info.flat, .mlx_lm = info.mlx_lm };
        }
        gop.value_ptr.lokr = gop.value_ptr.lokr or info.lokr;
        switch (info.role) {
            .alpha => {
                gop.value_ptr.alpha = scalarValue(value, s);
                _ = mlx.mlx_array_free(value);
            },
            .tucker => {
                gop.value_ptr.tucker = true;
                _ = mlx.mlx_array_free(value);
            },
            .dora => {
                gop.value_ptr.dora = true;
                _ = mlx.mlx_array_free(value);
            },
            else => |role| {
                const dst = gop.value_ptr.slot(role);
                if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
                dst.* = value;
            },
        }
    }

    var entries: std.ArrayList(Entry) = .empty;
    errdefer {
        for (entries.items) |*e| e.deinit(allocator);
        entries.deinit(allocator);
    }
    var it = partials.iterator();
    var incomplete: u32 = 0;
    var lokr_modules: u32 = 0;
    var lokr_scale: ?f32 = null; // the modules' scale while they share one, NaN once they differ
    var lokr_dflt: ?LokrDefaults = null; // read at the first LoKr module without an `.alpha`, the only ones it scales
    while (it.next()) |e| {
        const p = e.value_ptr;
        if (p.lokr) {
            if (arch != .flux2 and arch != .krea2) return error.LokrUnsupported;
            if (p.tucker) return error.LokrTucker;
            if (p.dora) return error.LokrDora;
            if (!lokrComplete(p)) {
                incomplete += 1;
                continue;
            }
            var canon_bufs: [MAX_FANOUT]CanonBuf = undefined;
            var canon_out: [MAX_FANOUT]CanonMatch = undefined;
            for (canonicalize(e.key_ptr.*, p.flat, arch, &canon_bufs, &canon_out)) |m| {
                if (m.split != .none) return error.LokrFusedSource;
                try entries.ensureUnusedCapacity(allocator, 1);
                if (p.alpha == null and lokr_dflt == null) lokr_dflt = .{ .peft = try peftLokrScale(allocator, path), .file = file_scale };
                entries.appendAssumeCapacity(try lokrEntry(allocator, p, m.canon, s, lokr_dflt orelse .{ .peft = null, .file = file_scale }));
                const sc = entries.items[entries.items.len - 1].scale;
                lokr_scale = if (lokr_scale) |v| (if (v == sc) v else std.math.nan(f32)) else sc;
            }
            lokr_modules += 1;
            continue;
        }
        if (p.a.ctx == null or p.b.ctx == null) {
            incomplete += 1;
            continue; // incomplete pair
        }
        const full_rank: c_int = mlx.getShape(p.a)[if (p.mlx_lm) 1 else 0]; // A [r,in] (mlx-lm: [in,r])
        // The down-projection (A) is ALWAYS shared across every target of a
        // fused source tensor: a LoRA trained over a fused QKV linear has
        // ONE A applied identically to q/k/v, with only B's *output* rows
        // split per target (mirrors mflux's `_split_qkv_up` / the shared-A
        // half of `FusedLoRALinear`). We deliberately do NOT try to guess
        // "these are secretly three independent rank-r/3 adapters packed
        // block-diagonally" from the rank being divisible by 3 — that
        // heuristic has no real signal behind it (24, 48, 96... are
        // completely ordinary ranks for one shared adapter) and guessing
        // wrong doesn't error, it silently feeds the DiT a corrupted 1/3-rank
        // delta. Always sharing A is the correct behavior for every fused
        // export this module actually targets (BFL/ComfyUI/ai-toolkit).
        //
        // Canonicalize the module name(s) for the target architecture. A
        // fused source tensor (e.g. BFL's packed img_attn.qkv) fans out to
        // up to MAX_FANOUT canonical targets — one per `Split` piece — and
        // EVERY match needs its own Entry, or two of every three fused
        // targets (to_k/to_v) would silently never get an adapter attached.
        var canon_bufs: [MAX_FANOUT]CanonBuf = undefined;
        var canon_out: [MAX_FANOUT]CanonMatch = undefined;
        const matches = canonicalize(e.key_ptr.*, p.flat, arch, &canon_bufs, &canon_out);
        for (matches) |m| {
            const piece = splitPiece(m.split);
            // A fused source splits B's PEFT rows; no table splits an mlx-lm key.
            if (p.mlx_lm and piece != null) return error.BadLoraShape;
            const at = try prep(p.a, !p.mlx_lm, s);
            errdefer _ = mlx.mlx_array_free(at);
            const bt = if (piece) |pc| try prepTransposedPiece(p.b, pc, s) else try prep(p.b, !p.mlx_lm, s);
            errdefer _ = mlx.mlx_array_free(bt);
            // A per-module `.alpha` tensor is MORE SPECIFIC than a file-wide
            // declaration, so it wins; the file's own metadata is the default
            // for every module that ships none; 1.0 only when the file
            // declares nothing anywhere.
            const scale: f32 = if (p.alpha) |al|
                al / @as(f32, @floatFromInt(full_rank))
            else
                file_scale orelse 1.0;
            try entries.append(allocator, .{
                .module = try allocator.dupe(u8, m.canon),
                .at = at,
                .bt = bt,
                .scale = scale,
            });
        }
    }
    if (lokr_modules > 0) log.info("[lora] {s}: {d} LoKr module(s) at scale {d:.4}\n", .{ std.fs.path.basename(path), lokr_modules, lokr_scale orelse std.math.nan(f32) });
    return .{ .allocator = allocator, .entries = try entries.toOwnedSlice(allocator), .incomplete = incomplete };
}

fn lokrComplete(p: *const Partial) bool {
    const w1 = p.w1.ctx != null or (p.w1_a.ctx != null and p.w1_b.ctx != null);
    const w2 = p.w2.ctx != null or (p.a.ctx != null and p.b.ctx != null);
    return w1 and w2;
}

/// A LoKr module's scale when it carries no `.alpha` tensor: a PEFT config's `alpha / r` scales every module (PEFT's
/// `make_kron`), else the file's declared alpha scales a decomposed factor.
const LokrDefaults = struct { peft: ?f32, file: ?f32 };

/// A PEFT LoKr's `alpha / r`, from the `adapter_config.json` PEFT saves beside its `adapter_model.safetensors` (beside
/// any other file the config is another adapter's); null without one. A config it cannot use, or one scaling modules
/// apart (rank or alpha patterns), is refused by name.
fn peftLokrScale(a: std.mem.Allocator, path: []const u8) !?f32 {
    if (!std.mem.eql(u8, std.fs.path.basename(path), "adapter_model.safetensors")) return null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const body = (siblingConfig(io, a, path) catch return error.LokrBadConfig) orelse return null;
    defer a.free(body);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return error.LokrBadConfig;
    if (doc != .object) return error.LokrBadConfig;
    const o = doc.object;
    if (!std.ascii.eqlIgnoreCase(cfgString(o, "peft_type") orelse "", "LOKR")) return error.LokrBadConfig;
    if (hasPeftPatterns(o)) return error.LokrPeftPattern;
    return alphaRatio(cfgFloat(o, "alpha"), if (cfgInt(o, "r")) |r| @floatFromInt(r) else null) orelse return error.LokrBadConfig;
}

/// The `adapter_config.json` beside `path`, null when there is none. One that is there but is not a regular file
/// (opening a FIFO blocks) or cannot be read is an error, never a missing config.
fn siblingConfig(io: std.Io, a: std.mem.Allocator, path: []const u8) !?[]u8 {
    var dir = std.Io.Dir.openDirAbsolute(io, std.fs.path.dirname(path) orelse return null, .{}) catch return error.BadAdapterConfig;
    defer dir.close(io);
    const st = dir.statFile(io, "adapter_config.json", .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return error.BadAdapterConfig,
    };
    if (st.kind != .file) return error.BadAdapterConfig;
    return dir.readFileAlloc(io, "adapter_config.json", a, .limited(1 << 20)) catch return error.BadAdapterConfig;
}

/// PEFT's per-module `rank_pattern` / `alpha_pattern`: modules scaled apart, which no one net scale serves.
fn hasPeftPatterns(o: std.json.ObjectMap) bool {
    inline for (.{ "rank_pattern", "alpha_pattern" }) |k| if (o.get(k)) |v| {
        if (v == .object and v.object.count() > 0) return true;
    };
    return false;
}

/// One LoKr module as an `Entry`: W1ᵀ in `kron`, W2 in `at`/`bt` like a LoRA pair (`at` alone when W2 is whole).
/// The scale is LyCORIS's: `alpha / rank` of the decomposed factor (W2's first), 1 when both factors are whole;
/// without an `.alpha` tensor, `d`'s.
fn lokrEntry(a: std.mem.Allocator, p: *const Partial, canon: []const u8, s: mlx.mlx_stream, d: LokrDefaults) !Entry {
    var e: Entry = .{ .module = try a.dupe(u8, canon), .at = .{ .ctx = null }, .bt = .{ .ctx = null }, .scale = 1.0 };
    errdefer e.deinit(a);
    if (p.w1.ctx != null) {
        e.kron = try prep(p.w1, true, s);
    } else {
        var w1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w1);
        try mlx.check(mlx.mlx_matmul(&w1, p.w1_a, p.w1_b, s));
        e.kron = try prep(w1, true, s);
    }
    if (p.w2.ctx != null) {
        e.at = try prep(p.w2, true, s);
    } else {
        e.at = try prep(p.a, true, s);
        e.bt = try prep(p.b, true, s);
    }
    const rank: ?c_int = if (p.w2.ctx == null) mlx.getShape(p.a)[0] else if (p.w1.ctx == null) mlx.getShape(p.w1_b)[0] else null;
    if (p.alpha) |al| {
        if (rank) |r| e.scale = al / @as(f32, @floatFromInt(r));
    } else if (d.peft) |sc| {
        e.scale = sc;
    } else if (rank != null) {
        if (d.file) |sc| e.scale = sc;
    }
    return e;
}

const SplitPiece = struct { idx: u2, parts: u2 };

/// `Split` → which piece (`idx` of `parts` equal ones) of a fused source it
/// draws from, or `null` for an already-1:1 (`.none`) match.
fn splitPiece(sp: Split) ?SplitPiece {
    return switch (sp) {
        .none => null,
        .third0 => .{ .idx = 0, .parts = 3 },
        .third1 => .{ .idx = 1, .parts = 3 },
        .third2 => .{ .idx = 2, .parts = 3 },
        .half0 => .{ .idx = 0, .parts = 2 },
        .half1 => .{ .idx = 1, .parts = 2 },
    };
}

/// [n, k] → the `piece.idx`-th of `piece.parts` equal chunks along axis 0, still
/// `[n/parts, k]` and untransposed. Used for the up-projection's output axis —
/// always split for a fused target (mirrors mflux's `_split_qkv_up`). The
/// down-projection is never split this way; see the shared-A note in
/// `loadFile`. A B whose rows do not divide is a corrupt file, not a rounding.
fn sliceRows(w: mlx.mlx_array, piece: SplitPiece, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(w);
    const parts: c_int = piece.parts;
    if (@rem(shape[0], parts) != 0) return error.BadLoraShape;
    const rows = @divExact(shape[0], parts);
    const start = [_]c_int{ rows * @as(c_int, piece.idx), 0 };
    const stop = [_]c_int{ rows * (@as(c_int, piece.idx) + 1), shape[1] };
    const strides = [_]c_int{ 1, 1 };
    var res = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(res);
    try mlx.check(mlx.mlx_slice(&res, w, &start, 2, &stop, 2, &strides, 2, s));
    return res;
}

/// [n, k] → materialized bf16 [k, n/parts] for one piece, pre-transposed
/// exactly like `prepTransposed`.
fn prepTransposedPiece(w: mlx.mlx_array, piece: SplitPiece, s: mlx.mlx_stream) !mlx.mlx_array {
    const rows = try sliceRows(w, piece, s);
    defer _ = mlx.mlx_array_free(rows);
    return prepTransposed(rows, s);
}

fn prepTransposed(w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return prep(w, true, s);
}

/// `w` contiguous in bf16, transposed first when it is in PEFT's orientation.
fn prep(w: mlx.mlx_array, transpose: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    const axes = [_]c_int{ 1, 0 };
    var tensor = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tensor);
    if (transpose) try mlx.check(mlx.mlx_transpose_axes(&tensor, w, &axes, 2, s)) else try mlx.check(mlx.mlx_array_set(&tensor, w));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, tensor, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, c, .bfloat16, s));
    _ = mlx.mlx_array_eval(out); // settle the Load graph on the CPU stream
    return out;
}

// ════════════════════════════════════════════════════════════════════════
// Text-model PEFT adapters (`--lora` / `--lora-module`) and the load-time fold
// ════════════════════════════════════════════════════════════════════════

/// A parsed Hugging Face PEFT `adapter_config.json`. `scale` is the net
/// scaling (`lora_alpha / r`, or `alpha / sqrt(r)` under `use_rslora`).
/// Options this port does not run (DoRA, a rank/alpha pattern) refuse the
/// load by name — never silently ignored.
pub const AdapterConfig = struct {
    r: u32 = 0,
    alpha: f32 = 0,
    scale: f32 = 1,
    targets: [][]const u8 = &.{},
    arena: std.heap.ArenaAllocator,

    pub fn deinit(c: *AdapterConfig) void {
        c.arena.deinit();
    }
};

pub const AdapterConfigError = error{
    BadAdapterConfig,
    AdapterConfigMissing,
    UnsupportedPeftType,
    UnsupportedPeftOption,
};

fn cfgString(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}
fn cfgInt(o: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = o.get(key) orelse return null;
    if (v != .integer) return null;
    return std.math.cast(u32, v.integer) orelse null;
}
fn cfgFloat(o: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}
fn cfgBool(o: std.json.ObjectMap, key: []const u8) ?bool {
    const v = o.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

/// Parse one `adapter_config.json` body. `arena` is returned inside the
/// config (the target names borrow it): the caller owns one `deinit`.
pub fn parseAdapterConfig(a: std.mem.Allocator, json: []const u8) (AdapterConfigError || error{OutOfMemory})!AdapterConfig {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{}) catch return error.BadAdapterConfig;
    if (doc != .object) return error.BadAdapterConfig;
    const o = doc.object;
    if (o.get("peft_type") == null) if (o.get("lora_parameters")) |lp| return mlxLmConfig(o, lp, arena);
    const peft = cfgString(o, "peft_type") orelse return error.BadAdapterConfig;
    if (!std.ascii.eqlIgnoreCase(peft, "LORA")) return error.UnsupportedPeftType;
    const r = cfgInt(o, "r") orelse return error.BadAdapterConfig;
    const alpha = cfgFloat(o, "lora_alpha") orelse return error.BadAdapterConfig;
    if (r == 0 or r > 4096 or !std.math.isFinite(alpha) or alpha <= 0) return error.BadAdapterConfig;
    // A trainable-exponent scaling would change every delta's magnitude; refuse rather than serve it at alpha/r.
    if (cfgBool(o, "use_dora") == true) return error.UnsupportedPeftOption;
    if (hasPeftPatterns(o)) return error.UnsupportedPeftOption;
    const scale: f32 = if (cfgBool(o, "use_rslora") == true)
        alpha / @sqrt(@as(f32, @floatFromInt(r)))
    else
        alpha / @as(f32, @floatFromInt(r));
    var targets: std.ArrayList([]const u8) = .empty;
    const tm = o.get("target_modules") orelse return error.BadAdapterConfig;
    switch (tm) {
        .string => |s| try targets.append(aa, s),
        .array => |arr| for (arr.items) |item| {
            if (item != .string) return error.BadAdapterConfig;
            try targets.append(aa, item.string);
        },
        else => return error.BadAdapterConfig,
    }
    return .{
        .r = r,
        .alpha = alpha,
        .scale = scale,
        .targets = try targets.toOwnedSlice(aa),
        .arena = arena,
    };
}

/// mlx-lm's `adapter_config.json`: `lora_parameters.scale` is the net scaling as trained (mlx-lm multiplies the
/// delta by it, no `/ r`). A `fine_tune_type` other than `lora` (DoRA, full) refuses by name.
fn mlxLmConfig(o: std.json.ObjectMap, lp: std.json.Value, arena: std.heap.ArenaAllocator) AdapterConfigError!AdapterConfig {
    if (cfgString(o, "fine_tune_type")) |ft| if (!std.mem.eql(u8, ft, "lora")) return error.UnsupportedPeftType;
    if (lp != .object) return error.BadAdapterConfig;
    const scale = cfgFloat(lp.object, "scale") orelse return error.BadAdapterConfig;
    if (!std.math.isFinite(scale)) return error.BadAdapterConfig;
    return .{ .r = cfgInt(lp.object, "rank") orelse 0, .scale = scale, .arena = arena };
}

/// An adapter argument names a directory (Hugging Face PEFT, or mlx-lm's `adapters.safetensors`; `adapter_config.json` beside the weights)
/// or a `.safetensors` file (its config in the parent directory). Returns the weights file path, in `a`.
pub fn resolveAdapterWeights(io: std.Io, a: std.mem.Allocator, spec: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, spec, ".safetensors")) {
        try validatePath(spec);
        return a.dupe(u8, spec);
    }
    if (spec.len == 0 or !std.fs.path.isAbsolute(spec)) return error.BadLoraPath;
    var dir = std.Io.Dir.openDirAbsolute(io, spec, .{}) catch return error.BadLoraPath;
    defer dir.close(io);
    for ([_][]const u8{ "adapter_model.safetensors", "vllm/adapter_model.safetensors", "adapters.safetensors" }) |name| {
        const f = dir.openFile(io, name, .{}) catch continue;
        f.close(io);
        return std.fmt.allocPrint(a, "{s}/{s}", .{ spec, name });
    }
    return error.AdapterWeightsMissing;
}

/// Read + parse the `adapter_config.json` beside `weights_path`, and derive the adapter's identity:
/// the config's net scale, and a digest over the config body and the weights file's size (stable for
/// metadata and cache keys; secrets never enter it).
pub fn peekAdapterConfig(io: std.Io, a: std.mem.Allocator, weights_path: []const u8) !struct { scale: f32, digest: u64 } {
    const body = (siblingConfig(io, a, weights_path) catch return error.AdapterConfigMissing) orelse return error.AdapterConfigMissing;
    defer a.free(body);
    var cfg = try parseAdapterConfig(a, body);
    defer cfg.deinit();
    const st = std.Io.Dir.cwd().statFile(io, weights_path, .{}) catch return error.BadLoraPath;
    var h = std.hash.Wyhash.init(0x6c6f_7261_5f63_6667);
    h.update(body);
    h.update(&std.mem.toBytes(st.size));
    return .{ .scale = cfg.scale, .digest = h.final() };
}

/// One loaded text-model adapter: the parsed file, its config's net scale and identity.
pub const LoadedAdapter = struct {
    file: File,
    /// The weights file's basename (owned).
    name: []u8,
    scale: f32,
    digest: u64,
};

/// Load one PEFT text adapter. `strict` turns every silent skip of the media
/// loader into a named refusal: an unmapped module key (`tableHasCanonical`),
/// a pair with a missing side, a rank mismatch, or an empty file fails the
/// load — an adapter half-served is worse than one refused. `scale_override`
/// (the CLI's `:scale`) replaces the config's net scaling.
pub fn loadPeft(
    io: std.Io,
    allocator: std.mem.Allocator,
    spec: []const u8,
    arch: Arch,
    scale_override: ?f32,
    strict: bool,
) !LoadedAdapter {
    const weights = try resolveAdapterWeights(io, allocator, spec);
    defer allocator.free(weights);
    const peeked = try peekAdapterConfig(io, allocator, weights);
    var file = try loadFile(allocator, weights, arch);
    errdefer file.deinit();
    if (strict) {
        if (file.entries.len == 0) return error.EmptyAdapter;
        if (file.incomplete > 0) return error.IncompleteAdapter;
        for (file.entries) |*e| {
            if (!tableHasCanonical(e.module, arch)) return error.UnknownAdapterModule;
            if (mlx.getShape(e.at)[1] != mlx.getShape(e.bt)[0]) return error.BadLoraShape;
        }
    }
    // Every entry's net scaling is the config's `alpha / r` (a PEFT file's
    // entries carry no alpha of their own — the media file-scale default 1.0
    // would quarter a common alpha-4 rank-8 adapter). The CLI's override
    // replaces the config's scaling outright.
    for (file.entries) |*e| e.scale = scale_override orelse peeked.scale;
    return .{
        .file = file,
        .name = try allocator.dupe(u8, std.fs.path.basename(weights)),
        .scale = scale_override orelse peeked.scale,
        .digest = peeked.digest,
    };
}

/// A plugin's launch `--lora`, attached unfused: the plugin walks its layers and `one`s (or `ref`s and `set`s) each
/// projection; `finish` refuses modules no projection took and publishes the adapter's identity.
pub const LaunchAttach = struct {
    ad: LoadedAdapter,
    act: mlx.mlx_dtype,
    s: mlx.mlx_stream,
    taken: usize = 0,
    n: usize = 0,
    skipped: usize = 0,
    rotated: usize = 0,
    nb: [128]u8 = undefined,

    /// Null when the launch names no adapter for `model_dir`; a `--lora-module` alias is refused by name.
    pub fn open(model_dir: []const u8, arch: Arch, act: mlx.mlx_dtype, s: mlx.mlx_stream) !?LaunchAttach {
        const lv = launchFor(model_dir);
        if (!lv.any()) return null;
        if (lv.modules.len > 0) {
            log.err("[lora] {s}: --lora-module is not served on {s}; pass the adapter as --lora\n", .{ model_dir, @tagName(arch) });
            return error.LoraModules;
        }
        const single = lv.single.?;
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .ad = try loadPeft(io, std.heap.c_allocator, single.path, arch, single.scale, true), .act = act, .s = s };
    }

    pub fn deinit(a: *LaunchAttach) void {
        std.heap.c_allocator.free(a.ad.name);
        a.ad.file.deinit();
    }

    /// The ref for `layers.<i>.<name>` on a projection `[in -> out]`, A rotated by `signs` when given; null when the
    /// adapter names none. A shape that does not fit fails the load.
    pub fn ref(a: *LaunchAttach, i: usize, name: []const u8, in: c_int, out: c_int, signs: ?mlx.mlx_array, block: c_int) !?Ref {
        const module = try std.fmt.bufPrint(&a.nb, "layers.{d}.{s}", .{ i, name });
        const e = a.ad.file.find(module) orelse return null;
        a.taken += 1;
        const ash = mlx.getShape(e.at);
        const bsh = mlx.getShape(e.bt);
        if (ash[0] != in or bsh[1] != out) {
            log.err("[lora] {s}: A {any} / B {any} do not fit the projection [{d} -> {d}]\n", .{ module, ash, bsh, in, out });
            return error.LoraShape;
        }
        if (signs != null) a.rotated += 1;
        return try textRef(e.at, e.bt, signs, block, e.scale, a.act, a.s);
    }

    /// `layers.<i>.<name>` on the `Linear` `l`, when the adapter names it: its ref, set on `l`.
    pub fn one(a: *LaunchAttach, owner: anytype, i: usize, name: []const u8, l: anytype, block: c_int) !void {
        if (l.w.ctx == null) return;
        const in, const out = try projDims(l);
        const signs: ?mlx.mlx_array = if (l.rotatesInput()) l.signs else null;
        if (try a.ref(i, name, in, out, signs, block)) |r| try a.set(owner, l, r);
    }

    /// Accept `layers.<i>.<name>` as a no-op when the pack does not project it (e.g. KV-shared or K=V).
    pub fn skip(a: *LaunchAttach, i: usize, name: []const u8) !void {
        const module = try std.fmt.bufPrint(&a.nb, "layers.{d}.{s}", .{ i, name });
        if (a.ad.file.find(module) == null) return;
        a.taken += 1;
        a.skipped += 1;
    }

    /// Gives `r`'s arrays to `owner` (`own(Array) !void`), or frees them when that fails, and serves `r` on `l`.
    pub fn set(a: *LaunchAttach, owner: anytype, l: anytype, r: Ref) !void {
        owner.own(r.at) catch |e| {
            _ = mlx.mlx_array_free(r.at);
            _ = mlx.mlx_array_free(r.bt);
            return e;
        };
        owner.own(r.bt) catch |e| {
            _ = mlx.mlx_array_free(r.bt);
            return e;
        };
        l.lora_refs[0] = r;
        l.lora_count = 1;
        a.n += 1;
    }

    pub fn finish(a: *LaunchAttach, model_dir: []const u8) !void {
        if (a.taken != a.ad.file.entries.len) {
            log.err("[lora] {s}: {d} of {d} adapter modules name no projection of this pack\n", .{ a.ad.name, a.ad.file.entries.len - a.taken, a.ad.file.entries.len });
            return error.LoraUnmatched;
        }
        const meta = try std.heap.c_allocator.alloc(AdapterMeta, 1);
        meta[0] = .{ .alias = "", .name = try std.heap.c_allocator.dupe(u8, a.ad.name), .scale = a.ad.scale, .folded = false, .digest = a.ad.digest };
        publishProps(model_dir, meta);
        log.info("[lora] attached {d} projections/groups ({d} with A rotated into the Hadamard basis, {d} skipped as no-ops), scale {d}, {s}\n", .{ a.n, a.rotated, a.skipped, a.ad.scale, @tagName(a.act) });
    }
};

/// `[in, out]` of a stored projection: a dense weight is kept transposed; a quantized one is `[out, packed in]`, its
/// in-width its sign vector's or the columns unpacked. An outside or block-scaled fp8 (`bits` 0) one has none here.
pub fn projDims(l: anytype) ![2]c_int {
    if (l.ext != null) return error.LoraUnsupportedLayout;
    const sh = mlx.getShape(l.w);
    if (l.s.ctx == null) return .{ sh[0], sh[1] };
    if (l.signs.ctx != null) return .{ @intCast(mlx.mlx_array_size(l.signs)), sh[0] };
    if (l.bits == 0) return error.LoraUnsupportedLayout;
    return .{ @divExact(sh[sh.len - 1] * 32, @as(c_int, @intCast(l.bits))), sh[0] };
}

/// A projection's served ref, null when unadapted.
pub fn refOf(l: anytype) ?*const Ref {
    return if (l.lora_count > 0) &l.lora_refs[0] else null;
}

/// Whether `module` is one of `arch`'s canonical names (rendered, not an alias): the strict gate
/// a text load runs, so a tensor no linear answers to refuses the adapter instead of passing through.
fn tableHasCanonical(module: []const u8, arch: Arch) bool {
    for (archTable(arch)) |row| {
        if (matchTemplate(module, row.canonical) != null) return true;
    }
    return false;
}

/// How a caller stores a dense projection's weight. `out_in` is the released layout (inkling2's packs,
/// read by its own joined GEMM); `in_out` is pre-transposed at load, which is what `qmatmulBits`'s dense
/// arm contracts with one `matmul`. The fold must land in the caller's frame: MLX cannot infer it, and
/// guessing leaves a transposed delta that only square projections survive.
pub const WeightFrame = enum { out_in, in_out };

/// `W' = W + scale·(Aᵀ@Bᵀ)` folded into a dense base weight held in `frame`. The refs are PEFT's own
/// orientation (`at` `[in, r]`, `bt` `[r, out]`) and multiply into either frame. The delta is computed in
/// float32, added, and rounded back to the weight's dtype once, so the base GEMM stays one fused kernel
/// and the runtime pays nothing. Returns a new handle (`w` is borrowed; the caller frees its own).
pub fn foldDense(w: mlx.mlx_array, ref: Ref, frame: WeightFrame, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(w);
    const ar = mlx.getShape(ref.at); // [in, r]
    const bc = mlx.getShape(ref.bt); // [r, out]
    // A weight in another frame, or an adapter from another model, refuses HERE: MLX would raise the
    // shape error mid-load, where it reads as a broken loader — and silently pass a square projection.
    const ok = switch (frame) {
        .in_out => sh.len == 2 and sh[0] == ar[0] and sh[1] == bc[1],
        .out_in => sh.len == 2 and sh[0] == bc[1] and sh[1] == ar[0],
    };
    if (!ok) return error.NotADenseProjection;
    const axes = [_]c_int{ 1, 0 };
    var af = mlx.mlx_array_new(); // f32, [in, r] (or [r, in] when flipped below)
    var bf = mlx.mlx_array_new(); // f32, [r, out] (or [out, r])
    var d = mlx.mlx_array_new(); // f32, the weight's own frame
    const sc = mlx.mlx_array_new_float(ref.scale);
    var scaled = mlx.mlx_array_new();
    var wf = mlx.mlx_array_new();
    var sum = mlx.mlx_array_new();
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    errdefer _ = mlx.mlx_array_free(sc);
    errdefer _ = mlx.mlx_array_free(af);
    errdefer _ = mlx.mlx_array_free(bf);
    errdefer _ = mlx.mlx_array_free(d);
    errdefer _ = mlx.mlx_array_free(scaled);
    errdefer _ = mlx.mlx_array_free(wf);
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_astype(&af, ref.at, .float32, s));
    try mlx.check(mlx.mlx_astype(&bf, ref.bt, .float32, s));
    if (frame == .in_out) {
        try mlx.check(mlx.mlx_matmul(&d, af, bf, s)); // [in, r] @ [r, out]
    } else {
        var at_t = mlx.mlx_array_new();
        var bt_t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(at_t);
        errdefer _ = mlx.mlx_array_free(bt_t);
        try mlx.check(mlx.mlx_transpose_axes(&at_t, af, &axes, 2, s)); // [r, in]
        try mlx.check(mlx.mlx_transpose_axes(&bt_t, bf, &axes, 2, s)); // [out, r]
        try mlx.check(mlx.mlx_matmul(&d, bt_t, at_t, s)); // [out, in]
        _ = mlx.mlx_array_free(at_t);
        _ = mlx.mlx_array_free(bt_t);
    }
    try mlx.check(mlx.mlx_multiply(&scaled, d, sc, s));
    try mlx.check(mlx.mlx_astype(&wf, w, .float32, s));
    try mlx.check(mlx.mlx_add(&sum, wf, scaled, s));
    try mlx.check(mlx.mlx_astype(&out, sum, mlx.mlx_array_dtype(w), s));
    _ = mlx.mlx_array_eval(out);
    _ = mlx.mlx_array_free(af);
    _ = mlx.mlx_array_free(bf);
    _ = mlx.mlx_array_free(d);
    _ = mlx.mlx_array_free(sc);
    _ = mlx.mlx_array_free(scaled);
    _ = mlx.mlx_array_free(wf);
    _ = mlx.mlx_array_free(sum);
    return out;
}

test "foldDense refuses the wrong frame and an adapter from another model, naming neither by shape luck" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try clearMlxError();
    var wv: [24]f32 = @splat(0.1);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // A [16, 64] weight (out, in) with an adapter whose in = 64, out = 16.
    const w_out_in = mlx.mlx_array_new_data(&wv, &[_]c_int{ 16, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_out_in);
    const w_in_out = mlx.mlx_array_new_data(&wv, &[_]c_int{ 64, 16 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_in_out);
    const a_ = mlx.mlx_array_new_data(&wv, &[_]c_int{ 64, 1 }, 2, .float32); // at [in, r]
    defer _ = mlx.mlx_array_free(a_);
    const b_ = mlx.mlx_array_new_data(&wv, &[_]c_int{ 1, 16 }, 2, .float32); // bt [r, out]
    defer _ = mlx.mlx_array_free(b_);
    const ref: Ref = .{ .at = a_, .bt = b_, .scale = 1 };
    // Each frame takes its own weight; the other one is the transpose, and must refuse.
    try testing.expectError(error.NotADenseProjection, foldDense(w_in_out, ref, .out_in, s));
    try testing.expectError(error.NotADenseProjection, foldDense(w_out_in, ref, .in_out, s));
    try testing.expectError(error.NotADenseProjection, foldDense(w_out_in, .{ .at = b_, .bt = a_, .scale = 1 }, .out_in, s));
    const f1 = try foldDense(w_out_in, ref, .out_in, s);
    defer _ = mlx.mlx_array_free(f1);
    const f2 = try foldDense(w_in_out, ref, .in_out, s);
    defer _ = mlx.mlx_array_free(f2);
}

// ── the launch's adapter request ──

/// `--lora`: the adapter applied to every forward of `--model`. `scale` is the CLI's `:scale`
/// override only — null reads the adapter config's own net scaling.
pub const LaunchSingle = struct { path: []const u8, scale: ?f32 = null };

/// `<path>[:<scale>]`: a CLI adapter spec. The suffix reads as a scale only when it parses as a
/// float, so a path whose last segment carries a colon still names a file.
pub fn parseSpec(spec: []const u8) !struct { path: []const u8, scale: ?f32 } {
    if (spec.len == 0) return error.EmptyLoraSpec;
    if (std.mem.lastIndexOfScalar(u8, spec, ':')) |c| {
        const s = std.fmt.parseFloat(f32, spec[c + 1 ..]) catch return .{ .path = spec, .scale = null };
        if (c == 0 or s <= 0 or !std.math.isFinite(s)) return error.BadLoraScale;
        return .{ .path = spec[0..c], .scale = s };
    }
    return .{ .path = spec, .scale = null };
}
/// `--lora-module alias=path[:scale]`: one resident base model serves the vanilla id and each alias,
/// routed by the request's `model` field. `id` (of `alias`) is the per-request adapter identity and
/// the prefix-cache variant; `digest` is the adapter file's identity (`peekAdapterConfig`).
pub const LaunchModule = struct { alias: []const u8, path: []const u8, scale: ?f32 = null, id: u64 = 0, digest: u64 = 0 };

/// Whether a `--lora-module` alias would shadow a real model id (the primary `--model`'s id or a
/// discovered id): the registry id wins at resolve time, so such an alias can never serve its
/// adapter and the launch refuses instead of letting the flag lie.
pub fn aliasShadows(alias: []const u8, primary: []const u8, discovered: []const []const u8) bool {
    if (std.mem.eql(u8, alias, primary)) return true;
    for (discovered) |id| if (std.mem.eql(u8, alias, id)) return true;
    return false;
}

pub const LaunchView = struct {
    single: ?LaunchSingle = null,
    modules: []const LaunchModule = &.{},

    pub fn any(v: LaunchView) bool {
        return v.single != null or v.modules.len > 0;
    }
};

const LaunchState = struct {
    /// The base model dir the launch configures (`--model`); adapters apply to loads of this dir only.
    model_dir: []const u8 = "",
    single: ?LaunchSingle = null,
    modules: [MAX_LORAS]LaunchModule = undefined,
    module_count: usize = 0,
};

pub const launch_shared = @import("../util/shared.zig").Shared(LaunchState, "lora_launch", .{}, @This());

/// Startup (main.zig): store the parsed launch. The paths and the module slice are argv-backed and
/// process-lifetime; nothing here is freed.
pub fn setLaunch(model_dir: []const u8, single: ?LaunchSingle, modules: []const LaunchModule) void {
    const st = launch_shared.get();
    st.* = .{ .model_dir = model_dir, .single = single, .module_count = @min(modules.len, MAX_LORAS) };
    @memcpy(st.modules[0..st.module_count], modules[0..st.module_count]);
}

/// What the launch configured for a load of `model_dir` (a plugin's `load`, the engine's cache
/// namespace, the host's metadata): empty when the launch named no adapters or a different model.
/// A `--model` given as a relative path still matches the registry's absolute one, via realpath.
pub fn launchFor(model_dir: []const u8) LaunchView {
    const st = launch_shared.get();
    if (st.model_dir.len == 0 or !dirMatches(st.model_dir, model_dir)) return .{};
    return .{ .single = st.single, .modules = st.modules[0..st.module_count] };
}

/// `propsFor` matches the same way `launchFor` does.
pub fn propsFor(model_dir: []const u8) []const AdapterMeta {
    const st = props_shared.get();
    if (st.model_dir.len == 0 or !dirMatches(st.model_dir, model_dir)) return &.{};
    return st.adapters;
}

/// Same dir, by bytes or by resolved path (a load's `model_dir` is the registry's absolute path; the
/// launch's `--model` is whatever the user typed). Runs at load/list frequency only.
pub fn dirMatches(stored: []const u8, asked: []const u8) bool {
    if (std.mem.eql(u8, stored, asked)) return true;
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    var ab: [std.fs.max_path_bytes]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const s = cwd.realPathFile(io, stored, &sb) catch return false;
    const a = cwd.realPathFile(io, asked, &ab) catch return false;
    return std.mem.eql(u8, sb[0..s], ab[0..a]);
}

/// The adapter id a request's `model` field selects (`--lora-module` alias), 0 when it names none.
pub fn serverAdapterId(model_name: []const u8) u64 {
    const st = launch_shared.get();
    for (st.modules[0..st.module_count]) |m| {
        if (std.mem.eql(u8, m.alias, model_name)) return m.id;
    }
    return 0;
}

/// An alias's base model dir, for `resolveRequestModelId` to resolve through the registry.
pub fn serverAliasBase(model_name: []const u8) ?[]const u8 {
    const st = launch_shared.get();
    if (st.model_dir.len == 0) return null;
    for (st.modules[0..st.module_count]) |m| {
        if (std.mem.eql(u8, m.alias, model_name)) return st.model_dir;
    }
    return null;
}

/// An alias's stable per-process adapter id (`LaunchModule.id`).
pub fn aliasId(alias: []const u8) u64 {
    return std.hash.Wyhash.hash(0x6c6f_7261_616c_6961, alias);
}

/// What a plugin that loaded the launch's adapters reports (`/props`, `/v1/models`): identity only —
/// the weights file's basename, the net scale, the digest and whether it folded at load — never a
/// path. The plugin publishes at load (names are process-lifetime allocations); the engine reads it
/// for the model it is asked about.
pub const AdapterMeta = struct { alias: []const u8, name: []const u8, scale: f32, folded: bool, digest: u64 };

const PropsState = struct { model_dir: []const u8 = "", adapters: []const AdapterMeta = &.{} };

pub const props_shared = @import("../util/shared.zig").Shared(PropsState, "lora_props", .{}, @This());

/// Publish a load's adapter identity. The published slice and names are NOT freed (bounded by
/// `MAX_LORAS` + 1 per load, process-lifetime): a `/props` read between an unload and the next
/// publish must not see a dangling pointer.
pub fn publishProps(model_dir: []const u8, adapters: []const AdapterMeta) void {
    props_shared.get().* = .{ .model_dir = model_dir, .adapters = adapters };
}

/// The launch's `--lora-module` aliases (`/v1/models` extra rows); empty without a launch.
pub fn launchModules() []const LaunchModule {
    const st = launch_shared.get();
    return st.modules[0..st.module_count];
}

/// The launch's base model dir (`--model`); empty = none.
pub fn launchModelDir() []const u8 {
    return launch_shared.get().model_dir;
}

/// A layout-namespace suffix for the launch's adapters on `model_dir` (hex ids, stable per alias set),
/// null when the launch names none for it: the SSD KV tier gets each launch its own root.
pub fn launchNamespace(buf: []u8, model_dir: []const u8) ?[]const u8 {
    const st = launch_shared.get();
    if (st.module_count == 0 and st.single == null) return null;
    if (!dirMatches(st.model_dir, model_dir)) return null;
    var h = std.hash.Wyhash.init(0x6c6f_7261_6e73);
    if (st.single) |s| hashAdapter(&h, s.path, s.scale);
    for (st.modules[0..st.module_count]) |m| {
        h.update(m.alias);
        hashAdapter(&h, m.path, m.scale);
    }
    return std.fmt.bufPrint(buf, "lora-launch-{x:0>16}", .{h.final()}) catch null;
}

/// An adapter's cache identity: its spec, the CLI scale, the config digest and the weights file's mtime, so a
/// rescaled or retrained adapter at the same path never reads another's K/V. An unreadable one fails its load.
fn hashAdapter(h: *std.hash.Wyhash, path: []const u8, scale: ?f32) void {
    h.update(path);
    h.update(&std.mem.toBytes(scale orelse 0));
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = std.heap.c_allocator;
    const weights = resolveAdapterWeights(io, a, path) catch return;
    defer a.free(weights);
    const peeked = peekAdapterConfig(io, a, weights) catch return;
    const st = std.Io.Dir.cwd().statFile(io, weights, .{}) catch return;
    h.update(&std.mem.toBytes(peeked.digest));
    h.update(&std.mem.toBytes(st.mtime.nanoseconds));
}

// ════════════════════════════════════════════════════════════════════════
// Tests
// ════════════════════════════════════════════════════════════════════════

const testing = std.testing;

test "parseKey classifies diffusers + kohya LoRA keys and strips wrappers" {
    // diffusers A/B with transformer. prefix
    const a = parseKey("transformer.transformer_blocks.3.attn.to_q.lora_A.weight").?;
    try testing.expectEqualStrings("transformer_blocks.3.attn.to_q", a.module);
    try testing.expectEqual(Role.a, a.role);
    const b = parseKey("transformer.transformer_blocks.3.attn.to_q.lora_B.weight").?;
    try testing.expectEqual(Role.b, b.role);
    // to_out.0 normalization
    const o = parseKey("transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight").?;
    try testing.expectEqualStrings("transformer_blocks.0.attn.to_out", o.module);
    // kohya-style down/up aliases, no prefix
    const d = parseKey("single_transformer_blocks.7.attn.to_out.lora_down.weight").?;
    try testing.expectEqual(Role.a, d.role);
    try testing.expectEqualStrings("single_transformer_blocks.7.attn.to_out", d.module);
    const u = parseKey("blocks.2.mlp.gate.lora_up.weight").?;
    try testing.expectEqual(Role.b, u.role);
    // alpha
    const al = parseKey("blocks.2.mlp.gate.alpha").?;
    try testing.expectEqual(Role.alpha, al.role);
    try testing.expectEqualStrings("blocks.2.mlp.gate", al.module);
    // non-LoRA keys are ignored
    try testing.expect(parseKey("blocks.2.mlp.gate.weight") == null);
    try testing.expect(parseKey("bn.running_mean") == null);
    // LoKr: W2's down/up parse as a/b, flagged; SimpleTuner's flat `lycoris_` prefix
    const w2b = parseKey("transformer_blocks.0.attn.to_out.0.lokr_w2_b").?;
    try testing.expect(w2b.role == .a and w2b.lokr);
    try testing.expectEqualStrings("transformer_blocks.0.attn.to_out", w2b.module);
    const ly = parseKey("lycoris_transformer_blocks_0_ff_context_linear_in.lokr_w1").?;
    try testing.expect(ly.role == .w1 and ly.flat and ly.lokr);
    try testing.expectEqualStrings("transformer_blocks_0_ff_context_linear_in", ly.module);
}

/// A shard neighbour's latched MLX error would otherwise fail this test's first op and read as our
/// own crash: take it, then check the slate really is clean.
fn clearMlxError() !void {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    try testing.expect(!mlx.errorPending());
}

test "delta computes scale·(x@Aᵀ)@Bᵀ" {
    try clearMlxError();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // x [1,2] = [1,2]; A [1,2] (r=1,in=2) → at [2,1] = [[3],[4]];
    // B [2,1] (out=2,r=1) → bt [1,2] = [[5,6]]. x@at = 11; delta = 2·[55,66].
    const xv = [_]f32{ 1, 2 };
    const xs = [_]c_int{ 1, 2 };
    const x = mlx.mlx_array_new_data(&xv, &xs, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    const atv = [_]f32{ 3, 4 };
    const ats = [_]c_int{ 2, 1 };
    const at = mlx.mlx_array_new_data(&atv, &ats, 2, .float32);
    defer _ = mlx.mlx_array_free(at);
    const btv = [_]f32{ 5, 6 };
    const bts = [_]c_int{ 1, 2 };
    const bt = mlx.mlx_array_new_data(&btv, &bts, 2, .float32);
    defer _ = mlx.mlx_array_free(bt);
    const d = try delta(x, .{ .at = at, .bt = bt, .scale = 2.0 }, s);
    defer _ = mlx.mlx_array_free(d);
    _ = mlx.mlx_array_eval(d);
    const dd = mlx.mlx_array_data_float32(d) orelse return error.NoData;
    try testing.expectApproxEqAbs(@as(f32, 110), dd[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 132), dd[1], 1e-4);
}

test "delta applies a LoKr as kron(W1, W2) without forming it, W2 whole or low-rank" {
    try clearMlxError();
    const s = mlx.mlx_default_cpu_stream_new(); // exact f32 matmuls: the bar is the product, not TF32
    defer _ = mlx.mlx_stream_free(s);
    const p = 2;
    const q = 3;
    const m = 4;
    const n = 5;
    const r = 2;
    const rows = 2;
    var w1: [p * q]f32 = undefined;
    var up: [m * r]f32 = undefined;
    var down: [r * n]f32 = undefined;
    var xv: [rows * q * n]f32 = undefined;
    for (&w1, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.5 - 1.0;
    for (&up, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 3)) - 0.75;
    for (&down, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) * 0.25 + 0.5;
    for (&xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.125 - 0.25;
    var w2: [m * n]f32 = undefined;
    for (0..m) |k| for (0..n) |l| {
        var acc: f32 = 0;
        for (0..r) |z| acc += up[k * r + z] * down[z * n + l];
        w2[k * n + l] = acc;
    };
    var want: [rows * p * m]f32 = undefined;
    for (0..rows) |row| for (0..p) |i| for (0..m) |k| {
        var acc: f32 = 0;
        for (0..q) |j| for (0..n) |l| {
            acc += w1[i * q + j] * w2[k * n + l] * xv[row * q * n + j * n + l];
        };
        want[row * p * m + i * m + k] = 0.5 * acc;
    };
    var w1t: [q * p]f32 = undefined;
    for (0..p) |i| for (0..q) |j| {
        w1t[j * p + i] = w1[i * q + j];
    };
    var w2t: [n * m]f32 = undefined;
    for (0..m) |k| for (0..n) |l| {
        w2t[l * m + k] = w2[k * n + l];
    };
    var downt: [n * r]f32 = undefined;
    for (0..r) |z| for (0..n) |l| {
        downt[l * r + z] = down[z * n + l];
    };
    var upt: [r * m]f32 = undefined;
    for (0..m) |k| for (0..r) |z| {
        upt[z * m + k] = up[k * r + z];
    };
    const kron = mlx.mlx_array_new_data(&w1t, &[_]c_int{ q, p }, 2, .float32);
    defer _ = mlx.mlx_array_free(kron);
    const whole = mlx.mlx_array_new_data(&w2t, &[_]c_int{ n, m }, 2, .float32);
    defer _ = mlx.mlx_array_free(whole);
    const at = mlx.mlx_array_new_data(&downt, &[_]c_int{ n, r }, 2, .float32);
    defer _ = mlx.mlx_array_free(at);
    const bt = mlx.mlx_array_new_data(&upt, &[_]c_int{ r, m }, 2, .float32);
    defer _ = mlx.mlx_array_free(bt);
    const x = mlx.mlx_array_new_data(&xv, &[_]c_int{ 1, rows, q * n }, 3, .float32);
    defer _ = mlx.mlx_array_free(x);
    const refs = [_]Ref{
        .{ .at = whole, .bt = .{ .ctx = null }, .kron = kron, .scale = 0.5 },
        .{ .at = at, .bt = bt, .kron = kron, .scale = 0.5 },
    };
    for (refs) |ref| {
        const d = try delta(x, ref, s);
        defer _ = mlx.mlx_array_free(d);
        try testing.expectEqualSlices(c_int, &.{ 1, rows, p * m }, mlx.getShape(d));
        _ = mlx.mlx_array_eval(d);
        const got = mlx.mlx_array_data_float32(d) orelse return error.NoData;
        for (want, 0..) |w, i| try testing.expectApproxEqAbs(w, got[i], 1e-4);
    }
    const narrow = mlx.mlx_array_new_data(&xv, &[_]c_int{ 1, q * n - 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(narrow);
    try testing.expectError(error.BadLoraShape, delta(narrow, refs[0], s));
}

test "anyActive: a stack is active only through a nonzero scale" {
    const z = std.mem.zeroes(Ref);
    var on = z;
    on.scale = 0.5;
    var neg = z;
    neg.scale = -1.0;
    try std.testing.expect(!anyActive(&.{}));
    try std.testing.expect(!anyActive(&.{ z, z }));
    try std.testing.expect(anyActive(&.{ z, on }));
    try std.testing.expect(anyActive(&.{neg}));
    var slot: Slot = .{};
    slot.set(&.{ z, z });
    try std.testing.expect(!slot.isActive());
    slot.set(&.{ z, on });
    try std.testing.expect(slot.isActive());
}

test "deltaSum adds every attached adapter's delta — the whole point of stacking" {
    try clearMlxError();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // Same x/A/B as the single-delta test above, so the arithmetic is already
    // known: one ref at scale 2 gives [110, 132]. Stacking the SAME ref at
    // scale 1 must add exactly half of it again — summed, never merged, so
    // order cannot matter.
    const xv = [_]f32{ 1, 2 };
    const xs = [_]c_int{ 1, 2 };
    const x = mlx.mlx_array_new_data(&xv, &xs, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    const atv = [_]f32{ 3, 4 };
    const ats = [_]c_int{ 2, 1 };
    const at = mlx.mlx_array_new_data(&atv, &ats, 2, .float32);
    defer _ = mlx.mlx_array_free(at);
    const btv = [_]f32{ 5, 6 };
    const bts = [_]c_int{ 1, 2 };
    const bt = mlx.mlx_array_new_data(&btv, &bts, 2, .float32);
    defer _ = mlx.mlx_array_free(bt);

    const refs = [_]Ref{
        .{ .at = at, .bt = bt, .scale = 2.0 },
        .{ .at = at, .bt = bt, .scale = 1.0 },
    };
    const d = try deltaSum(x, &refs, s);
    defer _ = mlx.mlx_array_free(d);
    _ = mlx.mlx_array_eval(d);
    const dd = mlx.mlx_array_data_float32(d) orelse return error.NoData;
    try testing.expectApproxEqAbs(@as(f32, 165), dd[0], 1e-3); // 110 + 55
    try testing.expectApproxEqAbs(@as(f32, 198), dd[1], 1e-3); // 132 + 66

    // Reversed order is the same sum (no "last one wins" merge semantics).
    const rev = [_]Ref{ refs[1], refs[0] };
    const d2 = try deltaSum(x, &rev, s);
    defer _ = mlx.mlx_array_free(d2);
    _ = mlx.mlx_array_eval(d2);
    const dd2 = mlx.mlx_array_data_float32(d2) orelse return error.NoData;
    try testing.expectApproxEqAbs(dd[0], dd2[0], 1e-3);
    try testing.expectApproxEqAbs(dd[1], dd2[1], 1e-3);

    // One adapter must be identical to the un-stacked path.
    const one = try deltaSum(x, refs[0..1], s);
    defer _ = mlx.mlx_array_free(one);
    _ = mlx.mlx_array_eval(one);
    const od = mlx.mlx_array_data_float32(one) orelse return error.NoData;
    try testing.expectApproxEqAbs(@as(f32, 110), od[0], 1e-4);
}

test "addTo equals y + deltaSum in y's dtype, for one adapter and a stack" {
    try clearMlxError();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const M = 70;
    const K = 96;
    const R = 8;
    const N = 80;
    const mk = struct {
        fn f(rows: c_int, cols: c_int, seed: f32, dt: mlx.mlx_dtype, sm: mlx.mlx_stream) !mlx.mlx_array {
            var host: [M * 100]f32 = undefined;
            const n: usize = @intCast(rows * cols);
            for (host[0..n], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37 + seed);
            const shape = [_]c_int{ rows, cols };
            const f32a = mlx.mlx_array_new_data(&host, &shape, 2, .float32);
            defer _ = mlx.mlx_array_free(f32a);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&out, f32a, dt, sm));
            return out;
        }
    }.f;
    const x = try mk(M, K, 0.1, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x);
    const y = try mk(M, N, 0.7, .bfloat16, s);
    defer _ = mlx.mlx_array_free(y);
    const at0 = try mk(K, R, 1.3, .bfloat16, s);
    defer _ = mlx.mlx_array_free(at0);
    const bt0 = try mk(R, N, 2.1, .bfloat16, s);
    defer _ = mlx.mlx_array_free(bt0);
    const at1 = try mk(K, R, 3.3, .bfloat16, s);
    defer _ = mlx.mlx_array_free(at1);
    const bt1 = try mk(R, N, 4.1, .bfloat16, s);
    defer _ = mlx.mlx_array_free(bt1);
    const refs = [_]Ref{
        .{ .at = at0, .bt = bt0, .scale = 0.5 },
        .{ .at = at1, .bt = bt1, .scale = 1.25 },
    };
    for ([_]usize{ 1, 2 }) |n_refs| {
        const got = try addTo(y, x, refs[0..n_refs], s);
        defer _ = mlx.mlx_array_free(got);
        const d = try deltaSum(x, refs[0..n_refs], s);
        defer _ = mlx.mlx_array_free(d);
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_add(&want, y, d, s));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got));
        var g32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g32);
        var w32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w32);
        try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
        try mlx.check(mlx.mlx_astype(&w32, want, .float32, s));
        _ = mlx.mlx_array_eval(g32);
        _ = mlx.mlx_array_eval(w32);
        const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
        const wp = mlx.mlx_array_data_float32(w32) orelse return error.NoData;
        var max_abs: f32 = 0;
        for (0..M * N) |i| {
            try testing.expect(std.math.isFinite(gp[i]));
            max_abs = @max(max_abs, @abs(gp[i] - wp[i]));
        }
        // bf16 has 8 mantissa bits; both arms round, addTo once and deltaSum twice.
        try testing.expect(max_abs < 0.35);
    }
}

test "addTo rounds y once for a stack: two adapters at 1.0 equal one at 2.0" {
    try clearMlxError();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const full = struct {
        fn f(rows: c_int, cols: c_int, v: f32, sm: mlx.mlx_stream) !mlx.mlx_array {
            const shape = [_]c_int{ rows, cols };
            const val = mlx.mlx_array_new_float(v);
            defer _ = mlx.mlx_array_free(val);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_full(&out, &shape, 2, val, .bfloat16, sm));
            return out;
        }
    }.f;
    // Each adapter adds 0.75 to 256, under half of bf16's ulp of 2 there; their sum 1.5 is over it.
    const x = try full(4, 8, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const y = try full(4, 16, 256.0, s);
    defer _ = mlx.mlx_array_free(y);
    const at = try full(8, 2, 0.0625, s);
    defer _ = mlx.mlx_array_free(at);
    const bt = try full(2, 16, 0.75, s);
    defer _ = mlx.mlx_array_free(bt);
    const one = Ref{ .at = at, .bt = bt, .scale = 1.0 };
    const two = Ref{ .at = at, .bt = bt, .scale = 2.0 };
    const stacked = try addTo(y, x, &[_]Ref{ one, one }, s);
    defer _ = mlx.mlx_array_free(stacked);
    const single = try addTo(y, x, &[_]Ref{two}, s);
    defer _ = mlx.mlx_array_free(single);
    for ([_]mlx.mlx_array{ stacked, single }) |got| {
        var g32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g32);
        try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
        _ = mlx.mlx_array_eval(g32);
        const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
        for (gp[0..64]) |v| try testing.expectEqual(@as(f32, 258), v);
    }
}

fn testBf16Matrix(al: std.mem.Allocator, rows: usize, cols: usize, seed: f32, sm: mlx.mlx_stream) !mlx.mlx_array {
    const host = try al.alloc(f32, rows * cols);
    defer al.free(host);
    for (host, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37 + seed);
    const shape = [_]c_int{ @intCast(rows), @intCast(cols) };
    const f32a = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(f32a);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f32a, .bfloat16, sm));
    return out;
}

test "addTo with a zero or tiny scale returns y, at DiT-sized shapes" {
    try clearMlxError();
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const M = 1024;
    const K = 512;
    const R = 16;
    const N = 768;
    const mk = testBf16Matrix;
    const x = try mk(a, M, K, 0.1, s);
    defer _ = mlx.mlx_array_free(x);
    const y = try mk(a, M, N, 0.7, s);
    defer _ = mlx.mlx_array_free(y);
    const at = try mk(a, K, R, 1.3, s);
    defer _ = mlx.mlx_array_free(at);
    const bt = try mk(a, R, N, 2.1, s);
    defer _ = mlx.mlx_array_free(bt);
    var y32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y32);
    try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
    _ = mlx.mlx_array_eval(y32);
    const yp = mlx.mlx_array_data_float32(y32) orelse return error.NoData;
    for ([_]f32{ 0.0, 1e-6 }) |sc| {
        const got = try addTo(y, x, &.{.{ .at = at, .bt = bt, .scale = sc }}, s);
        defer _ = mlx.mlx_array_free(got);
        var g32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g32);
        try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
        _ = mlx.mlx_array_eval(g32);
        const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
        var max_abs: f32 = 0;
        for (0..M * N) |i| {
            try testing.expect(std.math.isFinite(gp[i]));
            max_abs = @max(max_abs, @abs(gp[i] - yp[i]));
        }
        try testing.expect(max_abs < 0.05);
    }
}

test "addTo applies a negative or large scale with its sign, at DiT-sized shapes" {
    try clearMlxError();
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const M = 1024;
    const K = 512;
    const R = 16;
    const N = 768;
    const x = try testBf16Matrix(a, M, K, 0.1, s);
    defer _ = mlx.mlx_array_free(x);
    const y = try testBf16Matrix(a, M, N, 0.7, s);
    defer _ = mlx.mlx_array_free(y);
    const at = try testBf16Matrix(a, K, R, 1.3, s);
    defer _ = mlx.mlx_array_free(at);
    const bt = try testBf16Matrix(a, R, N, 2.1, s);
    defer _ = mlx.mlx_array_free(bt);

    // The truth is the unscaled delta and y in f32; a sign error is 200% off, bf16 rounding ~1%.
    var x32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32);
    var y32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y32);
    var at32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at32);
    var bt32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bt32);
    try mlx.check(mlx.mlx_astype(&x32, x, .float32, s));
    try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
    try mlx.check(mlx.mlx_astype(&at32, at, .float32, s));
    try mlx.check(mlx.mlx_astype(&bt32, bt, .float32, s));
    var xa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xa);
    var d32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d32);
    try mlx.check(mlx.mlx_matmul(&xa, x32, at32, s));
    try mlx.check(mlx.mlx_matmul(&d32, xa, bt32, s));
    _ = mlx.mlx_array_eval(y32);
    _ = mlx.mlx_array_eval(d32);
    const yp = mlx.mlx_array_data_float32(y32) orelse return error.NoData;
    const dp = mlx.mlx_array_data_float32(d32) orelse return error.NoData;
    var d_max: f32 = 0;
    for (dp[0 .. M * N]) |v| d_max = @max(d_max, @abs(v));

    for ([_]f32{ -1.0, -0.5, -20.0, 20.0 }) |sc| {
        const got = try addTo(y, x, &.{.{ .at = at, .bt = bt, .scale = sc }}, s);
        defer _ = mlx.mlx_array_free(got);
        var g32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g32);
        try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
        _ = mlx.mlx_array_eval(g32);
        const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
        var max_err: f32 = 0;
        for (0..M * N) |i| {
            try testing.expect(std.math.isFinite(gp[i]));
            max_err = @max(max_err, @abs(gp[i] - (yp[i] + sc * dp[i])));
        }
        try testing.expect(max_err < 0.05 * @abs(sc) * d_max + 0.05);
    }
}

test "Stack.findAll collects one Ref per file and folds in that file's user scale" {
    const a = testing.allocator;
    // Two hand-built files: both carry "m.shared", only the first carries
    // "m.only_a". Handles are dummies — findAll copies them, never reads them.
    const dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy);

    var e0 = [_]Entry{
        .{ .module = try a.dupe(u8, "m.shared"), .at = dummy, .bt = dummy, .scale = 0.5 },
        .{ .module = try a.dupe(u8, "m.only_a"), .at = dummy, .bt = dummy, .scale = 1.0 },
    };
    defer for (e0) |e| a.free(e.module);
    var e1 = [_]Entry{
        .{ .module = try a.dupe(u8, "m.shared"), .at = dummy, .bt = dummy, .scale = 2.0 },
    };
    defer for (e1) |e| a.free(e.module);

    var st: Stack = .{ .allocator = a };
    st.files[0] = .{ .allocator = a, .entries = &e0 };
    st.files[1] = .{ .allocator = a, .entries = &e1 };
    st.scales[0] = 3.0;
    st.scales[1] = 10.0;
    st.count = 2;
    // No `st.deinit()`: the entries are stack-allocated here, and paths were
    // never dup'd — deinit would free memory it does not own.

    var buf: [MAX_LORAS]Ref = undefined;
    const shared = st.findAll("m.shared", &buf);
    try testing.expectEqual(@as(usize, 2), shared.len);
    // The file's OWN alpha/rank scale multiplied by the user's per-file scale.
    try testing.expectApproxEqAbs(@as(f32, 1.5), shared[0].scale, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 20.0), shared[1].scale, 1e-6);

    // A module only one file carries yields exactly one Ref (a stack does not
    // demand that every adapter target every module).
    const only = st.findAll("m.only_a", &buf);
    try testing.expectEqual(@as(usize, 1), only.len);
    try testing.expectApproxEqAbs(@as(f32, 3.0), only[0].scale, 1e-6);

    // Unknown module: empty, never a stale prefix of a previous call.
    try testing.expectEqual(@as(usize, 0), st.findAll("m.nope", &buf).len);
}

test "Stack.matches is the no-op-reuse gate: order and scales are part of identity" {
    const a = testing.allocator;
    var st: Stack = .{ .allocator = a };
    st.paths[0] = try a.dupe(u8, "/a.safetensors");
    st.paths[1] = try a.dupe(u8, "/b.safetensors");
    defer {
        a.free(st.paths[0]);
        a.free(st.paths[1]);
    }
    st.scales[0] = 1.0;
    st.scales[1] = 0.5;
    st.count = 2;

    try testing.expect(st.matches(&.{ "/a.safetensors", "/b.safetensors" }, &.{ 1.0, 0.5 }));
    // A changed scale is a different attachment — reusing here would serve the
    // previous strength silently.
    try testing.expect(!st.matches(&.{ "/a.safetensors", "/b.safetensors" }, &.{ 1.0, 0.9 }));
    // Swapped order: the deltas sum, so the RESULT is the same, but the
    // paths/scales pairing is not — matching positionally keeps `setLoras`
    // honest rather than clever.
    try testing.expect(!st.matches(&.{ "/b.safetensors", "/a.safetensors" }, &.{ 1.0, 0.5 }));
    // Different length either way.
    try testing.expect(!st.matches(&.{"/a.safetensors"}, &.{1.0}));
    try testing.expect(!st.matches(&.{ "/a.safetensors", "/b.safetensors", "/c.safetensors" }, &.{ 1.0, 0.5, 1.0 }));
}

test "prepTransposedPiece slices a fused up-projection into the right q/k/v third" {
    try clearMlxError();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // Fused B [out_fused=6, r=1]: rows 0-1 = "q" third, 2-3 = "k" third,
    // 4-5 = "v" third. Transposed+bf16, third `idx` should end up as
    // bt [1, 2] holding exactly rows [2*idx, 2*idx+1] of the source.
    const bv = [_]f32{ 1, 2, 10, 20, 100, 200 };
    const bs = [_]c_int{ 6, 1 };
    const b = mlx.mlx_array_new_data(&bv, &bs, 2, .float32);
    defer _ = mlx.mlx_array_free(b);

    const bt1 = try prepTransposedPiece(b, .{ .idx = 1, .parts = 3 }, s);
    defer _ = mlx.mlx_array_free(bt1);
    _ = mlx.mlx_array_eval(bt1);
    const shape = mlx.getShape(bt1);
    try testing.expectEqual(@as(c_int, 1), shape[0]);
    try testing.expectEqual(@as(c_int, 2), shape[1]);
    // bf16 has limited precision but exactly represents small integers.
    var f32_bt1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_bt1);
    try mlx.check(mlx.mlx_astype(&f32_bt1, bt1, .float32, s));
    _ = mlx.mlx_array_eval(f32_bt1);
    const d = mlx.mlx_array_data_float32(f32_bt1) orelse return error.NoData;
    try testing.expectApproxEqAbs(@as(f32, 10), d[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 20), d[1], 1e-4);
}

test "loadFile: rank-divisible-by-3 fused source shares full-rank A across every target (regression)" {
    try clearMlxError();
    // A previous version guessed, from `rank % 3 == 0` alone, that a fused
    // source packs three INDEPENDENT rank-r/3 adapters block-diagonally,
    // and split A's rank axis into thirds to match. That guess has no real
    // signal behind it — ordinary shared ranks like 3/24/48/96 hit it just
    // as often as an actual block-diagonal export — and it silently fed the
    // DiT a corrupted 1/3-rank delta instead of erroring. r=3 here is
    // exactly the case that used to trigger the wrong guess; the fix is
    // that A is now ALWAYS shared, full-rank, across every fused target —
    // only B's output rows split by q/k/v third.
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    // `realPath` writes into the buffer and returns the BYTE COUNT, not a
    // slice — the sibling tests below already slice it this way, and passing
    // the usize straight to `{s}` is a compile error, not a runtime one.
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/fused.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const tmap = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tmap);
    const in_dim = 8;
    const out_fused = 12; // 3 * out(4)
    const r = 3; // divisible by 3 -> used to (wrongly) trigger the split-A guess
    var av: [r * in_dim]f32 = undefined;
    for (&av, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1;
    var bv: [out_fused * r]f32 = undefined;
    @memset(&bv, 0.1);
    const ash = [_]c_int{ r, in_dim };
    const bsh = [_]c_int{ out_fused, r };
    const aarr = mlx.mlx_array_new_data(&av, &ash, 2, .float32);
    const barr = mlx.mlx_array_new_data(&bv, &bsh, 2, .float32);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "double_blocks.0.img_attn.qkv.lora_A.weight", aarr);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "double_blocks.0.img_attn.qkv.lora_B.weight", barr);
    _ = mlx.mlx_array_free(aarr);
    _ = mlx.mlx_array_free(barr);
    const mmap = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(mmap);
    const pathz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pathz);
    try mlx.check(mlx.mlx_save_safetensors(pathz, tmap, mmap));

    var file = try loadFile(a, path, .flux2);
    defer file.deinit();
    try testing.expect(file.entries.len == 3); // fans out to q/k/v

    // Reference: A transposed+bf16 the same way loadFile does, to compare
    // byte-for-byte against every entry's `at`.
    var full_at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(full_at);
    {
        const ref_arr = mlx.mlx_array_new_data(&av, &ash, 2, .float32);
        defer _ = mlx.mlx_array_free(ref_arr);
        const axes = [_]c_int{ 1, 0 };
        var tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr);
        try mlx.check(mlx.mlx_transpose_axes(&tr, ref_arr, &axes, 2, s));
        var c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, tr, false, s));
        try mlx.check(mlx.mlx_astype(&full_at, c, .bfloat16, s));
    }
    _ = mlx.mlx_array_eval(full_at);
    const full_at_shape = mlx.getShape(full_at); // [in, r] — NOT [in, r/3]

    for (file.entries) |ent| {
        const at_shape = mlx.getShape(ent.at);
        const bt_shape = mlx.getShape(ent.bt); // [r, out/3]
        // A is untouched: every target gets the SAME full-rank [in, r].
        try testing.expectEqual(full_at_shape[0], at_shape[0]);
        try testing.expectEqual(full_at_shape[1], at_shape[1]);
        try testing.expectEqual(@as(c_int, r), at_shape[1]);
        // Contracts cleanly against the full (unsplit) rank on both sides.
        try testing.expectEqual(at_shape[1], bt_shape[0]);
    }
}

const MetaPair = struct { key: [*:0]const u8, value: [*:0]const u8 };

/// Write a one-module rank-`r` adapter to `path` carrying the given
/// `__metadata__` pairs (plus, optionally, a kohya per-module `.alpha`
/// tensor), then return the scale `loadFile` resolves for it.
fn testLoraScale(
    a: std.mem.Allocator,
    path: []const u8,
    r: c_int,
    meta: []const MetaPair,
    module_alpha: ?f32,
) !f32 {
    const in_dim: c_int = 64;
    const out_dim: c_int = 64;
    const av = try a.alloc(f32, @intCast(r * in_dim));
    defer a.free(av);
    @memset(av, 0.01);
    const bv = try a.alloc(f32, @intCast(out_dim * r));
    defer a.free(bv);
    @memset(bv, 0.02);
    const ash = [_]c_int{ r, in_dim };
    const bsh = [_]c_int{ out_dim, r };

    const tmap = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tmap);
    const aarr = mlx.mlx_array_new_data(av.ptr, &ash, 2, .float32);
    defer _ = mlx.mlx_array_free(aarr);
    const barr = mlx.mlx_array_new_data(bv.ptr, &bsh, 2, .float32);
    defer _ = mlx.mlx_array_free(barr);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "transformer.transformer_blocks.0.attn.to_q.lora_A.weight", aarr);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "transformer.transformer_blocks.0.attn.to_q.lora_B.weight", barr);
    if (module_alpha) |ma| {
        const mv = [_]f32{ma};
        const msh = [_]c_int{1};
        const marr = mlx.mlx_array_new_data(&mv, &msh, 1, .float32);
        defer _ = mlx.mlx_array_free(marr);
        _ = mlx.mlx_map_string_to_array_insert(tmap, "transformer.transformer_blocks.0.attn.to_q.alpha", marr);
    }

    const mmap = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(mmap);
    for (meta) |kv| _ = mlx.mlx_map_string_to_string_insert(mmap, kv.key, kv.value);

    const pathz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pathz);
    try mlx.check(mlx.mlx_save_safetensors(pathz, tmap, mmap));

    var file = try loadFile(a, path, .flux2);
    defer file.deinit();
    try testing.expectEqual(@as(usize, 1), file.entries.len);
    return file.entries[0].scale;
}

test "loadFile: the file's declared alpha wins, wherever the exporter put it" {
    try clearMlxError();
    // The whole reason this exists: four real community adapters, four
    // different homes for the alpha/rank pair. Reading only the kohya
    // per-module `.alpha` TENSOR ran every PEFT/diffusers export at 1.0 —
    // rank/alpha = 8x too strong for the common alpha 4 / r 32 pairing, which
    // renders pure noise, not a stronger style. No `want` here is 1.0 except
    // where 1.0 is the correct answer, so none of these can pass vacuously.
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..root_len];

    const Case = struct { name: []const u8, meta: []const MetaPair, want: f32 };
    const cases = [_]Case{
        // linoyts klein-9B: a JSON DOCUMENT stored as ONE metadata string,
        // its keys prefixed with the pipeline component.
        .{ .name = "peft-nested", .want = 0.125, .meta = &.{
            .{ .key = "format", .value = "pt" },
            .{ .key = "lora_adapter_metadata", .value =
            \\{
            \\  "transformer.alpha_pattern": {},
            \\  "transformer.lora_alpha": 4,
            \\  "transformer.r": 32,
            \\  "transformer.rank_pattern": {},
            \\  "transformer.revision": null
            \\}
            },
        } },
        // gokaygokay Krea-2 Realism: flat pairs straight in __metadata__.
        .{ .name = "flat-lora_rank", .want = 0.5, .meta = &.{
            .{ .key = "lora_alpha", .value = "16" },
            .{ .key = "lora_rank", .value = "32" },
        } },
        // Same shape, PEFT's shorter spelling of the rank.
        .{ .name = "flat-r", .want = 0.25, .meta = &.{
            .{ .key = "lora_alpha", .value = "8" },
            .{ .key = "r", .value = "32" },
        } },
        // kohya's training metadata (its per-module `.alpha` tensor is the
        // more specific form and is covered by the precedence test below).
        .{ .name = "kohya-ss", .want = 0.25, .meta = &.{
            .{ .key = "ss_network_alpha", .value = "8.0" },
            .{ .key = "ss_network_dim", .value = "32" },
        } },
        // krea darkbrush: no __metadata__ at all.
        .{ .name = "none", .want = 1.0, .meta = &.{} },
        // Norod78 ai-toolkit: metadata, but no alpha in it (baked into the
        // weights) — must stay 1.0 rather than invent a scale.
        .{ .name = "no-alpha-key", .want = 1.0, .meta = &.{
            .{ .key = "format", .value = "pt" },
            .{ .key = "modelspec.title", .value = "vintage book cover" },
        } },
        // Guard rails: a scale we cannot trust is no scale. Silently running
        // an adapter at the wrong strength is exactly the bug being fixed.
        .{ .name = "zero-rank", .want = 1.0, .meta = &.{
            .{ .key = "lora_alpha", .value = "16" },
            .{ .key = "lora_rank", .value = "0" },
        } },
        .{ .name = "negative-alpha", .want = 1.0, .meta = &.{
            .{ .key = "lora_alpha", .value = "-4" },
            .{ .key = "lora_rank", .value = "32" },
        } },
        .{ .name = "not-a-number", .want = 1.0, .meta = &.{
            .{ .key = "lora_alpha", .value = "auto" },
            .{ .key = "lora_rank", .value = "32" },
        } },
        .{ .name = "malformed-json", .want = 1.0, .meta = &.{
            .{ .key = "lora_adapter_metadata", .value = "{not json" },
        } },
        // A nested doc that parses but declares no usable pair must fall
        // THROUGH to the flat keys, not stop the search at step 1.
        .{ .name = "nested-empty-falls-through", .want = 0.5, .meta = &.{
            .{ .key = "lora_adapter_metadata", .value = "{\"transformer.bias\": \"none\"}" },
            .{ .key = "lora_alpha", .value = "16" },
            .{ .key = "lora_rank", .value = "32" },
        } },
    };

    for (cases, 0..) |c, i| {
        const path = try std.fmt.allocPrint(a, "{s}/alpha-{d}.safetensors", .{ root, i });
        defer a.free(path);
        const got = try testLoraScale(a, path, 32, c.meta, null);
        testing.expectApproxEqAbs(c.want, got, 1e-6) catch |err| {
            std.debug.print("alpha case '{s}': want {d}, got {d}\n", .{ c.name, c.want, got });
            return err;
        };
    }
}

test "loadFile: a per-module .alpha tensor outranks the file-level metadata" {
    try clearMlxError();
    // Per-module beats file-wide because it is more specific — a kohya export
    // that carries both means the tensor for THIS module, and the metadata as
    // the default for modules that ship none.
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/both.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);

    const meta = [_]MetaPair{
        .{ .key = "lora_alpha", .value = "4" },
        .{ .key = "lora_rank", .value = "32" }, // file-level would be 0.125
    };
    const got = try testLoraScale(a, path, 32, &meta, 16.0); // 16/32
    try testing.expectApproxEqAbs(@as(f32, 0.5), got, 1e-6);
}

pub const TestTensor = struct { key: [*:0]const u8, vals: []const f32, shape: []const c_int };

pub fn writeTestAdapter(a: std.mem.Allocator, path: []const u8, tensors: []const TestTensor) !void {
    return writeTestAdapterMeta(a, path, tensors, &.{});
}

/// `writeTestAdapter` with the file's metadata pairs (name, value).
pub fn writeTestAdapterMeta(a: std.mem.Allocator, path: []const u8, tensors: []const TestTensor, meta: []const [2][*:0]const u8) !void {
    const tmap = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tmap);
    for (tensors) |tt| {
        const arr = mlx.mlx_array_new_data(tt.vals.ptr, tt.shape.ptr, @intCast(tt.shape.len), .float32);
        defer _ = mlx.mlx_array_free(arr);
        _ = mlx.mlx_map_string_to_array_insert(tmap, tt.key, arr);
    }
    const mmap = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(mmap);
    for (meta) |kv| _ = mlx.mlx_map_string_to_string_insert(mmap, kv[0], kv[1]);
    const pathz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pathz);
    try mlx.check(mlx.mlx_save_safetensors(pathz, tmap, mmap));
}

test "loadFile reads a LoKr in LyCORIS, SimpleTuner and PEFT spellings, at LyCORIS's scale" {
    try clearMlxError();
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/lokr.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);
    const ones: [64]f32 = @splat(1);
    try writeTestAdapter(a, path, &.{
        // LyCORIS: both factors whole, so its alpha is not a ratio and the scale is 1
        .{ .key = "single_transformer_blocks.0.attn.to_out.lokr_w1", .vals = &.{ 1, 2, 3, 4 }, .shape = &.{ 2, 2 } },
        .{ .key = "single_transformer_blocks.0.attn.to_out.lokr_w2", .vals = ones[0..12], .shape = &.{ 3, 4 } },
        .{ .key = "single_transformer_blocks.0.attn.to_out.alpha", .vals = &.{8}, .shape = &.{} },
        // W1 decomposed at rank 1, W2 whole: alpha divides by W1's rank
        .{ .key = "single_transformer_blocks.1.attn.to_out.lokr_w1_a", .vals = ones[0..2], .shape = &.{ 2, 1 } },
        .{ .key = "single_transformer_blocks.1.attn.to_out.lokr_w1_b", .vals = ones[0..2], .shape = &.{ 1, 2 } },
        .{ .key = "single_transformer_blocks.1.attn.to_out.lokr_w2", .vals = ones[0..12], .shape = &.{ 3, 4 } },
        .{ .key = "single_transformer_blocks.1.attn.to_out.alpha", .vals = &.{2}, .shape = &.{} },
        // SimpleTuner: W2 at rank 2, alpha 1
        .{ .key = "lycoris_transformer_blocks_0_attn_to_out_0.lokr_w1", .vals = ones[0..4], .shape = &.{ 2, 2 } },
        .{ .key = "lycoris_transformer_blocks_0_attn_to_out_0.lokr_w2_a", .vals = ones[0..6], .shape = &.{ 3, 2 } },
        .{ .key = "lycoris_transformer_blocks_0_attn_to_out_0.lokr_w2_b", .vals = ones[0..8], .shape = &.{ 2, 4 } },
        .{ .key = "lycoris_transformer_blocks_0_attn_to_out_0.alpha", .vals = &.{1}, .shape = &.{} },
        // PEFT: both factors decomposed (W1 at rank 1, W2 at rank 2): alpha divides by W2's rank
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w1_a", .vals = &.{ 1, 2 }, .shape = &.{ 2, 1 } },
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w1_b", .vals = &.{ 3, 4 }, .shape = &.{ 1, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w2_a", .vals = ones[0..6], .shape = &.{ 3, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w2_b", .vals = ones[0..8], .shape = &.{ 2, 4 } },
        .{ .key = "transformer_blocks.0.attn.to_q.alpha", .vals = &.{1}, .shape = &.{} },
        .{ .key = "transformer_blocks.0.attn.to_k.lokr_w1", .vals = ones[0..4], .shape = &.{ 2, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_v.lora_A.weight", .vals = ones[0..8], .shape = &.{ 1, 8 } },
        .{ .key = "transformer_blocks.0.attn.to_v.lora_B.weight", .vals = ones[0..6], .shape = &.{ 6, 1 } },
    });
    var file = try loadFile(a, path, .flux2);
    defer file.deinit();
    try testing.expectEqual(@as(usize, 5), file.entries.len);
    try testing.expectEqual(@as(u32, 1), file.incomplete); // to_k: a W1 with no W2
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const host = struct {
        fn f32s(x: mlx.mlx_array, st: mlx.mlx_stream, out: []f32) !void {
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_astype(&c, x, .float32, st));
            _ = mlx.mlx_array_eval(c);
            @memcpy(out, (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..out.len]);
        }
    }.f32s;

    const whole = file.find("single_transformer_blocks.0.attn.to_out").?;
    try testing.expect(whole.kron.ctx != null and whole.bt.ctx == null);
    try testing.expectEqualSlices(c_int, &.{ 4, 3 }, mlx.getShape(whole.at));
    try testing.expectEqual(@as(f32, 1.0), whole.scale);
    var w1t: [4]f32 = undefined;
    try host(whole.kron, cpu, &w1t);
    try testing.expectEqualSlices(f32, &.{ 1, 3, 2, 4 }, &w1t); // W1ᵀ
    try testing.expectEqual(@as(f32, 2.0), file.find("single_transformer_blocks.1.attn.to_out").?.scale);
    const flat = file.find("transformer_blocks.0.attn.to_out").?;
    try testing.expect(flat.kron.ctx != null and flat.bt.ctx != null);
    try testing.expectEqualSlices(c_int, &.{ 4, 2 }, mlx.getShape(flat.at)); // w2_b [2, 4] down, transposed
    try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(flat.bt)); // w2_a [3, 2] up, transposed
    try testing.expectEqual(@as(f32, 0.5), flat.scale);
    const peft = file.find("transformer_blocks.0.attn.to_q").?;
    try testing.expectEqual(@as(f32, 0.5), peft.scale);
    try host(peft.kron, cpu, &w1t);
    try testing.expectEqualSlices(f32, &.{ 3, 6, 4, 8 }, &w1t);
    try testing.expect(file.find("transformer_blocks.0.attn.to_v").?.kron.ctx == null);

    var stack: Stack = .{ .allocator = a };
    stack.files[0] = file;
    stack.scales[0] = 2.0;
    stack.count = 1;
    var rbuf: [MAX_LORAS]Ref = undefined;
    const refs = stack.findAll("transformer_blocks.0.attn.to_out", &rbuf);
    try testing.expect(refs.len == 1 and refs[0].kron.ctx != null and refs[0].scale == 1.0);
}

test "loadFile scales a LoKr with no alpha tensor by its PEFT config, else a decomposed factor by the file's alpha" {
    try clearMlxError();
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/adapter_model.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);
    const ones: [12]f32 = @splat(1);
    // to_q: both factors whole; to_k: W2 at rank 2.
    const tensors = [_]TestTensor{
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w1", .vals = ones[0..4], .shape = &.{ 2, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_q.lokr_w2", .vals = ones[0..12], .shape = &.{ 3, 4 } },
        .{ .key = "transformer_blocks.0.attn.to_k.lokr_w1", .vals = ones[0..4], .shape = &.{ 2, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_k.lokr_w2_a", .vals = ones[0..6], .shape = &.{ 3, 2 } },
        .{ .key = "transformer_blocks.0.attn.to_k.lokr_w2_b", .vals = ones[0..8], .shape = &.{ 2, 4 } },
    };
    const meta = [_][2][*:0]const u8{ .{ "ss_network_alpha", "4" }, .{ "ss_network_dim", "16" } };
    try writeTestAdapterMeta(a, path, &tensors, &meta);
    // kohya's network alpha 4 over dim 16 scales the decomposed factor; whole factors stay at 1, as LyCORIS keeps them.
    {
        var file = try loadFile(a, path, .flux2);
        defer file.deinit();
        try testing.expectEqual(@as(f32, 1.0), file.find("transformer_blocks.0.attn.to_q").?.scale);
        try testing.expectEqual(@as(f32, 0.25), file.find("transformer_blocks.0.attn.to_k").?.scale);
    }
    // PEFT scales every LoKr module by its config's alpha / r, whole factors included.
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LOKR\",\"r\":16,\"alpha\":8}" });
    {
        var file = try loadFile(a, path, .flux2);
        defer file.deinit();
        try testing.expectEqual(@as(f32, 0.5), file.find("transformer_blocks.0.attn.to_q").?.scale);
        try testing.expectEqual(@as(f32, 0.5), file.find("transformer_blocks.0.attn.to_k").?.scale);
    }
    // The config is PEFT's own file's: beside any other name it belongs to another adapter.
    const other = try std.fmt.allocPrint(a, "{s}/other-lokr.safetensors", .{pbuf[0..root_len]});
    defer a.free(other);
    try writeTestAdapterMeta(a, other, &tensors, &meta);
    {
        var file = try loadFile(a, other, .flux2);
        defer file.deinit();
        try testing.expectEqual(@as(f32, 0.25), file.find("transformer_blocks.0.attn.to_k").?.scale);
    }
    // A module's own `.alpha` outranks the config: to_k at alpha 2 over rank 2.
    const to_k_alpha = [_]TestTensor{.{ .key = "transformer_blocks.0.attn.to_k.alpha", .vals = &.{2}, .shape = &.{} }};
    try writeTestAdapterMeta(a, path, &(tensors ++ to_k_alpha), &meta);
    {
        var file = try loadFile(a, path, .flux2);
        defer file.deinit();
        try testing.expectEqual(@as(f32, 0.5), file.find("transformer_blocks.0.attn.to_q").?.scale);
        try testing.expectEqual(@as(f32, 1.0), file.find("transformer_blocks.0.attn.to_k").?.scale);
    }
    // A config there but unusable, or scaling modules apart, is refused by name.
    for ([_][]const u8{ "{\"peft_type\":\"LOKR\",\"r\":16", "{\"peft_type\":\"LOKR\",\"r\":16}", "{\"peft_type\":\"LORA\",\"r\":16,\"alpha\":8}" }) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = body });
        try testing.expectError(error.LokrBadConfig, loadFile(a, path, .flux2));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LOKR\",\"r\":16,\"alpha\":8,\"alpha_pattern\":{\"to_q\":4}}" });
    try testing.expectError(error.LokrPeftPattern, loadFile(a, path, .flux2));
    try testing.expect(lokrRefusal(error.LokrPeftPattern) != null and lokrRefusal(error.LokrBadConfig) != null);
    // Only a module without `.alpha` reads the config.
    const to_q_alpha = [_]TestTensor{.{ .key = "transformer_blocks.0.attn.to_q.alpha", .vals = &.{2}, .shape = &.{} }};
    try writeTestAdapterMeta(a, path, &(tensors ++ to_k_alpha ++ to_q_alpha), &meta);
    var file = try loadFile(a, path, .flux2);
    file.deinit();
}

test "loadFile reads a Krea 2 LoKr in ComfyUI's spelling onto Krea's own module" {
    try clearMlxError();
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/krea-lokr.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);
    const ones: [12]f32 = @splat(1);
    try writeTestAdapter(a, path, &.{
        .{ .key = "diffusion_model.blocks.0.attn.wq.lokr_w1", .vals = ones[0..4], .shape = &.{ 2, 2 } },
        .{ .key = "diffusion_model.blocks.0.attn.wq.lokr_w2", .vals = ones[0..12], .shape = &.{ 3, 4 } },
        .{ .key = "diffusion_model.blocks.0.attn.wq.alpha", .vals = &.{16}, .shape = &.{} },
    });
    var file = try loadFile(a, path, .krea2);
    defer file.deinit();
    const e = file.find("blocks.0.attn.wq") orelse return error.NotFound;
    try testing.expect(e.kron.ctx != null and e.bt.ctx == null);
    try testing.expectEqual(@as(f32, 1.0), e.scale);
}

test "loadFile refuses a LoKr it would not apply as one, by name" {
    try clearMlxError();
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/lokr.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);
    const ones: [12]f32 = @splat(1);
    const Case = struct { module: []const u8, extra: ?[*:0]const u8, arch: Arch, want: anyerror };
    const cases = [_]Case{
        .{ .module = "transformer_blocks.0.attn.to_q", .extra = null, .arch = .qwen_image21, .want = error.LokrUnsupported },
        .{ .module = "double_blocks.0.img_attn.qkv", .extra = null, .arch = .flux2, .want = error.LokrFusedSource },
        .{ .module = "transformer_blocks.0.attn.to_q", .extra = "transformer_blocks.0.attn.to_q.lokr_t2", .arch = .flux2, .want = error.LokrTucker },
        .{ .module = "transformer_blocks.0.attn.to_q", .extra = "transformer_blocks.0.attn.to_q.dora_scale", .arch = .flux2, .want = error.LokrDora },
    };
    for (cases) |c| {
        var k1: [96]u8 = undefined;
        var k2: [96]u8 = undefined;
        const w1 = try std.fmt.bufPrintSentinel(&k1, "{s}.lokr_w1", .{c.module}, 0);
        const w2 = try std.fmt.bufPrintSentinel(&k2, "{s}.lokr_w2", .{c.module}, 0);
        var tensors: [3]TestTensor = .{
            .{ .key = w1.ptr, .vals = ones[0..4], .shape = &.{ 2, 2 } },
            .{ .key = w2.ptr, .vals = ones[0..12], .shape = &.{ 3, 4 } },
            undefined,
        };
        if (c.extra) |e| tensors[2] = .{ .key = e, .vals = ones[0..4], .shape = &.{ 2, 2 } };
        try writeTestAdapter(a, path, tensors[0..if (c.extra == null) 2 else 3]);
        try testing.expectError(c.want, loadFile(a, path, c.arch));
    }
}

test "canonicalize: a flat key naming our OWN module resolves ONCE, never a split alias" {
    // Live defect in the merged branch: flat mode matched a row's flattened
    // CANONICAL as well as its flattened alias, so a Kohya export spelling
    // mlx-serve's own module name matched the self row AND every alias row
    // that resolves to it — for a fused-QKV target that second match carries
    // a `.third*` split, i.e. an entry whose B is a THIRD of the right width.
    // `File.find` returns the first entry, so the correct one happened to win
    // and nothing failed loudly; the junk entry just sat there consuming a
    // fan-out slot and inflating `countLoraMatches`. Every canonical has a
    // self row (pinned by the invariant test below), so matching aliases
    // alone is complete — the fallback bought nothing and cost this.
    var bufs: [MAX_FANOUT]CanonBuf = undefined;
    var out: [MAX_FANOUT]CanonMatch = undefined;

    const own = canonicalize("transformer_blocks_3_attn_to_q", true, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 1), own.len);
    try testing.expectEqualStrings("transformer_blocks.3.attn.to_q", own[0].canon);
    try testing.expectEqual(Split.none, own[0].split);

    // A global with two alias rows pointing at one canonical: also once.
    const glob = canonicalize("x_embedder", true, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 1), glob.len);
    try testing.expectEqualStrings("x_embedder", glob[0].canon);

    // The fan-out that MUST still happen: a flat fused-QKV source.
    const fused = canonicalize("double_blocks_3_img_attn_qkv", true, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 3), fused.len);
    try testing.expectEqual(Split.third0, fused[0].split);
    try testing.expectEqual(Split.third2, fused[2].split);
}

test "arch tables: every canonical target has a SELF row" {
    // The invariant that makes flat-mode alias-only matching complete: a file
    // that already speaks mlx-serve's own naming (dotted OR flattened) is
    // recognized because the canonical name is also listed as an alias. A new
    // row added without its self row would silently stop resolving Kohya
    // exports for that module.
    inline for (.{ Arch.flux2, Arch.krea2, Arch.minimax_h3, Arch.qwen_image21 }) |arch| {
        const table = archTable(arch);
        for (table) |row| {
            var found = false;
            for (table) |other| {
                if (std.mem.eql(u8, other.canonical, row.canonical) and
                    std.mem.eql(u8, other.alias, row.canonical) and other.split == .none)
                {
                    found = true;
                    break;
                }
            }
            if (!found) std.debug.print("no self row for canonical: {s}\n", .{row.canonical});
            try testing.expect(found);
        }
    }
}

test "canonicalize resolves Kohya flat-scheme module names, not just dotted ones" {
    // Dotted BFL-style key, e.g. from a diffusers/BFL export.
    var bufs: [MAX_FANOUT]CanonBuf = undefined;
    var out: [MAX_FANOUT]CanonMatch = undefined;
    const dotted = canonicalize("double_blocks.3.img_attn.qkv", false, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 3), dotted.len); // fused qkv fans out to q/k/v
    try testing.expectEqualStrings("transformer_blocks.3.attn.to_q", dotted[0].canon);

    // The same tensor, but as it actually appears in a Kohya `lora_unet_...`
    // flat export: dots replaced with underscores in the module portion.
    const flat = canonicalize("double_blocks_3_img_attn_qkv", true, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 3), flat.len);
    try testing.expectEqualStrings("transformer_blocks.3.attn.to_q", flat[0].canon);
}

test "canonicalize: PEFT's `.linear` wrapper resolves, a real `*.linear` module still matches itself" {
    var bufs: [MAX_FANOUT]CanonBuf = undefined;
    var out: [MAX_FANOUT]CanonMatch = undefined;
    // harness-hub/Inkling-2-Mini-pi-adapted ships exactly this spelling.
    const got = canonicalize("model.language_model.layers.7.self_attn.q_proj.linear", false, .inkling2, &bufs, &out);
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqualStrings("layers.7.attn.q", got[0].canon);
    // A module genuinely named `*.linear` (flux2's modulation) keeps matching as itself.
    const kept = canonicalize("double_stream_modulation_img.linear", false, .flux2, &bufs, &out);
    try testing.expectEqual(@as(usize, 1), kept.len);
    try testing.expectEqualStrings("double_stream_modulation_img.linear", kept[0].canon);
}

test "canonicalize: Qwen-Image 2.1's fused img_mlp.gate_up fans out to gate_layer (first half) and proj (second half)" {
    var bufs: [MAX_FANOUT]CanonBuf = undefined;
    var out: [MAX_FANOUT]CanonMatch = undefined;

    for ([_]bool{ false, true }) |flat| {
        const name = if (flat) "transformer_blocks_7_img_mlp_gate_up" else "transformer_blocks.7.img_mlp.gate_up";
        const m = canonicalize(name, flat, .qwen_image21, &bufs, &out);
        try testing.expectEqual(@as(usize, 2), m.len);
        try testing.expectEqualStrings("transformer_blocks.7.img_mlp.gate_layer", m[0].canon);
        try testing.expectEqual(Split.half0, m[0].split);
        try testing.expectEqualStrings("transformer_blocks.7.img_mlp.proj", m[1].canon);
        try testing.expectEqual(Split.half1, m[1].split);
    }

    // An export that already carries the two halves separately resolves 1:1.
    const own = canonicalize("transformer_blocks.2.img_mlp.proj", false, .qwen_image21, &bufs, &out);
    try testing.expectEqual(@as(usize, 1), own.len);
    try testing.expectEqualStrings("transformer_blocks.2.img_mlp.proj", own[0].canon);
    try testing.expectEqual(Split.none, own[0].split);
}

test "loadFile: a Qwen-Image 2.1 gate_up adapter splits B into gate/proj halves and shares A" {
    try clearMlxError();
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/gate_up.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const tmap = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tmap);
    const in_dim = 4;
    const half = 3;
    const r = 2;
    var av: [r * in_dim]f32 = undefined;
    for (&av, 0..) |*v, i| v.* = @floatFromInt(i);
    // Rows 0..half carry 1.0 (the gate half), rows half.. carry 2.0 (proj).
    var bv: [2 * half * r]f32 = undefined;
    for (&bv, 0..) |*v, i| v.* = if (i / r < half) 1.0 else 2.0;
    const ash = [_]c_int{ r, in_dim };
    const bsh = [_]c_int{ 2 * half, r };
    const aarr = mlx.mlx_array_new_data(&av, &ash, 2, .float32);
    const barr = mlx.mlx_array_new_data(&bv, &bsh, 2, .float32);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight", aarr);
    _ = mlx.mlx_map_string_to_array_insert(tmap, "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight", barr);
    _ = mlx.mlx_array_free(aarr);
    _ = mlx.mlx_array_free(barr);
    const mmap = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(mmap);
    const pathz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pathz);
    try mlx.check(mlx.mlx_save_safetensors(pathz, tmap, mmap));

    var file = try loadFile(a, path, .qwen_image21);
    defer file.deinit();
    try testing.expectEqual(@as(usize, 2), file.entries.len);

    const gate = file.find("transformer_blocks.0.img_mlp.gate_layer") orelse return error.MissingGate;
    const proj = file.find("transformer_blocks.0.img_mlp.proj") orelse return error.MissingProj;
    for ([_]struct { e: *const Entry, want: f32 }{ .{ .e = gate, .want = 1.0 }, .{ .e = proj, .want = 2.0 } }) |c| {
        const at_shape = mlx.getShape(c.e.at);
        const bt_shape = mlx.getShape(c.e.bt);
        try testing.expectEqual(@as(c_int, in_dim), at_shape[0]); // A shared, full rank
        try testing.expectEqual(@as(c_int, r), at_shape[1]);
        try testing.expectEqual(@as(c_int, r), bt_shape[0]);
        try testing.expectEqual(@as(c_int, half), bt_shape[1]); // B split in two
        var f32_bt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32_bt);
        try mlx.check(mlx.mlx_astype(&f32_bt, c.e.bt, .float32, s));
        _ = mlx.mlx_array_eval(f32_bt);
        const d = mlx.mlx_array_data_float32(f32_bt) orelse return error.NoData;
        for (d[0 .. r * half]) |v| try testing.expectApproxEqAbs(c.want, v, 1e-4);
    }
}

test "loadFile rejects relative/empty paths (openFileAbsolute UB class)" {
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, "", .generic));
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, "rel/lora.safetensors", .generic));
}

test "validatePath: only an absolute path to a readable file passes" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter.safetensors", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const joined = try std.fmt.allocPrint(testing.allocator, "{s}/adapter.safetensors", .{root});
    defer testing.allocator.free(joined);
    try validatePath(joined);
    // A relative name never names an adapter: the request path serves remote clients whose cwd
    // we cannot see. The launch resolves its own specs before the load ever runs.
    try testing.expectError(error.BadLoraPath, validatePath("adapter.safetensors"));
    try testing.expectError(error.BadLoraPath, validatePath("missing.safetensors"));
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "resolveAdapterWeights: the PEFT directory layout resolves to its weights, an empty dir refuses" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_model.safetensors", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    // The directory layout (the common download) resolves to the weights beside the config.
    const got = try resolveAdapterWeights(io, a, root);
    defer a.free(got);
    try testing.expect(std.mem.endsWith(u8, got, "adapter_model.safetensors"));
    // A file spec passes through as itself.
    const as_file = try resolveAdapterWeights(io, a, got);
    defer a.free(as_file);
    try testing.expectEqualStrings(got, as_file);
    // A directory without weights, and a missing one, refuse by name.
    tmp.dir.createDir(io, "empty", .default_dir) catch {};
    const empty = try std.fmt.allocPrint(a, "{s}/empty", .{root});
    defer a.free(empty);
    try testing.expectError(error.AdapterWeightsMissing, resolveAdapterWeights(io, a, empty));
    try testing.expectError(error.BadLoraPath, resolveAdapterWeights(io, a, "/nonexistent_dir_zz"));
}

test "validatePath refuses a FIFO without waiting for a writer" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const fifo = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/lora.safetensors", .{buf[0..root_len]}, 0);
    defer testing.allocator.free(fifo);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo.ptr, 0o600));

    const Probe = struct {
        done: std.atomic.Value(bool) = .init(false),
        result: anyerror!void = {},
        fn run(self: *@This(), path: []const u8) void {
            self.result = validatePath(path);
            self.done.store(true, .release);
        }
    };
    var probe: Probe = .{};
    const thread = try std.Thread.spawn(.{}, Probe.run, .{ &probe, fifo });
    var waited_ms: u32 = 0;
    while (!probe.done.load(.acquire) and waited_ms < 2000) : (waited_ms += 10) {
        std.Io.sleep(io, .fromMilliseconds(10), .real) catch {};
    }
    const blocked = !probe.done.load(.acquire);
    // A blocked open is released by a writer, so a red run fails instead of hanging.
    if (blocked) {
        const w = std.c.open(fifo.ptr, .{ .ACCMODE = .WRONLY, .NONBLOCK = true });
        if (w >= 0) _ = std.c.close(w);
    }
    thread.join();
    try testing.expect(!blocked);
    try testing.expectError(error.BadLoraPath, probe.result);
}

test "loadFile rejects a MISSING file before mlx can kill the process" {
    // Live: `{"lora_path":"/tmp/nope.safetensors"}` printed
    // `MLX error: [load_safetensors] Failed to open file` and the server was
    // GONE — the client got a dropped connection, not a 400. mlx-c errors are
    // fatal, so a nonexistent path must never reach `mlx_load_safetensors`.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const missing = try std.fmt.allocPrint(testing.allocator, "{s}/definitely-not-here.safetensors", .{buf[0..root_len]});
    defer testing.allocator.free(missing);
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, missing, .generic));
    // A DIRECTORY exists, so an existence check alone would wave it through to
    // mlx and die the same way. It must be a regular file.
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, buf[0..root_len], .generic));
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, "rel/lora.safetensors", .generic));
    try testing.expectError(error.BadLoraPath, loadFile(testing.allocator, "", .generic));
}

test "loadFile: a file that is not safetensors fails without leaving an MLX error for the next request" {
    mlx.installErrorHandler();
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale); // an earlier test's latch would shadow this one's
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "not.safetensors", .data = "root:x:0:0:root:/root:/bin/sh\n" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    const path = try std.fmt.allocPrint(a, "{s}/not.safetensors", .{pbuf[0..root_len]});
    defer a.free(path);
    try std.testing.expectError(error.MlxError, loadFile(a, path, .flux2));
    try std.testing.expect(!mlx.errorPending());
}

fn writeSafetensors(dir: anytype, io: std.Io, path: []const u8, header: []const u8, data: []const u8) !void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, header.len, .little);
    const full = try std.mem.concat(std.heap.page_allocator, u8, &.{ &buf, header, data });
    defer std.heap.page_allocator.free(full);
    try dir.writeFile(io, .{ .sub_path = path, .data = full });
}

fn bf16Bytes(vals: []const f32, out: []u8) void {
    for (vals, 0..) |v, i| {
        const bits: u32 = @bitCast(v);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
}

test "parseAdapterConfig: scale, rslora, targets, and refusals by name" {
    const a = testing.allocator;
    {
        var cfg = try parseAdapterConfig(a,
            \\{"peft_type":"LORA","r":32,"lora_alpha":64.0,"target_modules":["wq_du","wk_dv","wv_dv","wo_ud"],
            \\ "use_dora":false,"task_type":"CAUSAL_LM"}
        );
        defer cfg.deinit();
        try testing.expectEqual(@as(u32, 32), cfg.r);
        try testing.expectApproxEqAbs(@as(f32, 2.0), cfg.scale, 1e-6);
        try testing.expectEqual(@as(usize, 4), cfg.targets.len);
    }
    {
        var cfg = try parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":16,\"lora_alpha\":32.0,\"target_modules\":\"q_proj\",\"use_rslora\":true}");
        defer cfg.deinit();
        try testing.expectApproxEqAbs(@as(f32, 8.0), cfg.scale, 1e-6);
    }
    try testing.expectError(error.UnsupportedPeftType, parseAdapterConfig(a, "{\"peft_type\":\"LORAKRON\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[]}"));
    try testing.expectError(error.UnsupportedPeftOption, parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[],\"use_dora\":true}"));
    try testing.expectError(error.UnsupportedPeftOption, parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[],\"rank_pattern\":{\"attn.wq_du\":16}}"));
    try testing.expectError(error.BadAdapterConfig, parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":8,\"target_modules\":[]}"));
}

test "inkling2 table maps the release's PEFT keys, mlx-lm's, and refuses no others" {
    const a = testing.allocator;
    const cases = [_]struct { key: []const u8, want: []const u8 }{
        .{ .key = "base_model.model.model.llm.layers.3.attn.wq_du", .want = "layers.3.attn.q" },
        .{ .key = "base_model.model.model.llm.layers.3.attn.wk_dv", .want = "layers.3.attn.k" },
        .{ .key = "base_model.model.model.llm.layers.3.attn.wv_dv", .want = "layers.3.attn.v" },
        .{ .key = "base_model.model.model.llm.layers.3.attn.wo_ud", .want = "layers.3.attn.o" },
        .{ .key = "model.language_model.layers.3.self_attn.q_proj", .want = "layers.3.attn.q" },
        .{ .key = "layers.3.self_attn.o_proj", .want = "layers.3.attn.o" },
    };
    for (cases) |c| {
        const full = try std.mem.concat(a, u8, &.{ c.key, ".lora_A.weight" });
        defer a.free(full);
        const info = parseKey(full).?;
        var bufs: [MAX_FANOUT]CanonBuf = undefined;
        var outs: [MAX_FANOUT]CanonMatch = undefined;
        const matches = canonicalize(info.module, info.flat, .inkling2, &bufs, &outs);
        try testing.expectEqual(@as(usize, 1), matches.len);
        try testing.expectEqualStrings(c.want, matches[0].canon);
    }
    // An MLP or unknown target is refused by name (strict), never attached.
    const mlp = parseKey("base_model.model.model.llm.layers.3.mlp.experts.0.gate_up_proj.lora_A.weight").?;
    try testing.expect(!tableHasCanonical(mlp.module, .inkling2));
    try testing.expect(tableHasCanonical("layers.3.attn.q", .inkling2));
}

test "qwen4_exp table maps lm_head and the attention q/k/v/o under every wrapper, and nothing else" {
    const a = testing.allocator;
    for ([_][]const u8{ "", "model.", "language_model.", "language_model.model.", "model.language_model." }) |pfx| {
        for ([_][]const u8{ "lm_head", "layers.39.self_attn.q_proj", "layers.39.self_attn.k_proj", "layers.39.self_attn.v_proj", "layers.39.self_attn.o_proj" }) |want| {
            const full = try std.mem.concat(a, u8, &.{ "base_model.model.", pfx, want, ".lora_A.weight" });
            defer a.free(full);
            const info = parseKey(full).?;
            var bufs: [MAX_FANOUT]CanonBuf = undefined;
            var outs: [MAX_FANOUT]CanonMatch = undefined;
            const matches = canonicalize(info.module, info.flat, .qwen4_exp, &bufs, &outs);
            try testing.expectEqual(@as(usize, 1), matches.len);
            try testing.expectEqualStrings(want, matches[0].canon);
        }
    }
    for ([_][]const u8{ "layers.0.linear_attn.out_proj", "layers.3.self_attn.indexer.index_qk_proj", "layers.3.mlp.shared_expert.up_proj", "mtp.layers.0.self_attn.q_proj" }) |module| {
        try testing.expect(!tableHasCanonical(module, .qwen4_exp));
    }
}

test "loadPeft: a PEFT inkling2 adapter loads strict; an unmapped target refuses by name" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try clearMlxError();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // r=2, alpha=4 → scale 2. A [2,3] (in 3), B [2,4] (out 4, r 2).
    const r: usize = 2;
    const in: usize = 3;
    const out: usize = 4;
    const module = "base_model.model.model.llm.layers.0.attn.wq_du";
    const hdr = try std.fmt.allocPrint(a, "{{\"{s}.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ module, r, in, r * in * 2, module, out, r, r * in * 2, r * in * 2 + out * r * 2 });
    defer a.free(hdr);
    var body: [r * (in + out) * 2]u8 = undefined;
    var av: [r * in]f32 = undefined;
    var bv: [out * r]f32 = undefined;
    for (&av, 0..) |*v, i| v.* = 0.01 * @as(f32, @floatFromInt(i + 1));
    for (&bv, 0..) |*v, i| v.* = 0.02 * @as(f32, @floatFromInt(i + 1));
    bf16Bytes(&av, body[0 .. r * in * 2]);
    bf16Bytes(&bv, body[r * in * 2 ..]);
    const cfg_body = "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4.0,\"target_modules\":[\"wq_du\"],\"use_dora\":false}";
    try writeSafetensors(tmp.dir, io, "adapter_model.safetensors", hdr, &body);
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_body });
    const spec = try std.fmt.allocPrint(a, "{s}/adapter_model.safetensors", .{root});
    defer a.free(spec);

    var ad = try loadPeft(io, a, spec, .inkling2, null, true);
    defer {
        a.free(ad.name);
        ad.file.deinit();
    }
    try testing.expectEqual(@as(usize, 1), ad.file.entries.len);
    try testing.expectEqualStrings("layers.0.attn.q", ad.file.entries[0].module);
    try testing.expectApproxEqAbs(@as(f32, 2.0), ad.file.entries[0].scale, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2.0), ad.scale, 1e-6);
    try testing.expect(ad.digest != 0);

    // The CLI's :scale replaces the config's scaling.
    var ad2 = try loadPeft(io, a, spec, .inkling2, 0.5, true);
    defer {
        a.free(ad2.name);
        ad2.file.deinit();
    }
    try testing.expectApproxEqAbs(@as(f32, 0.5), ad2.file.entries[0].scale, 1e-6);

    // An adapter targeting an unmodeled module refuses by name.
    const bad_module = "base_model.model.model.llm.layers.0.mlp.down_proj";
    const hdr2 = try std.fmt.allocPrint(a, "{{\"{s}.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ bad_module, r, in, r * in * 2, bad_module, out, r, r * in * 2, r * in * 2 + out * r * 2 });
    defer a.free(hdr2);
    try writeSafetensors(tmp.dir, io, "bad.safetensors", hdr2, &body);
    const bad_spec = try std.fmt.allocPrint(a, "{s}/bad.safetensors", .{root});
    defer a.free(bad_spec);
    try testing.expectError(error.UnknownAdapterModule, loadPeft(io, a, bad_spec, .inkling2, null, true));
}

test "foldDense equals W + scale·(B@A) within bf16 rounding" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try clearMlxError();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const r: usize = 2;
    const in: usize = 3;
    const out: usize = 4;
    const module = "base_model.model.model.llm.layers.0.attn.wo_ud";
    const hdr = try std.fmt.allocPrint(a, "{{\"{s}.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ module, r, in, r * in * 2, module, out, r, r * in * 2, r * in * 2 + out * r * 2 });
    defer a.free(hdr);
    var body: [r * (in + out) * 2]u8 = undefined;
    var av: [r * in]f32 = undefined; // lora_A stored row-major [r, in]: A[t, i] = av[t*in + i]
    var bv: [out * r]f32 = undefined; // lora_B stored row-major [out, r]: B[j, t] = bv[j*r + t]
    for (&av, 0..) |*v, i| v.* = 0.05 * @as(f32, @floatFromInt(@as(i64, @intCast(i)) - 3));
    for (&bv, 0..) |*v, i| v.* = 0.1 * @as(f32, @floatFromInt(@as(i64, @intCast(i)) - 5));
    bf16Bytes(&av, body[0 .. r * in * 2]);
    bf16Bytes(&bv, body[r * in * 2 ..]);
    try writeSafetensors(tmp.dir, io, "adapter_model.safetensors", hdr, &body);
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4.0,\"target_modules\":[\"wo_ud\"]}" });
    const spec = try std.fmt.allocPrint(a, "{s}/adapter_model.safetensors", .{root});
    defer a.free(spec);
    var ad = try loadPeft(io, a, spec, .inkling2, null, true);
    defer {
        a.free(ad.name);
        ad.file.deinit();
    }
    const e = &ad.file.entries[0];

    // The released layout, [out, in] — the frame inkling2 stores dense projections in.
    var wv: [out * in]f32 = undefined;
    for (&wv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.31) * 0.5;
    const w_shape = [_]c_int{ @intCast(out), @intCast(in) };
    const w = mlx.mlx_array_new_data(&wv, &w_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(w);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const folded = try foldDense(w, .{ .at = e.at, .bt = e.bt, .scale = e.scale }, .out_in, s);
    defer _ = mlx.mlx_array_free(folded);
    const fs = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(fs);
    var f32v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32v);
    try mlx.check(mlx.mlx_astype(&f32v, folded, .float32, fs));
    _ = mlx.mlx_array_eval(f32v);
    const fd = mlx.mlx_array_data_float32(f32v) orelse return error.NoData;
    // want[j*in + i] = W[j,i] + scale·Σ_t A[t,i]·B[j,t]
    var max_abs: f32 = 0;
    for (0..out) |j| for (0..in) |i| {
        var dot: f32 = 0;
        for (0..r) |k| dot += av[k * in + i] * bv[j * r + k];
        const want = wv[j * in + i] + e.scale * dot;
        max_abs = @max(max_abs, @abs(fd[j * in + i] - want));
    };
    try testing.expect(max_abs <= 1e-2);
}

test "setLaunch/launchFor/serverAdapterId route a launch's aliases" {
    setLaunch("/models/base", .{ .path = "/adapters/pi", .scale = 1.5 }, &.{
        .{ .alias = "inkling-2-mini-pi", .path = "/adapters/pi", .id = aliasId("inkling-2-mini-pi") },
    });
    defer setLaunch("", null, &.{});
    const v = launchFor("/models/base");
    try testing.expect(v.any());
    try testing.expectEqual(@as(f32, 1.5), v.single.?.scale);
    try testing.expectEqual(@as(u64, aliasId("inkling-2-mini-pi")), serverAdapterId("inkling-2-mini-pi"));
    try testing.expectEqual(@as(u64, 0), serverAdapterId("inkling-2-mini"));
    try testing.expectEqualStrings("/models/base", serverAliasBase("inkling-2-mini-pi").?);
    try testing.expect(launchFor("/models/other").single == null);
    // An unknown name is not an alias of the launch: null, whatever the base is.
    try testing.expect(serverAliasBase("other-model") == null);
}

test "parseSpec splits a trailing numeric scale and keeps a path with a non-numeric colon tail" {
    const s1 = try parseSpec("/adapters/pi:0.5");
    try testing.expectEqualStrings("/adapters/pi", s1.path);
    try testing.expectEqual(@as(f32, 0.5), s1.scale.?);
    const s2 = try parseSpec("/adapters/pi");
    try testing.expectEqualStrings("/adapters/pi", s2.path);
    try testing.expect(s2.scale == null);
    const s3 = try parseSpec("/a/b:c");
    try testing.expectEqualStrings("/a/b:c", s3.path);
    try testing.expect(s3.scale == null);
    try testing.expectError(error.BadLoraScale, parseSpec(":2"));
    try testing.expectError(error.BadLoraScale, parseSpec("/a:-1"));
    try testing.expectError(error.EmptyLoraSpec, parseSpec(""));
}

test "launchNamespace keys a launch's adapters per model and propsFor matches the launch's dir" {
    setLaunch("/models/base", .{ .path = "/adapters/pi" }, &.{});
    defer setLaunch("", null, &.{});
    var buf: [64]u8 = undefined;
    try testing.expect(launchNamespace(&buf, "/models/base") != null);
    try testing.expect(launchNamespace(&buf, "/models/other") == null);
    const none = blk: {
        setLaunch("/models/base", null, &.{});
        break :blk launchNamespace(&buf, "/models/base");
    };
    try testing.expect(none == null);

    publishProps("/models/base", &.{.{ .alias = "pi", .name = "pi", .scale = 2, .folded = false, .digest = 9 }});
    try testing.expectEqual(@as(usize, 1), propsFor("/models/base").len);
    try testing.expectEqual(@as(usize, 0), propsFor("/models/other").len);
    try testing.expectEqualStrings("pi", propsFor("/models/base")[0].name);
}

test "launchNamespace changes with the adapter's scale and with a rewritten weights file at the same path" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"fine_tune_type\":\"lora\",\"lora_parameters\":{\"rank\":2,\"scale\":20.0}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapters.safetensors", .data = "aaaa" });
    defer setLaunch("", null, &.{});
    var b0: [64]u8 = undefined;
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    var b3: [64]u8 = undefined;
    setLaunch("/models/base", .{ .path = root }, &.{});
    const first = launchNamespace(&b0, "/models/base").?;
    try testing.expectEqualStrings(first, launchNamespace(&b1, "/models/base").?);
    setLaunch("/models/base", .{ .path = root, .scale = 2 }, &.{});
    try testing.expect(!std.mem.eql(u8, first, launchNamespace(&b2, "/models/base").?));
    // Retrained in place: same path, same size, new bytes and a later mtime.
    setLaunch("/models/base", .{ .path = root }, &.{});
    try tmp.dir.writeFile(io, .{ .sub_path = "adapters.safetensors", .data = "bbbb" });
    const f = try tmp.dir.openFile(io, "adapters.safetensors", .{ .mode = .read_write });
    defer f.close(io);
    const st = try f.stat(io);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = st.mtime.nanoseconds + std.time.ns_per_s } } });
    try testing.expect(!std.mem.eql(u8, first, launchNamespace(&b3, "/models/base").?));
}

test "aliasShadows: the primary model's id and any discovered id refuse an equal alias" {
    try testing.expect(aliasShadows("inkling-2-mini", "inkling-2-mini", &.{}));
    try testing.expect(aliasShadows("qwen3", "", &.{ "org/Inkling-2-Mini", "qwen3" }));
    try testing.expect(!aliasShadows("pi", "inkling-2-mini", &.{ "org/Inkling-2-Mini", "qwen3" }));
    try testing.expect(!aliasShadows("pi", "", &.{}));
    // Past a scan's first page: the 9th discovered id is checked like any other.
    const nine = [_][]const u8{ "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "qwen3" };
    try testing.expect(aliasShadows("qwen3", "", &nine));
    try testing.expect(!aliasShadows("pi", "", &nine));
}

// ── text adapters on a Qwen 3.5 trunk: mlx-lm's format, the qwen3_5 table, `textRef` ──

fn testArr(buf: []const f32, shape: []const c_int) mlx.mlx_array {
    return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
}

fn testToF32(a: mlx.mlx_array, out: []f32, s: mlx.mlx_stream) !void {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_astype(&c, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_float32(c).?;
    @memcpy(out, p[0..out.len]);
}

fn testFreeRef(r: Ref) void {
    _ = mlx.mlx_array_free(r.at);
    _ = mlx.mlx_array_free(r.bt);
}

test "parseKey and parseAdapterConfig read mlx-lm's spelling beside PEFT's" {
    const a = parseKey("language_model.model.layers.3.self_attn.q_proj.lora_a").?;
    try testing.expectEqualStrings("language_model.model.layers.3.self_attn.q_proj", a.module);
    try testing.expect(a.role == .a and a.mlx_lm);
    const b = parseKey("model.layers.0.mlp.down_proj.lora_b").?;
    try testing.expect(b.role == .b and b.mlx_lm);
    try testing.expect(!parseKey("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight").?.mlx_lm);

    const al = testing.allocator;
    var cfg = try parseAdapterConfig(al, "{\"fine_tune_type\":\"lora\",\"num_layers\":-1,\"lora_parameters\":{\"rank\":16,\"scale\":20.0,\"keys\":[\"q\"]}}");
    defer cfg.deinit();
    try testing.expectEqual(@as(f32, 20.0), cfg.scale);
    try testing.expectEqual(@as(u32, 16), cfg.r);
    try testing.expectError(error.UnsupportedPeftType, parseAdapterConfig(al, "{\"fine_tune_type\":\"dora\",\"lora_parameters\":{\"scale\":2}}"));
    try testing.expectError(error.BadAdapterConfig, parseAdapterConfig(al, "{\"lora_parameters\":{\"rank\":8}}"));
}

test "qwen3_5 table maps mlx-lm's, Hugging Face's and a text pack's keys onto the trunk's names, and no others" {
    const cases = [_]struct { key: []const u8, want: []const u8 }{
        .{ .key = "language_model.model.layers.3.linear_attn.in_proj_qkv.lora_a", .want = "layers.3.linear_attn.in_proj_qkv" },
        .{ .key = "base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight", .want = "layers.3.self_attn.o_proj" },
        .{ .key = "model.layers.11.mlp.up_proj.lora_b", .want = "layers.11.mlp.up_proj" },
    };
    for (cases) |c| {
        const info = parseKey(c.key).?;
        var bufs: [MAX_FANOUT]CanonBuf = undefined;
        var outs: [MAX_FANOUT]CanonMatch = undefined;
        const matches = canonicalize(info.module, info.flat, .qwen3_5, &bufs, &outs);
        try testing.expectEqual(@as(usize, 1), matches.len);
        try testing.expectEqualStrings(c.want, matches[0].canon);
        try testing.expect(tableHasCanonical(matches[0].canon, .qwen3_5));
    }
    try testing.expect(!tableHasCanonical("layers.3.mlp.experts.0.gate_proj", .qwen3_5));
    try testing.expect(!tableHasCanonical("layers.0.mlp.not_a_projection", .qwen3_5));
}

test "bailing_hybrid table maps mlx-lm's Ling adapter keys onto the trunk's names; routed experts and the router are no target" {
    const cases = [_]struct { key: []const u8, want: []const u8 }{
        .{ .key = "model.layers.3.attention.q_a_proj.lora_a", .want = "layers.3.attention.q_a_proj" },
        .{ .key = "model.layers.0.attention.f_proj.lora_b", .want = "layers.0.attention.f_proj" },
        .{ .key = "model.layers.12.mlp.shared_experts.down_proj.lora_a", .want = "layers.12.mlp.shared_experts.down_proj" },
        .{ .key = "layers.7.attention.dense.lora_b", .want = "layers.7.attention.dense" },
    };
    for (cases) |c| {
        const info = parseKey(c.key).?;
        var bufs: [MAX_FANOUT]CanonBuf = undefined;
        var outs: [MAX_FANOUT]CanonMatch = undefined;
        const matches = canonicalize(info.module, info.flat, .bailing_hybrid, &bufs, &outs);
        try testing.expectEqual(@as(usize, 1), matches.len);
        try testing.expectEqualStrings(c.want, matches[0].canon);
        try testing.expect(tableHasCanonical(matches[0].canon, .bailing_hybrid));
    }
    try testing.expect(!tableHasCanonical("layers.3.mlp.switch_mlp.gate_proj", .bailing_hybrid));
    try testing.expect(!tableHasCanonical("layers.3.mlp.gate", .bailing_hybrid));
    try testing.expect(!tableHasCanonical("layers.3.self_attn.q_proj", .bailing_hybrid));
}

test "gemma4 table maps mlx-lm's, Hugging Face's and a text pack's keys onto the trunk's names; routed experts and the router are no target" {
    const cases = [_]struct { key: []const u8, want: []const u8 }{
        .{ .key = "language_model.model.layers.3.self_attn.q_proj.lora_a", .want = "layers.3.self_attn.q_proj" },
        .{ .key = "base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight", .want = "layers.3.self_attn.o_proj" },
        .{ .key = "model.layers.11.mlp.up_proj.lora_b", .want = "layers.11.mlp.up_proj" },
        .{ .key = "layers.2.per_layer_input_gate.lora_a", .want = "layers.2.per_layer_input_gate" },
        .{ .key = "language_model.model.layers.0.per_layer_projection.lora_b", .want = "layers.0.per_layer_projection" },
    };
    for (cases) |c| {
        const info = parseKey(c.key).?;
        var bufs: [MAX_FANOUT]CanonBuf = undefined;
        var outs: [MAX_FANOUT]CanonMatch = undefined;
        const matches = canonicalize(info.module, info.flat, .gemma4, &bufs, &outs);
        try testing.expectEqual(@as(usize, 1), matches.len);
        try testing.expectEqualStrings(c.want, matches[0].canon);
        try testing.expect(tableHasCanonical(matches[0].canon, .gemma4));
    }
    try testing.expect(!tableHasCanonical("layers.3.experts.switch_glu.gate_proj", .gemma4));
    try testing.expect(!tableHasCanonical("layers.3.router.proj", .gemma4));
    try testing.expect(!tableHasCanonical("layers.0.mlp.not_a_projection", .gemma4));
}

test "loadPeft: an mlx-lm adapter loads in Ref's orientation at its own scale; a stray or half pair refuses" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try clearMlxError();
    const al = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const r: usize = 2;
    const in: usize = 3;
    const out: usize = 4;
    var body: [r * (in + out) * 2]u8 = undefined;
    var av: [in * r]f32 = undefined;
    var bv: [r * out]f32 = undefined;
    for (&av, 0..) |*v, i| v.* = 0.01 * @as(f32, @floatFromInt(i + 1));
    for (&bv, 0..) |*v, i| v.* = 0.02 * @as(f32, @floatFromInt(i + 1));
    bf16Bytes(&av, body[0 .. in * r * 2]);
    bf16Bytes(&bv, body[in * r * 2 ..]);
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"fine_tune_type\":\"lora\",\"lora_parameters\":{\"rank\":2,\"scale\":20.0}}" });
    const pair = struct {
        fn hdr(a: std.mem.Allocator, ka: []const u8, kb: []const u8) ![]u8 {
            return std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ ka, in, r, in * r * 2, kb, r, out, in * r * 2, (in + out) * r * 2 });
        }
    }.hdr;
    const m = "language_model.model.layers.0.self_attn.q_proj";
    const good = try pair(al, m ++ ".lora_a", m ++ ".lora_b");
    defer al.free(good);
    try writeSafetensors(tmp.dir, io, "adapters.safetensors", good, &body);

    // The directory resolves to mlx-lm's file name.
    var ad = try loadPeft(io, al, root, .qwen3_5, null, true);
    defer {
        al.free(ad.name);
        ad.file.deinit();
    }
    try testing.expectEqual(@as(usize, 1), ad.file.entries.len);
    const e = ad.file.entries[0];
    try testing.expectEqualStrings("layers.0.self_attn.q_proj", e.module);
    try testing.expectApproxEqAbs(@as(f32, 20.0), e.scale, 1e-6);
    // Ref's orientation as stored: at [in, r] holds A as written, bt [r, out] holds B.
    try testing.expectEqualSlices(c_int, &.{ in, r }, mlx.getShape(e.at));
    try testing.expectEqualSlices(c_int, &.{ r, out }, mlx.getShape(e.bt));
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var got: [in * r]f32 = undefined;
    try testToF32(e.at, &got, s);
    for (got, av) |g, w| try testing.expectApproxEqAbs(w, g, 1e-3);

    const stray = try pair(al, "language_model.model.layers.0.mlp.not_a_projection.lora_a", "language_model.model.layers.0.mlp.not_a_projection.lora_b");
    defer al.free(stray);
    try writeSafetensors(tmp.dir, io, "stray.safetensors", stray, &body);
    const stray_spec = try std.fmt.allocPrint(al, "{s}/stray.safetensors", .{root});
    defer al.free(stray_spec);
    try testing.expectError(error.UnknownAdapterModule, loadPeft(io, al, stray_spec, .qwen3_5, null, true));

    // A complete q pair beside a k_proj that ships only its B.
    const half = try std.fmt.allocPrint(al, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ m ++ ".lora_a", in, r, in * r * 2, m ++ ".lora_b", r, out, in * r * 2, (in + out) * r * 2, "language_model.model.layers.0.self_attn.k_proj.lora_b", r, out, (in + out) * r * 2, (in + 2 * out) * r * 2 });
    defer al.free(half);
    var body3: [r * (in + 2 * out) * 2]u8 = undefined;
    @memcpy(body3[0..body.len], &body);
    @memcpy(body3[body.len..], body[in * r * 2 ..]);
    try writeSafetensors(tmp.dir, io, "half.safetensors", half, &body3);
    const half_spec = try std.fmt.allocPrint(al, "{s}/half.safetensors", .{root});
    defer al.free(half_spec);
    try testing.expectError(error.IncompleteAdapter, loadPeft(io, al, half_spec, .qwen3_5, null, true));
}

test "textRef: a pre-rotated A reads the rotated activation as the plain A reads x" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const in: usize = 2048;
    const r: usize = 4;
    const out: usize = 24;
    const rows: usize = 3;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var xb: [rows * in]f32 = undefined;
    for (&xb) |*v| v.* = rnd.floatNorm(f32);
    var ab: [in * r]f32 = undefined;
    for (&ab) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    var bb: [r * out]f32 = undefined;
    for (&bb) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    var sb: [in]f32 = undefined;
    for (&sb) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
    const x = testArr(&xb, &.{ 1, @intCast(rows), @intCast(in) });
    defer _ = mlx.mlx_array_free(x);
    const a_raw = testArr(&ab, &.{ @intCast(in), @intCast(r) });
    defer _ = mlx.mlx_array_free(a_raw);
    const b_raw = testArr(&bb, &.{ @intCast(r), @intCast(out) });
    defer _ = mlx.mlx_array_free(b_raw);
    const signs = testArr(&sb, &.{@intCast(in)});
    defer _ = mlx.mlx_array_free(signs);
    const scale: f32 = 20.0;
    // Dense reference on the host: scale * (x·A)·B.
    var want: [rows * out]f32 = @splat(0);
    for (0..rows) |i| {
        var h: [r]f32 = @splat(0);
        for (0..r) |k| for (0..in) |j| {
            h[k] += xb[i * in + j] * ab[j * r + k];
        };
        for (0..out) |o| for (0..r) |k| {
            want[i * out + o] += scale * h[k] * bb[k * out + o];
        };
    }
    const xr = try rht.transform(x, signs, 1024, false, s);
    defer _ = mlx.mlx_array_free(xr);
    const zero_buf: [rows * out]f32 = @splat(0);
    const p = try textRef(a_raw, b_raw, signs, 1024, scale, .float32, s);
    defer testFreeRef(p);
    try testing.expectEqualSlices(c_int, &.{ @intCast(in), @intCast(r) }, mlx.getShape(p.at));
    const y0 = testArr(&zero_buf, &.{ 1, @intCast(rows), @intCast(out) });
    defer _ = mlx.mlx_array_free(y0);
    const y = try addTo(y0, xr, &.{p}, s);
    defer _ = mlx.mlx_array_free(y);
    var got: [rows * out]f32 = undefined;
    try testToF32(y, &got, s);
    for (got, want) |g, w| try testing.expectApproxEqAbs(w, g, 2e-3 + 1e-3 * @abs(w));
    // And the unrotated ref on x is the same delta: the rotation is the only difference.
    const pu = try textRef(a_raw, b_raw, null, 1024, scale, .float32, s);
    defer testFreeRef(pu);
    const yu = try addTo(y0, x, &.{pu}, s);
    defer _ = mlx.mlx_array_free(yu);
    var gu: [rows * out]f32 = undefined;
    try testToF32(yu, &gu, s);
    for (gu, want) |g, w| try testing.expectApproxEqAbs(w, g, 2e-3 + 1e-3 * @abs(w));
}

test "textRef keeps A and scale*B in the activation dtype it is given, never another array's" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ab: [32 * 2]f32 = @splat(0.01);
    const bb: [2 * 8]f32 = @splat(0.02);
    const a_raw = testArr(&ab, &.{ 32, 2 });
    defer _ = mlx.mlx_array_free(a_raw);
    const b_raw = testArr(&bb, &.{ 2, 8 });
    defer _ = mlx.mlx_array_free(b_raw);
    inline for (.{ mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float16, mlx.mlx_dtype.float32 }) |act| {
        const p = try textRef(a_raw, b_raw, null, 0, 20.0, act, s);
        defer testFreeRef(p);
        try testing.expectEqual(act, mlx.mlx_array_dtype(p.at));
        try testing.expectEqual(act, mlx.mlx_array_dtype(p.bt));
        var got: [16]f32 = undefined;
        try testToF32(p.bt, &got, s);
        for (got) |g| try testing.expectApproxEqAbs(@as(f32, 0.4), g, 2e-3);
    }
}

test "joinRefs: a joined group's delta slices into each part's own delta, zeros where a part has none" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const in: usize = 64;
    const widths = [_]c_int{ 8, 4, 2, 6 };
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var xb: [2 * in]f32 = undefined;
    for (&xb) |*v| v.* = rnd.floatNorm(f32);
    const x = testArr(&xb, &.{ 1, 2, @intCast(in) });
    defer _ = mlx.mlx_array_free(x);
    var pairs: [2]Ref = undefined;
    var bufs: [2][2][in * 8]f32 = undefined;
    for (&pairs, 0..) |*p, k| {
        const w: usize = @intCast(widths[k * 3]); // parts 0 and 3 carry adapters
        for (&bufs[k][0]) |*v| v.* = rnd.floatNorm(f32) * 0.1;
        for (&bufs[k][1]) |*v| v.* = rnd.floatNorm(f32) * 0.1;
        const ar = testArr(bufs[k][0][0 .. in * 3], &.{ @intCast(in), 3 });
        defer _ = mlx.mlx_array_free(ar);
        const br = testArr(bufs[k][1][0 .. 3 * w], &.{ 3, @intCast(w) });
        defer _ = mlx.mlx_array_free(br);
        p.* = try textRef(ar, br, null, 0, 2.0, .float32, s);
    }
    defer for (pairs) |p| testFreeRef(p);
    const j = (try joinRefs(&.{ &pairs[0], null, null, &pairs[1] }, &widths, s)).?;
    defer testFreeRef(j);
    const zeros20: [2 * 20]f32 = @splat(0);
    const y0 = testArr(&zeros20, &.{ 1, 2, 20 });
    defer _ = mlx.mlx_array_free(y0);
    const yj = try addTo(y0, x, &.{j}, s);
    defer _ = mlx.mlx_array_free(yj);
    var got: [2 * 20]f32 = undefined;
    try testToF32(yj, &got, s);
    var own: [2][2 * 8]f32 = undefined;
    for (&pairs, 0..) |*p, k| {
        const w: usize = @intCast(widths[k * 3]);
        const zb: [2 * 8]f32 = @splat(0);
        const z = testArr(zb[0 .. 2 * w], &.{ 1, 2, @intCast(w) });
        defer _ = mlx.mlx_array_free(z);
        const y = try addTo(z, x, &.{p.*}, s);
        defer _ = mlx.mlx_array_free(y);
        try testToF32(y, own[k][0 .. 2 * w], s);
    }
    for (0..2) |row| {
        const g = got[row * 20 ..][0..20];
        for (0..8) |c| try testing.expectApproxEqAbs(own[0][row * 8 + c], g[c], 1e-5);
        for (8..14) |c| try testing.expectEqual(@as(f32, 0), g[c]);
        for (0..6) |c| try testing.expectApproxEqAbs(own[1][row * 6 + c], g[14 + c], 1e-5);
    }
    try testing.expect((try joinRefs(&.{ null, null }, widths[0..2], s)) == null);
}

test "addTo over a row split's share: every row comes out as the whole sequence's do" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const parity = @import("../testing/parity.zig");
    // MiniMax-H3's 832x480 sequence and Turbo qkv adapter over a pair: on an M5 a plain rank-64 x@A over either share
    // tiles, and rounds, unlike the whole's (up to 1.6e-2), which drifted 4 Turbo steps to 17 dB from one Mac; so does
    // one past the adapter's inputs but under 2048 rows. On NAX, shares past 2048 rows run unpadded and still match.
    const out: c_int = 512;
    for ([_][3]c_int{ .{ 2817, 1295, 5376 }, .{ 2817, 1295, 1024 }, .{ 4500, 2100, 5376 } }) |shape| {
        const whole, const cut, const in = shape;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 3));
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ whole, in }, 2, .bfloat16, 0, 1, key, s));
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_random_normal(&y, &[_]c_int{ whole, out }, 2, .bfloat16, 0, 1, key, s));
        var ref: Ref = .{ .at = mlx.mlx_array_new(), .bt = mlx.mlx_array_new(), .scale = 1.0 };
        defer testFreeRef(ref);
        try mlx.check(mlx.mlx_random_normal(&ref.at, &[_]c_int{ in, 64 }, 2, .bfloat16, 0, 0.02, key, s));
        try mlx.check(mlx.mlx_random_normal(&ref.bt, &[_]c_int{ 64, out }, 2, .bfloat16, 0, 0.02, key, s));
        const want = try addTo(y, x, &.{ref}, s);
        defer _ = mlx.mlx_array_free(want);
        defer row_split.share().* = null;
        for ([_][2]c_int{ .{ 0, cut }, .{ cut, whole } }) |b| {
            row_split.share().* = .{ .mine = @intCast(b[1] - b[0]), .whole = @intCast(whole) };
            var part: [3]mlx.mlx_array = undefined;
            for (&part, [_]mlx.mlx_array{ x, y, want }) |*p, src| {
                p.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(p, src, &[_]c_int{ b[0], 0 }, 2, &[_]c_int{ b[1], mlx.getShape(src)[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            }
            defer for (part) |p| {
                _ = mlx.mlx_array_free(p);
            };
            const got = try addTo(part[1], part[0], &.{ref}, s);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(f32, 0), try parity.maxAbsDiffF32(got, part[2], s));
        }
    }
}
