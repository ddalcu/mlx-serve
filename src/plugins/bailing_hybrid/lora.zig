//! The launch's `--lora` adapter on a Ling 3.0 pack, served unfused: each named projection gets a runtime `lora.Ref`
//! that `Model.mm` adds. A joined q|k|v or gate|up carries its parts' refs block-diagonal (`lora.joinRefs`).
//! Anything the pack cannot take fails the load, never a silently unadapted layer.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const lora = @import("../../sdk/weights/lora.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const log = @import("../../sdk/util/log.zig");

const Array = mlx.mlx_array;
const Linear = trunk.Linear;
const gpa = std.heap.c_allocator;

pub const Error = error{ LoraModules, LoraStreamedPack, LoraUnsupportedLayout, LoraShape, LoraUnmatched };

/// `[in, out]` of a stored projection: a dense weight is kept transposed `[in, out]`; a quantized one is
/// `[out, packed in]`.
fn dims(l: *const Linear) Error![2]c_int {
    // An outside (`ext`) or block-scaled fp8 (`bits` 0) projection has no width to read here.
    if (l.ext != null or (l.s.ctx != null and l.bits == 0)) return error.LoraUnsupportedLayout;
    const sh = mlx.getShape(l.w);
    if (l.s.ctx == null) return .{ sh[0], sh[1] };
    return .{ @divExact(sh[sh.len - 1] * 32, @as(c_int, @intCast(l.bits))), sh[0] };
}

/// Hands `r`'s arrays to the model (freed with it), or frees them when that fails.
fn set(m: *trunk.Model, l: *Linear, r: lora.Ref) !void {
    m.owned.ensureUnusedCapacity(gpa, 2) catch |e| {
        _ = mlx.mlx_array_free(r.at);
        _ = mlx.mlx_array_free(r.bt);
        return e;
    };
    m.owned.appendAssumeCapacity(r.at);
    m.owned.appendAssumeCapacity(r.bt);
    l.lora_refs[0] = r;
    l.lora_count = 1;
}

fn refOf(l: *const Linear) ?*const lora.Ref {
    return if (l.lora_count > 0) &l.lora_refs[0] else null;
}

const Ctx = struct {
    m: *trunk.Model,
    ad: *lora.LoadedAdapter,
    act: mlx.mlx_dtype,
    taken: usize = 0,
    n: usize = 0,
    nb: [128]u8 = undefined,

    /// The adapter's ref for `layers.<i>.<name>` sized for a projection `[in -> out]`, or null when it names none.
    fn ref(c: *Ctx, i: usize, name: []const u8, in: c_int, out: c_int) !?lora.Ref {
        const module = try std.fmt.bufPrint(&c.nb, "layers.{d}.{s}", .{ i, name });
        const e = c.ad.file.find(module) orelse return null;
        c.taken += 1;
        const ash = mlx.getShape(e.at);
        const bsh = mlx.getShape(e.bt);
        if (ash[0] != in or bsh[1] != out) {
            log.err("[lora] {s}: A {any} / B {any} do not fit the projection [{d} -> {d}]\n", .{ module, ash, bsh, in, out });
            return error.LoraShape;
        }
        return try lora.textRef(e.at, e.bt, null, 0, e.scale, c.act, c.m.s);
    }

    /// The adapter's module `name` on projection `l`, when it names one.
    fn one(c: *Ctx, i: usize, name: []const u8, l: *Linear) !void {
        if (l.w.ctx == null) return;
        const in, const out = try dims(l);
        if (try c.ref(i, name, in, out)) |r| {
            try set(c.m, l, r);
            c.n += 1;
        }
    }
};

/// Attach the launch's adapter for `model_dir` to the loaded trunk `m` (a no-op when the launch names none).
pub fn attach(m: *trunk.Model, model_dir: []const u8) !void {
    const lv = lora.launchFor(model_dir);
    if (!lv.any()) return;
    if (lv.modules.len > 0) {
        log.err("[lora] {s}: --lora-module is not served on bailing_hybrid; pass the adapter as --lora\n", .{model_dir});
        return error.LoraModules;
    }
    if (m.c.streamed_bank or m.bank != null or m.experts != null) return error.LoraStreamedPack;
    const single = lv.single.?;
    var ad = try lora.loadPeft(std.Io.Threaded.global_single_threaded.io(), gpa, single.path, .bailing_hybrid, single.scale, true);
    defer {
        gpa.free(ad.name);
        ad.file.deinit();
    }
    // `Model.embedding` hands the trunk bf16 activations whatever the pack stores.
    const act: mlx.mlx_dtype = .bfloat16;
    var c: Ctx = .{ .m = m, .ad = &ad, .act = act };
    const cf = m.c;
    for (m.layers, 0..) |*L, i| {
        switch (L.mixer) {
            .kda => |*k| {
                if (k.in.built() or k.a2.w.ctx != null or k.z2.w.ctx != null) return error.LoraUnsupportedLayout;
                const hidden: c_int = @intCast(cf.hidden_size);
                if (k.qkv.w.ctx != null) {
                    // q|k|v joined at load: each part's ref, then the block-diagonal join on the joined projection.
                    const kw: c_int = @intCast(cf.linear_num_key_heads * cf.linear_key_head_dim);
                    const vw: c_int = @intCast(cf.linear_num_value_heads * cf.linear_value_head_dim);
                    const widths = [3]c_int{ kw, kw, vw };
                    const in, const out = try dims(&k.qkv);
                    if (in != hidden or out != kw + kw + vw) return error.LoraUnsupportedLayout;
                    var parts: [3]?lora.Ref = .{ null, null, null };
                    defer for (parts) |p| if (p) |r| {
                        _ = mlx.mlx_array_free(r.at);
                        _ = mlx.mlx_array_free(r.bt);
                    };
                    for (&parts, [_][]const u8{ "attention.q_proj", "attention.k_proj", "attention.v_proj" }, widths) |*p, name, w| p.* = try c.ref(i, name, in, w);
                    var ptrs: [3]?*const lora.Ref = undefined;
                    for (&ptrs, &parts) |*q, *p| q.* = if (p.*) |*r| r else null;
                    if (try lora.joinRefs(&ptrs, &widths, m.s)) |j| {
                        try set(m, &k.qkv, j);
                        c.n += 1;
                    }
                } else for (&k.qkv_parts, [_][]const u8{ "attention.q_proj", "attention.k_proj", "attention.v_proj" }) |*p, name| try c.one(i, name, p);
                try c.one(i, "attention.g_proj", &k.z);
                try c.one(i, "attention.f_proj", &k.a);
                try c.one(i, "attention.b_proj", &k.b);
                try c.one(i, "attention.o_proj", &k.out);
            },
            .mla => |*a| {
                try c.one(i, "attention.q_proj", &a.q);
                try c.one(i, "attention.q_a_proj", &a.q_a);
                try c.one(i, "attention.q_b_proj", &a.q_b);
                try c.one(i, "attention.kv_a_proj_with_mqa", &a.kv_a);
                try c.one(i, "attention.kv_b_proj", &a.kv_b);
                try c.one(i, "attention.g_proj", &a.g);
                try c.one(i, "attention.dense", &a.o);
            },
            .dsa => return error.LoraUnsupportedLayout,
        }
        switch (L.mlp) {
            .dense => |*d| {
                try c.one(i, "mlp.gate_proj", &d.gate);
                try c.one(i, "mlp.up_proj", &d.up);
                try c.one(i, "mlp.down_proj", &d.down);
                // The joined gate|up read (one row, serial rows) carries both parts' deltas.
                if (d.gu.built()) if (try lora.joinRefs(&.{ refOf(&d.gate), refOf(&d.up) }, d.gu.widths[0..2], m.s)) |j| try set(m, &d.gu.lin, j);
            },
            .moe => |*mw| if (mw.shared) |*se| {
                try c.one(i, "mlp.shared_experts.gate_proj", &se.gate);
                try c.one(i, "mlp.shared_experts.up_proj", &se.up);
                try c.one(i, "mlp.shared_experts.down_proj", &se.down);
                // A model's own one-kernel MoE reads the shared expert's raw weights.
                if (mw.fused != null and (se.gate.lora_count + se.up.lora_count + se.down.lora_count) > 0) return error.LoraUnsupportedLayout;
            },
        }
    }
    if (c.taken != ad.file.entries.len) {
        log.err("[lora] {s}: {d} of {d} adapter modules name no projection of this pack\n", .{ ad.name, ad.file.entries.len - c.taken, ad.file.entries.len });
        return error.LoraUnmatched;
    }
    const meta = try gpa.alloc(lora.AdapterMeta, 1);
    meta[0] = .{ .alias = "", .name = try gpa.dupe(u8, ad.name), .scale = ad.scale, .folded = false, .digest = ad.digest };
    lora.publishProps(model_dir, meta);
    log.info("[lora] attached {d} projections/groups from {d} modules, scale {d}, {s}\n", .{ c.n, c.taken, ad.scale, @tagName(act) });
}
