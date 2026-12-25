//! sdk/blocks/attention/kv_view.
//! Owns DenseKVView, SlidingView.

const mlx = @import("../../../mlx/ffi.zig");
const kv_quant = @import("kv_quant.zig");

/// Materialized dense `[B,H,T,D]` K/V pair handed to SDPA. Owns its arrays
/// only when `owned == true` (i.e. when the cache stores quantized data and
/// `KVCache.denseView` had to dequantize on read). In dense mode `k`/`v`
/// alias the cache's `key_view`/`value_view` and `deinit` is a no-op.
///
/// Phase 2 (fused-attn): in `.affine` mode the view ALSO carries borrowed
/// references to the cache's quantized K/V triples (`k_triple_q`, etc.).
/// SDPA call sites that opt into the fused path (`ctx.kv_attn_fused`) read
/// the triple via `quantTriple()`; everyone else uses `k`/`v` as before
/// and pays for the dense materialization. The arrays are non-owning
/// borrows of the cache's `key_view` / `key_scales_view` / `key_biases_view`
/// (and the V trio) — the cache keeps them alive for the request's lifetime.
pub const DenseKVView = struct {
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    owned: bool,

    /// Borrowed quant arrays. Set to `.ctx = null` when not applicable
    /// (scheme == .off). For `.sym_i8`, `k_triple_biases`/`v_triple_biases` stay null.
    /// Read-only; the cache owns these handles.
    k_triple_q: mlx.mlx_array = .{ .ctx = null },
    k_triple_scales: mlx.mlx_array = .{ .ctx = null },
    k_triple_biases: mlx.mlx_array = .{ .ctx = null },
    v_triple_q: mlx.mlx_array = .{ .ctx = null },
    v_triple_scales: mlx.mlx_array = .{ .ctx = null },
    v_triple_biases: mlx.mlx_array = .{ .ctx = null },
    /// True strictly iff the `.affine` 6-buffer triple fields above are populated.
    /// Kept false for `.sym_i8` so affine-only call sites never dereference null biases.
    has_quant_triple: bool = false,
    /// Storage scheme of the borrowed KV buffers (`.off`, `.affine`, `.sym_i8`).
    scheme: kv_quant.Scheme = .off,
    /// Dense activation dtype to reconstruct when lazily dequantizing `.sym_i8`
    /// (FP16 scales do not imply the dense activation dtype).
    dense_dtype: mlx.mlx_dtype = .bfloat16,
    /// Quant params copied off the cache config so call sites don't need
    /// a pointer to it.
    bits: u8 = 0,
    group_size: u32 = 0,
    /// Axis-2 capacity of the parent KV buffers (dense or quant triples, grown in lockstep); 0 = unknown.
    /// The slot kernel strides by it: a lazy view reports contiguous strides until evaluated.
    kv_cap: c_int = 0,

    /// Borrowed two-segment dense views (read-only shared prefix + private tail).
    /// When `has_split_prefix == true`, QSA kernels read `prefix_k/v` for `pos < prefix_len`
    /// and `tail_k/v` for `pos >= prefix_len`, while `k/v` carry a lazy concat fallback.
    prefix_k: mlx.mlx_array = .{ .ctx = null },
    prefix_v: mlx.mlx_array = .{ .ctx = null },
    tail_k: mlx.mlx_array = .{ .ctx = null },
    tail_v: mlx.mlx_array = .{ .ctx = null },
    has_split_prefix: bool = false,

    pub fn deinit(self: *DenseKVView) void {
        if (self.owned) {
            if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
            if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
            self.k = mlx.mlx_array_new();
            self.v = mlx.mlx_array_new();
            self.owned = false;
        }
        // Triple / sym8 fields are non-owning borrows — never free.
    }

    pub fn isSym8(self: DenseKVView) bool {
        return self.scheme == .sym_i8 and
            self.k_triple_q.ctx != null and
            self.k_triple_scales.ctx != null and
            self.v_triple_q.ctx != null and
            self.v_triple_scales.ctx != null;
    }

    pub fn isQuant(self: DenseKVView) bool {
        return self.has_quant_triple or self.isSym8();
    }

    pub fn kTriple(self: DenseKVView) kv_quant.BorrowedTriple {
        return .{ .q = self.k_triple_q, .scales = self.k_triple_scales, .biases = self.k_triple_biases };
    }
    pub fn vTriple(self: DenseKVView) kv_quant.BorrowedTriple {
        return .{ .q = self.v_triple_q, .scales = self.v_triple_scales, .biases = self.v_triple_biases };
    }
    pub fn kSym8(self: DenseKVView) kv_quant.BorrowedSym8 {
        return .{ .q = self.k_triple_q, .scales = self.k_triple_scales };
    }
    pub fn vSym8(self: DenseKVView) kv_quant.BorrowedSym8 {
        return .{ .q = self.v_triple_q, .scales = self.v_triple_scales };
    }

    /// Return dense `[B, H, T, D]` K/V, lazily dequantizing on demand when deferred (`k.ctx == null`).
    pub fn dense(self: *DenseKVView, s: mlx.mlx_stream) !struct { k: mlx.mlx_array, v: mlx.mlx_array } {
        if (self.k.ctx != null and self.v.ctx != null) {
            return .{ .k = self.k, .v = self.v };
        }
        if (self.isSym8()) {
            const dk = try kv_quant.dequantizeSymI8(s, self.k_triple_q, self.k_triple_scales, self.group_size, self.dense_dtype);
            errdefer _ = mlx.mlx_array_free(dk);
            const dv = try kv_quant.dequantizeSymI8(s, self.v_triple_q, self.v_triple_scales, self.group_size, self.dense_dtype);
            self.k = dk;
            self.v = dv;
            self.owned = true;
            return .{ .k = dk, .v = dv };
        }
        if (self.has_quant_triple) {
            const dk = try kv_quant.dequantizeAffine(s, self.k_triple_q, self.k_triple_scales, self.k_triple_biases, self.group_size, self.bits);
            errdefer _ = mlx.mlx_array_free(dk);
            const dv = try kv_quant.dequantizeAffine(s, self.v_triple_q, self.v_triple_scales, self.v_triple_biases, self.group_size, self.bits);
            self.k = dk;
            self.v = dv;
            self.owned = true;
            return .{ .k = dk, .v = dv };
        }
        return .{ .k = self.k, .v = self.v };
    }
};

/// What a sliding layer's K/V view looks like for THIS forward: the `max_kv`
/// to hand `KVCache.update`, the length the view will actually have, and
/// whether the fused hd-256 kernel is the thing doing the band masking.
///
/// ONE chokepoint for the policy — every arch path asks it rather than
/// re-deriving the predicate, which is how the standard and MoE paths drifted
/// apart in the first place.
pub const SlidingView = struct {
    /// `max_kv` for `KVCache.update`; 0 = hand back the whole cache.
    span: u32,
    /// The K/V length a sliding layer will see. EVERY mask builder must be
    /// handed this, not `total_kv`: they derive the query offset relatively
    /// (`offset_val = kv_len - q_len`), so a trimmed view with the trimmed
    /// length is correct and a trimmed view with the full length is not.
    kv_len: c_int,
    /// The fused hd-256 kernel masks the band in-kernel off ABSOLUTE positions
    /// (`q_off = kL - qL`, `(row_pos - col) >= SW`), so a trimmed view would
    /// shift its band. When true the trim is declined AND the explicit mask
    /// build is skipped — the same predicate decides both.
    band_in_kernel: bool,
};
