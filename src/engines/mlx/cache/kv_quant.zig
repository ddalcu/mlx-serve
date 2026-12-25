//! The KV-cache quantization scheme lives in the SDK (`sdk/blocks/attention/kv_quant.zig`); the engine reaches it here.

const kv_quant = @import("../../../sdk/blocks/attention/kv_quant.zig");
pub const Scheme = kv_quant.Scheme;
pub const KVQuantConfig = kv_quant.KVQuantConfig;
pub const sym_i8_group_size = kv_quant.sym_i8_group_size;
pub const packedWords = kv_quant.packedWords;
pub const unpackedDim = kv_quant.unpackedDim;
pub const QuantizedKV = kv_quant.QuantizedKV;
pub const QuantizedSymI8 = kv_quant.QuantizedSymI8;
pub const QuantizedSymI8Pair = kv_quant.QuantizedSymI8Pair;
pub const BorrowedTriple = kv_quant.BorrowedTriple;
pub const BorrowedSym8 = kv_quant.BorrowedSym8;
pub const quantizeAffine = kv_quant.quantizeAffine;
pub const dequantizeAffine = kv_quant.dequantizeAffine;
pub const quantizeSymI8 = kv_quant.quantizeSymI8;
pub const dequantizeSymI8 = kv_quant.dequantizeSymI8;
pub const quantizeSymI8Pair = kv_quant.quantizeSymI8Pair;
pub const appendSymI8InPlace = kv_quant.appendSymI8InPlace;
pub const quantAttention = kv_quant.quantAttention;
