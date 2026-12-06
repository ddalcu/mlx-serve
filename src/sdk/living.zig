//! Living Weights SDK barrel: affine quant, neuron activation math, input fitter, and checkpoint pocket I/O.

pub const affine = @import("living/affine.zig");
pub const neuron = @import("living/neuron.zig");
pub const pocket_fit = @import("living/pocket_fit.zig");
pub const pocket_io = @import("living/pocket_io.zig");
pub const slide = @import("weights/slide.zig");

test {
    _ = affine;
    _ = neuron;
    _ = pocket_fit;
    _ = pocket_io;
    _ = slide;
}
