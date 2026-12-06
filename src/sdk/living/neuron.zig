//! Pocket neuron activation math for SwiGLU and ReLU² shared experts.
//!
//! For SwiGLU (`silu(g · x) * (w · x)`), writing `g = sharp * u` and `w = u / sharp`
//! (with `sharp = 16`, an exact power of two) makes the neuron behave like `relu(u · x)^2`
//! for `u · x > 0` while keeping `|act| < 1e-4` for `u · x <= -0.5`.
//!
//! Ported from TensorFold (Apache-2.0): zig/src/living/neuron.zig

const std = @import("std");

pub const Activation = enum { relu2, swiglu };

pub const Spec = struct {
    act: Activation = .swiglu,
    gated: bool = true,
    margin: f32 = 0.5,
    sharp: f32 = 16.0,

    pub fn relu2Default() Spec {
        return .{ .act = .relu2, .gated = false, .margin = 0.25, .sharp = 1.0 };
    }

    pub fn swigluDefault(gated: bool) Spec {
        return .{ .act = .swiglu, .gated = gated, .margin = 0.5, .sharp = 16.0 };
    }
};

pub fn sigmoid(y: f32) f32 {
    return 1.0 / (1.0 + @exp(-y));
}

pub fn silu(y: f32) f32 {
    return y * sigmoid(y);
}

/// Neuron activation at `z = u · x` (and `zg = g · x` for SwiGLU).
pub fn act(spec: Spec, z: f32, zg: f32) f32 {
    return switch (spec.act) {
        .relu2 => if (z > 0) z * z else 0,
        .swiglu => silu(zg) * (z / spec.sharp),
    };
}

/// SwiGLU gate row from fitted input `u`: `sharp * u`.
pub fn gateRow(spec: Spec, u: []const f32, out: []f32) void {
    for (out, u) |*o, x| o.* = spec.sharp * x;
}

/// SwiGLU up row from fitted input `u`: `u / sharp`.
pub fn upRow(spec: Spec, u: []const f32, out: []f32) void {
    for (out, u) |*o, x| o.* = x / spec.sharp;
}

/// Recover fitted `u` from a stored SwiGLU up row `w`: `sharp * w`.
pub fn fromUp(spec: Spec, w: []const f32, out: []f32) void {
    for (out, w) |*o, x| o.* = spec.sharp * x;
}

test "SwiGLU neuron sharp*u / (u/sharp) matches relu^2 when active and stays <1e-4 past margin" {
    const n = Spec.swigluDefault(true);
    const r = Spec.relu2Default();
    for ([_]f32{ 1.0, 1.5, 3.0 }) |z| {
        try std.testing.expectApproxEqRel(act(r, z, 0), act(n, z, n.sharp * z), 1e-6);
    }
    var worst: f32 = 0;
    var z: f32 = -n.margin;
    while (z > -20.0) : (z -= 0.01) worst = @max(worst, @abs(act(n, z, n.sharp * z)));
    try std.testing.expect(worst < 1e-4);

    const u = [_]f32{ 0.123, -7.5e-3, 3.25 };
    var w: [3]f32 = undefined;
    var back: [3]f32 = undefined;
    upRow(n, &u, &w);
    fromUp(n, &w, &back);
    try std.testing.expectEqualSlices(f32, &u, &back);
}
