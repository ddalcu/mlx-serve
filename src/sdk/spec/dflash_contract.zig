//! The DFlash config contract: a drafter declares `block_size`, `mask_token_id` and `target_layer_ids`, at the root
//! or nested under `dflash_config`. Discovery and the engine's loader read it the same way.

const std = @import("std");

pub const Contract = struct {
    nested: ?std.json.ObjectMap,
    root: std.json.ObjectMap,

    pub fn get(self: Contract, key: []const u8) ?std.json.Value {
        if (self.nested) |n| {
            if (n.get(key)) |v| return v;
        }
        return self.root.get(key);
    }
};

pub fn object(root: std.json.ObjectMap) ?Contract {
    const nested: ?std.json.ObjectMap = blk: {
        if (root.get("dflash_config")) |dc| {
            if (dc == .object) break :blk dc.object;
        }
        break :blk null;
    };
    const c = Contract{ .nested = nested, .root = root };
    if (c.get("block_size") == null) return null;
    if (c.get("mask_token_id") == null) return null;
    if (c.get("target_layer_ids") == null) return null;
    return c;
}

pub fn isDflashConfigJson(root: std.json.ObjectMap) bool {
    return object(root) != null;
}

/// A DSpine2 assistant also declares the DFlash triple (nested), but its
/// graph is not DFlash. Detected here so loaders skip it with a warning
/// instead of misrouting it into the DFlash loader.
pub fn isDspine2ConfigJson(root: std.json.ObjectMap) bool {
    if (root.get("dspine2_config")) |v| {
        if (v == .object) return true;
    }
    const archs = root.get("architectures") orelse return false;
    if (archs != .array) return false;
    for (archs.array.items) |a| {
        if (a == .string and std.mem.eql(u8, a.string, "Qwen4DSpine2DraftModel")) return true;
    }
    return false;
}

test "dspine2 contract: DSpine2 is told apart from DFlash, DSpark and chat configs" {
    // { config, is DSpine2, is DFlash }: DSpine2 also declares the DFlash triple, nested.
    const cases = .{
        .{ "{\"architectures\":[\"Qwen4DSpine2DraftModel\"],\"dspine2_config\":{\"block_size\":8},\"dflash_config\":{\"block_size\":8,\"mask_token_id\":248077,\"target_layer_ids\":[19,23]}}", true, true },
        .{ "{\"architectures\":[\"Qwen4DSpine2DraftModel\"]}", true, false },
        .{ "{\"architectures\":[\"DFlashDraftModel\"],\"dflash_config\":{\"block_size\":16,\"mask_token_id\":201818,\"target_layer_ids\":[1,13]}}", false, true },
        .{ "{\"block_size\":8,\"dflash_config\":{\"mask_token_id\":125017,\"target_layer_ids\":[2,9,17,21,27],\"num_target_layers\":30}}", false, true },
        .{ "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\"}", false, false },
    };
    inline for (cases) |c| {
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, c[0], .{});
        defer parsed.deinit();
        try std.testing.expectEqual(c[1], isDspine2ConfigJson(parsed.value.object));
        try std.testing.expectEqual(c[2], isDflashConfigJson(parsed.value.object));
    }
}
