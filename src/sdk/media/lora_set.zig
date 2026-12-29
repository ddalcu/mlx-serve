//! An image backend's attached LoRA stack, reconciled with each request's `set_loras`: an empty list detaches, the
//! same paths and scales in the same order reuse what is attached, anything else reloads every adapter. Adapters
//! are summed at forward time (`lora.Slot`), never merged into the base weight.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const lora = @import("../weights/lora.zig");
const log = @import("../util/log.zig");

const Verdict = abi.Verdict;

comptime {
    std.debug.assert(@import("image_request.zig").max_loras == lora.MAX_LORAS);
}

/// One job's `lora_start_steps` over the attached stack. An adapter before its start is detached, not at scale 0, so
/// the fused paths an adapter closes stay open.
pub const Schedule = struct {
    stack: *const lora.Stack,
    starts: []const u32,
    on: ?u8 = null,

    /// Attaches the adapters that run at step `i` of the whole schedule through the backend's own `attach`. True when
    /// the set changed: what the DiT computed under the last one is stale.
    pub fn enter(self: *Schedule, i: usize, dit: anytype, comptime attach: anytype) bool {
        var now = self.stack.*;
        now.count = 0;
        for (self.starts, 0..) |start, k| if (i >= start) {
            now.files[now.count] = self.stack.files[k];
            now.scales[now.count] = self.stack.scales[k];
            now.count += 1;
        };
        // Starts only ever pass, so the count names the set.
        if (self.on == now.count) return false;
        self.on = now.count;
        _ = attach(dit, &now);
        log.info("[image] lora: step {d} runs {d} of {d} adapter(s)\n", .{ i, now.count, self.stack.count });
        return true;
    }
};

pub const LoraSet = struct {
    /// Owns the adapter arrays the backend's slots point at: it lives until the next detach.
    stack: ?lora.Stack = null,
    matched: u32 = 0,

    /// `dit` declares `attachLora(*const lora.Stack) u32` (the attachment count) and `detachLora()`.
    pub fn set(self: *LoraSet, a: std.mem.Allocator, loras: []const abi.Lora, arch: lora.Arch, dit: anytype) Verdict {
        if (loras.len == 0) {
            self.clear(dit);
            return .ok;
        }
        if (loras.len > lora.MAX_LORAS) return Verdict.refuse(.unsupported, "too many LoRA adapters requested");
        var paths: [lora.MAX_LORAS][]const u8 = undefined;
        var scales: [lora.MAX_LORAS]f32 = undefined;
        for (loras, 0..) |l, i| {
            paths[i] = l.path.slice();
            scales[i] = l.scale;
        }
        if (self.stack) |*st| if (st.matches(paths[0..loras.len], scales[0..loras.len])) return .ok;
        self.clear(dit);
        var stack: lora.Stack = .{ .allocator = a };
        for (paths[0..loras.len], scales[0..loras.len]) |p, sc| {
            const dup = a.dupe(u8, p) catch {
                stack.deinit();
                return Verdict.refuse(.failed, "out of memory");
            };
            const file = lora.loadFile(a, p, arch) catch |e| {
                a.free(dup);
                stack.deinit();
                return switch (e) {
                    error.BadLoraPath => Verdict.refuse(.unsupported, "'lora_path'/'lora_paths' must be absolute path(s) to .safetensors file(s)"),
                    else => if (lora.lokrRefusal(e)) |why| Verdict.named(.unsupported, why) else Verdict.refuse(.unsupported, "failed to load a LoRA file"),
                };
            };
            stack.files[stack.count] = file;
            stack.paths[stack.count] = dup;
            stack.scales[stack.count] = sc;
            stack.count += 1;
        }
        const matched = dit.attachLora(&stack);
        if (matched == 0) {
            stack.deinit();
            return Verdict.refuse(.unsupported, "LoRA(s) have no modules matching this model's DiT — wrong LoRA for this architecture?");
        }
        if (matched != stack.entryCount())
            log.warn("[image] lora: matched {d} module-attachment(s) across {d} adapter(s); {d} of {d} adapter module(s) target modules this model does not have\n", .{ matched, stack.count, stack.entryCount() - matched, stack.entryCount() })
        else
            log.info("[image] lora: matched {d} module-attachment(s) across {d} adapter(s)\n", .{ matched, stack.count });
        self.stack = stack;
        self.matched = matched;
        return .ok;
    }

    /// The job's schedule, null when every adapter runs from the first step. The caller `reattach`es after the job.
    pub fn schedule(self: *const LoraSet, starts: []const u32) ?Schedule {
        const st = if (self.stack) |*s| s else return null;
        return if (starts.len == st.count) .{ .stack = st, .starts = starts } else null;
    }

    /// The whole stack again, as `set` left it: the next request with the same adapters reuses it.
    pub fn reattach(self: *const LoraSet, dit: anytype) void {
        if (self.stack) |*st| _ = dit.attachLora(st);
    }

    pub fn clear(self: *LoraSet, dit: anytype) void {
        dit.detachLora();
        if (self.stack) |*st| st.deinit();
        self.stack = null;
        self.matched = 0;
    }
};

// ── tests ──

const testing = std.testing;

test "lora schedule: a step attaches only the adapters past their start, and reports each change once" {
    const Dit = struct {
        attached: std.ArrayList(f32) = .empty,
        calls: u32 = 0,
        fn attach(d: *@This(), st: *const lora.Stack) u32 {
            d.calls += 1;
            d.attached.clearRetainingCapacity();
            d.attached.appendSlice(testing.allocator, st.scales[0..st.count]) catch unreachable;
            return st.count;
        }
    };
    var st: lora.Stack = .{ .allocator = testing.allocator };
    st.count = 3;
    st.scales[0..3].* = .{ 0.1, 0.2, 0.3 };
    var dit: Dit = .{};
    defer dit.attached.deinit(testing.allocator);

    var sched: Schedule = .{ .stack = &st, .starts = &.{ 2, 0, 3 } };
    const want = [_][]const f32{ &.{0.2}, &.{0.2}, &.{ 0.1, 0.2 }, &.{ 0.1, 0.2, 0.3 }, &.{ 0.1, 0.2, 0.3 } };
    for (want, [_]bool{ true, false, true, true, false }, 0..) |scales, changed, i| {
        try testing.expectEqual(changed, sched.enter(i, &dit, Dit.attach));
        try testing.expectEqualSlices(f32, scales, dit.attached.items);
    }
    try testing.expectEqual(@as(u32, 3), dit.calls);

    // A variation enters the schedule part way: a start already passed is on at once.
    var part: Schedule = .{ .stack = &st, .starts = &.{ 2, 0, 3 } };
    try testing.expect(part.enter(2, &dit, Dit.attach));
    try testing.expectEqualSlices(f32, &.{ 0.1, 0.2 }, dit.attached.items);
}
