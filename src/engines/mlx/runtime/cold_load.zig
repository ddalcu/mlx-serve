//! Cold-load launch flags, drafter directory resolution and the vision opt-out.

const std = @import("std");
const testing = std.testing;

const scheduler_mod = @import("../scheduler.zig");

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var p = path;
    while (p.len > 1 and p[p.len - 1] == '/') p = p[0 .. p.len - 1];
    return p;
}

fn sameModelDir(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    if (std.mem.eql(u8, trimTrailingSlashes(a), trimTrailingSlashes(b))) return true;
    var ab: [std.fs.max_path_bytes]u8 = undefined;
    var bb: [std.fs.max_path_bytes]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const ra = cwd.realPathFile(io, a, &ab) catch return false;
    const rb = cwd.realPathFile(io, b, &bb) catch return false;
    return std.mem.eql(u8, ab[0..ra], bb[0..rb]);
}

/// Which drafter directory a COLD load should use.
///
/// `--no-drafter` is a policy — it silences every model, including one whose
/// own dir ships a sidecar `dflash.resolveInDirDrafter` would otherwise find.
/// `--drafter <path>`, by contrast, names a sidecar for the checkpoint it was
/// passed beside (`--model`, or `--dist-model` in headless `--model-dir` mode):
/// handing it to whatever model is swapped in next would load a mismatched
/// assistant, so it applies only when the entry being loaded IS that launch
/// model (including reloads after eviction and headless cold loads of
/// `--dist-model`). Every other model is served by the in-dir probe.
pub fn coldLoadDrafterDir(
    no_drafter: bool,
    primary_model_dir: []const u8,
    drafter_dir: []const u8,
    entry_path: []const u8,
) []const u8 {
    if (no_drafter) return "";
    if (drafter_dir.len == 0) return "";
    if (!sameModelDir(primary_model_dir, entry_path)) return "";
    return drafter_dir;
}

/// The drafter a load uses: "" = none, null = the in-dir probe decides.
/// `--no-drafter`/`--drafter` win over the per-model `drafter` setting.
pub fn drafterFor(no_drafter: bool, explicit: []const u8, setting: ?[]const u8) ?[]const u8 {
    if (no_drafter) return "";
    if (explicit.len > 0) return explicit;
    const s = setting orelse return null;
    if (std.mem.eql(u8, s, "off")) return "";
    if (std.mem.eql(u8, s, "auto")) return null;
    return s;
}

/// What the engine's sidecar loader does with a found drafter on this load. A served model whose plugin
/// lacks the trunk hooks can't take a sidecar; when that plugin drafts on its own (native stages), the
/// drafter is not lost, so the log must not say it is.
pub const SidecarUse = enum { load, plugin_drafts, declined };

pub fn sidecarUse(served: bool, plugin_takes_sidecar: bool, native_stages: u32) SidecarUse {
    if (!served or plugin_takes_sidecar) return .load;
    return if (native_stages > 0) .plugin_drafts else .declined;
}

/// Should a cold load bring up the checkpoint's vision tower?
pub fn coldLoadVision(has_vision: bool) bool {
    return has_vision and !scheduler_mod.globals().no_vision;
}

// ── tests ──

test "coldLoadDrafterDir: --no-drafter wins, an explicit --drafter belongs to its OWN model" {
    // `--drafter <path>` names a sidecar for the checkpoint it was passed
    // with; handing it to whatever model gets swapped in next would load a
    // mismatched assistant. Other models are served by the in-dir probe.
    // Reloading the launch model AFTER an eviction must still get it back.
    try testing.expectEqualStrings("/d", coldLoadDrafterDir(false, "/m", "/d", "/m"));
    try testing.expectEqualStrings("/d", coldLoadDrafterDir(false, "/m/", "/d", "/m"));
    try testing.expectEqualStrings("/d", coldLoadDrafterDir(false, "/m", "/d", "/m/"));
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "/m", "/d", "/other"));
    // Headless without `--model` or `--dist-model`: no primary target, so `--drafter` does not leak.
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "", "/d", "/m"));
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "", "/d", ""));
    // --no-drafter is a policy, not a path: it silences every model, including
    // one whose own dir ships a sidecar the in-dir probe would find.
    try testing.expectEqualStrings("", coldLoadDrafterDir(true, "/m", "/d", "/m"));
    try testing.expectEqualStrings("", coldLoadDrafterDir(true, "/m", "/d", "/other"));
    // No --drafter at launch: nothing to carry, the in-dir probe decides.
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "/m", "", "/m"));
}

test "drafterFor: launch flags win, then the per-model setting, then the in-dir probe" {
    try testing.expectEqualStrings("", drafterFor(true, "/d", "/s").?);
    try testing.expectEqualStrings("/d", drafterFor(false, "/d", "off").?);
    try testing.expectEqualStrings("", drafterFor(false, "", "off").?);
    try testing.expectEqualStrings("/s", drafterFor(false, "", "/s").?);
    try testing.expectEqual(@as(?[]const u8, null), drafterFor(false, "", "auto"));
    try testing.expectEqual(@as(?[]const u8, null), drafterFor(false, "", null));
}

test "sidecarUse: a served model that drafts natively is not reported as losing its drafter" {
    try testing.expectEqual(SidecarUse.load, sidecarUse(false, false, 0));
    try testing.expectEqual(SidecarUse.load, sidecarUse(true, true, 0));
    try testing.expectEqual(SidecarUse.plugin_drafts, sidecarUse(true, false, 8));
    try testing.expectEqual(SidecarUse.declined, sidecarUse(true, false, 0));
}

test "coldLoadVision honors the process-wide vision opt-out" {
    scheduler_mod.globals().no_vision = false;
    try std.testing.expect(coldLoadVision(true));
    try std.testing.expect(!coldLoadVision(false));
    scheduler_mod.globals().no_vision = true;
    defer scheduler_mod.globals().no_vision = false;
    try std.testing.expect(!coldLoadVision(true));
}
