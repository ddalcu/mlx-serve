//! Main's admission policy behind the port: live readings, and the give-back order each site has always had. A claim
//! that fits starts; else, as its mode allows, the policy refuses first, then gives back media, takes over the
//! restored entry, runs a hot-cache pass, lets the caller give back its own, and unloads idle models, re-asking after
//! each step that gave something back.

const std = @import("std");
const port = @import("port.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const testing = std.testing;

pub const policy: port.Policy = .{
    .name = "main",
    .claim = claim,
    .alone = alone,
    .reading = reading,
    .reclaim = reclaim,
    .moved = moved,
};

/// A test's policy: every claim and every alone check is admitted, nothing is given back or reclaimed, readings are
/// main's. A harness with no admission says so by installing it.
pub const admit_all: port.Policy = .{
    .name = "admit-all",
    .claim = struct {
        fn f(_: port.Site, _: port.Mode, _: *const port.Ask, _: port.Grant) port.Verdict {
            return .admit;
        }
    }.f,
    .alone = struct {
        fn f(_: port.Site, _: *const port.Ask) bool {
            return true;
        }
    }.f,
    .reading = reading,
    .reclaim = struct {
        fn f(_: port.Site, _: port.Mode, _: *const port.Reclaim, _: port.Grant) void {}
    }.f,
    .moved = moved,
};

/// Main keeps no owner bookkeeping: its decisions read the bill and the machine, never the lifecycle.
fn moved(_: port.Owner, _: *const port.Record, _: port.Life, _: port.LifeEvent) void {}

fn claim(site: port.Site, mode: port.Mode, ask: *const port.Ask, g: port.Grant) port.Verdict {
    _ = site;
    // A claim the caller has no test for is one main never checked: it starts.
    const fits_fn = ask.fits orelse return .admit;
    const h = ask.hooks;
    if (fits_fn(ask.ctx)) return .admit;
    if (mode.refuse_first) if (ask.fits_alone) |fits_alone| if (!fits_alone(ask.ctx)) {
        port.record(.refused_first);
        return .refuse;
    };
    if (mode.own == .before_policy) if (h.own) |own| {
        port.record(.own);
        if (own(ask.ctx) and fits_fn(ask.ctx)) return .admit;
    };
    if (mode.takes.media) if (h.media) |media| {
        var i: u8 = 0;
        while (media(ask.ctx, i)) |gave| : (i += 1) {
            port.record(.media);
            if (gave and fits_fn(ask.ctx)) return .admit;
        }
    };
    var fit = false;
    if (mode.takes.hot_cache) {
        if (h.take_over) |take_over| if (take_over(ask.ctx)) {
            port.record(.take_over);
            if (fits_fn(ask.ctx)) return .admit;
        };
        if (h.evict) |evict| {
            port.record(.evict);
            fit = evict(ask.ctx, g, false);
        }
    }
    if (!fit and mode.own == .after_policy) if (h.own) |own| if (own(ask.ctx)) {
        port.record(.own);
        port.record(.evict_after_own);
        fit = if (h.evict) |evict| evict(ask.ctx, g, true) else fits_fn(ask.ctx);
    };
    if (fit) return .admit;
    if (mode.takes.idle_models) if (h.unload_idle) |unload| {
        while (!fit) {
            if (!unload(ask.ctx, g)) break;
            port.record(.unload_idle);
            fit = fits_fn(ask.ctx);
        }
    };
    if (fit) return .admit;
    // Main waits only behind live work; alone, the claim goes on to the decision after it.
    if (mode.no_fit == .wait) {
        if (!ask.company) return .admit;
        port.record(.waited);
        return .wait;
    }
    return .refuse;
}

fn alone(_: port.Site, ask: *const port.Ask) bool {
    const fits_fn = ask.fits orelse return true;
    return fits_fn(ask.ctx);
}

fn reading(_: port.Site, figure: port.Figure, config: ?*const ModelConfig, active: u64) u64 {
    const r = port.reader();
    return switch (figure) {
        .active => r.active(),
        .static => r.static_ceiling(),
        .context => r.context_ceiling(),
        .live => r.live_ceiling(config, active),
        .idle => r.idle_ceiling(config, active),
        .job => r.working_set() -| r.active(),
        .load => r.load_avail(),
        .proc => r.proc_avail(),
        .load_room => r.load_room(),
        .host => r.host_avail(),
    };
}

fn reclaim(site: port.Site, _: port.Mode, r: *const port.Reclaim, g: port.Grant) void {
    switch (site) {
        .pressure_reclamp, .budget_revise => if (r.revise) |revise| {
            port.record(.revise);
            revise(r.ctx, g, r.grow_only);
        },
        .squeezed_media_unload => if (r.unload_idle) |unload| {
            if (unload(r.ctx, g)) port.record(.unload_idle);
        },
        else => unreachable,
    }
}

// ── tests: policy_main_test.zig holds the no-change test over every site ──

test "a claim with no test of its own starts under main" {
    var unused: u8 = 0;
    try testing.expectEqual(port.Verdict.admit, claim(.media_job, port.spec(.media_job).mode, &.{ .ctx = &unused, .bytes = 1 << 40 }, port.test_grant));
}
