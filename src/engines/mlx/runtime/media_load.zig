//! Media-gen model load on the inference thread.

const mlx = @import("../../../mlx/ffi.zig");
const gen_mod = @import("../../../host/media_jobs/gen.zig");
const log = @import("../../../sdk/util/log.zig");
const served = @import("../../../host/media_jobs/plugin/served.zig");
const plugin_engine = @import("../../../host/media_jobs/plugin/engine.zig");

const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;
const Scheduler = @import("../scheduler.zig").Scheduler;
const mediaBill = @import("preflight.zig").mediaBill;
const genLoadResidentBytes = @import("preflight.zig").genLoadResidentBytes;
const availForLoad = @import("preflight.zig").availForLoad;
const memInsufficientForLoad = @import("preflight.zig").memInsufficientForLoad;
const preflight = @import("preflight.zig");
const reserve_live = @import("../admission/reserve_live.zig");
const scheduler_mod = @import("../scheduler.zig");

/// Media-gen load on the inference thread. Mirrors `doLoadDs4OnInferenceThread`:
/// build the modality engine (its mlx ops bind to this thread's GPU stream from
/// t0), install it on the entry, move the stub config/tok/chat_config over, and
/// mark ready. The MLX/ds4/llama fields stay null; request handlers route
/// through `media_plugin`.
pub fn doLoadGenOnInferenceThread(sch: *Scheduler, params: anytype, modality: gen_mod.Modality) !void {
    log.info("[gen] loading {s} engine: {s}\n", .{ @tagName(modality), params.model_dir });
    const entry = params.entry;

    // Media preflight, mirroring the MLX path's — a Metal OOM during engine
    // build or the first generation is uncatchable, so refuse up front. The
    // bill is per-BACKEND: a staged-residency model (minimax_h3 frees its text
    // encoder before the DiT loads) is billed its true peak, not the sum of
    // every safetensors in the dir, which refused loads that would have worked.
    //
    // A media load claims like any load (LJ08): its weights exact (the pack's files, at most its peak: a staged pack
    // never holds its whole sum), the rest of its peak as its own estimated transient. The model's account opens
    // here and the engine builds in it.
    const model_account = reserve_live.openModel(sch, entry);
    if (!scheduler_mod.skip_mem_preflight) {
        // The stub config's model_type is a MODALITY static ("AudioVideo" for
        // every video backend — the per-modality-vs-per-backend class), so the
        // per-BACKEND residency estimate must re-peek the dir's actual type,
        // the same authority the engine dispatch itself uses. Caught live:
        // the H3 boot billed the 64.5 GB sum while claiming "staged".
        const peeked = gen_mod.peekModelType(sch.io, sch.allocator, params.model_dir);
        defer if (peeked) |p| sch.allocator.free(p);
        const backend_type = peeked orelse params.config.model_type;
        const peak = gen_mod.estimatePeakResidentBytes(sch.io, params.model_dir, backend_type);
        const split = mediaBill(peak, gen_mod.sumSafetensorsAt(sch.io, params.model_dir), true);
        const claim: preflight.LoadClaim = .{ .exact = split.ram, .transient = split.gpu };
        const avail = availForLoad(sch.io, claim.figure());
        const gb = 1024.0 * 1024.0 * 1024.0;
        log.info("[preflight] media peak ~{d:.2} GB (staged residency), available {d:.2} GB\n", .{
            @as(f64, @floatFromInt(peak)) / gb,
            @as(f64, @floatFromInt(avail)) / gb,
        });
        if (memInsufficientForLoad(claim.figure(), avail)) {
            log.err("Insufficient memory for this media model: needs ~{d:.1} GB free ({d:.1} GB of weights plus {d:.1} GB its generation holds beside them) but only {d:.1} GB is available. Unload the chat model or close other apps and retry; pass --skip-mem-preflight to override.\n", .{
                @as(f64, @floatFromInt(claim.figure())) / gb,
                @as(f64, @floatFromInt(claim.exact)) / gb,
                @as(f64, @floatFromInt(claim.figure() - claim.exact)) / gb,
                @as(f64, @floatFromInt(avail)) / gb,
            });
            return error.InsufficientMemory;
        }
        try reserve_live.loadClaim(sch, claim.exact, claim.transient, null, model_account);
    }
    // The claim ends with the load, either way; what the engine keeps stays in the model's account.
    defer reserve_live.endJob(sch, .load);
    const load_scope = reserve_live.scope(sch, model_account);
    defer load_scope.leave();

    // Build the engine FIRST. On failure the engine's own errdefer cleans up
    // its partial state, the slot stays null, and the stub config (still owned
    // by the caller, not yet installed below) is freed by the caller's
    // error path — so we must not touch `entry.config` before this succeeds.
    // Every media backend is a plugin: a pack none of them wins (two claim it at one rank) is refused by name.
    const t = served.claimPath(sch.io, params.model_dir) orelse {
        log.err("[gen] no media plugin claims the {s} pack at {s}\n", .{ @tagName(modality), params.model_dir });
        return error.UnsupportedMediaPack;
    };
    entry.media_plugin = try plugin_engine.Engine.load(sch.io, sch.allocator, params.model_dir, t, mlx.mlx_default_gpu_stream_new());

    // Install stub CPU state (infallible from here, mirroring the ds4 path).
    entry.releaseRetainedCpuState();
    entry.config = params.config;
    entry.tokenizer = params.tok;
    entry.chat_config = params.chat_config;
    entry.weights = null;
    entry.transformer = null;
    entry.vision_encoder = null;
    entry.drafter = null;
    entry.dflash = null;
    entry.drafter_block_size = 0;
    entry.drafter_path = "";
    entry.prefix_cache = null;

    // The SAME per-backend estimator the eviction gate reserved against — see
    // `genLoadResidentBytes`. Peeked here rather than reused from the preflight
    // block above because `--skip-mem-preflight` skips that block entirely, and
    // the residency budget is not a preflight.
    const bytes_resident: u64 = blk: {
        const peeked = gen_mod.peekModelType(sch.io, sch.allocator, params.model_dir);
        defer if (peeked) |p| sch.allocator.free(p);
        const media_peak: u64 = if (peeked) |p|
            gen_mod.estimatePeakResidentBytes(sch.io, params.model_dir, p)
        else
            0;
        const on_disk: u64 = on_disk_blk: {
            if (entry.bytes_on_disk) |b| {
                if (b > 0) break :on_disk_blk b;
            }
            break :on_disk_blk gen_mod.estimateResidentBytes(sch.io, params.model_dir);
        };
        break :blk genLoadResidentBytes(media_peak, on_disk);
    };

    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.markReadyLocked(entry, bytes_resident);
    sch.registry.mutex.unlock(sch.io);

    sch.current_model = entry;
    sch.xfm = null;
    sch.weights = null;
    sch.vision_encoder = null;
    sch.drafter = null;
    sch.dflash = null;
    publishHotCacheResidency(sch);
    if (scheduler_mod.hot_cache_budget_invalidate) |f| f();
}
