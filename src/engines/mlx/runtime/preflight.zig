//! Load preflight: resident and on-disk bills, the eviction gate estimate, available memory.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const system = @import("../../../sdk/util/system.zig");
const ple_gpu = @import("../../../plugins/qwen4_exp/ple_gpu.zig");
const mtp_mod = @import("../../../sdk/spec/mtp/mtp.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const plugin_driver = @import("../plugin/driver.zig");
const abi = @import("../../../abi/plugin.zig");
const log = @import("../../../sdk/util/log.zig");
const modelopt_pack = @import("../../../sdk/quant/nvfp4/modelopt_pack.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const model_discovery = @import("../../../host/registry/discovery.zig");
const mlx_gguf = @import("../../../sdk/quant/gguf/claim.zig");
const status = @import("../../../host/status.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const streamed = @import("../../../sdk/weights/streamed.zig");
const weights_load = @import("../../../sdk/weights/load.zig");
const cold_load = @import("cold_load.zig");
const http_server = @import("../../../host/http/server.zig");
const cache_budget = @import("../cache/budget.zig");
const defaultKvBits = @import("../admission/bills.zig").defaultKvBits;
const wholeFileBytes = @import("../../../sdk/weights/dist_cut.zig").wholeFileBytes;
const testing = std.testing;

/// A load whose own bill exceeds the memory cap is refused whatever else is resident.
pub fn loadExceedsMemCap(estimated: u64, max_resident_mem: u64) bool {
    return max_resident_mem != 0 and estimated > max_resident_mem;
}

const TEXT_GATE_MARGIN_CAP_BYTES: u64 = 12 * 1024 * 1024 * 1024;

/// The post-load residency bill the eviction gate reserves, in bytes.
///
/// A media entry is billed by its BACKEND: a staged-residency model
/// (`minimax_h3` runs its text encoder and FREES it before the DiT loads) never
/// holds the sum of every safetensors in its directory. The gate runs BEFORE
/// the media preflight that already knows this, so a disagreement here is a
/// refusal the preflight never gets to overturn — H3's 37.55 GiB sum against a
/// 48 GB Mac's 30.0 GiB auto cap made the model permanently unloadable while
/// its real 22.83 GiB peak fit with 7 GB to spare (#126).
///
/// `media_peak == 0` means "not a media model, or a directory we could not
/// read" and keeps the original ladder byte-for-byte: a text bill is weights
/// only, so it takes 10% headroom for KV / vision / drafter overhead, up to
/// `TEXT_GATE_MARGIN_CAP_BYTES`: that overhead does not grow with the weights.
///
/// A media peak takes NONE. Those are text-model concepts — a media engine has
/// no KV cache and no drafter — and `gen.estimatePeakResidentBytes` already
/// carries an explicit transient term for the stage that generates. Stacking a
/// second blanket margin on it billed H3's 8-bit pack ~27% over its measured
/// peak, which is the difference between loading and not on a 48 GB Mac. It
/// also makes the gate agree with `genLoadResidentBytes`, which has always
/// committed the bare peak.
pub fn gateEstimateBytes(media_peak: u64, bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    if (media_peak > 0) return media_peak;
    const base: u64 = if (bytes_on_disk) |b|
        b
    else
        @as(u64, num_hidden_layers) * @as(u64, hidden_size) * 4 * 4;
    return base + @min(base / 10, TEXT_GATE_MARGIN_CAP_BYTES);
}

/// Where a media peak lives. Unified memory holds it in one pool. Where file-loaded weights page
/// to host RAM (`mlx.weightsPage`) the engine's working buffers are on the GPU,
/// so there the weights (capped by the peak: a staged pack never holds its whole sum) are
/// RAM's and only the rest of the peak is the GPU's.
pub fn mediaBill(peak: u64, weights_on_disk: u64, weights_page: bool) struct { ram: u64, gpu: u64 } {
    if (!weights_page or weights_on_disk == 0) return .{ .ram = peak, .gpu = 0 };
    const ram = @min(peak, weights_on_disk);
    return .{ .ram = ram, .gpu = peak - ram };
}

/// What a media load COMMITS to the residency budget once ready. Same estimator
/// the gate reserved against, so reserve and commit can only differ by the
/// gate's headroom: committing the dir sum instead parked H3 in the budget at
/// 14.7 GB more than it can ever hold, evicting live LLMs for bytes nobody was
/// using (#126, secondary 1).
pub fn genLoadResidentBytes(media_peak: u64, bytes_on_disk: u64) u64 {
    if (media_peak > 0) return media_peak;
    return bytes_on_disk;
}

/// Bytes MLX holds right now across every resident model (an allocator counter, safe off the inference thread).
pub fn mlxActiveBytes() u64 {
    return system.memoryNow().active;
}

/// The n-gram table is resident, wired, only on the GPU-gather arm (`--ple-gpu`, or the auto
/// default when RAM covers weights + table + headroom + a 256k-token context), and sits outside
/// the `.safetensors` sum; the host gather only faults in the rows it reads. The auto arm is
/// predicted by the same RAM test `ple_gpu.load` applies.
pub fn pleTableBill(io: std.Io, config: *const model_mod.ModelConfig, model_bytes: u64) u64 {
    const mode = ple_gpu.pleGpu().mode;
    if (mode == .off) return 0;
    const bytes: u64 = if (config.embedded_ple_payload_bytes) |embedded| embedded else blk: {
        const p = config.ngram_table_path orelse return 0;
        const st = std.Io.Dir.cwd().statFile(io, p, .{}) catch return 0;
        break :blk @intCast(st.size);
    };
    const kv_bits = defaultKvBits(config);
    if (mode == .auto and !ple_gpu.autoWouldEnable(model_bytes, bytes, ple_gpu.autoCtxRoom(config, kv_bits))) return 0;
    return bytes;
}

/// Whole-pack `*.safetensors` bytes in `model_dir` — the MLX weight footprint used
/// by the load pre-flight. Returns 0 if the dir can't be read (treated as
/// "unknown" by the caller, which then skips the check). Symlinked weights
/// count (statFile follows links) — an HF hub-cache snapshot is ALL symlinks.
pub fn modelDiskBytes(io: std.Io, model_dir: []const u8) u64 {
    if (mlx_gguf.weightBytes(io, model_dir)) |bytes| return bytes;
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    // A pack's index names the shards the loader reads; a stray shard beside
    // them (issue #274) is dead weight and must not be billed.
    var referenced: ?std.StringHashMapUnmanaged(void) = model_discovery.indexShardSet(io, dir);
    defer if (referenced) |*r| model_discovery.freeShardSet(r);
    var it = dir.iterate();
    var total: u64 = 0;
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) continue;
        total +|= wholeFileBytes(io, dir, entry.name);
    }
    if (referenced) |r| {
        var kit = r.keyIterator();
        while (kit.next()) |name| {
            if (std.mem.indexOfScalar(u8, name.*, '/') == null or std.mem.indexOf(u8, name.*, "..") != null) continue;
            total +|= wholeFileBytes(io, dir, name.*);
        }
    }
    return total;
}

fn streamRefused() error{StreamExpertsUnsupported} {
    log.err("[preflight] stream_experts: this model's load does not stream its experts; turn the setting off\n", .{});
    return error.StreamExpertsUnsupported;
}

/// A ModelOpt pack also bills the banks' decoded scales, which are smaller on disk.
pub fn residentModelDiskBytes(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, config: *const model_mod.ModelConfig) !u64 {
    const dist = @import("../cluster/distributed.zig");
    return residentModelDiskBytesCore(allocator, io, model_dir, config, dist.pipelineHostSpan(model_dir, config), null);
}

const GroupShare = struct {
    group: @import("../cluster/distributed.zig").Group,
    avail: []const u64,

    fn bytes(gs: ?GroupShare, dir: []const u8, config: *const model_mod.ModelConfig, whole: ?u64) !?u64 {
        const dist = @import("../cluster/distributed.zig");
        if (gs) |g| return dist.shareForRanks(g.group, config, whole, g.avail);
        return dist.hostShare(dir, config, whole);
    }
};

fn residentModelDiskBytesCore(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    config: *const model_mod.ModelConfig,
    pipeline_span: ?@import("../cluster/distributed.zig").LayerSpan,
    group_share: ?GroupShare,
) !u64 {
    const dist = @import("../cluster/distributed.zig");
    if (config.dist_span == null) {
        if (config.plugin) |b| if (b.table.weights.resident_bytes != null and dist.pluginHasDist(config)) {
            if (pipeline_span) |span| {
                const raw_shards = try baseShardBytes(allocator, io, model_dir, config);
                var settings: [256]u8 = undefined;
                if (try @import("../plugin/config.zig").spannedResidentBytes(
                    io,
                    allocator,
                    model_dir,
                    b,
                    span,
                    plugin_driver.loadSettings(&settings, config),
                    raw_shards,
                )) |rank0_bytes| {
                    const bank_extra: u64 = if (config.modelopt and span.total > 0)
                        @intCast(@as(u128, modelopt_pack.bankExpansionBytes(model_dir)) * span.len() / span.total)
                    else
                        0;
                    return rank0_bytes +| bank_extra;
                }
            }
        };
    }
    // Let an exact rank bill read the headers once, before wholeFileBytes would read them for the fallback.
    if (config.stream_experts_override == null and dist.pluginHasDist(config)) {
        if (try GroupShare.bytes(group_share, model_dir, config, null)) |bytes| return bytes;
    }
    const shards = try shardResidentBytes(allocator, io, model_dir, config);
    var whole = if (config.modelopt) shards +| modelopt_pack.bankExpansionBytes(model_dir) else shards;
    // The repack doubles a packed pack's per-256 scales and offsets: 4 more bytes per 128 bytes of codes.
    if (config.packedQ4()) whole +|= shards / 32;
    return (try GroupShare.bytes(group_share, model_dir, config, whole)).?;
}

fn baseShardBytes(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, config: *const model_mod.ModelConfig) !u64 {
    var shards = modelDiskBytes(io, model_dir);
    // Plugins declaring `resident_bytes` own vision accounting so they never double-subtract.
    const plugin_bills = if (config.plugin) |b| b.table.weights.resident_bytes != null else false;
    if (!plugin_bills and !cold_load.coldLoadVision(config.has_vision)) {
        shards -|= weights_load.visionWeightBytes(io, allocator, model_dir);
    }
    if (config.stream_experts_override) |st| {
        const b = config.plugin orelse return streamRefused();
        if (!b.parsed.caps.experts_stream) return streamRefused();
        // The routed experts stay on disk; their slot rows are resident.
        const s = try streamed.Streamed.packBytes(allocator, model_dir, st, b.parsed.caps.experts_stream_prefetch);
        shards = shards -| s.experts +| s.slots;
    }
    return shards;
}

fn shardResidentBytes(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, config: *const model_mod.ModelConfig) !u64 {
    const shards = try baseShardBytes(allocator, io, model_dir, config);
    const b = config.plugin orelse return shards;
    const f = b.table.weights.resident_bytes orelse return shards;
    var settings: [256]u8 = undefined;
    var out = shards;
    const v = f(&b.parsed, .of(model_dir), .of(plugin_driver.loadSettings(&settings, config)), shards, &out);
    if (!v.isOk()) {
        log.err("[preflight] {s}: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.ResidentBytesRefused;
    }
    return out;
}

/// Startup models bypass scheduler admission, so both load paths apply the same resident cap.
pub fn accelOverCap(io: std.Io, config: *const model_mod.ModelConfig, billed: u64, cap: u64) bool {
    if (cap == 0) return false;
    const gate = gateEstimateBytes(0, billed, config.num_hidden_layers, config.hidden_size);
    return loadExceedsMemCap(gate +| pleTableBill(io, config, billed), cap);
}

/// The weight bill of a load that declines its plugin's accelerators, which `billed` holds and which do not fit: its
/// `resident_bytes` under `"accel":false` (`config.accel_declined`), logged by name. Null, nothing declined, where
/// the plugin bills no less without them: the caller keeps `billed`.
pub fn declineAccel(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, config: *model_mod.ModelConfig, billed: u64) !?u64 {
    const b = config.plugin orelse return null;
    if (config.accel_declined or b.table.weights.resident_bytes == null) return null;
    config.accel_declined = true;
    const lean = residentModelDiskBytes(allocator, io, model_dir, config) catch |e| {
        config.accel_declined = false;
        return e;
    };
    if (lean >= billed) {
        config.accel_declined = false;
        return null;
    }
    const gb = 1024.0 * 1024.0 * 1024.0;
    log.warn("[preflight] {s}: its accelerators (~{d:.1} GB beside {d:.1} GB of weights) do not fit; declined, the load serves without them\n", .{
        b.table.name.slice(),
        @as(f64, @floatFromInt(billed - lean)) / gb,
        @as(f64, @floatFromInt(lean)) / gb,
    });
    return lean;
}

/// What a cold load's eviction gate bills: an MLX text pack its validated weights, anything else its size on disk.
pub fn residentGateBytes(validated: ?u64, discovered: ?u64, mlx_text: bool) ?u64 {
    if (!mlx_text) return discovered;
    if (validated) |bytes| if (bytes > 0) return bytes;
    return discovered orelse 0;
}

/// An engine beside MLX is billed its pack on disk, less the n-gram table, which it reads from there.
pub fn enginePackBytes(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) u64 {
    return modelDiskBytes(io, model_dir) -| weights_load.embeddedTableBytes(io, allocator, model_dir);
}

pub fn committedTextBytes(model_bytes: u64, config: *const model_mod.ModelConfig) u64 {
    if (model_bytes > 0) return model_bytes;
    return @as(u64, config.num_hidden_layers) * @as(u64, config.hidden_size) * 4 * 4;
}

/// Which "available memory" figure the preflight should trust. On iOS the
/// host-wide number is meaningless — the OS keeps RAM full (file cache,
/// jetsam-evictable background apps) and will evict on our behalf, so the
/// per-PROCESS jetsam headroom (`os_proc_available_memory`, nonzero only on
/// iOS) is the figure that decides whether the load survives. Live bug: an
/// 8 GB iPhone reported ~4 GB host-free and the preflight refused a 3.6 GB
/// model that fit comfortably inside the ~6.4 GB process limit.
/// `gpu_limit` = Metal's working-set limit (0 = unknown): a lowered `iogpu.wired_limit_mb` makes
/// it bind below free RAM, and weights past it OOM in warmup instead of refusing by name.
/// Memory a load of `need` bytes can use. A resident media cache is opportunistic, so a load that
/// would be refused makes it let go first and the figure is read again; then old prompts. A tensor worker has no registry.
pub fn availForLoad(registry: ?*model_registry_mod.ModelRegistry, io: std.Io, need: u64) u64 {
    const avail = availBesidePrompts(registry, io, need);
    const want = loadRequirementBytes(need);
    if (registry == null or !memInsufficientForLoad(need, avail) or (loadGpuLimit() > 0 and want > loadGpuLimit())) return avail;
    const sch = http_server.launch().global_scheduler orelse return avail;
    return if (cache_budget.yieldForLoad(sch, want - avail) > 0) availBesidePrompts(registry, io, need) else avail;
}

const LoadProbe = struct {
    registry: ?*model_registry_mod.ModelRegistry,
    io: std.Io,

    fn read(self: LoadProbe) u64 {
        return loadAvail(self.registry);
    }

    fn pause(self: LoadProbe) void {
        std.Io.sleep(self.io, .fromMilliseconds(100), .real) catch {};
    }
};

/// `availForLoad` with the old prompts kept.
fn availBesidePrompts(registry: ?*model_registry_mod.ModelRegistry, io: std.Io, need: u64) u64 {
    const probe: LoadProbe = .{ .registry = registry, .io = io };
    var avail = probe.read();
    if (memInsufficientForLoad(need, avail)) {
        const released = if (registry) |r| r.releaseMediaSets(io, null) else 0;
        if (released > 0) {
            model_registry_mod.generations().last_unload.record(model_registry_mod.monotonicMs(), released);
            avail = probe.read();
        }
    }
    if (!waitForUnload(need, avail, model_registry_mod.generations().last_unload, model_registry_mod.monotonicMs())) return avail;
    return settledAvail(need, avail, probe, LoadProbe.read, LoadProbe.pause);
}

const UNLOAD_SETTLE_MS = model_registry_mod.UNLOAD_SETTLE_MS;

/// Whether a load refused at `avail` waits for memory still coming back: only right after an
/// unload whose bytes could close the gap. Any other refusal is instant, since the wait stalls every stream.
fn waitForUnload(need: u64, avail: u64, mark: model_registry_mod.UnloadMark, now_ms: i64) bool {
    if (mark.bytes == 0 or now_ms - mark.at_ms > UNLOAD_SETTLE_MS) return false;
    return !memInsufficientForLoad(need, avail +| mark.bytes);
}

pub fn loadAvail(registry: ?*model_registry_mod.ModelRegistry) u64 {
    if (comptime @import("builtin").os.tag == .macos) {
        // Zero means unknown to every preflight caller. Even one byte refuses any known load.
        const room = loadRamRoom(registry) orelse return 0;
        return @max(room.available(), 1);
    }
    return effectiveAvailableBytes(status.getLoadAvailableMemBytes(), status.getProcAvailableMemBytes(), loadGpuLimit());
}

/// Host and Metal space available to a load. Null only when neither limit is readable.
pub fn loadRamRoom(registry: ?*model_registry_mod.ModelRegistry) ?model_registry_mod.LoadRoom {
    if (comptime @import("builtin").os.tag == .macos) {
        // RAM already excludes wired pages. Only Metal's static limit needs the live arrays
        // deducted, and the allocator can reuse its pool. Use the same room for idle eviction.
        const ram = system.memoryOverrides().load_available orelse system.tryGetLoadRoomBytes();
        const limit = loadGpuLimit();
        if (limit == 0) return .{ .ram = ram orelse return null };
        const other = if (registry) |r| r.otherMetalBytes() else 0;
        const gpu = limit -| mlxActiveBytes() -| other;
        return .{ .ram = ram orelse std.math.maxInt(u64), .metal = gpu };
    }
    const proc = status.getProcAvailableMemBytes();
    if (proc > 0) return .{ .ram = proc };
    if (status.getLoadAvailableMemBytes() == 0) return null;
    return .{ .ram = status.getLoadRoomBytes() };
}

/// Memory an unload just freed reaches the OS over a second or two (150 GB of wired weights on an
/// M5 Ultra), or all at once ~700 ms late (16 GB M4): a reading too low for the load is re-read
/// every pause, for at most 5 s; two seconds without growth leave the refusal standing.
fn settledAvail(need: u64, first: u64, ctx: anytype, comptime measure: fn (@TypeOf(ctx)) u64, comptime pause: fn (@TypeOf(ctx)) void) u64 {
    const step: u64 = 64 << 20; // below this the reading is noise, not memory coming back
    var avail = first;
    var flat: u32 = 0;
    var reads: u32 = 0;
    while (memInsufficientForLoad(need, avail) and flat < 20 and reads < 50) : (reads += 1) {
        pause(ctx);
        const next = measure(ctx);
        if (next > avail +| step) {
            avail = next;
            flat = 0;
        } else flat += 1;
    }
    return avail;
}

/// The GPU ceiling on loaded weights. MLX's CUDA backend keeps file-loaded arrays in managed
/// memory that pages to host RAM, so there RAM is the bound (and an allocation failure is a
/// catchable error, not Metal's process-killing OOM); 0 = none.
pub fn loadGpuLimit() u64 {
    return if (mlx.cudaAvailable()) 0 else memory_ceiling.deviceWorkingSet();
}

fn effectiveAvailableBytes(host_avail: u64, proc_avail: u64, gpu_limit: u64) u64 {
    const avail = if (proc_avail > 0) proc_avail else host_avail;
    return if (gpu_limit > 0) @min(avail, gpu_limit) else avail;
}

/// Would loading `weights_bytes` beside `avail_bytes` free risk a Metal OOM? An unknown figure (0) never blocks a load.
/// The headroom is lean on purpose: `avail_bytes` under-counts what macOS reclaims once MLX allocates.
pub fn memInsufficientForLoad(weights_bytes: u64, avail_bytes: u64) bool {
    if (weights_bytes == 0 or avail_bytes == 0) return false;
    // Headroom over the weights for warmup buffers + a baseline KV cache (see
    // `loadRequirementBytes`). `avail_bytes` (status.getAvailableMemBytes) is
    // what the OS grants a new wiring, never total − used. --skip-mem-preflight bypasses.
    return avail_bytes < loadRequirementBytes(weights_bytes);
}

/// Bytes of the MTP head sidecar the loader will read beside `model_dir`'s shards
/// (`mtp.sidecar_rel_paths`; a sidecar ships at its serving width): 0 when the head is
/// in the checkpoint (its shards are billed already), absent, or not going to load.
pub fn mtpSidecarDiskBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, mtp_enabled: bool) u64 {
    if (!mtp_enabled) return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return 0;
    defer dir.close(io);
    const rel = mtp_mod.resolveMtpSidecarInDir(io, allocator, dir) orelse return 0;
    return wholeFileBytes(io, dir, rel);
}

/// A selected MTP file outside the shard set that modelDiskBytes already counted.
pub fn extraMtpBytes(io: std.Io, dir: std.Io.Dir, rel: []const u8, grafted: bool) u64 {
    if (!grafted) {
        if (model_discovery.indexShardSet(io, dir)) |indexed| {
            var set = indexed;
            defer model_discovery.freeShardSet(&set);
            if (set.contains(rel)) return 0;
        } else if (std.mem.indexOfScalar(u8, rel, '/') == null) return 0;
    }
    return wholeFileBytes(io, dir, rel);
}

/// The coarse shortlist head an MTP bind builds from the trunk head (`mtp.buildRerankCoarse`, or the draft-only head
/// `buildDraftHead` keeps instead), billed with the weights when the load carries an MTP head: a served model whose
/// facts declare one (`SpecFacts.mtp_layout`), a legacy model whose pack ships one.
pub fn mtpCoarseBytes(config: *const model_mod.ModelConfig, legacy_head: bool) u64 {
    const head = if (config.plugin) |b| b.parsed.spec.mtp_layout != .none else legacy_head;
    if (!head) return 0;
    const declared: u32 = if (config.plugin) |b| b.parsed.mtpCoarseBitsOf() else 0;
    const bits: u32 = if (declared != 0) declared else mtp_mod.DRAFT_HEAD_BITS;
    return mtp_mod.rerankCoarseBytes(@intCast(config.vocab_size), @intCast(config.hidden_size), bits);
}

/// Resident bytes a sidecar takes once loaded: `bits` per weight plus a bf16
/// (scale, bias) pair per group of 64 for a dense DFlash assistant quantized
/// at load; its file size otherwise (`bits == 0`).
pub fn drafterResidentBytes(disk_bytes: u64, bits: u32) u64 {
    if (bits == 0) return disk_bytes;
    return disk_bytes * (2 * bits + 1) / 32;
}

const PreflightVerdict = enum { fits, drop_drafter, refuse };

/// The load preflight over the model AND its sidecar: a sidecar the checkpoint
/// brought along (`drafter_optional`) is dropped before the model is refused.
pub fn preflightVerdict(weights_bytes: u64, drafter_bytes: u64, avail_bytes: u64, drafter_optional: bool) PreflightVerdict {
    if (!memInsufficientForLoad(weights_bytes +| drafter_bytes, avail_bytes)) return .fits;
    if (drafter_optional and drafter_bytes > 0 and !memInsufficientForLoad(weights_bytes, avail_bytes)) return .drop_drafter;
    return .refuse;
}

/// Total free memory a load demands: the model's own peak plus the headroom the
/// guard wants for warmup buffers and a baseline KV cache.
///
/// It exists so a REFUSAL can quote the number it actually compared. The media
/// preflight used to say "generation peaks at ~4.3 GB but only 5.4 GB is free"
/// — two figures that, read together, say the load should have worked. It was
/// refused for the headroom, which the sentence never mentioned, so the user
/// went hunting for a problem that wasn't there. Same class as
/// the context-overflow 400: a rejection has to state the bar it set.
pub fn loadRequirementBytes(weights_bytes: u64) u64 {
    const HEADROOM_CAP: u64 = 6 * 1024 * 1024 * 1024;
    const headroom: u64 = @min(weights_bytes / 8, HEADROOM_CAP) + 1024 * 1024 * 1024;
    return weights_bytes +| headroom;
}

/// The `iogpu.wired_limit_mb` that admits a load needing `need` bytes when Metal's working-set limit (`gpu_limit`)
/// is what refuses it and RAM (`ram_avail`, `total_ram`) holds it with the wired margin; null otherwise.
pub fn wiredLimitAdviceMb(need: u64, gpu_limit: u64, ram_avail: u64, total_ram: u64) ?u64 {
    if (gpu_limit == 0 or need <= gpu_limit or need > ram_avail) return null;
    const want = need +| memory_ceiling.WIRED_LIMIT_MARGIN_BYTES;
    if (want > total_ram) return null;
    return (want + (1 << 20) - 1) >> 20;
}

// ── tests ──

test "pleTableBill: the GPU arm bills the n-gram table, embedded shards included; the host gather bills nothing; auto bills what the RAM test will allow" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = "0123456789" });
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/ngram_table.bin", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(path);

    const was = ple_gpu.pleGpu().mode;
    defer ple_gpu.pleGpu().mode = was;
    var config: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } }, .ngram_table_path = path };
    ple_gpu.pleGpu().mode = .off;
    try std.testing.expectEqual(@as(u64, 0), pleTableBill(io, &config, 0));
    ple_gpu.pleGpu().mode = .on;
    try std.testing.expectEqual(@as(u64, 10), pleTableBill(io, &config, 0));
    // An embedded pack bills its shards' payload; its `ngram_table.bin` path names no file.
    config.embedded_ple_payload_bytes = 120;
    try std.testing.expectEqual(@as(u64, 120), pleTableBill(io, &config, 0));
    // Auto predicts `load`: RAM that cannot hold weights + table + headroom + context bills nothing.
    ple_gpu.pleGpu().mode = .auto;
    try std.testing.expectEqual(@as(u64, 0), pleTableBill(io, &config, std.math.maxInt(u64)));
    ple_gpu.pleGpu().mode = .on;
    try std.testing.expectEqual(@as(u64, 120), pleTableBill(io, &config, std.math.maxInt(u64)));
    config = .{ .model_type = "qwen4_exp", .legacy = .{ .caps = .{ .long_ctx = true } } };
    try std.testing.expectEqual(@as(u64, 0), pleTableBill(io, &config, 0));
}

test "residentModelDiskBytes: whole and pre-cut packs cost the same on either tensor rank" {
    const writeTestPack = @import("../../../sdk/weights/dist_cut.zig").writeTestPack;
    const io = testing.io;
    const a = testing.allocator;
    const config: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 1 };
    inline for (.{ "mtp.safetensors", "mtp/weights.safetensors" }) |file| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "mtp");
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path[0..try tmp.dir.realPath(io, &path)];
        const pair: GroupShare = .{
            .group = .{ .io = io, .allocator = a, .mode = .tensor, .model = dir, .split = null },
            .avail = &.{ 100, 100 },
        };
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"mtp.fc.weight\":\"" ++ file ++ "\",\"mtp.0.attn.attn_sink\":\"" ++ file ++ "\"}}",
        });
        for ([_]?u32{ null, 0, 1 }) |rank| {
            const whole = try writeTestPack(tmp.dir, file, rank, 4);
            try testing.expectEqual(whole, try residentModelDiskBytes(a, io, dir, &config));
            try testing.expectEqual(whole / 2 + whole / 10, try residentModelDiskBytesCore(a, io, dir, &config, null, pair));
            try testing.expectEqual(whole, mtpSidecarDiskBytes(io, a, dir, true));
        }
    }
}

test "residentModelDiskBytes: a ModelOpt pack is billed its decoded expert banks" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try modelopt_pack.writeMiniPack(a, io, tmp.dir, .{ .layers = 2, .experts = 3, .cols = 64, .scale_suffix = "weight_scale.nvfp4_csf_fixed", .scale_len = 10 });
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr))), tmp.sub_path });
    defer a.free(path);
    const on_disk = modelDiskBytes(io, path);
    var config: model_mod.ModelConfig = .{ .model_type = "glm5_next" };
    try std.testing.expectEqual(on_disk, try residentModelDiskBytes(a, io, path, &config));
    config.modelopt = true;
    try std.testing.expectEqual(on_disk + 18 * 18, try residentModelDiskBytes(a, io, path, &config));
}

test "GGUF and unavailable media peak retain discovery bytes at the eviction gate" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 100 * GB), residentGateBytes(null, 100 * GB, false));
    try std.testing.expectEqual(110 * GB, gateEstimateBytes(0, residentGateBytes(null, 100 * GB, false), 48, 2560));
    try std.testing.expectEqual(24 * GB, gateEstimateBytes(24 * GB, residentGateBytes(null, 100 * GB, false), 0, 0));
    try std.testing.expectEqual(@as(?u64, 70 * GB), residentGateBytes(70 * GB, 100 * GB, true));
    try std.testing.expectEqual(@as(?u64, 100 * GB), residentGateBytes(0, 100 * GB, true));
    try std.testing.expectEqual(@as(?u64, 0), residentGateBytes(0, null, true));
    try std.testing.expectEqual(@as(?u64, 0), residentGateBytes(null, 0, false));
}

test "a text pack's gate margin stops growing with its weights" {
    const GiB: u64 = 1024 * 1024 * 1024;
    // DeepSeek-V4.1 oQ2.5e: 203.83 GiB of resident weights must fit a 222.72 GiB cap with nothing else loaded.
    const ds: u64 = 218_858_232_429;
    try std.testing.expect(gateEstimateBytes(0, ds, 43, 4096) < 222 * GiB);
    // Up to 100 GiB the margin is still 10%.
    try std.testing.expectEqual(@as(u64, 66 * GiB), gateEstimateBytes(0, 60 * GiB, 48, 2560));
}

test "a load over the memory cap on its own is named as such, not as a busy registry" {
    const GiB: u64 = 1024 * 1024 * 1024;
    try std.testing.expect(loadExceedsMemCap(225 * GiB, 222 * GiB));
    try std.testing.expect(!loadExceedsMemCap(200 * GiB, 222 * GiB));
    try std.testing.expect(!loadExceedsMemCap(225 * GiB, 0));
}

test "residentModelDiskBytes: a served pack is billed by its plugin's resident_bytes, which sees the load settings" {
    const T = struct {
        fn resident(_: *const abi.Parsed, _: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            if (std.mem.eql(u8, settings_json.slice(), "{\"mtp\":false}")) return abi.Verdict.refuse(.failed, "mtp off");
            out.* = shards - 7;
            return .ok;
        }
    };
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = &.{ .resident_bytes = &T.resident } };
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table };
    var config: model_mod.ModelConfig = .{ .num_hidden_layers = 2, .hidden_size = 64 };
    try std.testing.expectEqual(@as(u64, 10), try residentModelDiskBytes(std.testing.allocator, io, dir, &config));
    config.plugin = &binding;
    const snapshot = try residentModelDiskBytes(std.testing.allocator, io, dir, &config);
    try std.testing.expectEqual(@as(u64, 3), snapshot);
    try std.testing.expectEqual(snapshot, committedTextBytes(snapshot, &config));
    try std.testing.expectEqual(snapshot + snapshot / 10, gateEstimateBytes(0, snapshot, config.num_hidden_layers, config.hidden_size));
    config.mtp_override = false;
    try std.testing.expectError(error.ResidentBytesRefused, residentModelDiskBytes(std.testing.allocator, io, dir, &config));
}

test "residentModelDiskBytes subtracts vision payload when --no-vision or !has_vision, unless plugin owns resident_bytes" {
    const io = std.testing.io;
    const scheduler_mod = @import("../scheduler.zig");
    const saved = scheduler_mod.globals().no_vision;
    defer scheduler_mod.globals().no_vision = saved;
    scheduler_mod.globals().no_vision = false;

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const header = "{\"model.embed_tokens.weight\":{\"data_offsets\":[0,4]},\"vision_tower.ln_pre.weight\":{\"data_offsets\":[4,20]}}";
    var shard_buf: [8 + header.len + 20]u8 = @splat(0);
    std.mem.writeInt(u64, shard_buf[0..8], header.len, .little);
    @memcpy(shard_buf[8..][0..header.len], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &shard_buf });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var cfg: model_mod.ModelConfig = .{ .num_hidden_layers = 2, .hidden_size = 64, .has_vision = true };
    try std.testing.expectEqual(@as(u64, shard_buf.len), try residentModelDiskBytes(std.testing.allocator, io, dir, &cfg));
    scheduler_mod.globals().no_vision = true;
    const no_vis = try residentModelDiskBytes(std.testing.allocator, io, dir, &cfg);
    try std.testing.expectEqual(@as(u64, shard_buf.len - 16), no_vis);
    // An in-dir drafter that would be dropped under the full bill fits once vision bytes are deducted.
    try std.testing.expectEqual(PreflightVerdict.drop_drafter, preflightVerdict(shard_buf.len, 16, loadRequirementBytes(no_vis + 16), true));
    try std.testing.expectEqual(PreflightVerdict.fits, preflightVerdict(no_vis, 16, loadRequirementBytes(no_vis + 16), true));
    // A plugin owning `resident_bytes` receives raw shards so it never double-subtracts vision bytes.
    const T = struct {
        fn echo(_: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            out.* = shards;
            return .ok;
        }
    };
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = &.{ .resident_bytes = &T.echo } };
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table };
    cfg.plugin = &binding;
    try std.testing.expectEqual(@as(u64, shard_buf.len), try residentModelDiskBytes(std.testing.allocator, io, dir, &cfg));
}

test "declineAccel: a plugin's resident_bytes bills its accelerators, and a load that declines them bills it without" {
    const T = struct {
        fn accel(_: *const abi.Parsed, _: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            out.* = if (std.mem.indexOf(u8, settings_json.slice(), "\"accel\":false") != null) shards else shards + 5;
            return .ok;
        }
        fn none(_: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            out.* = shards;
            return .ok;
        }
    };
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const a = std.testing.allocator;
    const hooks = [_]abi.WeightHooks{ .{ .resident_bytes = &T.accel }, .{ .resident_bytes = &T.none } };
    var tables: [2]abi.ModelTable = undefined;
    for (&tables, &hooks) |*t, *h|
        t.* = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = h };
    // Declared: billed with the pack, and without them once declined, the decline in the load settings.
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &tables[0] };
    var config: model_mod.ModelConfig = .{ .num_hidden_layers = 2, .hidden_size = 64, .plugin = &binding };
    const billed = try residentModelDiskBytes(a, io, dir, &config);
    try std.testing.expectEqual(@as(u64, 15), billed);
    try std.testing.expectEqual(@as(?u64, 10), try declineAccel(a, io, dir, &config, billed));
    try std.testing.expect(config.accel_declined);
    try std.testing.expectEqual(@as(u64, 10), try residentModelDiskBytes(a, io, dir, &config));
    try std.testing.expectEqual(@as(?u64, null), try declineAccel(a, io, dir, &config, billed));
    // None declared, or no hook: the bill is the pack's, and nothing is declined.
    var plain: @import("../plugin/config.zig").Binding = .{ .table = &tables[1] };
    config = .{ .num_hidden_layers = 2, .hidden_size = 64, .plugin = &plain };
    try std.testing.expectEqual(@as(u64, 10), try residentModelDiskBytes(a, io, dir, &config));
    try std.testing.expectEqual(@as(?u64, null), try declineAccel(a, io, dir, &config, 10));
    try std.testing.expect(!config.accel_declined);
    const bare: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = &.{} };
    var hookless: @import("../plugin/config.zig").Binding = .{ .table = &bare };
    config = .{ .num_hidden_layers = 2, .hidden_size = 64, .plugin = &hookless };
    try std.testing.expectEqual(@as(?u64, null), try declineAccel(a, io, dir, &config, 10));
    try std.testing.expect(!config.accel_declined);
}

test "modelDiskBytes follows HF-cache symlinks (a snapshot dir measured ZERO)" {
    // A model served straight out of the HuggingFace hub cache is a snapshot
    // dir of SYMLINKS into ../../blobs. Skipping .sym_link entries measured a
    // 121 GB checkpoint at 0 bytes, and memInsufficientForLoad treats 0 as
    // "unknown" → the preflight waved the load through into 34 GB of swap.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/abc123", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "snapshots/rev");
    try tmp.dir.symLink(io, "../../blobs/abc123", "snapshots/rev/model.safetensors", .{});
    // A dangling link (blob pruned) is skipped, never an error…
    try tmp.dir.symLink(io, "../../blobs/gone", "snapshots/rev/model-00002.safetensors", .{});
    // …and a symlink to a DIRECTORY must not be summed (statFile follows it).
    try tmp.dir.symLink(io, "../../blobs", "snapshots/rev/dir.safetensors", .{});

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const snap = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/snapshots/rev", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(snap);

    try std.testing.expectEqual(@as(u64, 16), modelDiskBytes(io, snap));
}

test "modelDiskBytes bills only the shards the index names (issue #274)" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00001-of-00002.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00002-of-00002.safetensors", .data = "01234" });
    // Dead weight: present on disk, referenced by nothing.
    try tmp.dir.writeFile(io, .{ .sub_path = "m/stray.safetensors", .data = "0123456789abcdef0123456789abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}
    });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/m", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(dir);
    try std.testing.expectEqual(@as(u64, 15), modelDiskBytes(io, dir));
}

test "settledAvail: a refused reading waits while freed memory still reaches the OS" {
    const GB: u64 = 1024 * 1024 * 1024;
    const Seq = struct {
        vals: []const u64,
        i: usize = 0,
        fn measure(self: *@This()) u64 {
            const v = self.vals[@min(self.i, self.vals.len - 1)];
            self.i += 1;
            return v;
        }
        fn pause(_: *@This()) void {}
    };
    // An unload's 150 GB unwires over a few readings: the load fits once it lands.
    var climbing = Seq{ .vals = &.{ 80 * GB, 140 * GB, 200 * GB, 230 * GB } };
    try std.testing.expectEqual(200 * GB, settledAvail(180 * GB, 66 * GB, &climbing, Seq.measure, Seq.pause));
    // A 16 GB M4 unloading 7.3 GB: flat for ~700 ms, then the whole release lands at once.
    var stepped = Seq{ .vals = &.{ 5 * GB, 5 * GB, 5 * GB, 5 * GB, 5 * GB, 5 * GB, 5 * GB, 11 * GB } };
    try std.testing.expectEqual(11 * GB, settledAvail(6 * GB, 5 * GB, &stepped, Seq.measure, Seq.pause));
    // Nothing being freed: the refusal stands after two seconds of flat readings, not five.
    var flat = Seq{ .vals = &.{66 * GB} };
    try std.testing.expectEqual(66 * GB, settledAvail(180 * GB, 66 * GB, &flat, Seq.measure, Seq.pause));
    try std.testing.expectEqual(@as(usize, 20), flat.i);
    // A load that already fits never waits.
    var fits = Seq{ .vals = &.{0} };
    try std.testing.expectEqual(200 * GB, settledAvail(10 * GB, 200 * GB, &fits, Seq.measure, Seq.pause));
    try std.testing.expectEqual(@as(usize, 0), fits.i);
}

test "loadRequirementBytes: a bill past every Mac's memory is refused, not wrapped" {
    try std.testing.expectEqual(std.math.maxInt(u64), loadRequirementBytes(std.math.maxInt(u64)));
    try std.testing.expect(memInsufficientForLoad(std.math.maxInt(u64) - 1, 512 << 30));
}

test "waitForUnload: only a load an unload just freed room for waits" {
    const GB: u64 = 1024 * 1024 * 1024;
    const now: i64 = 100_000;
    const freed: model_registry_mod.UnloadMark = .{ .at_ms = now - 500, .bytes = 150 * GB };
    try std.testing.expect(waitForUnload(180 * GB, 66 * GB, freed, now));
    try std.testing.expect(!waitForUnload(180 * GB, 66 * GB, .{}, now)); // no unload yet
    try std.testing.expect(!waitForUnload(180 * GB, 66 * GB, .{ .at_ms = now - 60_000, .bytes = 150 * GB }, now)); // long settled
    try std.testing.expect(!waitForUnload(500 * GB, 66 * GB, freed, now)); // even the freed bytes cannot fit it
    var taken = freed;
    taken.consume(150 * GB); // a load committed into the freed room
    try std.testing.expect(!waitForUnload(180 * GB, 66 * GB, taken, now));
}

test "Metal load room: a third pack must fit its warmup beside two busy models" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const mem = system.memoryOverrides();
    const saved = mem.*;
    defer mem.* = saved;
    mem.* = .{
        .device_working_set = 64 * GiB,
        .static_ceiling = 32 * GiB,
        .load_available = 40 * GiB,
        .mlx = .{ .active = 23 * GiB, .pool = 3 * GiB },
    };

    // The registry fits 8 GiB plus its 10% margin. Warmup needs 10 GiB, with only 9 left.
    const pack = 8 * GiB;
    try testing.expect(gateEstimateBytes(0, pack, 0, 0) <= 9 * GiB);
    try testing.expectEqual(PreflightVerdict.refuse, preflightVerdict(pack, 0, availForLoad(null, testing.io, pack), false));
    try testing.expectEqual(9 * GiB, loadAvail(null));
    try testing.expectEqual(@as(u64, 9 * GiB), loadRamRoom(null).?.available());

    // Exactly enough after 1 GiB leaves. The reusable pool does not reduce the working set again.
    mem.mlx.?.active = 22 * GiB;
    try testing.expectEqual(PreflightVerdict.fits, preflightVerdict(pack, 0, loadAvail(null), false));
    mem.load_available = 7 * GiB;
    try testing.expectEqual(7 * GiB, loadAvail(null));
    mem.mlx.?.active = 33 * GiB;
    try testing.expect(memInsufficientForLoad(pack, loadAvail(null)));
    try testing.expectEqual(@as(u64, 0), loadRamRoom(null).?.available());
}

test "Metal load room: a resident Splash model shares the ceiling with MLX" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const mem = system.memoryOverrides();
    const saved = mem.*;
    defer mem.* = saved;
    mem.* = .{
        .device_working_set = 64 * GiB,
        .static_ceiling = 32 * GiB,
        .load_available = 40 * GiB,
        .mlx = .{ .active = 10 * GiB, .pool = 3 * GiB },
    };
    const reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const native = try reg.registerStub("native", "native", 0);
    const other = try reg.registerStub("other", "other", 0);
    var engine: @import("../../../host/engines/served.zig").Served = undefined;
    engine.kind = .splash;
    other.engine = &engine;
    defer other.engine = null;
    reg.mutex.lockUncancelable(testing.io);
    reg.markReadyLocked(native, 10 * GiB);
    reg.markReadyLocked(other, 13 * GiB);
    reg.mutex.unlock(testing.io);

    // The 8 GiB pack fits the remaining 9 GiB until warmup is included.
    const pack = 8 * GiB;
    const avail = availForLoad(reg, testing.io, pack);
    try testing.expectEqual(PreflightVerdict.refuse, preflightVerdict(pack, 0, avail, false));
    try testing.expectEqual(9 * GiB, avail);
    mem.mlx.?.active -= GiB;
    try testing.expectEqual(10 * GiB, availForLoad(reg, testing.io, pack));
    // Available RAM already excludes these wired pages. Never debit it twice.
    mem.load_available = 7 * GiB;
    try testing.expectEqual(7 * GiB, availForLoad(reg, testing.io, 1));
    mem.load_available = 40 * GiB;
    engine.kind = .ane;
    try testing.expectEqual(23 * GiB, availForLoad(reg, testing.io, 1));
    engine.kind = .sushi;
    var active: u64 = 15 * GiB;
    engine.table = &@import("../../../testing/fake_engine.zig").memory_only;
    engine.handle = &active;
    try testing.expectEqual(8 * GiB, availForLoad(reg, testing.io, 1));
    active = 13 * GiB;
    try testing.expectEqual(10 * GiB, availForLoad(reg, testing.io, 1));
    engine.kind = .llama;
    try testing.expectEqual(10 * GiB, availForLoad(reg, testing.io, 1));
    other.state = .unloaded;
    try testing.expectEqual(23 * GiB, availForLoad(reg, testing.io, 1));
}

test "Metal load room: an idle GGUF frees Metal space but its file pages already count as free RAM" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const mem = system.memoryOverrides();
    const saved = mem.*;
    defer mem.* = saved;
    mem.* = .{
        .device_working_set = 32 * GiB,
        .load_available = 40 * GiB,
        .mlx = .{ .active = 0, .pool = 0 },
    };
    const reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const gguf = try reg.registerStub("gguf", "gguf", 0);
    var engine: @import("../../../host/engines/served.zig").Served = undefined;
    engine.kind = .llama;
    gguf.engine = &engine;
    defer gguf.engine = null;
    reg.mutex.lockUncancelable(testing.io);
    reg.markReadyLocked(gguf, 23 * GiB);
    reg.mutex.unlock(testing.io);

    const need = loadRequirementBytes(8 * GiB);
    const metal_only = loadRamRoom(reg).?;
    mem.load_available = 9 * GiB;
    const both = loadRamRoom(reg).?;
    var victims: [1]*model_registry_mod.LoadedModel = undefined;
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked("new", &victims, both, need));
    gguf.keep_resident = true;
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked("new", &victims, metal_only, need));
    gguf.keep_resident = false;
    try testing.expectEqual(@as(usize, 1), reg.planRamEvictionsLocked("new", &victims, metal_only, need));
    try testing.expect(victims[0] == gguf);
}

test "Metal load room: only two unknown limits bypass preflight" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const mem = system.memoryOverrides();
    const saved = mem.*;
    defer mem.* = saved;
    const vm = system.reading_override;
    defer system.reading_override = vm;
    system.reading_override = system.plantVm(0, 16384, .{ .wired = 0, .anonymous = 0, .compressor = 0, .purgeable = 0, .file = 0 });
    mem.* = .{ .device_working_set = 10 * GiB, .mlx = .{ .active = 2 * GiB, .pool = 0 } };
    try testing.expectEqual(8 * GiB, loadAvail(null));
    mem.device_working_set = 0;
    try testing.expectEqual(@as(u64, 0), loadAvail(null));
    mem.load_available = 5 * GiB;
    try testing.expectEqual(5 * GiB, loadAvail(null));
    mem.load_available = 0;
    try testing.expect(memInsufficientForLoad(GiB, loadAvail(null)));
}

test "effectiveAvailableBytes is capped by the GPU working-set limit" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(36 * GB, effectiveAvailableBytes(98 * GB, 0, 36 * GB));
    try std.testing.expect(memInsufficientForLoad(70 * GB, effectiveAvailableBytes(98 * GB, 0, 36 * GB)));
    // A forced ceiling above the device (a preset for a bigger Mac) never lifts the cap past Metal's working set.
    if (mlx.cudaAvailable()) return;
    const mc = @import("../../../host/registry/memory_ceiling.zig");
    const saved = mc.overrides().*;
    defer mc.overrides().* = saved;
    mc.overrides().* = .{ .device_working_set = 36 * GB, .static_ceiling = 240 * GB };
    try std.testing.expectEqual(36 * GB, loadGpuLimit());
}

test "effectiveAvailableBytes prefers the per-process jetsam headroom when present" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(6 * GB, effectiveAvailableBytes(4 * GB, 6 * GB, 0)); // iOS: proc wins
    try std.testing.expectEqual(4 * GB, effectiveAvailableBytes(4 * GB, 0, 0)); // macOS: proc query = 0 → host
    try std.testing.expectEqual(@as(u64, 0), effectiveAvailableBytes(0, 0, 0)); // both unknown → 0 (never blocks)
}

test "the preflight bills an MTP sidecar the index never names, never an in-checkpoint head twice" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // A minimal safetensors file whose header carries one MTP key: 8-byte LE header length + JSON + data.
    const header = "{\"mtp.fc.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    var buf: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    @memset(buf[8 + header.len ..], 0);
    try tmp.dir.createDirPath(io, "mtp");
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp/weights.safetensors", .data = &buf });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(dir);
    // The shard sum sees only what the index names; the sidecar is its own bill, and only when the head loads.
    try std.testing.expectEqual(@as(u64, 10), modelDiskBytes(io, dir));
    try std.testing.expectEqual(@as(u64, buf.len), mtpSidecarDiskBytes(io, std.testing.allocator, dir, true));
    try std.testing.expectEqual(@as(u64, 0), mtpSidecarDiskBytes(io, std.testing.allocator, dir, false));
    try tmp.dir.deleteFile(io, "mtp/weights.safetensors");
    try std.testing.expectEqual(@as(u64, 0), mtpSidecarDiskBytes(io, std.testing.allocator, dir, true));
}

test "MTP admission: root and nested files share the load's shard accounting" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = tmp.dir;
    const root = "mtp.safetensors";
    const nested = "mtp/weights.safetensors";
    try dir.createDirPath(io, "mtp");
    try dir.writeFile(io, .{ .sub_path = root, .data = "1234" });
    try dir.writeFile(io, .{ .sub_path = nested, .data = "123456" });
    try testing.expectEqual(@as(u64, 0), extraMtpBytes(io, dir, root, false));
    try testing.expectEqual(@as(u64, 4), extraMtpBytes(io, dir, root, true));
    try testing.expectEqual(@as(u64, 6), extraMtpBytes(io, dir, nested, false));
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"mtp/weights.safetensors\"}}" });
    try testing.expectEqual(@as(u64, 4), extraMtpBytes(io, dir, root, false));
    try testing.expectEqual(@as(u64, 0), extraMtpBytes(io, dir, nested, false));
}

test "media bill: CUDA checks the weights against RAM and only the working set against the GPU" {
    const GB: u64 = 1024 * 1024 * 1024;
    // Music3 8-bit: 13 GB of weights + its 6 GB generation buffer.
    const buffer = @import("../../../plugins/music3/config.zig").gen_buffer_bytes;
    const peak = 13 * GB + buffer;
    const cuda = mediaBill(peak, 13 * GB, true);
    try std.testing.expectEqual(13 * GB, cuda.ram);
    try std.testing.expectEqual(buffer, cuda.gpu);
    // Unified memory holds both in one pool, as before.
    const unified = mediaBill(peak, 13 * GB, false);
    try std.testing.expectEqual(peak, unified.ram);
    try std.testing.expectEqual(@as(u64, 0), unified.gpu);
    // A staged pack peaks below its file sum: the peak bounds the RAM bill, nothing is left for the GPU.
    const staged = mediaBill(15 * GB, 40 * GB, true);
    try std.testing.expectEqual(15 * GB, staged.ram);
    try std.testing.expectEqual(@as(u64, 0), staged.gpu);
}

test "wiredLimitAdviceMb: the sysctl value only when the working-set limit alone refuses the load" {
    const gib: u64 = 1 << 30;
    // DeepSeek-V4.1 NVFP4 on a 512 GB Mac at the default limit: 407 GiB needed, 384 GiB working set, RAM holds it.
    try testing.expectEqual(@as(?u64, (407 + 8) * 1024), wiredLimitAdviceMb(407 * gib, 384 * gib, 470 * gib, 512 * gib));
    try testing.expectEqual(@as(?u64, null), wiredLimitAdviceMb(407 * gib, 430 * gib, 470 * gib, 512 * gib)); // fits
    try testing.expectEqual(@as(?u64, null), wiredLimitAdviceMb(407 * gib, 384 * gib, 300 * gib, 512 * gib)); // RAM short
    try testing.expectEqual(@as(?u64, null), wiredLimitAdviceMb(507 * gib, 384 * gib, 508 * gib, 512 * gib)); // no margin
    try testing.expectEqual(@as(?u64, null), wiredLimitAdviceMb(407 * gib, 0, 470 * gib, 512 * gib)); // limit unknown
}

test "a refusal quotes the number it actually compared" {
    const GB: u64 = 1024 * 1024 * 1024;
    const MB: u64 = 1024 * 1024;

    // Live report FLUX.2-klein 4B refused with "generation peaks at
    // ~4.3 GB but only 5.4 GB is free" — two numbers that say the load should
    // have worked. The guard was right (it also wants ~1.5 GB of headroom for
    // warmup buffers) but the message quoted the PEAK, so the user went looking
    // for a problem that wasn't there and then tried the same prompt in the
    // other pane. What a refusal must state is the TOTAL it demanded.
    const peak: u64 = 4300 * MB;
    const avail: u64 = 5400 * MB;
    try std.testing.expect(memInsufficientForLoad(peak, avail));
    try std.testing.expect(loadRequirementBytes(peak) > avail);

    // The requirement IS the comparison — not a second formula that can drift
    // from it. At exactly the requirement a load is allowed; a byte under is not.
    try std.testing.expect(!memInsufficientForLoad(peak, loadRequirementBytes(peak)));
    try std.testing.expect(memInsufficientForLoad(peak, loadRequirementBytes(peak) - 1));
    try std.testing.expect(!memInsufficientForLoad(42 * GB, loadRequirementBytes(42 * GB)));
}

test "the eviction gate bills a media entry its BACKEND peak, never the dir's safetensors sum" {
    // #126. MiniMax-H3's four safetensors sum to 37.55 GiB, but the text
    // encoder RUNS AND IS FREED before the DiT loads, so the real staged peak
    // is 22.83 GiB. `doLoadGenOnInferenceThread`'s preflight already bills it
    // correctly — and never gets the chance, because this gate runs first and
    // billed the sum. On a 48 GB Mac (auto cap = 80% of a 38338 MB wired limit
    // = 30.0 GiB) that refused every load, permanently, on an idle server with
    // nothing to evict and nothing to wait for.
    const disk_sum: u64 = 40_316_668_515; // te + dit + video_vae + audio_vae
    const staged_peak: u64 = 24_511_876_594; // max(te, dit) + both vaes
    const cap: u64 = 30 * 1024 * 1024 * 1024;

    try testing.expect(gateEstimateBytes(0, disk_sum, 0, 0) > cap); // the bug
    try testing.expect(gateEstimateBytes(staged_peak, disk_sum, 0, 0) <= cap); // the fix

    // A media peak OUTRANKS bytes_on_disk — the whole point is that the two
    // disagree. It must not be averaged, summed or maxed with it, and it takes
    // no headroom: the KV/vision/drafter margin is a TEXT concept, the media
    // estimator carries its own transient term, and the commit
    // (`genLoadResidentBytes`) has always parked the bare peak.
    try testing.expectEqual(staged_peak, gateEstimateBytes(staged_peak, disk_sum, 0, 0));
    try testing.expectEqual(gateEstimateBytes(staged_peak, disk_sum, 0, 0), genLoadResidentBytes(staged_peak, disk_sum));

    // Non-media entries are BYTE-UNCHANGED: a zero peak means "not a media
    // model" (or a dir we could not read), and the old ladder stands.
    try testing.expectEqual(@as(u64, 1100), gateEstimateBytes(0, 1000, 0, 0));
    try testing.expectEqual(@as(u64, 0), gateEstimateBytes(0, 0, 0, 0));
    // No bytes_on_disk → the layers × hidden × 16 fallback, unchanged.
    const fallback: u64 = 32 * 4096 * 16;
    try testing.expectEqual(fallback + fallback / 10, gateEstimateBytes(0, null, 32, 4096));
}

test "a media model commits the residency the gate reserved" {
    // Secondary #1 of the issue: the gate reserved the staged peak and then
    // `markReadyLocked` committed the DIR SUM, so H3 sat in the budget at
    // 37.55 GB — 14.7 GB more than it can ever hold — and would evict a
    // genuinely-resident LLM to make room for bytes nobody was using.
    // Reserve-then-commit must read the same estimator, so the only difference
    // between them is the gate's 10% headroom.
    const staged_peak: u64 = 24_511_876_594;
    const disk_sum: u64 = 40_316_668_515;
    try testing.expectEqual(staged_peak, genLoadResidentBytes(staged_peak, disk_sum));
    // A backend with no staged plan keeps the sum (peak == sum there anyway).
    try testing.expectEqual(disk_sum, genLoadResidentBytes(0, disk_sum));
    // Neither known → 0, as before.
    try testing.expectEqual(@as(u64, 0), genLoadResidentBytes(0, 0));
}

test "a sidecar bills its loaded width, and only an in-dir one is dropped to fit" {
    const GB: u64 = 1024 * 1024 * 1024;
    // A dense bf16 assistant quantized at load: bits per weight plus a bf16
    // (scale, bias) pair per group of 64; a packed or dense-loaded one its own bytes.
    try std.testing.expectEqual(@as(u64, 32 * 9), drafterResidentBytes(32 * 32, 4));
    try std.testing.expectEqual(@as(u64, 32 * 17), drafterResidentBytes(32 * 32, 8));
    try std.testing.expectEqual(@as(u64, 1000), drafterResidentBytes(1000, 0));
    // 20 GB of weights want ~23.5 GB; a 3 GB drafter pushes that past 26 GB.
    try std.testing.expectEqual(PreflightVerdict.fits, preflightVerdict(20 * GB, 3 * GB, 30 * GB, true));
    try std.testing.expectEqual(PreflightVerdict.drop_drafter, preflightVerdict(20 * GB, 3 * GB, 25 * GB, true));
    try std.testing.expectEqual(PreflightVerdict.refuse, preflightVerdict(20 * GB, 3 * GB, 25 * GB, false));
    try std.testing.expectEqual(PreflightVerdict.refuse, preflightVerdict(20 * GB, 3 * GB, 20 * GB, true));
    try std.testing.expectEqual(PreflightVerdict.fits, preflightVerdict(20 * GB, 0, 25 * GB, true));
}

test "load preflight: a load macOS can make room for is admitted; one beside another resident model is refused" {
    const GB: u64 = 1024 * 1024 * 1024;
    const page: u64 = 16384;
    const total: u64 = 128 * GB;
    const reserve = system.osReserveBytes(total, false);
    const weights: u64 = @intFromFloat(70.13 * @as(f64, @floatFromInt(GB)));
    const pages = struct {
        fn of(gb: f64) u64 {
            return @intFromFloat(gb * @as(f64, @floatFromInt(GB / page)));
        }
    }.of;
    // A 128 GB Mac holding 36 GB of idle app memory: free 12.5, file-backed 19.4, wired 8.3, compressor 2.5 GB.
    // The base figure reads ~31.9 GB, yet the 70.13 GB pack (needs ~77.1) loads there.
    try testing.expect(memInsufficientForLoad(weights, system.computeAvailableBytes(total, pages(12.5), 0, pages(19.4), 0, pages(8.3), pages(2.5), page)));
    try testing.expect(!memInsufficientForLoad(weights, system.computeLoadAvailableBytes(total, pages(8.3), pages(2.5), page, reserve)));
    // The same pack already resident in another server (wired 77.6, compressor 9.6 GB) is refused.
    try testing.expect(memInsufficientForLoad(weights, system.computeLoadAvailableBytes(total, pages(77.6), pages(9.6), page, reserve)));
}

test "memInsufficientForLoad: headroom + unknown-query guards" {
    const GB: u64 = 1024 * 1024 * 1024;
    const MB: u64 = 1024 * 1024;
    // A 6.9 GB 4-bit model with ~10 GB available (free + speculative + the file
    // cache the OS will grant) — what a 16 GB Mac reports pre-load. Needs ~8.8 GB
    // (weights + weights/8 + 1 GB for warmup + baseline KV) → loads.
    try std.testing.expect(!memInsufficientForLoad(6900 * MB, 10 * GB));
    // Restart-into-pressure: 42 GB weights, only 44 GB free → needs ~46, refuse.
    try std.testing.expect(memInsufficientForLoad(42 * GB, 44 * GB));
    // #45 end-to-end: a prior 7 GB model resident in the anon set leaves 3 GB of
    // reclaimable classes — the guard must refuse the second 7 GB load, or warmup
    // dies in an uncatchable Metal OOM instead of this 400.
    try std.testing.expect(memInsufficientForLoad(7 * GB, 3 * GB));
    // Plenty of headroom → allow.
    try std.testing.expect(!memInsufficientForLoad(42 * GB, 86 * GB));
    // Exactly weights, no headroom → refuse.
    try std.testing.expect(memInsufficientForLoad(42 * GB, 42 * GB));
    // Unknown figures (query failed / size unknown) → never block.
    try std.testing.expect(!memInsufficientForLoad(0, 44 * GB));
    try std.testing.expect(!memInsufficientForLoad(42 * GB, 0));

    // A PROPORTIONAL margin becomes impossible at the top of the range. Our own
    // DeepSeek-V4-Flash mirror is 109.7 GB of weights and a 128 GB Mac reports
    // ~118 GB available with nothing else loaded — but weights/8 demanded 14.7
    // GB of headroom, i.e. 124.4 GB, which that machine cannot have. The guard
    // refused to load the flagship checkpoint on exactly the hardware its model
    // card names, while `--skip-mem-preflight` booted it repeatedly and served
    // 6.7K-token prefills with ~8.6 GB to spare. Headroom covers warmup
    // buffers + a baseline KV cache, and neither scales with a MoE's total
    // weights (13B active here) — so the proportional term is CAPPED.
    try std.testing.expect(!memInsufficientForLoad(109_730 * MB, 118_330 * MB));
    // Still refuses when the box genuinely cannot fit it.
    try std.testing.expect(memInsufficientForLoad(109_730 * MB, 112 * GB));
}

test "availForLoad: only a load that would be refused makes media residency let go" {
    const overrides = system.memoryOverrides();
    const saved = overrides.*;
    defer overrides.* = saved;
    overrides.load_available = 64 << 30;
    var held = @import("../../../plugins/minimax_h3/h3.zig").Resident.init(std.testing.allocator);
    held.bytes = 1000;
    held.owner = &held;
    @import("../../../plugins/minimax_h3/h3.zig").registerResident(&held);
    defer @import("../../../plugins/minimax_h3/h3.zig").unregisterResident(&held);
    var engine: @import("../../../host/media_jobs/plugin/engine.zig").Engine = undefined;
    engine.handle = &held;
    const registry = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 1, 0, null);
    defer registry.deinit();
    const video = try registry.registerStub("video", "video", 0);
    video.media_plugin = &engine;
    defer video.media_plugin = null;
    registry.noteMediaBytes(testing.io, video, 0, 1000);
    _ = availForLoad(registry, testing.io, 1); // fits anywhere: the cache stays
    try std.testing.expectEqual(@as(u64, 1000), held.bytes);
    try std.testing.expectEqual(@as(u64, 1000), video.bytes_live);
    _ = availForLoad(registry, testing.io, 1 << 50); // can never fit: the cache is released before the refusal
    try std.testing.expectEqual(@as(u64, 0), held.bytes);
    // The next job reads the set again and counts it once.
    held.bytes = 1000;
    registry.noteMediaBytes(testing.io, video, 0, 1000);
    try std.testing.expectEqual(@as(u64, 1000), video.bytes_live);
}

test "a refusal right after a two-model eviction waits for the memory to come back" {
    const GiB: u64 = 1024 * 1024 * 1024;
    var mark: model_registry_mod.UnloadMark = .{};
    mark.record(1_000, 100 * GiB);
    mark.record(1_100, 17 * GiB);
    try std.testing.expect(waitForUnload(211 * GiB, 108 * GiB, mark, 1_200));
}

test "residentModelDiskBytes: with stream_experts a pack whose plugin streams them bills its residents and slot rows" {
    if (!streamed.built) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try @import("../../../sdk/weights/streamed/mlx_pack_test.zig").writePack(dir);
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = &.{} };
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table };
    var config: model_mod.ModelConfig = .{ .num_experts = @import("../../../sdk/weights/streamed/mlx_pack_test.zig").E, .stream_experts_override = .{ .rows = 2 } };
    // A model whose load does not stream its experts would hold them all beside a bill of slot rows.
    try std.testing.expectError(error.StreamExpertsUnsupported, residentModelDiskBytes(std.testing.allocator, io, dir, &config));
    config.plugin = &binding;
    try std.testing.expectError(error.StreamExpertsUnsupported, residentModelDiskBytes(std.testing.allocator, io, dir, &config));
    binding.parsed.caps.experts_stream = true;
    const b = try streamed.Streamed.packBytes(std.testing.allocator, dir, .{ .rows = 2 }, false);
    try std.testing.expectEqual(modelDiskBytes(io, dir) - b.experts + b.slots, try residentModelDiskBytes(std.testing.allocator, io, dir, &config));
    // A plugin's adapted config names no expert count: the bank's own sizes the rows.
    config.num_experts = 0;
    config.stream_experts_override = .on;
    const on = try streamed.Streamed.packBytes(std.testing.allocator, dir, .on, false);
    try std.testing.expect(on.slots > 0);
    try std.testing.expectEqual(modelDiskBytes(io, dir) - on.experts + on.slots, try residentModelDiskBytes(std.testing.allocator, io, dir, &config));
    config.stream_experts_override = null;
    try std.testing.expectEqual(modelDiskBytes(io, dir), try residentModelDiskBytes(std.testing.allocator, io, dir, &config));
}

test "the preflight bills the MTP bind's coarse head where the load carries a head, and nothing where it does not" {
    var c: model_mod.ModelConfig = .{};
    c.vocab_size = 157_184;
    c.hidden_size = 4096;
    try std.testing.expectEqual(@as(u64, 281_673_728), mtpCoarseBytes(&c, true));
    try std.testing.expectEqual(@as(u64, 0), mtpCoarseBytes(&c, false));
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table, .parsed = .{ .spec = .{ .mtp_layout = .in_checkpoint } } };
    c.plugin = &binding;
    try std.testing.expectEqual(@as(u64, 281_673_728), mtpCoarseBytes(&c, false));
    binding.parsed.spec.mtp_layout = .none;
    try std.testing.expectEqual(@as(u64, 0), mtpCoarseBytes(&c, true));

    // A plugin declaring `Parsed.mtp_coarse_bits` is billed at that exact width; an older
    // plugin whose `Parsed.size` predates the field falls back to `DRAFT_HEAD_BITS`.
    binding.parsed.spec.mtp_layout = .in_checkpoint;
    binding.parsed.mtp_coarse_bits = 2;
    try std.testing.expectEqual(mtp_mod.rerankCoarseBytes(157_184, 4096, 2), mtpCoarseBytes(&c, false));
    binding.parsed.size = @offsetOf(abi.Parsed, "mtp_coarse_bits");
    try std.testing.expectEqual(mtp_mod.rerankCoarseBytes(157_184, 4096, mtp_mod.DRAFT_HEAD_BITS), mtpCoarseBytes(&c, false));
}

test "residentModelDiskBytes: spanned billing runs only for plugins with ModelTable.dist, leaving legacy Qwen4 on hostShare" {
    const dist = @import("../cluster/distributed.zig");
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    var dummy_weights: [1000]u8 = @splat(0);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &dummy_weights });
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try td.dir.realPath(io, &path_buf)];

    const Hooks = struct {
        fn refuseSpan(_: *const abi.PackDir, _: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
            if (span != null) return abi.Verdict.refuse(.unsupported, "legacy pipeline path");
            out.* = .{};
            return abi.Verdict.ok;
        }
        fn acceptSpan(_: *const abi.PackDir, _: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
            out.* = .{};
            if (span) |sp| out.shell.num_hidden_layers = sp.count;
            return abi.Verdict.ok;
        }
        fn noopFree(_: *abi.Parsed) callconv(.c) void {}
        fn addOverhead(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            // Spanned parse encodes `span.count` in `num_hidden_layers` (4 of 8 -> 500 + 200 = 700);
            // full parse leaves it 0 -> full shards + 200 = 1200.
            out.* = if (p.shell.num_hidden_layers == 4) shards / 2 + 200 else shards + 200;
            return abi.Verdict.ok;
        }
        fn noopServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn noopPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
    };

    const g: dist.Group = .{
        .io = io,
        .allocator = std.testing.allocator,
        .mode = .pipeline,
        .model = dir,
        .split = null,
        .size = 2,
    };
    const avail = [_]u64{ 200_000, 200_000 };

    // 1. Qwen4-like plugin: declares `resident_bytes`, has NO `ModelTable.dist`, and refuses a spanned parse.
    // Must stay on `hostShare` (1200 * 2 / 4 = 600) instead of failing with `error.DistLayerSpanMismatch`.
    const legacy_table: abi.ModelTable = .{
        .name = .of("qwen4_like"),
        .claims = undefined,
        .parse = &Hooks.refuseSpan,
        .free_parsed = &Hooks.noopFree,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = &.{ .resident_bytes = &Hooks.addOverhead },
        .dist = null,
    };
    var legacy_binding: @import("../plugin/config.zig").Binding = .{ .table = &legacy_table };
    var legacy_cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 8,
        .full_attention_interval = 4,
        .plugin = &legacy_binding,
    };
    const legacy_span = dist.pipelineHostSpanForRanks(g, &legacy_cfg, &avail) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), legacy_span.len());
    const legacy_bytes = try residentModelDiskBytesCore(
        std.testing.allocator,
        io,
        dir,
        &legacy_cfg,
        legacy_span,
        .{ .group = g, .avail = &avail },
    );
    try std.testing.expectEqual(@as(u64, 600), legacy_bytes);

    // 2. Dist-capable plugin: declares BOTH `resident_bytes` and `ModelTable.dist`.
    // Must call `spannedResidentBytes` so unsharded rank-0 overhead (200) is NOT divided by rank count (700 != 600).
    const dist_hooks: abi.DistHooks = .{ .serve = &Hooks.noopServe, .plan = &Hooks.noopPlan };
    const dist_table: abi.ModelTable = .{
        .name = .of("ergo_like"),
        .claims = undefined,
        .parse = &Hooks.acceptSpan,
        .free_parsed = &Hooks.noopFree,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = &.{ .resident_bytes = &Hooks.addOverhead },
        .dist = &dist_hooks,
    };
    var dist_binding: @import("../plugin/config.zig").Binding = .{ .table = &dist_table };
    var dist_cfg: model_mod.ModelConfig = .{
        .model_type = "ergo",
        .num_hidden_layers = 8,
        .full_attention_interval = 4,
        .plugin = &dist_binding,
    };
    const dist_span = dist.pipelineHostSpanForRanks(g, &dist_cfg, &avail) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), dist_span.len());
    const dist_bytes = try residentModelDiskBytesCore(
        std.testing.allocator,
        io,
        dir,
        &dist_cfg,
        dist_span,
        .{ .group = g, .avail = &avail },
    );
    try std.testing.expectEqual(@as(u64, 700), dist_bytes);
}
