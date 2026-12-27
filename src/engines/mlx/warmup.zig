//! engines/mlx/warmup.
//! Owns warmup.

const mlx = @import("../../mlx/ffi.zig");
const Transformer = @import("transformer.zig").Transformer;

/// Pre-fault weight pages and trigger first-touch kernel compiles before
/// the first real request so cold prefill doesn't pay 800+ms of GPU page
/// faulting (measured on Gemma 4 E4B 4-bit). Runs three forward passes:
///   1. [1, 1] decode-shape: faults embed matrix + compiles decode kernel
///   2. [1, 8] prefill-shape: compiles short-prefill kernel
/// then resets the cache so the first real request starts from clean state.
/// Idempotent — calling twice is wasted work but not incorrect.
/// `verify_rows` is the widest block a speculative round verifies, 0 on a load that leaves the sweep to its idle
/// warm-up or owes none (`warm_requests.owed`).
pub fn warmup(self: *Transformer, verify_rows: u32) !void {
    errdefer {
        self.resetCache() catch {};
        _ = mlx.mlx_clear_cache();
    }
    const dummy_id: i32 = 0; // BOS-ish placeholder; the actual id doesn't matter for warmup
    const decode_shape = [_]c_int{ 1, 1 };
    const decode_input = mlx.mlx_array_new_data(&dummy_id, &decode_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(decode_input);
    const decode_logits = try self.forward(decode_input);
    _ = mlx.mlx_array_free(decode_logits);
    // Materialize the cache update so subsequent forwards see initialized entries.
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (self.cache.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys);
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values);
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
    _ = mlx.mlx_clear_cache();

    // Reset before the prefill-shape pass so we exercise the cold-init path,
    // not the partial-cache path.
    try self.resetCache();

    // A verify-width pass, then a prompt-width one (past 16 rows the lane matmul runs 32-row blocks).
    const ids: [32]i32 = @splat(0);
    for ([_]c_int{ 8, 32 }) |width| {
        const prefill_shape = [_]c_int{ 1, width };
        const prefill_input = mlx.mlx_array_new_data(&ids, &prefill_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(prefill_input);
        const prefill_logits = try self.forward(prefill_input);
        _ = mlx.mlx_array_free(prefill_logits);
        {
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            for (self.cache.entries) |*entry| {
                if (!entry.initialized) continue;
                _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys);
                _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values);
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
        _ = mlx.mlx_clear_cache();
        try self.resetCache();
    }

    for (0..verify_rows) |i| try sweepWidth(self, @intCast(i + 1));
}

/// One width of the verify sweep: a kernel sized by its row count compiles one variant a width, so `width` rows run
/// once on a cache that already holds a prompt, as a round's does.
pub fn sweepWidth(self: *Transformer, width: u32) !void {
    errdefer {
        self.resetCache() catch {};
        _ = mlx.mlx_clear_cache();
    }
    if (width == 8 and self.cache.config.scheme == .off) {
        if (self.qwen4Trunk()) |t| {
            if (try @import("modules/call.zig").call("qwen4_warmup_dense_slots", .{t})) {
                @import("../../sdk/util/log.zig").info("[qwen4] warmed eight-slot attention (bf16 and fp32 partials)\n", .{});
            }
        }
    }
    const ids: [32]i32 = @splat(0);
    for ([_]u32{ 8, @min(width, ids.len) }) |rows| {
        const shape = [_]c_int{ 1, @intCast(rows) };
        const input = mlx.mlx_array_new_data(&ids, &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(input);
        const logits = try self.forward(input);
        defer _ = mlx.mlx_array_free(logits);
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, logits);
        for (self.cache.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys);
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values);
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
    _ = mlx.mlx_clear_cache();
    try self.resetCache();
}

// ── tests ──

const std = @import("std");
const testing = std.testing;
const abi = @import("../../abi/plugin.zig");
const KVCache = @import("kv/cache.zig").KVCache;
const plugin_driver = @import("plugin/driver.zig");
const plugin_config = @import("plugin/config.zig");

fn truncatedLazyArray(allocator: std.mem.Allocator) !mlx.mlx_array {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/tiny.safetensors", .{dir_path}, 0);
    defer allocator.free(st_path);

    {
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const vals = [_]f32{ 1, 2, 3, 4 };
        const shape = [_]c_int{4};
        const arr = mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
        defer _ = mlx.mlx_array_free(arr);
        _ = mlx.mlx_map_string_to_array_insert(map, "k", arr);
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    var loaded_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(loaded_map);
    var loaded_meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(loaded_meta);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try mlx.check(mlx.mlx_load_safetensors(&loaded_map, &loaded_meta, st_path.ptr, cpu));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_map_string_to_array_get(&out, loaded_map, "k"));
    // Truncate after opening so evaluating the lazy Load primitive fails in mlx_eval.
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.safetensors", .data = "" });
    return out;
}

test "warmup and sweepWidth stop on mlx_eval error and reset cache" {
    mlx.installErrorHandler();
    var err_buf: [512]u8 = undefined;
    defer _ = mlx.takeError(&err_buf);
    _ = mlx.takeError(&err_buf);

    const State = struct {
        cache: *KVCache,
        bad: mlx.mlx_array,
        fail_on_call: usize,
        calls: usize = 0,

        fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const st: *@This() = @ptrCast(@alignCast(mp));
            st.calls += 1;
            const zeros: [128]f32 = @splat(0);
            const sh = [_]c_int{ 1, @intCast(f.rows), 4 };
            const logits = mlx.mlx_array_new_data(&zeros, &sh, 3, .float32);
            out.logits = .{ .ctx = logits.ctx };
            if (st.calls == st.fail_on_call) {
                const one = [_]f32{1};
                const s1 = [_]c_int{1};
                _ = mlx.mlx_array_set(&st.cache.entries[0].keys, st.bad);
                _ = mlx.mlx_array_free(st.cache.entries[0].values);
                st.cache.entries[0].values = mlx.mlx_array_new_data(&one, &s1, 1, .float32);
                st.cache.entries[0].initialized = true;
            }
            return .ok;
        }
    };

    const table: abi.ModelTable = .{
        .name = .of("warmup_test"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = &State.forward,
        .cache = undefined,
        .weights = undefined,
    };
    var binding: plugin_config.Binding = .{ .table = &table };
    var xfm: Transformer = undefined;
    xfm.allocator = testing.allocator;
    xfm.config = .{ .num_hidden_layers = 1, .hidden_size = 4, .plugin = &binding };
    xfm.cache = try KVCache.init(testing.allocator, 1);
    defer xfm.cache.deinit();
    xfm.s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(xfm.s);
    xfm.ssm_entries = null;
    xfm.ssm_group = .{};
    xfm.moe_seq_offset = 0;
    xfm.capture_hidden = null;
    xfm.vision_embeddings = null;
    xfm.ane_prefill = null;
    xfm.embedding_mode = false;
    xfm.batched_kv_append_override = null;

    var state: State = .{ .cache = &xfm.cache, .bad = undefined, .fail_on_call = 1 };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = &state };
    xfm.plugin = &bound;

    // Pass 1 ([1, 1]) eval failure stops before [1, 8] and [1, 32] and resets cache state.
    {
        state.calls = 0;
        state.fail_on_call = 1;
        state.bad = try truncatedLazyArray(testing.allocator);
        defer _ = mlx.mlx_array_free(state.bad);
        try testing.expectError(error.MlxError, xfm.warmup(0));
        try testing.expectEqual(@as(usize, 1), state.calls);
        try testing.expectEqual(@as(usize, 0), xfm.moe_seq_offset);
        try testing.expect(!xfm.cache.entries[0].initialized);
        try testing.expect(mlx.takeError(&err_buf) != null);
    }

    // Pass 2 ([1, 8]) eval failure stops before [1, 32] and resets cache state.
    {
        state.calls = 0;
        state.fail_on_call = 2;
        state.bad = try truncatedLazyArray(testing.allocator);
        defer _ = mlx.mlx_array_free(state.bad);
        try testing.expectError(error.MlxError, xfm.warmup(0));
        try testing.expectEqual(@as(usize, 2), state.calls);
        try testing.expectEqual(@as(usize, 0), xfm.moe_seq_offset);
        try testing.expect(!xfm.cache.entries[0].initialized);
        try testing.expect(mlx.takeError(&err_buf) != null);
    }

    // sweepWidth first pass (rows=8) eval failure stops before the second width and resets cache.
    {
        state.calls = 0;
        state.fail_on_call = 1;
        state.bad = try truncatedLazyArray(testing.allocator);
        defer _ = mlx.mlx_array_free(state.bad);
        try testing.expectError(error.MlxError, xfm.sweepWidth(4));
        try testing.expectEqual(@as(usize, 1), state.calls);
        try testing.expectEqual(@as(usize, 0), xfm.moe_seq_offset);
        try testing.expect(!xfm.cache.entries[0].initialized);
        try testing.expect(mlx.takeError(&err_buf) != null);
    }
}
