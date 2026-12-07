//! Living Weights HTTP/SSE endpoints:
//!   POST   /v1/slide/learn       — teach a fact (streams SSE: learning, progress, learned, [DONE])
//!   GET    /v1/slide/graph       — read the learned FactGraph + pocket status
//!   DELETE /v1/slide/fact/{id}   — zero a fact's neurons in-place on disk & remove from graph

const std = @import("std");
const Conn = @import("../http/conn.zig").Conn;
const respond = @import("../http/respond.zig");
const errors = @import("../http/errors.zig");
const format = @import("format.zig");
const mlx_engine = @import("../engines/mlx.zig");
const GenRequest = @import("../gpu_thread/requests.zig").GenRequest;
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const ModelRegistry = @import("../registry/registry.zig").ModelRegistry;
const http_server = @import("../http/server.zig");
const slide_weights = @import("../../sdk/weights/slide.zig");
const pocket_io = @import("../../sdk/living/pocket_io.zig");

const Allocator = std.mem.Allocator;

pub var enabled: bool = false;
pub var graph_override: ?[]const u8 = null;

// Named request bounds for HTTP learning (widening is offline CLI-only via `mlx-serve slide init`).
pub const MAX_TEXT_BYTES: usize = 4 * 1024;
pub const MAX_QUESTIONS: usize = 16;
pub const MAX_QUESTION_BYTES: usize = 300;
pub const MAX_LAYERS: usize = 24;
pub const MAX_STEPS: usize = 60;
const autograd_transient_headroom: u64 = 2 << 30; // 2 GiB reserve on top of resident weights

var learn_mutex: std.Io.Mutex = .init;

const SseCtx = struct {
    stream: *Conn,
    gpa: Allocator,

    fn onProgress(ctx_ptr: ?*anyopaque, phase: []const u8, at: usize, of: usize, detail: []const u8) void {
        const self: *SseCtx = @ptrCast(@alignCast(ctx_ptr.?));
        var buf: [512]u8 = undefined;
        const line = std.fmt.bufPrint(
            &buf,
            "event: progress\ndata: {{\"phase\":\"{s}\",\"at\":{d},\"of\":{d},\"detail\":\"{s}\"}}\n\n",
            .{ phase, at, of, detail },
        ) catch return;
        self.stream.writeAll(line) catch {};
    }
};

const SlideJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.SlideLearnReq,
    out: *mlx_engine.SlideLearnOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *SlideJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().slide_learn_loaded(self.lm, self.req, self.out);
    }
};

fn slidePeakBytes(lm: *const LoadedModel) u64 {
    return (lm.bytes_on_disk orelse 0) + autograd_transient_headroom;
}

fn resolveModelDir(allocator: Allocator, registry: *ModelRegistry, requested: ?[]const u8) !struct { id: []u8, dir: []u8 } {
    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);

    const target_id: []const u8 = requested orelse if (registry.default_id.len > 0) registry.default_id else return error.NoModelLoaded;
    const entry = registry.entries.get(target_id) orelse return error.ModelNotFound;
    return .{
        .id = try allocator.dupe(u8, target_id),
        .dir = try allocator.dupe(u8, entry.path),
    };
}
pub fn handleLearn(
    allocator: Allocator,
    stream: *Conn,
    registry: *ModelRegistry,
    request_body: []const u8,
) !void {
    if (!enabled) {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "Living Weights is off; start server with --slide and an API key", 403);
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, request_body, .{}) catch {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "request body must be valid JSON", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "request body must be a JSON object", 400);
        return;
    }
    const obj = parsed.value.object;

    const text_v = obj.get("text") orelse {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "missing required field 'text'", 400);
        return;
    };
    if (text_v != .string or std.mem.trim(u8, text_v.string, " \t\r\n").len == 0) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'text' must be a non-empty string", 400);
        return;
    }
    if (text_v.string.len > MAX_TEXT_BYTES) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'text' exceeds MAX_TEXT_BYTES (4096)", 400);
        return;
    }
    if (obj.get("neurons") != null) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "widening is an offline CLI step only; run 'mlx-serve slide init <model-dir>' first", 400);
        return;
    }

    var questions: std.ArrayList([]const u8) = .empty;
    defer questions.deinit(allocator);
    if (obj.get("questions")) |qv| {
        if (qv != .array or qv.array.items.len > MAX_QUESTIONS) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'questions' must be an array of at most 16 strings", 400);
            return;
        }
        for (qv.array.items) |item| {
            if (item != .string or item.string.len > MAX_QUESTION_BYTES) {
                try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "each question must be a string <= 300 bytes", 400);
                return;
            }
            try questions.append(allocator, item.string);
        }
    }

    const req_model: ?[]const u8 = if (obj.get("model")) |mv| (if (mv == .string and mv.string.len > 0) mv.string else null) else null;
    var layers: usize = 10;
    if (obj.get("layers")) |lv| {
        if (lv != .integer or lv.integer < 1 or lv.integer > MAX_LAYERS) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'layers' must be an integer between 1 and 24", 400);
            return;
        }
        layers = @intCast(lv.integer);
    }
    var max_steps: usize = 36;
    if (obj.get("max_steps")) |sv| {
        if (sv != .integer or sv.integer < 1 or sv.integer > MAX_STEPS) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'max_steps' must be an integer between 1 and 60", 400);
            return;
        }
        max_steps = @intCast(sv.integer);
    }

    const resolved = resolveModelDir(allocator, registry, req_model) catch {
        try errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "no target model found in registry", 404);
        return;
    };
    defer allocator.free(resolved.id);
    defer allocator.free(resolved.dir);

    // Widening is offline CLI-only: refuse unwidened checkpoints before acquiring locks or GPU memory.
    {
        var arena_st = std.heap.ArenaAllocator.init(allocator);
        defer arena_st.deinit();
        const st = slide_weights.status(arena_st.allocator(), stream.io, resolved.dir) catch {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_checkpoint", "could not inspect target checkpoint for Living Weights", 400);
            return;
        };
        if (st.learned_neurons == null) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "pocket_not_initialized", "model pocket not initialized; run 'mlx-serve slide init <model-dir>' offline first", 400);
            return;
        }
    }

    const sch = http_server.launch().global_scheduler orelse {
        try errors.sendErrorResponse(allocator, stream, "503 Service Unavailable", "scheduler_unavailable", "inference scheduler is not running", 503);
        return;
    };

    learn_mutex.lockUncancelable(stream.io);
    defer learn_mutex.unlock(stream.io);

    // Load & pin the model via the scheduler first so admission bills its GPU memory, then lock
    // the checkpoint folder so no concurrent teacher or cold loader can touch it mid-write.
    const lm = sch.ensureLoaded(resolved.id) catch |e| {
        try errors.sendEnsureLoadedError(allocator, stream, sch, resolved.id, e);
        return;
    };
    var lm_held = true;
    defer if (lm_held) sch.release(lm);

    const lock = pocket_io.FolderLock.acquire(allocator, resolved.dir) catch |e| {
        const msg = if (e == error.FolderLocked) "another Living Weights teacher holds this checkpoint folder" else "failed to lock checkpoint folder";
        try errors.sendErrorResponse(allocator, stream, "409 Conflict", "folder_locked", msg, 409);
        return;
    };
    defer lock.release();

    try respond.sendSseHeaders(stream, "slide/learn", respond.SSE_ALLOW_HEADERS_DEFAULT);
    try stream.writeAll("event: learning\ndata: {\"status\":\"started\"}\n\n");

    var sse_ctx: SseCtx = .{ .stream = stream, .gpa = allocator };
    const req: mlx_engine.SlideLearnReq = .{
        .io = stream.io,
        .allocator = allocator,
        .model_dir = resolved.dir,
        .fact_text = text_v.string,
        .questions = questions.items,
        .graph_path = graph_override,
        .allow_auto_init = false,
        .per_fact = layers,
        .max_steps = max_steps,
        .progress_ctx = &sse_ctx,
        .progress_fn = SseCtx.onProgress,
    };
    var out: mlx_engine.SlideLearnOut = .{};
    var job: SlideJob = .{ .lm = lm, .req = &req, .out = &out };
    var gen_req: GenRequest = .{
        .ctx = &job,
        .run = SlideJob.run,
        .model = lm,
        .peak_bytes = slidePeakBytes(lm),
    };
    sch.runGeneration(&gen_req) catch |e| {
        var ebuf: [256]u8 = undefined;
        const eline = std.fmt.bufPrint(&ebuf, "event: failed\ndata: {{\"error\":\"{s}\"}}\n\ndata: [DONE]\n\n", .{@errorName(e)}) catch "event: failed\ndata: {\"error\":\"scheduler_failed\"}\n\ndata: [DONE]\n\n";
        try stream.writeAll(eline);
        return;
    };
    if (job.err_name) |err_name| {
        var ebuf: [256]u8 = undefined;
        const eline = std.fmt.bufPrint(&ebuf, "event: failed\ndata: {{\"error\":\"{s}\"}}\n\ndata: [DONE]\n\n", .{err_name}) catch "event: failed\ndata: {\"error\":\"learn_failed\"}\n\ndata: [DONE]\n\n";
        try stream.writeAll(eline);
        return;
    }
    // Release our hold and unload while still holding FolderLock so the next request cleanly reloads
    // the updated shards from disk (and no loader can race with the flush).
    if (out.saved) {
        lm_held = false;
        sch.release(lm);
        sch.unloadModel(resolved.id) catch {};
    }
    defer {
        if (out.subject.len > 0) allocator.free(out.subject);
        if (out.expected_value.len > 0) allocator.free(out.expected_value);
        if (out.message.len > 0) allocator.free(out.message);
    }

    const subj_j = try format.jsonEscape(allocator, out.subject);
    defer allocator.free(subj_j);
    const val_j = try format.jsonEscape(allocator, out.expected_value);
    defer allocator.free(val_j);
    const msg_j = try format.jsonEscape(allocator, out.message);
    defer allocator.free(msg_j);

    const payload = try std.fmt.allocPrint(
        allocator,
        "event: learned\ndata: {{\"recalled\":{},\"saved\":{},\"fact_id\":{d},\"subject\":{s},\"expected_value\":{s},\"held_passed\":{d},\"held_total\":{d},\"steady_passed\":{d},\"steady_total\":{d},\"layers_used\":{d},\"final_loss\":{d:.4},\"read_ms\":{d},\"fit_ms\":{d},\"values_ms\":{d},\"check_ms\":{d},\"save_ms\":{d},\"message\":{s}}}\n\ndata: [DONE]\n\n",
        .{
            out.recalled,
            out.saved,
            out.fact_id,
            subj_j,
            val_j,
            out.held_passed,
            out.held_total,
            out.steady_passed,
            out.steady_total,
            out.layers_used,
            out.final_loss,
            out.read_ms,
            out.fit_ms,
            out.values_ms,
            out.check_ms,
            out.save_ms,
            msg_j,
        },
    );
    defer allocator.free(payload);
    try stream.writeAll(payload);
}

pub fn handleGraph(allocator: Allocator, stream: *Conn, registry: *ModelRegistry) !void {
    const resolved = resolveModelDir(allocator, registry, null) catch {
        try respond.sendResponse(stream, "200 OK", "application/json", "{\"enabled\":false,\"facts\":[]}");
        return;
    };
    defer allocator.free(resolved.id);
    defer allocator.free(resolved.dir);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const gpath = graph_override orelse try std.fmt.allocPrint(a, "{s}/{s}", .{ resolved.dir, pocket_io.default_graph_name });
    var graph = try pocket_io.FactGraph.load(allocator, stream.io, gpath);
    defer graph.deinit(allocator);
    const body = try graph.toJson(a);
    try respond.sendResponse(stream, "200 OK", "application/json", body);
}

pub fn handleDeleteFact(
    allocator: Allocator,
    stream: *Conn,
    registry: *ModelRegistry,
    fact_id_str: []const u8,
) !void {
    if (!enabled) {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "Living Weights is off; start server with --slide and an API key", 403);
        return;
    }
    const fact_id = std.fmt.parseInt(u32, fact_id_str, 10) catch {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "fact id must be a positive integer", 400);
        return;
    };

    const resolved = resolveModelDir(allocator, registry, null) catch {
        try errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "no target model found in registry", 404);
        return;
    };
    defer allocator.free(resolved.id);
    defer allocator.free(resolved.dir);

    learn_mutex.lockUncancelable(stream.io);
    defer learn_mutex.unlock(stream.io);

    const lock = pocket_io.FolderLock.acquire(allocator, resolved.dir) catch {
        try errors.sendErrorResponse(allocator, stream, "409 Conflict", "folder_locked", "another Living Weights teacher holds this checkpoint folder", 409);
        return;
    };
    defer lock.release();

    if (http_server.launch().global_scheduler) |sch| sch.unloadModel(resolved.id) catch {};

    const gpath = graph_override orelse try std.fmt.allocPrint(allocator, "{s}/{s}", .{ resolved.dir, pocket_io.default_graph_name });
    defer if (graph_override == null) allocator.free(gpath);

    var found = false;
    if (mlx_engine.api().slide_delete_fact(allocator, stream.io, resolved.dir, gpath, fact_id, &found)) |err_name| {
        try errors.sendErrorResponse(allocator, stream, "500 Internal Server Error", "delete_failed", err_name, 500);
        return;
    }
    if (!found) {
        try errors.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "fact id not found", 404);
        return;
    }
    var buf: [96]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"deleted\":true,\"fact_id\":{d}}}", .{fact_id}) catch "{\"deleted\":true}";
    try respond.sendResponse(stream, "200 OK", "application/json", body);
}

pub fn handleUi(stream: *Conn) !void {
    try respond.sendResponse(stream, "200 OK", "text/html; charset=utf-8", slide_ui_html);
}

const slide_ui_html =
    \\<!doctype html>
    \\<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    \\<title>Living Weights — mlx-serve</title>
    \\<style>
    \\  :root{--bg:#0c0c0e;--card:#151518;--line:#26262b;--fg:#f2f2f5;--muted:#8e8e98;--accent:#e5a93c;--ok:#4caf79;--err:#e05a5a}
    \\  *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}
    \\  .wrap{max-width:1080px;margin:0 auto;padding:28px 20px}
    \\  h1{margin:0 0 6px;font-size:22px;font-weight:600;letter-spacing:-.02em}
    \\  .sub{color:var(--muted);margin:0 0 24px}
    \\  .grid{display:grid;grid-template-columns:1.1fr 1fr;gap:18px}
    \\  @media(max-width:820px){.grid{grid-template-columns:1fr}}
    \\  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
    \\  .card h2{margin:0 0 12px;font-size:15px;font-weight:600;color:var(--fg)}
    \\  input,textarea,button{font:inherit;border-radius:8px;border:1px solid var(--line);background:#0f0f12;color:var(--fg);padding:9px 11px}
    \\  textarea{width:100%;min-height:72px;resize:vertical}
    \\  .row{display:flex;gap:8px;margin-top:10px;align-items:center}
    \\  button{background:var(--fg);color:#0c0c0e;font-weight:600;cursor:pointer;border:none;padding:9px 16px}
    \\  button.ghost{background:transparent;color:var(--muted);border:1px solid var(--line);padding:4px 10px;font-size:12px}
    \\  button.ghost:hover{color:var(--err);border-color:var(--err)}
    \\  .log{margin-top:10px;font:12px/1.4 ui-monospace,monospace;color:var(--muted);white-space:pre-wrap;max-height:140px;overflow:auto}
    \\  .fact{border:1px solid var(--line);border-radius:8px;padding:11px 12px;margin-bottom:8px;display:flex;justify-content:space-between;gap:12px}
    \\  .fact b{color:var(--accent)} .meta{font-size:12px;color:var(--muted);margin-top:3px}
    \\  .tower{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:6px}
    \\  .layer{border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;display:flex;justify-content:space-between}
    \\  .layer.hot{border-color:var(--accent);background:rgba(229,169,60,.08)}
    \\</style></head><body><div class="wrap">
    \\<h1>Living Weights</h1><p class="sub">Persistent MoE shared-expert pocket memory in mlx-serve</p>
    \\<div class="grid">
    \\  <div class="card"><h2>Teach Facts</h2>
    \\    <textarea id="txt" placeholder="Enter one or more sentences (e.g. Our warehouse robot is called Pebble.)"></textarea>
    \\    <div class="row"><input id="key" type="password" placeholder="API key" style="flex:1"><button onclick="teach()">Learn</button></div>
    \\    <div id="log" class="log">Ready.</div>
    \\  </div>
    \\  <div class="card"><h2>Layer Tower</h2><div id="tower" class="tower"></div></div>
    \\</div>
    \\<div class="card" style="margin-top:18px"><h2>Learned Fact Graph (<span id="cnt">0</span>)</h2><div id="facts"></div></div>
    \\</div><script>
    \\const K=()=>document.getElementById('key').value.trim();
    \\async function refresh(){
    \\  const h=K()?{Authorization:'Bearer '+K()}:{};
    \\  const r=await fetch('/v1/slide/graph',{headers:h}); if(!r.ok)return;
    \\  const g=await r.json(); const facts=g.facts||[];
    \\  document.getElementById('cnt').textContent=facts.length;
    \\  const counts={}; facts.forEach(f=>(f.placements||[]).forEach(p=>counts[p.layer]=(counts[p.layer]||0)+1));
    \\  const layers=Object.keys(counts).map(Number).sort((a,b)=>a-b);
    \\  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    \\  document.getElementById('tower').innerHTML=layers.length?layers.map(l=>`<div class="layer hot"><span>L${l}</span><b>${counts[l]}</b></div>`).join(''):'<span class="meta">No active pocket neurons yet.</span>';
    \\  document.getElementById('facts').innerHTML=facts.length?facts.map(f=>`<div class="fact"><div><div>${esc(f.text)}</div><div class="meta">#${f.id} · <b>${esc(f.expected_value||f.subject)}</b> · ${(f.placements||[]).length} neurons</div></div><button class="ghost" onclick="del(${f.id})">Delete</button></div>`).join(''):'<span class="meta">No facts learned yet.</span>';
    \\}
    \\async function teach(){
    \\  const text=document.getElementById('txt').value.trim(); if(!text)return;
    \\  const log=document.getElementById('log'); log.textContent='Starting lesson...\n';
    \\  const res=await fetch('/v1/slide/learn',{method:'POST',headers:{'Content-Type':'application/json',...(K()?{Authorization:'Bearer '+K()}:{})},body:JSON.stringify({text})});
    \\  const rd=res.body.getReader(), dec=new TextDecoder();
    \\  while(true){const {done,value}=await rd.read(); if(done)break; log.textContent+=dec.decode(value); log.scrollTop=log.scrollHeight;}
    \\  refresh();
    \\}
    \\async function del(id){
    \\  await fetch('/v1/slide/fact/'+id,{method:'DELETE',headers:K()?{Authorization:'Bearer '+K()}:{}});
    \\  refresh();
    \\}
    \\refresh();
    \\</script></body></html>
;
