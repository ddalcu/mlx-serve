#!/usr/bin/env node
// gen.mjs: generate game and film assets on a local mlx-serve and post-process them.
// Node 18+, no dependencies. `node gen.mjs help` for usage.
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, realpathSync, rmSync, writeFileSync, writeSync } from "node:fs";
import { basename, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync, inflateSync } from "node:zlib";

export const BASE = (process.env.MLX_SERVE_URL || "http://127.0.0.1:11234").replace(/\/+$/, "");
export const AUTH = process.env.MLX_SERVE_API_KEY ? { authorization: `Bearer ${process.env.MLX_SERVE_API_KEY}` } : {};

const HELP = `gen.mjs: mlx-serve asset generator and post-processor (server: ${BASE}, env MLX_SERVE_URL)

Generate (picks the model by capability from /v1/models; --model <id> overrides):
  node gen.mjs image "<prompt>" -o roof.png [--size 1024x1024] [--seed 7] [--tile] [--maps] [--cutout]
  node gen.mjs image "<prompt>" -o dawn.png --source room.png [--source-strength 0.6]
                                    -> a variation of room.png: same composition, what the prompt changes
  node gen.mjs video "<prompt>" -o clip.mp4 [--first-frame shot.png] [--last-frame end.png]
                     [--size 1312x736] [--frames 124] [--steps 4] [--turbo] [--seed 42]
                                    -> an mp4 with the model's own sound (needs ffmpeg, or set FFMPEG);
                                       124 frames = 5 s at 24 fps; sizes are multiples of 32
  node gen.mjs speech "<text>" -o line.wav [--voice af_heart]
  node gen.mjs music "<prompt>" -o theme.wav [--lyrics lyrics.txt] [--duration 90]
  node gen.mjs sound "<prompt>" -o door.wav [--duration 2]
  node gen.mjs 3d "<object prompt>" -o lantern.glb [--height 1.6] [--max-tris 8000] [--max-texture 2048] [--quantize] [--vehicle] [--roughness-scale 0.5 --clearcoat 0.6] [--resolution 512]
  node gen.mjs 3d ref.png -o lantern.glb          (from an image of one object)
                                    -> Idol is the default 3D model: without it the command stops and says how to download it;
                                       --model <id> names another (TRELLIS.2 for a textured mesh with a triangle budget)
  node gen.mjs batch assets.json [--force] [--keep-loaded]
  node gen.mjs models

Post-process (PNG and GLB in, PNG and GLB out; no server needed):
  node gen.mjs maps albedo.png [--strength 2] [--roughness 0.75]  -> albedo_normal/_roughness/_ao.png
  node gen.mjs tile in.png -o out.png [--band 0.25]                -> seamless when repeated
  node gen.mjs cutout in.png -o out.png [--tolerance 40] [--trim] [--holes]
                                    -> plain background made transparent (--holes: enclosed pockets too)
  node gen.mjs glb in.glb -o out.glb [--height 1.6 | --size 2] [--max-tris 8000] [--max-texture 2048] [--quantize] [--vehicle]
                                    -> pivot at the base centre, scaled to metres, fewer triangles (a mesh whose UV seams are
                                       fixed stops short of the target), unused vertices dropped so the file shrinks
                                       --max-texture 2048: every texture shrunk to at most that many pixels on its long side
                                       --quantize: 16-bit positions, 8-bit normals, 16-bit UVs (KHR_mesh_quantization: three.js,
                                       Blender, Godot 4 and glTFast read it); halves the vertex data
                                       --vehicle: a car turned so its length runs along Z, nose at +Z for most cars (its nose is judged by the lower end; Pixal3D builds it at the photo's angle)

batch file:
  {"out": "public/assets", "jobs": [
    {"type": "image", "id": "roof_tiles", "prompt": "...", "tile": true, "maps": true},
    {"type": "image", "id": "maple_leaves", "prompt": "a cluster of red maple leaves, flat, plain white background", "cutout": true, "holes": true},
    {"type": "speech", "id": "narration", "input": "..."},
    {"type": "music", "id": "theme", "prompt": "...", "lyrics": "[verse]\\n..."},
    {"type": "sound", "id": "door", "prompt": "...", "duration_seconds": 2},
    {"type": "3d", "id": "stone_lantern", "prompt": "a granite Japanese stone lantern", "height_m": 1.6, "max_tris": 8000},
    {"type": "image", "id": "room_dawn", "prompt": "the same room at dawn", "source": "room.png", "source_strength": 0.6},
    {"type": "video", "id": "storm", "prompt": "...", "first_frame": "storm.png", "width": 1312, "height": 736, "num_frames": 124, "turbo": true}]}
  Paths in jobs (source, first_frame, image_file) are relative to where gen.mjs runs. Jobs run one at a time. Other job fields go to the endpoint as is (steps, voice, lyrics, ...).
  Writes <out>/<id>.png|wav|glb plus <out>/manifest.json; a job whose spec and model did not
  change is skipped (--force regenerates). One media model is loaded at a time: the previous one is
  unloaded before the next kind loads, and the last one at the end (--keep-loaded keeps it).`;

// ---------- server ----------

const ENDPOINT = {
  image: "/v1/images/generations",
  speech: "/v1/audio/speech",
  music: "/v1/audio/music-generations",
  sound: "/v1/audio/sound-generations",
  "3d": "/v1/3d/generations",
  video: "/v1/video/generations",
};
const has = (m, c) => (m.capabilities || []).includes(c);
const WANTS = {
  image: (m) => has(m, "image") && !has(m, "3d"),
  speech: (m) => has(m, "audio") && !has(m, "music") && !has(m, "sound"),
  music: (m) => has(m, "music"),
  sound: (m) => has(m, "sound"),
  "3d": (m) => has(m, "3d"),
  video: (m) => has(m, "video"),
};
// Several models qualify: a clip is cut in from a still, which is MiniMax-H3's first-frame pack (REF2VA takes no frame).
const PREFER = { video: /fl2va/i, "3d": /idol/i };
// A kind whose preferred model is its DEFAULT: when it is not installed the user is told to download it, never handed another
// model unasked (Idol needs about 6 GB of GPU memory beside the chat model, a mesh model 22 GB or more).
const MISSING = {
  "3d": "Idol, the default 3D model, is not installed: download it in the MLX Core app (Models > Media > 3D, about 3 GB), "
    + "or run `mlx-serve pull ddalcu/Idol-MLX-Serve-8bit` and POST /v1/models/rescan; --model <id> picks another 3D model",
};

let modelList = null;
export async function listModels() {
  if (modelList) return modelList;
  const res = await fetch(BASE + "/v1/models", { headers: AUTH }).catch((e) => {
    throw new Error(`mlx-serve is not reachable at ${BASE} (${e.cause?.code || e.message}); start it or set MLX_SERVE_URL`);
  });
  if (!res.ok) throw new Error(`GET /v1/models: HTTP ${res.status}`);
  return (modelList = (await res.json()).data || []);
}

/** A local model that is already loaded wins, then a local one, then a LAN peer's; `prefer` (a RegExp on the id) first. */
export async function pickModel(kind, explicit, prefer = PREFER[kind]) {
  if (explicit) return explicit;
  const rank = (m) => (m.state === "ready" ? 0 : m.state === "remote" ? 2 : 1);
  const found = (await listModels()).filter(WANTS[kind]).sort((a, b) => rank(a) - rank(b));
  const preferred = prefer && found.find((m) => prefer.test(m.id));
  if (!preferred && MISSING[kind]) throw new Error(MISSING[kind] + (found.length ? ` (installed: ${found.map((m) => m.id).join(", ")})` : ""));
  if (!found.length) throw new Error(`no model with the ${kind} capability: download one in the MLX Core app (Models)`);
  return (preferred || found[0]).id;
}

/** POST a streamed media job; returns the SSE `complete` event. */
export async function generate(kind, body) {
  const res = await fetch(BASE + ENDPOINT[kind], {
    method: "POST",
    headers: { "content-type": "application/json", ...AUTH },
    body: JSON.stringify({ ...body, stream: true }),
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try { msg = JSON.parse(text).error?.message ?? text; } catch {}
    throw new Error(`${kind}: HTTP ${res.status}: ${msg}`);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  const t0 = Date.now();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error(`${kind}: stream ended without a result`);
    buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
      if (!data || data === "[DONE]") continue;
      const ev = JSON.parse(data);
      if (ev.type === "progress") {
        const step = ev.total ? `${ev.step}/${ev.total}` : `${ev.step ?? ""}`;
        process.stderr.write(`\r  ${kind} ${ev.stage ?? ""} ${step}  ${((Date.now() - t0) / 1000).toFixed(0)}s   `);
      } else if (ev.type === "error") {
        throw new Error(`${kind}: ${ev.message}`);
      } else if (ev.type === "complete") {
        process.stderr.write("\n");
        return ev;
      }
    }
  }
}

/** A video job's `complete` event is one JSON line with hundreds of MB of base64 RGB in `data`: stream that
 * field to a raw file instead of holding it as a string, then mux frames + audio into an mp4 with ffmpeg. */
async function generateVideo(body, file) {
  const res = await fetch(BASE + ENDPOINT.video, {
    method: "POST",
    headers: { "content-type": "application/json", ...AUTH },
    body: JSON.stringify({ ...body, stream: true }),
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try { msg = JSON.parse(text).error?.message ?? text; } catch {}
    throw new Error(`video: HTTP ${res.status}: ${msg}`);
  }
  const rgb = file + ".rgb", pcm = file + ".pcm";
  const fd = openSync(rgb, "w");
  const reader = res.body.getReader();
  const t0 = Date.now();
  let buf = Buffer.alloc(0), head = null, tail = null, carry = "", inData = false, ev = null; // tail: Buffer[] after "data"
  const event = (block) => {
    const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
    if (!data || data === "[DONE]") return;
    const e = JSON.parse(data);
    if (e.type === "progress") {
      const step = e.total ? `${e.step}/${e.total}` : `${e.step ?? ""}`;
      process.stderr.write(`\r  video ${e.stage ?? ""} ${step}  ${((Date.now() - t0) / 1000).toFixed(0)}s   `);
    } else if (e.type === "error") throw new Error(`video: ${e.message}`);
    else if (e.type === "complete") ev = e;
  };
  const writeB64 = (s) => {
    s = carry + s.replace(/\\/g, "");
    const n = s.length - (s.length % 4);
    if (n) writeSync(fd, Buffer.from(s.slice(0, n), "base64"));
    carry = s.slice(n);
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      if (inData) {
        const q = chunk.indexOf(0x22);
        if (q < 0) { writeB64(chunk.toString("latin1")); continue; }
        writeB64(chunk.subarray(0, q).toString("latin1"));
        inData = false;
        tail = [chunk.subarray(q + 1)];
        continue;
      }
      if (tail) { tail.push(chunk); continue; }
      buf = Buffer.concat([buf, chunk]);
      for (;;) {
        const i = buf.indexOf("\n\n");
        if (i >= 0) { event(buf.subarray(0, i).toString("utf8").replace(/\r/g, "")); buf = buf.subarray(i + 2); continue; }
        // a block this big is the result: stream its "data" string straight to disk
        const m = buf.length > (1 << 20) ? /"data"\s*:\s*"/.exec(buf.toString("latin1")) : null;
        if (m) {
          head = buf.subarray(0, m.index).toString("utf8");
          const rest = buf.subarray(m.index + m[0].length);
          buf = Buffer.alloc(0);
          const q = rest.indexOf(0x22);
          if (q < 0) { inData = true; writeB64(rest.toString("latin1")); }
          else { writeB64(rest.subarray(0, q).toString("latin1")); tail = [rest.subarray(q + 1)]; }
        }
        break;
      }
    }
  } catch (e) {
    rmSync(rgb, { force: true });
    throw e;
  } finally {
    closeSync(fd);
  }
  if (head !== null) {
    const json = head.slice(head.indexOf("{")) + '"data":""' + Buffer.concat(tail || []).toString("utf8").split("\n\n")[0];
    ev = JSON.parse(json);
  } else if (ev?.data) {
    writeFileSync(rgb, Buffer.from(ev.data, "base64"));
  }
  process.stderr.write("\n");
  if (!ev) { rmSync(rgb, { force: true }); throw new Error("video: stream ended without a result"); }
  const args = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${ev.width}x${ev.height}`, "-r", String(ev.fps || 24), "-i", rgb];
  if (ev.audio_data) {
    writeFileSync(pcm, Buffer.from(ev.audio_data, "base64"));
    args.push("-f", "s16le", "-ar", String(ev.audio_sample_rate), "-ac", String(ev.audio_channels || 2), "-i", pcm);
  }
  args.push("-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p");
  if (ev.audio_data) args.push("-c:a", "aac", "-b:a", "256k");
  const ff = runFfmpeg(process.env.FFMPEG || "ffmpeg", [...args, file]);
  if (ff.error || ff.status !== 0) {
    throw new Error(`video: ffmpeg could not mux ${rgb} (${ff.error?.message || ff.stderr.trim()}); install ffmpeg or set FFMPEG`);
  }
  rmSync(rgb, { force: true });
  rmSync(pcm, { force: true });
  console.error(`  ${ev.frames} frames ${ev.width}x${ev.height} at ${ev.fps} fps${ev.audio_data ? " with sound" : ""}`);
}

/** Run an ffmpeg; a bundled one (Remotion's) finds its libraries next to itself. */
export function runFfmpeg(bin, args) {
  const env = bin.includes("/") ? { ...process.env, DYLD_LIBRARY_PATH: dirname(bin), LD_LIBRARY_PATH: dirname(bin) } : process.env;
  return spawnSync(bin, args, { encoding: "utf8", env, maxBuffer: 1 << 26 });
}

/** The file bytes inside a `complete` event: images carry `data[0].b64_json`, the rest `data`. */
function payload(kind, ev) {
  const b64 = kind === "image" ? ev.data?.[0]?.b64_json : ev.data;
  if (typeof b64 !== "string") throw new Error(`${kind}: the complete event carried no data`);
  return Buffer.from(b64, "base64");
}

// One GPU shared with the chat model the agent runs on: a second media model resident beside the
// first and a big chat model pushed Metal past its limit mid-job, so one media model at a time.
let resident = null;
async function use(model) {
  if (resident && resident !== model) await unload(resident);
  resident = model;
  return model;
}

export async function unload(model) {
  await fetch(BASE + "/v1/unload-model", {
    method: "POST",
    headers: { "content-type": "application/json", ...AUTH },
    body: JSON.stringify({ model }),
  }).catch(() => {});
}

// ---------- jobs ----------

// Job fields that steer this script; everything else is forwarded to the endpoint.
const LOCAL = new Set(["type", "id", "file", "model", "tile", "maps", "cutout", "trim", "holes", "tolerance", "band",
  "strength", "roughness", "height_m", "size_m", "max_tris", "max_texture", "quantize", "vehicle", "image_file", "ref_prompt",
  "source", "source_strength", "source_mode", "first_frame", "last_frame"]);

const REF_SUFFIX = ", a single object, centered, whole object in frame, three-quarter view, plain white background, soft even studio light, no shadow";

async function runJob(job, out) {
  const kind = job.type;
  if (!ENDPOINT[kind]) throw new Error(`job ${job.id}: unknown type "${kind}" (image, speech, music, sound, 3d, video)`);
  const model = await pickModel(kind, job.model);
  const ext = { image: ".png", speech: ".wav", music: ".wav", sound: ".wav", "3d": ".glb", video: ".mp4" }[kind];
  const file = job.file || join(out, job.id + ext);
  mkdirSync(dirname(file), { recursive: true });
  const body = { model };
  for (const [k, v] of Object.entries(job)) if (!LOCAL.has(k)) body[k] = v;
  const files = { main: file };
  console.error(`- ${job.id} (${kind}, ${model})`);

  if (kind === "3d") {
    let ref = job.image_file;
    if (!ref) {
      const imageModel = await use(await pickModel("image"));
      ref = file.replace(/\.glb$/, "") + "_ref.png";
      const ev = await generate("image", { model: imageModel, prompt: (job.ref_prompt || job.prompt) + REF_SUFFIX, seed: job.seed ?? 42 });
      writeFileSync(ref, payload("image", ev));
      files.ref = ref;
    }
    delete body.prompt;
    body.image = subjectCutout(readFileSync(ref)).toString("base64");
    body.texture ??= true;
    // TRELLIS.2 and Pixal3D unwrap and bake the mesh they keep: a small target here is much faster than cutting a 300k-face unwrap down afterwards.
    if (job.max_tris) body.decimation_target ??= Math.min(300000, Math.max(10000, job.max_tris * 3));
    await use(model);
    let glb = payload("3d", await generate("3d", body));
    if (job.height_m || job.size_m || job.max_tris || job.max_texture || job.quantize || job.vehicle)
      glb = fixGlb(glb, { height: job.height_m, size: job.size_m, maxTris: job.max_tris, maxTexture: job.max_texture, quantize: job.quantize, vehicle: job.vehicle });
    writeFileSync(file, glb);
    return { model, files };
  }

  await use(model);
  if (kind === "video") {
    // the server's defaults are tiny test sizes; a film wants 16:9 and about five seconds (MiniMax-H3's 17k+5 ladder)
    body.width ??= 1312;
    body.height ??= 736;
    body.num_frames ??= 124;
    if (job.first_frame) body.first_frame_image = readFileSync(job.first_frame).toString("base64");
    if (job.last_frame) body.last_frame_image = readFileSync(job.last_frame).toString("base64");
    await generateVideo(body, file);
    return { model, files };
  }
  if (kind === "image" && job.source) {
    body.image = readFileSync(job.source).toString("base64");
    body.mode = job.source_mode || "variation";
    if (body.mode === "variation") body.strength = job.source_strength ?? 0.6;
  }

  const bytes = payload(kind, await generate(kind, body));
  if (kind !== "image") {
    writeFileSync(file, bytes);
    return { model, files };
  }
  let img = decodePng(bytes);
  if (job.tile) img = makeTileable(img, job.band);
  if (job.cutout) img = cutout(img, { tolerance: job.tolerance, trim: job.trim, holes: job.holes });
  writeFileSync(file, encodePng(img));
  if (job.maps) Object.assign(files, writeMaps(img, file, { strength: job.strength, roughness: job.roughness }));
  return { model, files };
}

async function runBatch(specFile, opts) {
  const spec = JSON.parse(readFileSync(specFile, "utf8"));
  const out = resolve(dirname(specFile), spec.out || "assets");
  const manifestFile = join(out, "manifest.json");
  const manifest = existsSync(manifestFile) ? JSON.parse(readFileSync(manifestFile, "utf8")) : { assets: {} };
  manifest.generated_by = "mlx-serve gen.mjs";
  let failed = 0;
  // Every job's model is settled before the first job runs: a missing one (Idol, say) stops the batch before it spends minutes.
  const models = [];
  for (const job of spec.jobs || []) {
    if (!job.id || !job.type) throw new Error(`every job needs "id" and "type": ${JSON.stringify(job)}`);
    models.push(await pickModel(job.type, job.model));
  }
  for (const [i, job] of (spec.jobs || []).entries()) {
    const model = models[i];
    const hash = createHash("sha256").update(JSON.stringify({ job, model })).digest("hex").slice(0, 16);
    const prev = manifest.assets[job.id];
    if (!opts.force && prev?.hash === hash && Object.values(prev.files).every((f) => existsSync(join(out, f)))) {
      console.error(`- ${job.id}: unchanged, skipped`);
      continue;
    }
    try {
      const r = await runJob({ ...job, model }, out);
      const files = Object.fromEntries(Object.entries(r.files).map(([k, f]) => [k, f.startsWith(out) ? f.slice(out.length + 1) : f]));
      manifest.assets[job.id] = { type: job.type, files, model: r.model, prompt: job.prompt ?? job.input, seed: job.seed, hash };
      writeFileSync(manifestFile, JSON.stringify(manifest, null, 2) + "\n");
    } catch (e) {
      failed++;
      console.error(`  FAILED ${job.id}: ${e.message}`);
    }
  }
  if (!opts.keepLoaded && resident) await unload(resident);
  console.error(`${(spec.jobs || []).length - failed}/${(spec.jobs || []).length} jobs ok; manifest: ${manifestFile}`);
  if (failed) process.exitCode = 1;
}

// ---------- PNG (8-bit, non-interlaced) ----------

const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
function crc32(buf) {
  let c = -1;
  for (const b of buf) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

/** RGBA image {w, h, data: Uint8Array}. */
export function decodePng(buf) {
  if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error("not a PNG (convert JPEG/WebP to PNG first)");
  let pos = 8, w = 0, h = 0, depth = 0, ctype = 0, interlace = 0, palette = null, trns = null;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos), type = buf.toString("ascii", pos + 4, pos + 8), d = buf.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") { w = d.readUInt32BE(0); h = d.readUInt32BE(4); depth = d[8]; ctype = d[9]; interlace = d[12]; }
    else if (type === "PLTE") palette = d;
    else if (type === "tRNS") trns = d;
    else if (type === "IDAT") idat.push(d);
    else if (type === "IEND") break;
    pos += 12 + len;
  }
  if (depth !== 8 || interlace) throw new Error("only 8-bit, non-interlaced PNGs are supported");
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ctype];
  const raw = inflateSync(Buffer.concat(idat)), stride = w * ch, px = new Uint8Array(stride * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, row = y * stride, up = row - stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? px[row + x - ch] : 0, b = y ? px[up + x] : 0, c = x >= ch && y ? px[up + x - ch] : 0;
      let v = raw[src + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      px[row + x] = v;
    }
  }
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const s = i * ch;
    if (ctype === 6) data.set(px.subarray(s, s + 4), i * 4);
    else if (ctype === 2) { data.set(px.subarray(s, s + 3), i * 4); data[i * 4 + 3] = 255; }
    else if (ctype === 3) { const p = px[s]; data.set(palette.subarray(p * 3, p * 3 + 3), i * 4); data[i * 4 + 3] = trns && p < trns.length ? trns[p] : 255; }
    else { data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = px[s]; data[i * 4 + 3] = ctype === 4 ? px[s + 1] : 255; }
  }
  return { w, h, data };
}

/** RGBA 8-bit pixels -> PNG bytes; `rgb` drops the alpha channel (for an image that is opaque everywhere). */
export function encodePng({ w, h, data }, { rgb = false } = {}) {
  const ch = rgb ? 3 : 4, raw = Buffer.alloc((w * ch + 1) * h);
  for (let y = 0; y < h; y++) {
    const row = y * (w * ch + 1) + 1;
    if (!rgb) raw.set(data.subarray(y * w * 4, (y + 1) * w * 4), row);
    else for (let x = 0; x < w; x++) raw.set(data.subarray((y * w + x) * 4, (y * w + x) * 4 + 3), row + x * 3);
  }
  const chunk = (type, d) => {
    const head = Buffer.alloc(8);
    head.writeUInt32BE(d.length, 0);
    head.write(type, 4, "ascii");
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), d])), 0);
    return Buffer.concat([head, d, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr.set([8, rgb ? 2 : 6, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw, { level: 9 })), chunk("IEND", Buffer.alloc(0))]);
}

// ---------- image post-processing ----------

const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const luma = ({ w, h, data }) => Float32Array.from({ length: w * h }, (_, i) => (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255);

/** Separable box blur with wrap-around edges, run twice (close to a Gaussian). */
function blur(src, w, h, r) {
  let a = src, b = new Float32Array(src.length);
  for (let pass = 0; pass < 4; pass++) {
    const horiz = pass % 2 === 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = -r; k <= r; k++) s += horiz ? a[y * w + ((x + k + w) % w)] : a[((y + k + h) % h) * w + x];
      b[y * w + x] = s / (2 * r + 1);
    }
    [a, b] = [b, new Float32Array(src.length)];
  }
  return a;
}

/** Normal (OpenGL/three.js convention, green up), roughness and ambient-occlusion maps from an albedo. */
function writeMaps(img, file, { strength = 2, roughness = 0.75 } = {}) {
  const { w, h } = img, L = luma(img), H = blur(L, w, h, 1), cav = blur(H, w, h, Math.max(2, Math.round(w / 128)));
  let mean = 0;
  for (const v of L) mean += v;
  mean /= L.length;
  let sd = 0;
  for (const v of L) sd += (v - mean) ** 2;
  sd = Math.max(0.05, Math.sqrt(sd / L.length));
  const at = (x, y) => H[((y + h) % h) * w + ((x + w) % w)];
  const nrm = new Uint8Array(w * h * 4), rough = new Uint8Array(w * h * 4), ao = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1);
    const gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1);
    let nx = -gx * strength, ny = gy * strength, nz = 1;
    const len = Math.hypot(nx, ny, nz);
    const i = y * w + x, o = i * 4;
    nrm.set([(nx / len) * 127.5 + 127.5, (ny / len) * 127.5 + 127.5, (nz / len) * 127.5 + 127.5, 255], o);
    const r = Math.min(1, Math.max(0.05, roughness + 0.15 * (mean - L[i]) / sd)) * 255;
    rough.set([r, r, r, 255], o);
    const a = Math.min(1, Math.max(0, 1 - 4 * Math.max(0, cav[i] - H[i]))) * 255;
    ao.set([a, a, a, 255], o);
  }
  const stem = file.replace(/\.png$/i, "");
  const files = { normal: stem + "_normal.png", roughness: stem + "_roughness.png", ao: stem + "_ao.png" };
  writeFileSync(files.normal, encodePng({ w, h, data: nrm }));
  writeFileSync(files.roughness, encodePng({ w, h, data: rough }));
  writeFileSync(files.ao, encodePng({ w, h, data: ao }));
  return files;
}

/** Seamless when repeated: blend a half-offset copy in near each edge, one axis at a time,
 *  so each copy's own seam sits where the other is fully weighted. */
function makeTileable({ w, h, data }, band = 0.25) {
  const pass = (src, horiz) => {
    const out = new Uint8Array(src.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const t = horiz ? smoothstep(0, band * w, Math.min(x, w - 1 - x)) : smoothstep(0, band * h, Math.min(y, h - 1 - y));
      const sx = horiz ? (x + (w >> 1)) % w : x, sy = horiz ? y : (y + (h >> 1)) % h;
      for (let c = 0; c < 4; c++) out[(y * w + x) * 4 + c] = src[(y * w + x) * 4 + c] * t + src[(sy * w + sx) * 4 + c] * (1 - t);
    }
    return out;
  };
  return { w, h, data: pass(pass(data, true), false) };
}

/** Plain background to alpha: flood-fill from the border over pixels near the border colour
 *  (`holes`: enclosed pockets of it too), soften a two-pixel rim and pull the background colour out of it. */
// TRELLIS.2 and Pixal3D read the alpha as the subject and Hunyuan3D composites it on white itself, so every 3D
// backend gets a cutout. Anything that is not a PNG, or already has transparency, is the caller's own and goes as is.
function subjectCutout(file) {
  if (file.readUInt32BE(0) !== 0x89504e47) return file;
  let img;
  try { img = decodePng(file); } catch { return file; } // 16-bit and interlaced PNGs go as they are
  for (let i = 3; i < img.data.length; i += 4) if (img.data[i] < 255) return file;
  const cut = cutout(img);
  // A subject as pale as its background floods away with it: send the photo, not an empty cutout.
  let kept = 0;
  for (let i = 3; i < cut.data.length; i += 4) if (cut.data[i] > 127) kept++;
  return kept * 200 < cut.w * cut.h ? file : encodePng(cut);
}

function cutout({ w, h, data }, { tolerance = 40, trim = false, holes = false } = {}) {
  const border = [];
  for (let x = 0; x < w; x++) border.push(x, (h - 1) * w + x);
  for (let y = 0; y < h; y++) border.push(y * w, y * w + w - 1);
  const bg = [0, 1, 2].map((c) => { const v = border.map((i) => data[i * 4 + c]).sort((a, b) => a - b); return v[v.length >> 1]; });
  const dist = (i) => Math.max(Math.abs(data[i * 4] - bg[0]), Math.abs(data[i * 4 + 1] - bg[1]), Math.abs(data[i * 4 + 2] - bg[2]));
  const isBg = new Uint8Array(w * h), stack = border.filter((i) => dist(i) < tolerance);
  for (const i of stack) isBg[i] = 1;
  while (stack.length) {
    const i = stack.pop(), x = i % w, y = (i / w) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) {
      if (j >= 0 && !isBg[j] && dist(j) < tolerance) { isBg[j] = 1; stack.push(j); }
    }
  }
  // Pockets of background enclosed by the object (between leaves, through a window); off by default
  // because a white object would lose its own white.
  if (holes) for (let i = 0; i < w * h; i++) if (dist(i) < tolerance) isBg[i] = 1;
  const out = new Uint8Array(data);
  const nearBg = (x, y) => { for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && yy >= 0 && xx < w && yy < h && isBg[yy * w + xx]) return true; } return false; };
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, o = i * 4;
    let a = 1;
    if (isBg[i]) a = 0;
    else if (nearBg(x, y)) a = smoothstep(tolerance * 0.5, tolerance * 2, dist(i));
    if (a > 0 && a < 1) for (let c = 0; c < 3; c++) out[o + c] = Math.min(255, Math.max(0, (data[o + c] - bg[c] * (1 - a)) / a));
    out[o + 3] = Math.round(a * data[o + 3]);
    if (out[o + 3] > 8) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  }
  if (!trim || x1 < 0) return { w, h, data: out };
  x0 = Math.max(0, x0 - 2); y0 = Math.max(0, y0 - 2); x1 = Math.min(w - 1, x1 + 2); y1 = Math.min(h - 1, y1 + 2);
  const tw = x1 - x0 + 1, th = y1 - y0 + 1, cropped = new Uint8Array(tw * th * 4);
  for (let y = 0; y < th; y++) cropped.set(out.subarray(((y + y0) * w + x0) * 4, ((y + y0) * w + x1 + 1) * 4), y * tw * 4);
  return { w: tw, h: th, data: cropped };
}

// ---------- GLB ----------

export function parseGlb(buf) {
  if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error("not a GLB file");
  let pos = 12, json = null, bin = Buffer.alloc(0);
  while (pos < buf.length) {
    const len = buf.readUInt32LE(pos), type = buf.readUInt32LE(pos + 4);
    if (type === 0x4e4f534a) json = JSON.parse(buf.toString("utf8", pos + 8, pos + 8 + len));
    else if (type === 0x004e4942) bin = buf.subarray(pos + 8, pos + 8 + len);
    pos += 8 + len;
  }
  return { json, bin };
}

export function writeGlb(json, bin) {
  const pad = (b, fill) => Buffer.concat([b, Buffer.alloc((4 - (b.length % 4)) % 4, fill)]);
  const j = pad(Buffer.from(JSON.stringify(json)), 0x20), b = pad(bin, 0);
  const head = Buffer.alloc(12), jh = Buffer.alloc(8), bh = Buffer.alloc(8);
  head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(12 + 8 + j.length + 8 + b.length, 8);
  jh.writeUInt32LE(j.length, 0); jh.writeUInt32LE(0x4e4f534a, 4);
  bh.writeUInt32LE(b.length, 0); bh.writeUInt32LE(0x004e4942, 4);
  return Buffer.concat([head, jh, j, bh, b]);
}

const WIDTH = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
const COMPONENT = { 5120: ["readInt8", 1], 5121: ["readUInt8", 1], 5122: ["readInt16LE", 2], 5123: ["readUInt16LE", 2], 5125: ["readUInt32LE", 4], 5126: ["readFloatLE", 4] };

/** An accessor's elements as plain numbers (a normalized one as its stored integers), honouring byteStride. */
export function readAccessor(json, bin, index) {
  const acc = json.accessors[index], view = json.bufferViews[acc.bufferView];
  const n = WIDTH[acc.type], [read, size] = COMPONENT[acc.componentType];
  const stride = view.byteStride || n * size, base = (view.byteOffset || 0) + (acc.byteOffset || 0);
  const out = new Float64Array(acc.count * n);
  for (let i = 0; i < acc.count; i++) for (let c = 0; c < n; c++) out[i * n + c] = bin[read](base + i * stride + c * size);
  return out;
}

function nodeMatrix(node) {
  if (node.matrix) return node.matrix;
  const [x, y, z, w] = node.rotation || [0, 0, 0, 1], [sx, sy, sz] = node.scale || [1, 1, 1], t = node.translation || [0, 0, 0];
  return [(1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0, t[0], t[1], t[2], 1];
}
const mul = (a, b) => Array.from({ length: 16 }, (_, i) => { const c = i >> 2, r = i & 3; let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; return s; });

/** Scene bounds in world space from each POSITION accessor's min/max. */
function sceneBounds(json, bin) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const visit = (ni, parent) => {
    const node = json.nodes[ni], m = mul(parent, nodeMatrix(node));
    if (node.mesh !== undefined) for (const p of json.meshes[node.mesh].primitives) {
      const acc = json.accessors[p.attributes.POSITION];
      let mn = acc.min, mx = acc.max;
      if (!mn || !mx) {
        const v = readAccessor(json, bin, p.attributes.POSITION);
        mn = [0, 1, 2].map((c) => { let s = Infinity; for (let i = c; i < v.length; i += 3) s = Math.min(s, v[i]); return s; });
        mx = [0, 1, 2].map((c) => { let s = -Infinity; for (let i = c; i < v.length; i += 3) s = Math.max(s, v[i]); return s; });
      }
      for (let k = 0; k < 8; k++) {
        const p3 = [k & 1 ? mx[0] : mn[0], k & 2 ? mx[1] : mn[1], k & 4 ? mx[2] : mn[2]];
        for (let c = 0; c < 3; c++) {
          const v = m[c] * p3[0] + m[4 + c] * p3[1] + m[8 + c] * p3[2] + m[12 + c];
          lo[c] = Math.min(lo[c], v); hi[c] = Math.max(hi[c], v);
        }
      }
    }
    for (const c of node.children || []) visit(c, m);
  };
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (const ni of json.scenes[json.scene || 0].nodes) visit(ni, identity);
  return { lo, hi };
}

/** Quadric edge-collapse simplification. Each collapse moves a vertex onto a neighbour, so normals and
 *  UVs stay valid; open borders and UV seams (border edges of the indexed mesh) never move. */
function simplify(P, I, target) {
  const nv = P.length / 3, T = Int32Array.from(I), nt = T.length / 3;
  const Q = new Float64Array(nv * 10);
  for (let t = 0; t < nt; t++) {
    const [a, b, c] = [T[t * 3], T[t * 3 + 1], T[t * 3 + 2]];
    const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
    const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (!len) continue;
    nx /= len; ny /= len; nz /= len;
    const d = -(nx * P[a * 3] + ny * P[a * 3 + 1] + nz * P[a * 3 + 2]), area = len / 2;
    const q = [nx * nx, nx * ny, nx * nz, nx * d, ny * ny, ny * nz, ny * d, nz * nz, nz * d, d * d];
    for (const v of [a, b, c]) for (let k = 0; k < 10; k++) Q[v * 10 + k] += q[k] * area;
  }
  const edges = new Map();
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    const a = T[t * 3 + k], b = T[t * 3 + ((k + 1) % 3)], key = Math.min(a, b) * nv + Math.max(a, b);
    edges.set(key, (edges.get(key) || 0) + 1);
  }
  const locked = new Uint8Array(nv);
  for (const [key, n] of edges) if (n !== 2) { locked[Math.floor(key / nv)] = 1; locked[key % nv] = 1; }
  const tris = Array.from({ length: nv }, () => []);
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) tris[T[t * 3 + k]].push(t);
  const alive = new Uint8Array(nt).fill(1), gone = new Uint8Array(nv), ver = new Uint32Array(nv);
  const cost = (a, b) => {
    const x = P[b * 3], y = P[b * 3 + 1], z = P[b * 3 + 2], q = (k) => Q[a * 10 + k] + Q[b * 10 + k];
    return q(0) * x * x + 2 * q(1) * x * y + 2 * q(2) * x * z + 2 * q(3) * x + q(4) * y * y + 2 * q(5) * y * z + 2 * q(6) * y + q(7) * z * z + 2 * q(8) * z + q(9);
  };
  const heap = [];
  const push = (a, b) => {
    if (locked[a]) return;
    const e = [cost(a, b), a, b, ver[a], ver[b]];
    let i = heap.push(e) - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (heap[p][0] <= e[0]) break; heap[i] = heap[p]; i = p; }
    heap[i] = e;
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        const val = (j) => (j === i ? last[0] : heap[j][0]);
        if (l < heap.length && heap[l][0] < val(m)) m = l;
        if (r < heap.length && heap[r][0] < val(m)) m = r;
        if (m === i) break;
        heap[i] = heap[m]; i = m;
      }
      heap[i] = last;
    }
    return top;
  };
  for (const key of edges.keys()) { const a = Math.floor(key / nv), b = key % nv; push(a, b); push(b, a); }
  const normal = (t, from, to) => {
    const v = [0, 1, 2].map((k) => (T[t * 3 + k] === from ? to : T[t * 3 + k]));
    const ux = P[v[1] * 3] - P[v[0] * 3], uy = P[v[1] * 3 + 1] - P[v[0] * 3 + 1], uz = P[v[1] * 3 + 2] - P[v[0] * 3 + 2];
    const vx = P[v[2] * 3] - P[v[0] * 3], vy = P[v[2] * 3 + 1] - P[v[0] * 3 + 1], vz = P[v[2] * 3 + 2] - P[v[0] * 3 + 2];
    return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
  };
  const ring = (v) => { const s = new Set(); for (const t of tris[v]) if (alive[t]) for (let k = 0; k < 3; k++) s.add(T[t * 3 + k]); s.delete(v); return s; };
  let live = nt;
  while (live > target && heap.length) {
    const [, a, b, va, vb] = pop();
    if (gone[a] || gone[b] || va !== ver[a] || vb !== ver[b]) continue;
    const ra = ring(a);
    if (!ra.has(b)) continue;
    let common = 0;
    for (const v of ring(b)) if (ra.has(v)) common++;
    if (common > 2) continue; // would pinch the surface
    let flips = false;
    for (const t of tris[a]) {
      if (!alive[t] || T[t * 3] === b || T[t * 3 + 1] === b || T[t * 3 + 2] === b) continue;
      const n0 = normal(t, -1, -1), n1 = normal(t, a, b);
      if (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] <= 0.2 * Math.hypot(...n0) * Math.hypot(...n1)) { flips = true; break; }
    }
    if (flips) continue;
    for (const t of tris[a]) {
      if (!alive[t]) continue;
      if (T[t * 3] === b || T[t * 3 + 1] === b || T[t * 3 + 2] === b) { alive[t] = 0; live--; continue; }
      for (let k = 0; k < 3; k++) if (T[t * 3 + k] === a) T[t * 3 + k] = b;
      tris[b].push(t);
    }
    gone[a] = 1;
    tris[a] = [];
    tris[b] = tris[b].filter((t) => alive[t]);
    for (let k = 0; k < 10; k++) Q[b * 10 + k] += Q[a * 10 + k];
    ver[b]++;
    for (const v of ring(b)) { push(b, v); push(v, b); }
  }
  const out = [];
  for (let t = 0; t < nt; t++) if (alive[t]) out.push(T[t * 3], T[t * 3 + 1], T[t * 3 + 2]);
  return Uint32Array.from(out);
}

/** Scale to metres with the pivot at the base centre, and optionally cut the triangle count. */
/** Turns a car about Y, in its vertex data, so its length runs along Z with the nose on +Z. Pixal3D builds the
 *  car at the photo's viewing angle, and a car is long and lower at the nose than at the tail. */
function straightenVehicle(json, bin) {
  const prims = json.meshes.flatMap((m) => m.primitives).filter((p) => p.attributes.POSITION !== undefined);
  const pos = prims.map((p) => readAccessor(json, bin, p.attributes.POSITION));
  let n = 0, cx = 0, cz = 0;
  for (const v of pos) for (let i = 0; i < v.length; i += 3) { cx += v[i]; cz += v[i + 2]; n++; }
  cx /= n; cz /= n;
  let sxx = 0, sxz = 0, szz = 0;
  for (const v of pos) for (let i = 0; i < v.length; i += 3) { const x = v[i] - cx, z = v[i + 2] - cz; sxx += x * x; sxz += x * z; szz += z * z; }
  const theta = 0.5 * Math.atan2(2 * sxz, szz - sxx); // principal axis (sin, cos) from +Z toward +X
  let ax = Math.sin(theta), az = Math.cos(theta), tmin = Infinity, tmax = -Infinity;
  for (const v of pos) for (let i = 0; i < v.length; i += 3) { const t = (v[i] - cx) * ax + (v[i + 2] - cz) * az; tmin = Math.min(tmin, t); tmax = Math.max(tmax, t); }
  const end = [0, 0, 0, 0]; // height sum and count at the -axis and +axis quarters
  for (const v of pos) for (let i = 0; i < v.length; i += 3) {
    const t = (v[i] - cx) * ax + (v[i + 2] - cz) * az, e = t <= tmin + 0.25 * (tmax - tmin) ? 0 : t >= tmax - 0.25 * (tmax - tmin) ? 2 : -1;
    if (e >= 0) { end[e] += v[i + 1]; end[e + 1]++; }
  }
  if (end[0] / end[1] < end[2] / end[3]) { ax = -ax; az = -az; } // the nose is the lower end
  const phi = -Math.atan2(ax, az), c = Math.cos(phi), s = Math.sin(phi);
  const turn = (accessor, bounds) => {
    const acc = json.accessors[accessor], view = json.bufferViews[acc.bufferView], stride = view.byteStride || 12, base = (view.byteOffset || 0) + (acc.byteOffset || 0);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < acc.count; i++) {
      const o = base + i * stride, x = bin.readFloatLE(o), y = bin.readFloatLE(o + 4), z = bin.readFloatLE(o + 8);
      const r = [x * c + z * s, y, -x * s + z * c];
      for (let k = 0; k < 3; k++) { bin.writeFloatLE(r[k], o + k * 4); lo[k] = Math.min(lo[k], r[k]); hi[k] = Math.max(hi[k], r[k]); }
    }
    if (bounds) { acc.min = lo; acc.max = hi; }
  };
  for (const p of prims) {
    turn(p.attributes.POSITION, true);
    if (p.attributes.NORMAL !== undefined) turn(p.attributes.NORMAL, false);
  }
  console.error(`  turned ${((phi * 180) / Math.PI).toFixed(1)} degrees about Y: length along Z, nose at +Z`);
}

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const linearToSrgb = (v) => Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055));

/** An RGBA image averaged down to nw x nh by area; `srgb` averages the colour channels in linear light. */
function resizeArea({ w, h, data }, nw, nh, srgb) {
  const sx = w / nw, sy = h / nh, wide = new Float32Array(nw * h * 4);
  const value = (i, c) => (srgb && c < 3 ? SRGB_TO_LINEAR[data[i]] : data[i]);
  for (let y = 0; y < h; y++) for (let x = 0; x < nw; x++) {
    const x0 = x * sx, x1 = x0 + sx, acc = [0, 0, 0, 0];
    for (let i = Math.floor(x0); i < Math.min(w, Math.ceil(x1)); i++) {
      const wt = Math.min(i + 1, x1) - Math.max(i, x0);
      for (let c = 0; c < 4; c++) acc[c] += wt * value((y * w + i) * 4 + c, c);
    }
    for (let c = 0; c < 4; c++) wide[(y * nw + x) * 4 + c] = acc[c] / sx;
  }
  const out = new Uint8Array(nw * nh * 4);
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
    const y0 = y * sy, y1 = y0 + sy, acc = [0, 0, 0, 0];
    for (let j = Math.floor(y0); j < Math.min(h, Math.ceil(y1)); j++) {
      const wt = Math.min(j + 1, y1) - Math.max(j, y0);
      for (let c = 0; c < 4; c++) acc[c] += wt * wide[(j * nw + x) * 4 + c];
    }
    for (let c = 0; c < 4; c++) { const v = acc[c] / sy; out[(y * nw + x) * 4 + c] = srgb && c < 3 ? linearToSrgb(v) : Math.round(v); }
  }
  return { w: nw, h: nh, data: out };
}

/** PNG bytes for every image wider than `maxSide`, by image index. Base colour and emissive go through linear light. */
function shrinkImages(json, bin, maxSide) {
  const colour = new Set();
  for (const m of json.materials || []) for (const t of [m.pbrMetallicRoughness?.baseColorTexture, m.emissiveTexture])
    if (t) colour.add(json.textures[t.index].source);
  const out = {};
  (json.images || []).forEach((im, i) => {
    if (im.bufferView === undefined) return;
    const v = json.bufferViews[im.bufferView], at = v.byteOffset || 0;
    let img;
    try { img = decodePng(bin.subarray(at, at + v.byteLength)); } catch (e) { console.error(`  texture ${i} left as it is: ${e.message}`); return; }
    const f = maxSide / Math.max(img.w, img.h);
    if (f >= 1) return;
    const small = resizeArea(img, Math.max(1, Math.round(img.w * f)), Math.max(1, Math.round(img.h * f)), colour.has(i));
    out[i] = encodePng(small, { rgb: small.data.every((b, k) => k % 4 !== 3 || b === 255) });
    console.error(`  texture ${i}: ${img.w}x${img.h} -> ${small.w}x${small.h}`);
  });
  return out;
}

/** Per-component [min, max] of 3-wide packed values given as `at(i, c)` over n elements (no spread: a mesh has more values than a call stack takes). */
function range3(n, at) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const v = at(i, c); if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; }
  return [lo, hi];
}

/** Repacks the BIN from scratch: each triangle primitive keeps only the vertices its triangles use (indices go 16-bit
 *  when they fit), images are copied or replaced by `images[i]`, and everything else in the old BIN is dropped. With
 *  `quantize`, positions, normals and UVs are stored as normalized integers (KHR_mesh_quantization) where that holds. */
function rebuildGlb(json, bin, { images = {}, quantize = false } = {}) {
  const prims = json.meshes.flatMap((m) => m.primitives);
  if (json.animations || json.skins || json.accessors.some((a) => a.sparse) || prims.some((p) => p.targets || p.indices === undefined || (p.mode ?? 4) !== 4)) {
    console.error("  repacking skipped: animations, skins, morph targets, sparse accessors and non-triangle primitives stay as they are");
    return bin;
  }
  const parts = [], views = [], accessors = [];
  let offset = 0;
  const addView = (buf, extra = {}) => {
    const pad = (4 - (offset % 4)) % 4;
    if (pad) parts.push(Buffer.alloc(pad));
    offset += pad;
    parts.push(buf);
    views.push({ buffer: 0, byteOffset: offset, byteLength: buf.length, ...extra });
    offset += buf.length;
    return views.length - 1;
  };
  // Rows of `elem` bytes, each padded to a multiple of 4 (vertex attributes must be 4-byte aligned).
  const rows = (n, elem, fill) => {
    const stride = Math.ceil(elem / 4) * 4, buf = Buffer.alloc(n * stride);
    for (let i = 0; i < n; i++) fill(buf, i * stride, i);
    return { buf, stride };
  };
  const addAttr = (r, acc) => accessors.push({ bufferView: addView(r.buf, { byteStride: r.stride, target: 34962 }), ...acc }) - 1;
  json.meshes.forEach((mesh, mi) => {
    const users = json.nodes.filter((n) => n.mesh === mi), node = users[0];
    const q = quantize && users.length === 1 && !node.matrix && !node.translation && !node.rotation && !node.scale
      && mesh.primitives.every((p) => json.accessors[p.attributes.POSITION].componentType === 5126);
    const used = mesh.primitives.map((p) => {
      const old = readAccessor(json, bin, p.indices), remap = new Int32Array(json.accessors[p.attributes.POSITION].count).fill(-1), keep = [];
      const idx = new Uint32Array(old.length);
      old.forEach((v, k) => { if (remap[v] < 0) { remap[v] = keep.length; keep.push(v); } idx[k] = remap[v]; });
      return { keep, idx };
    });
    let centre, half;
    if (q) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      mesh.primitives.forEach((p, k) => {
        const P = readAccessor(json, bin, p.attributes.POSITION), keep = used[k].keep;
        const [l, h] = range3(keep.length, (i, c) => P[keep[i] * 3 + c]);
        for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], l[c]); hi[c] = Math.max(hi[c], h[c]); }
      });
      centre = lo.map((v, c) => (v + hi[c]) / 2);
      // One scale on every axis, so a renderer's normal matrix needs no correction.
      half = Math.max(1e-6, ...lo.map((v, c) => (hi[c] - v) / 2));
      node.translation = centre;
      node.scale = [half, half, half];
    }
    mesh.primitives.forEach((p, k) => {
      const { keep, idx } = used[k], attrs = {};
      for (const [name, ai] of Object.entries(p.attributes)) {
        const acc = json.accessors[ai], n = WIDTH[acc.type], [, size] = COMPONENT[acc.componentType], vals = readAccessor(json, bin, ai);
        const take = (c, i) => vals[keep[i] * n + c];
        if (q && name === "POSITION") {
          const ints = Array.from({ length: keep.length * 3 }, (_, j) => Math.round(((take(j % 3, Math.floor(j / 3)) - centre[j % 3]) / half) * 32767));
          const r = rows(keep.length, 6, (b, o, i) => { for (let c = 0; c < 3; c++) b.writeInt16LE(ints[i * 3 + c], o + c * 2); });
          const [min, max] = range3(keep.length, (i, c) => ints[i * 3 + c]);
          attrs[name] = addAttr(r, { componentType: 5122, normalized: true, count: keep.length, type: "VEC3", min, max });
        } else if (quantize && name === "NORMAL" && acc.componentType === 5126) {
          const r = rows(keep.length, 3, (b, o, i) => { for (let c = 0; c < 3; c++) b.writeInt8(Math.max(-127, Math.min(127, Math.round(take(c, i) * 127))), o + c); });
          attrs[name] = addAttr(r, { componentType: 5120, normalized: true, count: keep.length, type: "VEC3" });
        } else if (quantize && name.startsWith("TEXCOORD_") && acc.componentType === 5126 && vals.every((v) => v >= 0 && v <= 1)) {
          const r = rows(keep.length, 4, (b, o, i) => { for (let c = 0; c < 2; c++) b.writeUInt16LE(Math.round(take(c, i) * 65535), o + c * 2); });
          attrs[name] = addAttr(r, { componentType: 5123, normalized: true, count: keep.length, type: "VEC2" });
        } else {
          const [read, ] = COMPONENT[acc.componentType], write = read.replace("read", "write");
          const r = rows(keep.length, n * size, (b, o, i) => { for (let c = 0; c < n; c++) b[write](take(c, i), o + c * size); });
          const next = { ...acc, count: keep.length, bufferView: undefined, byteOffset: undefined };
          delete next.bufferView; delete next.byteOffset;
          if (name === "POSITION") [next.min, next.max] = range3(keep.length, (i, c) => take(c, i));
          attrs[name] = addAttr(r, next);
        }
      }
      const wide = keep.length > 65535, ib = Buffer.alloc(idx.length * (wide ? 4 : 2));
      idx.forEach((v, i) => (wide ? ib.writeUInt32LE(v, i * 4) : ib.writeUInt16LE(v, i * 2)));
      accessors.push({ bufferView: addView(ib, { target: 34963 }), componentType: wide ? 5125 : 5123, count: idx.length, type: "SCALAR" });
      p.attributes = attrs;
      p.indices = accessors.length - 1;
    });
  });
  (json.images || []).forEach((im, i) => {
    if (im.bufferView === undefined) return;
    const v = json.bufferViews[im.bufferView], at = v.byteOffset || 0;
    im.bufferView = addView(images[i] || Buffer.from(bin.subarray(at, at + v.byteLength)));
  });
  json.bufferViews = views;
  json.accessors = accessors;
  const out = Buffer.concat(parts);
  json.buffers[0].byteLength = out.length;
  if (quantize && json.accessors.some((a) => a.componentType === 5122 && a.normalized)) {
    for (const key of ["extensionsUsed", "extensionsRequired"]) json[key] = [...new Set([...(json[key] || []), "KHR_mesh_quantization"])];
  }
  return out;
}

export function fixGlb(buf, { height, size, maxTris, vehicle, maxTexture, quantize } = {}) {
  const parsed = parseGlb(buf), json = parsed.json, bin = vehicle ? Buffer.from(parsed.bin) : parsed.bin;
  if ((json.extensionsUsed || []).some((e) => /draco|meshopt/i.test(e))) throw new Error("compressed GLB (Draco/meshopt): decompress it first");
  if (vehicle) straightenVehicle(json, bin);
  let newBin = bin;
  if (maxTris) {
    const prims = json.meshes.flatMap((m) => m.primitives).filter((p) => (p.mode ?? 4) === 4 && p.indices !== undefined && p.attributes.POSITION !== undefined);
    const total = prims.reduce((s, p) => s + json.accessors[p.indices].count / 3, 0);
    const parts = [bin];
    let offset = bin.length;
    for (const p of prims) {
      const n = json.accessors[p.indices].count / 3, goal = Math.max(4, Math.round((maxTris * n) / total));
      if (n <= goal) continue;
      const idx = simplify(readAccessor(json, bin, p.attributes.POSITION), readAccessor(json, bin, p.indices), goal);
      const pad = (4 - (offset % 4)) % 4, data = Buffer.from(idx.buffer, idx.byteOffset, idx.byteLength);
      parts.push(Buffer.alloc(pad), data);
      offset += pad;
      json.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: data.length, target: 34963 });
      json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: 5125, count: idx.length, type: "SCALAR" });
      p.indices = json.accessors.length - 1;
      offset += data.length;
      console.error(`  ${n} -> ${idx.length / 3} triangles${idx.length / 3 > goal * 1.05 ? " (UV seams and open borders stay fixed, which limits how far this mesh can go)" : ""}`);
    }
    newBin = Buffer.concat(parts);
    json.buffers[0].byteLength = newBin.length;
  }
  if (height || size) {
    const { lo, hi } = sceneBounds(json, newBin);
    const s = height ? height / (hi[1] - lo[1]) : size / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const scene = json.scenes[json.scene || 0];
    json.nodes.push({ name: "normalized", scale: [s, s, s], translation: [-((lo[0] + hi[0]) / 2) * s, -lo[1] * s, -((lo[2] + hi[2]) / 2) * s], children: scene.nodes });
    scene.nodes = [json.nodes.length - 1];
    console.error(`  scaled x${s.toPrecision(3)} to ${((hi[0] - lo[0]) * s).toFixed(2)} x ${((hi[1] - lo[1]) * s).toFixed(2)} x ${((hi[2] - lo[2]) * s).toFixed(2)} m, pivot at the base centre`);
  }
  if (maxTris || maxTexture || quantize) {
    const before = newBin.length;
    newBin = rebuildGlb(json, newBin, { images: maxTexture ? shrinkImages(json, newBin, maxTexture) : {}, quantize });
    console.error(`  repacked: ${(before / 1e6).toFixed(1)} -> ${(newBin.length / 1e6).toFixed(1)} MB of mesh and textures`);
  }
  return writeGlb(json, newBin);
}

// ---------- CLI ----------

const BOOL = new Set(["tile", "maps", "cutout", "trim", "holes", "force", "keep-loaded", "turbo", "vehicle", "quantize"]);
function parseArgs(argv) {
  const pos = [], opt = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-o") opt.out = argv[++i];
    else if (a.startsWith("--")) {
      const k = a.slice(2);
      opt[k] = BOOL.has(k) ? true : argv[++i];
    } else pos.push(a);
  }
  return { pos, opt };
}
const num = (v) => (v === undefined ? undefined : Number(v));

async function main() {
  const [cmd, ...rest] = process.argv.slice(2);
  const { pos, opt } = parseArgs(rest);
  const need = (what) => { if (!pos[0]) throw new Error(`missing ${what}; node gen.mjs help`); return pos[0]; };
  const outFile = (ext) => opt.out || basename(pos[0] || "out", extname(pos[0] || "")) + ext;
  switch (cmd) {
    case "models":
      for (const m of await listModels()) console.log(`${m.id}\t${(m.capabilities || []).join(",")}\t${m.state}`);
      return;
    case "batch":
      return runBatch(need("a batch JSON file"), { force: !!opt.force, keepLoaded: !!opt["keep-loaded"] });
    case "video": {
      const [width, height] = opt.size ? opt.size.split("x").map(Number) : [];
      const job = { type: "video", id: basename(opt.out || "video", ".mp4"), file: opt.out || "video.mp4", model: opt.model, prompt: need("a prompt"),
        first_frame: opt["first-frame"], last_frame: opt["last-frame"], width, height, num_frames: num(opt.frames),
        steps: num(opt.steps), turbo: opt.turbo, seed: num(opt.seed) };
      for (const k of Object.keys(job)) if (job[k] === undefined) delete job[k];
      const r = await runJob(job, ".");
      console.log(r.files.main);
      return;
    }
    case "image": case "speech": case "music": case "sound": case "3d": {
      const job = { type: cmd, id: basename(opt.out || cmd, extname(opt.out || "")), file: opt.out, model: opt.model, seed: num(opt.seed) };
      if (cmd === "3d" && existsSync(need("a prompt or image")) && /\.(png|jpe?g|webp)$/i.test(pos[0])) job.image_file = pos[0];
      else if (cmd === "speech") job.input = need("the text");
      else job.prompt = need("a prompt");
      if (opt.size && cmd === "image") job.size = opt.size;
      if (opt.source && cmd === "image") Object.assign(job, { source: opt.source, source_strength: num(opt["source-strength"]) });
      if (opt.voice) job.voice = opt.voice;
      if (opt.duration) job.duration_seconds = num(opt.duration);
      if (opt.lyrics) job.lyrics = existsSync(opt.lyrics) ? readFileSync(opt.lyrics, "utf8") : opt.lyrics;
      Object.assign(job, { tile: opt.tile, maps: opt.maps, cutout: opt.cutout, trim: opt.trim, holes: opt.holes, height_m: num(opt.height), size_m: num(opt.size_m), max_tris: num(opt["max-tris"]), max_texture: num(opt["max-texture"]), quantize: opt.quantize, vehicle: opt.vehicle,
        roughness_scale: num(opt["roughness-scale"]), clearcoat: num(opt.clearcoat), resolution: num(opt.resolution) });
      job.file ||= { image: "image.png", "3d": "model.glb" }[cmd] || cmd + ".wav";
      for (const k of Object.keys(job)) if (job[k] === undefined) delete job[k];
      const r = await runJob(job, ".");
      console.log(Object.values(r.files).join("\n"));
      return;
    }
    case "maps": {
      const f = need("a PNG");
      console.log(Object.values(writeMaps(decodePng(readFileSync(f)), f, { strength: num(opt.strength), roughness: num(opt.roughness) })).join("\n"));
      return;
    }
    case "tile":
      writeFileSync(outFile("_tile.png"), encodePng(makeTileable(decodePng(readFileSync(need("a PNG"))), num(opt.band))));
      return console.log(outFile("_tile.png"));
    case "cutout":
      writeFileSync(outFile("_cutout.png"), encodePng(cutout(decodePng(readFileSync(need("a PNG"))), { tolerance: num(opt.tolerance), trim: !!opt.trim, holes: !!opt.holes })));
      return console.log(outFile("_cutout.png"));
    case "glb":
      writeFileSync(outFile("_fixed.glb"), fixGlb(readFileSync(need("a GLB")), { height: num(opt.height), size: num(opt.size), maxTris: num(opt["max-tris"]), maxTexture: num(opt["max-texture"]), quantize: !!opt.quantize, vehicle: !!opt.vehicle }));
      return console.log(outFile("_fixed.glb"));
    default:
      console.log(HELP);
  }
}

// run as a CLI, also through a symlinked skill folder (Node resolves the module's own path)
if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e) => { console.error(`error: ${e.message}`); process.exitCode = 1; });
}
