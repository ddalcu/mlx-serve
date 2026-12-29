// Run with Node 22+ against an isolated server holding a stella_gnm_motion pack (and, for the socket, a recognizer):
//   node tests/test_stella_motion.mjs http://127.0.0.1:PORT <motion-model> <16 kHz mono PCM16 wav> [asr-model]
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { setTimeout as delay } from 'node:timers/promises'
const [base, model, wav, asr] = process.argv.slice(2)
let dim // values a frame: 126, 129 with head translation, 149 with a body too

const file = readFileSync(wav)
const data = file.indexOf('data', 12)
const pcm16 = new Int16Array(file.buffer.slice(file.byteOffset + data + 8, file.byteOffset + data + 8 + file.readUInt32LE(data + 4)))
const clip = Float32Array.from(pcm16, v => v / 32768)

async function motion(samples, query = {}) {
  const url = `${base}/v1/audio/motion?${new URLSearchParams({ model, ...query })}`
  const t = performance.now()
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: samples })
  const body = Buffer.from(await r.arrayBuffer())
  const ms = performance.now() - t
  if (!r.ok) return { status: r.status, error: body.toString() }
  const frames = Number(r.headers.get('x-motion-frames'))
  if (frames) dim ??= body.length / frames / 4
  assert.ok(!frames || [126, 129, 149].includes(dim), `${dim} values a frame`)
  assert.equal(body.length, frames * (dim ?? 0) * 4)
  const values = new Float32Array(body.buffer.slice(body.byteOffset, body.byteOffset + body.length))
  assert.ok(values.every(Number.isFinite))
  const fps = Number(r.headers.get('x-motion-fps'))
  return { status: 200, start: Number(r.headers.get('x-motion-start')), frames, fps, values, ms }
}

// A whole clip: every frame it covers, the same bytes again.
const whole = await motion(clip)
assert.equal(whole.status, 200, whole.error)
const fps = whole.fps
assert.ok(fps === 15 || fps === 30, `X-Motion-Fps ${fps}`)
assert.equal(whole.frames, Math.round(clip.length * fps / 16000))
assert.deepEqual((await motion(clip)).values, whole.values)

// Refusals name what is wrong.
for (const [samples, query, status, what] of [
  [new Uint8Array(3), {}, 400, /f32/],
  [clip, { steps: 0 }, 400, /steps/],
  [clip, { sample_rate: 44100 }, 400, /sample_rate/],
  [new Float32Array(0), {}, 400, /no audio/],
]) {
  const r = await motion(samples, query)
  assert.equal(r.status, status, r.error)
  assert.match(r.error, what)
}

// Ten seconds in live chunks: one unbroken timeline, and what each chunk costs.
const long = new Float32Array(16000 * 10)
for (let i = 0; i < long.length; i++) long[i] = clip[i % clip.length]
for (const ms of [200, 400]) {
  const step = 16 * ms
  const session = `test-${ms}-${Date.now()}`
  const times = []
  let next = 0, jump = 0, motionStep = 0, previous
  for (let at = 0; at < long.length; at += step) {
    const final = at + step >= long.length ? 1 : 0
    const r = await motion(long.subarray(at, at + step), { session, final })
    assert.equal(r.status, 200, r.error)
    assert.equal(r.start, next)
    for (let f = 0; f < r.frames; f++) {
      const now = r.values.subarray(f * dim, (f + 1) * dim)
      if (previous) {
        const d = Math.sqrt(now.reduce((s, v, i) => s + (v - previous[i]) ** 2, 0))
        if (f === 0) jump = Math.max(jump, d)
        else motionStep = Math.max(motionStep, d)
      }
      previous = now.slice()
    }
    next += r.frames
    times.push(r.ms)
  }
  assert.equal(next, 10 * fps)
  const sorted = times.slice(3).sort((a, b) => a - b)
  const at = q => sorted[Math.floor(q * (sorted.length - 1))].toFixed(1)
  console.log(`${ms} ms chunks: median ${at(0.5)} ms, p95 ${at(0.95)} ms, max ${at(1)} ms; largest step at a seam ${jump.toFixed(3)}, inside a chunk ${motionStep.toFixed(3)}`)
}

if (asr) {
  const ws = new WebSocket(`${base.replace(/^http/, 'ws')}/v1/audio/conversation?model=${asr}&language=en&motion_model=${model}`)
  ws.binaryType = 'arraybuffer'
  const events = [], messages = []
  ws.onmessage = ({ data }) => {
    if (typeof data === 'string') return events.push(JSON.parse(data))
    const head = new Uint32Array(data, 0, 2)
    assert.equal((head[0] & 0xffff0000) >>> 0, 0x4d4f0000)
    assert.equal(data.byteLength, 8 + head[1] * dim * 4)
    messages.push({ fresh: head[0] & 1, frames: head[1], at: performance.now() })
  }
  const send = async (samples, seconds) => {
    for (let i = 0; i < seconds * 50; i++) {
      const block = new Int16Array(320)
      if (samples) for (let j = 0; j < 320; j++) block[j] = samples[(i * 320 + j) % samples.length]
      ws.send(block)
      await delay(20)
    }
  }
  const frames = () => messages.reduce((s, m) => s + m.frames, 0)
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = () => reject(Error('WebSocket failed')) })

  await send(null, 2)
  await delay(300)
  assert.ok(messages.length >= 5 && messages[0].fresh, `listening frames in silence, got ${messages.length}`)
  assert.ok(frames() >= 1.3 * fps && frames() <= 2 * fps, `about ${fps} frames a second, got ${frames()} in 2 s`)

  await send(pcm16, 2)
  await send(null, 1)
  await delay(1500)
  const started = events.find(e => e.type === 'speech.started')
  assert.ok(started, 'speech still starts a turn')
  assert.ok(events.some(e => e.type === 'transcript.final' && e.text), 'and is still transcribed')
  assert.ok(messages.slice(1).some(m => m.fresh), 'speech.started restarts the timeline')
  assert.ok(!events.some(e => e.type === 'error'), JSON.stringify(events))

  ws.send(JSON.stringify({ type: 'response.start', turn: started.turn }))
  await delay(400)
  const during = messages.length
  await send(null, 1)
  assert.equal(messages.length, during, 'no listening frames during a reply')
  ws.send(JSON.stringify({ type: 'response.stop', turn: started.turn }))
  await send(null, 1)
  await delay(300)
  assert.ok(messages.length > during && messages[during].fresh, 'response.stop starts a new timeline')
  const gaps = messages.slice(during + 1).map((m, i) => m.at - messages[during + i].at)
  // A motion model that cannot serve is said once, and the socket goes on without motion.
  const plain = new WebSocket(`${base.replace(/^http/, 'ws')}/v1/audio/conversation?model=${asr}&motion_model=${asr}`)
  const refusals = []
  plain.onmessage = ({ data }) => refusals.push(JSON.parse(data))
  await new Promise((resolve, reject) => { plain.onopen = resolve; plain.onerror = () => reject(Error('WebSocket failed')) })
  for (let i = 0; i < 75; i++) { plain.send(new Int16Array(320)); await delay(20) }
  const motionErrors = refusals.filter(e => e.source === 'motion')
  assert.equal(motionErrors.length, 1, JSON.stringify(refusals))
  assert.match(motionErrors[0].message, /motion is off/)
  assert.equal(plain.readyState, 1)
  plain.close()
  console.log(`listening: ${messages.length} messages, ${frames()} frames, ${(gaps.reduce((s, v) => s + v, 0) / gaps.length).toFixed(0)} ms apart`)
  ws.close()
}
console.log('PASS')
process.exit(0)
