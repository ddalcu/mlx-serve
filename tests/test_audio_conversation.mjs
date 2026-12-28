// Run with Node 22+ against an isolated server with Phonon and Qwen3-ASR.
import assert from 'node:assert/strict'
import { setTimeout as delay } from 'node:timers/promises'
const base = process.argv[2] || 'http://127.0.0.1:11234'
const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/audio/conversation?model=mlx-community/Qwen3-ASR-0.6B-8bit&language=en')
const events = []
let error
ws.onmessage = ({data}) => {
  const event = JSON.parse(data)
  events.push(event)
  console.log(event)
  if (event.error || event.type === 'error') error = Error(data)
}
ws.onerror = () => { error = Error('WebSocket failed') }
async function wait(type, turn) {
  for (let i=0; i<900; i++) {
    if (error) throw error
    const e = events.find(e => e.type === type && e.turn === turn)
    if (e) return e
    await delay(50)
  }
  throw Error('Timed out waiting for ' + type)
}
try {
  const ready = await wait('ready')
  assert.equal(ready.sample_rate, 16000)
  assert.equal(ready.frame_samples, 320)
  const r = await fetch(base+'/v1/audio/speech', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({model:'gradium/phonon-31m-en', input:'Bring a blue jacket for the morning train.', temperature:0,response_format:'pcm'}),
  })
  if (!r.ok) throw Error(await r.text())
  const pcm = new Int16Array(await r.arrayBuffer())
  // 24 -> 16 kHz, with a silent tail to endpoint.
  const frames = []
  for (let pos=0; pos<pcm.length+12000; pos+=480) {
    const f = new Int16Array(320)
    for (let i=0; i<320; i++) f[i]=pcm[pos+Math.floor(i*1.5)] || 0
    frames.push(f)
  }
  for(const frame of frames) {
    ws.send(frame)
    await delay(12)
  }
  const first=await wait('transcript.final',1)
  assert.match(first.text,/morning train/i)
  assert.ok(events.some(e=>e.type==='transcript.partial' && e.turn===1 && e.text))
  ws.send(JSON.stringify({type:'response.start',turn:1}))
  for(let k=0; k<frames.length; k++){
    const stereo=new Int16Array(640)
    for(let i=0;i<320;i++){
      stereo[i*2]=(frames[k-4]?.[i] || 0) / 2
      stereo[i*2+1]=frames[k][i]
    }
    ws.send(stereo)
  }

  // Wait for echo frames to drain before injecting near-end speech.
  await delay(200)
  assert.equal(events.filter(e=>e.type==='speech.started').length,1,'echo triggered interruption')
  for (const frame of frames) ws.send(frame)
  assert.equal((await wait('speech.started',2)).interrupt,true)
  assert.match((await wait('transcript.final',2)).text,/blue jacket/i)
  assert.equal(events.filter(e=>e.type==='speech.started').length,2,'echo triggered interruption')
  // A burst can queue both endpoints before a partial finishes. Neither
  // complete utterance can be superseded by the following one.
  for (let turn=3; turn<=4; turn++) for (const frame of frames) ws.send(frame)
  await wait('transcript.final',4)
  const finals = events.filter(e=>e.type==='transcript.final')
  assert.deepEqual(finals.map(e=>e.turn), [1,2,3,4])
  for (const e of finals.slice(2)) assert.match(e.text,/blue jacket/i)
  for (const turn of [2,3,4]) {
    const stop = events.findIndex(e=>e.turn===turn && e.type==='speech.stopped')
    assert.ok(stop>=0 && stop<events.indexOf(finals[turn-1]))
    assert.ok(!events.slice(stop).some(e=>e.turn===turn && e.type==='transcript.partial'),
      'stale caption after endpoint of turn '+turn)
  }
  // Five voiced frames trigger a partial at 640 ms, but the endpoint
  // discards the turn because fewer than seven voiced frames survived.
  const loud = frames.find(f=>f.reduce((sum,x)=>sum+x*x,0) > 320 * 1000**2)
  assert.ok(loud)
  const quiet = new Int16Array(320)
  for(let i=0;i<60;i++) ws.send(i<3 || i===18 || i===34 ? loud : quiet)
  assert.equal((await wait('speech.stopped',5)).discarded,true)
  for(const frame of frames) ws.send(frame)
  assert.match((await wait('transcript.final',6)).text,/morning train/i)
  const discarded = events.findIndex(e=>e.type==='speech.stopped' && e.turn===5)
  assert.ok(!events.slice(discarded).some(e=>e.turn===5 && e.type.startsWith('transcript.')))
  const closed = new Promise(resolve => { ws.onclose = resolve })
  ws.send(new Uint8Array(10))
  assert.equal((await closed).code, 1002)
  console.log('PASS: partial, final, echo rejection, interruption and next turn')
} finally { ws.close() }
