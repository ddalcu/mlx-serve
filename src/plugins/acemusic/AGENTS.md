# acemusic

ACE-Music-V1-Flash by ACE Music (https://acemusic.ai) on `/v1/audio/music-generations`: a looped Qwen3.5-2B LM
plans the song (a `<think>` block of caption, bpm, key, meter, duration, language) and writes 25 Hz music codes, a
Qwen3.5-style GDN DiT turns the codes into 128-channel latents (AB3, 15 steps by default), a spectral decoder renders
48 kHz stereo, and the reference's listening master (-16 LUFS, soft knee, 24-bit WAV) finishes it. The pack is the
published repo as is (`ACE-Music/ACE-Music-V1-Flash`), claimed by its root `config.json` (`"model":
"ace-music-v1-flash"`); the LM is quantized to 4-bit at load.

## Files
- `plugin.zig`: the media table (the music job, named refusals, WAV out, `extras` ABC score) and the tiny conformance pack.
- `config.zig`: claims (marker, or `model_type: acemusic`), caps, bills. MLX-free.
- `engine.zig`: loads the three parts on the GPU stream and runs LM stages -> DiT -> decoder -> `output.zig`.
- `stages.zig`: the reference's prompt bytes, plan parsing (a YAML subset), ABC score prefix/header helpers, the duration
  rules, the device sampler (`GpuDraw`), the plan/score/music stage driver and the drafted rounds. Pure parts carry unit tests.
- `drafter.zig`: the pack's DSpark drafter (`drafter/`, 5 Qwen3 layers over LM taps, a Markov head), 4-bit at load.
- `lm.zig`: the looped LM: `lm/loop/config.json` `layout` [pre, core, post] with the core run `depth` times
  (orthogonal injection), one cache per visit, a head restricted to the music rows in the music stage.
- `qwen35.zig`: the shared Qwen3.5 layer stack (gated attention, GDN, refiners), used by the LM, the DiT's backbone and
  its two text towers. GDN falls back to `gdnRecurOps` off the GPU.
- `dit.zig`: conditions (prompt/lyrics towers, music embed, time embed, silence latents), the forward, the sampler.
- `decoder.zig`: the bottleneck, the up blocks as the reference's per-phase convolutions (a plain transposed conv runs
  out of memory on 8 GB), overlap-added chunks; on NAX its blocks run on `kernels.zig`'s tensor convolutions,
  registered in `contract.zig`.
- `output.zig`: track gain to -16 LUFS (K-weighted, gated, f64) and the 4x oversampled soft clip (f32, polyphase lanes).

## Request contract
`prompt` (required), `lyrics`, `instrumental`, `vocal_language` ("en"), `bpm` [30, 300], `keyscale`,
`timesignature`, `duration_seconds` [5, 600] (omit it and the model picks, at least 30 s), `steps` [1, 100], `seed`
(42), `task` (`text2music` | `cover`), `use_abc` (`bool`, plan an ABC score on `text2music`), `abc` (validated ABC
score for `task: "cover"` only; refused under `text2music`, capped at 32 KiB / 8192 tokens, must not contain `</abc>`
or `<|im_end|>`). `complete`, `src_audio`, `ref_audio`, `cover_strength`, `cover_noise_strength` and `track_classes`
are named refusals. Streamed `complete` carries `,"abc":"..."` via `MediaTable.extras` whenever a score was planned or
used.

## Rules
- Given fields are FORCED into the plan, as the reference does: the plan is cut at the first given field's line and
  the given value is written in; the model continues from there.
- A plan that does not close, does not parse, or has no usable duration is drawn again with a new seed, 5 tries.
- The language passed to the DiT is the plan's, else `vocal_language`; the reference's py3langid guess on the lyrics
  is not ported.
- The plan and music stages sample on the device with the reference's presets (plan 1.0/30/0.9, music 1.0/100/0.95
  with a 1.2 repetition penalty over the last 50 codes); the host PRNG draws every uniform, in a fixed order per
  round (drafts, accept tests, last draw), so a seed is one song run to run.
- A drafted round verifies its drafts as one LM forward with each GDN row's state captured (`recurSeqFold`);
  `Session.commit` rolls conv and state back to the last kept row. Acceptance is exact rejection sampling against
  the target's truncated distribution, the penalty window per row; bar: the drafted-vs-plain code histogram test.
- The drafter attaches only when `drafter/model.safetensors` is present (it lands last in a fetch); a pack without one
  samples plain steps. The load bill counts it.
- The decoder decodes one silent chunk at load: its tensor kernels compile there, not in the first song. The
  overlap-add stays on the host: a GPU one was 3% faster on M5 and 50% slower on M4 Max.
- The soft clip's lanes sum each output's taps in the direct loop's order, so its bits equal the direct form (test).
- Under `--w8a8` on NAX the DiT backbone's linears load as int8 copies (`Owner.int8Lin`); the text towers, the LM and
  the drafter keep their weights. Bar: `acemusic dit: the w8a8 route ...` (agreement and the resident bill).

## Attribution
ACE Music's model; the help, docs, README and the app's music screen credit "ACE Music" with a link to acemusic.ai.

## Fixtures
- `conformanceFixture`: an engineered 3-layer LM over a byte tokenizer (the plan closes at once, the given duration
  is forced), a 2-layer DiT at 64, the decoder at width 8. It makes a 5 s song of exactly 125 latents.
- `stageDrafter` (plugin.zig): a 2-layer drafter over the tiny LM, for the drafted-round tests.
- Reference oracles: `tests/dump_acemusic_fixtures.py`.
