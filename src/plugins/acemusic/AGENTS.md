# acemusic

ACE-Music-V1-Flash by ACE Music (https://acemusic.ai) on `/v1/audio/music-generations`: a looped Qwen3.5-2B LM
plans the song (a `<think>` block of caption, bpm, key, meter, duration, language) and writes 25 Hz music codes, a
Qwen3.5-style GDN DiT turns the codes into 128-channel latents (AB3, 15 steps by default), a spectral decoder renders
48 kHz stereo, and the reference's listening master (-16 LUFS, soft knee, 24-bit WAV) finishes it. The pack is the
published repo as is (`ACE-Music/ACE-Music-V1-Flash`), claimed by its root `config.json` (`"model":
"ace-music-v1-flash"`); the LM is quantized to 4-bit at load.

## Files
- `plugin.zig`: the media table (the music job, named refusals, WAV out) and the tiny conformance pack.
- `config.zig`: claims (marker, or `model_type: acemusic`), caps, bills. MLX-free.
- `engine.zig`: loads the three parts on the GPU stream and runs LM stages -> DiT -> decoder -> `output.zig`.
- `stages.zig`: the reference's prompt bytes, plan parsing (a YAML subset), the duration rules, the sampler and the
  plan/music stage driver. Pure parts carry unit tests.
- `lm.zig`: the looped LM: `lm/loop/config.json` `layout` [pre, core, post] with the core run `depth` times
  (orthogonal injection), one cache per visit, a head restricted to the music rows in the music stage.
- `qwen35.zig`: the shared Qwen3.5 layer stack (gated attention, GDN, refiners), used by the LM, the DiT's backbone and
  its two text towers. GDN falls back to `gdnRecurOps` off the GPU.
- `dit.zig`: conditions (prompt/lyrics towers, music embed, time embed, silence latents), the forward, the sampler.
- `decoder.zig`: the bottleneck, the up blocks as the reference's per-phase convolutions (a plain transposed conv runs
  out of memory on 8 GB), overlap-added chunks.
- `output.zig`: track gain to -16 LUFS (K-weighted, gated) and the 4x oversampled soft clip, both f64.

## Request contract
`prompt` (required), `lyrics`, `instrumental`, `vocal_language` ("en"), `bpm` [30, 300], `keyscale`,
`timesignature`, `duration_seconds` [5, 600] (omit it and the model picks, at least 30 s), `steps` [1, 100], `seed`
(42). `task` other than `text2music`, `src_audio`, `ref_audio`, `cover_strength`, `cover_noise_strength` and
`track_classes` are named refusals.

## Rules
- Given fields are FORCED into the plan, as the reference does: the plan is cut at the first given field's line and
  the given value is written in; the model continues from there.
- A plan that does not close, does not parse, or has no usable duration is drawn again with a new seed, 5 tries.
- The language passed to the DiT is the plan's, else `vocal_language`; the reference's py3langid guess on the lyrics
  is not ported.
- The plan and music stages sample on the host from read-back logits, with the reference's presets (plan 1.0/30/0.9, music
  1.0/100/0.95 with a 1.2 repetition penalty over the last 50 codes).
- The listening master runs in f64 on the host, like the reference's numpy.

## Attribution
ACE Music's model; the help, docs, README and the app's music screen credit "ACE Music" with a link to acemusic.ai.

## Fixtures
- `conformanceFixture`: an engineered 3-layer LM over a byte tokenizer (the plan closes at once, the given duration
  is forced), a 2-layer DiT at 64, the decoder at width 8. It makes a 5 s song of exactly 125 latents.
- Reference oracles: `tests/dump_acemusic_fixtures.py`.
