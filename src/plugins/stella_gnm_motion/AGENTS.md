# stella_gnm_motion

Speech in, facial and head motion at the pack's rate (15 or 30 Hz) out: WavLM-base-plus or Qwen3-ASR's audio encoder, and a log-mel/prosody
frontend, condition a causal flow-matching transformer ("the reference" in the code is the model's own Python implementation, not published; neither are the weights).
Pack: `config.json`, `model.safetensors` (flow + the ears' projection, `wavlm_pca.*` whichever they are), and by its
`ears` key `wavlm.safetensors` (the default) or `qwen.safetensors` (a Qwen3-ASR pack's `audio_tower.*` as it is).

## Files
- `plugin.zig`: the media table (`.motion`), sessions, the tiny conformance pack, the parity test (`STELLA_GNM_PACK`).
- `config.zig`: claims, pack config, request parameters. `frontend.zig`: mel, prosody, resampler (CPU).
- `ears.zig`: either ears, their windows and reading times, the projection; Qwen's tower is `qwen3_asr/audio_tower.zig`,
  read at its middle and last layer. `wavlm.zig`: WavLM layers 0..10. `flow.zig`: the velocity network and the guided midpoint sampler.
- `stream.zig`: one timeline: rolling audio, live windows, history inpainting, AR(1) noise.
- `ane.zig`: a live chunk on the Neural Engine and the CPU, no MLX: the ears and all sampler steps as two fixed-size
  programs. `noise.zig`: MLX's normal draw on the CPU. Tested by `host/plugin_ane_motion_test.zig`, whose suite links the engine.

## Job contract
`inputs[0]` = the speaker's f32 mono PCM, `inputs[1]` = the partner's (optional); either may be empty. The body is
`config.Params`. The result = frame rate, first frame and frame count (u32 little-endian), then f32
`[frames][motion_dim]`.

## Rules
- What differs between packs comes from `config.json`, the 15 fps pack's values as defaults; the mel stays 60 Hz.
- A session keeps unit noise (AR(1) continues it) and tempers a copy; One-Euro filters the output only, so the history
  the flow is clamped to stays what it sampled.
- A request with no `session` is the reference's whole-clip path, one seeded draw; the parity test holds it.
- A session holds back `lookahead` frames until `final`, and re-runs the flow over its last 2.4 s clamped to what
  it emitted: that is what joins chunks without a jump.
- A live window's statistics are floored at speech level, else silence is normalized up into speech; a silent or
  never-heard side gets the values the model was trained on for absence (mel -2.5, prosody [-4,0,0,0], zero WavLM).
- Qwen's encoder starts a new position every second of its input, so its windows are whole seconds that end with the newest
  sample (at least 5 s, silence before the first), never more than its 8 s attention window at once. It takes no loudness
  floor: muting it below WavLM's cost very quiet speech its lip closures (9 % hit against 37 %).
- The pack's parity fixture was computed with MLX's TF32 matmuls, so its bars are loose on purpose; to check exactness,
  recompute the fixture and run both sides with `MLX_ENABLE_TF32=0` (they agree to 1e-5).
- A request of at most 10 s at 24 kHz (15 s at 16 kHz) is `GenRequest.live`: it runs between another job's steps, so it
  never yields itself. A longer clip yields after each WavLM piece and sampler step, but not with a `session`: a job run
  there could move or evict it.
- `beside` serves a session's audio, any length, of a 30 fps Qwen pack at 6 steps on the caller's thread, `step` everything else; both share the sessions,
  so MLX serves while the programs compile (20 s the first time on a machine), when they cannot be written and again after a failed run.
- A compile cannot be stopped, so an unload never waits for it: the thread that compiles frees what is left, and the next
  load's compile waits for that (`compiling`). The bill counts the programs' own fp16 copy of the weights.
- The programs take 96 frames and 5 s of audio. Everything in them looks back only, so a shorter chunk sits at the start,
  zeros behind it, and gets the exact same values.
- The Neural Engine computes in fp16: its built-in GELU is up to 7 % off near zero (`mil.zig` `erf` is not), and the ears'
  RMS norm needs two passes.
