# phonon

Gradium's Phonon text-to-speech (Kyutai Pocket TTS + Mimi decoder) on `/v1/audio/speech`: 80 ms frames, 24 kHz mono,
f32 on the CPU. Pack: `gradium/phonon-31m-en`. Claims `gradium_phonon_tts`, or a configless-type `config.json`
with `flow_lm` + `mimi` + `lsd_decode_steps`.

## Files
- `plugin.zig`: the media table, the speech job (WAV, PCM, live PCM frames) and the tiny conformance pack.
- `model.zig`: the flow LM, the flow head, the Mimi decoder and the voice loading.
- `math.zig`: matrix products (Accelerate on Apple, a portable loop elsewhere) and f32 vector functions.
- `weights.zig`: safetensors as f32.
- `text.zig`: the SentencePiece unigram tokenizer and the sentence chunker.

## Request contract
`input` (or `text`, up to 4096 characters), `voice` (the pack's table, or `voices/<id>.safetensors` in the pack),
`language`, `temperature` (0-2, default 0.3), `seed`, `response_format` `wav` | `pcm`. Refused by name: `ref_audio`,
`warm_only`, `instructions`, a `speed` other than 1.

## Rules
- **No MLX in this folder**: `MediaTable.beside` speaks on each request's connection thread while the inference thread
  runs a chat, and MLX has one caller. A failure is `job.failureBeside`: `job.failure` reads MLX's error latch.
- A `Model` is read-only once loaded; what an utterance writes lives in its `Stream`.
- Weights are stored `[in][out]`, the transpose of the checkpoint's: BLAS multiplies them faster that way.
- A voice id is a file name: only alphanumerics, `_` and `-`.
- Every decoder convolution carries its left edge across frames; a new text chunk resets the `State`.

## Fixtures
- `phonon: speech matches the reference on the tiny pack` (plugin.zig): samples recorded from the MLX implementation.
- `conformanceFixture` (plugin.zig): a seeded pack at width 16.
- Oracle: `tests/test_phonon_tts.py` (live, against `ptts` on the CPU).
