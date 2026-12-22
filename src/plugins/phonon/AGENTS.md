# phonon

Gradium's Phonon text-to-speech (Kyutai Pocket TTS + Mimi decoder) on `/v1/audio/speech`: one 80 ms frame at a time,
24 kHz mono, f32. Pack: `gradium/phonon-31m-en`. Claims `gradium_phonon_tts`, or a configless-type `config.json`
with `flow_lm` + `mimi` + `lsd_decode_steps`.

## Files
- `plugin.zig`: the media table, the speech job (WAV, PCM, live PCM frames) and the tiny conformance pack.
- `model.zig`: the flow LM, the flow head, the Mimi decoder and the voice loading.
- `text.zig`: the SentencePiece unigram tokenizer and the sentence chunker.

## Request contract
`input` (or `text`, up to 4096 characters), `voice` (the pack's table, or `voices/<id>.safetensors` in the pack),
`language`, `temperature` (0-2, default 0.3), `seed`, `response_format` `wav` | `pcm`. Refused by name: `ref_audio`,
`warm_only`, `instructions`, a `speed` other than 1.

## Rules
- A voice id is a file name: only alphanumerics, `_` and `-`.
- Every decoder convolution carries its left edge across frames; a new text chunk starts a fresh `State`.

## Fixtures
- `conformanceFixture` (plugin.zig): a seeded pack at width 16.
- Oracle: `tests/test_phonon_tts.py` (live, against `ptts` on the CPU).
