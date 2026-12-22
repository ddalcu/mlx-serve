# supertonic

Supertonic 3 text-to-speech on `/v1/audio/speech`: duration predictor, text encoder, 8-step flow and vocoder, one
phrase at a time, 31 languages. Pack: converted locally by `tests/convert_supertonic_weights.py` (8-bit, bf16 or fp32).

## Files
- `plugin.zig`: the media table, phrase splitting and the speech job.
- `model.zig`: the four networks. `fixture.zig`: the conformance pack.

## Request contract
`input` (up to 4096 characters), `voice` (`F1`-`F5`, `M1`-`M5`, default `F1`), `language` (default `en`), `speed`
(0.5-2, default 1.05), `seed`, `response_format` `wav` | `pcm`. Refused by name: `ref_audio`, `warm_only`,
`instructions`.

## Rules
- WAV is the native 44.1 kHz; `pcm` and streamed audio are 24 kHz (OpenAI's `pcm` rate, and the live frames').
- A quantized linear's width comes from its shapes; a layout `affineParamsFromGeometry` rejects fails by name.

## Fixtures
- `conformanceFixture` (fixture.zig): every network at width 16.
- Oracle: `tests/test_supertonic_tts.py` (live, optionally against an upstream WAV).
