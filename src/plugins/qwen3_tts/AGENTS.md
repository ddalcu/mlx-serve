# qwen3_tts

Qwen3-TTS (12 Hz) on `/v1/audio/speech`: a Qwen3 talker writes codebook 0 per frame, a 5-layer code predictor the
other 15, the speech tokenizer's decoder turns 16 codebooks into 24 kHz mono. The checkpoint's `tts_model_type` says
what sets the voice: `base` clones a clip (ECAPA-TDNN speaker encoder, plus its codes and transcript), `custom_voice` has built-in speakers,
`voice_design` reads a description. Packs: `mlx-community/Qwen3-TTS-12Hz-{0.6B,1.7B}-{Base,CustomVoice,VoiceDesign}-{8bit,bf16}`.

## Files
- `plugin.zig`: the media table (speech and warm-up jobs) and the tiny conformance pack.
- `config.zig`: claims (`model_type: qwen3_tts`, complete once `speech_tokenizer/model.safetensors` lands), bills.
- `tts.zig`: talker, code predictor (compiled chain, KV-cached steps), speaker encoder + clone cache, codec decoder.
- `encoder.zig`: the speech tokenizer's encoder (Mimi), clip samples → 16 codes a frame; loaded per clip, then freed.

## Request contract
`input` (or `text`), `ref_audio` (base64 24 kHz mono PCM16 WAV: clones on a checkpoint with a speaker encoder; an
unusable one (bad base64, undecodable WAV, under 0.1 s, no speaker encoder) is a named 400, empty or absent = the plain
voice; without `ref_text` only its first 30 s are read, since the app sends a chosen clip whole), `ref_text` (what
`ref_audio` says: the talker continues the clip, delivery included; a named 400 over 30 s, without
`ref_audio` or on a pack with no `encoder.*` in `speech_tokenizer/`), `warm_only` (embed + cache
`ref_audio` without synthesizing, and its codes with `ref_text`; answers `{"warmed":true,"cache":"hit"|"miss"}`, a hit
only when all of it was cached; 8 clips, least recently used out), `language` (a `talker_config.codec_language_id` name, any case, dialects
excluded: the codec prefix becomes `[think, think_bos, <id>, think_eos]`; absent or `auto` = the auto prefix; anything
else a named 400), `seed` (the sampler's; absent = 0). `input`, `ref_text` and `instructions` are at most 4096
characters each (a named 400). Generation stops at codec EOS or 2048 frames.

Voice controls are honoured or refused by name, never dropped:
- `voice` (or `speaker`): on CustomVoice a `talker_config.spk_id` name (any case), REQUIRED; the 400 lists the
  names. A dialect voice (`spk_is_dialect`) speaks its dialect under `auto` or Chinese. Elsewhere only absent, empty
  or `default`.
- `instructions`: a VoiceDesign's voice description (REQUIRED there) or a 1.7B CustomVoice's style; a named 400 on
  Base and on 0.6B CustomVoice (the reference drops it there).

## Rules
- `TimeDelayNetBlock` = conv + IMPLICIT ReLU.
- Embedding lookups reshape to the TABLE's width (0.6B's text table is wider than its talker; the projection bridges).
- A voice is ONE codec-prefix position (the codec stream grows 5 → 6): a clone's ECAPA embedding or a built-in
  speaker's row of the codec table. `instructions` are a `user` turn through the text projection, ahead of the role.
- Base streams its text (first token in the prefix, one a frame after); VoiceDesign and CustomVoice read ALL of it in
  the prefix, the reference's default for them (`TtsModel.prefill`).
- A transcript clone is the reference's STREAMING in-context prompt (`clipPrompt`; mlx-audio runs the other layout with a
  higher repetition penalty). The codes depend on the clip alone, so a changed `ref_text` still hits the cache.
- The encoder's transformer and quantizer run on the CPU: TF32 matmuls on an M5 GPU changed 1 code in 20.
- The decode reads up to 72 of the clip's last frames ahead of the new ones and cuts them off (`decodeAfter`).
- The codec decoder's geometry is `speech_tokenizer/config.json`'s `decoder_config` (published values = defaults).
- **Fused q|k|v and gate|up rows serve L==1 only** (`QwenLayer.fuseRows`, GPU stream, quantized, no bias); prefill reads the
  parts, which are row views of the joined buffer (nothing resident twice).
- **The frame loop is CPU graph-build bound** and pipelined: frame f+1 is `async_eval`ed before frame f's codes are read, so
  the repetition history is a GPU `seen` row and the frame built behind EOS is dropped unread. Greedy and seeded output
  stays byte-identical to the unpipelined loop.

- The codec decoder's four upsampling blocks run f16 on a GPU stream (`CodecDecoder.dt`; f32 elsewhere): the Snake math stays
  f32 inside the `oobleck` kernels, a unit's conv bias folds into the next Snake and its residual add into the one after
  (`snakeResidual`), the k=1 conv is a matmul and the causal transposed conv a polyphase matmul + overlap-add
  (`convTUp`: oobleck's `convT1Overlap` crops both sides, Qwen's trims only the right). Bar vs f32: cos > 0.999, rms within 1%.
- The compiled predictor chain is slower than the KV-cached steps.

## Shared blocks
- `sdk/blocks/mlp/gelu.geluErf` (ConvNeXt GELU), `sdk/blocks/vae/snake.snakeBetaLog` (decoder SnakeBeta), `sdk/blocks/vae/oobleck`
  (fused Snake + Snake-residual kernels, `repackConvT1Weight`).

## Levers
Diag `tts-trace` only.

## Fixtures
- `conformanceFixture`: talker + predictor at hidden 32 (one layer each), byte-level tokenizer, decoder at latent
  16 / decoder 32; the codec head's EOS bias keeps a seeded job to a few frames.
- Live: `tests/test_tts.sh` (any kind of pack), `test_tts_quant.sh`, `test_tts_clone_cache.sh`.
- `tinyPack(.speaker, .codes)` adds a tiny ECAPA and Mimi encoder for the clone tests.
- Oracles: `tests/dump_qwen3_tts_voice_fixture.py` (mlx-audio) → `a voice prefix matches the reference`;
  `tests/dump_qwen3_tts_icl_fixture.py` (Qwen's package) → `a transcript clone matches the reference`.
