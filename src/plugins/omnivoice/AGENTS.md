# omnivoice

OmniVoice (k2-fsa, Apache-2.0) on `/v1/audio/speech`: zero-shot TTS in 646 languages. A Qwen3-0.6B trunk reads
[style | text | target] with NO causal mask; 32 masked-diffusion steps unmask 8 codebooks of 1025 classes (the last
is the mask); the Higgs Audio v2 tokenizer's acoustic decoder (DAC) turns the codes into 24 kHz mono. Packs:
`mlx-community/OmniVoice-bf16`, `commandeaw/OmniVoice-MLX-8bit` (mlx-community's layout, affine 8-bit) and the
release `k2-fsa/OmniVoice` (f32, `llm.` prefix, one 8200-row audio table and one head).

## Files
- `plugin.zig`: the media table and request contract; the tiny packs (`fixtureOf`: both layouts, 8-bit, dense twin).
- `config.zig`: claims (`model_type: omnivoice`, complete once `audio_tokenizer/model.safetensors` lands), bills, geometry.
- `model.zig`: trunk, guided scoring, unmasking, codec decoder, long speech in chunks.
- `text.zig`: duration estimate, `_combine_text`, non-verbal tags, punctuation chunker, voice-design instruct check.
- `audio.zig`: silence removal, peak to 0.5, fades and padding, chunk cross-fade. `languages.zig`: 646 ids + names.

## Request contract
`input` (or `text`); `language`: an id (exact) or a name (any case); absent, empty, `auto` or `none` = none; anything
else a named 400. `instructions`: comma-separated voice-design items in English or Chinese (gender, age, pitch, whisper,
English accent, Chinese dialect); an unknown item, two of one kind, or a dialect beside an accent is a named 400.
`speed` 0.25-4, `duration` 0.04-300 s (overrides the estimate), `seed` (the Gumbel position noise; absent = 0). At
most 300 s of speech. `ref_audio` (cloning: needs the HuBERT + DAC encoders) and any `voice` but `default` are named 400s.

## Rules
- The trunk attends BOTH ways (positions 0..L-1); the unconditional pass is the target alone at positions 0..T-1.
- Guidance mixes log-softmaxes and renormalizes over all 1025 classes BEFORE the mask leaves argmax and confidence.
- The schedule's `t_shift` warp runs in f32 like torch (`schedule` test); the last step takes the remainder.
- Past 30 s of estimated speech: ~15 s chunks, chunk 0 plain, each later one with chunk 0's codes and text as its
  reference (and `<|denoise|>`); chunks decode alone and cross-fade.
- Codec: ConvTranspose `output_padding = stride % 2`, no `tanh`; `project_out` and `fc2` fold into one f32 table per codebook.

## Fixtures
- `conformanceFixture`: hidden 32, one layer, byte tokenizer with the seven specials at 256-262, codec width 32 at
  the published strides. `model.zig` checks k2-fsa's f32 layout against the bf16 pack and 8-bit against its dense twin.
