# dots_tts_edit

Owns the speech-mlx conversion of `dots-studio/dots.tts.edit` (`zealerx/dots.tts.edit-mlx`). The plain speech model shares `dots_tts`, so check the edit repo in `source.json`.

- Record the test oracle with `tests/dump_dots_tts_edit.py`. The source VAE draw consumes the first random key before any DiT noise. Changing the draw order invalidates a seeded comparison.
- Preserve the float32 low-pass taps around SnakeBeta. Compare against both the reference latents and the end-to-end waveform, including relative RMS. Cosine similarity alone misses gain drift.
- Validate JSON token types before converting to Zig slices or integers. The host recognizes PCM only from a string. Keep the instruction unchanged in the prompt and decode entities only in the rendered target.
