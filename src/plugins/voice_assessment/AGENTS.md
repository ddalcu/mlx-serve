# voice_assessment

The three speech-mlx format 1 packs are independent FP32 models. Discovery needs the source and
matching weight file because these packs omit `model_type`. The request and response contract is
in `docs/api.md`, “Audio assessments”.

- `config.zig` owns discovery, caps and bills. The HTTP preflight and plugin share `sdk/media/assessment_request.zig`.
- `plugin.zig` decodes the clip and runs a single model. `wav2vec.zig` owns emotion2vec+ large and UTMOS22.
- `sdk/media/campplus.zig` reads the FunASR scale and shift directly. The Dots layout needs frozen
  batch normalization and a floor on variance. Keep the 192-d and 512-d output contracts separate.
- `tests/test_voice_assessment.sh` compares all outputs with the frozen speech-mlx oracle in `fixtures/`.
- Keep socket and chat boundaries on the inference thread. Offload bounded resampling blocks with the full input and an absolute output index so filter taps and phase stay continuous.
- Set `VOICE_ASSESSMENT_MODELS` to the parent of `zealerx/` for real-weight cancellation tests. Set `SPEECH_MLX_PYTHON` for the extended HTTP oracle with all three packs installed.
