# voice_assessment

The three speech-mlx format 1 packs are independent FP32 models. Discovery needs the source and
matching weight file because these packs omit `model_type`. The request and response contract is
in `docs/api.md`, “Audio assessments”.

- `config.zig` owns discovery, caps and bills. The HTTP preflight and plugin share `sdk/media/assessment_request.zig`.
- `plugin.zig` decodes the clip and runs a single model. `wav2vec.zig` owns emotion2vec+ large and UTMOS22.
- `sdk/media/campplus.zig` reads the FunASR scale and shift directly. The Dots layout needs frozen
  batch normalization and a floor on variance. Keep the 192-d and 512-d output contracts separate.
- `tests/test_voice_assessment.sh` compares all outputs with the frozen speech-mlx oracle in `fixtures/`.
