# voxcpm2 — VoxCPM2 on /v1/audio/speech

`voxcpm2` claims the sanitized MLX layout of `mlx-community/VoxCPM2-bf16`. A single model or indexed shards may contain dense BF16 or affine projections. The audio VAE stays F32.

- Match `mlx_audio/tts/models/voxcpm2` for `(instructions)input`, the 16 kHz reference prefix, finite scalar quantization, MiniCPM caches and CFG-Zero* sampling. Only the base LM and the two local stacks rotate Q/K.
- The decoder's stride-five transposed convolution sets output padding as well as trimming on the right. The resulting eight samples appear once at the end of a clip, never between windows.

## Parity

With a local Python environment containing mlx-audio 0.6.13 and the model already on disk, set `VOXCPM2_MODEL` to its directory and `VOXCPM2_ORACLE_DIR` to an existing scratch directory. Run the oracle and then the filtered tests on a real Mac.

```sh
python tests/voxcpm2_oracle.py "$VOXCPM2_ORACLE_DIR/vox-oracle.safetensors"
zig build test -j3 -Dtest-filter=voxcpm2
zig build -j3 -Doptimize=ReleaseFast -Dunits=true
bash tests/test_voxcpm2.sh
```
