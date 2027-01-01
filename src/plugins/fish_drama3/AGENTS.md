# Fish Audio Drama 3

Owns `fish_drama3` MLX speech packs with a Qwen3.5-MoE backbone, a temporal codebook tower and `codec.safetensors`. The upstream `fish_omni` FP8 layout needs conversion. Local reference pack: `zealerx/drama-3-mlx-4bit`.

- Tokenize each reference-bracket-v1 segment separately. The semantic token already selects codebook zero. Mix book one into the backbone and add books two through nine at tower entry. Prompt row i predicts row i+1, including across prefill windows.
- Keep DAC state across chunks but never across requests. The model can emit a final semantic zero before EOS. Hold that frame until the next token so it cannot reach live PCM as a click.

- Validate the entire prompt plan before the first progress report. Reports commit HTTP headers, and an empty take can leave either history slot pointing to an older chunk.

- A reusable prefix ends at the system boundary and includes the fixed first user label as lookahead. Retain the recurrent, attention and temporal caches together within a single request.
- Tagged turns charge the speaker tag, space and joining newline against 300 UTF-8 bytes. This deliberately differs from mlx-audio at the limit. Protected cue spans stay intact.

## Parity

Repeat with the mixed and BF16 packs. Set `DRAMA3_MODEL` to a local pack, `DRAMA3_FIXTURE` to a fresh scratch .safetensors path and `DRAMA3_CODEC_FIXTURE` to a scratch directory. With mlx-audio in the oracle environment:

```sh
python tests/dump_fish_drama3.py "$DRAMA3_MODEL" "$DRAMA3_FIXTURE"
python tests/dump_drama3_codec.py "$DRAMA3_MODEL" "$DRAMA3_CODEC_FIXTURE"
zig build test -Dtest-filter=fish_drama3
zig build -Doptimize=ReleaseFast -Dunits=true
bash tests/test_fish_drama3.sh
```

Compare teacher-forced logits per head and codec output on identical inputs. Random draws are local to a request and do not reproduce Python's random stream.
