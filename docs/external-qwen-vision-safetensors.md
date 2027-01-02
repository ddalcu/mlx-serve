# External Safetensors Vision Sidecars for Qwen3.8 and Qwen4Exp

This branch contains an experimental MLX-GGUF implementation for loading a Qwen vision tower from a model-local `model-vision.safetensors` file, alongside GGUF language-model weights.

It is shared as a practical reference for users who need external vision-weight loading with MLX-Serve on Apple Silicon. The code is not yet part of the upstream project.

## What this branch changes

The implementation extends four source files:

- `src/sdk/quant/gguf/arch/qwen4exp.zig`
- `src/sdk/quant/gguf/claim.zig`
- `src/sdk/quant/gguf/meta.zig`
- `src/sdk/weights/load.zig`

The changes:

1. Find `model-vision.safetensors` in the loaded GGUF model directory.
2. Read `<|video_pad|>`, `<|vision_start|>`, and `<|vision_end|>` token IDs from the GGUF tokenizer metadata instead of hard-coding token IDs.
3. Load the external Safetensors vision tensors into the MLX-GGUF weight map.
4. Include the external sidecar in model weight accounting.
5. Keep the text-only path when the external vision sidecar is absent.
6. Support a model-local `chat_template.jinja` override, with fallback to the template embedded in the GGUF.
7. Derive the vision output width from the GGUF model hidden size (`hp.base.hidden`) rather than assuming that every model uses 2560.

## Model-specific vision output widths

The tested model configurations use different visual feature widths:

| Model | Vision output width |
|---|---:|
| Qwen3.8 Flash Next AD-4.85 | 2560 |
| AtomicChat Qwen4-35B-A3B Uncensored AD-Q5_K_M v6 | 2048 |

Using a fixed width of 2560 for the Qwen4-35B model caused a reshape failure during image encoding. Deriving the width from the model metadata fixed that mismatch in the local tested build.

## Model directory layout

Place the external vision file in the same model directory that is passed to MLX-Serve as `--model`:

```text
model-directory/
├── model shard(s).gguf
├── model-vision.safetensors
├── preprocessor_config.json
└── chat_template.jinja        # optional; this model's own template
```

The template override is model-local. A Qwen4 model does not automatically borrow the Qwen3.8 AD-4.85 template from another directory. When no local `chat_template.jinja` is present, the GGUF-embedded template remains the fallback.

The standalone `model-vision.safetensors` file is not the same asset as an independent GGUF `mmproj` file; this implementation loads the Safetensors sidecar.

## Real hardware test report

Validated locally on:

- MacBook Pro with Apple M5 Max
- 128 GB unified memory
- macOS 27.x
- MLX-Serve 26.12.3 (custom local build)
- MLX 0.33.0
- Zig 0.17.1
- MLX-GGUF engine

### AtomicChat Qwen4-35B-A3B

Model: `AtomicChat Qwen4-35B-A3B Uncensored AD-Q5_K_M v6`

Observed server log:

- Loaded 333 tensors from `model-vision.safetensors`.
- Vision encoder initialized with `out_hidden=2048`.
- A 2048 × 1536 input image was decoded and resized to 1760 × 1312.
- Image preprocessing produced 2255 image tokens.
- The request entered the multimodal path and completed successfully.
- Generated 2482 output tokens.
- Observed prefill: approximately 2644 tokens/s.
- Observed decode: 87.3 tokens/s.
- Generation time: approximately 29.45 seconds.

### Qwen3.8 Flash Next AD-4.85

The same external Safetensors sidecar loading path was also validated locally with the Qwen3.8 AD-4.85 model and its 2560-wide vision output.

## Important validation status

The runtime results above are from a custom local MLX-Serve 26.12.3 build on the hardware listed above. The patch has been ported onto the current upstream `main` source snapshot in this branch, but that exact upstream-main branch has not yet been independently rebuilt and re-tested. Please treat it as an implementation/reference branch, not as an upstream-merged or officially supported feature.

Contributions, review, additional model testing, and improvements are welcome.
