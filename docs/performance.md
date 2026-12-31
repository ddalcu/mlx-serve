[English](performance.md) · [简体中文](zh-CN/performance.md)

# Performance & tuning

Apple M4 Max, identical weights per engine. [benchmarks.md](../benchmarks.md) tracks decode tok/s release by release, plus the current head-to-head against other engines. Numbers come from `tests/bench.sh`, which boots the server and lets [llmprobe](https://github.com/ddalcu/llmprobe) take them: warmup discarded, median of three, same protocol for everyone.

![mlx-serve vs LM Studio · oMLX · MTPLX — Gemma 4 + Qwen 3.6, code completion (M4 Max)](perf-vs-engines.png)

*Code completion decode tok/s, v26.8.3, against LM Studio 0.4.19+2, oMLX 0.5.2 and MTPLX 2.5.3. Every bar is that engine on its **shipping defaults** — llmprobe measures the server that is running, so there is no best-config collapse and no per-model tuning. All four engines load the identical MLX weight files. MTPLX shows 0 where it can't run (it needs its own MTP artifacts), and LM Studio is absent on two rows it has no copy of. Geomean decode: **+26% over LM Studio** across the four shared models and **+25% over oMLX** across all six, with prefill +36% and +10%. The two head-to-heads that matter are on the competitors' own checkpoints: **+23% decode over oMLX** on its oQ4e (prefill level), and **+10% decode / +17% prefill over MTPLX** on its own MTPLX-Optimized build.*

## Speculative decoding

Four flavors, all greedy-equivalent (byte-identical at temp=0 within the first 30 tokens; mathematically exact at temp > 0 via the Leviathan probability-ratio sampler):

- **Native MTP** (Qwen 3.5/3.6/3.8) — checkpoints with a trained multi-token-prediction head (sidecar or baked in, like the Qwen 3.8 27B build) draft with the model's *own* head, with a controller that self-tunes depth per request. MoE sidecars supported. Auto-loads, zero setup.
- **DFlash draft companions** — a model folder can ship its own `drafter/` block-draft companion (the Muse-Glimmer builds do); the server loads it with the model, switching models keeps the speedup, and the draft size adapts to the Mac. About 2x on Muse-Glimmer. `--no-drafter` turns it off.
- **PLD** (Prompt Lookup Decoding) — model-agnostic n-gram match in `prompt + generated_tokens`. Default-on, no per-model setup. Wins on agent loops, RAG and code editing, anywhere the answer echoes the prompt.
- **Gemma 4 assistant drafter** — Google's small 4-layer cross-attention drafters, opt-in via `--drafter <dir>`. Cross-attends into the target's KV cache, so no weights are duplicated.

All four share an **adaptive prompt-time gate**: a 3-gram repetition score auto-disables speculation on novel content, so creative writing and one-shot Q&A run at parity instead of paying verify overhead. A **runtime acceptance gate** disables speculation mid-decode if per-draft acceptance falls below break-even, sticky for the rest of the request. Both apply across all four API surfaces, streaming and non-streaming, including requests with tools. Agentic tool loops are speculative decoding's best workload.

## Long context

Since v26.8.6, sliding-window models trim every attention read to their window: prompt chunks and speculative steps too, not just single-token decode. Nothing to turn on. Measured against v26.8.5 on an M4 Max, median of three runs per point:

| Model | | 16k context | 64k context |
|---|---|---|---|
| Muse-Glimmer 30B 4-bit | decode | 24.7 → **40.2 tok/s** | 8.6 → **21.0 tok/s** |
| Laguna XS 2.1 NVFP4 | prompt | 609 → **774 tok/s** | 236 → **540 tok/s** |
| Laguna XS 2.1 NVFP4 | decode | 62.7 → **77.7 tok/s** | 34.9 → **46.8 tok/s** |

The gain grows with the conversation; below roughly 8k there is nothing to trim yet.

## Int8 Q/K prefill attention (NAX GPUs)

Pass `--int8-qk` to run the causal prefill attention of dense Qwen 3.5/3.6/3.8 models with int8 Q and K. The option is **off by default** and **lossy**. It needs a GPU with neural accelerators (M5-class and later).

The route quantizes Q per 64 rows and K per 32 keys, after it removes each head's mean key, and multiplies them in int8. P and V stay in half precision. Decode and prompt widths under 64 rows keep the stock kernels. A model whose prefill does not use the head-dim-256 causal path does not take the route: Flash-Next (`qwen4_exp`) switches to its own sparse attention past 2,048 tokens. Gemma and Spark take it when the variable is set, but quality was measured on the Qwen3.8 27B only.

Qwen3.8-27B 4-bit on an M5 Ultra (256 GB), one request per cell, `--no-mtp --max-concurrent 1`, prefill tok/s, two boots per arm (A B B A):

| Keys | Off | On | Gain |
|---|---|---|---|
| 8k | 1,544.1 / 1,540.2 | 1,543.3 / 1,546.9 | +0.2% |
| 32k | 1,387.5 / 1,387.1 | 1,419.0 / 1,439.7 | +3.0% |
| 64k | 1,215.5 / 1,214.4 | 1,301.6 / 1,300.2 | +7.1% |
| 128k | 947.8 / 949.8 | 1,080.4 / 1,084.6 | +14.1% |

Attention is a larger share of a longer prefill, so the gain grows with context and is nil at 8k.

Against the route off, a 23,311-token echo NLL (measured on an M5 Max, 128 GB) moves by +0.001 nats and teacher-forced top-1 agreement is 98.3%. On a 113,784-token text the NLL moves by +0.0003 nats with no drift from 0 to 114k tokens. Greedy 64-token continuations after three prompts of 10k to 17k tokens match the stock path on two and diverge at token 48 on the third.

When the route runs, the server logs `[attn] int8 QK hd-256 prefill attention engaged (--int8-qk; lossy)` once.

## Int8 prefill projections (NAX GPUs, with a DFlash drafter)

When a DFlash drafter binds to a dense Qwen 3.5/3.6/3.8 pack on an M5-class GPU, the trunk's projections are re-laid out for the drafter's exact verify kernels, and prompts past 128 rows read them with int8 activations. It is **on by default** and **lossy**. Set `"int8_prefill": false` in the model's settings (Model Settings ▸ Int8 prefill ▸ Off) to turn it off. 5-bit packs keep the fp prefill.

Qwen3.8-27B on an M5 Ultra: prefill +27% at 4-bit (1,934 → 2,463 tok/s) and +34% at 8-bit (1,788 → 2,396 tok/s), decode level. Over 6,278 echoed positions perplexity is unchanged, KLD is about 0.0013, and top-1 agreement is 97.5–98%.

The same pack with no drafter bound prefills in full precision. When you A/B a drafter, compare prompt numerics with `int8_prefill: false` on both arms; speculation itself is exact. A load with the int8 prefill keeps its SSD prompt cache under its own root. When the route runs, the server logs `[lane] int8 prefill engaged` once.

## Tuning

The defaults are already the fast path. **If you have plenty of RAM, the fastest configuration is the one you get out of the box.** Every speed-relevant knob is a memory-for-speed trade in one direction or the other.

| Knob (CLI flag / Settings) | Default | What it does to speed | Flip it when… |
|---|---|---|---|
| **KV cache quantization** (`--kv-quant`) | off | ≈ **−10% decode** at 2–4K context; at long context the fused packed reads (auto from 8K) cut the penalty to ≈ −18% at 42K (was −47%). Saves ~2× (`8`), ~4× (`4`), or 7/16 (`sym8gs16`: 9/16 of dense bf16, symmetric INT8 gs=16 with fp16 scales and direct Qwen4 QSA packed kernels). | …memory is the constraint: long contexts or big models on a 16 GB Mac, or near-bf16 8-bit KV on Qwen4 QSA. |
| **PLD** (`--pld`) | on | Large wins on agent loops, code editing and RAG. Auto-gates itself off on novel prose. | Leave on. `--no-pld` only for apples-to-apples benchmarks. |
| **Sampling** (`temperature` / `top_p` / `top_k`) | model defaults | Full sampling costs **~6% decode** vs greedy. | Temp 0 for benchmarks; keep sampling for chat quality. |
| **Continuous batching** (`--max-concurrent`) | 1 | ~1.6× *total* throughput at 4-way on dense models, at some per-request latency cost. | …several clients share the server. |
| **Prefix cache** (`--prefix-cache-entries/-mem`) | on | Repeated system prompts and multi-turn chats skip re-prefill. | Leave on. Cap entries on RAM-tight Macs (the app does this automatically). |
| **Native MTP** (auto when the checkpoint ships a sidecar) | on | Large gains on code and coding-agent loops. | Leave on. `--no-mtp` for benchmarks; per-request `enable_mtp` opts MoE trunks in. |
| **Drafter** (`--drafter`) | auto in the app | Big gains on Gemma 4 dense code-edit loops (+52% on E4B code, 117 → 178 tok/s). The app downloads and pairs the drafter with dense Gemma 4 models by itself; on the CLI it stays opt-in. | Leave on. The Settings toggle turns auto-pairing off. |
| **Fast decode for bf16-attention models** (`--no-decode-attn-quant` to disable) | on | Serves dense bf16 attention weights through a decode-only quantized copy: −23% per-token time on models that ship bf16 attention (poolside Laguna). Prefill keeps the dense weights. Can vary output wording slightly on those models; quantized checkpoints are unaffected. | …you want output on such a model to match the fully dense path byte for byte. |

Building from source? **Always `zig build -Doptimize=ReleaseFast`.** A bare `zig build` produces a Debug binary that's 2–4× slower and looks like a regression.
