# Benchmarks — mlx-serve decode by release

**Update rules — read before editing:**
- Results go into the tables ONLY. No text, no commentary, no per-release notes — `docs/gotchas/` carries the stories.
- **One table per machine** (Apple M4 Max 128 GB, Apple M5 Ultra 80c 256 GB, the x86 Linux box named in its heading). Do not update a table from any other machine (e.g. the M4 mini) — numbers across hardware are not comparable and one mixed column poisons the whole history.
- A cell is `./tests/bench.sh` decode tok/s (llmprobe `--bench-only`: warmup discarded, median of 3, its own code-completion prompt), mlx-serve ReleaseFast at its FASTEST config, with the speculative mode that engaged named beside the number. `·` = not measured that release.
- A table keeps its last 6 releases: a new column drops the oldest, and `speedup` is recomputed over what is left.
- Every column is llmprobe (26.8 on). The pre-26.8 columns from the old in-repo harness were dropped in 26.9.2 — they were never comparable cell to cell. `speedup` = first measured column vs the latest.

## Decode tok/s by release — Apple M4 Max 128 GB

| Model | 26.10.3 | 26.11.2 | 26.11.3 | 26.11.4 | 26.12.3 | 27.1.1 | speedup |
|---|---|---|---|---|---|---|---|
| Gemma 4 E4B 4b | 127 pld | 129 pld | 129 pld | 128 pld | 130 pld | 129 pld | +2% |
| Gemma 4 26B-A4B 4b | 128 pld | · | 128 pld | 128 pld | 128 pld | 129 pld | +1% |
| Qwen3.6 35B-A3B 4b (MTP) | 239 mtp | · | 236 mtp | · | 235 mtp | 247 mtp | +3% |
| Qwen3.8 27B 4b (ddalcu) | 106 dflash | · | 103 dflash | · | · | 118 splash | +11% |
| Qwen3.8 Flash-Next iQ-MLX 4.7bpw | · | 89 mtp | 88 mtp | 86 mtp | · | · | -3% |

## Decode tok/s by release — Apple M5 Ultra 80c 256 GB

| Model | llmprobe date (ET) | Ref. decode tok/s | Ref. prefill tok/s | 26.11.2 | 26.11.3 | 26.11.4 | 26.12.2 | 26.12.3 | 27.1.1 |
|---|---|---:|---:|---|---|---|---|---|---|
| Gemma 4 E4B 4b | 2026-12-12 | 196.0 | 9,605 | 199 pld | 197 pld | 197 pld | 199 pld | 196 pld | 199 pld |
| Gemma 4 26B-A4B 4b | 2026-12-12 | 184.7 | 8,810 | 189 pld | 184 pld | 186 pld | 188 pld | 185 pld | 190 pld |
| Qwen3.6 35B-A3B 4b (MTP) | 2026-12-12 | 404.7 | 10,760 | 439 mtp | 439 mtp | 436 mtp | 457 mtp | 405 mtp | 429 mtp |
| Qwen4 35B-A3B 8b (MTP) | 2026-12-12 | 259.0 | 10,863 | · | · | · | 236 mtp | 259 mtp | 282 mtp |
| Qwen4 35B-A3B oQ4e (MTP) | 2026-12-12 | 258.4 | 11,362 | · | · | · | 240 mtp | 258 mtp | 309 mtp |
| Qwen3.8 27B 4b (ddalcu) | 2026-12-12 | 267.6 | 2,466 | 243 dflash | 244 dflash | 250 dflash | 252 dflash | 268 dflash | 283 splash |
| Qwen3.8 Flash-Next iQ-MLX 4.7bpw | 2026-12-12 | 167.6 | 5,794 | 168 mtp | 168 mtp | 164 mtp | 155 mtp | 168 mtp | 171 mtp |
| Bonsai 2 27B 2b | 2026-10-07 | 90.8 | 1,741 | · | · | · | · | · | · |
| DeepSeek V4.1 Flash 1017 iQ-MLX 3.0bpw | 2026-11-28 | 98.5 | 4,060 | · | · | · | · | · | · |
| Gemma 3 12B 4b | 2026-10-25 | 114.1 | 3,800 | · | · | · | · | · | · |
| Gemma 4 12B 8b | 2026-11-03 | 72.5 | 3,521 | · | · | · | · | · | · |
| Gemma 4 E2B 4b | 2026-10-25 | 270.7 | 16,499 | · | · | · | · | · | · |
| GLM-5.3 Flash iQ-MLX 5.1bpw | 2026-11-23 | 82.7 | 2,296 | · | · | · | · | · | · |
| GPT-OSS 20B MXFP4-Q8 | 2026-11-03 | 181.2 | 9,268 | · | · | · | · | · | · |
| Inkling 2 Mini (original) | 2026-11-29 | 154.1 | 6,706 | · | · | · | · | · | · |
| Inkling 2 Mini 8b | 2026-11-29 | 209.4 | 6,733 | · | · | · | · | · | · |
| LFM2.5 2.6B 8b | 2026-10-25 | 281.2 | 19,315 | · | · | · | · | · | · |
| LFM2.5 2.6B MXFP4 | 2026-09-30 | 364.8 | 18,267 | · | · | · | · | · | · |
| LFM2.5 24B-A2B 4b | 2026-11-03 | 334.5 | 17,857 | · | · | · | · | · | · |
| LFM2.5 24B-A2B 8b | 2026-10-25 | 231.3 | 17,058 | · | · | · | · | · | · |
| LFM2.5 8B-A1B 8b | 2026-11-28 | 336.7 | 26,486 | · | · | · | · | · | · |
| LFM2.5 VL 1.6B 4b | 2026-10-25 | 823.6 | 40,401 | · | · | · | · | · | · |
| Ling 3.0 Tiny 4b | 2026-11-17 | 431.2 | 18,470 | · | · | · | · | · | · |
| Llama 3.2 3B Instruct 4b | 2026-10-25 | 339.1 | 12,951 | · | · | · | · | · | · |
| MiniCPM-V 4.7 1B 4b | 2026-10-25 | 514.9 | 35,883 | · | · | · | · | · | · |
| MiniCPM-V 4.7 35B-A3B 4b | 2026-10-25 | 179.8 | 10,395 | · | · | · | · | · | · |
| MiniCPM5 2B 8b | 2026-10-25 | 259.2 | 16,703 | · | · | · | · | · | · |
| Mistral 7B Instruct v0.3 4b | 2026-10-25 | 208.9 | 5,811 | · | · | · | · | · | · |
| Muse Glimmer 30B 8b | 2026-11-03 | 85.3 | 1,448 | · | · | · | · | · | · |
| Nemotron 3 Nano 4B 4b | 2026-10-25 | 296.5 | 6,520 | · | · | · | · | · | · |
| Nemotron 3.5 Lightning 30B-A3B 4b | 2026-11-23 | 413.5 | 7,331 | · | · | · | · | · | · |
| Qwen3 0.6B 4b | 2026-10-25 | 630.7 | 37,967 | · | · | · | · | · | · |
| Qwen3 4B Instruct 2507 4b | 2026-11-03 | 275.2 | 9,537 | · | · | · | · | · | · |
| Qwen3.5 0.8B 4b | 2026-10-25 | 693.0 | 35,879 | · | · | · | · | · | · |
| Qwen3.5 0.8B 8b | 2026-11-03 | 564.9 | 35,760 | · | · | · | · | · | · |
| Qwen3.5 4B 4b | 2026-11-28 | 282.5 | 10,074 | · | · | · | · | · | · |
| Qwen3.5 9B 4b | 2026-11-03 | 189.3 | 6,143 | · | · | · | · | · | · |
| Qwen3.8 27B 6b | 2026-10-05 | 197.4 | 1,718 | · | · | · | · | · | · |
| Qwen3.8 27B 8b | 2026-12-03 | 154.2 | 2,228 | · | · | · | · | · | · |
| Qwen3.8 Flash-Next 8b | 2026-10-16 | 138.2 | 5,248 | · | · | · | · | · | · |
| Qwen4 35B-A3B HINT8 (plugin) | 2026-12-12 | 211.5 | 18,473 | · | · | · | · | · | · |
| Qwen4 35B-A3B iQ-MLX 2.7bpw | 2026-12-09 | 254.0 | 11,236 | · | · | · | · | · | · |
| Qwen4 35B-A3B Uncensored AD 4b | 2026-12-09 | 250.6 | 11,397 | · | · | · | · | · | · |
| Qwen4 35B-A3B Uncensored AD 6b | 2026-12-09 | 201.1 | 10,376 | · | · | · | · | · | · |
| Spark X2.5 4B 8b | 2026-10-25 | 184.1 | 9,816 | · | · | · | · | · | · |
| DeepSeek V4.1 Flash 1017 GSQ-RCO Coder IQ2_XXS (MLX GGUF) | 2026-11-03 | 70.3 | 3,779 | · | · | · | · | · | · |
| DeepSeek V4.1 Flash 1017 GSQ-RCO IQ2_XXS (MLX GGUF) | 2026-11-03 | 69.4 | 3,357 | · | · | · | · | · | · |
| Gemma 4 12B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 94.6 | 3,556 | · | · | · | · | · | · |
| Gemma 4 26B-A4B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 158.8 | 7,390 | · | · | · | · | · | · |
| GPT-OSS 20B F16 (MLX GGUF) | 2026-11-03 | 179.0 | 9,318 | · | · | · | · | · | · |
| LFM2.5 24B-A2B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 291.6 | 16,699 | · | · | · | · | · | · |
| Muse Glimmer 30B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 61.9 | 1,549 | · | · | · | · | · | · |
| Nemotron 3 Nano 30B-A3B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 233.0 | 7,092 | · | · | · | · | · | · |
| Qwen3 30B-A3B Instruct 2507 UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 231.6 | 9,247 | · | · | · | · | · | · |
| Qwen3 4B Instruct 2507 UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 226.4 | 9,554 | · | · | · | · | · | · |
| Qwen3.5 0.8B Q8_0 (MLX GGUF) | 2026-11-03 | 604.3 | 34,230 | · | · | · | · | · | · |
| Qwen3.5 4B IQ4_NL (MLX GGUF) | 2026-11-03 | 229.4 | 9,681 | · | · | · | · | · | · |
| Qwen3.5 9B UD-IQ2_XXS (MLX GGUF) | 2026-11-03 | 203.8 | 5,896 | · | · | · | · | · | · |
| Qwen3.6 35B-A3B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 317.8 | 9,598 | · | · | · | · | · | · |
| Qwen3.8 27B GSQ-RCO IQ2_S (MLX GGUF) | 2026-11-03 | 61.7 | 1,732 | · | · | · | · | · | · |
| Qwen3.8 27B UD-IQ1_M (MLX GGUF) | 2026-11-03 | 73.1 | 1,755 | · | · | · | · | · | · |
| Qwen3.8 27B UD-Q4_K_XL (MLX GGUF) | 2026-11-03 | 46.8 | 1,770 | · | · | · | · | · | · |

## Decode tok/s by release — x86 Linux, RTX 5060 Ti 16 GB (CUDA 13), i5-12600K, 31 GB RAM

| Model | 26.10.2 | 26.10.3 |
|---|---|---|
| Gemma 4 E4B 4b | 105 pld | 108 pld |
