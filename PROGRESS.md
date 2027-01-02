# M3 Ultra Phase 4 — 4078ee07
1. Restore non-M3 paths; verify GroupCost, Engram limits, BG4 and profile builds.
2. Fix benchmark repeats, launcher and filters; validate argument boundaries and sample counts.
3. Reuse portable attention math with per-slot inputs; compare mixed slots against solo on GPU.
4. Measure gated candidates vs baseline. Keep only reproducible speed wins; check production ready.
Review: swap already in use. Record deltas and load. Include zero K, unequal lengths, ring wrap and fallback. Avoid relying on idle conditions or restarting production without recovery.

Phase 4 (Dec 18): fixed device gates, launcher and benchmark sampling. Pre-rebase 4078ee07 vs portable batch candidate: 24/24 greedy outputs matched, candidate quality 11/11 and 129K needle passed. Four-stream fixed-input median 92.26 -> 91.31 tok/s (6 runs); ordinary 103.15 -> 100.60 (4 runs). No confirmed speed win or direct dispatch trace. Withdrew portable path (saved zig-out-m3/phase4/portable.patch). Production restored ready PID 3577. Rebased 11 commits onto ebb2ddd4, HEAD f89d777a. Rechecking builds and contracts. Lossless trial uses model 24eafd8016104064c8fd9941bf22a9a8b6531186 under zig-out-m3/phase4/lossless/models; require verified marker, ready idle production, same binary for both runs, restore production in finally.

Dec 18: profile6 passed, M3 contracts 9/9; idx_score pool nonfinite classes still differ off NAX (nonblocking). Lossless trial completed, both models 11/11 plus 10K/42K needles, results in docs/m3-ultra.md. Production 256GB-v3 restored and verified ready on 8080 PID 5888. No production switch.


Dec 18 lossless M3 optimization: added M3-only grouped MXFP4/MXFP8 decode MoE kernels (up to 4 duplicate rows share weight decode; shared MXFP8 down decoded once per block), gated by isM3Ultra and MLX_SERVE_DSV41_MOE_M3 (default on). Bit-exact test rows 1..8 x random/shared_all/disjoint passed. A/B same binary eab05023: text 93.0 -> 107.0 tok/s (+15.1%), code 89.0 -> 97.5 (+9.6%), prefill ~1082/1160 unchanged, 4-stream 114.0 unchanged; quality 11/11 and 8/8 answer hashes identical; swap unchanged. check-m3-profile.sh passed (generic/M3 builds, targets, M3 contracts 9/9). Raw: zig-out-m3/lossless-opt/g4-*. Production restored ready PID 9707 (256GB-v3). Next: prefill/parallel untouched; consider M3 dense MXFP8/BF16 GEMM or wo_a grouped prefill kernels.


Tried M3 8-row chunking for multi-stream verify blocks (>8 rows, observed 12-24 rows in 4-stream benchmark). Single-stream stayed 108.0/98.5 tok/s, quality 11/11, answers 8/8, but parallel4 regressed 114.6 -> 110.85 (2-run medians) vs portable chain, so reverted (helper and test removed). Keep rows >8 on existing MLX gather chain. Rebuilt M3 binary 80da0def8d9b447a; grouped bit-exact test passes.


Tried extending expert row grouping from 4 to 8 rows. Bit-exact test rows 1..8 passed, but A/B under noisy host load showed no clear gain (group8 text 105/106/105, code 81/96/96, parallel 114.4 vs earlier group4 107/97.5/114.0; group4 rerun was polluted by 50/70 tok/s outliers). Kept the simpler 4-row grouping (fewer register-heavy instantiations). Current source reverted to group4; targeted test 36/36 passes. Next if pursuing further: prefill M3 dense MXFP8/BF16 or MXFP4 gather kernels; parallel rows>8 MLX chain retained.

Dec 18: kept SIMD ballot lookup in M3 down; see docs/m3-ultra.md for ABBA and full-text caveats. M3 profile f108660922c0be78. No global QMV change: synthetic wo_b (N=5120 K=8192) 1 row 42.44→30.75 µs, 6 rows 44.91→73.50 µs. Temporary probes removed, logs in zig-out-m3/lossless-opt. `zig build check`: 25/25 steps succeeded. `zig build test-llm`: 1289/1433 tests passed (144 skipped), off-NAX nonfinite diagnostics including idx_score remain. `scripts/check-m3-profile.sh`: m3 profile check passed; M3 contracts 9/9. Old production restored ready PID 20844. No corpus NLL/top-1 run. Next focus: >8-row gather; do not infer a four-stream speedup from the decode win.

Dec 18 follow-up ordered experiments after 110/100 tok/s:
- Real-model DSpark group trace (34 rounds): 4 states 20-24 rows verify 118-135 ms, draft ~10 ms, kept 14-20; 2 states 10 rows ~89 ms. Existing cost scaling follows measured verify within a few ms at saturated rows. No policy change.
- Tried M3 sorted-slot MXFP4 kernels (up/down sharing runs of up to 4 slots, 18-24 rows): numerical test passed (up close, routed down rel RMS <0.005), 4-stream 115.7 -> 108.65 tok/s (verify 125 -> 145 ms). Reverted; sources unchanged. Raw under zig-out-m3/lossless-opt/step3 and p-m3sorted.
- MXFP8/row-QMV dispatch experiments: wide qmv_fast head at 24 rows 115.7 -> 112.25 tok/s, at 6 rows 110/100 -> 101/92 tok/s; rowQmv for Lossless wo_a/wo_b at 6 rows 110/100 -> 94.5/87 tok/s. Reverted. Synthetic QMV probe (wo_b 1/4 rows faster, 6/8 slower) not reachable profitably in actual decode path.
- Prefill wide-sort bypass test: 10K 1082 vs 1082, 42K 1160 -> 1153 tok/s; reverted. MoE sort threshold 9 vs 18: parallel 115.7 -> 116.75 (noise); threshold 0 regressed 115.7 -> 93.65 (sorted path retained). downCols NC=8 and up_threads=128: no ubench gain (NC=8 slower down 57 -> 61 us), reverted.
Baseline source restored; final M3 binary ff39b56bdaa822cc and generic/M3 profile check rerun.

M3 Ultra MXFP4 prefill plan (Dec 18):
1. [done] Confirm sorted bank layout/dispatch, save ff39 baseline, verify production ready.
2. Add a failing M3 kernel contract, implement BF16 MMA with FP32 accumulation, compare mapped gate/up and direct down against f64 and MLX.
3. Gate Lossless wide dispatch, run build/checks, then same-binary prefill A/B and restore 8080. Keep opt-in unless speed and quality pass.
2. [done] Red: missing M3_FP4_MMA. Added mapped/direct contracts (11/11 total), synthetic MLX comparison rel RMS 0.00000000 at K=5120/2304. Check 25/25, ReleaseFast profile 15/15.
3. Initial B/A b3100d80 (mma-b1, mma-a1): 958/1033 vs 1083/1160 tok/s. Both quality 11/11 and Needle 6/6. Trace confirmed both projections (30720 slots). Production restored. Test expert-aligned tiles before finalizing.
3. [done] Expert-aligned 32x32 (mma-c1) 978/1054, 32x64 padded (mma-d1) 985/1057 tok/s. Both quality 11/11 and Needle 6/6. Retain 32x64 as opt-in MLX_SERVE_DSV41_PREFILL_M3=1; default off. Production 8080 ready, swap 172.38 MiB after trials.
Review: fixed reserved 0xff NaN (red then green), added wide on/off parity, fallback and tile/scale edges; second pass approved. Final 49e5962759d3ee6c: check 25/25, targeted 36/36, scripts/check-m3-profile.sh passed (M3 contract 11/11), full test-llm 1290/1434 passed, 144 skipped, git diff --check clean. Timings precede reserved-code fix.
Preill focus (Dec 18): no 4-stream work; long prompts prioritized and RAM up to the limit allowed.
- Engram LRU 64 GiB: 10K/42K prefill unchanged at 1077-1084 / 1160-1162 tok/s. 128 GiB (131071 MiB) raised
  10K to 1130-1132 with 42K flat at 1161-1162, quality 11/11. Resident 326.3 -> 446.6 GB, swap unchanged.
  Cause traced from server logs: at 128 GiB the prompt width fell from 16384 to 8192 (`[repro] width=8192`),
  avoiding `wide reserve disarm: misses=6 miss_MB=4326`; smaller LRUs kept width=16384.
- Explicit `--prefill-chunk 8192` with default 16 GiB LRU reproduced 1130-1131 / 1162 tok/s, quality 11/11;
  4096 gave 1120 / 1154. Keep 16 GiB LRU (no need for the extra 112 GiB allocation); set M3 profile
  `dsv41PrefillChunkMaxFor` back to 8192 and update its ModelConfig test. Timings are sequential same-machine
  trials, not interleaved; binary/profile check and full tests after this edit.

Final for chunk-width change: generic + M3 profile builds, lint, targeted tests and M3 contracts passed via
`scripts/check-m3-profile.sh`. Default (no env, LRU 16 GiB) measured 10K 1129-1131 / 42K 1163-1164 tok/s,
quality 11/11; server logged width=8192. Registered new M3 metal files and refreshed stale bg4_v3 digest in
src/kernels/digests.txt (digest tests 38/38). Full test-core: 3686/3758 passed, 72 skipped, rc 0; full
test-llm: 1290/1434 passed, 144 skipped, rc 0. M3 binary SHA-256 4e2f81a385bcd62c9eb21af74cbd002c05083a8a09b2aca474c6d66d869cac38.
Old production model ready on 8080, swap 172.38 MiB; no push or commit.
