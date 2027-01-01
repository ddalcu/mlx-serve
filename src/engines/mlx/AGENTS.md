# engines/mlx/ — our engine

Scheduler, loading, memory bills, batching, KV, sampling. One bullet is one rule, at most 360 characters. Stories: `docs/gotchas/engine-mlx.md`.
Next door: prefix cache `cache/AGENTS.md`, spec decode `spec/AGENTS.md`, kernels and numerics `src/sdk/AGENTS.md`.

## Loading and residency

- **A missing tensor is a load ERROR, never `unreachable`** (`error.MissingWeight` → named 503). Failures cross the inference thread by NAME (`loadErrorFromName`). One the user fixes outside the pack (memory, an absent worker) leaves the entry `.unloaded` (`failureRetries`).
- **An error a caller tells apart after a cross-unit call** (`modules.call`, the engine table) is in `err_name.Known`, else it arrives as `EngineFailed`.
- **A weight is LAZY until evaluated**: force-eval at init; `mlx_compile` re-runs a captured lazy load per call. Never eager-load every tensor instead: lazy loads are how unused heads cost nothing.
- **A new build serves its own warm requests on a model's first load** (`warm_requests.zig`): a kernel compiles at first use, one variant per row count, prompt size, cache state and spec mode. A new variant axis needs a request that selects it. Guard: `tests/test_first_request_compiles.sh`.
- **`ModelTable.ready` is called once, after the load's own requests**: warm-only work stops there. A new table field goes past `ModelTable.min_size`, so a plugin built before it still loads.
- **`modelDiskBytes` bills the shards the INDEX names**; an index naming no shard on disk is stale, not a filter (`indexShardSet` → null).
- **Tokenizer-derived config is set in one place for both load paths** (`ModelConfig.applyTokenizer`).
- **A launch flag that shapes a LOAD is kept on the Scheduler**: `ensureLoaded`'s cold load is a second site. An arg loop needs an else branch (`classifyUnparsedArg`). Guards: `tests/test_cold_load_launch_flags.sh`, `tests/test_headless_spec_flags.sh`.
- **Per-model settings are stamped at BOTH load sites** (`applyModelSettings`): read `context.manualServed(config)` / `configuredKvQuantFor(config)`, never the raw flags. Guard: `tests/test_model_settings.sh`.
- **`config_overrides` are merged into the config BYTES once per load** (`model.parseConfigWith`), never stamped on `ModelConfig`. `--config-overrides` wins a shared key. `config_overrides_applied` joins the SSD KV root's hash: another rope is another cache.
- **Endpoint existence never depends on model state**: 404 BEFORE resolution (`ROUTE_PATHS`), and a status route never reaches `ensureLoaded`. Guards: `tests/test_route_404_no_load.sh`, `tests/test_index_page.sh`.
- **A request's model name resolves in ONE place** (`resolveRequestModelId`: id, path, alias, Ollama tag), read by dispatch, the LAN gate, load, unload and `/api/show`. Only an unknown NAME falls back to the default; an unregistered PATH is 404. Guards: `tests/test_load_failure_no_fallback.sh`, `tests/test_model_alias.sh`.
- **`--model-dir` is repeatable**, merged first-wins; the app reads `readRoots` and writes `ownedRoots`. Guard: `tests/test_multi_model_dir.sh`.
- **A reload frees retained CPU state off-mutex while `.loading`** (`releaseRetainedCpuState`): a reader without a refcount takes the mutex AND skips `.loading` entries.
- **Embedded engines are reached only through `abi/engine.zig`** (`src/host/engines/`), each on its own thread. Their `Tokenizer` is a stub: count with `server.encodeText`, stop on `Info.eos`, bill no stub dimension. A llama trim can fail: cold-prefill then. Guard: `tests/test_llama_gguf.sh`.
- **An engine that reserves its context up front gets only a per-model `ctx_size`** (`engine_load.openContext`): the app always launches `--ctx-size 1048576`.
- **An embedding sub-batch is its own forward** (cache reset per sub-batch). Guard: `tests/test_embeddings.sh`.
- **A READY model never advertises less than its stub** (`readyHasChat`).
- **One port, one server** (`listenExclusive`): std's `reuse_address` also sets SO_REUSEPORT. macOS clears it after bind; Linux joins the group AT bind, so it never sets it.

## Wired memory

- **A no-copy wrap stays wired for its whole life** (`patches/mlx-metal-wire-user-buffers.patch`): wrap only memory the GPU reads on every use and the bill keeps resident, never a file map meant to stream. `mlx.applyWiredPolicy` is the one owner.
- **MLX owns the residency refresh**: no start-up call may export or order `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`; an early device build latched it off.
- **No GPU command buffer waits on a file read** (`patches/mlx-gpu-waits-for-reads.patch`): a read past Metal's ~5 s watchdog loses the GPU on slow disks, so `eval` waits for reads on the host first.
- **RSS is blind to Metal**: read `/props` `active_bytes`. A live handle pins its buffer through the eval, so free a step's intermediates BEFORE evaluating it. `active` flat while the footprint climbs is the pool (`memory.cache_bytes`).
- **A test that a peak stays bounded sets `mlx_set_memory_limit(0)` while it measures**: under a limit, up to ten command buffers run behind the encoder and hold their arrays.

## Memory bills and admission

- **"Available" is the RAM outside wired + compressor, less the OS reserve, capped by Metal's working set** (`computeLoadAvailableBytes`, `effectiveAvailableBytes`). Preflight, eviction planner and GPU ceiling read the same room (`getLoadRoomBytes`); only the idle hot-cache clamp and the app's meter count free + file-backed + purgeable.
- **A Metal OOM is UNCATCHABLE**: refuse by name before the forward. At the working-set edge Metal returns ZEROS before it aborts.
- **Gates, preflight and commit read ONE estimator** (`estimatePeakResidentBytes` → `gateEstimateBytes`), and a refusal quotes the number it compared (`loadRequirementBytes`).
- **The registry gate bills what is RESIDENT, not the `.safetensors` sum** (`planEvictionsLocked`: weights or live MLX bytes); a victim frees its hot cache too. A load also unloads idle models to fit free RAM (`makeRoomInRam`).
- **A second engine is billed at the load gate by its pack** (`enginePackBytes`), not its `load_bytes`: Sushi's is 0, and only the gate reads `--max-resident-mem`. A pack over the cap streams, so idle models leave and it is not refused (`load_streams`). Guard: `an engine pack's cold load is billed under --max-resident-mem`.
- **Sushi uses the serving limit to size its slots.** Pass `max_concurrent`, trim unused KV rows on park and account for its allocator separately from MLX. Check `tests/test_sushi_memory.sh` when updating Sushi.
- **KV is billed per CACHING layer at the arch's own K/V widths** (`kvBytesPerToken` ← `attnCacheLayerCount`; sliding rings in `slotFixedKvBytes`). The stored and the scored width are two parameters (`prefillScoreHeadDim`).
- **The prefill working set includes the arch's own streams** (`prefillStreamBytesPerToken`) plus `PREFILL_RUNTIME_FLOOR_BYTES`; a lazily copied side-channel state must be NAMED in the cadence eval (`evalCadencePoint`).
- **A bill follows its buffer**: price what the arch reads (`prefillAttnKeys`, `prefillFfnWidth`), once per slot when the buffer is per slot.
- **The prefill chunk is a machine decision** (`resolvePrefillChunk`: the widest rung whose reserve is within a quarter of the budget; `--prefill-chunk` wins). qwen4 re-chooses it per request and per chunk (`adaptivePrefillWidth`).
- **The served context has ONE owner** (`host/registry/served_context.zig`): `decide` from static inputs before the runtime opens, `confirm` with its answer before ready. Read `getEffectiveContextLength`; never compute, clamp or write a context elsewhere.
- **A load that can trade speed for resident bytes asks `LoadCtx.memoryBound()`**, set from the static dense bill, not the remembered record, which a smaller layout sized.
- **A model that drops bytes after its load reports them** (`ModelTable.shed_bytes`), else its chunk and context are sized as its whole disk bytes.
- **A plugin's optional accelerators are declined, never the load** (`declineAccel`): a bill that does not fit is re-billed under `"accel":false`, logged by name.
- **Every request is re-billed against LIVE memory before prefill** (`slotHoldsForMemory`): no fit with company goes back to `pending`; alone it proceeds. Siblings are billed against un-allocated promises (`PromiseLedger`); the pass leaves a promise one step after the prompt (`settlePromise`). Guard: `tests/test_memory_pressure_4way.sh`.
- **A held slot never holds back its batch, until it has waited `HELD_DRAIN_AFTER_NS`** (`prefillBatch`): then nothing newer is admitted (`admissiblePending`) and the live set drains. Guard: `tests/test_admission_held_batch.sh`.
- **A generation's growth is billed to the KV reserve's headroom, never the auto budget** (`glm5PrefillMemoryNeeded`): an omitted `max_tokens` is the rest of a 1M window.
- **A prompt that does not fit evicts old prompts, then unloads idle models, before it is refused** (`yieldCaches`, `evictLruToAdmit`, `fitAfterUnloadingIdle`; a load retries through `loadAfterUnloadingIdle`), on the inference thread, never its own model. Refusals by name (`PrefillDoesNotFit` → 400).
- **A multi-chunk prompt reserves its KV up front** (`reservedPrefillTokens`: a grow copies the cache); clamp `max_tokens` first. A bill that sets `reserves_request` reserves the whole request and prices that KV once.
- **macOS reports returned memory about a second late, and new buffers late too** (`system.ReturnLag`, `outside_model.settled`): credit what was just freed, and take in use as at least the server's own footprint.
- **A streamed bank's rooms are billed at the 16K + 1K cell**, so every budget gives up the bills' growth to the context limit (`Fit.grow_*`). Its admission bills 0, so it is single-flight (`Caps.streamed_weights`).
- **`stream_experts` is billed as slot rows only where the plugin declares `Caps.experts_stream`**, else refused by name (`preflight.streamRefused`). A stream opens on a GPU stream only.
- **Serial is not exclusive**: module-owned decode state needs single-flight admission (`admitPendingTick` on `modelExclusiveDecode`); held slots stay in `pending`.
- **A CUDA media job runs under an MLX memory limit of its bill beside the other models' bytes** (`JobRoom`). Sets released between jobs go through `releaseMediaSets`, one a job releases itself through `noteMediaBytes`, or `bytes_live` lies.

## Batching and prefill scheduling

- **Which archs batch is `configBatchesDecode`; why a slot decodes alone is a `BatchVerdict` reason** (`[batched] slot serial: <reason>`, `/props` `batching`, `decode_serial_total{reason}`). `--max-concurrent` sizes the submit queue, not a decode gate; `--no-batched-decode` is one request at a time.
- **A group past 1024 KV tokens attends PER SLOT** (`perSlotBatchedAttn`, `slot_reads.perSlot`: own view, no pad, no array mask). Stacked reads below it are capped by padding waste (`groupKeepCount`, `MAX_PAD_WASTE`, which must stay under 2.0) read from `KVCache.kvLenForBatching`, never `cache.step`; the longest slots go serial.
- **A slot joining mid-generation drains its lazy pipeline state first.** A GDN trunk's `KVCache.step` stays 0: batched rope offsets read the slot's `moe_seq_offset`, which the batched tick advances.
- **A batched guard that only runs at N=1 pins a shape that never ships**: under `MLX_SERVE_FORCE_BATCHED=1` the forward still sees `batch == 1`. `tests/test_batched_equivalence.sh` runs a real two-stream arm.
- **A speculative handoff can have a bare lookahead**. Check an unconstrained row for EOS before the batched forward, even without a pending pipeline.
- **Every decoding row runs `loopGuardTick` before its step** (loop cut, think bound, tool force, tool name), in the serial step, the group rounds and the batched tick; a row whose guard spent the tick sits the group out, and a guard failure fails that row alone. Guard: `tests/test_batched_tick_guards.sh`.
- **A cold prefill yields to decode ticks only at chunk boundaries** (`interleaveDecodeTick`, `interleaveTicksFor`), so it narrows to 2048 while anyone decodes (`companyPrefillChunk`). It bounds the gap, not the aggregate. `--prefill-decode-share` defaults to 0.25. Guard: `tests/test_prefill_interleave.sh`.
- **The same boundary admits small pending requests** (`admitSmallAtBoundary`: a tail of at most one chunk, up to 4, never from a nested prefill). `X-MLX-Priority: high` on loopback allows `PRIORITY_MAX_TAIL`, priced BEFORE it starts (`priorityCostNs` within `roomNs`). Guard: `tests/test_boundary_admission.sh`.
- **A model may fold its prompt tail into the last chunk, on NAX only** (`Caps.folds_prompt_tail`): one forward files the backoff checkpoint from inside (`Forward.ssm_checkpoints`).
- **A speech slot is a state machine over `SpeechHooks`** (`generate/speech.zig`): text slots sample ids, audio slots feed a frame's rows back as `Forward.embeds`; spec off.
- **A plugin's towers run through `VisionEncoder.plugin`** (`plugin/media.zig`): a cached item's rows count only while its run (`item_runs`) is kept.

## Attention and KV

- **Chunk cap AND eval cadence read the SCORE width** (`prefillScoreHeadDim`, `prefillEvalCadenceFor`). Every qwen3.5/3.6/3.8 checkpoint is head dim 256: read the checkpoint before porting an hd-128 kernel.
- **MLX's sdpa has a width wall** (`q_len * gqa <= 32`): at hd 256, causal rows 2..15 ride `splitCausalSdpa` and array masks `splitMaskedSdpa256`; on NAX the stock sdpa is the hd-256 kernel (`naxSdpaPreferred`).
- **An array-masked prefill sdpa computes EVERY key block**, so a sliding layer needs a band kernel (`msv_attn_p256`, `nax_attention`) or the wide chunk loses.
- **Sliding layers keep the full buffer unless the plugin declares a ring** (`CacheFacts.sliding_ring`; `slidingRing`, restorable above `ringFloor`); the VIEW is sized by the whole block (`slidingViewFor`, `window + q_len - 1`).
- **Attention reads `KVCache.denseView` on every path**, whatever `--kv-quant`. Packed reads are kernel-or-dense, per width (`kvAttnFusedEligible`, `kvAttnVerifyEligible`, `qkvVerifyRowsPay`). Guard: `tests/test_kv_quant_fused_equivalence.sh`.
- **Every KV buffer is sized from the operand it stores** (K and V widths differ on MLA); a scheme with a shape constraint refuses at LOAD.
- **`--decode-attn-quant` is on by default and LOSSY** (`attnDqFor`: side copies at decode and verify, prefill dense): A/B each newly adopted dense arch.
- **A fallible re-init behind a `deinit` leaves a freed object**: build first, then swap (`KVCache.reinit`); a handle freed before a fallible op is reset AT the free (`updateDense`).
- **A layer can hold no private tail** (`keys.ctx == null`: a split prefix truncated inside itself): gather a cache's buffers with `KVCache.appendEvalArrays`, never by hand.
- **KV growth is proportional** (`nextCapacity`) and stops at the context plus the widest verify (`limitGrowth`, set per request).
- **`mlx_clear_cache()` per chunk, per emitted block, on cleanup and at prefill handover is not optional**, except while a live SSM group holds a bounded warm pool (`finish.keepsWarmPool`). `applyMlxCacheLimit` runs once, in `main()`.
- **SSM and hybrid state**: init checks `ssm_state.ctx == null`, snapshots guard each field, `Generator.advanceStep` is the one step mover. State outside the KVCache needs `CacheHooks.aux` AND a `Transformer.deinit` arm.
- **A module-owned forward honours what it is asked for**: `ctx.capture_hidden` publishes, and `Forward.want_hidden` returns the rows or refuses. `/v1/embeddings` refuses a module-owned model by name.
- **INT4 long-greedy divergence is legitimate**: byte-stable greedy needs no spec and `--kv-quant off/8`; on a hybrid also `--prefix-cache-entries 0`, since a cache hit is not bit-identical there.
- **Each prompt logs one `[repro]` line** (`repro.zig`: inputs, plan, what live memory moved): equal digests with different bytes are a kernel's defect (an unwritten read, a race), never a decision.

## Sampling

- **Penalties apply in `Generator.sampleLazy`**; `SamplingParams.penalized()` keeps a request off the fast path, spec and batching. `frequency_penalty` is OpenAI's, subtracted per occurrence. Guard: `tests/test_repeat_penalty.sh`.
- **`top_p` 0 is GREEDY** (`applyTopP`). Filters cut by RANK with the lowest id on ties; the cumulative sum is f32; top-k + top-p are one pass (`filterTopKTopP`).
- **A committed argmax is a `CommittedArgmax`**, from `verifyArgmax` only: it masks reserved ids.

## Errors and threads

- **An MLX failure is catchable** (`installErrorHandler`): `checkError` per chunk, `checkErrorDecode` per tick; a latched error never answers 200, and a swallowed one drops its latch (`dropLatchedErrorUnless`). Never hand a null `mlx_array` to the tensor-map insert. Guard: `tests/test_mlx_error_recovery.sh`.
- **A sticky GPU fault poisons the process** (`mlx.gpuContextLost`): every surface answers 503 `gpu_context_lost`, never a crash on the empty arrays that follow.
- **Chat does not interleave with a media job on CUDA** (`scheduler.genYieldEnabled`): state left inside an image job faulted the next one.
- **Detach every connection thread and drain** (`active_conn_threads`, `cancelAllInFlight`) BEFORE `scheduler.deinit`; handler sampling state outlives every pass (`Slot.in_pass`); an adopted spec cache has ONE owner.
- **`complete` unlists the slot AGAIN after waiting out its pass** (`unlistLocked`): a held prefill returns to `pending` before the pass lets go.
- **On Linux a thread's static TLS comes out of its stack**: explicit stacks are 1 MiB.
- **A single-request decode runs at half speed when every CPU core sleeps** (`runtime/keep_awake.zig`, on by default on M5 Ultra for long steps): measure single-request speed with it on.
- **Ownership goes by provenance, never content** (`{slice, owned}`). `openDirAbsolute` on an empty or relative path is undefined behaviour in ReleaseFast: guard every site.
- **An mlx-c bump re-diffs `lib/mlxc-src/mlx/c/*.h` against `src/mlx/ffi.zig`**; NAX presence is asserted, never assumed.
- **ANE prefill is opt-in and lossy**: rules in `docs/reference.md` "ANE prefill rules"; a short `ready: N/M` is silent partial coverage. Guard: `tests/test_ane_prefill.sh`.
