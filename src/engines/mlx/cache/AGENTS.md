# cache/ — prefix cache (RAM and SSD)

One bullet is one rule, at most 360 characters. Stories: `docs/gotchas/engine-mlx.md`. "Module" = a plugin that owns its decode state (DeepSeek-V4.1); "native" = our KV + SSM entries.

## Budget

- **The hot-cache budget is clamped at load, a hard cap, and follows residency** (`clampedPrefixCacheMem`, `reviseHotCacheBudgets`) and the macOS pressure level (`followMemoryPressure`: the level says when, the resolver decides the size). Guards: `tests/test_prefix_cache_budget_revisit.sh`, `tests/test_prefix_cache_pressure.sh` (never drive real pressure).
- **Disabled prefix retention reserves zero bytes** everywhere: a configured cap is not proof that the cache exists.
- **An auto context leaves the hot cache the share it was sized beside** (`ctxCacheShare`), else the clamp takes the whole unallocated context out of it.
- **A streamed bank's hot cache stays in the term its decode room holds** (`streamedHotCacheCapped`), and an oversized commit evicts BEFORE it copies (`evict_before_copy`).
- **A cache a revise cut by over a quarter unloads ONE idle media model before the next prefill** (`reclaimSqueezedCache`); a media job that grew active memory re-checks the budgets, since its weights land at its first job.
- **Hybrid entries hold several times what they report**: the lever is the entry COUNT (`ramCappedPrefixCacheEntries`).
- **Eviction is workload-fair** (`cache_key`, `lruIndexExcluding`), and every eviction loop needs a no-progress exit. Guard: `tests/test_prefix_cache_workloads.sh`.

## Restore

- **A restore always clamps** (`truncate(final_len)`), always leaves a token to forward, and hands back an EMPTY cache when it fails.
- **A restored cache shares its donor's buffer; a short restore regrows from the prefix** (`KVCache.restoredOversized`), never at the donor's capacity. A disk restore leaves room for the first grow (`nextCapacity`): a grow copies.
- **A share that does not fit is taken over, not refused** (`checkoutRestored`, `moveRestoredModule`). With no SSD tier the slot then holds the only copy: a turn cancelled before it commits can lose it.
- **Hybrid candidates rank by RESTORABLE SSM position** (`findBestRestorableMatch`, `bestHybridMatch` on disk); the always-on snapshot sits `SSM_SNAPSHOT_BACKOFF` tokens before the prompt's end.
- **A tail inside that window forwards as ONE span** (`ssmSnapshotBackoff`), so warm and cold give the same bytes. Guard: `tests/test_hybrid_reuse_equivalence.sh`.
- **A module checkpoint is SHARED by its restore, never consumed** (`restoreModule`; the slot copies on its first write): a consumed one died with a cancelled request.
- **A module entry that outruns or leaves the prompt is restored through a cut** (`restoreModuleCut`: the plugin's `slice`, then `restore_at`), text only, else the whole match (`findWholeModuleMatch`).
- **A re-rendered answer re-tokenizes** (`respell`): the prompt takes the cache's spelling where the bytes agree, never across an added token, never for a greedy or seeded request.
- **Restore entry points drop their own latched error**, or the cold fallback fails. The hybrid disk arm adopts the spec sidecar of the entry it RESTORED and honours `poisoned`.

## Commit

- **A committed turn also snapshots where decode stopped** (`appendDecodeEndCheckpoint`, `commitModuleDecodeEnd`), so the next round resumes after the generated tail. Guards: `tests/test_cache_reuses_generated_tokens.sh`, `tests/test_decode_end_media_reuse.sh`.
- **A module slot commits its prompt once it is read** (`commitPromptBoundary`), and a cancelled one as far as it got (`commitCancelledModule`); an all-pad answer leaves both tiers (`settleSlotCache`). Tool calls and pad-only answers invalidate KV, in RAM and on disk.
- **An oversized candidate is trimmed to the longest restorable prefix** (`trimLenForBudget`; `trimmedCopy` is a real copy). Commit owns `ssm_cps` on EVERY outcome, and a decline is observable (`CommitStatus`, `TrimDecline`).
- **Checkpoint retention thins the interior and keeps the newest quarter dense** (`spanPreservingDropIndex`). A sliding-ring entry first drops the checkpoints its ring cannot restore (`mergeCheckpointLists`), and keeps the window at its prompt's end (`Entry.ring_tail`).
- **A module's own previous tip is a rung while a commit makes room** (`incoming_tip`), else the count cap takes another conversation's latest state. Decode-end tails go before prompt boundaries (`makeTailRoom`, `dropSupersededTails`).
- **State at or after media is keyed per ITEM on its pixels** (`Entry.media`, `mediaSharedBound`): a match stops at the first item that differs. Guard: `tests/test_vision_prefix_cache.sh`.
- **Rows a module's states share are billed once** (`AuxHooks.held_bytes`, `sdk/kv/shared_rows.zig`): to a slot that runs in them, else to one kept state; a tensor group's state whole. Bills move: `recount` before one is used, `rebill` (evicts to the budget too) when a request ends. Guard: `rows a chat's states share are billed once`.

## SSD tier

- **A record holds the full media-keyed identity, and a lookup clamps what it serves at match**; spec payloads stay text-only. A RAM decline spills (`spillDeclinedToDisk`).
- **A tip is written once it has gone quiet, and only the latest** (`module_quiet_ms`, `native_quiet_ms`, `supersededNative`): writing at each turn rewrites the whole state. Eviction parks it, a shutdown writes it.
- **The idle loop lands every owed session, oldest first, one bounded slice per call** (`Entry.disk_dirty`, `flushOwedSlice`); a checked-out entry is never owed.
- **A module state over the byte budget is held for the SSD tier, the one exception to the hard cap** (`Entry.over_budget`), and leaves RAM once written.
- **SIGTERM finishes owed slices under a deadline** (`--shutdown-persist-secs`): launchd's `ExitTimeOut` must allow it.
- **A change to what stored K/V MEAN gets a fresh SSD root** (`ModelConfig.cacheLayoutNamespace`): the fingerprint hashes only the dir, the config's stat and the overrides.
- **A disk restore evaluates each chunk before loading the next**: a lazy load holds its file descriptor until then.
- **An index into `DiskTier.entries` does not survive a call that can evict**: carry the entry's id (`indexOfId`), or another entry's arrays are freed or served.
- **An in-place commit bills by MEASURE** (`nonChunkBytes` after − before). Its guard is red only under `zig build test -Doptimize=ReleaseFast`.
- **"Free disk" is what the OS will grant, not statfs** (`msv_volume_free_for_use`, read by `kv_disk_cache.volumeSpace` and the ANE cap): purgeable space is released on demand.
- **SSD-first keeps no idle RAM KV** (qwen4 + disk, or `--no-prefix-cache-ram`): writes ride `ssd/writer.zig`, and a checkout is a promise until append donates (`donateCheckout` / `releaseCheckout`).
