# spec/ — speculative decoding

PLD (prompt lookup), the Gemma drafter, DFlash / DSpark, MTP, native plugin drafters. One bullet is one rule, at most 360 characters. Stories: `docs/gotchas/engine-mlx.md`.

## Every drafter

- **Verify invariant**: `cache.step = prompt_len + emitted`, t1 is NOT in the cache on entry, the verify input is `[t1, draft…]`, and a partial accept corrects from the ORIGINAL `verify_logits[accepted]`.
- **No KV snapshot across verify**: rollback is scalar anchors, per-position SSM capture and an offset-only `truncate`. A multi-token forward is not a prefill (`prefillEvalCadenceApplies`).
- **The token budget is a PRE-COMMIT invariant in every block decoder**, and blocks publish through ONE `+= 1` loop. The entry token is checked first (`generate.tokenStops`); a cancel mid-tick still records the row.
- **One owner settles the caches after a native round** (`settleNativeRound`): the round reports `p0 + n`, rows past it leave, `cache.step` and `moe_seq_offset` follow. No other code moves them.
- **A capture gate is a promise the forward keeps**: an arch that passes `supportsLayerCapture` fills every slot (`DflashCaptureMissing` names one it did not).
- **A spec path that refuses a KV scheme is gated at LOAD, or implemented**: failing mid-decode is a 500 on the second request.
- **A per-round buffer takes the max over EVERY round producer** (`MAX_ROUND_DRAFTS`: head chain and prompt lookup).
- **A native drafter's round is handed the request's stop ids and never verifies one** (`Forward.stop_ids`): the trunk's own token carries the stop, as in serial decode.

## Who drafts

- **One place derives the mode**: every API surface admits through `server.requestEnableDrafter`, then `server.requestSpecModes`. Priority DFlash > MTP > Gemma drafter > PLD. Logprobs and grammar disable spec; tools disable NOTHING.
- **Gates read DISPATCH, not armed flags** (`slotTicksRegular`, `specTickMode`): a guard that shapes init options does not bind dispatch.
- **Per-arch exclusions read ONE predicate** (`ownsModuleDecodeState()`, `specInitWiring`); "module-owned" is a property of the STATE, so only the slot driving a module-owned head is exclusive (`slotExclusiveDecode`).
- **A drafter in the pack is a load-time dependency** (`resolveInDirDrafter`): `--drafter` wins, `--no-drafter` opts out, discovery refuses `*_assistant` standalone. `--no-mtp` gates an in-checkpoint head too.
- **A slot's DFlash yields to batched decode when it has company** (`specYieldTick`, `modelCompany`; a dense or PLD slot only from `mtpCrowdThresholdFor`) and re-arms once alone. Two to four slots of one dense model share a round instead (`dflash_group.keepsCompany`), unless one of them cannot join.

## Repeatable output

- **A greedy or seeded request takes nothing an earlier request left** (`SamplingParams.repeats`: no adopted drafter state, no earlier answer to copy), else its rounds line up differently and its bytes change.
- **Row-exact archs match serial only while a DFlash drafter is bound** (`rowExactDecode`). The serial reference is the SAME server with `"enable_drafter": false`, never a `--no-drafter` boot.
- **Auto-mode MTP output is not byte-reproducible**: the byte bar is `--mtp-min-depth n --mtp-max-depth n`.
- **A grouped verify row equals its solo verify only while both run the same arm**; a joined MoE group past 8 rows runs other kernels, which is accepted.

## Round cost

- **Round cost is MEASURED** (`round_cost.zig`: per model, width and KV bucket, from solo single-chunk rounds); per-silicon rows are cold-start caps, never deleted. The measured table outranks the calibrated yield gate (`roundBeatsSerial`).
- **Contaminated samples stay out**: interleaved prefill drops the round clock, a warm-up request teaches nothing (`Generator.warm`), implausible cells are refused at fold AND load, and a stalled round is bounded by the rounds before it (`Drafting.record`).
- **A native drafter's rounds are priced on a ladder timed once at load** (`sdk/spec/rounds.zig`), never by a clock inside a request; untimed means plain steps. A pipelined step is the MEAN of a run of ticks, a round its least.
- **A test that decodes with a time-learning policy runs on `clock.Frozen`**; spec decisions read the generator's clock (`timer.io`) only.
- **Width trials go m_lo, then m_lo+1, never m_lo−1** (`mtpWidthTrialTarget`). Rank policies in `mtp_replay_test.zig`, never by live tok/s.
- **EV costs are refit whenever the verify forward changes** (`MTP_EV_DEFAULT_COSTS`); `MtpCostProfile` comes from the runtime fingerprint, never the sidecar. A/B profiles with persistence off on both arms.
- **Acceptance belongs to the prompt type and thinking mode**: measure it per index (`acc_idx=` in `[spec-stats]`) before touching round cost.

## MTP

- **Head load**: delta norms fold automatically (`mtpNormsAreDeltaEncoded` probes EVERY norm the head owns, `mtpNormNeedsRepair` reads the norm itself); quant is solved per weight from geometry (`quantParamsFromGeometry`). Verification always uses the trunk's head.
- **Drafts shortlist on a coarse lm_head and re-score exactly** (`buildRerankCoarse`, `rerankShortlist`, from the MIXER's output): greedy takes the argmax, sampled a q over the exact top-32.
- **A depth's proposal is resolved in ONE place** (`mtpDraftSampling(step)`): the greedy tail samples depth 0 and argmaxes the rest with a one-hot q. A chain carrying q drafts `[1]` ids at every depth, because the accept graphs concatenate them.
- **Group lanes draft as rows of ONE head forward** (`mtp.forwardLanes`) and verify as ONE `[N, S]` trunk forward (`mtpSubGroupPlan`); past the crowd threshold slots decode plain. Qwen4 bypasses both and runs one full-group pass (`runBatchedMtpHeadTick`).
- **A group's sampled accept is ONE filtered block** (`mtpGroupSampledAccept`; one shared sampler, no seeded row); a padded verify row reads `1+m` rows.

## DFlash and DSpark

- **DFlash is a method keyed on the config contract** (`block_size` + `mask_token_id` + `target_layer_ids`): one assistant forward drafts, the anchor row is DROPPED, block K/V is never cached. DFlash2 nests it in `dflash_config` with selector codebooks that are never quantized.
- **DSpark is DFlash plus a Markov head** (`MarkovHead`): `block_size` at the root, `w1` dense, and `rope_is_neox_style:false` means MLX `traditional=true`.
- **A declared own head is mandatory** (`has_own_lm_head`, `draft_vocab_size`): validate its token space, never borrow the target's head.
- **When to draft is a policy** (`dflash/policy.zig`): a sparse target's rows follow the selector's confidence and the plain cost is the REQUEST's own tick interval; a dense target verifies the whole block (`dflash_whole_block`).
- **The block size is a machine property** (`resolveBlockSize`, `blockCapForMachine`): a wider block loses off a wide lane.
- **A partial accept rolls the hybrid's conv state back** (`ssmRollbackFromCapture`). The hybrid veto is the Gemma drafter's alone (`archBlocksAssistantSidecar`).
- **Trunk-derived draft state rides the prefix cache** (`DflashSnap`, `Entry.mtp`): adopt only when `base + step == matched`. A restored drafter without an anchor takes one plain round.
- **A sidecar's weights are read every round**: a dense bf16 assistant is quantized at load (`defaultQuantBits`), and so is the MTP head's trunk (`DEFAULT_HEAD_QUANT_BITS`).
- **A sampled DSpark round takes the typical rule only where asked** (`dspark.Rule`, `--mtp-typical`, `mtp_acceptance`); copied drafts keep the exact rule.

## Native groups

- **Slots of a served drafter draft and verify as ONE group round** (`native_group.zig`, `dspark_group.zig`): each accepts under its own sampling and is charged its own draft share and rows, not the round's wall time. `MLX_SERVE_NATIVE_GROUPS=0` runs them one by one.
- **A drafter with `NativeDrafter.step_group` runs the whole round itself**; the engine falls back to `verify_group` when it answers `unsupported`.
- **A drafter's copy is looked up even where a round may not run** (`copyAhead` over the committed tail), else a policy that stopped drafting never copies a repeated file.
