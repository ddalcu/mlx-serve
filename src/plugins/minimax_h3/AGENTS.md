# minimax_h3

MiniMax-H3 text-to-audio-video on `/v1/video/generations`: Qwen3-VL text encoder (+ tower for references), a 50-layer
joint audio/video flow DiT, a transformer video VAE decoder (24 fps) and an audio VAE (32 kHz stereo). Partitions by
the pack's declared `tasks` (the ONLY discriminator; the files are identical): FL2VA (keyframes, chained windows),
REF2VA (references), FastH3 Omni (REF2VA's 8-step PDD student with trained VSA sparse attention). Packs:
`ddalcu/MiniMax-H3-MLX-Serve-{4bit,8bit}`, converter `tests/convert_minimax_h3_weights.py`. HyperFlow H3 Flash
(`--partition flash-ref2va` / `flash-fl2va`, from its Q8_0 GGUFs) is a two-time DiT: blocks dropped, low-rank linears,
`two_time` schedule; its keyframe and reference rows stay at r == t.

## Files
- `plugin.zig`: the media table (request parse, keyframes, references, residency plan, the clip as JSON members), the
  tiny conformance pack.
- `config.zig`: claims, `geometry()` from config.json, the bills (staged peak, per-request activations, residency).
- `geometry.zig`: MLX-free geometry and arithmetic shared by the bills and the forward (frame ladder, configs, speed).
- `h3.zig`: encoders, DiT, sampler, PDD, residency, `generate`. `vae.zig` / `audio.zig` / `vision.zig`: the VAEs and
  the vision presentation. `vsa.zig`: VSA. `glue.zig`: fused glue kernels. `cluster.zig`: the Thunderbolt step split.
- `realita_plan.zig`, `realita_cache.zig`, `realita_rope.zig`: SenseNova-Realita's chunk schedule, history and rotary positions.
- `contract.zig`: kernel contract registrations (qkv_prep, swiglu, VSA, Realita RoPE and SnakeBeta).

## Request contract
`prompt`, `width`/`height` (multiples of 32; default the trained 1344x768, an axis fills from it alone), `num_frames` (snapped UP to 17k+5, said so in the log), `steps` ([1,100];
a student runs exactly its own), `seed`, `turbo` (needs `turbo_lora.safetensors`, >= 4 steps), `fast` (default on),
`chain_windows` 1-6 (FL2VA keyframes or REF2VA/FastH3-Omni tail continuation; `num_frames` per window), `first_frame_image` / `last_frame_image`, `ref_images` /
`ref_videos` (`{frames, audio}`) / `ref_audios` + `ref_image_size` (REF2VA only; chained windows reserve 1 `ref_videos` / combined ref slot), `lora_paths`/`lora_scales`.
A two-time pack samples only its trained step counts (`two_time.sigma_grids`), default `default_steps`; no `turbo`.
`driving_audio` on standard FL2VA requires `first_frame_image` and the audio VAE. Optional last frame and `fast` work.
Use local windows without Turbo, LoRAs or `init_video`. Send a mono/stereo PCM16, PCM24 or float32 WAV
(8–384 kHz, up to 32 MiB base64). The delivered clip must fit 15 seconds. Match the requested through snapped
duration at 24 fps, with 25 ms tolerance. The response carries the recording as stereo PCM16 at 32 kHz,
linearly resampled and trimmed or zero-padded at the end to round(frames × 32000 / 24) samples per channel.
Only the VAE input fits whole 800-sample hops. The sampler holds the target audio rows at clean time throughout.
`driving_audio_sinc` filters only VAE input. `driving_mlx_noise` samples anchor posteriors in NTHWC order and draws video noise in NCTHW before packing. Both are opt-in booleans specific to standard recorded FL2VA.
With driven `chain_windows` 2 or 3, set `chain_total_frames` to the recording length. Each window snaps to at most
124 frames. Optional `chain_prompts` replaces the prompt per window. The shared frame belongs to both encodes.
Slice the master by absolute frame position. Never crossfade it. Refuse a last keyframe if the tail is trimmed.
Recorded chains carry a complete 17-frame clip before the shared still when available. Keep all five video latents and include the still in the 30-hop audio history. Colour-match only the delivered RGB.
`init_video` (`{frames, audio}`, frames exactly `width`x`height` and the snapped count) + `init_step` k in [1, steps-1]:
the target starts at `(1-σ_k)·x0 + σ_k·noise` (audio at its own clock's σ) and steps k..steps-1 run; PDD and chains refuse.
No `audio` = a silent clip (a zero soundtrack noised like a real one); to keep the original sound, send it, and a
client that wants it bit-for-bit muxes it back over the output.
`cfg_scale`/`stg_scale`/`pipeline` are ignored, not refused (the app sends them for every video backend).

## Rules
- Every unusable field is a NAMED refusal: a silently dropped reference generates while ignoring the user.
- The condition stream is assembled in SEGMENT order by ONE resolver (`resolveRefs`): keyframe conds, then each
  reference block, then the target; request order lands a cond row on the wrong reference.
- A request is billed on its OWN sequence (`requestRows` x `ROW_BYTES` + the fast recipe's attention cache): it prices
  the resident plan, and the staged plan's DiT stage is refused by name before any stage loads (Metal OOM is
  uncatchable). Live RAM comes from `Request.machine`.
- A resident DiT keeps its adapters in the cache (a LoRA stack's refs point into the stack that bound them) and its
  modulation weights (MiniMax-H3-Image's one schedule does not need them). Realita projects its four-step reference
  schedule at its original width, then the additional clocks, before releasing those weights.
- A Realita clean history pass excludes the motion prompt. Cache rotated keys only while their temporal positions remain fixed.
- Check the vision tower in both portrait-size orders. MLX caches configuration defaults, including ones derived from a grid.
- Two reuse levers never stack: a forward after a step-cache skip recomputes attention (`attnBroadcastRefresh`).
- The converted layouts BAKE OUT per-head interleaves; a sparse-attention pattern cannot be tuned into correctness.
- A two-time DiT keys modulation rows by the PAIR (t, r): at step 0 video and audio share t = 0 but aim at different r.
- FastH3 VSA: a per-block temporary of GBs is a fresh allocation in the server; pooling and assembly are kernels.
- The video VAE encode lifts MLX's buffer pool toward twice a tile pass's peak (`mlx/pool.zig`): only into what the
  plan leaves of live free memory less `residentMargin`, never past the billed lift (`config.plan`), never on a
  small-RAM Mac. An init_video encode that does not fit unlifted is refused by name.

## Fixtures
- `conformanceFixture`: DiT at 64 (two 32-wide heads, one block + one refiner), text encoder at 64, VAE decoder at 32,
  byte tokenizer, no audio VAE (the clip is silent); 64x64 x 5 frames, 2 steps on CPU.
- Oracles: `tests/dump_minimax_h3_fixtures.py` (toy DiT block, layout, vision) in `h3.zig` tests.
  `tests/dump_minimax_h3_flash_fixture.py`: one Flash DiT forward vs stable-diffusion.cpp (`minimax h3 flash parity`).

## Model facts

MiniMax-H3 text-to-audio-video: joint denoise, 17k+5 frame ladder, 24 fps, two partitions (fl2va/ref2va — `tasks` is
the ONLY discriminator), Turbo LoRA, chained windows, fast recipe default-on. FastH3 Omni = REF2VA's 8-step PDD
student: 32 stacked output heads fused per step from the config's `pdd_*` contract, trained VSA sparse attention
(`vsa.zig`)
