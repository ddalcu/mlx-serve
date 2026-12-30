import Foundation

/// Which files of a HuggingFace repo a download should pull. Media models are
/// NOT the flat single-dir shape chat models are: FLUX ships weight SUBDIRS
/// (`transformer/`, `vae/`, …), TTS ships `speech_tokenizer/`, and LTX ships
/// ~50 GB of files (LoRAs, upscalers, alternate transformers) the engine never
/// reads. This lets each download pull EXACTLY what's needed — no more.
struct FileSelection: Equatable {
    /// Descend into subdirectories (FLUX/TTS). When false, only top-level files
    /// + the `mtp/` and `drafter/` sidecars are kept (the chat-model default).
    var recursive: Bool = false
    /// Skip any file whose path contains one of these (belt-and-suspenders for
    /// junk a recursive scan would otherwise grab).
    var excludeSubstrings: [String] = []
    /// When non-nil, among `.safetensors` files keep ONLY these basenames. The
    /// LTX allowlist (`transformer-dev`/`connector`/`vae_decoder`) — skips the
    /// LoRAs, upscalers, and alternate transformers. Non-safetensors (json/txt)
    /// follow the normal extension rule.
    var keepSafetensors: Set<String>? = nil
    /// When set, pull ONLY this immediate subfolder's files and write them at
    /// the destination ROOT. A multi-variant MLX repo ships one complete model
    /// per quant subfolder (see `MlxVariant`); each is fetched into its own
    /// model dir, so the prefix must come off on the way to disk.
    var subfolder: String? = nil
    /// When set, pull ONLY this subfolder's files and KEEP the prefix: a pack's
    /// `drafter/` lands at `<model_dir>/drafter/`, where the server finds it.
    var packFolder: String? = nil

    /// Chat-model default: the whole pack, as `mlx-serve pull` fetches it —
    /// top-level files + `mtp/` + `drafter/`, all needed extensions.
    static let chatDefault = FileSelection()
    /// The pack without its `drafter/` (a drafter socket switched off).
    static let chatWithoutDrafter = FileSelection(excludeSubstrings: [DrafterGems.packFolder + "/"])

    static func packFolder(_ folder: String) -> FileSelection {
        FileSelection(packFolder: folder)
    }

    /// One quant subfolder of a multi-variant MLX repo.
    static func mlxVariant(_ folder: String) -> FileSelection {
        FileSelection(subfolder: folder)
    }

    /// Where a fetched file lands, relative to the destination dir. Only a
    /// variant selection rewrites anything — everything else is pass-through,
    /// so the `mtp/` sidecar keeps its directory.
    func localPath(forRemote path: String) -> String {
        guard let subfolder, path.hasPrefix(subfolder + "/") else { return path }
        return String(path.dropFirst(subfolder.count + 1))
    }
}

/// One downloadable piece of a media bundle: a HF repo + how to pull it + how
/// to tell it's fully present on disk.
struct MediaComponent: Equatable {
    let repo: String
    let selection: FileSelection
    /// Relative paths (file OR dir) that must exist for this component to be
    /// "ready". Combined with a generic "has at least one .safetensors" check
    /// so a config-only partial download never reads as ready.
    let readyMarkers: [String]
    /// A codec or an adapter can never substitute for the speech model itself.
    var requiresModelWeights = false

    static let weightIndices = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]

    func weightsPresent(files: Set<String>, index: Data?, numberedShards: Int?) -> Bool {
        if Self.weightIndices.contains(where: files.contains) {
            guard let index, let names = DownloadManager.indexedShardNames(fromIndexData: index),
                  names.allSatisfy({ !$0.contains("/") && $0.hasSuffix(".safetensors") }),
                  names.contains(where: { $0 != "codec.safetensors" }) else { return false }
            return names.isSubset(of: files)
        }
        if files.contains("model.safetensors") { return true }
        for first in files where first.hasPrefix("model-00001-of-") && first.hasSuffix(".safetensors") {
            let digits = first.dropFirst("model-00001-of-".count).dropLast(".safetensors".count)
            guard digits.count == 5, let count = Int(digits), count > 0, count <= files.count else { continue }
            if (1...count).allSatisfy({ files.contains(String(format: "model-%05d-of-%05d.safetensors", $0, count)) }) {
                return true
            }
        }
        // mlx-audio's Drama converter doesn't put the shard count in the file name.
        let count: Int
        switch repo {
        case AudioModelPreset.drama3.repo: count = 16
        case AudioModelPreset.drama3_4bit.repo, "zealerx/drama-3-mlx-4bit": count = 6
        default:
            guard let numberedShards, numberedShards > 1 else { return false }
            count = numberedShards
        }
        return count <= files.count && (1...count).allSatisfy {
            files.contains(String(format: "model-%05d.safetensors", $0))
        }
    }

    static func numberedShardCount(_ files: Set<String>) -> Int? {
        let count = files.filter { $0.range(of: #"^model-[0-9]{5}\.safetensors$"#, options: .regularExpression) != nil }.count
        return count > 0 ? count : nil
    }

    func weightsOnDisk(in dir: String) -> Bool {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: dir) else { return false }
        let files = Set(entries.filter { name in
            let path = (dir as NSString).appendingPathComponent(name)
            var directory: ObjCBool = false
            guard fm.fileExists(atPath: path, isDirectory: &directory), !directory.boolValue else { return false }
            return !name.hasSuffix(".safetensors") || DownloadManager.resolvedFileSize(path) > 0
        })
        let index = Self.weightIndices.first(where: files.contains)
            .flatMap { fm.contents(atPath: (dir as NSString).appendingPathComponent($0)) }
        return weightsPresent(files: files, index: index, numberedShards: PackSource.read(dir: dir)?.numberedShards)
    }

    static func == (l: MediaComponent, r: MediaComponent) -> Bool { l.repo == r.repo }
}

/// A media model + its dependencies, downloaded as a unit. Today: FLUX/TTS are
/// single-component; LTX is `[ltx, gemma-3-12b]` (the text encoder, which is
/// also selectable as a chat model). Designed to grow — new bundles just add
/// components / a new factory.
struct MediaBundle: Identifiable, Equatable {
    let id: String
    let displayName: String
    /// Primary model first, then dependencies.
    let components: [MediaComponent]
    let sizeEstimateGB: Double

    var primaryRepo: String { components.first!.repo }
    var dependencyRepos: [String] { Array(components.dropFirst().map(\.repo)) }

    /// "~15 GB" / "~2.5 GB" — whole numbers at 1 GB+, one decimal below (a
    /// TTS model rounding to "~0 GB" would be a lie). Shared by
    /// `BundleDownloadBar` and the Model Browser's Media pane so the two
    /// surfaces can't drift onto different rounding rules.
    ///
    /// A .5 keeps its decimal, and ties round UP.
    ///
    /// `%.0f`/`%.1f` are round-half-to-EVEN, which made the 2.0 GB and 2.5 GB
    /// Qwen3-TTS presets both print "~2 GB" — two different downloads wearing
    /// one label — and rendered Kokoro's 0.35 GB as "~0.3 GB". Both errors run
    /// the same way: a size shown SMALLER than the bytes about to be fetched.
    /// For a download prompt that is the misleading direction, so ties go up.
    var approxSizeLabel: String { Self.sizeLabel(forGB: sizeEstimateGB) }

    /// Static so the rounding rule is testable without building a bundle.
    static func sizeLabel(forGB gb: Double) -> String {
        if gb < 1 { return String(format: "~%.1f GB", roundUpHalf(gb * 10) / 10) }
        let rounded = roundUpHalf(gb * 2) / 2
        return rounded == rounded.rounded()
            ? String(format: "~%.0f GB", rounded)
            : String(format: "~%.1f GB", rounded)
    }

    /// `.rounded(.toNearestOrAwayFromZero)`, spelled out because the whole
    /// point of this helper is that the DEFAULT tie rule was the bug.
    private static func roundUpHalf(_ v: Double) -> Double {
        v.rounded(.toNearestOrAwayFromZero)
    }

    static func == (l: MediaBundle, r: MediaBundle) -> Bool { l.id == r.id }
}

// MARK: - Bundle factories (per modality)

extension MediaBundle {
    /// FLUX (mflux): one repo with weight subdirs (`transformer/`, `vae/`,
    /// `text_encoder/`, `tokenizer/`). Recursive download; ready when all four
    /// subdirs are present, plus the root config.json where the conversion
    /// ships one.
    ///
    /// `hasRootConfig` is not a preference — it is a fact about the repo.
    /// `mlx-community/flux2-klein-9b-4bit` ships no config.json, and demanding
    /// one would make a complete 10 GB download read as permanently incomplete
    /// (the Kokoro-reusing-the-TTS-bundle bug: the pane offers Download
    /// forever). The server classifies that repo from the DiT's weight names
    /// instead, so nothing downstream needs the file either.
    static func flux(repo: String, displayName: String, sizeGB: Double, hasRootConfig: Bool = true) -> MediaBundle {
        let subdirs = ["transformer", "vae", "text_encoder", "tokenizer"]
        return MediaBundle(
            id: "flux:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: hasRootConfig ? ["config.json"] + subdirs : subdirs
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Qwen3-TTS: top-level model + `speech_tokenizer/` subdir (the codec
    /// decoder reads `<dir>/speech_tokenizer/`). Recursive download.
    static func tts(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "tts:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["config.json", "speech_tokenizer"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Ming-3.0-tts: one `model.safetensors`, bf16 or quantized. `dense` is a generic
    /// `model_type`, so the markers also ask for what this model alone ships:
    /// `campplus.safetensors`, the speaker encoder cloning needs. The inclusionAI repo
    /// has only `campplus.onnx`, which a download does not fetch, so it fails too.
    static func ming(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "ming:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["config.json", "model.safetensors", "tokenizer.json", "campplus.safetensors"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Kokoro: top-level weights + the `g2p/` dictionary subdir, so the download
    /// must be RECURSIVE.
    ///
    /// Its ready markers are NOT the TTS ones. `tts(...)` requires
    /// `speech_tokenizer`, which Kokoro does not have — reusing that bundle made
    /// a fully downloaded Kokoro read as permanently incomplete, so the pane
    /// would offer Download forever and never enable the voice.
    /// `voices.safetensors` and `g2p` are both listed because either one missing
    /// breaks the engine AT LOAD (no voices, or no phonemizer) rather than
    /// degrading gracefully.
    static func kokoro(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "kokoro:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["config.json", "model.safetensors", "voices.safetensors", "g2p"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Generic/custom speech model discovered on the server (e.g. an external
    /// plugin's checkpoint or a non-catalog speech backend). Needs only
    /// `config.json` rather than Qwen3-TTS's `speech_tokenizer/` or Ming's
    /// `campplus.safetensors`.
    static func customSpeech(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "speech:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["config.json"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    static func clef(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "clef:\(repo)",
            displayName: displayName,
            components: [MediaComponent(
                repo: repo,
                selection: FileSelection(recursive: true),
                readyMarkers: ["joint_head_config.json", "joint_head.safetensors", "config.json",
                               "model.safetensors.index.json", "tokenizer.json"]
            )],
            sizeEstimateGB: sizeGB
        )
    }

    /// LTX-Video: pull ONLY the safetensors the engine reads (allowlist) plus
    /// the small json configs — the repo also carries ~50 GB of LoRAs /
    /// upscalers / alternate transformers we never touch. Depends on the
    /// Gemma-3-12B text encoder (a normal chat model the app downloads).
    ///
    /// `audio_vae.safetensors` + `vocoder.safetensors` (the audio VAE + BigVGAN
    /// vocoder, ~0.37 GB together) are allowlisted so the generated video gets a
    /// SOUND track — the `dgrauet/ltx-2.3-mlx-q4` repo ships both. They're
    /// deliberately NOT ready markers: a checkpoint without them still completes
    /// and plays (silently). The server loads both from the model dir.
    /// MiniMax-H3: ONE self-contained repo — DiT, text encoder, both VAEs and
    /// the tokenizer. Upstream splits these across `Comfy-Org` (weights, no
    /// tokenizer) and `MiniMaxAI` (tokenizer); our converted mirror bundles
    /// them so there is no second component to keep in sync.
    ///
    /// `audio_vae.safetensors` is allowlisted but is NOT a ready marker, the
    /// same call the LTX bundle makes: without it the server still generates,
    /// the clip is just silent.
    static func minimaxH3(repo: String, displayName: String) -> MediaBundle {
        MediaBundle(
            id: "minimax-h3:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(keepSafetensors: [
                        "transformer.safetensors", "text_encoder.safetensors",
                        "video_vae.safetensors", "audio_vae.safetensors",
                        // The Turbo distillation adapter (~744 MB): 4-step
                        // sampling instead of 30. Allowlisted but NOT a ready
                        // marker, the same call `audio_vae` makes — a pack
                        // downloaded before it shipped must keep reading as
                        // complete rather than offering a 69 GB re-download.
                        // Those installs get it on demand instead, see
                        // `TurboLoraFetch`.
                        TurboLoraFetch.fileName,
                    ]),
                    readyMarkers: [
                        "config.json", "transformer.safetensors",
                        "text_encoder.safetensors", "video_vae.safetensors",
                        // The tokenizer is a ready marker BECAUSE it ships in
                        // this repo: without it there is no prompt to encode,
                        // and upstream does not provide one alongside the
                        // weights.
                        "tokenizer.json",
                    ]
                ),
            ],
            sizeEstimateGB: 70 // 69 + the Turbo adapter
        )
    }

    static func ltx(repo: String, displayName: String) -> MediaBundle {
        MediaBundle(
            id: "ltx:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(keepSafetensors: [
                        "transformer-dev.safetensors", "connector.safetensors", "vae_decoder.safetensors",
                        "audio_vae.safetensors", "vocoder.safetensors",
                        // VAE encoder (~0.6 GB) → image-to-video first-frame conditioning.
                        // Not a ready marker (like the audio files): I2V is optional.
                        "vae_encoder.safetensors",
                        // Two-stage + proper one-stage pipelines (~11 GB + ~1 GB):
                        // the distilled transformer + x2 spatial upscaler the server's
                        // `pipeline: two_stage[_hq]` modes read. Allowlisted like the
                        // VAE encoder — NOT ready markers, so existing dev-only
                        // installs keep working (readiness/gating unchanged).
                        "transformer-distilled.safetensors", "spatial_upscaler_x2_v1_1.safetensors",
                    ]),
                    readyMarkers: [
                        "config.json", "transformer-dev.safetensors",
                        "connector.safetensors", "vae_decoder.safetensors",
                    ]
                ),
                ltxGemmaComponent,
            ],
            // ~18 GB (3 LTX) + ~0.6 GB (VAE encoder) + ~0.37 GB (audio VAE + vocoder)
            // + ~12 GB (distilled transformer + x2 upscaler) + ~8 GB (Gemma-3-12B 4-bit).
            sizeEstimateGB: 39
        )
    }

    /// LTX 2.5: same engine files as 2.3, but the text encoder lives INSIDE
    /// the pack (`gemma4-12b-ltx-v1/`) instead of being the shared Gemma-3
    /// chat download — so there is no second component, and the fetch has to
    /// be recursive to reach the encoder's own tokenizer + config.
    ///
    /// The safetensors allowlist still applies (by BASENAME), so `model` is on
    /// it for the encoder's weights; the upscalers ride along like 2.3's. The
    /// encoder DIRECTORY is a ready marker: without it the server has no text
    /// path at all, which is a harder failure than 2.3's missing-I2V case.
    static func ltx25(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "ltx25:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(
                        recursive: true,
                        excludeSubstrings: [".cache/"],
                        keepSafetensors: [
                            "transformer-distilled.safetensors", "transformer-dev.safetensors",
                            "connector.safetensors", "vae_decoder.safetensors", "vae_encoder.safetensors",
                            "audio_vae.safetensors", "vocoder.safetensors",
                            "spatial_upscaler_x2_v1_1.safetensors", "temporal_upscaler_x2_v1_0.safetensors",
                            // LTX's own DiffVAE decoder — the 8-bit pack ships
                            // it, the 4-bit one does not, and the allowlist is
                            // by basename so a pack without it just has one
                            // fewer file to fetch.
                            "vae_diffusion_decoder.safetensors",
                            // The in-pack Gemma-4 text encoder's weights.
                            "model.safetensors",
                        ]
                    ),
                    readyMarkers: [
                        "config.json", "transformer-distilled.safetensors",
                        "connector.safetensors", "vae_decoder.safetensors",
                        ltx25TextEncoderDir,
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Krea-2-Turbo (mlx-serve bundle): ONE public repo, assembled so the engine
    /// loads it directly — a top-level transformer file + `vae/`/`text_encoder/`/
    /// `tokenizer/` subdirs + `config.json`. Recursive download (no auth, no
    /// gated base repo); ready when the transformer file + three subdirs + config
    /// are present. Unlike FLUX the transformer is a top-level FILE, not a
    /// `transformer/` subdir — hence its own readyMarkers.
    static func krea(repo: String, displayName: String, sizeGB: Double,
                     transformer: String = "transformer_mixed_4_8.safetensors") -> MediaBundle {
        MediaBundle(
            id: "krea:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["config.json", transformer, "vae", "text_encoder", "tokenizer"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Hunyuan3D (shape stage): a flat model dir — `config.json` + the three
    /// engine safetensors (`dit`, `conditioner`, `vae`). Non-recursive with a
    /// safetensors allowlist so a future published HF repo pulls ONLY those
    /// three. Ready when all four markers are present. For a `local/`
    /// (convert-on-device) repo there's no download — readiness checks disk
    /// presence either way, so local and published repos share this factory.
    static func model3d(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "model3d:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    // Recursive: the combined repo ships the paint (texture)
                    // stage in `paint/` and the UniRig auto-rig stage in
                    // `unirig/` beside the root shape weights — one pull
                    // lights up all three. Allowlist = exactly the seven
                    // engine weights (extras in the repo never download).
                    selection: FileSelection(recursive: true, keepSafetensors: [
                        "dit.safetensors", "conditioner.safetensors", "vae.safetensors",
                        "unet.safetensors", "unet_dual.safetensors", "dino.safetensors",
                        "skeleton.safetensors",
                    ]),
                    // All three stages must be present — a partial pull that
                    // reads "ready" would 400 on texture/rig requests.
                    readyMarkers: [
                        "config.json", "dit.safetensors",
                        "conditioner.safetensors", "vae.safetensors",
                        "paint/config.json", "paint/unet.safetensors",
                        "paint/unet_dual.safetensors", "paint/dino.safetensors",
                        "paint/vae.safetensors",
                        "unirig/config.json", "unirig/skeleton.safetensors",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// The 1024 cascade's flows and both decoders, the same files in TRELLIS.2 and Pixal3D packs. The 512 texture
    /// flow (TRELLIS.2) and the `_mv` flows (Pixal3D's multi-view) are not fetched: a pack without them serves
    /// 1024 and 1536 from one photo.
    private static let trellisCascade = [
        "ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_512_bf16",
        "slat_flow_img2shape_dit_1_3B_1024_bf16", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
        "shape_dec_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16",
    ].map { "ckpts/\($0).safetensors" }

    /// TRELLIS.2-4B: `pipeline.json` plus the cascade, the sparse-structure decoder from the older TRELLIS repo and
    /// the DINOv3 encoder, all under the paths the server reads them from.
    static func trellis2(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        cascade3D(kind: "trellis2", repo: repo, displayName: displayName, sizeGB: sizeGB, files: trellisCascade + [
            "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "dinov3/model.safetensors",
        ])
    }

    /// Pixal3D: the same cascade with its sparse-structure decoder in `ckpts/` and NAF's upsampler beside DINOv3.
    static func pixal3d(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        cascade3D(kind: "pixal3d", repo: repo, displayName: displayName, sizeGB: sizeGB, files: trellisCascade + [
            "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "dinov3/model.safetensors", "naf/model.safetensors",
        ])
    }

    /// Idol: the three transformers, BiRefNet, and the two image encoders (DINOv3 and the FLUX.2 VAE) it reads, all
    /// under the paths the server loads them from (`tests/convert_idol_weights.py` writes this layout).
    static func idol(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        let files = [
            "denoiser.safetensors", "decoder.safetensors", "decoder_gs.safetensors", "birefnet.safetensors",
            "dinov3/model.safetensors", "vae/model.safetensors",
        ]
        return MediaBundle(
            id: "idol:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: Set(files.map { ($0 as NSString).lastPathComponent })),
                    readyMarkers: ["config.json", "dinov3/config.json"] + files
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// FLiTo: the generator, its image encoder, the splat and mesh decoders, and BiRefNet for the cutout.
    static func flito(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        let files = [
            "generator.safetensors", "dinov2.safetensors", "gs_decoder.safetensors", "mesh_decoder.safetensors",
            "birefnet.safetensors",
        ]
        return MediaBundle(
            id: "flito:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: Set(files)),
                    readyMarkers: ["config.json"] + files
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    private static func cascade3D(kind: String, repo: String, displayName: String, sizeGB: Double, files: [String]) -> MediaBundle {
        MediaBundle(
            id: "\(kind):\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: Set(files.map { ($0 as NSString).lastPathComponent })),
                    readyMarkers: ["pipeline.json"] + files
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// ACE-Step music: a flat converted dir — `config.json` +
    /// `model.safetensors` (DiT + condition encoder) + `vae.safetensors`
    /// (Oobleck) + `fsq.safetensors` (cover-mode tokenizer; fetched on demand
    /// into packs that predate it) + the `text_encoder/` Qwen3-Embedding subdir. Single
    /// self-contained repo, no external-component dependencies (the simplest
    /// bundle yet). Local-convert repos share this factory with any future
    /// published one (readiness checks disk presence either way).
    static func music(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "music:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: [
                        "model.safetensors", "vae.safetensors", "fsq.safetensors",
                    ]),
                    readyMarkers: [
                        "config.json", "model.safetensors", "vae.safetensors",
                        "text_encoder/config.json", "text_encoder/model.safetensors",
                        "text_encoder/tokenizer.json",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// MiniMax Music 3: a flat converted dir — `config.json` + five component
    /// safetensors (LLM, depth decoder, DiT, condition encoder, vocoder) +
    /// the `tokenizer/` subdir the engine reads (`music_tokenizer/` rides
    /// along via the recursive scan). The vocoder is the completeness marker
    /// (written LAST by the converter — mirrors the server's
    /// `requiredMediaMarker`).
    static func music3(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "music3:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: [
                        "language_model.safetensors", "rvq_depth_decoder.safetensors",
                        "transformer.safetensors", "condition_encoder.safetensors",
                        "vocoder.safetensors",
                    ]),
                    readyMarkers: [
                        "config.json", "language_model.safetensors",
                        "rvq_depth_decoder.safetensors", "transformer.safetensors",
                        "condition_encoder.safetensors", "vocoder.safetensors",
                        "tokenizer/tokenizer.json",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// YuE2: a flat converted dir — the 3B trunk and the Oobleck VAE decoder
    /// folded in beside it (`model.safetensors` + `vae.safetensors`), their
    /// configs and the tiktoken ranks. `vae.safetensors` is the completeness
    /// marker the server checks too: the upstream repo ships no decoder.
    static func yue2(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "yue2:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: [
                        "model.safetensors", "vae.safetensors",
                    ]),
                    readyMarkers: [
                        "config.json", "model.safetensors", "vae.safetensors",
                        "vae_config.json", "qwen.tiktoken",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// HeartMuLa: a flat converted dir — the LM (`model.safetensors`) and the
    /// HeartCodec decoder (`codec.safetensors`, the completeness marker the
    /// converter writes last) beside config.json and the Llama-3 tokenizer.
    static func heartmula(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "heartmula:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, keepSafetensors: [
                        "model.safetensors", "codec.safetensors",
                    ]),
                    readyMarkers: ["config.json", "model.safetensors", "codec.safetensors", "tokenizer.json"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// ACE-Music-V1-Flash, ACE Music's repo as published: `lm/` (bf16, quantized
    /// at load), `dit/`, `decoder/`, the `drafter/` the LM drafts music with, and
    /// the root config.json the server claims it by. The repo's other LM exports
    /// and the card's pictures stay behind. `dit/weights.safetensors` is the
    /// server's completion marker, so a pack without the drafter still loads.
    static func acemusic(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "acemusic:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, excludeSubstrings: [
                        "lm-fp8/", "lm-int4/", "lm-int8/", "lm-mxfp8/", "assets/",
                    ]),
                    readyMarkers: [
                        "config.json", "lm/model.safetensors", "lm/loop/weights.safetensors",
                        "lm/tokenizer.json", "dit/weights.safetensors", "dit/tokenizer/tokenizer.json",
                        "decoder/weights.safetensors",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Stable Audio 3, Stability's own repo as published: `model_config.json`
    /// (no `config.json`), `model.safetensors`, and T5Gemma in a subdir that
    /// is also the server's completion marker. The thumbnail stays behind.
    static func sound(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "sound:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, excludeSubstrings: [".png"]),
                    readyMarkers: [
                        "model_config.json", "model.safetensors",
                        "t5gemma-b-b-ul2/model.safetensors", "t5gemma-b-b-ul2/tokenizer.json",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Mage-Flow (diffusers layout): one repo with weight subdirs
    /// (`transformer/`, `vae/`, `text_encoder/`, `scheduler/`) and NO root
    /// config.json — detection keys on `model_index.json`. Recursive download
    /// excluding the README `assets/` images. Ready when the index + all four
    /// component subdirs are present.
    static func mageFlow(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "mageflow:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, excludeSubstrings: ["assets/"]),
                    readyMarkers: ["model_index.json", "transformer", "vae", "text_encoder", "scheduler"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Qwen-Image-2.1: the diffusers layout. Our packs add a root `config.json`;
    /// the official and mlx-community trees have only `model_index.json`, which
    /// every pack carries and the server classifies them by.
    static func qwenImage(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "qwenimage:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true),
                    readyMarkers: ["model_index.json", "transformer", "vae", "text_encoder", "processor"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// MOSS-Image: the release's diffusers tree as published (model_index.json
    /// names the pipeline; the tokenizer has its own subdir).
    static func mossImage(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "mossimage:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, excludeSubstrings: ["assets/"]),
                    readyMarkers: ["model_index.json", "transformer", "vae", "text_encoder", "tokenizer", "scheduler"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// Ming-Image: the release's component tree (`assets/` stays on the hub).
    static func mingImage(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "mingimage:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(recursive: true, excludeSubstrings: ["assets/"]),
                    readyMarkers: ["config.json", "mllm", "connector", "mlp", "transformer", "vae", "scheduler"]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// A MiniMax-H3-Image pack: the three weight files at the root beside config + tokenizer (`assets/` stays on the hub).
    static func minimaxH3Image(repo: String, displayName: String, sizeGB: Double) -> MediaBundle {
        MediaBundle(
            id: "minimax-h3-image:\(repo)",
            displayName: displayName,
            components: [
                MediaComponent(
                    repo: repo,
                    selection: FileSelection(keepSafetensors: [
                        "transformer.safetensors", "text_encoder.safetensors", "image_vae.safetensors",
                    ]),
                    readyMarkers: [
                        "config.json", "transformer.safetensors", "text_encoder.safetensors",
                        "image_vae.safetensors", "tokenizer.json",
                    ]
                ),
            ],
            sizeEstimateGB: sizeGB
        )
    }

    /// The subdirectory LTX 2.5 ships its own text encoder in. Cross-pinned
    /// with the server's `ltx_video.LtxVersion.textEncoderSubdir` — the server
    /// resolves the encoder from this exact path, so a rename here silently
    /// makes every 2.5 pack unloadable.
    static let ltx25TextEncoderDir = "gemma4-12b-ltx-v1"

    /// The Gemma-3-12B text encoder LTX needs — also a standalone chat model.
    /// Standard MLX layout (config + tokenizer + sharded safetensors).
    static let ltxGemmaRepo = "mlx-community/gemma-3-12b-it-4bit"
    static let ltxGemmaComponent = MediaComponent(
        repo: ltxGemmaRepo,
        selection: .chatDefault,
        readyMarkers: ["config.json", "tokenizer.json"]
    )
}

// MARK: - Preset → bundle

extension ImageModelPreset {
    var bundle: MediaBundle {
        switch variant {
        case .krea2Turbo:
            return .krea(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .krea2Raw:
            // A Raw pack is Krea's bf16 DiT beside a Turbo pack's encoder, VAE and tokenizer.
            return .krea(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB), transformer: "transformer_bf16.safetensors")
        case .mageFlowTurbo, .mageFlowEditTurbo:
            return .mageFlow(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .qwenImage21, .qwenImage21Turbo:
            return .qwenImage(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .mossImage:
            return .mossImage(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .minimaxH3Image:
            return .minimaxH3Image(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .mingImage:
            return .mingImage(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        case .flux2Klein9B, .flux2Klein9BBase:
            // The MLX conversions of klein 9B — distilled and base alike —
            // ship no root config.json.
            return .flux(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB), hasRootConfig: false)
        default:
            return .flux(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
        }
    }
}

extension AudioModelPreset {
    var bundle: MediaBundle {
        switch backend {
        case .phonon:
            return MediaBundle(
                id: "phonon:\(repo)", displayName: name,
                components: [MediaComponent(
                    repo: repo, selection: FileSelection(excludeSubstrings: [".gguf"]),
                    readyMarkers: ["config.json", "model.safetensors", "tokenizer.json", "default-voice.safetensors"]
                )], sizeEstimateGB: approxDownloadGB
            )
        case .drama3:
            return MediaBundle(
                id: "drama3:\(repo)", displayName: name,
                components: [MediaComponent(
                    repo: repo, selection: FileSelection(),
                    readyMarkers: ["config.json", "tokenizer.json", "codec.safetensors"], requiresModelWeights: true
                )], sizeEstimateGB: approxDownloadGB
            )
        case .ming: return .ming(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .kokoro: return .kokoro(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .qwen3: return .tts(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .supertonic, .customSpeech: return .customSpeech(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        }
    }
}

extension VideoModelPreset {
    var bundle: MediaBundle {
        switch backend {
        case .ltx:
            // A pack carrying its own encoder must NOT also pull the shared
            // Gemma-3 chat model: 8 GB fetched for a component it never opens.
            return shipsOwnTextEncoder
                ? .ltx25(repo: repo, displayName: name, sizeGB: Double(approxDownloadGB))
                : .ltx(repo: repo, displayName: name)
        case .minimaxH3: return .minimaxH3(repo: repo, displayName: name)
        }
    }
}

extension Model3DModelPreset {
    var bundle: MediaBundle {
        switch family {
        case .hunyuan3d: return .model3d(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .trellis2: return .trellis2(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .pixal3d: return .pixal3d(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .idol: return .idol(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .flito: return .flito(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        }
    }
}

extension MusicModelPreset {
    var bundle: MediaBundle {
        switch family {
        case .acestep: return .music(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .minimaxMusic3: return .music3(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .yue2: return .yue2(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .heartmula: return .heartmula(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        case .acemusic: return .acemusic(repo: repo, displayName: name, sizeGB: approxDownloadGB)
        }
    }
}

extension SoundModelPreset {
    var bundle: MediaBundle { .sound(repo: repo, displayName: name, sizeGB: approxDownloadGB) }
}

// MARK: - Media pane generic surface

/// What every media preset can say about its cost: all a Create pane's picker
/// (`MediaModelPicks`) needs to rank a catalogue.
protocol MediaModelSizing: Identifiable where ID == String {
    var name: String { get }
    /// Peak unified-memory footprint, GB — already the full RAM-needed
    /// figure (not raw weight size), unlike `RecommendedModelPick.sizeGB`,
    /// so `meetsSystemRequirements` below needs no extra overhead multiplier.
    var approxRAMGB: Int { get }
}

extension MediaModelSizing {
    /// Whether what this Mac can give a model (the GPU's usable budget, not
    /// physical RAM) covers what the model needs. A soft signal for the UI
    /// (show a warning, never a download/use gate) — same "warn, don't block"
    /// policy as `RecommendedModelPick.meetsSystemRequirements` and
    /// `ImageGenView`'s oversized-model alert.
    func meetsSystemRequirements(memory: SystemMemoryInfo) -> Bool {
        memory.fit(neededGB: Double(approxRAMGB)).fitsAtAll
    }
}

/// Common surface every media-gen preset exposes to the Model Browser's Media
/// tab, so ONE generic row renders every modality instead of near-duplicate
/// views. The tab lists each modality's whole catalogue except 3D's, where it
/// lists `Model3DModelPreset.modelBrowserCatalog` alone.
protocol MediaModelPreset: MediaModelSizing, Hashable {
    var bundle: MediaBundle { get }
    /// Plain-English explanation shown under the model in the Media pane —
    /// the same idea as `RecommendedModelPick.blurb`.
    var description: String { get }
}

extension ImageModelPreset: MediaModelPreset {}
extension AudioModelPreset: MediaModelPreset {}
extension VideoModelPreset: MediaModelPreset {}
extension MusicModelPreset: MediaModelPreset {}
extension SoundModelPreset: MediaModelPreset {}
extension Model3DModelPreset: MediaModelPreset {}

/// ACE-Music's `drafter/`, part of the bundle since the server learned to draft
/// with it; older installs fetch it on demand.
enum AceMusicDrafter {
    static func gem(repo: String) -> DrafterGem {
        DrafterGem(kind: .packDrafter, repo: repo, subfolder: "drafter", sizeGB: 3.1)
    }

    /// The weights are what the server checks for; they land last.
    static func missing(packDir: String) -> Bool {
        !FileManager.default.fileExists(atPath: (packDir as NSString).appendingPathComponent("drafter/model.safetensors"))
    }
}
