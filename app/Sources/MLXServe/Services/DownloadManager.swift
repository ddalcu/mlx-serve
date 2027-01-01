import Foundation
import AppKit

@MainActor
class DownloadManager: ObservableObject {
    @Published var downloads: [String: DownloadState] = [:] {
        // Keep readyCache across 250 ms byte-progress ticks while transfers stay `.downloading`,
        // but still clear on any status transition, addition, removal, or explicit reset (`downloads = [:]`).
        didSet {
            let isProgressTick = !downloads.isEmpty
                && oldValue.count == downloads.count
                && oldValue.allSatisfy { downloads[$0.key]?.status == .downloading && $0.value.status == .downloading }
            if !isProgressTick { readyCache.removeAll() }
        }
    }
    /// New files per checked pack, keyed by repo (`PackUpdateCheck`).
    @Published var packUpdates: [String: PackUpdate] = [:]
    /// Latest HF listing per checked repo (path -> size), read by the socket's gem catalog.
    @Published var packListings: [String: [String: Int64]] = [:]
    /// The last manual "Check for Updates", keyed by `LocalModel.id`.
    @Published var updateChecks: [String: UpdateCheck] = [:]
    /// (checked, total) while that check runs.
    @Published var updateSweep: (Int, Int)? = nil

    /// In-flight `download`/`downloadGguf` tasks keyed by repoId, so the
    /// Cancel button can interrupt them. Removed in the wrapper's `defer`.
    private var activeTasks: [String: Task<Void, Never>] = [:]

    struct DownloadState: Equatable {
        /// Fraction of the WHOLE transfer: bytes banked across every file
        /// divided by the repo's total. There is deliberately no per-file
        /// fraction to render — every bar in the app drew one, so a repo of
        /// four shards ran 0→100% four times and read as a download that kept
        /// restarting. The file being fetched is named by `currentFile` /
        /// `fileIndex`, which is the honest way to say "still going".
        var progress: Double = 0
        var status: Status = .idle
        var statusText: String = ""
        var error: String?
        var currentFile: String = ""
        var fileIndex: Int = 0
        var fileCount: Int = 0
        var bytesPerSecond: Double = 0
        /// Actual destination directory the transfer is writing into (may differ from `newLayoutDir`
        /// when `destDirOverride` or `destRepoId` is used).
        var destDir: String? = nil
        /// A GGUF transfer's own files, relative to `destDir`: its folder is a shelf of other quants. Nil otherwise.
        var files: [String]? = nil

        enum Status: Equatable {
            case idle, downloading, paused, completed, failed
        }

        var speedFormatted: String {
            if bytesPerSecond > 1_000_000 {
                return String(format: "%.1f MB/s", bytesPerSecond / 1_000_000)
            } else if bytesPerSecond > 1_000 {
                return String(format: "%.0f KB/s", bytesPerSecond / 1_000)
            }
            return ""
        }

        var percentFormatted: String {
            String(format: "%.0f%%", progress * 100)
        }
    }

    /// Mutate one `DownloadState` in a single `@Published` dictionary write so multi-field
    /// updates emit one SwiftUI invalidation instead of N.
    private func updateDownload(_ repoId: String, _ mutate: (inout DownloadState) -> Void) {
        guard var state = downloads[repoId] else { return }
        mutate(&state)
        if state != downloads[repoId] { downloads[repoId] = state }
    }

    /// Where new downloads land. `~/.mlx-serve/models` unless the user has
    /// chosen a folder in Settings (Developer ID builds only — see
    /// `BuildFeatures.customModelFolders`).
    ///
    /// Cached rather than computed per read: a transfer in flight must not have
    /// its destination move out from under it because the user opened Settings.
    /// `refreshRoots()` is the one place it changes.
    @Published private(set) var modelsDir: String

    /// Set only by the test initializer. When present it PINS the destination —
    /// a test driving the download loop against a temp dir must not be steered
    /// by whatever the developer happens to have configured.
    private let pinnedRoot: String?
    private let retryBaseDelay: TimeInterval
    private let availableDiskSpace: (String) -> Int64?
    /// Separate-repo drafters for this manager, so a gem fetch's cleanup can be
    /// pointed somewhere other than the real folder.
    private let draftersRootPath: String

    /// `modelsRoot` exists so the download loop can be driven against a temp
    /// dir in tests; the app takes the configured destination. Kept in sync
    /// with the Zig resolver via `ModelRoots`, which is the single source of
    /// truth for both this and what the server is told to scan.
    init(modelsRoot: String? = nil, draftersRoot: String = DownloadManager.draftersRoot,
         retryBaseDelay: TimeInterval = 2.0,
         availableDiskSpace: @escaping (String) -> Int64? = VolumeCapacity.available(atPath:)) {
        if modelsRoot == nil { Self.reactivateDownloadFolderAccess() }
        let root = modelsRoot ?? ModelRoots().downloadRoot
        try? FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        modelsDir = root
        pinnedRoot = modelsRoot
        draftersRootPath = draftersRoot
        self.retryBaseDelay = retryBaseDelay
        self.availableDiskSpace = availableDiskSpace
    }

    /// Security-scoped bookmark for the chosen download folder, re-armed at the
    /// point the destination is adopted. A no-op in the unsandboxed Developer
    /// ID build (which is the only build that can pick a folder today), and the
    /// convention every other picked path here follows — a bookmark stored and
    /// never started is a folder that works until relaunch.
    static let downloadFolderBookmarkName = "modelDownloadFolder"

    private static func reactivateDownloadFolderAccess() {
        guard ModelRoots().configuredDownloadRoot != nil else { return }
        _ = SecurityScopedBookmark.startAccessOnce(name: downloadFolderBookmarkName)
    }

    /// Re-read the configured download folder. Called when the setting changes;
    /// a transfer already running keeps the destination it started with, which
    /// is the only way a partial file and its `.parts` sidecar stay together.
    func refreshRoots() {
        guard pinnedRoot == nil else { return }
        Self.reactivateDownloadFolderAccess()
        let root = ModelRoots().downloadRoot
        guard root != modelsDir else { return }
        try? FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        modelsDir = root
    }

    /// Every folder to scan, download destination first. This is what the
    /// server is handed, one `--model-dir` per entry.
    func scanRoots() -> [String] {
        ModelRoots().scanRoots(toolRoots: ToolModelRoots.detected(lmStudioRoot: lmStudioRoot))
    }

    /// The folders the app owns for READS — where a repo the user already
    /// downloaded may live: `modelsDir` (the write destination) first, then the
    /// built-in root, which keeps everything downloaded before the destination
    /// moved. Writes and cancel-cleanup stay on `modelsDir` alone. A test-pinned
    /// root stays alone so a temp-dir test can never resolve into — or delete
    /// from — the developer's real library.
    var ownedRoots: [String] {
        guard pinnedRoot == nil, modelsDir != ModelRoots.builtInRoot else { return [modelsDir] }
        return [modelsDir, ModelRoots.builtInRoot]
    }

    /// The folders READS check — everything the server scans (destination,
    /// built-in, LM Studio, custom folder), so a pack in ANY served folder
    /// never reads as "not downloaded" (`ModelRoots.readRoots`). Writes and
    /// deletes stay on `ownedRoots`. A test-pinned root stays alone —
    /// hermetic tests must never resolve into the developer's real library.
    var readRoots: [String] {
        guard pinnedRoot == nil else { return [modelsDir] }
        return ModelRoots().readRoots(toolRoots: ToolModelRoots.detected(lmStudioRoot: lmStudioRoot))
    }

    // MARK: - Path resolution
    //
    // New downloads land under `<modelsDir>/<author>/<name>/` (same shape as
    // LM Studio). Pre-existing flat dirs (`<modelsDir>/<name>/`) keep working
    // through the discoverer's fallback scan and `existingModelDir(for:)` —
    // no automatic migration; users can move dirs manually if they want.

    /// True iff a filename is a GGUF mlx-serve can serve — i.e. a language-model
    /// quant, not one of the SIDECARS a GGUF folder ships beside it. As of the
    /// embedded llama.cpp engine that's ANY `.gguf` except `isGgufSidecar`.
    nonisolated static func isSupportedGguf(_ filename: String) -> Bool {
        let lower = filename.lowercased()
        guard lower.hasSuffix(".gguf") else { return false }
        return !isGgufSidecar(filename)
    }

    /// True iff a basename is a non-LLM `.gguf` companion file. Two kinds ship
    /// today, and NEITHER is loadable as a language model:
    ///
    /// - `mmproj-*.gguf` — the multimodal-projection sidecar (llama.cpp / ollama /
    ///   LM Studio convention for side-loaded CLIP vision & audio encoders;
    ///   `general.architecture=clip`, llama.cpp refuses to load it as an LLM).
    /// - `*tokenizer*.gguf` — audio/speech tokenizers shipped beside a TTS model
    ///   (live: `qwen3-tts-tokenizer-f16.gguf`, 341 MB, sitting next to
    ///   `qwen3-tts-0.6b-f16.gguf`).
    /// - `*-MTP-*.gguf` — the speculative-decode DRAFT HEAD (llama.cpp
    ///   convention; live: `DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf` in
    ///   antirez/deepseek-v4-gguf). Not loadable as a chat model — it's a
    ///   dependency of the main quant, downloaded alongside it.
    /// - `*-Vision.gguf` — DeepSeek-V4.1's DS4 vision tower, loaded beside the set.
    ///
    /// This has to be exhaustive because discovery lists EVERY quant in a folder
    /// as a separately selectable model — anything not filtered here becomes a
    /// tray entry the user can pick and the server can only fail to load. Mirrors
    /// the Zig `model_discovery.isGgufSidecarBasename` so client and server agree.
    nonisolated static func isGgufSidecar(_ filename: String) -> Bool {
        let lower = (filename as NSString).lastPathComponent.lowercased()
        guard lower.hasSuffix(".gguf") else { return false }
        // `-MTP-` / `-DSpark-` matched as delimited tokens so a chat quant
        // whose scheme name merely contains the letters isn't caught. The
        // DSpark support GGUF (`DeepSeek-V4-Flash-DSpark-support.gguf`) is
        // 0731's replacement for the legacy MTP draft head — same --mtp slot
        // server-side, never a servable chat quant.
        return lower.hasPrefix("mmproj") || lower.contains("tokenizer")
            || lower.hasPrefix("mtp-") // llama.cpp's head-only `convert --mtp` export
            || lower.hasPrefix("dspark-") // Unsloth's DeepSeek-V4.1 stage bundle
            || lower.contains("-mtp-") || lower.contains("-mtp.")
            || lower.contains("-dspark-") || lower.contains("-dspark.")
            || lower.hasSuffix("-vision.gguf") // DeepSeek-V4.1's DS4 vision tower beside the set
    }

    /// Retained for the mmproj-specific call sites (the Swift mirror of the
    /// server's `isMmprojGgufBasename`).
    nonisolated static func isMmprojGguf(_ filename: String) -> Bool {
        let lower = filename.lowercased()
        return lower.hasSuffix(".gguf") && lower.hasPrefix("mmproj")
    }

    /// The `modelType` the server reports for a GGUF filename: `gguf` (the
    /// llama.cpp engine), or nil when it isn't a GGUF.
    nonisolated static func ggufModelType(forBasename filename: String) -> String? {
        filename.lowercased().hasSuffix(".gguf") ? "gguf" : nil
    }

    /// Short, human-friendly label for a GGUF file in the quant picker: surfaces a
    /// quant token like `Q4_K_M` / `IQ2_XXS` / `MXFP4` / `F16` when present, else
    /// the extension-stripped basename. Pure + testable.
    ///
    /// `MXFP`/`NVFP` lead the alternation because they are real quant families,
    /// not an `F`-then-digit accident: without them `…-MXFP4Experts-F16HC-…`
    /// skipped past its own scheme and labelled a 4-bit file "F16HC".
    nonisolated static func quantLabel(forFilename filename: String) -> String {
        let base = (filename as NSString).lastPathComponent
        if let r = base.range(of: "(MXFP|NVFP|IQ|Q|BF|F)[0-9][A-Za-z0-9_]*", options: [.regularExpression, .caseInsensitive]) {
            return String(base[r])
        }
        return (base as NSString).deletingPathExtension
    }

    /// Where a fresh download of `repoId` should be written. New 2-level layout.
    /// `repoId` should be `author/name`; bare names land at the legacy top level.
    nonisolated static func newLayoutDir(rootDir: String, repoId: String) -> String {
        let parts = repoId.split(separator: "/").map(String.init)
        guard parts.count >= 2 else {
            return (rootDir as NSString).appendingPathComponent(parts.last ?? repoId)
        }
        let author = parts[parts.count - 2]
        let name = parts[parts.count - 1]
        return ((rootDir as NSString).appendingPathComponent(author) as NSString)
            .appendingPathComponent(name)
    }

    /// A second copy of the same model in a format the server never reads
    /// (`pytorch_model-0000N-of-0000M.bin`, `consolidated.pth`, flax/TF). Mirrors
    /// `cli.isTorchShadowBin` + its skip-extension list.
    nonisolated static func isTorchShadowWeight(_ path: String) -> Bool {
        let base = (path as NSString).lastPathComponent.lowercased()
        for ext in [".pth", ".h5", ".msgpack", ".ckpt"] where base.hasSuffix(ext) { return true }
        guard base.hasSuffix(".bin") else { return false }
        return ["pytorch_model", "rust_model", "tf_model"].contains { base.hasPrefix($0) }
    }

    /// Filter a HuggingFace `/tree/main?recursive=true` listing down to the
    /// files a model download actually needs: top-level config / tokenizer /
    /// weight files, PLUS the speculation sidecars the server auto-loads (the
    /// pack's `drafter/`, and the MTP head). Two nested sidecar layouts are pulled: `mtp/weights.safetensors`
    /// (mlx-serve native) and `optiq/mtp.safetensors` (oMLX OptiQ). Without them
    /// an MTP model silently loses its speculative-decoding speedup because a
    /// non-recursive listing returns the dir as a bare entry that the
    /// `type == "file"` filter drops. A nested file the shard index names
    /// (`indexedShards`) is part of the checkpoint and rides along; any other
    /// nested file — `original/` or alternate-precision shadow copies — is
    /// skipped so we don't pull tens of GB of unused weights. The sidecar
    /// allowlist mirrors `mtp.sidecar_rel_paths`; keep them in sync. Returns
    /// (path, size) pairs.
    nonisolated static func selectNeededFiles(from entries: [[String: Any]], selection: FileSelection = .chatDefault,
                                              indexedShards: Set<String> = []) -> [(String, Int64)] {
        // `.bin` is allowed because some packs ship an engine-READ binary
        // sidecar (qwen4_exp's `ngram_table.bin`, mmapped at serve time); the
        // extension allowlist used to drop it, so app-downloaded packs failed
        // to load while `mlx-serve pull` (a denylist) got it. Torch/flax shadow
        // weights stay out on both sides — same rule as `cli.shouldDownload`,
        // keep them in sync. `.tiktoken` is YuE2's tokenizer (rank file, no
        // tokenizer.json): without it a downloaded pack never reaches ready.
        let neededExtensions: Set<String> = ["json", "safetensors", "jinja", "model", "txt", "bin", "u32", "tiktoken"]
        return entries.compactMap { file -> (String, Int64)? in
            guard let path = file["path"] as? String,
                  let ftype = file["type"] as? String, ftype == "file" else { return nil }
            // Depth gate. Variant: exactly the named subfolder's own files
            // (`4bit/config.json`), never anything deeper. Chat default:
            // top-level files + the pack's `drafter/` + the MTP sidecar (native
            // `mtp/` dir, or OptiQ's single `optiq/mtp.safetensors`) + DeepSeek-V4.1's
            // `engram/` tables + ModelOpt's `tensors/` shards (same list as `cli.shouldDownload`). Media (recursive): keep nested
            // weight subdirs (FLUX's transformer/vae/text_encoder, TTS's
            // speech_tokenizer).
            if let folder = selection.packFolder {
                guard path.hasPrefix(folder + "/") else { return nil }
            } else if let sub = selection.subfolder {
                guard path.hasPrefix(sub + "/") else { return nil }
                guard !path.dropFirst(sub.count + 1).contains("/") else { return nil }
            } else if !selection.recursive {
                guard !path.contains("/") || path.hasPrefix("mtp/") || path.hasPrefix(DrafterGems.packFolder + "/")
                    || path.hasPrefix("engram/") || path.hasPrefix("tensors/") || path == "optiq/mtp.safetensors"
                    || path.hasPrefix("audio_tokenizer/")   // a model that speaks: its speech codec (LFM3-Audio, Omni)
                    || path.hasPrefix("loop/")   // a Sushi pack's looped-reasoning adapter
                    || indexedShards.contains(path) else { return nil }
            }
            let ext = (path as NSString).pathExtension.lowercased()
            // `.mistral5-stq` marks a Sushi Mistral 5 pack (same exception as `cli.shouldDownload`).
            guard neededExtensions.contains(ext) || (path as NSString).lastPathComponent == "chat_template.jinja"
                    || path == ".mistral5-stq" else { return nil }
            if Self.isTorchShadowWeight(path) { return nil }
            // Per-bundle junk filter.
            if selection.excludeSubstrings.contains(where: { path.contains($0) }) { return nil }
            // Safetensors allowlist (LTX): keep only the engine's 3 files, skip
            // the LoRAs / upscalers / alternate transformers (~50 GB unused).
            if ext == "safetensors", let keep = selection.keepSafetensors,
               !keep.contains((path as NSString).lastPathComponent) { return nil }
            let size = file["size"] as? Int64 ?? (file["size"] as? Int).map { Int64($0) } ?? 0
            return (path, size)
        }
    }

    /// Path of an existing model on disk. Prefers the new 2-level layout; falls
    /// back to the legacy flat layout. Returns nil when neither holds a model.
    ///
    /// "Holds a model" is `config.json` OR at least one servable `.gguf` — a
    /// GGUF download writes exactly one file and no config, so gating purely on
    /// config.json made every GGUF folder unresolvable (which in turn made
    /// `isReady`'s GGUF fast-path below dead code, and a downloaded quant read
    /// as missing the moment the in-memory download row went away).
    nonisolated static func existingModelDir(rootDir: String, repoId: String) -> String? {
        let fm = FileManager.default
        let new = newLayoutDir(rootDir: rootDir, repoId: repoId)
        if holdsModel(new, fm: fm) { return new }
        let name = repoId.split(separator: "/").last.map(String.init) ?? repoId
        let legacy = (rootDir as NSString).appendingPathComponent(name)
        if holdsModel(legacy, fm: fm) { return legacy }
        return nil
    }

    private nonisolated static func holdsModel(_ dir: String, fm: FileManager) -> Bool {
        if holdsWeightLayout(dir) { return true }
        // Recursive: a large GGUF quant's only `.gguf` files are nested shards
        // (`<quant>/<quant>-00001-of-00002.gguf`), so a shallow scan misses them.
        return !ggufQuantPaths(inDir: dir).isEmpty
    }

    /// True when `dir` holds a safetensors model of any layout we serve. The
    /// ONE answer to "is this repo on disk?" for everything that isn't a GGUF —
    /// `ServerManager.resolveModelDir` asks it too, because a second copy of the
    /// marker list is exactly how the two sites drifted apart on klein 9B.
    ///
    /// Three shapes, each a fact about real repos rather than a preference:
    /// standard MLX (`config.json`), diffusers (`model_index.json` + weight
    /// subdirs, Mage-Flow), and CONFIGLESS weight subdirs — no root json at all,
    /// which is what `mlx-community/flux2-klein-9b-4bit` ships. Gating on the
    /// root markers made its complete 8.9 GB download read as absent forever
    /// (the Kokoro-vs-`tts()` bug: the pane offers Download, the click reverts).
    /// The server has the same problem and solves it the same way — it
    /// classifies that repo from the DiT's weight NAMES (the flux2 plugin's `claims`), not
    /// from a root file.
    nonisolated static func holdsWeightLayout(_ dir: String) -> Bool {
        let fm = FileManager.default
        for marker in ["config.json", "model_index.json"] {
            if fm.fileExists(atPath: (dir as NSString).appendingPathComponent(marker)) { return true }
        }
        if markerModelType(inDir: dir) != nil { return true }
        // A `transformer/` holding real weights. Deliberately not "has the
        // subdir": a download that got as far as creating the folder must still
        // read as incomplete, and an in-flight transfer's `.partial` is not a
        // weight. The DiT dir is the narrowest marker that no chat model has.
        let dit = (dir as NSString).appendingPathComponent("transformer")
        let shards = (try? fm.contentsOfDirectory(atPath: dit)) ?? []
        return shards.contains { $0.hasSuffix(".safetensors") }
    }

    /// The file beside config.json that makes a media `model_type` a COMPLETE
    /// pack. Twin of `model_discovery.requiredMediaMarker`: the server skips a
    /// dir without it, so the app must not hand it that dir by path.
    nonisolated static func requiredMediaMarker(modelType: String) -> String? {
        switch modelType {
        case "AudioVideo": return "connector.safetensors"
        case "minimax_h3", "minimax_h3_image": return "transformer.safetensors"
        case "minimax_music3": return "vocoder.safetensors"
        case "yue2": return "vae.safetensors"
        case "heartmula": return "codec.safetensors"
        case "acemusic": return "dit/weights.safetensors"
        case "acestep": return "text_encoder/model.safetensors"
        case "stable_audio3": return "t5gemma-b-b-ul2/model.safetensors"
        case "moss_image", "bailingmm_moe_v2_lite": return "vae/diffusion_pytorch_model.safetensors"
        case "trellis2": return "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"
        case "pixal3d": return "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"
        case "idol": return "vae/model.safetensors"
        case "flito": return "generator.safetensors"
        default: return nil
        }
    }

    /// False only for a dir whose config.json names a media type and whose
    /// completeness marker is missing.
    nonisolated static func holdsCompleteMediaPack(_ dir: String) -> Bool {
        let fm = FileManager.default
        let cfg = fm.contents(atPath: (dir as NSString).appendingPathComponent("config.json"))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        guard let mt = cfg?["model_type"] as? String ?? markerModelType(inDir: dir),
              let marker = requiredMediaMarker(modelType: mt) else { return true }
        return fm.fileExists(atPath: (dir as NSString).appendingPathComponent(marker))
    }

    /// The model_type a marker file decides, or nil (a pack whose config.json names a trunk it is not served as).
    nonisolated static func markerModelType(inDir dir: String) -> String? {
        let fm = FileManager.default
        if fm.fileExists(atPath: (dir as NSString).appendingPathComponent("joint_head_config.json")) { return "clef" }
        if isD1Config(atPath: (dir as NSString).appendingPathComponent("config.json")) { return "d1" }
        if isStableAudio3Config(atPath: (dir as NSString).appendingPathComponent("model_config.json")) { return "stable_audio3" }
        if isIdolConfig(atPath: (dir as NSString).appendingPathComponent("config.json")) { return "idol" }
        if isAceMusicConfig(atPath: (dir as NSString).appendingPathComponent("config.json")) { return "acemusic" }
        if isPixal3dPipeline(inDir: dir) { return "pixal3d" }
        if isTrellis2Pipeline(atPath: (dir as NSString).appendingPathComponent("pipeline.json")) { return "trellis2" }
        if qwen3AsrThinker(dir) == "qwen3_forced_aligner" { return "qwen3_forced_aligner" }
        if isMistralLarge5Params(atPath: (dir as NSString).appendingPathComponent("params.json")) { return "mistral_large5" }
        return nil
    }

    /// Mistral's own release of NemoChonk (`params.json` + `consolidated-*.safetensors`, no config.json): a
    /// `hybrid_layer_pattern` beside a `gdp` block. Twin of `modelTypeFromObject` in `src/sdk/plugin.zig`.
    nonisolated static func isMistralLarge5Params(data: Data) -> Bool {
        guard let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let pattern = cfg["hybrid_layer_pattern"] as? String, !pattern.isEmpty else { return false }
        return cfg["gdp"] is [String: Any]
    }

    nonisolated static func isMistralLarge5Params(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path) else { return false }
        return isMistralLarge5Params(data: data)
    }

    /// A d1 decision checkpoint (D1-3B, d1-2B, d1-Omni-2B): its config's `auto_map` names one of the cards' own
    /// classes, which is what tells it from the chat LFM2.5-VL / LFM3 it is built on. Twin of the d1 plugin's `claims`.
    nonisolated static func isD1Config(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let map = cfg["auto_map"] as? [String: Any] else { return false }
        return ["modeling_d1.D1Model", "modeling_d1_lfm3_vl.D1Model", "modeling_d1_lfm3_omni.D1Model"]
            .contains(map["AutoModel"] as? String ?? "")
    }

    /// speridlabs' Idol release: its config.json has no `model_type`, its denoiser's class name tells it. Twin of the
    /// idol plugin's `claims`.
    nonisolated static func isIdolConfig(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return (cfg["denoiser"] as? [String: Any])?["name"] as? String == "LatentSeqMMFlowModel"
    }

    /// Microsoft's TRELLIS.2 image-to-3D pack: no root config.json, its `pipeline.json` names the pipeline.
    /// Twin of `model_discovery.peekTrellis2Pipeline`.
    nonisolated static func isTrellis2Pipeline(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return cfg["name"] as? String == "Trellis2ImageTo3DPipeline"
    }

    /// TencentARC's Pixal3D pack: TRELLIS.2's pipeline.json, name and all, over flows whose own config reads
    /// `"image_attn_mode": "proj"`. Twin of `model_discovery.peekPixal3dPipeline`.
    nonisolated static func isPixal3dPipeline(inDir dir: String) -> Bool {
        let pipe = (dir as NSString).appendingPathComponent("pipeline.json")
        guard isTrellis2Pipeline(atPath: pipe),
              let data = FileManager.default.contents(atPath: pipe),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let models = (cfg["args"] as? [String: Any])?["models"] as? [String: Any],
              let ss = models["sparse_structure_flow_model"] as? String,
              let flowData = FileManager.default.contents(atPath: (dir as NSString).appendingPathComponent(ss + ".json")),
              let flow = try? JSONSerialization.jsonObject(with: flowData) as? [String: Any] else { return false }
        return (flow["args"] as? [String: Any])?["image_attn_mode"] as? String == "proj"
    }

    /// ACE Music's published repo: its root config.json names the model, not a `model_type`. Twin of the acemusic
    /// plugin's `claims`.
    nonisolated static func isAceMusicConfig(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return cfg["model"] as? String == "ace-music-v1-flash"
    }

    /// A stable-audio-tools inpainting model conditioned on T5Gemma: the
    /// Stable Audio 3 family as Stability publishes it. Twin of
    /// the stable_audio3 plugin's `claims`.
    nonisolated static func isStableAudio3Config(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              cfg["model_type"] as? String == "diffusion_cond_inpaint",
              let model = cfg["model"] as? [String: Any],
              let cond = model["conditioning"] as? [String: Any],
              let configs = cond["configs"] as? [[String: Any]] else { return false }
        return configs.contains { $0["type"] as? String == "t5gemma" }
    }

    /// File size in bytes, resolving symlinks first. Hugging Face snapshots
    /// symlink every file into a sibling `blobs/` dir, and a bare
    /// `attributesOfItem` reports the LINK's own size (the target-path length,
    /// ~76 B) rather than the blob's — which would make every HF-cached weight
    /// look sub-1 MB and get filtered out as a stub, or a GGUF row read "0 MB".
    /// A no-op for the real files under the other roots. Returns 0 when absent
    /// or on a dangling link.
    nonisolated static func resolvedFileSize(_ path: String) -> UInt64 {
        let resolved = (path as NSString).resolvingSymlinksInPath
        return (try? FileManager.default.attributesOfItem(atPath: resolved)[.size] as? UInt64) ?? 0
    }

    /// Servable `.gguf` basenames DIRECTLY in a directory, sorted. Excludes
    /// mmproj/tokenizer sidecars and sub-1 MB stubs, and `.partial` files are a
    /// different extension so an in-flight transfer never counts as an on-disk
    /// quant. Non-recursive — for the flat single-file-per-quant layout. Sharded
    /// repos (shards nested in per-quant subfolders) need `ggufQuantPaths`.
    nonisolated static func ggufQuantFiles(inDir dir: String) -> [String] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: dir) else { return [] }
        return entries
            .filter { isSupportedGguf($0) }
            .filter { name in
                resolvedFileSize((dir as NSString).appendingPathComponent(name)) >= 1_000_000
            }
            .sorted()
    }

    /// Servable `.gguf` files under a directory, RECURSIVELY, as repo-relative
    /// paths (e.g. `Hy3-IQ1_M/Hy3-IQ1_M-00001-of-00002.gguf`), sorted. Same
    /// filters as `ggufQuantFiles` (sidecars + sub-1 MB stubs dropped) but walks
    /// subfolders so a sharded quant's shards are found. `GgufQuant.groupQuants`
    /// folds the returned paths back into quants.
    nonisolated static func ggufQuantPaths(inDir dir: String) -> [String] {
        let fm = FileManager.default
        guard let en = fm.enumerator(atPath: dir) else { return [] }
        var out: [String] = []
        while let rel = en.nextObject() as? String {
            guard isSupportedGguf(rel) else { continue }
            let full = (dir as NSString).appendingPathComponent(rel)
            if resolvedFileSize(full) >= 1_000_000 { out.append(rel) }
        }
        return out.sorted()
    }

    /// Servable `.gguf` quant paths for a MODEL dir specifically (repo-relative,
    /// sorted): top-level flat quants PLUS the shards of immediate "pure quant
    /// subfolders" (`<quant>/<quant>-NNNNN-of-MMMMM.gguf`, a subfolder whose
    /// every entry is a split shard). Unlike `ggufQuantPaths` this does NOT
    /// recurse arbitrarily — `makeLocalModels` is also called on AUTHOR dirs (to
    /// detect "this isn't a model dir, scan its children"), and full recursion
    /// there would fold shards from sibling model repos into one bogus
    /// author-named model. A real model repo directory is not a pure shard
    /// folder, so this can't mistake one for a sharded quant.
    nonisolated static func ggufQuantPathsForModelDir(_ dir: String) -> [String] {
        let fm = FileManager.default
        var out = ggufQuantFiles(inDir: dir)   // flat quants (top-level .gguf)
        if let entries = try? fm.contentsOfDirectory(atPath: dir) {
            for sub in entries where !sub.hasPrefix(".") {
                let subPath = (dir as NSString).appendingPathComponent(sub)
                guard let shards = shardSubfolderShards(subPath) else { continue }
                for shard in shards { out.append((sub as NSString).appendingPathComponent(shard)) }
            }
        }
        return out.sorted()
    }

    /// Quants a download left unfinished: a `.gguf.partial` at the top level or in a quant subfolder, or a
    /// split quant missing shards. Grouped with their committed shards, so each is one row.
    nonisolated static func unfinishedGgufQuants(inDir dir: String, committed: [String]) -> [GgufQuant] {
        let fm = FileManager.default
        let top = (try? fm.contentsOfDirectory(atPath: dir)) ?? []
        var partials = top.filter { $0.hasSuffix(".gguf.partial") }
        for sub in top where !sub.hasPrefix(".") {
            let names = (try? fm.contentsOfDirectory(atPath: (dir as NSString).appendingPathComponent(sub))) ?? []
            partials += names.filter { $0.hasSuffix(".gguf.partial") }.map { (sub as NSString).appendingPathComponent($0) }
        }
        let pending = Set(partials.map { String($0.dropLast(".partial".count)) })
        return GgufQuant.groupQuants(committed + pending).filter { q in
            !q.isComplete || q.allFiles.contains { pending.contains($0) }
        }
    }

    /// If `dir` is a pure quant subfolder — non-empty and every entry a servable
    /// `.gguf` SPLIT shard (`-NNNNN-of-MMMMM`), no config/README/nested dirs —
    /// return its shard basenames; else nil. This is what tells a quant
    /// subfolder (`Hy3-IQ1_M/`) apart from a nested model repo, so scanning an
    /// author dir never mistakes a model for a sharded quant. `.partial` files
    /// (an in-flight shard) are ignored, not disqualifying.
    private nonisolated static func shardSubfolderShards(_ dir: String) -> [String]? {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir, isDirectory: &isDir), isDir.boolValue,
              let entries = try? fm.contentsOfDirectory(atPath: dir), !entries.isEmpty else { return nil }
        var shards: [String] = []
        for e in entries where !e.hasPrefix(".") {
            if e.hasSuffix(".partial") { continue }
            let full = (dir as NSString).appendingPathComponent(e)
            var eIsDir: ObjCBool = false
            fm.fileExists(atPath: full, isDirectory: &eIsDir)
            if eIsDir.boolValue { return nil }                                   // nested dir ⇒ not a shard folder
            guard isSupportedGguf(e), GgufQuant.shardCount(forName: e) != nil else { return nil }
            if resolvedFileSize(full) >= 1_000_000 { shards.append(e) }
        }
        return shards.isEmpty ? nil : shards
    }

    /// The quant basenames of `repoId` present DIRECTLY on disk (flat layout).
    /// Empty for a safetensors repo or one we don't have.
    nonisolated static func downloadedGgufFiles(rootDir: String, repoId: String) -> [String] {
        guard let dir = existingModelDir(rootDir: rootDir, repoId: repoId) else { return [] }
        return ggufQuantFiles(inDir: dir)
    }

    func downloadedGgufFiles(repoId: String) -> [String] {
        guard let dir = existingModelDir(for: repoId) else { return [] }
        return Self.ggufQuantFiles(inDir: dir)
    }

    /// The repo-relative `.gguf` paths of `repoId` present on disk, RECURSIVELY
    /// — the shard-aware input for the Discover row's quant menu. A flat repo
    /// returns basenames (== `downloadedGgufFiles`); a sharded repo returns
    /// nested shard paths so `GgufQuant.groupQuants` can tell a complete quant
    /// from an interrupted one.
    nonisolated static func downloadedGgufPaths(rootDir: String, repoId: String) -> [String] {
        guard let dir = existingModelDir(rootDir: rootDir, repoId: repoId) else { return [] }
        return ggufQuantPaths(inDir: dir)
    }

    func downloadedGgufPaths(repoId: String) -> [String] {
        guard let dir = existingModelDir(for: repoId) else { return [] }
        return Self.ggufQuantPaths(inDir: dir)
    }

    func newLayoutDir(for repoId: String) -> String {
        Self.newLayoutDir(rootDir: modelsDir, repoId: repoId)
    }

    /// Where `repoId` lives, across every SERVED root. Reads must check them
    /// all: resolving against the destination alone is how moving it made a
    /// pre-move library read as absent, and skipping the custom scan folder is
    /// how a pack there got a Download bar over a copy already being served.
    /// Write targets keep using `newLayoutDir(for:)`.
    func existingModelDir(for repoId: String) -> String? {
        Self.existingModelDir(roots: readRoots, repoId: repoId)
    }

    /// First root holding the repo wins — the destination leads `ownedRoots`,
    /// so its copy shadows one in the built-in folder, mirroring the server's
    /// first-wins rule on repeated `--model-dir` flags.
    nonisolated static func existingModelDir(roots: [String], repoId: String) -> String? {
        for root in roots {
            if let dir = existingModelDir(rootDir: root, repoId: repoId) { return dir }
        }
        return nil
    }

    /// User-configurable extra discovery root. Persisted in UserDefaults under
    /// `customModelPath` so it survives app restarts. The raw stored value is
    /// kept verbatim (we don't erase a broken path) so the user can see and
    /// fix it in Settings; discovery, however, only uses it when it resolves
    /// to an existing directory.
    private static let customRootDefaultsKey = "customModelPath"

    @Published var customRoot: String? = {
        let raw = UserDefaults.standard.string(forKey: DownloadManager.customRootDefaultsKey) ?? ""
        return raw.isEmpty ? nil : raw
    }() {
        didSet {
            let trimmed = customRoot?.trimmingCharacters(in: .whitespacesAndNewlines)
            if let t = trimmed, !t.isEmpty {
                UserDefaults.standard.set(t, forKey: Self.customRootDefaultsKey)
            } else {
                UserDefaults.standard.removeObject(forKey: Self.customRootDefaultsKey)
            }
        }
    }

    /// Canonicalize a directory path for de-duplication against the default
    /// roots. Returns nil when the path is empty or doesn't resolve to an
    /// existing directory.
    private func resolvedCustomRoot() -> String? {
        guard let raw = customRoot?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        let expanded = (raw as NSString).expandingTildeInPath
        let standardized = URL(fileURLWithPath: expanded).standardizedFileURL.path
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: standardized, isDirectory: &isDir), isDir.boolValue else { return nil }
        // Skip if it's the same folder we already scan as one of the defaults.
        for owned in ownedRoots
        where URL(fileURLWithPath: owned).standardizedFileURL.path == standardized {
            return nil
        }
        if let lm = lmStudioRoot,
           URL(fileURLWithPath: lm).standardizedFileURL.path == standardized {
            return nil
        }
        if let hf = huggingFaceRoot,
           URL(fileURLWithPath: hf).standardizedFileURL.path == standardized {
            return nil
        }
        return standardized
    }

    /// LM Studio's downloads root, resolved once at app launch.
    /// Reads `~/.lmstudio/settings.json`'s `downloadsFolder` field; falls back to
    /// `~/.lmstudio/models`. nil if LM Studio isn't installed or the folder is unreachable.
    let lmStudioRoot: String? = DownloadManager.lmStudioRootPath()

    /// The same resolution, reachable from `nonisolated` code — the launch-flag
    /// builder needs it and cannot touch this `@MainActor` instance.
    /// `home` is a parameter for the same reason `ToolModelRoots.detected` has
    /// one: a resolver that reaches the real home directory cannot be tested
    /// without depending on whether the machine running the tests happens to
    /// have LM Studio installed.
    nonisolated static func lmStudioRootPath(home: String = NSHomeDirectory()) -> String? {
        let settingsPath = (home as NSString).appendingPathComponent(".lmstudio/settings.json")
        let configured: String? = {
            guard let data = FileManager.default.contents(atPath: settingsPath),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let folder = json["downloadsFolder"] as? String,
                  !folder.isEmpty else { return nil }
            return (folder as NSString).expandingTildeInPath
        }()
        let fallback = (home as NSString).appendingPathComponent(".lmstudio/models")
        let candidate = configured ?? fallback
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: candidate, isDirectory: &isDir), isDir.boolValue else { return nil }
        return candidate
    }

    /// The Hugging Face hub cache root — where `huggingface_hub` (and therefore
    /// `mlx_lm.load` / `huggingface-cli`) downloads. nil when it does not exist
    /// on disk. Read-only: the app scans + loads from it but never
    /// writes/deletes into its blob layout.
    ///
    /// A `var` because the cache is MOVABLE by environment and a Finder-
    /// launched bundle cannot see the environment that moved it — the login
    /// shell is asked off-main at launch (`refreshHuggingFaceRootFromLoginShell`).
    var huggingFaceRoot: String? = DownloadManager.huggingFaceRootPath()

    /// Resolve the hub cache the way `huggingface_hub` itself does:
    /// `HF_HUB_CACHE` > `$HF_HOME/hub` > `$XDG_CACHE_HOME/huggingface/hub` >
    /// `~/.cache/huggingface/hub`. A CONFIGURED root that is not on disk is nil
    /// rather than a fall-through to the default cache — the whole point of the
    /// variable is that the models live somewhere else, so serving the default
    /// would be answering a question nobody asked.
    nonisolated static func huggingFaceRootPath(
        environment: [String: String] = LoginShellEnv.huggingFaceEnvironment(),
        home: String = NSHomeDirectory()
    ) -> String? {
        func value(_ key: String) -> String? {
            guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else { return nil }
            return (raw as NSString).expandingTildeInPath
        }
        let candidate: String
        if let hub = value("HF_HUB_CACHE") {
            candidate = hub
        } else if let hfHome = value("HF_HOME") {
            candidate = (hfHome as NSString).appendingPathComponent("hub")
        } else if let xdg = value("XDG_CACHE_HOME") {
            candidate = (xdg as NSString).appendingPathComponent("huggingface/hub")
        } else {
            candidate = ((home as NSString).appendingPathComponent(".cache/huggingface/hub"))
        }
        return ModelRoots.existingDirectory(candidate)
    }

    /// Ask the login shell for the HF variables and re-resolve. Returns true
    /// when the root MOVED, so the caller can rescan. Spawns a shell — call it
    /// off the main thread.
    nonisolated static func loginShellHuggingFaceRoot() -> String? {
        LoginShellEnv.primeHuggingFace()
        return huggingFaceRootPath()
    }

    /// Adopt the login shell's answer. True when the root changed.
    func refreshHuggingFaceRootFromLoginShell() async -> Bool {
        let resolved = await Task.detached(priority: .utility) {
            DownloadManager.loginShellHuggingFaceRoot()
        }.value
        guard resolved != huggingFaceRoot else { return false }
        huggingFaceRoot = resolved
        return true
    }

    /// Check if a model has all required files for loading.
    /// Verifies: config.json, tokenizer files, chat template, and ALL safetensors shards.
    /// For GGUF-backed models the check is just "directory contains
    /// at least one non-trivial .gguf" — they ship a single artifact, not the
    /// MLX safetensors tree.
    func isReady(_ repoId: String) -> Bool {
        remembered(repoId) { readyOnDisk(repoId) }
    }

    private func readyOnDisk(_ repoId: String) -> Bool {
        guard let modelDir = existingModelDir(for: repoId) else { return false }
        let fm = FileManager.default

        // GGUF fast-path. Check BEFORE the safetensors gate so a dir that
        // legitimately has no config.json still resolves as ready. Any COMPLETE
        // quant makes the repo ready. Grouping is shard-aware: a single-file quant is one complete
        // group; a sharded quant is ready only once every shard has landed (an
        // interrupted split download must read as not-ready → resume).
        let quantPaths = Self.ggufQuantPaths(inDir: modelDir)
        if !quantPaths.isEmpty {
            if GgufQuant.groupQuants(quantPaths).contains(where: { $0.isComplete }) { return true }
            // A dir whose only quant is an incomplete split isn't ready; fall
            // through to the safetensors gate (which also fails) → false.
        }

        // Native Mistral models specify their architecture in params.json.
        let hasConfig = fm.fileExists(atPath: (modelDir as NSString).appendingPathComponent("config.json"))
            || Self.markerModelType(inDir: modelDir) != nil
        guard hasConfig else { return false }

        // Qwen4's tiktoken tokenizer also needs the rules and special tokens in tokenizer_config.json.
        let hasFile = { (name: String) in
            fm.fileExists(atPath: (modelDir as NSString).appendingPathComponent(name))
        }
        let hasTokenizer = hasFile("tokenizer.json") || hasFile("tokenizer.model")
            || hasFile("tekken.json")
            || (hasFile("tiktoken.model") && hasFile("tokenizer_config.json"))
        guard hasTokenizer else { return false }

        guard let entries = try? fm.contentsOfDirectory(atPath: modelDir) else { return false }
        let safetensors = entries.filter { $0.hasSuffix(".safetensors") }

        // Must have at least one safetensors file
        guard !safetensors.isEmpty else { return false }

        let indexPath = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
            .map { (modelDir as NSString).appendingPathComponent($0) }
            .first { fm.fileExists(atPath: $0) }
        if let indexPath {
            if let data = fm.contents(atPath: indexPath),
               let index = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let weightMap = index["weight_map"] as? [String: String] {
                let requiredShards = Set(weightMap.values)
                for shard in requiredShards {
                    let shardPath = (modelDir as NSString).appendingPathComponent(shard)
                    guard fm.fileExists(atPath: shardPath) else { return false }
                    // Check it's not a zero-byte stub
                    let size = (try? fm.attributesOfItem(atPath: shardPath)[.size] as? UInt64) ?? 0
                    guard size > 0 else { return false }
                }
            }
        } else {
            // Single-file model — check the safetensors file is non-trivial
            guard let first = safetensors.first else { return false }
            let fullPath = (modelDir as NSString).appendingPathComponent(first)
            let size = (try? fm.attributesOfItem(atPath: fullPath)[.size] as? UInt64) ?? 0
            guard size > 1_000_000 else { return false }
        }

        return true
    }

    func modelPath(for repoId: String) -> String {
        existingModelDir(for: repoId) ?? newLayoutDir(for: repoId)
    }

    /// `destRepoId` splits WHERE the files land from WHICH repo they come from.
    /// Only a multi-variant MLX quant uses it: the bytes come from
    /// `LiquidAI/LFM2.5-2.6B-MLX` but the model must sit in its own 2-level dir
    /// (`LiquidAI/LFM2.5-2.6B-MLX-4bit`) for the server to discover it. Progress
    /// stays keyed on `repoId` — the row the user clicked is the repo's.
    func download(repoId: String, selection: FileSelection = .chatDefault,
                  alertOnFailure: Bool = true, destRepoId: String? = nil,
                  destDirOverride: String? = nil) async {
        // `destDirOverride`: an absolute dir that already holds the model —
        // used when a fetch ADDS to an existing pack (the Turbo adapter),
        // which may live in a non-destination owned root. Writing it to the
        // destination instead creates a fragment dir that reads as a (broken)
        // model to every resolver (live 2026-08-08).
        let destDir = destDirOverride ?? newLayoutDir(for: destRepoId ?? repoId)

        downloads[repoId] = DownloadState(status: .downloading, statusText: "Fetching file list...", destDir: destDir)

        do {
            // `?recursive=true` so the listing includes nested sidecars — most
            // importantly the `mtp/` multi-token-prediction head. Without it HF
            // returns `mtp` as a bare directory entry and the file filter skips
            // it, silently dropping the sidecar (and the model's spec-decode
            // speedup). `selectNeededFiles` keeps top-level files + mtp/ only.
            let listURL = Self.hubURL("/api/models/\(repoId)/tree/main?recursive=true")!
            let (listData, _) = try await DownloadSession.shared.data(for: Self.hfApiRequest(listURL))
            guard let files = try JSONSerialization.jsonObject(with: listData) as? [[String: Any]] else {
                throw URLError(.cannotParseResponse)
            }

            // The shard index lists the checkpoint's own parts; `weightDefect`
            // flags the folder "Missing shards" for any it names that is absent.
            // Unreadable = the old allowlist alone.
            var indexed: Set<String> = []
            let indexFile: String? = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
                .first { name in files.contains { ($0["path"] as? String) == name } }
            if let indexFile,
               let indexURL = Self.hubURL("/\(repoId)/resolve/main/\(indexFile)"),
               let (indexData, _) = try? await DownloadSession.shared.data(for: Self.hfApiRequest(indexURL)) {
                indexed = Self.indexedShardNames(fromIndexData: indexData) ?? []
            }
            let neededFiles = Self.selectNeededFiles(from: files, selection: selection, indexedShards: indexed)

            // A download that matches NOTHING must say so. `LiquidAI/LFM2.5-2.6B-MLX`
            // keeps every model in a quant subfolder and has no loadable file at
            // its root, so the whole-repo path used to create an empty
            // `models/LiquidAI/LFM2.5-2.6B-MLX/` and report "Complete" — a
            // finished download with nothing in it. The directory is created
            // AFTER this, so a refusal leaves no folder behind either.
            guard !neededFiles.isEmpty else {
                throw NSError(domain: "MLXServe.Download", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "No downloadable files in \(repoId). This repo may keep its models in subfolders — pick a quantization from the model's menu.",
                ])
            }
            try FileManager.default.createDirectory(atPath: destDir, withIntermediateDirectories: true)
            // Written first, so an interrupted folder still names what it is a download of.
            if destDirOverride == nil { PackSource(repo: repoId, subfolder: selection.subfolder).write(dir: destDir) }

            let totalSize = neededFiles.reduce(Int64(0)) { $0 + $1.1 }
            let remainingSize = Self.remainingBytesToDownload(
                files: neededFiles.map { (selection.localPath(forRemote: $0.0), $0.1) },
                in: destDir
            )
            var downloadedSize: Int64 = 0

            // Pre-check disk space against only what is left to write
            if let available = availableDiskSpace(destDir),
               remainingSize > 0, available < remainingSize {
                throw NSError(domain: NSCocoaErrorDomain, code: NSFileWriteOutOfSpaceError, userInfo: [
                    NSLocalizedDescriptionKey: "Not enough disk space. Need \(formatBytes(remainingSize)) but only \(formatBytes(available)) available."
                ])
            }

            for (idx, (filePath, fileSize)) in neededFiles.enumerated() {
                let destPath = (destDir as NSString).appendingPathComponent(selection.localPath(forRemote: filePath))
                let partialPath = destPath + ".partial"

                // Create subdirectories if needed
                let parentDir = (destPath as NSString).deletingLastPathComponent
                try? FileManager.default.createDirectory(atPath: parentDir, withIntermediateDirectories: true)

                // Skip if already exists with right size
                if let attrs = try? FileManager.default.attributesOfItem(atPath: destPath),
                   let existingSize = attrs[.size] as? Int64,
                   existingSize == fileSize && fileSize > 0 {
                    // A quit between the rename and the sidecar's removal leaves
                    // a marker that reads as unfinished forever; drop it only
                    // then — a live `.partial` may belong to another transfer.
                    if !FileManager.default.fileExists(atPath: partialPath) {
                        ChunkedResumeState.remove(forPartial: partialPath)
                    }
                    downloadedSize += fileSize
                    let progress = totalSize > 0 ? Double(downloadedSize) / Double(totalSize) : 0
                    updateDownload(repoId) {
                        $0.progress = progress
                        $0.statusText = "Skipped \(filePath) (exists)"
                        $0.fileIndex = idx + 1
                        $0.fileCount = neededFiles.count
                    }
                    continue
                }

                let sizeStr = formatBytes(fileSize)
                updateDownload(repoId) {
                    $0.currentFile = (filePath as NSString).lastPathComponent
                    $0.fileIndex = idx + 1
                    $0.fileCount = neededFiles.count
                    $0.bytesPerSecond = 0
                    $0.statusText = "\(filePath) (\(sizeStr))"
                }

                let fileURL = Self.hubURL("/\(repoId)/resolve/main/\(filePath)")!
                let maxRetries = 20

                for attempt in 0..<maxRetries {
                    try Task.checkCancellation()

                    // Bytes already banked for this file — the chunk sidecar's
                    // total after an interrupted multi-connection run, else the
                    // plain `.partial` size.
                    let existingBytes = ChunkedFileDownloader.resumableBytes(partialPath: partialPath, fileSize: fileSize)
                    if existingBytes > 0 {
                        downloads[repoId]?.statusText = "Resuming \(filePath) from \(formatBytes(existingBytes))..."
                        // Bank the resumed bytes now: the first transfer
                        // callback would count them anyway, and until it lands
                        // the bar should already reflect what is on disk.
                        downloads[repoId]?.progress = totalSize > 0
                            ? Double(downloadedSize + existingBytes) / Double(totalSize) : 0
                    }

                    do {
                        try await transferFile(
                            url: fileURL,
                            partialPath: partialPath,
                            repoId: repoId,
                            fileSize: fileSize,
                            baseDownloaded: downloadedSize,
                            totalSize: totalSize
                        )

                        try commitPartial(partialPath, to: destPath)
                        break
                    } catch {
                        // User-cancelled? Stop immediately. URLSession surfaces
                        // cancellation as NSURLErrorCancelled, not CancellationError,
                        // so route both here instead of into the retry path. Partial
                        // file stays on disk for a future resume.
                        if Self.isCancellation(error) { throw CancellationError() }
                        // Partial file stays on disk — next attempt resumes from it
                        if attempt < maxRetries - 1 {
                            let isStall = error is DownloadStallError
                            let delay = isStall ? retryBaseDelay : Double(attempt + 1) * retryBaseDelay
                            let reason = isStall ? "Download stalled" : "Connection lost"
                            downloads[repoId]?.statusText = "\(reason), retrying in \(Int(delay))s... (\(attempt + 2)/\(maxRetries))"
                            try await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
                        } else {
                            throw error
                        }
                    }
                }

                downloadedSize += fileSize
                downloads[repoId]?.progress = totalSize > 0 ? Double(downloadedSize) / Double(totalSize) : 0
            }

            downloads[repoId] = DownloadState(progress: 1.0, status: .completed, statusText: "Complete",
                                               fileIndex: neededFiles.count, fileCount: neededFiles.count)
            bundleFetches[repoId] = nil
        } catch {
            // User-cancelled? Skip the .failed row + alert — `start()`'s
            // wrapper will drop the entry and remove partials.
            if Task.isCancelled { return }
            let message = error.localizedDescription
            downloads[repoId] = DownloadState(status: .failed, error: message)
            if alertOnFailure, !(error is CancellationError) {
                presentFailureAlert(repoId: repoId, message: message)
            }
        }
    }

    /// List the servable `.gguf` paths a HuggingFace repo publishes, RECURSIVELY
    /// (`?recursive=true`), as repo-relative paths sorted by name. Includes
    /// nested split shards (`<quant>/<quant>-00001-of-00002.gguf`) so
    /// `GgufQuant.groupQuants` can fold them into per-quant menu entries; the
    /// download path reassembles a sharded quant from its ordered shard list.
    /// Sidecars (mmproj/tokenizer) are dropped. Empty on error.
    func listGgufFiles(repoId: String) async -> [String] {
        guard let url = Self.hubURL("/api/models/\(repoId)/tree/main?recursive=true") else { return [] }
        guard let (data, response) = try? await DownloadSession.shared.data(for: Self.hfApiRequest(url)),
              let http = response as? HTTPURLResponse, http.statusCode == 200,
              let files = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return [] }
        return files
            .compactMap { $0["path"] as? String }
            .filter { Self.isSupportedGguf($0) }
            .sorted()
    }

    /// Kick off `download(repoId:)` as a tracked, cancellable task. `onFinish`
    /// runs after the inner work returns (whether completion, failure, or
    /// cancellation) so the caller can refresh model lists exactly once.
    func start(repoId: String, onFinish: @escaping @MainActor () -> Void) {
        lastRequest[repoId] = .repo
        activeTasks[repoId]?.cancel()
        let task = Task { @MainActor [weak self] in
            await self?.download(repoId: repoId)
            self?.finalizeIfCancelled(repoId: repoId)
            await self?.autoFillSocket(for: repoId)
            await self?.fetchCompanions(for: repoId)
            self?.activeTasks.removeValue(forKey: repoId)
            onFinish()
        }
        activeTasks[repoId] = task
    }

    /// What a repo's last transfer was started for, so Resume or Retry on its row asks for the same files: a
    /// GGUF repo's quant, an MLX shelf's variant, a bundle's component selection. The whole-repo request finds
    /// nothing in a shelf.
    enum TransferRequest { case repo, gguf(GgufQuant), mlxVariant(MlxVariant), bundle(MediaBundle), update(UpdateCheck), resume(LocalModel) }
    private var lastRequest: [String: TransferRequest] = [:]

    /// Keys (repo or bundle id) whose task is being stopped by `pause`: its cancel cleanup keeps the files.
    private var pausing: Set<String> = []

    /// Stop a transfer and keep what has arrived; `retry` (or a My Models row's Resume) picks it up.
    func pause(_ key: String) {
        guard activeTasks[key] != nil else { return }
        pausing.insert(key)
        activeTasks[key]?.cancel()
    }

    func pauseBundle(_ bundle: MediaBundle) { pause(bundle.id) }

    /// A cancelled transfer that was paused: its row says so and nothing is removed.
    private func endPaused(_ key: String, repos: [String]) -> Bool {
        guard pausing.remove(key) != nil else { return false }
        for repo in repos where downloads[repo]?.status == .downloading {
            updateDownload(repo) {
                $0.status = .paused
                $0.bytesPerSecond = 0
                $0.statusText = "Paused"
            }
        }
        return true
    }

    /// Start `repoId` again the way it was last started (`lastRequest`); a repo never started here takes the
    /// whole-repo request.
    func retry(repoId: String, onFinish: @escaping @MainActor () -> Void) {
        switch lastRequest[repoId] {
        case .gguf(let quant): startGguf(repoId: repoId, quant: quant, onFinish: onFinish)
        case .mlxVariant(let variant): startMlxVariant(repoId: repoId, variant: variant, onFinish: onFinish)
        case .bundle(let bundle): startBundle(bundle, onFinish: onFinish)
        case .update(let check): startUpdate(check, onFinish: onFinish)
        case .resume(let model): resume(model, onFinish: onFinish)
        case .repo, nil: start(repoId: repoId, onFinish: onFinish)
        }
    }

    // MARK: - Speculation gems (the Model Settings socket)

    /// Separate-repo gems live here, outside every model root: a drafter's
    /// config reads as a chat model to discovery.
    nonisolated static var draftersRoot: String {
        NSString(string: "~/.mlx-serve/drafters").expandingTildeInPath
    }

    nonisolated static func gemDir(repo: String, root: String = DownloadManager.draftersRoot) -> String {
        (root as NSString).appendingPathComponent(repo)
    }

    /// A drafter folder is ready only once its weights landed: config.json arrives
    /// first, a quit mid-download leaves `.partial` files beside it, and a sharded
    /// drafter can stop between shards with no partial — the index that names the
    /// parts lands LAST, so the numbered shard names carry the count until then.
    nonisolated static func gemFolderReady(_ dir: String) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
        return files.contains("config.json")
            && files.contains { $0.hasSuffix(".safetensors") }
            && !files.contains { $0.hasSuffix(".partial") || $0.hasSuffix(".partial.parts") }
            && missingIndexedShards(inDir: dir) != true
            && missingNumberedShards(inDir: dir) != true
    }

    /// Whether a `…-0000N-of-0000M.safetensors` name declares a shard the folder
    /// lacks, or its siblings disagree on the total; nil when the folder holds
    /// no numbered shard.
    nonisolated static func missingNumberedShards(inDir dir: String) -> Bool? {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
        var groups: [String: (count: Int, have: Set<Int>, consistent: Bool)] = [:]
        for f in files {
            guard let shard = numberedShard(f) else { continue }
            var group = groups[shard.prefix] ?? (count: shard.count, have: [], consistent: true)
            if shard.count != group.count { group.consistent = false }
            group.have.insert(shard.index)
            groups[shard.prefix] = group
        }
        guard !groups.isEmpty else { return nil }
        return groups.values.contains { !$0.consistent || $0.have.count < $0.count }
    }

    /// `model-00001-of-00003.safetensors` -> ("model", 1, 3); nil for any other name.
    nonisolated static func numberedShard(_ name: String) -> (prefix: String, index: Int, count: Int)? {
        let suffix = ".safetensors"
        guard name.hasSuffix(suffix) else { return nil }
        let stem = name.dropLast(suffix.count)
        guard let of = stem.range(of: "-of-", options: .backwards),
              let dash = stem[..<of.lowerBound].range(of: "-", options: .backwards),
              let index = Int(stem[dash.upperBound..<of.lowerBound]),
              let count = Int(stem[of.upperBound...]),
              count > 0, (1...count).contains(index) else { return nil }
        return (String(stem[..<dash.lowerBound]), index, count)
    }

    nonisolated static func downloadedGemRepos(draftersRoot: String = DownloadManager.draftersRoot) -> [String] {
        let fm = FileManager.default
        var out: [String] = []
        for org in (try? fm.contentsOfDirectory(atPath: draftersRoot)) ?? [] {
            for name in (try? fm.contentsOfDirectory(atPath: (draftersRoot as NSString).appendingPathComponent(org))) ?? [] {
                let repo = "\(org)/\(name)"
                if gemFolderReady(gemDir(repo: repo, root: draftersRoot)) { out.append(repo) }
            }
        }
        return out
    }

    /// Where `gem`'s files sit for the model at `modelDir`, nil when not downloaded.
    /// A Gemma assistant fetched by an older build lives in a model root.
    func gemPath(_ gem: DrafterGem, modelDir: String) -> String? {
        guard gem.needsDownload else { return nil }
        if let sub = gem.subfolder {
            let dir = (modelDir as NSString).appendingPathComponent(sub)
            return Self.gemFolderReady(dir) ? dir : nil
        }
        let dir = Self.gemDir(repo: gem.repo, root: draftersRootPath)
        if Self.gemFolderReady(dir) { return dir }
        return existingModelDir(for: gem.repo).flatMap { Self.gemFolderReady($0) ? $0 : nil }
    }

    /// An interrupted fetch of `gem` that `startGem` would resume. Cancel deletes the partials.
    func gemUnfinished(_ gem: DrafterGem, modelDir: String) -> Bool {
        guard gem.needsDownload, gemPath(gem, modelDir: modelDir) == nil else { return false }
        let dir = gem.subfolder.map { (modelDir as NSString).appendingPathComponent($0) } ?? Self.gemDir(repo: gem.repo, root: draftersRootPath)
        return ((try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? [])
            .contains { $0.hasSuffix(".partial") || $0.hasSuffix(".partial.parts") }
    }

    /// Progress key of a gem fetch: a pack subfolder rides its model's row.
    nonisolated static func gemKey(_ gem: DrafterGem) -> String { gem.repo }

    func isFetchingGem(_ gem: DrafterGem) -> Bool {
        gemFetches.contains(Self.gemKey(gem))
    }

    /// Fetch a gem's files: a pack's `drafter/` into the model dir (prefix kept),
    /// a separate repo into `draftersRoot`. `onFinish(ok)` runs on the main actor.
    func startGem(_ gem: DrafterGem, modelDir: String, alertOnFailure: Bool = true, onFinish: @escaping @MainActor (Bool) -> Void = { _ in }) {
        let key = Self.gemKey(gem)
        guard activeTasks[key] == nil else { return }
        gemFetches.insert(key)
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            let ok = await self.fetchGem(gem, modelDir: modelDir, alertOnFailure: alertOnFailure)
            if Task.isCancelled { self.removeGemPartials(gem, modelDir: modelDir) }
            self.gemFetches.remove(key)
            self.activeTasks.removeValue(forKey: key)
            onFinish(ok && !Task.isCancelled)
        }
        activeTasks[key] = task
    }

    /// Stop a gem fetch. Never the generic `cancel(_:)`: with no task running it
    /// wipes the repo's download dir, which for a pack gem is the live model.
    func cancelGem(_ gem: DrafterGem) {
        guard gemFetches.contains(Self.gemKey(gem)) else { return }
        activeTasks[Self.gemKey(gem)]?.cancel()
    }

    /// Delete a gem's files (the socket's "remove" with delete).
    func removeGem(_ gem: DrafterGem, modelDir: String) {
        guard let dir = gemPath(gem, modelDir: modelDir) else { return }
        try? FileManager.default.removeItem(atPath: dir)
    }

    private func fetchGem(_ gem: DrafterGem, modelDir: String, alertOnFailure: Bool) async -> Bool {
        let dest = gem.subfolder != nil ? modelDir : Self.gemDir(repo: gem.repo, root: draftersRootPath)
        await download(repoId: gem.repo,
                       selection: gem.subfolder.map { .packFolder($0) } ?? .chatDefault,
                       alertOnFailure: alertOnFailure, destDirOverride: dest)
        return downloads[gem.repo]?.status == .completed
    }

    /// The silent fetch after a model download. A separate repo runs as a gem fetch, so the
    /// Drafter row shows and cancels it and a pick can't start it twice.
    func fetchDefaultGem(_ gem: DrafterGem, modelDir: String) async -> Bool {
        guard gem.subfolder == nil else { return await fetchGem(gem, modelDir: modelDir, alertOnFailure: false) }
        guard activeTasks[Self.gemKey(gem)] == nil else { return false }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { done in
                startGem(gem, modelDir: modelDir, alertOnFailure: false) { done.resume(returning: $0) }
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.cancelGem(gem) }
        }
    }

    private func removeGemPartials(_ gem: DrafterGem, modelDir: String) {
        let dir = gem.subfolder.map { (modelDir as NSString).appendingPathComponent($0) } ?? Self.gemDir(repo: gem.repo, root: draftersRootPath)
        let fm = FileManager.default
        for f in (try? fm.contentsOfDirectory(atPath: dir)) ?? [] where f.hasSuffix(".partial") || f.hasSuffix(".partial.parts") {
            try? fm.removeItem(atPath: (dir as NSString).appendingPathComponent(f))
        }
        downloads.removeValue(forKey: gem.repo)
    }

    /// The model's own bytes for a gem fit check: `fits` bills the gem, so the
    /// pack's `drafter/` must not be counted on both sides.
    nonisolated static func packBytesWithoutDrafter(_ entries: [[String: Any]]) -> Int64 {
        selectNeededFiles(from: entries, selection: .chatWithoutDrafter).reduce(0) { $0 + $1.1 }
    }

    /// A fresh download fills its socket with the default gem when it fits in
    /// RAM and the user has not chosen one. A pack's own `drafter/` stays
    /// "auto" (the server finds it); a separate repo is written as a path.
    /// Failures stay silent: the user asked for the model, not the drafter.
    private func autoFillSocket(for repoId: String) async {
        guard !Task.isCancelled, downloads[repoId]?.status == .completed,
              let modelDir = existingModelDir(for: repoId),
              [nil, "auto"].contains(ModelSettingsFile.load().override(for: modelDir)?.drafter),
              let entries = await fetchListing(repoId: repoId) else { return }
        let files = PackUpdateCheck.sizes(entries)
        packListings[repoId] = files
        let gems = DrafterGems.gems(forRepoId: repoId, packFiles: files, localDrafter: false, mtpAvailable: false)
        let modelGB = Double(Self.packBytesWithoutDrafter(entries)) / 1e9
        guard let gem = DrafterGems.defaultGem(gems),
              DrafterGems.fits(gem, modelGB: modelGB, memory: .current()) else { return }
        if gemPath(gem, modelDir: modelDir) == nil {
            guard await fetchDefaultGem(gem, modelDir: modelDir) else { return }
        }
        guard gem.subfolder == nil, let path = gemPath(gem, modelDir: modelDir) else { return }
        var file = ModelSettingsFile.load()
        var o = file.override(for: modelDir) ?? ModelOverride()
        DrafterSocket.gem(gem).write(into: &o, gemPath: path)
        file.set(o, for: modelDir)
        try? file.save()
    }

    // MARK: - Qwen3-ASR's companions

    /// The model the server times transcripts with (verbose_json, srt, vtt).
    nonisolated static let alignerRepo = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
    /// The model it labels their speakers with (diarized_json).
    nonisolated static let diarizerRepo = "mlx-community/Nemotron-3-Diarization-8bit"

    /// The thinker's model_type in a Qwen3-ASR pack: `qwen3_asr`, or `qwen3_forced_aligner` for its
    /// aligner, whose root says `qwen3_asr` too. Nil for any other model.
    nonisolated static func qwen3AsrThinker(_ dir: String) -> String? {
        guard let data = FileManager.default.contents(atPath: (dir as NSString).appendingPathComponent("config.json")),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              cfg["model_type"] as? String == "qwen3_asr" else { return nil }
        return (cfg["thinker_config"] as? [String: Any])?["model_type"] as? String
    }

    /// A fresh Qwen3-ASR download brings the aligner and the diarizer beside
    /// it, into the same root the server discovers them in. Failures stay
    /// silent: the user asked for the ASR, which serves without them.
    private func fetchCompanions(for repoId: String) async {
        guard !Task.isCancelled, downloads[repoId]?.status == .completed,
              let dir = existingModelDir(for: repoId), Self.qwen3AsrThinker(dir) == "qwen3_asr" else { return }
        for repo in [Self.alignerRepo, Self.diarizerRepo] where existingModelDir(for: repo) == nil {
            await download(repoId: repo, alertOnFailure: false)
        }
    }

    // MARK: - Turbo LoRA (on demand)

    /// Fetch the H3 Turbo adapter into a pack that is already on disk.
    ///
    /// It ships inside the bundle now, so a fresh download brings it; this is
    /// for the installs that predate it, where re-downloading 69 GB to collect
    /// one 744 MB file is not an answer. Same repo the pack came from, so the
    /// destination is the pack's own directory and `download`'s size-matching
    /// skip leaves every other file alone.
    ///
    /// Idempotent while in flight: a second call (toggle, then Generate)
    /// attaches to the running task instead of starting a second transfer.
    /// `onFinish` runs on completion OR failure — the caller decides what a
    /// failure means.
    ///
    /// Failures DO alert here, unlike the companion drafter above: the user
    /// ticked a box asking for this, so silence just moves the discovery to
    /// Generate, minutes later, as the server's 400. That reasoning only holds
    /// once the mirrors actually carry the file — before then every tick
    /// alerted on a 404 nobody could fix.
    func startTurboLora(repoId: String, onFinish: @escaping @MainActor () -> Void = {}) {
        startPackFile(repoId: repoId, fileName: TurboLoraFetch.fileName, onFinish: onFinish)
    }

    /// Fetch ONE file of a pack that is already on disk, beside its weights:
    /// the Turbo adapter above, and the ACE-Step cover tokenizer
    /// (`fsq.safetensors`) for packs downloaded before cover mode — that one
    /// is TEMPORARY migration code (2026-08-22), to go once installs have
    /// re-downloaded. Same contract as `startTurboLora`.
    func startPackFile(repoId: String, fileName: String, onFinish: @escaping @MainActor () -> Void = {}) {
        if let running = activeTasks[repoId] {
            Task { @MainActor in
                _ = await running.value
                onFinish()
            }
            return
        }
        // The adapter belongs BESIDE the pack's weights, wherever those live —
        // a pack in a non-destination root must not grow a fragment dir in the
        // destination (it shadows the real pack and the server dies loading it).
        let packDir = existingModelDir(for: repoId)
        mediaBundleRepos.insert(repoId)
        packFileFetches.insert(repoId)
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.download(repoId: repoId,
                                selection: FileSelection(keepSafetensors: [fileName]),
                                alertOnFailure: true,
                                destDirOverride: packDir)
            self.finalizeCancelledPackFile(repoId: repoId, fileName: fileName, packDir: packDir)
            self.packFileFetches.remove(repoId)
            self.activeTasks.removeValue(forKey: repoId)
            onFinish()
        }
        activeTasks[repoId] = task
    }

    /// Finish an unfinished download from its My Models row, after a relaunch too: the folder's marker (or
    /// its name) says which repo and files it is, and only what is missing or partial is fetched into it.
    func resume(_ m: LocalModel, onFinish: @escaping @MainActor () -> Void) {
        let base = m.quantFile == nil ? m.path : (m.path as NSString).deletingLastPathComponent
        let marker = PackSource.read(dir: base) ?? PackSource.read(dir: (base as NSString).deletingLastPathComponent)
        let repo = marker?.repo ?? ModelCard.repoId(localName: m.name) ?? m.name
        guard activeTasks[repo] == nil, downloads[repo]?.status != .downloading else { return }
        // Show immediate feedback on the row and Downloads tab while Hugging Face answers the tree listing.
        downloads[repo] = DownloadState(status: .downloading, statusText: "Resuming…", destDir: base,
                                        files: m.quantFile.map { [$0] })
        lastRequest[repo] = .resume(m)
        // A task from the start, so Pause and Cancel reach the listing too.
        activeTasks[repo] = Task { @MainActor [weak self] in
            guard let self else { return }
            let drafterOff = ModelSettingsFile.load().override(for: m.path)?.drafter == "off"
            let check = await self.checkForUpdate(m, drafterOff: drafterOff)
            self.activeTasks.removeValue(forKey: repo)
            if Task.isCancelled {
                if !self.endPaused(repo, repos: [repo]) { self.downloads.removeValue(forKey: repo) }
                return onFinish()
            }
            let why: String
            switch check.result {
            case .update: return self.startUpdate(check, onFinish: onFinish)
            case .skipped(let reason): why = "Cannot resume: \(reason)."
            case .failed: why = "Could not reach Hugging Face."
            case .upToDate, .localCopy: why = "Nothing to resume: Hugging Face has no missing files for this folder."
            }
            self.downloads.removeValue(forKey: repo)
            self.presentFailureAlert(repoId: repo, message: why)
            onFinish()
        }
    }

    /// Apply a checked update in place: fetch only the missing and changed
    /// files into the model's own dir. A cancel keeps the model and drops only partials.
    func startUpdate(_ check: UpdateCheck, onFinish: @escaping @MainActor () -> Void) {
        let repo = check.repo, dir = check.dir
        guard activeTasks[repo] == nil else { return }
        lastRequest[repo] = .update(check)
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            switch check.selection {
            case .gguf:
                let files = PackUpdateCheck.wanted(await self.fetchListing(repoId: repo) ?? [], selection: check.selection).map(\.0)
                if !files.isEmpty {
                    await self.downloadGguf(repoId: repo, files: files, destDirOverride: dir)
                } else if !Task.isCancelled {
                    // Nothing to fetch with: the row must not stay "downloading".
                    let why = "Could not reach Hugging Face."
                    self.downloads[repo] = DownloadState(status: .failed, error: why)
                    self.presentFailureAlert(repoId: repo, message: why)
                }
            default:
                for sel in Self.fileSelections(check.selection) {
                    await self.download(repoId: repo, selection: sel, destDirOverride: dir)
                    if Task.isCancelled || self.downloads[repo]?.status != .completed { break }
                }
            }
            if Task.isCancelled, !self.endPaused(repo, repos: [repo]) {
                Self.removePartials(self.downloads.removeValue(forKey: repo)?.files, under: dir)
            }
            self.activeTasks.removeValue(forKey: repo)
            onFinish()
        }
        activeTasks[repo] = task
    }

    /// `startUpdate` for one listed model, clearing its update badge once the files landed.
    func applyUpdate(_ check: UpdateCheck, for model: LocalModel, onFinish: @escaping @MainActor () -> Void) {
        startUpdate(check) { [weak self] in
            onFinish()
            guard let self, self.downloads[check.repo]?.status == .completed else { return }
            self.updateChecks[model.id] = nil
            self.packUpdates[model.name] = nil
        }
    }

    private static func fileSelections(_ selection: UpdateSelection) -> [FileSelection] {
        switch selection {
        case .chat(let drafter): return [drafter ? .chatDefault : .chatWithoutDrafter]
        case .variant(let sub): return [.mlxVariant(sub)]
        case .media(let sel): return [sel]
        case .gguf: return []
        }
    }

    /// Drop a stopped transfer's partials: those of its own `files` when it names them (a GGUF folder holds
    /// other quants' progress too), else every one under `dir`.
    private static func removePartials(_ files: [String]? = nil, under dir: String) {
        let fm = FileManager.default
        let names = files?.flatMap { [$0 + ".partial", $0 + ".partial.parts"] }
            ?? (fm.enumerator(atPath: dir)?.allObjects as? [String] ?? [])
                .filter { $0.hasSuffix(".partial") || $0.hasSuffix(".partial.parts") }
        for name in names {
            try? fm.removeItem(atPath: (dir as NSString).appendingPathComponent(name))
        }
    }

    /// Repo ids whose `activeTasks` entry is a SINGLE-FILE fetch into a pack
    /// already on disk (the Turbo adapter, the ACE-Step cover tokenizer), not a
    /// full pack download — `cancelPackFile` must never cancel the latter.
    private(set) var packFileFetches: Set<String> = []
    /// Keys of in-flight gem fetches (`startGem`).
    private(set) var gemFetches: Set<String> = []
    /// One pack-update sweep at a time: model scans run at 1 Hz during a download.
    var packSweepRunning = false

    /// Whether a single-file fetch is in flight for this pack. Panes render
    /// their own progress from it; a full pack download must NOT read as one.
    func isFetchingPackFile(repoId: String) -> Bool {
        packFileFetches.contains(repoId)
    }

    /// Stop an in-flight single-file pack fetch. With none running this does
    /// NOTHING — the generic `cancel(_:)` no-task fallback wipes the repo's
    /// whole download dir, which here is a live pack.
    func cancelPackFile(repoId: String) {
        guard packFileFetches.contains(repoId) else { return }
        activeTasks[repoId]?.cancel()
    }

    /// Stop an in-flight Turbo-adapter fetch (the toggle's off-flip).
    func cancelTurboLora(repoId: String) {
        cancelPackFile(repoId: repoId)
    }

    /// Cancel cleanup for a single-file pack fetch: drop the ONE file's
    /// partials, never the directory — the destination is the pack itself.
    private func finalizeCancelledPackFile(repoId: String, fileName: String, packDir: String?) {
        guard Task.isCancelled else { return }
        downloads.removeValue(forKey: repoId)
        let dir = packDir ?? newLayoutDir(for: repoId)
        let base = (dir as NSString).appendingPathComponent(fileName)
        try? FileManager.default.removeItem(atPath: base + ".partial")
        try? FileManager.default.removeItem(atPath: base + ".partial.parts")
    }

    // MARK: - Media bundles
    //
    // A media model + its dependencies, downloaded as a unit (LTX → LTX +
    // Gemma-3-12B; FLUX/TTS → just the primary). Each component pulls ONLY the
    // files the engine reads (`FileSelection`). Tracked under the bundle id so
    // the gen pane can show aggregate progress / cancel.

    /// Repo ids whose transfers arrived as components of a media BUNDLE (or a
    /// Turbo-adapter fetch). Surfaces about the CHAT model filter on this —
    /// the model pill's progress hairline must not render a 30 GB video pack
    /// as the chat model arriving (`ChatModelPill.chatDownload`).
    private(set) var mediaBundleRepos: Set<String> = []

    /// Component repos a bundle started fetching and nothing has completed since,
    /// each with whether the bundle created the folder. A bundle cancel touches only these.
    private var bundleFetches: [String: Bool] = [:]

    /// Download a bundle's components sequentially (skipping any already on
    /// disk). `onFinish` runs once after the last component settles. Stops the
    /// bundle if a component fails.
    func startBundle(_ bundle: MediaBundle, onFinish: @escaping @MainActor () -> Void) {
        for comp in bundle.components {
            mediaBundleRepos.insert(comp.repo)
            lastRequest[comp.repo] = .bundle(bundle)
        }
        activeTasks[bundle.id]?.cancel()
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            for comp in bundle.components {
                if Task.isCancelled { break }
                if self.componentReady(comp) { continue }
                if self.bundleFetches[comp.repo] == nil {
                    self.bundleFetches[comp.repo] = !FileManager.default.fileExists(atPath: self.newLayoutDir(for: comp.repo))
                }
                await self.download(repoId: comp.repo, selection: comp.selection)
                if Task.isCancelled { break }
                if self.downloads[comp.repo]?.status == .failed { break }
            }
            if !self.endPaused(bundle.id, repos: bundle.components.map(\.repo)), Task.isCancelled {
                self.discardUnfinished(bundle)
            }
            self.activeTasks.removeValue(forKey: bundle.id)
            onFinish()
        }
        activeTasks[bundle.id] = task
    }

    /// Cancel a bundle download. A live task cleans up once it has stopped writing.
    func cancelBundle(_ bundle: MediaBundle) {
        guard let task = activeTasks[bundle.id] else { return discardUnfinished(bundle) }
        task.cancel()
    }

    /// A component already on disk is an installed model and stays. Of what the bundle was
    /// fetching, a folder it created goes whole; one that held files loses only the partials.
    private func discardUnfinished(_ bundle: MediaBundle) {
        for comp in bundle.components where activeTasks[comp.repo] == nil {
            guard let created = bundleFetches.removeValue(forKey: comp.repo) else { continue }
            downloads.removeValue(forKey: comp.repo)
            let dir = newLayoutDir(for: comp.repo)
            if created {
                Self.removeModelFiles(at: dir, roots: [modelsDir])
            } else {
                Self.removePartials(under: dir)
            }
        }
    }

    /// True when every component of the bundle is present + complete on disk.
    func bundleReady(_ bundle: MediaBundle) -> Bool {
        bundle.components.allSatisfy { componentReady($0) }
    }

    /// Panes ask this from their `body`, which re-runs whenever anything they observe publishes;
    /// every answer is a walk of the model folders. Remembered for a moment, and dropped by any
    /// download event (`downloads` changing) and on delete.
    private var readyCache: [String: (ready: Bool, at: Date)] = [:]
    private static let readyCacheSeconds: TimeInterval = 3

    func componentReady(_ comp: MediaComponent) -> Bool {
        remembered(comp.repo + "|" + comp.readyMarkers.joined(separator: ",")) {
            Self.componentReady(comp, roots: readRoots)
        }
    }

    private func remembered(_ key: String, _ read: () -> Bool) -> Bool {
        if let hit = readyCache[key], Date().timeIntervalSince(hit.at) < Self.readyCacheSeconds { return hit.ready }
        let ready = read()
        readyCache[key] = (ready, Date())
        return ready
    }

    /// Multi-root form: ready in ANY owned root — a pack downloaded before the
    /// destination moved must not read as absent and get offered again.
    nonisolated static func componentReady(_ comp: MediaComponent, roots: [String]) -> Bool {
        roots.contains { componentReady(comp, modelsRoot: $0) }
    }

    /// A component is ready when its model dir resolves, ALL `readyMarkers`
    /// exist (file or dir), AND at least one `.safetensors` is present — so a
    /// config-only partial download isn't mistaken for ready. `nonisolated` +
    /// static so it's unit-testable against a temp dir.
    nonisolated static func componentReady(_ comp: MediaComponent, modelsRoot: String) -> Bool {
        guard let dir = existingModelDir(rootDir: modelsRoot, repoId: comp.repo) else { return false }
        let fm = FileManager.default
        for marker in comp.readyMarkers {
            if fm.fileExists(atPath: (dir as NSString).appendingPathComponent(marker)) { continue }
            // Phonon packs with a speaker table store their voices in the model itself.
            guard marker == "default-voice.safetensors",
                  let config = try? PhononVoiceCatalog.Config.read(URL(fileURLWithPath: dir)),
                  !config.builtIn.isEmpty else { return false }
        }
        // A pack that names its weight index as a marker is ready only
        // with every shard the index declares; its head alone is a .safetensors.
        if comp.readyMarkers.contains("model.safetensors.index.json"), missingIndexedShards(inDir: dir) != false {
            return false
        }
        return hasSafetensorsRecursive(dir)
    }

    nonisolated static func hasSafetensorsRecursive(_ dir: String) -> Bool {
        guard let en = FileManager.default.enumerator(atPath: dir) else { return false }
        while let f = en.nextObject() as? String {
            if (f as NSString).lastPathComponent.hasSuffix(".safetensors") { return true }
        }
        return false
    }

    /// Aggregate UI state for an in-flight (or failed) bundle download: the
    /// component currently transferring + its 1-based position. nil when the
    /// bundle is idle or fully ready.
    func activeBundleComponent(_ bundle: MediaBundle) -> (repo: String, index: Int, count: Int, state: DownloadState)? {
        for (i, comp) in bundle.components.enumerated() {
            if let st = downloads[comp.repo], [.downloading, .paused, .failed].contains(st.status) {
                return (comp.repo, i + 1, bundle.components.count, st)
            }
        }
        return nil
    }

    func isBundleDownloading(_ bundle: MediaBundle) -> Bool {
        activeTasks[bundle.id] != nil
    }

    /// GGUF analogue of `start(repoId:onFinish:)`.
    ///
    /// Cancellation is scoped to the ONE quant being fetched: a repo folder can
    /// already hold quants the user downloaded earlier, and the generic
    /// whole-folder wipe would delete them as collateral for cancelling a
    /// second download.
    func startGguf(repoId: String, quant: GgufQuant, onFinish: @escaping @MainActor () -> Void) {
        lastRequest[repoId] = .gguf(quant)
        activeTasks[repoId]?.cancel()
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.downloadGguf(repoId: repoId, files: quant.allFiles)
            self.finalizeIfCancelledGguf(repoId: repoId, shards: quant.allFiles)
            self.activeTasks.removeValue(forKey: repoId)
            onFinish()
        }
        activeTasks[repoId] = task
    }

    // MARK: - Multi-variant MLX repos

    /// MLX-variant analogue of `startGguf(repoId:quant:)`: fetch ONE quant
    /// subfolder of a shelf repo into its own model dir.
    ///
    /// Progress is tracked under the SOURCE repoId (that's the row the user
    /// clicked, and the menu reads it), while the bytes land in
    /// `<org>/<repo>-<folder>`. Cancellation is scoped to that one variant —
    /// the generic whole-folder wipe would be aimed at the parent repo, which
    /// holds nothing, leaving the interrupted variant behind.
    func startMlxVariant(repoId: String, variant: MlxVariant, onFinish: @escaping @MainActor () -> Void) {
        lastRequest[repoId] = .mlxVariant(variant)
        activeTasks[repoId]?.cancel()
        let dest = MlxVariantScan.localRepoId(repoId: repoId, folder: variant.folder)
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.download(repoId: repoId, selection: .mlxVariant(variant.folder), destRepoId: dest)
            self.finalizeIfCancelledVariant(repoId: repoId, dest: dest)
            self.activeTasks.removeValue(forKey: repoId)
            onFinish()
        }
        activeTasks[repoId] = task
    }

    /// Post-await cleanup for `startMlxVariant` — wipes the VARIANT's dir, not
    /// the repo's, so a cancelled 8-bit never takes a finished 4-bit with it.
    private func finalizeIfCancelledVariant(repoId: String, dest: String) {
        guard Task.isCancelled, !endPaused(repoId, repos: [repoId]) else { return }
        downloads.removeValue(forKey: repoId)
        Self.removeModelFiles(at: newLayoutDir(for: dest), roots: [modelsDir])
    }

    /// Convenience for callers that name a single-file quant directly (the
    /// built-in GGUF catalog entries). Wraps it as a one-file shard group.
    func startGguf(repoId: String, ggufFilename: String, onFinish: @escaping @MainActor () -> Void) {
        startGguf(
            repoId: repoId,
            quant: GgufQuant(filename: ggufFilename, label: Self.quantLabel(forFilename: ggufFilename)),
            onFinish: onFinish
        )
    }

    /// Post-await cleanup for `startGguf`. Removes only the cancelled quant's
    /// shards (`removeGgufQuant` on the primary), taking the repo folder down only
    /// when nothing servable is left — never a sibling quant.
    private func finalizeIfCancelledGguf(repoId: String, shards: [String]) {
        guard Task.isCancelled, !endPaused(repoId, repos: [repoId]) else { return }
        downloads.removeValue(forKey: repoId)
        guard let primary = shards.first else { return }
        // Destination-scoped: a cancel cleans up what THIS transfer wrote
        // (transfers only ever write into `modelsDir`), never a same-named
        // quant sitting in the built-in root.
        let dir = Self.existingModelDir(rootDir: modelsDir, repoId: repoId) ?? newLayoutDir(for: repoId)
        removeGgufQuant(at: (dir as NSString).appendingPathComponent(primary))
    }

    /// Cancel an in-flight download. The state row disappears from the UI and
    /// the entire download directory is removed — completed shards, config, and
    /// `.partial` files alike — so a cancel leaves ZERO footprint (no remnant
    /// that masquerades as a complete model, no undeletable config-only orphan).
    /// No-op if nothing is in flight for `repoId`. The actual wipe for a live
    /// task happens in `finalizeIfCancelled` once the task has stopped writing;
    /// the branch here covers the no-live-task case (already finished, or cancel
    /// fired before start).
    func cancel(_ repoId: String) {
        // A bundle component has no task of its own: its row cancels the bundle.
        if activeTasks[repoId] == nil, bundleFetches[repoId] != nil, case .bundle(let bundle) = lastRequest[repoId] {
            return cancelBundle(bundle)
        }
        activeTasks[repoId]?.cancel()
        if activeTasks[repoId] == nil {
            let state = downloads.removeValue(forKey: repoId)
            switch lastRequest[repoId] {
            // A paused resume or update fills a model's own folder, which is never wiped.
            case .resume: return
            case .update(let check): return Self.removePartials(state?.files, under: check.dir)
            // A repo folder is a shelf: only what this quant or variant was writing goes.
            case .gguf(let quant): return Self.removePartials(quant.allFiles, under: newLayoutDir(for: repoId))
            case .mlxVariant(let variant):
                let dest = MlxVariantScan.localRepoId(repoId: repoId, folder: variant.folder)
                Self.removeModelFiles(at: newLayoutDir(for: dest), roots: [modelsDir])
                return
            default: break
            }
            if Self.downloadedGgufPaths(rootDir: modelsDir, repoId: repoId).isEmpty {
                wipeDownloadDir(repoId)
            }
        }
    }

    /// Post-await cleanup for the start() wrappers. When the task was cancelled
    /// mid-flight, drop the (possibly `.failed`) row and wipe the whole download
    /// dir. Runs after `download()` has fully returned, so the file handle is
    /// closed and it's safe to delete. On normal completion this is a no-op.
    private func finalizeIfCancelled(repoId: String) {
        guard Task.isCancelled, !endPaused(repoId, repos: [repoId]) else { return }
        downloads.removeValue(forKey: repoId)
        wipeDownloadDir(repoId)
    }

    /// Remove the entire download directory for `repoId`. Used only on
    /// user-cancel — distinct from the network-error resume path, which keeps
    /// `.partial` files on disk so the "Resume" button can pick up where it
    /// left off.
    private func wipeDownloadDir(_ repoId: String) {
        Self.removeModelFiles(at: newLayoutDir(for: repoId), roots: [modelsDir])
    }

    /// True if `error` represents a user/task cancellation rather than a
    /// transient failure. URLSession surfaces `session.invalidateAndCancel()`
    /// as `NSURLErrorCancelled` (NOT Swift's `CancellationError`), so the
    /// download retry loop must recognize both — otherwise a cancelled
    /// transfer falls into the generic `catch`, flashes "Connection lost,
    /// retrying…", and only unwinds when the next `Task.sleep` throws.
    nonisolated static func isCancellation(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        let ns = error as NSError
        return ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled
    }

    /// Delete a model's on-disk files given its resolved `path` (a model
    /// directory, or a single `.gguf` file living inside one). Removes the
    /// containing model directory and, when it sits in the 2-level
    /// `<author>/<name>` layout, prunes the now-empty author dir. Never deletes
    /// or climbs past a directory in `roots` (the scan roots), so emptying the
    /// last model under `~/.mlx-serve/models` can't wipe the root itself.
    /// Returns true if the model dir was removed. `nonisolated`/static so it's
    /// unit-testable without the real models root.
    @discardableResult
    nonisolated static func removeModelFiles(at path: String, roots: [String]) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return false }
        let modelDir = isDir.boolValue ? path : (path as NSString).deletingLastPathComponent
        let normRoots = Set(roots.map { URL(fileURLWithPath: $0).standardizedFileURL.path })
        // Never remove a root directory itself.
        if normRoots.contains(URL(fileURLWithPath: modelDir).standardizedFileURL.path) { return false }
        try? fm.removeItem(atPath: modelDir)
        // Prune the parent (author) dir if it's now empty — unless it's a root.
        let authorDir = (modelDir as NSString).deletingLastPathComponent
        let authorNorm = URL(fileURLWithPath: authorDir).standardizedFileURL.path
        if !normRoots.contains(authorNorm),
           let kids = try? fm.contentsOfDirectory(atPath: authorDir),
           kids.filter({ !$0.hasPrefix(".") }).isEmpty {
            try? fm.removeItem(atPath: authorDir)
        }
        return !fm.fileExists(atPath: modelDir)
    }

    /// Delete ONE quant of a GGUF repo, leaving its siblings alone. A repo
    /// folder holds many independently-loadable quants, so removing the folder
    /// (what `removeModelFiles` does) would destroy quants the user never asked
    /// to delete. When the last servable quant goes the folder goes with it —
    /// an orphaned mmproj sidecar or README is dead weight — and an emptied
    /// author dir is pruned, never climbing past a scan root.
    ///
    /// `path` is the quant's PRIMARY file: a single-file quant's `.gguf`, or a
    /// sharded quant's `-00001-of-…` shard. For a sharded quant every file of that
    /// split set goes, partials included, and its folder only if that left nothing.
    /// Returns true when `path` is gone.
    ///
    /// A quant that never COMMITTED exists only as `<path>.partial` (plus its
    /// chunk sidecar) — which is precisely the state a Cancel leaves behind — so
    /// the partial counts as the quant here. Keying existence on the committed
    /// name alone deleted nothing on cancel: tens of GB of an 86 GB transfer
    /// stayed on disk with no UI that could reach them (the Delete submenu lists
    /// COMPLETE quants only), and the row came back offering "Resume".
    @discardableResult
    nonisolated static func removeGgufQuant(at path: String, roots: [String]) -> Bool {
        let fm = FileManager.default

        // A folder goes with its last quant, unless it is still a model
        // or holds another quant's unfinished download.
        func isSpent(_ dir: String) -> Bool {
            ggufQuantPaths(inDir: dir).isEmpty
                && !fm.fileExists(atPath: (dir as NSString).appendingPathComponent("config.json"))
                && fm.enumerator(atPath: dir)?.contains(where: { ($0 as? String)?.hasSuffix(".partial") == true }) != true
        }
        func pruneRepo(_ dir: String) {
            if isSpent(dir) { removeModelFiles(at: dir, roots: roots) }
        }

        // Sharded quant: its shards can share a folder with other quants, or lie
        // in the repo folder itself, so only the files of this split set go.
        if GgufQuant.shardCount(forName: path) != nil {
            let shardDir = (path as NSString).deletingLastPathComponent
            let set = GgufQuant.shardGroupKey((path as NSString).lastPathComponent)
            for name in (try? fm.contentsOfDirectory(atPath: shardDir)) ?? [] {
                var file = name
                for suffix in [".parts", ".partial"] where file.hasSuffix(suffix) { file.removeLast(suffix.count) }
                guard GgufQuant.shardCount(forName: file) != nil, GgufQuant.shardGroupKey(file) == set else { continue }
                try? fm.removeItem(atPath: (shardDir as NSString).appendingPathComponent(name))
            }
            guard isSpent(shardDir) else { return !fm.fileExists(atPath: path) }
            // The repo above a per-quant folder goes too. A parent holding other folders
            // is an author's, and nothing above a scan root is ours.
            let parent = (shardDir as NSString).deletingLastPathComponent
            let isRoot = roots.contains { ($0 as NSString).standardizingPath == (shardDir as NSString).standardizingPath }
            let hasSiblingFolder = (try? fm.contentsOfDirectory(atPath: parent))?.contains { name in
                var isDir: ObjCBool = false
                return name != (shardDir as NSString).lastPathComponent && !name.hasPrefix(".")
                    && fm.fileExists(atPath: (parent as NSString).appendingPathComponent(name), isDirectory: &isDir)
                    && isDir.boolValue
            } ?? true
            if !isRoot, !hasSiblingFolder { pruneRepo(parent) }
            pruneRepo(shardDir)
            return !fm.fileExists(atPath: path)
        }

        let partial = path + ".partial"
        guard fm.fileExists(atPath: path) || fm.fileExists(atPath: partial) else { return false }
        try? fm.removeItem(atPath: path)
        try? fm.removeItem(atPath: partial)
        // The chunk sidecar travels with the `.partial` — leaving it behind
        // would have the next download resume against a plan for bytes that
        // are no longer there.
        ChunkedResumeState.remove(forPartial: partial)

        pruneRepo((path as NSString).deletingLastPathComponent)
        return !fm.fileExists(atPath: path)
    }

    /// Instance form, scoped to every root we scan (a GGUF quant can live under
    /// LM Studio's tree or a custom folder, not just `~/.mlx-serve/models`).
    @discardableResult
    func removeGgufQuant(at path: String) -> Bool {
        readyCache.removeAll()
        var roots = [modelsDir]
        if let lms = lmStudioRoot { roots.append(lms) }
        if let custom = resolvedCustomRoot() { roots.append(custom) }
        return Self.removeGgufQuant(at: path, roots: roots)
    }

    /// Download a GGUF quant's files from a HuggingFace repo. `files` is one
    /// repo-relative path for a single-file quant, or a sharded quant's ordered
    /// shard list (large GGUFs HF splits over ~50 GB). Mirrors `download(repoId:)`'s
    /// resume/retry/disk-space shape, looped over each file; progress is
    /// `fileIndex/fileCount` and byte progress spans them all. A nested subfolder
    /// (`<quant>/<quant>-00001-of-…`) is created as needed, mirroring HF's layout.
    func downloadGguf(repoId: String, files shards: [String], destDirOverride: String? = nil) async {
        let destDir = destDirOverride ?? newLayoutDir(for: repoId)
        let primaryName = ((shards.first ?? "") as NSString).lastPathComponent
        downloads[repoId] = DownloadState(status: .downloading, statusText: "Fetching \(primaryName)...",
                                          destDir: destDir, files: shards)

        do {
            try FileManager.default.createDirectory(atPath: destDir, withIntermediateDirectories: true)
            if destDirOverride == nil { PackSource(repo: repoId).write(dir: destDir) }

            // HEAD every shard up front so progress + the disk-space precheck see
            // the WHOLE quant, not just the first shard.
            var sizes: [Int64] = []
            for rel in shards {
                try Task.checkCancellation()
                let fileURL = ggufShardURL(repoId: repoId, path: rel)
                var headReq = Self.hfApiRequest(fileURL)
                headReq.httpMethod = "HEAD"
                let (_, headResp) = try await DownloadSession.shared.data(for: headReq)
                let sz: Int64 = {
                    guard let http = headResp as? HTTPURLResponse else { return 0 }
                    if let cl = http.value(forHTTPHeaderField: "Content-Length"), let n = Int64(cl) { return n }
                    return http.expectedContentLength
                }()
                sizes.append(sz)
            }
            let totalSize = max(sizes.reduce(Int64(0), +), 1)
            let remainingSize = Self.remainingBytesToDownload(
                files: zip(shards, sizes).map { ($0, $1) },
                in: destDir
            )

            if let available = availableDiskSpace(destDir),
               remainingSize > 0, available < remainingSize {
                throw NSError(domain: NSCocoaErrorDomain, code: NSFileWriteOutOfSpaceError, userInfo: [
                    NSLocalizedDescriptionKey: "Not enough disk space. Need \(formatBytes(remainingSize)) but only \(formatBytes(available)) available."
                ])
            }

            var baseDownloaded: Int64 = 0
            let fm = FileManager.default

            for (idx, rel) in shards.enumerated() {
                try Task.checkCancellation()
                let fileSize = sizes[idx]
                let shardName = (rel as NSString).lastPathComponent
                let fileURL = ggufShardURL(repoId: repoId, path: rel)
                let destPath = (destDir as NSString).appendingPathComponent(rel)
                let partialPath = destPath + ".partial"
                // Nested shard subfolder (`<quant>/`) — created on demand.
                try? fm.createDirectory(atPath: (destPath as NSString).deletingLastPathComponent, withIntermediateDirectories: true)

                downloads[repoId]?.currentFile = shardName
                downloads[repoId]?.fileIndex = idx + 1
                downloads[repoId]?.fileCount = shards.count

                // Skip a shard already present at its expected size (resume across
                // an interrupted multi-shard download).
                if fileSize > 0,
                   let attrs = try? fm.attributesOfItem(atPath: destPath),
                   let existingSize = attrs[.size] as? Int64,
                   existingSize == fileSize {
                    baseDownloaded += fileSize
                    downloads[repoId]?.progress = Double(baseDownloaded) / Double(totalSize)
                    continue
                }

                let maxRetries = 20
                for attempt in 0..<maxRetries {
                    try Task.checkCancellation()

                    let existingBytes = ChunkedFileDownloader.resumableBytes(partialPath: partialPath, fileSize: fileSize)
                    if existingBytes > 0 {
                        downloads[repoId]?.statusText = "Resuming \(shardName) from \(formatBytes(existingBytes))..."
                        downloads[repoId]?.progress = totalSize > 0
                            ? Double(baseDownloaded + existingBytes) / Double(totalSize) : 0
                    }

                    do {
                        try await transferFile(
                            url: fileURL,
                            partialPath: partialPath,
                            repoId: repoId,
                            fileSize: fileSize,
                            baseDownloaded: baseDownloaded,
                            totalSize: totalSize
                        )
                        try commitPartial(partialPath, to: destPath)
                        break
                    } catch {
                        if Self.isCancellation(error) { throw CancellationError() }
                        if attempt < maxRetries - 1 {
                            let isStall = error is DownloadStallError
                            let delay = isStall ? retryBaseDelay : Double(attempt + 1) * retryBaseDelay
                            let reason = isStall ? "Download stalled" : "Connection lost"
                            downloads[repoId]?.statusText = "\(reason), retrying in \(Int(delay))s... (\(attempt + 2)/\(maxRetries))"
                            try await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
                        } else {
                            throw error
                        }
                    }
                }

                baseDownloaded += fileSize
                downloads[repoId]?.progress = Double(baseDownloaded) / Double(totalSize)
            }

            downloads[repoId] = DownloadState(progress: 1.0, status: .completed, statusText: "Complete", fileIndex: shards.count, fileCount: shards.count)
        } catch {
            if Task.isCancelled { return }
            let message = error.localizedDescription
            downloads[repoId] = DownloadState(status: .failed, error: message)
            if !(error is CancellationError) {
                presentFailureAlert(repoId: repoId, message: message)
            }
        }
    }

    /// The HF `resolve` URL for a repo-relative shard path. Percent-encodes each
    /// path segment (leaving the `/` separators) so an unusual filename can't
    /// produce a nil `URL`.
    private func ggufShardURL(repoId: String, path: String) -> URL {
        let encoded = path
            .split(separator: "/", omittingEmptySubsequences: false)
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        return Self.hubURL("/\(repoId)/resolve/main/\(encoded)")!
    }

    func presentFailureAlert(repoId: String, message: String) {
        let modelName = repoId.components(separatedBy: "/").last ?? repoId
        let alert = NSAlert()
        alert.messageText = L10n.format("Download Failed: %@", modelName)
        alert.informativeText = message
        alert.alertStyle = .warning
        alert.addButton(withTitle: L10n.text("OK"))
        // LSUIElement app — bring focus to make sure the alert is visible.
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    /// Fetch one file into its `.partial`, splitting it across
    /// `DownloadChunking.configuredConnections()` ranged connections when it's
    /// big enough to be worth it (`ChunkedFileDownloader` decides, and falls
    /// back to a single stream on its own when the origin won't range). Bytes
    /// land at their own offsets as they arrive, and per-chunk progress is
    /// banked beside the partial, so an interrupted transfer resumes exactly the
    /// hole it left.
    private func transferFile(
        url: URL,
        partialPath: String,
        repoId: String,
        fileSize: Int64,
        baseDownloaded: Int64,
        totalSize: Int64
    ) async throws {
        let downloader = ChunkedFileDownloader(
            url: url,
            partialPath: partialPath,
            fileSize: fileSize,
            session: DownloadSession.shared,
            headers: Self.hfHeaders(for: url),
            connections: DownloadChunking.configuredConnections()
        )
        downloader.onProgress = { [weak self] fileBytesTotal, speed in
            // `fileBytesTotal` includes bytes resumed from a previous run, so
            // this is the whole transfer's position, not this session's.
            let overallDownloaded = baseDownloaded + fileBytesTotal
            let progress = totalSize > 0 ? Double(overallDownloaded) / Double(totalSize) : 0
            Task { @MainActor [weak self] in
                self?.updateDownload(repoId) {
                    $0.bytesPerSecond = speed
                    $0.progress = progress
                }
            }
        }
        try await downloader.run()
    }

    /// Move a finished `.partial` onto its final name and drop the chunk
    /// sidecar — the two are written together and must be retired together, or
    /// the next download of the same file resumes against a plan for bytes that
    /// have already moved.
    private func commitPartial(_ partialPath: String, to destPath: String) throws {
        let fm = FileManager.default
        try? fm.removeItem(atPath: destPath)
        try fm.moveItem(atPath: partialPath, toPath: destPath)
        ChunkedResumeState.remove(forPartial: partialPath)
    }

    /// Check whether a model has .partial files from an interrupted download.
    func hasPartialDownload(_ repoId: String) -> Bool {
        // Look in the new layout first (where in-progress downloads live), then
        // legacy as a fallback. Destination-scoped: partials only ever live
        // where transfers write.
        let candidates = [newLayoutDir(for: repoId),
                          Self.existingModelDir(rootDir: modelsDir, repoId: repoId)].compactMap { $0 }
        for dir in candidates {
            if let entries = try? FileManager.default.contentsOfDirectory(atPath: dir),
               entries.contains(where: { $0.hasSuffix(".partial") }) {
                return true
            }
        }
        return false
    }

    /// Every model a directory holds.
    ///
    /// A safetensors checkpoint is exactly one model (the directory). A GGUF
    /// repo is one model PER QUANT: the folder ships `…-Q4_K_M.gguf`,
    /// `…-Q8_0.gguf`, … and each is independently loadable, so each gets its own
    /// `LocalModel` whose `path` is the FILE. Previously this returned only the
    /// alphabetically-smallest quant and silently dropped the rest, which is why
    /// the tray picker could never offer a second quant of a repo you'd
    /// downloaded two of.
    ///
    /// `nonisolated` + static so it's testable against a temp dir.
    private struct DirScanKey: Hashable {
        let resolved: String
        let displayName: String
        let idKey: String
        let source: LocalModelSource
    }

    /// The folder and each immediate child. A file growing in place, or one landing in a subfolder, moves
    /// neither the folder's mtime nor its entry count.
    private struct FileStamp: Equatable {
        let name: String
        let modified: Date?
        let size: UInt64?

        init(dir: String, name: String) {
            let attrs = try? FileManager.default.attributesOfItem(atPath: (dir as NSString).appendingPathComponent(name))
            self.name = name
            modified = attrs?[.modificationDate] as? Date
            size = attrs?[.size] as? UInt64
        }
    }

    private final class DirScanCache: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [DirScanKey: (stamp: [FileStamp], models: [LocalModel])] = [:]

        func get(_ key: DirScanKey, stamp: [FileStamp]) -> [LocalModel]? {
            lock.lock()
            defer { lock.unlock() }
            guard let hit = entries[key], hit.stamp == stamp else { return nil }
            return hit.models
        }

        func set(_ key: DirScanKey, stamp: [FileStamp], models: [LocalModel]) {
            lock.lock()
            defer { lock.unlock() }
            if entries.count > 1024 { entries.removeAll(keepingCapacity: true) }
            entries[key] = (stamp, models)
        }
    }

    private nonisolated static let dirScanCache = DirScanCache()

    nonisolated static func makeLocalModels(atDir dirPath: String, displayName: String, idKey: String, source: LocalModelSource) -> [LocalModel] {
        let resolved = (dirPath as NSString).resolvingSymlinksInPath
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: resolved)) ?? []
        let hasPartial = entries.contains { $0.hasSuffix(".partial") || $0.hasSuffix(".incomplete") }
        let cacheKey = DirScanKey(resolved: resolved, displayName: displayName, idKey: idKey, source: source)
        let stamp = hasPartial ? nil : ([""] + entries.sorted()).map { FileStamp(dir: resolved, name: $0) }
        if let stamp, let cached = dirScanCache.get(cacheKey, stamp: stamp) {
            return cached
        }
        let result = scanLocalModelsUncached(resolved: resolved, entries: entries,
                                             displayName: displayName, idKey: idKey, source: source)
        if let stamp { dirScanCache.set(cacheKey, stamp: stamp, models: result) }
        return result
    }

    private nonisolated static func scanLocalModelsUncached(
        resolved: String, entries: [String],
        displayName: String, idKey: String, source: LocalModelSource
    ) -> [LocalModel] {

        // GGUF: one entry per servable quant (SHARD GROUP), sorted so the order
        // is stable across filesystems. `ggufQuantPaths` walks subfolders (so a
        // sharded quant's nested shards are found) and drops mmproj/tokenizer
        // sidecars; `groupQuants` folds a split quant's shards into one entry
        // whose `path` is the primary `-00001` shard — the path the server loads
        // (libllama auto-loads the rest). The old flat scan grabbed CLIP
        // sidecars on VL repos (server 404'd 'unsupported architecture: clip')
        // and couldn't see sharded quants at all.
        // Depth-limited (top-level quants + immediate pure-shard subfolders) so
        // an author-dir call finds nothing and the discovery walk recurses into
        // it instead of merging sibling repos. Only COMPLETE quants (every shard
        // present) become models — an interrupted split stays a resumable partial.
        let quantPaths = ggufQuantPathsForModelDir(resolved)
        let unfinished = unfinishedGgufQuants(inDir: resolved, committed: quantPaths)
        if !quantPaths.isEmpty || !unfinished.isEmpty {
            let complete = GgufQuant.groupQuants(quantPaths).filter { q in
                q.isComplete && !unfinished.contains { $0.filename == q.filename }
            }
            return (complete + unfinished).compactMap { quant -> LocalModel? in
                let primaryBase = (quant.filename as NSString).lastPathComponent
                guard let modelType = ggufModelType(forBasename: primaryBase) else { return nil }
                let primaryPath = (resolved as NSString).appendingPathComponent(quant.filename)
                // Size = the whole quant (sum across every shard on disk, an
                // unfinished one's `.partial` included). resolvedFileSize follows
                // symlinks so an HF-cached quant reports its blob size, not the
                // ~76 B link size.
                let size = quant.allFiles.reduce(UInt64(0)) { acc, rel in
                    let p = (resolved as NSString).appendingPathComponent(rel)
                    return acc + max(resolvedFileSize(p), resolvedFileSize(p + ".partial"))
                }
                let isUnfinished = unfinished.contains { $0.filename == quant.filename }
                return LocalModel(
                    // The primary shard, not the folder — two quants of one repo
                    // must not collide on id or SwiftUI collapses them into one row.
                    id: "\(source.rawValue):\(idKey)#\(quant.filename)",
                    name: displayName,
                    path: primaryPath,
                    sizeFormatted: MemoryInfo.format(Int64(size)),
                    modelType: modelType,
                    source: source,
                    kind: .base,
                    quantFile: primaryBase,
                    quantLabel: quant.label,
                    sizeBytes: Int64(size),
                    defect: isUnfinished ? .interruptedDownload : nil
                )
            }
        }

        let configPath = (resolved as NSString).appendingPathComponent("config.json")
        let marked = markerModelType(inDir: resolved)
        guard FileManager.default.fileExists(atPath: configPath) || marked != nil else { return [] }

        // A defect does NOT drop the directory. Dropping it is how two junk
        // folders stayed invisible in the app while the server registered them
        // and would have died loading either one — you cannot delete what you
        // cannot see. It is listed, unpickable, and deletable instead.
        let defect = weightDefect(inDir: resolved, entries: entries)

        var meta = parseConfigMetadata(atPath: configPath)
        if let marked {
            meta.modelType = marked
            meta.lacksMediaMarkers = false
            // A Mistral 5 pack has no config.json: Sushi's block is in its params.json.
            if marked == "mistral_large5" {
                meta.isStq = isSushiPack(atPath: (resolved as NSString).appendingPathComponent("params.json"))
            }
        }
        let modelType = meta.modelType

        let size = directorySize(resolved)
        // Keep sidecars in the library as drafters, even when they declare a chat architecture.
        let dflash = marked == nil && !meta.isStq && meta.hasDflashContract
        let kind: ModelKind = dflash || drafterModelTypes.contains(modelType) ? .drafter : .base
        return [LocalModel(
            id: "\(source.rawValue):\(idKey)",
            name: displayName,
            path: resolved,
            sizeFormatted: MemoryInfo.format(Int64(size)),
            modelType: modelType,
            source: source,
            kind: kind,
            hasVision: meta.hasVision,
            quantBits: meta.quantBits,
            contextLength: meta.contextLength,
            numExperts: meta.numExperts,
            activeExperts: meta.activeExperts,
            supportsQwen4Prefill: meta.supportsQwen4Prefill,
            isStq: meta.isStq,
            hasMtpHead: dirHasMtpHead(atDir: resolved),
            sizeBytes: Int64(size),
            defect: defect,
            lacksMediaMarkers: meta.lacksMediaMarkers,
            servesEmbeddings: servesEmbeddings(meta, name: displayName, dir: resolved)
        )]
    }

    /// The destination of a live transfer is DOWNLOADING: not broken (its
    /// `.partial` and missing shards are progress), and not loadable either —
    /// between two files it can look whole while its tokenizer has yet to land.
    nonisolated static func markingInFlight(_ models: [LocalModel], activeDirs: Set<String>) -> [LocalModel] {
        guard !activeDirs.isEmpty else { return models }
        return models.map { m in
            guard activeDirs.contains((m.path as NSString).standardizingPath) else { return m }
            var marked = m
            marked.defect = nil
            marked.isDownloading = true
            return marked
        }
    }

    /// Smallest total weight payload that could be a real checkpoint.
    ///
    /// This is a "nothing loadable is this small" floor, NOT a guess about
    /// model size: the smallest quantized checkpoint anyone serves is orders of
    /// magnitude past a mebibyte. It exists because a file-EXISTS check let a
    /// 48 KB stub `jangtq_runtime.safetensors` present its folder as a real,
    /// selectable model. Where the checkpoint declares its own parts we do not
    /// use the floor at all — a shard index is exact.
    nonisolated static let minimumWeightBytes: UInt64 = 1024 * 1024

    /// Whether a shard named by `model.safetensors.index.json` is absent; nil
    /// when the dir has no usable index to say.
    nonisolated static func missingIndexedShards(inDir dir: String) -> Bool? {
        let indexPath = (dir as NSString).appendingPathComponent("model.safetensors.index.json")
        guard let data = FileManager.default.contents(atPath: indexPath),
              let declared = indexedShardNames(fromIndexData: data) else { return nil }
        return declared.contains { !FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent($0)) }
    }

    /// The shards a `model.safetensors.index.json` names (paths relative to the
    /// checkpoint dir, nested ones included); nil when it names none.
    nonisolated static func indexedShardNames(fromIndexData data: Data) -> Set<String>? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let map = obj["weight_map"] as? [String: String], !map.isEmpty else { return nil }
        return Set(map.values)
    }

    /// Classify a safetensors directory: nil when it holds a loadable
    /// checkpoint, else why it does not.
    ///
    /// Order matters. An interrupted download is reported ahead of thin
    /// weights because it EXPLAINS them — the transfer stopped, so "re-download
    /// or delete" is the honest advice, where "this folder is junk" is not.
    nonisolated static func weightDefect(inDir dir: String, entries: [String]) -> ModelDefect? {
        if entries.contains(where: { $0.hasSuffix(".partial") || $0.hasSuffix(".incomplete") }) {
            return .interruptedDownload
        }

        // Exact path: the index names every shard the checkpoint needs.
        if let missing = missingIndexedShards(inDir: dir) { return missing ? .missingShards : nil }

        // Inexact path: no index, so all we can say is whether the bytes on
        // disk could possibly be a checkpoint. Media packs (FLUX.2 klein's
        // mflux layout) keep every weight one level down in `transformer/`,
        // `vae/`, … with nothing at the root, so the sum reads one level deep.
        let fm = FileManager.default
        func safetensorsBytes(in d: String, names: [String]) -> UInt64 {
            names.filter { $0.hasSuffix(".safetensors") }
                .reduce(UInt64(0)) { $0 + resolvedFileSize((d as NSString).appendingPathComponent($1)) }
        }
        var bytes = safetensorsBytes(in: dir, names: entries)
        for e in entries where bytes < minimumWeightBytes {
            let sub = (dir as NSString).appendingPathComponent(e)
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: sub, isDirectory: &isDir), isDir.boolValue,
                  let names = try? fm.contentsOfDirectory(atPath: sub) else { continue }
            bytes += safetensorsBytes(in: sub, names: names)
        }
        return bytes >= minimumWeightBytes ? nil : .missingWeights
    }

    /// The dir ships an MTP head the server can run: a sidecar file, in-checkpoint
    /// head tensors named in the shard index, or qwen4's own `fc_hidden` layer.
    /// Mirror of the server's `mtp.dirAdvertisesMtp` (single-file checkpoints
    /// without an index are not probed here).
    nonisolated static func dirHasMtpHead(atDir dir: String) -> Bool {
        let fm = FileManager.default
        for rel in ["mtp/weights.safetensors", "mtp.safetensors", "model-mtp.safetensors", "optiq/mtp.safetensors"] {
            let p = (dir as NSString).appendingPathComponent(rel)
            if let size = (try? fm.attributesOfItem(atPath: p))?[.size] as? UInt64, size > 0 { return true }
        }
        guard let data = fm.contents(atPath: (dir as NSString).appendingPathComponent("model.safetensors.index.json")),
              let text = String(data: data, encoding: .utf8) else { return false }
        return ["\"mtp.fc.weight\"", "\"language_model.mtp.fc.weight\"", "\"mtp.eh_proj.weight\"",
                "\"language_model.mtp.eh_proj.weight\"", "\"language_model.mtp.fc_hidden.weight\"", "\"mtp.fc_hidden.weight\""]
            .contains { text.contains($0) }
    }

    /// Metadata read from a model's `config.json` — the authoritative source for
    /// quant, context window, MoE expert routing, and vision (the model name only
    /// reliably carries the headline param count, which isn't a config field).
    struct ConfigMetadata: Equatable {
        var modelType = "unknown"
        var lacksMediaMarkers = false
        var hasVision = false
        var quantBits: Int? = nil
        var contextLength: Int? = nil
        var numExperts: Int? = nil
        var activeExperts: Int? = nil
        var supportsQwen4Prefill = false
        var isStq = false
        var declaresEmbeddings = false
        var hasDflashContract = false
    }

    /// The server's own rule for an embedding pack, readable while it is stopped: the config, the pooling sidecar, then
    /// the name, all a Qwen3-Embedding DWQ pack has. Twin of `servesEmbeddings` in `src/host/registry/stub_cache.zig`,
    /// less `bert` and `embedding_gemma2`, which `isChatPickable` excludes by type instead.
    nonisolated static func servesEmbeddings(_ meta: ConfigMetadata, name: String, dir: String) -> Bool {
        meta.declaresEmbeddings
            || FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent("1_Pooling/config.json"))
            || (meta.modelType.hasPrefix("qwen3") && (name as NSString).lastPathComponent.lowercased().contains("embedding"))
    }

    /// Whether the config at `path` is one Sushi's converter wrote: STQ experts, or a `sushi_*` block.
    /// Twin of `marked` in `src/host/engines/sushi.zig`.
    nonisolated static func isSushiPack(atPath path: String) -> Bool {
        guard let data = FileManager.default.contents(atPath: path),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return (cfg["expert_quant"] as? [String: Any])?["format"] as? String == "stq"
            || cfg.keys.contains { $0.hasPrefix("sushi_") }
    }

    /// Parse the subset of `config.json` the Downloaded tab surfaces. `nonisolated`
    /// + static so it's unit-testable against a temp config without a real model.
    /// Tolerant of missing keys — every field is optional and defaults sensibly.
    nonisolated static func parseConfigMetadata(atPath configPath: String) -> ConfigMetadata {
        var meta = ConfigMetadata()
        guard let data = FileManager.default.contents(atPath: configPath),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return meta }
        meta.supportsQwen4Prefill = Qwen4Prefill.supports(cfg)
        meta.isStq = isSushiPack(atPath: configPath)
        meta.hasDflashContract = DrafterGems.hasDflashContract(cfg)
        let bidirectional = "use_bidirectional_attention"
        meta.declaresEmbeddings = cfg["pooling_mode"] is String
            || [(cfg["text_config"] as? [String: Any])?[bidirectional], cfg[bidirectional]].compactMap { $0 as? NSNumber }
                .first { CFGetTypeID($0) == CFBooleanGetTypeID() }?.boolValue == true
        if let mt = cfg["model_type"] as? String {
            meta.modelType = mt
            meta.lacksMediaMarkers = !mediaMarkersHold(modelType: mt, config: cfg)
        }
        // Vision: a NON-EMPTY `vision_config` block on a non-`_text` arch. Both
        // guards earn their place — `_text` skips text-only quantized
        // checkpoints with a vestigial block, and the emptiness check catches
        // the ones that keep the key but not the arch tag (mlx-community's
        // text-only LFM2.5 packs declare `Lfm2ForCausalLM` and ship
        // `"vision_config": {}`, which badged them vision-capable while the
        // server served them text-only). A block with no geometry is not a tower.
        let visionBlock = cfg["vision_config"] as? [String: Any]
        meta.hasVision = !(visionBlock?.isEmpty ?? true) && !meta.modelType.hasSuffix("_text")
        // Quant: MLX writes `quantization`/`quantization_config` with `bits`.
        if let q = (cfg["quantization"] ?? cfg["quantization_config"]) as? [String: Any] {
            meta.quantBits = q["bits"] as? Int
        }
        meta.contextLength = cfg["max_position_embeddings"] as? Int
        // MoE: total experts under one of several arch-specific keys; active
        // experts per token under `num_experts_per_tok`.
        meta.numExperts = (cfg["num_experts"] ?? cfg["num_local_experts"] ?? cfg["n_routed_experts"]) as? Int
        meta.activeExperts = cfg["num_experts_per_tok"] as? Int
        return meta
    }

    /// Everything a library scan reads, captured so the walk can run off the main
    /// actor: it is a pure function of these.
    struct LocalScanInputs: Sendable, Equatable {
        let ownedRoots: [String]
        let lmStudioRoot: String?
        let huggingFaceRoot: String?
        let customRoot: String?
        /// Other tools' canonical folders; detected by the caller.
        let toolRoots: [ToolRoot]
        /// Standardized dirs of transfers in flight, so a half-written dir is not
        /// reported as a defect.
        let inFlightDirs: Set<String>

        struct ToolRoot: Sendable, Equatable {
            let path: String
            let source: LocalModelSource
        }
    }

    /// Capture what a scan would read right now — the configured destination and
    /// the transfer table are main-actor state.
    func scanInputs() -> LocalScanInputs {
        LocalScanInputs(
            ownedRoots: ownedRoots,
            lmStudioRoot: lmStudioRoot,
            huggingFaceRoot: huggingFaceRoot,
            customRoot: resolvedCustomRoot(),
            toolRoots: ToolModelRoots.detected(lmStudioRoot: lmStudioRoot).orderedWithSource
                .map { LocalScanInputs.ToolRoot(path: $0.path, source: $0.source) },
            inFlightDirs: Set(downloads.filter { $0.value.status == .downloading }
                .map { (($0.value.destDir ?? newLayoutDir(for: $0.key)) as NSString).standardizingPath })
        )
    }

    func discoverLocalModels() -> [LocalModel] {
        Self.discoverLocalModels(scanInputs())
    }

    /// The walk itself, for callers that run it off the main actor
    /// (`ModelLibraryRefresher`).
    nonisolated static func discoverLocalModels(_ inputs: LocalScanInputs) -> [LocalModel] {
        var out: [LocalModel] = []

        // The owned roots — download destination + `~/.mlx-serve/models` after
        // the destination moves — so the pre-move library stays in the picker.
        out.append(contentsOf: Self.mlxServeModels(inRoots: inputs.ownedRoots))

        // LM Studio — two levels deep: <root>/<publisher>/<repo>/
        if let root = inputs.lmStudioRoot,
           let pubs = try? FileManager.default.contentsOfDirectory(atPath: root) {
            for pub in pubs where !pub.hasPrefix(".") {
                let pubPath = (root as NSString).appendingPathComponent(pub)
                guard let repos = try? FileManager.default.contentsOfDirectory(atPath: pubPath) else { continue }
                for repo in repos where !repo.hasPrefix(".") {
                    let repoPath = (pubPath as NSString).appendingPathComponent(repo)
                    let display = "\(pub)/\(repo)"
                    out.append(contentsOf: Self.makeLocalModels(atDir: repoPath, displayName: display, idKey: display, source: .lmStudio))
                }
            }
        }

        // Hugging Face hub cache — `models--<org>--<repo>/snapshots/<commit>/`
        // with the active snapshot named by `refs/main`. Read-only.
        if let root = inputs.huggingFaceRoot {
            out.append(contentsOf: Self.discoverHuggingFaceModels(in: root))
        }

        // Other local-inference tools' canonical folders, auto-detected. Both
        // layouts they use are already read by `dualLayoutModels` — MTPLX
        // writes flat `Org--Name` dirs, Osaurus writes `org/repo` — so this
        // enumeration exists only because the picker walks folders separately
        // from `ModelRoots.scanRoots`, and a root added to one and not the
        // other is served but unselectable. Read-only: another tool's tree.
        for tool in inputs.toolRoots
        where tool.path != inputs.lmStudioRoot {
            out.append(contentsOf: Self.dualLayoutModels(
                atRoot: tool.path, idPrefix: "tool:", source: tool.source))
        }

        // User-configured custom root — same dual-layout scan as the owned
        // roots. resolvedCustomRoot() handles tilde expansion, existence check,
        // and dedup against the default roots so a user pointing it at
        // `~/.mlx-serve/models` doesn't produce duplicate picker entries.
        if let root = inputs.customRoot {
            out.append(contentsOf: Self.dualLayoutModels(atRoot: root, idPrefix: "custom:", source: .custom))
        }

        var seenPaths = Set<String>()
        let unique = out.filter {
            seenPaths.insert(URL(fileURLWithPath: $0.path).resolvingSymlinksInPath().standardizedFileURL.path).inserted
        }

        return Self.markingInFlight(unique, activeDirs: inputs.inFlightDirs)
            // By label, not name: sibling quants of one repo share a name, and a
            // name-only sort leaves their relative order at the mercy of the
            // filesystem.
            .sorted { $0.displayLabel.localizedCaseInsensitiveCompare($1.displayLabel) == .orderedAscending }
    }

    /// One root's models in the dual layout every owned folder uses.
    /// New: `<root>/<author>/<name>/` (matches LM Studio). Legacy: flat
    /// `<root>/<name>/` — kept working for users who had models predating the
    /// migration that the auto-migrator couldn't classify. Whether an entry is
    /// itself a model dir (legacy flat) or an author dir (new layout) is
    /// decided by what `makeLocalModels` finds in it — NOT by config.json,
    /// which a GGUF-only folder never has. `nonisolated` + static so it's
    /// testable against temp dirs.
    nonisolated static func dualLayoutModels(atRoot root: String, idPrefix: String, source: LocalModelSource) -> [LocalModel] {
        var out: [LocalModel] = []
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: root) else { return out }
        for entry in entries where !entry.hasPrefix(".") {
            let entryPath = (root as NSString).appendingPathComponent(entry)
            let direct = makeLocalModels(atDir: entryPath, displayName: entry, idKey: idPrefix + entry, source: source)
            if !direct.isEmpty {
                out.append(contentsOf: direct)
            } else if let children = try? FileManager.default.contentsOfDirectory(atPath: entryPath) {
                for child in children where !child.hasPrefix(".") {
                    let childPath = (entryPath as NSString).appendingPathComponent(child)
                    let display = "\(entry)/\(child)"
                    out.append(contentsOf: makeLocalModels(atDir: childPath, displayName: display, idKey: idPrefix + display, source: source))
                }
            }
        }
        return out
    }

    /// Every owned root's models, the FIRST root winning a repeated id — the
    /// same first-wins rule the server applies to repeated `--model-dir`
    /// flags, with the download destination first in both lists. This is what
    /// keeps the `~/.mlx-serve/models` library in the picker after the
    /// destination moves: the server kept scanning it while the picker read
    /// only `modelsDir` and hid it.
    nonisolated static func mlxServeModels(inRoots roots: [String]) -> [LocalModel] {
        var out: [LocalModel] = []
        var seen = Set<String>()
        for root in roots {
            for m in dualLayoutModels(atRoot: root, idPrefix: "", source: .mlxServe) where seen.insert(m.id).inserted {
                out.append(m)
            }
        }
        return out
    }

    /// Every loadable model in a Hugging Face hub cache root. HF stores each repo
    /// as `models--<org>--<repo>/`, with the files symlinked into a sibling
    /// `blobs/` dir under `snapshots/<commit>/`; `refs/main` names the active
    /// commit. We scan the active snapshot dir through `makeLocalModels`, which
    /// drops any snapshot that isn't a loadable model (needs config.json +
    /// safetensors, or a servable GGUF) — so partial/metadata-only pulls fall
    /// away. `datasets--`/`spaces--` cache dirs share the root and are skipped.
    /// `nonisolated` + static so it's testable against a temp dir.
    nonisolated static func discoverHuggingFaceModels(in root: String) -> [LocalModel] {
        var out: [LocalModel] = []
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: root) else { return out }
        for entry in entries where entry.hasPrefix("models--") {
            let repoId = huggingFaceRepoId(fromCacheDir: entry)
            let repoDir = (root as NSString).appendingPathComponent(entry)
            guard let snapshot = huggingFaceActiveSnapshotDir(repoDir: repoDir) else { continue }
            out.append(contentsOf: makeLocalModels(atDir: snapshot, displayName: repoId,
                                                   idKey: "hf:\(repoId)", source: .huggingFace))
        }
        return out
    }

    /// `models--<org>--<repo>` → `<org>/<repo>`. HF encodes the repo id by
    /// replacing `/` with `--`; the repo NAME may itself carry single dashes, so
    /// split on `--` and rejoin everything past the org. A bare `models--<name>`
    /// (no org, e.g. `models--gpt2`) returns just the name. `nonisolated`.
    nonisolated static func huggingFaceRepoId(fromCacheDir dir: String) -> String {
        let stripped = dir.hasPrefix("models--") ? String(dir.dropFirst("models--".count)) : dir
        let parts = stripped.components(separatedBy: "--")
        guard parts.count >= 2 else { return stripped }
        return "\(parts[0])/\(parts.dropFirst().joined(separator: "--"))"
    }

    /// The snapshot directory the cache currently points `main` at. Reads
    /// `refs/main` for the commit hash and returns `snapshots/<hash>/` when it
    /// exists. With no ref (or a dangling one) it falls back to the sole snapshot
    /// dir; when several snapshots exist and no ref disambiguates, it returns nil
    /// rather than guess which revision is canonical. `nonisolated`.
    nonisolated static func huggingFaceActiveSnapshotDir(repoDir: String) -> String? {
        let fm = FileManager.default
        let snapshotsDir = (repoDir as NSString).appendingPathComponent("snapshots")
        let refPath = ((repoDir as NSString).appendingPathComponent("refs") as NSString)
            .appendingPathComponent("main")
        if let data = fm.contents(atPath: refPath),
           let hash = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !hash.isEmpty {
            let dir = (snapshotsDir as NSString).appendingPathComponent(hash)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: dir, isDirectory: &isDir), isDir.boolValue { return dir }
        }
        // Fallback: exactly one snapshot dir → use it; otherwise we can't know
        // which revision `main` intends, so skip the repo.
        guard let snaps = try? fm.contentsOfDirectory(atPath: snapshotsDir) else { return nil }
        let dirs = snaps.filter { !$0.hasPrefix(".") }
        guard dirs.count == 1 else { return nil }
        return (snapshotsDir as NSString).appendingPathComponent(dirs[0])
    }

    /// `model_type` values that identify a Gemma 4 assistant drafter
    /// checkpoint. `gemma4_assistant` is the original (per-target) flavor;
    /// `gemma4_unified_assistant` ships with the 12B drafter and is a
    /// "unified" architecture spanning dense + MoE targets. Both are
    /// drafters as far as the UI is concerned — server-side support for the
    /// unified variant is a separate Zig change.
    nonisolated static let drafterModelTypes: Set<String> = [
        "gemma4_assistant",
        "gemma4_unified_assistant",
        // DFlash block-drafter for Muse-Glimmer-30B (server auto-detects the
        // kind from the sidecar's config contract; same --drafter flag).
        "muse_glimmer_assistant",
    ]

    /// Walk the given scan roots for published Gemma 4 assistant drafter
    /// directories that declare a drafter `model_type`. Drafters
    /// live under different authors (mlx-community for the `-bf16` quants,
    /// google for the official 12B upload), so we iterate variants and
    /// resolve each repo's `<root>/<author>/<dirname>/` path directly rather
    /// than listing a single author dir. One entry per variant — first root
    /// wins. `nonisolated` so tests can call it with a temp dir.
    nonisolated static func discoverDrafters(in roots: [String]) -> [LocalDrafter] {
        var seenVariants = Set<GemmaVariant>()
        var out: [LocalDrafter] = []
        let fm = FileManager.default

        for root in roots {
            for variant in GemmaVariant.allCases where !seenVariants.contains(variant) {
                let parts = variant.drafterRepoId.split(separator: "/")
                guard parts.count == 2 else { continue }
                let dirPath = ((root as NSString).appendingPathComponent(String(parts[0])) as NSString)
                    .appendingPathComponent(String(parts[1]))
                let configPath = (dirPath as NSString).appendingPathComponent("config.json")
                guard let cfgData = fm.contents(atPath: configPath),
                      let cfg = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
                      let mt = cfg["model_type"] as? String,
                      drafterModelTypes.contains(mt) else { continue }
                out.append(LocalDrafter(url: URL(fileURLWithPath: dirPath), variant: variant))
                seenVariants.insert(variant)
            }
        }
        return out
    }

    /// Mirrors `discoverLocalModels()` — scans `~/.mlx-serve/models/` first,
    /// then LM Studio's root when present. Used by Settings to pick the right
    /// drafter for the loaded base model and by the Model Browser to badge
    /// already-downloaded drafter rows.
    func discoverDrafters() -> [LocalDrafter] {
        Self.discoverDrafters(in: readRoots)
    }

    /// Pick the drafter that pairs with the loaded base model. Returns nil
    /// when the loaded model isn't Gemma 4, or when no matching drafter is on
    /// disk. Only the directory basename is parsed (`gemma-4-e4b-it-4bit` → E4B).
    func recommendedDrafterFor(modelPath: String, architecture: String, isMoE: Bool) -> LocalDrafter? {
        guard architecture == "gemma4" || architecture == "gemma4_text" else { return nil }
        guard let variant = gemmaVariantFor(modelPath: modelPath, isMoE: isMoE) else { return nil }
        return discoverDrafters().first { $0.variant == variant }
    }

    /// Path-only variant — used before the server has reported `architecture`
    /// (e.g. when AppState auto-syncs `drafterPath` on a model swap). Falls
    /// through to the same parser; non-Gemma paths return nil.
    func recommendedDrafterFromPath(_ modelPath: String) -> LocalDrafter? {
        guard let variant = Self.gemmaVariantFor(modelPath: modelPath, isMoE: false) else { return nil }
        return discoverDrafters().first { $0.variant == variant }
    }

    /// Same parser the recommendation uses, exposed so Model Browser can
    /// label a base-model row with its target drafter ("for E4B").
    nonisolated static func gemmaVariantFor(modelPath: String, isMoE: Bool) -> GemmaVariant? {
        let basename = (modelPath as NSString).lastPathComponent.lowercased()
        // 26B-A4B is the only Gemma 4 MoE today. Match it before the bare
        // "26b" check so the substring scan can't promote a future dense 26B
        // checkpoint into the wrong drafter.
        if isMoE || basename.contains("26b-a4b") { return .moe26B }
        if basename.contains("e4b") { return .E4B }
        if basename.contains("e2b") { return .E2B }
        if basename.contains("12b") { return .gemma12B }
        if basename.contains("31b") { return .gemma31B }
        return nil
    }

    func gemmaVariantFor(modelPath: String, isMoE: Bool) -> GemmaVariant? {
        Self.gemmaVariantFor(modelPath: modelPath, isMoE: isMoE)
    }

    func removeIncomplete(repoId: String) {
        removeFromDisk(repoId: repoId)
    }

    func deleteModel(repoId: String) {
        readyCache.removeAll()
        removeFromDisk(repoId: repoId)
    }

    /// Delete a discovered local model by its real on-disk `path`. Preferred
    /// over `deleteModel(repoId:)` for `LocalModelRow`, whose `model.id` is
    /// source-prefixed (`"mlxServe:author/name"`) and therefore can't be fed to
    /// the repoId-based path resolver — and for LM Studio / custom-root models,
    /// which live outside `modelsDir` entirely. Scopes pruning to the known
    /// scan roots so it never climbs out of a model tree.
    /// `unlocked` is the row's explicit second click on a model outside our
    /// own tree. It is a parameter rather than a mutation of `isDeletable`
    /// because the DEFAULT must stay refusal: every other caller keeps the
    /// old behaviour by not passing it.
    func deleteModel(_ model: LocalModel, unlocked: Bool = false) {
        readyCache.removeAll()
        // Only ~/.mlx-serve/models is ours to delete. LM Studio, the Hugging Face
        // hub cache, and custom-root models are owned by another tool or the user
        // (deleting an HF snapshot orphans shared blobs and dangles refs/main; the
        // others simply aren't ours). The UI hides the trash for them; this is the
        // defensive backstop, and the roots are scoped to modelsDir so a stray call
        // can never prune into an external tree.
        guard model.isDeletable || unlocked else { return }
        // A broken folder is deletable wherever it sits, so the ROOT LIST it is
        // bounded by has to widen with it: `roots` is what `removeModelFiles`
        // refuses to remove and stops pruning at, and a foreign root missing
        // from that set is a root this call would happily delete.
        let roots = (model.defect != nil || unlocked) ? readRoots : ownedRoots
        if model.quantFile != nil {
            // One quant of a GGUF repo — remove that file only. Its siblings are
            // separate models the user didn't ask to delete.
            Self.removeGgufQuant(at: model.path, roots: roots)
        } else {
            Self.removeModelFiles(at: model.path, roots: roots)
        }
        // Clear any lingering download-state row, keyed by the clean repoId
        // (drop the `source:` prefix and the `#quant.gguf` suffix the
        // LocalModel id carries).
        let afterSource = model.id.split(separator: ":", maxSplits: 1).last.map(String.init) ?? model.id
        let cleanId = afterSource.split(separator: "#", maxSplits: 1).first.map(String.init) ?? afterSource
        // A running transfer keeps its row: it is writing something else (another quant, another copy).
        if downloads[cleanId]?.status != .downloading { downloads.removeValue(forKey: cleanId) }
    }

    private func removeFromDisk(repoId: String) {
        let fm = FileManager.default
        // Delete every owned copy — both layouts, both roots — so we don't
        // orphan a legacy copy after a partial migration, or a built-in-root
        // copy that would keep the model listed after "Delete". Empty author
        // dirs are also pruned.
        for root in ownedRoots {
            if let existing = Self.existingModelDir(rootDir: root, repoId: repoId) {
                try? fm.removeItem(atPath: existing)
            }
        }
        // If the new-layout target also exists separately (e.g. interrupted
        // download), remove it too.
        let newPath = newLayoutDir(for: repoId)
        if fm.fileExists(atPath: newPath) {
            try? fm.removeItem(atPath: newPath)
        }
        // Prune now-empty author dirs — in whichever owned root held the model.
        let parts = repoId.split(separator: "/").map(String.init)
        if parts.count >= 2 {
            for root in ownedRoots {
                let authorDir = (root as NSString).appendingPathComponent(parts[parts.count - 2])
                if let kids = try? fm.contentsOfDirectory(atPath: authorDir),
                   kids.filter({ !$0.hasPrefix(".") }).isEmpty {
                    try? fm.removeItem(atPath: authorDir)
                }
            }
        }
        downloads.removeValue(forKey: repoId)
    }

    nonisolated private static func directorySize(_ path: String) -> UInt64 {
        guard let enumerator = FileManager.default.enumerator(atPath: path) else { return 0 }
        var total: UInt64 = 0
        while let file = enumerator.nextObject() as? String {
            // resolvedFileSize follows symlinks: an HF snapshot's files are
            // symlinks into `blobs/`, so a bare stat would report the ~20 B link
            // size and make every HF model look like ~0 B. No-op for real files.
            total += resolvedFileSize((path as NSString).appendingPathComponent(file))
        }
        return total
    }

    /// Test seam for `directorySize` (private): pins the symlink-resolving size
    /// accounting an HF snapshot relies on.
    nonisolated static func directorySizeForTesting(_ path: String) -> UInt64 {
        directorySize(path)
    }

    // MARK: - Hugging Face auth

    /// The Hugging Face token to send, or nil. `HF_TOKEN` mirrors the Zig CLI
    /// (`cli.zig`'s curl prefix) and covers a terminal launch; the token file
    /// `huggingface-cli login` writes is the one that actually works in the app,
    /// because a bundle launched from Finder has NO shell environment. Buys
    /// gated repos and a higher API rate limit — not speed.
    nonisolated static func hfToken(environment: [String: String] = LoginShellEnv.huggingFaceEnvironment(),
                                    home: String = NSHomeDirectory()) -> String? {
        if let raw = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        var candidates: [String] = []
        if let hfHome = environment["HF_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines), !hfHome.isEmpty {
            candidates.append(((hfHome as NSString).expandingTildeInPath as NSString).appendingPathComponent("token"))
        }
        if let xdg = environment["XDG_CACHE_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines), !xdg.isEmpty {
            candidates.append(((xdg as NSString).expandingTildeInPath as NSString)
                .appendingPathComponent("huggingface/token"))
        }
        candidates.append(((home as NSString).appendingPathComponent(".cache/huggingface") as NSString)
            .appendingPathComponent("token"))
        for path in candidates {
            guard let data = FileManager.default.contents(atPath: path),
                  let raw = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else { continue }
            return raw
        }
        return nil
    }

    nonisolated static func hfHeaders(environment: [String: String] = LoginShellEnv.huggingFaceEnvironment(),
                                      home: String = NSHomeDirectory()) -> [String: String] {
        guard let token = hfToken(environment: environment, home: home) else { return [:] }
        return ["Authorization": "Bearer \(token)"]
    }

    nonisolated static let defaultHub = "https://huggingface.co"

    /// The hub downloads come from, no trailing slash: `HF_ENDPOINT` (a mirror such as https://hf-mirror.com), else
    /// huggingface.co. The Zig CLI's rule (`sdk/util/hub.zig`): a value that is not an http(s) URL with a host is
    /// ignored, because the token rides every request to it.
    nonisolated static func hubBase(environment: [String: String] = LoginShellEnv.huggingFaceEnvironment()) -> String {
        validHub(environment["HF_ENDPOINT"] ?? "") ?? defaultHub
    }

    /// `raw` as a hub base (trimmed, no trailing slash) when it is an http(s) URL with a host, else nil.
    nonisolated static func validHub(_ raw: String) -> String? {
        var raw = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while raw.hasSuffix("/") { raw.removeLast() }
        guard let url = URL(string: raw), let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http",
              let host = url.host, !host.isEmpty else { return nil }
        return raw
    }

    /// `path` (starting with `/`) on the hub.
    nonisolated static func hubURL(_ path: String, environment: [String: String] = LoginShellEnv.huggingFaceEnvironment()) -> URL? {
        URL(string: hubBase(environment: environment) + path)
    }

    /// The token's headers for `url`, only when it is on the hub: nothing else is sent it.
    nonisolated static func hfHeaders(for url: URL, environment: [String: String] = LoginShellEnv.huggingFaceEnvironment(),
                                      home: String = NSHomeDirectory()) -> [String: String] {
        guard let hub = URL(string: hubBase(environment: environment)),
              url.host?.lowercased() == hub.host?.lowercased(), url.port == hub.port else { return [:] }
        return hfHeaders(environment: environment, home: home)
    }

    /// A GET against the HF API on the shared session, carrying the token when
    /// we have one. Every listing call goes through here so a gated repo fails
    /// the same way everywhere.
    nonisolated static func hfApiRequest(
        _ url: URL,
        environment: [String: String] = LoginShellEnv.huggingFaceEnvironment()
    ) -> URLRequest {
        var request = URLRequest(url: url)
        for (key, value) in hfHeaders(for: url, environment: environment) {
            request.setValue(value, forHTTPHeaderField: key)
        }
        return request
    }

    /// Bytes still needed on disk for `files` under `destDir`, excluding files
    /// already complete at their expected size and resumable `.partial` bytes.
    nonisolated static func remainingBytesToDownload(
        files: [(localPath: String, size: Int64)],
        in destDir: String
    ) -> Int64 {
        let fm = FileManager.default
        var remaining: Int64 = 0
        for (localPath, fileSize) in files where fileSize > 0 {
            let destPath = (destDir as NSString).appendingPathComponent(localPath)
            if let attrs = try? fm.attributesOfItem(atPath: destPath),
               let existingSize = attrs[.size] as? Int64,
               existingSize == fileSize {
                continue
            }
            let partialPath = destPath + ".partial"
            let banked = min(
                max(ChunkedFileDownloader.resumableBytes(partialPath: partialPath, fileSize: fileSize), 0),
                fileSize
            )
            remaining += fileSize - banked
        }
        return remaining
    }

    private func formatBytes(_ bytes: Int64) -> String {
        if bytes > 1_000_000_000 { return String(format: "%.1f GB", Double(bytes) / 1e9) }
        if bytes > 1_000_000 { return String(format: "%.0f MB", Double(bytes) / 1e6) }
        return "\(bytes) B"
    }
}
