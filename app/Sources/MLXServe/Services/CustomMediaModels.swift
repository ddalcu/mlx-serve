import SwiftUI

/// Custom (user-added) media models in the panes' pickers.
///
/// The preset catalogs are deliberately hand-written — every entry DECLARES
/// what its backend can do, and the panes gate controls and request fields on
/// those declarations. A checkpoint the user drops into a model root can still
/// be offered without breaking that discipline: the server already discovers
/// it, classifies it by `model_type`, and advertises it in `/v1/models` with
/// its modality capability, so we synthesize a preset from the matching FAMILY
/// (same knobs, same capability flags) with the discovered id as both the
/// picker id and the on-disk repo. An arch the engine can't serve never gets a
/// row, because discovery never lists it.
///
/// Source of truth is `ServerManager.allModels` — the list the LAN rows
/// already read — so custom rows share its one limitation: nothing renders
/// while the server is down.
enum CustomMediaModels {

    /// Everything a synthesized preset needs from a registry entry.
    private static func entry(for id: String, in models: [ModelInfo]) -> ModelInfo? {
        models.first {
            ($0.lanPeer == nil && $0.name == id) ||
            ($0.lanPeer != nil && LanPick.base(of: $0.name) == id)
        }
    }

    /// Mirrors the server's `mage_flow.dirIsEdit`: the Turbo and Edit
    /// checkpoints are byte-identical, so the directory name is the only
    /// signal either side has.
    private static func isEditDir(_ id: String) -> Bool {
        id.range(of: "mage-flow-edit", options: .caseInsensitive) != nil ||
        id.range(of: "mageflow-edit", options: .caseInsensitive) != nil
    }

    // MARK: - Arch → family templates

    private static func imageFamily(arch: String, id: String) -> ImageModelPreset? {
        if arch.hasPrefix("flux2") {
            return arch.contains("9b") ? .flux2Klein9B_Q4 : .flux2Klein4B_Q4
        }
        if arch == "krea2_raw" { return .krea2Raw }
        if arch.hasPrefix("krea") { return .krea2Turbo }
        if arch.hasPrefix("mage_flow") || arch == "mageflow" {
            return isEditDir(id) ? .mageFlowEditTurbo : .mageFlowTurbo
        }
        if arch.hasPrefix("qwen_image") {
            return id.range(of: "turbo", options: .caseInsensitive) != nil ? .qwenImage21Turbo_8bit : .qwenImage21_8bit
        }
        if arch == "moss_image" { return .mossImageSFT_8bit }
        if arch == "minimax_h3_image" { return .minimaxH3Image_4bit }
        if arch == "bailingmm_moe_v2_lite" { return .mingImage_8bit }
        return nil
    }

    /// A custom H3 maps to the FL2VA family: `tasks` (the ref2va
    /// discriminator) is a config fact `/v1/models` doesn't carry, and
    /// reference fields sent to an fl2va DiT are the 400 class.
    private static func videoFamily(arch: String) -> VideoModelPreset? {
        if arch == "AudioVideo" { return .ltx23Q4 }
        if arch == "minimax_h3" { return .minimaxH3 }
        return nil
    }

    /// Include fixed-voice and cloning TTS. ACE-Step uses the music endpoint.
    private static func audioFamily(arch: String, id: String, bytes: UInt64? = nil) -> AudioModelPreset? {
        switch arch {
        case "qwen3_tts": return .qwen3TTS06B8bit
        case "dense": return .mingTTS8bit
        case "fish_drama3":
            if id == AudioModelPreset.drama3.repo { return .drama3 }
            let family = AudioModelPreset.drama3_4bit
            guard let bytes, bytes > 0 else { return family }
            // Mixed quantization varies by tensor. Match the server's 8 GiB request reserve above resident weights.
            return AudioModelPreset(id: id, name: id, repo: id,
                                    approxDownloadGB: Double(bytes) / 1_000_000_000,
                                    approxRAMGB: Int(ceil(Double(bytes) / 1_073_741_824)) + 8,
                                    recommendedRefSeconds: family.recommendedRefSeconds,
                                    description: family.description, backend: .drama3)
        case "kokoro": return .kokoro82M
        case "gradium_phonon_tts": return .phonon31M
        case "supertonic": return .supertonic
        default: return nil
        }
    }

    // Speech support alone does not imply voice cloning. Send reference audio only to known cloning families.
    static func isSpeechModel(_ info: ModelInfo) -> Bool {
        audioFamily(for: info) != nil
    }

    private static func audioFamily(for info: ModelInfo) -> AudioModelPreset? {
        if let modality = info.modality, modality != "speech" { return nil }
        if let known = audioFamily(arch: info.architecture, id: info.name, bytes: info.bytesOnDisk) { return known }
        guard info.modality == "speech" else { return nil }
        let gb = info.bytesOnDisk.map { max(0.1, Double($0) / 1_000_000_000.0) } ?? 2.0
        let ram = info.bytesOnDisk.map { max(1, Int(ceil(Double($0) / 1_000_000_000.0)) + 1) } ?? 4
        return .customSpeech(id: info.name, approxDownloadGB: gb, approxRAMGB: ram)
    }

    private static func musicFamily(arch: String) -> MusicModelPreset? {
        switch arch {
        case "acestep": return .acestepXLTurbo8bit
        case "acemusic": return .aceMusicV1Flash
        case "minimax_music3": return .miniMaxMusic3_8bit
        case "yue2": return .yue2_3B_8bit
        case "heartmula": return .heartMuLa3B_8bit
        default: return nil
        }
    }

    private static func soundFamily(arch: String) -> SoundModelPreset? {
        arch == "stable_audio3" ? .stableAudio3SmallSFX : nil
    }

    private static func meshFamily(arch: String) -> Model3DModelPreset? {
        if arch.hasPrefix("hunyuan3d") { return .hunyuan3d21_8bit }
        switch arch {
        case "trellis2": return .trellis2Family
        case "pixal3d": return .pixal3dFamily
        case "idol": return .idolFamily
        case "flito": return .flitoFamily
        default: return nil
        }
    }

    /// The family download bundle for a declared media arch — the exact
    /// allowlists + ready markers the catalog packs use, with the repo
    /// swapped in. This is what the Model Browser downloads a community pack
    /// with, and what its tree is verified against beforehand. nil for archs
    /// no pane serves.
    static func bundle(arch: String, repoId: String) -> MediaBundle? {
        if arch == "clef" { return .clef(repo: repoId, displayName: repoId, sizeGB: 6.2) }
        if let p = imageFamily(arch: arch, id: repoId) { return p.asCustom(id: repoId).bundle }
        if let p = videoFamily(arch: arch) { return p.asCustom(id: repoId).bundle }
        if let p = audioFamily(arch: arch, id: repoId) { return p.asCustom(id: repoId).bundle }
        if let p = musicFamily(arch: arch) { return p.asCustom(id: repoId).bundle }
        if let p = soundFamily(arch: arch) { return p.asCustom(id: repoId).bundle }
        if let p = meshFamily(arch: arch) { return p.asCustom(id: repoId).bundle }
        return nil
    }

    // MARK: - By-id resolution (persisted picks, LAN base ids)

    static func imagePreset(for id: String, from models: [ModelInfo]) -> ImageModelPreset? {
        entry(for: id, in: models).flatMap { imageFamily(arch: $0.architecture, id: id) }?.asCustom(id: id)
    }

    static func videoPreset(for id: String, from models: [ModelInfo]) -> VideoModelPreset? {
        entry(for: id, in: models).flatMap { videoFamily(arch: $0.architecture) }?.asCustom(id: id)
    }

    static func audioPreset(for id: String, from models: [ModelInfo]) -> AudioModelPreset? {
        entry(for: id, in: models).flatMap { audioFamily(for: $0) }?.asCustom(id: id)
    }

    static func musicPreset(for id: String, from models: [ModelInfo]) -> MusicModelPreset? {
        entry(for: id, in: models).flatMap { musicFamily(arch: $0.architecture) }?.asCustom(id: id)
    }

    static func soundPreset(for id: String, from models: [ModelInfo]) -> SoundModelPreset? {
        entry(for: id, in: models).flatMap { soundFamily(arch: $0.architecture) }?.asCustom(id: id)
    }

    static func meshPreset(for id: String, from models: [ModelInfo]) -> Model3DModelPreset? {
        entry(for: id, in: models).flatMap { meshFamily(arch: $0.architecture) }?.asCustom(id: id)
    }

    // MARK: - "On This Mac" rows (local, non-catalog, sorted)

    private static func localIds(in models: [ModelInfo], excluding repos: Set<String>) -> [String] {
        models.filter { $0.lanPeer == nil && !repos.contains($0.name) }
            .map(\.name).sorted()
    }

    static func imagePresets(from models: [ModelInfo]) -> [ImageModelPreset] {
        let known = Set(ImageModelPreset.all.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { imagePreset(for: $0, from: models) }
    }

    static func videoPresets(from models: [ModelInfo]) -> [VideoModelPreset] {
        let known = Set(VideoModelPreset.all.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { videoPreset(for: $0, from: models) }
    }

    static func audioPresets(from models: [ModelInfo]) -> [AudioModelPreset] {
        let known = Set(AudioModelPreset.allIncludingVoiceOnly.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { audioPreset(for: $0, from: models) }
    }

    static func musicPresets(from models: [ModelInfo]) -> [MusicModelPreset] {
        let known = Set(MusicModelPreset.all.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { musicPreset(for: $0, from: models) }
    }

    static func soundPresets(from models: [ModelInfo]) -> [SoundModelPreset] {
        let known = Set(SoundModelPreset.all.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { soundPreset(for: $0, from: models) }
    }

    static func meshPresets(from models: [ModelInfo]) -> [Model3DModelPreset] {
        let known = Set(Model3DModelPreset.all.map(\.repo))
        return localIds(in: models, excluding: known).compactMap { meshPreset(for: $0, from: models) }
    }
}

/// A preset that can stand in for a user-added checkpoint of its family:
/// same knobs and capability declarations, its own registry id — which is
/// also the repo, since a discovered id IS the on-disk `<org>/<name>` dir
/// every resolver reads.
protocol CustomizableMediaPreset {
    var id: String { get set }
    var name: String { get set }
    var repo: String { get set }
}

extension CustomizableMediaPreset {
    func asCustom(id newId: String) -> Self {
        var c = self
        c.id = newId
        c.name = newId
        c.repo = newId
        return c
    }
}

extension ImageModelPreset: CustomizableMediaPreset {}
extension VideoModelPreset: CustomizableMediaPreset {}
extension AudioModelPreset: CustomizableMediaPreset {}
extension MusicModelPreset: CustomizableMediaPreset {}
extension SoundModelPreset: CustomizableMediaPreset {}
extension Model3DModelPreset: CustomizableMediaPreset {}

// The old pickers' "On This Mac" Section (`CustomModelPickerRows`) retired
// with them — `MediaModelChooser` draws that section itself from the
// `onThisMac` list every pane passes it.
