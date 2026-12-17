import Foundation
import SwiftUI

/// Shared types for the image/video generation pipeline.
///
/// Models are trained at fixed resolution buckets and have an opinionated
/// step-count sweet spot per "speed vs. quality" tradeoff. The UI exposes a
/// Quality picker (Fast / Good / Quality / Super Quality) plus a model-
/// specific resolution dropdown. Anything more granular lives behind the
/// Advanced disclosure.

// MARK: - Quality preset

/// Industry-standard tier names. Each model defines its own concrete step
/// count per tier, so a "Fast" on FLUX.2-klein doesn't mean the same as "Fast"
/// on FLUX.2-dev. CFG (`guidance_scale`/negative prompt) is a real knob only
/// on the undistilled "base" klein checkpoint (`ImageModelPreset.supportsGuidance`)
/// — the distilled presets have guidance baked into the weights, so the field
/// stays hidden there rather than showing a control that does nothing.
enum QualityPreset: String, CaseIterable, Identifiable, Codable {
    case fast = "Fast"
    case good = "Good"
    case quality = "Quality"
    case superQuality = "Super Quality"

    var id: String { rawValue }
    var label: String { rawValue }
}

// MARK: - Resolution buckets

/// Resolutions the model was trained on. Picking off-grid values usually
/// works on FLUX/LTX but produces visible artefacts, so we pin the picker
/// to known-good buckets and let users override via Advanced.
struct ResolutionOption: Hashable, Identifiable {
    let width: Int
    let height: Int
    let label: String   // e.g. "1024 × 1024 (square)"
    /// How the shape is NAMED, not computed: 704 x 448 reduces to 11:7 and
    /// everybody calls it 14:9. Optional because only the video pane groups
    /// and re-labels its rows; elsewhere `label` is the whole answer.
    var ratio: String? = nil
    /// What the row costs, in the words the label already used ("fastest",
    /// "recommended", "2.9x slower").
    var note: String? = nil

    var id: String { "\(width)x\(height)" }

    /// Landscape, square or portrait. The video pane's Presets menu groups by
    /// it, so the orientation never has to be repeated in every row's text.
    enum Orientation { case landscape, square, portrait }
    var orientation: Orientation {
        if width == height { return .square }
        return width > height ? .landscape : .portrait
    }

    /// Sentinel: send NO `size`, so the server keeps the reference image's own
    /// resolution (the edit pipeline's `max_size = source size` default). An
    /// editor that returns a different shape than it was given is wrong by
    /// default; a fixed bucket is the override, not the other way round.
    static let matchSource = ResolutionOption(width: 0, height: 0, label: "Match source (keep the original size)")

    var isMatchSource: Bool { width == 0 && height == 0 }

    /// Sentinel: the menu row that reveals the width/height fields. Carries no
    /// size of its own — the pane holds the typed values, because they must
    /// survive a preset switch the way the reference lists do.
    static let custom = ResolutionOption(width: -1, height: -1, label: "Custom…")

    var isCustom: Bool { width == -1 && height == -1 }
}

// MARK: - Custom resolution

/// The resolution grid a backend actually samples on.
///
/// This MIRRORS `clampFluxDim` / `clampKreaDim` in `src/host/media_jobs/gen.zig` — the server
/// stays the authority and rewrites anything off-grid regardless of what the
/// app sends. The mirror exists so the pane can say what will happen BEFORE
/// the request, instead of the user reading a size back off a finished image.
/// Documented duplication in the `isMediaModelType` / `modalityFromType`
/// mould; `CustomResolutionTests` is what keeps the two from drifting.
struct ResolutionGrid: Hashable {
    /// Image backends REWRITE an off-grid size up, so the pane rounds up too
    /// or its hint names a size the server does not generate. Video backends
    /// REFUSE an off-grid canvas, so the pane's snap is the one that counts,
    /// and nearest is the one a user can predict.
    enum Rounding: Hashable { case up, nearest }

    /// Every dimension must be a multiple of this.
    let alignment: Int
    let minDim: Int
    let maxDim: Int
    var rounding: Rounding = .up

    func snap(_ v: Int) -> Int {
        guard v > 0 else { return minDim }
        switch rounding {
        case .up:      return ((v + alignment - 1) / alignment) * alignment
        case .nearest: return ((v + alignment / 2) / alignment) * alignment
        }
    }

    /// Classify a typed size. In-range-but-off-grid is a CORRECTION (the model
    /// can nearly do it, so do it and say so); out-of-range is a REFUSAL, since
    /// silently clamping 4000 to 1536 hands back a picture a third of the
    /// requested size with nothing explaining why.
    func resolve(width: Int, height: Int) -> CustomResolution {
        for v in [width, height] where v <= 0 {
            return .invalid(message: L10n.text("Width and height must be whole numbers above zero."))
        }
        for v in [width, height] where v < minDim || v > maxDim {
            return .invalid(message: L10n.formatUngrouped("This model samples between %lld and %lld px per side. %lld is outside that.", minDim, maxDim, v))
        }
        let w = snap(width), h = snap(height)
        guard w != width || h != height else { return .ok(width: width, height: height) }
        return .corrected(width: w, height: h,
                          note: L10n.formatUngrouped("Rounded to %lld × %lld — this model samples in steps of %lld px.", w, h, alignment))
    }
}

/// What the pane does with a typed size.
enum CustomResolution: Equatable {
    /// Already on the grid — send it as typed.
    case ok(width: Int, height: Int)
    /// Nudged onto the grid. `note` is the small hint shown under the fields.
    case corrected(width: Int, height: Int, note: String)
    /// Cannot be honored at all; Generate stays disabled and `message` says why.
    case invalid(message: String)

    /// The size to actually send, or nil when there is nothing to send.
    var size: (width: Int, height: Int)? {
        switch self {
        case let .ok(w, h), let .corrected(w, h, _): return (w, h)
        case .invalid: return nil
        }
    }

    var isValid: Bool { size != nil }

    /// The line shown under the fields — nil when there is nothing to say.
    var hint: String? {
        switch self {
        case .ok: return nil
        case let .corrected(_, _, note): return note
        case let .invalid(message): return message
        }
    }
}

// MARK: - Image presets

/// mflux variant — picks the model class and `ModelConfig` factory the
/// Python script will use. Both run on MLX with native 4/8-bit quantization.
enum FluxVariant: String, Hashable, Codable {
    case flux2Klein4B     // FLUX.2-klein 4B params — uses Flux2Klein, ModelConfig.flux2_klein_4b()
    case flux2Klein9B     // FLUX.2-klein 9B params — uses Flux2Klein, ModelConfig.flux2_klein_9b()
    case flux2Klein9BBase // FLUX.2-klein-base 9B — same DiT geometry as flux2Klein9B, UNDISTILLED:
                          // real CFG (guidance_scale + negative prompt) over 30-50 steps instead
                          // of the 4-step guidance-baked-in distilled schedule.
    case krea2Turbo       // Krea-2-Turbo single-stream MMDiT — served by the krea image backend
    case krea2Raw         // Krea 2 Raw — Turbo's undistilled base, same backend: real CFG over ~52 steps
    case mageFlowTurbo    // Microsoft Mage-Flow-Turbo double-stream flow DiT — served by the mage_flow backend
    case mageFlowEditTurbo // Microsoft Mage-Flow-Edit-Turbo — same arch, edit-trained; multi-reference in-context editor
    case qwenImage21      // Qwen-Image-2.1 block-causal DiT — served by the qwen_image backend; undistilled (40 steps, optional real CFG)
    case qwenImage21Turbo // Qwen-Image-2.1-Turbo — same backend; its pack's 8-sigma grid sets the steps server-side
    case mossImage        // OpenMOSS MOSS-Image 5B single-stream DiT — served by the moss_image backend; undistilled (50 steps, CFG 3)
    case minimaxH3Image   // MiniMax-H3-Image — H3's DiT as a six-step PDD student, served by the minimax_h3_image backend
    case mingImage        // inclusionAI Ming-Image — MoE MLLM + 6B DiT, RGBA output, served by the ming_image plugin
}

struct ImageQualitySettings: Hashable {
    let steps: Int
}

struct ImageModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    let variant: FluxVariant
    /// `ModelConfig` factory name — sets the model architecture (e.g.
    /// "schnell", "dev", "flux2_klein_4b"). Weights themselves are loaded
    /// from `repo`; the architecture must match what's stored there.
    let configName: String
    /// Pre-quantized mflux-format HuggingFace mirror. Required and
    /// non-gated — every preset ships with one we've verified is open.
    /// Loaded via `snapshot_download` + `model_path`, so weights download
    /// directly with no HF login or license-accept step.
    var repo: String
    let approxDownloadGB: Int
    let approxRAMGB: Int
    let resolutions: [ResolutionOption]
    let defaultResolution: ResolutionOption
    let qualityProfiles: [QualityPreset: ImageQualitySettings]
    let defaultQuality: QualityPreset
    /// Plain-English explanation shown under the model in the Media pane.
    let description: String

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    func settings(_ quality: QualityPreset) -> ImageQualitySettings {
        qualityProfiles[quality] ?? qualityProfiles[defaultQuality]!
    }

    // FLUX is trained at ~1 MP across a stable bucket of aspect ratios.
    // The architecture is shared across versions, so the bucket is too.
    private static let fluxResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square)"),
        // The server has always taken this (`clampFluxDim` accepts any multiple
        // of 32 from 256 up) — it was a missing menu row, not a missing
        // capability. Below the ~1MP trained scale, so quality falls off; it is
        // here for speed and for Macs that cannot hold a 1024² working set.
        .init(width: 512,  height: 512,  label: "512 × 512 (fast, low RAM)"),
        .init(width: 1152, height: 896,  label: "1152 × 896 (landscape 4:3)"),
        .init(width: 896,  height: 1152, label: "896 × 1152 (portrait 3:4)"),
        .init(width: 1216, height: 832,  label: "1216 × 832 (landscape 3:2)"),
        .init(width: 832,  height: 1216, label: "832 × 1216 (portrait 2:3)"),
        .init(width: 1344, height: 768,  label: "1344 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (portrait 9:16)"),
        .init(width: 1536, height: 640,  label: "1536 × 640 (cinematic)"),
    ]

    /// FLUX.2-klein 4B 4-bit. Smallest footprint, fastest download.
    static let flux2Klein4B_Q4 = ImageModelPreset(
        id: "mflux/flux2-klein-4b-q4",
        name: "FLUX.2-klein 4B 4-bit (~5 GB)",
        variant: .flux2Klein4B,
        configName: "flux2_klein_4b",
        repo: "Runpod/FLUX.2-klein-4B-mflux-4bit",
        approxDownloadGB: 5,
        approxRAMGB: 8,
        resolutions: fluxResolutions,
        defaultResolution: fluxResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 4),
            .good:         .init(steps: 8),
            .quality:      .init(steps: 12),
            .superQuality: .init(steps: 20),
        ],
        defaultQuality: .good,
        description: "A fast, lightweight image generator — great for everyday text-to-image and quick edits without a huge download."
    )

    /// FLUX.2-klein 9B 4-bit. Same architecture as the 4B — the whole delta is
    /// six numbers (8 double / 24 single blocks, 32 heads, wider joint dim, and
    /// a Qwen3-8B text encoder instead of the 4B's), which the engine reads off
    /// the checkpoint rather than assuming. Twice the download for a
    /// meaningfully stronger model at the same 4-step-ish schedule.
    ///
    /// `mlx-community/flux2-klein-9b-4bit` is the only MLX conversion of it and
    /// ships NO root config.json — hence its own bundle markers, and the
    /// server-side weight-name fingerprint that makes the dir discoverable.
    static let flux2Klein9B_Q4 = ImageModelPreset(
        id: "mflux/flux2-klein-9b-q4",
        name: "FLUX.2-klein 9B 4-bit (~10 GB)",
        variant: .flux2Klein9B,
        configName: "flux2_klein_9b",
        repo: "mlx-community/flux2-klein-9b-4bit",
        approxDownloadGB: 10,
        approxRAMGB: 16,
        resolutions: fluxResolutions,
        defaultResolution: fluxResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 4),
            .good:         .init(steps: 8),
            .quality:      .init(steps: 12),
            .superQuality: .init(steps: 20),
        ],
        defaultQuality: .good,
        description: "The bigger FLUX.2-klein — stronger prompt following and detail than the 4B, with the same fast schedule and the same instruction editing. Twice the download and memory."
    )

    /// FLUX.2-klein-base 9B 4-bit — the UNDISTILLED checkpoint distillation
    /// started from. Same DiT geometry as `flux2Klein9B_Q4` (the engine reads
    /// it off the checkpoint), so it shares that preset's resolution grid and
    /// editing capability; the whole difference is the training regime: no
    /// guidance baked into the weights, so it needs real classifier-free
    /// guidance (`supportsGuidance`) and many more steps — 30-50 rather than
    /// klein's 4-step schedule — but rewards it with more creative,
    /// prompt-varied output than the distilled model's narrower distribution.
    ///
    /// No official MLX conversion exists yet; `AITRADER/FLUX2-klein-base-9B-mlx-4bit`
    /// is the only one published (an mflux repack of
    /// `black-forest-labs/FLUX.2-klein-base-9B`), same configless weight-subdir
    /// layout as the distilled 9B.
    static let flux2Klein9BBase_Q4 = ImageModelPreset(
        id: "mflux/flux2-klein-9b-base-q4",
        name: "FLUX.2-klein 9B Base 4-bit (~10 GB)",
        variant: .flux2Klein9BBase,
        configName: "flux2_klein_9b",
        repo: "AITRADER/FLUX2-klein-base-9B-mlx-4bit",
        approxDownloadGB: 10,
        approxRAMGB: 16,
        resolutions: fluxResolutions,
        defaultResolution: fluxResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 20),
            .good:         .init(steps: 30),
            .quality:      .init(steps: 40),
            .superQuality: .init(steps: 50),
        ],
        defaultQuality: .good,
        description: "The undistilled FLUX.2-klein 9B — more creative and varied than the fast distilled model, at the cost of many more steps (30+) and real guidance/negative-prompt control."
    )

    // Krea-2-Turbo accepts any multiple of 16 in [256, 2048]; offer a few
    // common buckets (the server resolves/clamps anything off-grid).
    private static let kreaResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square)"),
        .init(width: 768,  height: 768,  label: "768 × 768 (square, fast)"),
        .init(width: 512,  height: 512,  label: "512 × 512 (fast, low RAM)"),
        .init(width: 1024, height: 1536, label: "1024 × 1536 (portrait 2:3)"),
        .init(width: 1536, height: 1024, label: "1536 × 1024 (landscape 3:2)"),
        .init(width: 1344, height: 768,  label: "1344 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (portrait 9:16)"),
    ]

    /// Krea-2-Turbo — single-download mlx-serve bundle (transformer mixed-4/8 +
    /// 8-bit Qwen3-VL encoder + Qwen-Image VAE + tokenizer). Distilled Turbo:
    /// 8-step flow-matching, no CFG. Served by the native `krea` image backend
    /// (auto-detected from `config.json` `model_type`).
    ///
    /// NOTE: `repo` must point at the PUBLIC bundle you upload. Defaulted to the
    /// `ddalcu` namespace — change it to wherever you publish.
    static let krea2Turbo = ImageModelPreset(
        id: "krea/krea-2-turbo-mlx-serve",
        name: "Krea 2 Turbo mixed-4/8 (~15 GB)",
        variant: .krea2Turbo,
        configName: "krea2_turbo",
        repo: "ddalcu/Krea-2-Turbo-MLX-Serve-mixed-4-8",
        approxDownloadGB: 15,
        approxRAMGB: 24,
        resolutions: kreaResolutions,
        defaultResolution: kreaResolutions[0],
        qualityProfiles: [
            // Distilled Turbo: steps beyond ~8 add little.
            .fast:         .init(steps: 6),
            .good:         .init(steps: 8),
            .quality:      .init(steps: 12),
            .superQuality: .init(steps: 16),
        ],
        defaultQuality: .good,
        description: "A larger, high-fidelity image model tuned for photorealistic results in just a few steps — best when quality matters more than download size."
    )

    /// Krea 2 Raw — the undistilled base Turbo was distilled from, on the same backend
    /// (config `krea2_raw`): real classifier-free guidance (`supportsGuidance`, the
    /// server's 4.5 = Krea's own cfg 3.5) over Krea's 52 steps. No mlx-serve pack is
    /// published, so it is not in `all`: a Raw pack on disk rides it as a custom model.
    static let krea2Raw = ImageModelPreset(
        id: "krea/krea-2-raw",
        name: "Krea 2 Raw (~36 GB)",
        variant: .krea2Raw,
        configName: "krea2_raw",
        repo: "krea/Krea-2-Raw",
        approxDownloadGB: 36,
        approxRAMGB: 40,
        resolutions: kreaResolutions,
        defaultResolution: kreaResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 28),
            .good:         .init(steps: 52),
            .quality:      .init(steps: 64),
            .superQuality: .init(steps: 80),
        ],
        defaultQuality: .good,
        description: "Krea 2's undistilled base — more varied than Turbo, with real guidance and negative prompts, at many more steps."
    )

    /// Mage-Flow is genuinely native-resolution: the model card claims 512-2048
    /// on ANY aspect ratio, "including extreme 4:1", and that holds — measured
    /// on an M-series Mac, cost tracks MEGAPIXELS only, not shape (1024², 2048×512
    /// and 512×2048 all land within a few hundred ms of each other at 4 steps).
    /// So the menu goes all the way to 2048 and includes the panoramas; the time
    /// hints are measured, since 2048² costs ~8× a 1024².
    private static let mageFlowResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square) · ~6s"),
        .init(width: 768,  height: 768,  label: "768 × 768 (square, fast)"),
        .init(width: 512,  height: 512,  label: "512 × 512 (fastest) · ~3s"),
        .init(width: 1024, height: 1536, label: "1024 × 1536 (portrait 2:3)"),
        .init(width: 1536, height: 1024, label: "1536 × 1024 (landscape 3:2) · ~13s"),
        .init(width: 1344, height: 768,  label: "1344 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (portrait 9:16)"),
        .init(width: 2048, height: 1152, label: "2048 × 1152 (16:9, large)"),
        .init(width: 2048, height: 2048, label: "2048 × 2048 (max) · ~50s"),
        .init(width: 2048, height: 512,  label: "2048 × 512 (panorama 4:1)"),
        .init(width: 512,  height: 2048, label: "512 × 2048 (tall 1:4)"),
    ]

    /// Mage-Flow-Turbo — the official MIT diffusers repo (no login / license
    /// step; Microsoft renamed the org to `mage-flow-community`, old
    /// `microsoft/` dirs on disk keep working — nothing keys on the org).
    /// Native double-stream flow DiT + Qwen3-VL text encoder + DiCo VAE,
    /// served by the native `mage_flow` backend (auto-detected from
    /// `model_index.json`, not `config.json`). Distilled Turbo: 4-step flow
    /// matching, guidance 1.0 (no CFG). Runs bf16 (DiT+encoder) + f32 VAE.
    static let mageFlowTurbo = ImageModelPreset(
        id: "mage-flow-community/mage-flow-turbo",
        name: "Mage-Flow Turbo (~17 GB)",
        variant: .mageFlowTurbo,
        configName: "mage_flow",
        repo: "mage-flow-community/Mage-Flow-Turbo",
        approxDownloadGB: 17,
        approxRAMGB: 16,
        resolutions: mageFlowResolutions,
        defaultResolution: mageFlowResolutions[0],
        qualityProfiles: [
            // Distillation-fixed at 4 steps (`stepsAreFixed`), so every tier is
            // 4: measured, 8 steps costs 2× and 12 costs 4× for a DIFFERENT
            // image, not a better one. The quality picker hides for this preset.
            .fast:         .init(steps: 4),
            .good:         .init(steps: 4),
            .quality:      .init(steps: 4),
            .superQuality: .init(steps: 4),
        ],
        defaultQuality: .good,
        description: "Microsoft's native-resolution image model — crisp, photorealistic results in just 4 steps, at any size from 512 to 2048 and any aspect ratio. Open (MIT) with no login or license step."
    )

    /// Microsoft Mage-Flow-Edit-Turbo — same architecture as Turbo, but
    /// edit-trained: a multi-reference in-context editor (change / compose from
    /// one or more reference images + a text instruction). Distilled 4-step,
    /// guidance 1.0. Same MIT diffusers layout (`model_index.json`), served by
    /// the `mage_flow` backend (the Edit weights light up `supportsEdit`).
    static let mageFlowEditTurbo = ImageModelPreset(
        id: "mage-flow-community/mage-flow-edit-turbo",
        name: "Mage-Flow Edit Turbo (~17 GB)",
        variant: .mageFlowEditTurbo,
        configName: "mage_flow",
        repo: "mage-flow-community/Mage-Flow-Edit-Turbo",
        approxDownloadGB: 17,
        approxRAMGB: 16,
        resolutions: mageFlowResolutions,
        defaultResolution: mageFlowResolutions[0],
        qualityProfiles: [
            // Same distillation-fixed 4 steps as Turbo.
            .fast:         .init(steps: 4),
            .good:         .init(steps: 4),
            .quality:      .init(steps: 4),
            .superQuality: .init(steps: 4),
        ],
        defaultQuality: .good,
        description: "Microsoft's native-resolution image EDITOR — change or compose images from one or more references plus a text instruction, in just 4 steps. Keeps the source's own resolution by default. Open (MIT)."
    )

    /// Our 8-bit mirrors of the two Mage-Flow releases: same architecture, same
    /// 4-step schedule, roughly half the download and half the resident weights.
    /// They reuse the bf16 sibling's `variant` because quantization changes the
    /// checkpoint, not the capability set — the engine's `MfLinear` picks
    /// dense-vs-quantized per tensor at load, so nothing else has to know.
    static let mageFlowTurbo8bit = ImageModelPreset(
        id: "ddalcu/mage-flow-turbo-8bit",
        name: "Mage-Flow Turbo 8-bit (~9 GB)",
        variant: .mageFlowTurbo,
        configName: "mage_flow",
        repo: "ddalcu/Mage-Flow-Turbo-MLX-Serve-8bit",
        approxDownloadGB: 9,
        approxRAMGB: 10,
        resolutions: mageFlowResolutions,
        defaultResolution: mageFlowResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 4),
            .good:         .init(steps: 4),
            .quality:      .init(steps: 4),
            .superQuality: .init(steps: 4),
        ],
        defaultQuality: .good,
        description: "Microsoft's native-resolution image model, quantized to 8-bit — the same crisp 4-step results at half the download and memory. Open (MIT) with no login or license step."
    )

    /// 8-bit mirror of the editor. The repo name keeps "Mage-Flow-Edit" because
    /// the engine gates edit capability on the DIRECTORY NAME (`dirIsEdit`), and
    /// the download dir is the repo id.
    static let mageFlowEditTurbo8bit = ImageModelPreset(
        id: "ddalcu/mage-flow-edit-turbo-8bit",
        name: "Mage-Flow Edit Turbo 8-bit (~10 GB)",
        variant: .mageFlowEditTurbo,
        configName: "mage_flow",
        repo: "ddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit",
        approxDownloadGB: 10,
        approxRAMGB: 11,
        resolutions: mageFlowResolutions,
        defaultResolution: mageFlowResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 4),
            .good:         .init(steps: 4),
            .quality:      .init(steps: 4),
            .superQuality: .init(steps: 4),
        ],
        defaultQuality: .good,
        description: "Microsoft's native-resolution image EDITOR, quantized to 8-bit — change or compose from one or more references in 4 steps, at half the download and memory. Open (MIT)."
    )

    /// Qwen-Image-2.1's card recommends about 4 MP; the server caps a side at
    /// 2048, so the 1 MP shapes come again at that cap, where small text gets
    /// the pixels it needs. 1 MP stays the default: a 2048 run costs several
    /// times as long.
    private static let qwenImageResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square)"),
        .init(width: 768,  height: 768,  label: "768 × 768 (square, fast)"),
        .init(width: 512,  height: 512,  label: "512 × 512 (fastest)"),
        .init(width: 832,  height: 1248, label: "832 × 1248 (portrait 2:3)"),
        .init(width: 1248, height: 832,  label: "1248 × 832 (landscape 3:2)"),
        .init(width: 1344, height: 768,  label: "1344 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (portrait 9:16)"),
        .init(width: 2048, height: 2048, label: "2048 × 2048 (square, finest text)"),
        .init(width: 1360, height: 2048, label: "1360 × 2048 (portrait 2:3, finest text)"),
        .init(width: 2048, height: 1360, label: "2048 × 1360 (landscape 3:2, finest text)"),
        .init(width: 2048, height: 1152, label: "2048 × 1152 (landscape 16:9, finest text)"),
        .init(width: 1152, height: 2048, label: "1152 × 2048 (portrait 9:16, finest text)"),
    ]

    private static let qwenImageQuality: [QualityPreset: ImageQualitySettings] = [
        .fast:         .init(steps: 20),
        .good:         .init(steps: 30),
        .quality:      .init(steps: 40),
        .superQuality: .init(steps: 50),
    ]

    /// Qwen-Image-2.1, DiT + text encoder 8-bit (`tests/convert_qwen_image21_weights.py
    /// --preset 32gb`). On a 32 GB Mac the server stages the text encoder per
    /// request, so the resident set is the DiT + VAE.
    static let qwenImage21_8bit = ImageModelPreset(
        id: "ddalcu/qwen-image-2.1-8bit",
        name: "Qwen-Image 2.1 8-bit (~18 GB)",
        variant: .qwenImage21,
        configName: "qwen_image21",
        repo: "ddalcu/Qwen-Image-2.1-MLX-Serve-8bit",
        approxDownloadGB: 18,
        approxRAMGB: 22,
        resolutions: qwenImageResolutions,
        defaultResolution: qwenImageResolutions[0],
        qualityProfiles: qwenImageQuality,
        defaultQuality: .quality,
        description: "Alibaba's second-generation image model — strong prompt understanding and in-image text, in English and Chinese. Undistilled: 40 steps by default, so it is slower than the Turbo models. Open (Apache-2.0)."
    )

    /// The 4-bit pack (`--preset 16gb`) for 16 GB Macs.
    static let qwenImage21_4bit = ImageModelPreset(
        id: "ddalcu/qwen-image-2.1-4bit",
        name: "Qwen-Image 2.1 4-bit (~10 GB)",
        variant: .qwenImage21,
        configName: "qwen_image21",
        repo: "ddalcu/Qwen-Image-2.1-MLX-Serve-4bit",
        approxDownloadGB: 10,
        approxRAMGB: 12,
        resolutions: qwenImageResolutions,
        defaultResolution: qwenImageResolutions[0],
        qualityProfiles: qwenImageQuality,
        defaultQuality: .quality,
        description: "Qwen-Image 2.1 quantized to 4-bit for smaller Macs — the same 40-step model at about half the memory, with some loss of fine detail. Open (Apache-2.0)."
    )

    /// The checkpoint's own 8-step sampling grid (`sample_sigmas`) decides
    /// every tier: the server runs it whatever `steps` says.
    private static let qwenImageTurboQuality: [QualityPreset: ImageQualitySettings] = [
        .fast:         .init(steps: 8),
        .good:         .init(steps: 8),
        .quality:      .init(steps: 8),
        .superQuality: .init(steps: 8),
    ]

    /// Qwen-Image-2.1-Turbo, same `--preset 32gb` recipe as the base pack.
    static let qwenImage21Turbo_8bit = ImageModelPreset(
        id: "ddalcu/qwen-image-2.1-turbo-8bit",
        name: "Qwen-Image 2.1 Turbo 8-bit (~18 GB)",
        variant: .qwenImage21Turbo,
        configName: "qwen_image21",
        repo: "ddalcu/Qwen-Image-2.1-Turbo-MLX-Serve-8bit",
        approxDownloadGB: 18,
        approxRAMGB: 22,
        resolutions: qwenImageResolutions,
        defaultResolution: qwenImageResolutions[0],
        qualityProfiles: qwenImageTurboQuality,
        defaultQuality: .good,
        description: "Qwen-Image 2.1 distilled to 8 steps — the same strong prompt understanding and in-image text, in English and Chinese, in 8 steps instead of 40. Qwen Research License (non-commercial)."
    )

    /// The 4-bit Turbo pack (`--preset 16gb`) for 16 GB Macs.
    static let qwenImage21Turbo_4bit = ImageModelPreset(
        id: "ddalcu/qwen-image-2.1-turbo-4bit",
        name: "Qwen-Image 2.1 Turbo 4-bit (~11 GB)",
        variant: .qwenImage21Turbo,
        configName: "qwen_image21",
        repo: "ddalcu/Qwen-Image-2.1-Turbo-MLX-Serve-4bit",
        approxDownloadGB: 11,
        approxRAMGB: 13,
        resolutions: qwenImageResolutions,
        defaultResolution: qwenImageResolutions[0],
        qualityProfiles: qwenImageTurboQuality,
        defaultQuality: .good,
        description: "Qwen-Image 2.1 Turbo quantized to 4-bit for smaller Macs — 8 steps at about half the memory, with some loss of fine detail. Qwen Research License (non-commercial)."
    )

    /// MOSS-Image's card recommends 1, 1.5 or 2 MP at any aspect, multiples
    /// of 16 (its Gradio grid: `gradio_presets.fit_size`).
    private static let mossImageResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square)"),
        .init(width: 1248, height: 1248, label: "1248 × 1248 (square, 1.5 MP)"),
        .init(width: 1456, height: 1456, label: "1456 × 1456 (square, 2 MP)"),
        .init(width: 832,  height: 1248, label: "832 × 1248 (portrait 2:3)"),
        .init(width: 1248, height: 832,  label: "1248 × 832 (landscape 3:2)"),
        .init(width: 1360, height: 768,  label: "1360 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1360, label: "768 × 1360 (portrait 9:16)"),
        .init(width: 1936, height: 1088, label: "1936 × 1088 (landscape 16:9, 2 MP)"),
        .init(width: 1088, height: 1936, label: "1088 × 1936 (portrait 9:16, 2 MP)"),
        .init(width: 512,  height: 512,  label: "512 × 512 (fastest)"),
    ]

    private static let mossImageQuality: [QualityPreset: ImageQualitySettings] = [
        .fast:         .init(steps: 20),
        .good:         .init(steps: 30),
        .quality:      .init(steps: 40),
        .superQuality: .init(steps: 50),
    ]

    /// MOSS-Image SFT, 8-bit (`tests/convert_moss_image_weights.py`): the DiT
    /// blocks and the text encoder quantized, renders matching bf16 at the same seed.
    static let mossImageSFT_8bit = ImageModelPreset(
        id: "ddalcu/moss-image-sft-8bit",
        name: "MOSS-Image SFT 8-bit (~15 GB)",
        variant: .mossImage,
        configName: "moss_image",
        repo: "ddalcu/MOSS-Image-SFT-MLX-Serve-8bit",
        approxDownloadGB: 15,
        approxRAMGB: 21,
        resolutions: mossImageResolutions,
        defaultResolution: mossImageResolutions[0],
        qualityProfiles: mossImageQuality,
        defaultQuality: .superQuality,
        description: "MOSS-Image quantized to 8-bit for smaller Macs: the same 50-step model at about half the memory, with renders matching bf16. Open (Apache-2.0)."
    )

    /// OpenMOSS MOSS-Image SFT, bf16 (the mlx-community mirror of the release's
    /// diffusers tree). The Qwen3.5-9B text encoder stays resident beside the
    /// 5B DiT.
    static let mossImageSFT_bf16 = ImageModelPreset(
        id: "mlx-community/moss-image-sft-bf16",
        name: "MOSS-Image SFT bf16 (~27 GB)",
        variant: .mossImage,
        configName: "moss_image",
        repo: "mlx-community/MOSS-Image-SFT-bf16",
        approxDownloadGB: 27,
        approxRAMGB: 33,
        resolutions: mossImageResolutions,
        defaultResolution: mossImageResolutions[0],
        qualityProfiles: mossImageQuality,
        defaultQuality: .superQuality,
        description: "OpenMOSS's 5B image model — long prompts, tag lists or a JSON layout that places each object and line of text, with in-image text in English and Chinese. Undistilled: 50 steps with guidance, so it is slow. Open (Apache-2.0)."
    )

    /// Exact entries of the release's aspect buckets (the server snaps any other size to the nearest one).
    private static let mingImageResolutions: [ResolutionOption] = [
        .init(width: 1024, height: 1024, label: "1024 × 1024 (square)"),
        .init(width: 1216, height: 832,  label: "1216 × 832 (landscape 3:2)"),
        .init(width: 832,  height: 1216, label: "832 × 1216 (portrait 2:3)"),
        .init(width: 1344, height: 768,  label: "1344 × 768 (landscape 16:9)"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (portrait 9:16)"),
        .init(width: 2048, height: 2048, label: "2048 × 2048 (square, 4 MP)"),
        .init(width: 2560, height: 1440, label: "2560 × 1440 (landscape 16:9, 4 MP)"),
        .init(width: 1440, height: 2560, label: "1440 × 2560 (portrait 9:16, 4 MP)"),
    ]

    /// Ming-Image-0.2-Design, 8-bit (`tests/convert_ming_image_weights.py`): 25 GB resident, 7 s at 1024² and
    /// 40 s at 2048² on an M5 Ultra, renders matching bf16 at the same seed.
    static let mingImage_8bit = ImageModelPreset(
        id: "ddalcu/ming-image-0.2-design-8bit",
        name: "Ming-Image 0.2 Design 8-bit (~29 GB)",
        variant: .mingImage,
        configName: "ming_image",
        repo: "ddalcu/Ming-Image-0.2-Design-MLX-Serve-8bit",
        approxDownloadGB: 29,
        approxRAMGB: 29,
        resolutions: mingImageResolutions,
        defaultResolution: mingImageResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 8),
            .good:         .init(steps: 12),
            .quality:      .init(steps: 20),
            .superQuality: .init(steps: 30),
        ],
        defaultQuality: .good,
        description: "inclusionAI's design model — photographs, posters, product shots and text-heavy layouts as PNGs with real transparency, and instruction edits of a picture you give it, in 12 steps. Open (MIT)."
    )

    /// The release's 16 MP sizes and their 4 MP halves. Any side from 16 to 6272 is taken as typed: the server
    /// generates on its own 32-pixel canvas (at least 2048x2048 in area) and resizes back to the request.
    private static let h3ImageResolutions: [ResolutionOption] = [
        .init(width: 2048, height: 2048, label: "2048 × 2048 (square, 4 MP)"),
        .init(width: 4096, height: 4096, label: "4096 × 4096 (square, 16 MP)"),
        .init(width: 2368, height: 1776, label: "2368 × 1776 (landscape 4:3, 4 MP)"),
        .init(width: 1776, height: 2368, label: "1776 × 2368 (portrait 3:4, 4 MP)"),
        .init(width: 2736, height: 1536, label: "2736 × 1536 (landscape 16:9, 4 MP)"),
        .init(width: 1536, height: 2736, label: "1536 × 2736 (portrait 9:16, 4 MP)"),
        .init(width: 4736, height: 3552, label: "4736 × 3552 (landscape 4:3, 16 MP)"),
        .init(width: 3552, height: 4736, label: "3552 × 4736 (portrait 3:4, 16 MP)"),
        .init(width: 5472, height: 3072, label: "5472 × 3072 (landscape 16:9, 16 MP)"),
        .init(width: 3072, height: 5472, label: "3072 × 5472 (portrait 9:16, 16 MP)"),
        .init(width: 6272, height: 2688, label: "6272 × 2688 (cinematic 21:9, 16 MP)"),
    ]

    /// MiniMax-H3-Image, 4-bit (`tests/convert_minimax_h3_weights.py --partition image --bits 4`): 15.9 GB peak
    /// on M1 to M4. The 8-bit pack is published but not listed: it needs a 48 GB Mac for a little more fine detail.
    static let minimaxH3Image_4bit = ImageModelPreset(
        id: "ddalcu/minimax-h3-image-4bit",
        name: "MiniMax-H3-Image 4-bit (~37 GB)",
        variant: .minimaxH3Image,
        configName: "minimax_h3_image",
        repo: "ddalcu/MiniMax-H3-Image-MLX-Serve-4bit",
        approxDownloadGB: 37,
        approxRAMGB: 17,
        resolutions: h3ImageResolutions,
        defaultResolution: h3ImageResolutions[0],
        qualityProfiles: [
            .fast:         .init(steps: 6),
            .good:         .init(steps: 6),
            .quality:      .init(steps: 6),
            .superQuality: .init(steps: 6),
        ],
        defaultQuality: .good,
        description: "MiniMax's H3 image model — photoreal detail and sharp in-image text from 4 to 16 megapixels, and edits that combine up to 16 pictures, in six steps. MiniMax-H3-Image Community License (not for use in the EU, UK, South Korea or the US)."
    )

    /// Catalog ordered cheapest → heaviest. Default (`first`) is FLUX.2-klein
    /// 4B Q4 — smallest download.
    static let all: [ImageModelPreset] = [
        .flux2Klein4B_Q4,                              // 5
        .mageFlowTurbo8bit, .mageFlowEditTurbo8bit,    // 9, 10
        .flux2Klein9B_Q4,                              // 10
        .flux2Klein9BBase_Q4,                          // 10
        .qwenImage21_4bit,                             // 10
        .qwenImage21Turbo_4bit,                        // 11
        .krea2Turbo,                                   // 15
        .mossImageSFT_8bit,                            // 15
        .qwenImage21_8bit,                             // 18
        .qwenImage21Turbo_8bit,                        // 18
        .mossImageSFT_bf16,                            // 27
        .mingImage_8bit,                               // 29
        .minimaxH3Image_4bit,                          // 37
    ]
}

// MARK: - Video presets

/// Pipeline shape — ltx-2-mlx exposes three. One-stage is fastest. Two-stage
/// uses dev transformer + distilled LoRA for ~10× the quality at ~10× the
/// runtime. Two-stage HQ uses a higher-quality stage 1.
enum VideoPipelineMode: String, Hashable, Codable {
    case oneStage      // TI2VidOneStagePipeline,    num_steps configurable
    case twoStage      // TI2VidTwoStagesPipeline,   stage1_steps configurable
    case twoStageHQ    // TI2VidTwoStagesHQPipeline, stage1_steps configurable
}

struct VideoQualitySettings: Hashable {
    let mode: VideoPipelineMode
    /// num_steps for oneStage, stage1_steps for two-stage modes.
    let steps: Int
    /// CFG scale, only used by two-stage modes.
    let cfgScale: Double
    /// Spatial-temporal guidance. Only used by two-stage modes. Official
    /// defaults: 1.0 for twoStage, 0.0 for twoStageHQ.
    let stgScale: Double
    /// Suggested frame count — must satisfy (n-1) % 8 == 0.
    let numFrames: Int
}

/// Which server-side engine arm serves this preset. Explicit rather than
/// sniffed from the id: the download bundle and the request surface both
/// dispatch on it, and a magic-string check in two places is how they drift.
enum VideoBackendKind: String, Hashable {
    case ltx
    case minimaxH3
}

struct VideoModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    var repo: String                          // open HF mirror
    let approxDownloadGB: Int                 // weights only
    let approxFirstRunDownloadGB: Int         // + Gemma text encoder
    let approxRAMGB: Int
    let resolutions: [ResolutionOption]
    let defaultResolution: ResolutionOption
    let fps: Int
    let qualityProfiles: [QualityPreset: VideoQualitySettings]
    let defaultQuality: QualityPreset
    let maxFrames: Int
    let frameOptions: [Int]
    /// Plain-English explanation shown under the model in the Media pane.
    let description: String

    // What the BACKEND can actually do. Declared, never inferred — the pane
    // gates on these instead of assuming every video model is LTX-shaped.
    // Mage-Flow shipped with five dead image controls before its preset started
    // declaring capabilities; these exist so the video pane cannot repeat it.
    // Defaults describe LTX, so existing presets are unchanged.

    /// Which engine arm serves it.
    var backend: VideoBackendKind = .ltx
    /// Runtime LoRA adapters (stacked: several attach at once and their
    /// deltas sum). Every video backend takes them — H3's are the same
    /// `lora_paths`/`lora_scales` fields, resolved against its own module
    /// names, and they stack with the engine-owned Turbo adapter.
    var supportsLoRA: Bool = true
    /// Classifier-free guidance. H3 is CFG-DISTILLED — there is no guidance
    /// pass to scale, so a CFG slider would be a dead control.
    var supportsCFG: Bool = true
    /// One-stage / two-stage / two-stage-HQ pipelines. LTX-only.
    var supportsPipelineModes: Bool = true
    /// Audio-to-video conditioning from an attached clip. H3 GENERATES its
    /// soundtrack jointly with the frames and takes no audio input on FL2VA.
    var supportsAudioInput: Bool = true
    /// Whether the model produces its own soundtrack.
    var generatesAudio: Bool = false
    /// Server-side fast recipe (H3: step cache + attention broadcast, 2.83x
    /// at 768p). DEFAULT-ON server-side; the pane offers a max-quality
    /// opt-out that sends "fast": false.
    var supportsFastRecipe: Bool = false
    /// ref2va reference conditioning (images / videos / audio the generation
    /// follows). Only the REF2VA pack has it — the FL2VA DiT would generate
    /// while ignoring every reference, so the server 400s and the pane hides
    /// the controls AND stops sending the fields.
    var supportsReferences: Bool = false
    /// Engine-owned Turbo distillation LoRA (larryvrh/MiniMax-H3-Turbo-Lora):
    /// 4-step sampling instead of 30, the server's fast recipe off. Needs
    /// `turbo_lora.safetensors` beside the pack's weights — absent, the server
    /// answers a named 400 saying where to get it. FL2VA packs only until the
    /// LoRA has been eyeballed on the REF2VA DiT.
    var supportsTurbo: Bool = false
    /// Chained-window long clips (server `chain_windows`): N windows joined by
    /// fl2va keyframe conditioning, so the REF2VA pack cannot serve it.
    var supportsChainedWindows: Bool = false
    /// Last-frame keyframe conditioning (server `last_frame_image`). The other
    /// half of fl2va — first-LAST frame to video+audio — where the first frame
    /// is the geometry anchor (plain stretch) and the last is a follower
    /// (aspect-preserving center-cover). LTX pins the last LATENT frame the
    /// same way it pins the first (both anchors resized to the canvas). A
    /// reference has no keyframe row to anchor, so on H3 this rides the same
    /// partition complement as Turbo and chaining.
    var supportsLastFrame: Bool = false
    /// A distilled student's trained step count, the only one the server accepts: the pane shows
    /// it as a fact instead of a slider. nil = a range to choose from.
    var fixedSteps: Int? { stepsRange.count == 1 ? stepsRange.lowerBound : nil }
    /// Denoising-step range the Steps slider offers. LTX's is the default; a
    /// backend whose floor is higher declares it, because a slider that goes
    /// somewhere the model does not work is a dead range, not a fast option.
    var stepsRange: ClosedRange<Int> = 4...50
    /// The Steps slider's range for a render. Turbo turns the server's fast recipe off, so a
    /// Turbo step costs a full step: past the distillations' trained range a Turbo render costs
    /// more than the full model's fast 30.
    func stepsRange(turbo: Bool) -> ClosedRange<Int> {
        turbo && supportsTurbo ? 4...8 : stepsRange
    }
    /// One sentence under the Steps slider. Per-backend for the same reason —
    /// LTX's "runs well from ~8" is wrong advice on any other engine.
    var stepsHelp: String = "More steps refine the video further at the cost of speed. ~8 is fast, ~30 is the reference default."
    /// Lowest step count we have a QUALITY verdict on. Below it the model
    /// still runs — the server has no such floor — but it needs a distilled
    /// few-step adapter to look like anything. This is advice, not a gate:
    /// `stepsRange` stays as wide as the server's own acceptance, because a
    /// pane that refuses what the API takes makes its own LoRA slot useless
    /// (#254). 0 = the whole range is tested, so nothing is ever said.
    var testedStepsFloor: Int = 0
    /// What to say below it. The wording is the PRESET's, not the helper's:
    /// which adapter unlocks the low end, and what goes wrong without one, is
    /// a fact about this checkpoint.
    var testedStepsFloorNote: String = ""
    /// Lowest frame count we have a verdict on, same contract as
    /// `testedStepsFloor`. 0 = no advisory.
    var testedFrameFloor: Int = 0
    /// What to say below it, appended to the clip's own length.
    var testedFrameFloorNote: String = ""

    /// Advice under the Steps slider when the user has gone below the tested
    /// floor. `distilled` = a few-step adapter is engaged (the engine-owned
    /// Turbo toggle, or any attached Style LoRA) — that is what the low end is
    /// FOR, so warning there would argue against the setup the user just made.
    func stepsAdvisory(steps: Int, distilled: Bool) -> String? {
        guard testedStepsFloor > 0, steps < testedStepsFloor, !distilled else { return nil }
        return testedStepsFloorNote
    }

    /// Advice under the Frames slider for a clip shorter than the model's own
    /// stated range. Short clips stay OFFERED: the engine generates them, and
    /// a 1-second test is how you find a step count without paying for a
    /// 20-minute render.
    func framesAdvisory(_ frames: Int) -> String? {
        guard testedFrameFloor > 0, frames < testedFrameFloor else { return nil }
        let seconds = Double(frames) / Double(max(1, fps))
        return String(format: "%.1f s — ", seconds) + testedFrameFloorNote
    }
    /// Weights resident DURING sampling, in GB. Distinct from `approxRAMGB`,
    /// which is the staged LOAD peak (`max(TE, DiT) + VAEs`): by the time the
    /// DiT is stepping, the text encoder has been run and freed. Only the H3
    /// memory model reads it; 0 means "not modelled".
    var ditResidentGB: Double = 0
    /// The staged LOAD peak from the pack's actual file sizes, in GiB.
    /// `approxRAMGB` is the rounded-up version of this and drives the coarse
    /// "does this Mac have enough RAM at all" alert, where erring high is free.
    /// The frame model is not that: rounding 22.8 up to 26 costs a 32 GB Mac
    /// the 4-bit pack it exists for. 0 falls back to `approxRAMGB`.
    var stagedPeakGB: Double = 0
    /// One denoising step's cost against the dense H3 step the time model is fitted on (FastH3
    /// Omni's trained sparse attention). Read only by `H3TimeEstimate`.
    var stepCostScale: Double = 1.0
    /// The pack carries its OWN text encoder. LTX 2.3 borrows the shared
    /// `mlx-community/gemma-3-12b-it-4bit` download (also a chat model, so it
    /// is a separate bundle component); 2.5 ships a Lightricks fine-tune of
    /// Gemma-4-12B in its own subdirectory, which the server resolves from
    /// inside the pack rather than from `~/.mlx-serve/models`. Declared,
    /// because it decides the download bundle's SHAPE — a 2.5 pack that also
    /// pulled the shared encoder would fetch 8 GB it never opens, and one
    /// that didn't ship its own would generate against the wrong encoder.
    var shipsOwnTextEncoder: Bool = false
    /// LTX's own DiffVAE decoder (`vae_diffusion_decoder.safetensors`), which
    /// their published clips are decoded with — a small NA diffusion model that
    /// denoises the pixels the plain conv decoder interpolates. DECLARED per
    /// preset, because only the 8-bit pack ships the file: the 4-bit one does
    /// not, and a toggle that always 400s is worse than no toggle. The field is
    /// omitted from the request entirely when this is false.
    var supportsDiffusionDecoder: Bool = false

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    func settings(_ q: QualityPreset) -> VideoQualitySettings {
        qualityProfiles[q] ?? qualityProfiles[defaultQuality]!
    }

    /// The grid this backend samples on. Unlike the image side this is a
    /// FUNCTION, not a property, because LTX's alignment depends on the
    /// PIPELINE: `handleVideo` refuses a non-/32 canvas outright ("width and
    /// height must be multiples of 32"), and a two-stage pipeline denoises at
    /// half the canvas so it demands /64 as its own named 400. Same model, two
    /// grids — a constant could only ever be right for one of them.
    ///
    /// Video is also where this matters most: the image backends silently
    /// rewrite an off-grid size, so a bad guess costs a slightly different
    /// picture. Here it costs the whole generation.
    ///
    /// The ceiling is the largest canvas the preset itself ships; the real
    /// bound past that is memory and time, which `H3Plan`/`H3TimeEstimate` and
    /// the frame ladder already model and surface.
    func resolutionGrid(twoStage: Bool) -> ResolutionGrid {
        let maxDim = resolutions.map { max($0.width, $0.height) }.max() ?? 1024
        switch backend {
        // H3 has no two-stage pipeline at all, and its own fastest canvases
        // (544, 672, 960) are /32 and not /64 — applying LTX's two-stage grid
        // here would refuse the model's own shipped rows.
        // `.nearest`: the video handlers refuse an off-grid canvas, they do
        // not rewrite it, so this snap is the one that counts.
        case .minimaxH3:
            return ResolutionGrid(alignment: 32, minDim: 256, maxDim: maxDim, rounding: .nearest)
        case .ltx:
            return ResolutionGrid(alignment: twoStage ? 64 : 32, minDim: 256, maxDim: maxDim,
                                  rounding: .nearest)
        }
    }

    /// The picker's rows plus the Custom… sentinel, which goes last so the
    /// tuned canvases stay the obvious pick.
    func resolutionOptions() -> [ResolutionOption] { resolutions + [.custom] }

    /// Which prompt FORMAT this model expects — the one chokepoint the pane's
    /// examples, placeholder, hint and tips link all read. Derived from the
    /// capabilities the preset already declares, never sniffed from the id.
    ///
    /// H3 is not prompted in prose: MiniMax's own pipeline expands the user's
    /// request into a labelled document (H3-Context-IR, API-only) before the
    /// DiT ever sees it, and we send the prompt verbatim. The REF2VA pack takes
    /// the six-section full-reference format, the FL2VA packs the three-field
    /// base format. See `H3PromptExamples`.
    var promptFormat: VideoPromptFormat {
        switch backend {
        case .ltx: return .ltx
        case .minimaxH3: return supportsReferences ? .h3Reference : .h3Base
        }
    }

    /// Frame count that COVERS an attached audio clip: the smallest ladder
    /// value ≥ duration×fps, capped at the model's max (a longer clip is
    /// trimmed to the video by the server). nil for a zero/invalid duration.
    func framesCovering(durationSeconds: Double) -> Int? {
        guard durationSeconds > 0, let cap = frameOptions.last else { return nil }
        let needed = Int((durationSeconds * Double(fps)).rounded(.up))
        return frameOptions.first(where: { $0 >= needed }) ?? cap
    }

    /// LTX trained resolutions, every edge divisible by **64**.
    ///
    /// Not cosmetic: the Quality and Super Quality tiers run two-stage
    /// pipelines whose first stage is HALF resolution, and the latent grid is
    /// /32 — so a full-resolution edge that is only /32 leaves stage 1 on a
    /// fractional grid and the server refuses it by name. The list used to
    /// carry 704×480 and 480×704 (and defaulted to one of them), so picking
    /// Quality on a fresh install was an immediate 400.
    ///
    /// 448 replaces 480 as the short edge: it is the nearest /64 value, so the
    /// two landscape/portrait pairs keep their place in the list. Pinned by
    /// `testEveryLtxResolutionSurvivesTheTwoStagePipelines`.
    private static let ltxResolutions: [ResolutionOption] = [
        .init(width: 704,  height: 448, label: "704 × 448 (landscape 14:9) — fastest",
              ratio: "14:9", note: "fastest"),
        .init(width: 448,  height: 704, label: "448 × 704 (portrait 9:14)", ratio: "9:14"),
        .init(width: 768,  height: 512, label: "768 × 512 (landscape 3:2)", ratio: "3:2"),
        .init(width: 512,  height: 768, label: "512 × 768 (portrait 2:3)", ratio: "2:3"),
        .init(width: 1024, height: 576, label: "1024 × 576 (landscape 16:9)", ratio: "16:9"),
        .init(width: 576,  height: 1024, label: "576 × 1024 (portrait 9:16)", ratio: "9:16"),
        .init(width: 1600, height: 896, label: "1600 × 896 (landscape 16:9) — recommended",
              ratio: "16:9", note: "recommended"),
        .init(width: 896,  height: 1600, label: "896 × 1600 (portrait 9:16)", ratio: "9:16"),
        .init(width: 1920, height: 1088, label: "1920 × 1088 (landscape 16:9) — LTX's own canvas, slowest",
              ratio: "16:9", note: "LTX's own canvas, slowest"),
        .init(width: 1088, height: 1920, label: "1088 × 1920 (portrait 9:16) — slowest",
              ratio: "9:16", note: "slowest"),
    ]

    /// Ceiling on ONE generation's raw RGB volume. The server base64s the whole
    /// `frames.rgb` buffer into a single JSON body and the app decodes it in
    /// memory, so both sides hold the volume plus its base64 at once — a
    /// 193-frame 1920×1088 clip is 1.2 GB raw, 1.6 GB encoded, and that is a
    /// hang followed by a death rather than a slow render. 768 MB is twice the
    /// largest volume we already ship (H3's 124f at 1344×768 = 384 MB).
    /// Lifting it is a TRANSPORT change (stream the frames, or mux server-side)
    /// — not a number to raise on its own.
    static let maxFramePayloadBytes = 768 * 1024 * 1024

    /// Frame counts offerable at this canvas: the `8N+1` ladder trimmed to what
    /// one response can carry. Always returns at least the first rung, so the
    /// picker can never render blank.
    func frameOptions(width: Int, height: Int, chainWindows: Int = 1) -> [Int] {
        let fits = frameOptions.filter {
            framePayloadFits(width: width, height: height, numFrames: $0, chainWindows: chainWindows)
        }
        return fits.isEmpty ? Array(frameOptions.prefix(1)) : fits
    }

    /// Frames one request DELIVERS: chained windows join end to end and ride
    /// back in a single response (#283).
    static func deliveredFrames(perWindow: Int, chainWindows: Int) -> Int {
        let w = max(1, chainWindows)
        return perWindow * w - (w - 1)
    }

    /// Does one request's raw RGB fit the transport cap? ONE formula, read by
    /// the length ladder AND by the Generate gate: the ladder alone is a gate
    /// that can be walked around, because raising the window count after
    /// choosing a length shortens the ladder under a value already set.
    func framePayloadFits(width: Int, height: Int, numFrames: Int, chainWindows: Int) -> Bool {
        let perFrame = max(1, width * height * 3)
        return Self.deliveredFrames(perWindow: numFrames, chainWindows: chainWindows)
            <= Self.maxFramePayloadBytes / perFrame
    }

    /// Ceiling for the AUTO-picked default canvas. This is a TIME budget, not a
    /// memory one: the RAM rule below would hand a 64 GB Mac 1920×1088, and the
    /// default tier is the one people press without thinking. 1920×1088 stays
    /// one click away in the picker for finals.
    private static let autoCanvasCapPixels = 1600 * 896

    /// Stage 1 of a two-stage render must itself be a canvas this model would
    /// be asked to fill: the pipeline denoises at HALF the requested size and
    /// upscales, so "Quality" at 768×512 is a 384×256 render — visibly softer
    /// than the one-stage tier sitting above it in the same menu. The smallest
    /// canvas we offer is the floor, which makes 1408×896 the smallest size
    /// where the tier pays for itself (and 1600×896 the first one on the
    /// ladder). nil = no note; the backend without a two-stage tier never
    /// carries one.
    func twoStageCanvasNote(width: Int, height: Int) -> String? {
        guard QualityPreset.allCases.contains(where: { settings($0).mode != .oneStage }) else { return nil }
        guard let smallest = resolutions.map({ $0.width * $0.height }).min() else { return nil }
        let halfArea = (width / 2) * (height / 2)
        guard halfArea < smallest else { return nil }
        // About the RENDER, not the tiers: the pane shows this whenever the
        // request runs two stages, which a clip forces on a one-stage tier too.
        return "Two stages denoise at half this size (\(width / 2) × \(height / 2)) and upscale — "
             + "below 1600 × 896 that can look softer than one stage, not sharper."
    }

    /// Default canvas for THIS Mac. A single static default has to be safe on
    /// the smallest supported machine, which is how a 128 GB Mac ended up
    /// rendering 0.39 MP previews while LTX's own pipeline defaults to 2.09 MP.
    /// Pure function of physical memory (mirrors `RecommendedModelPick`), so it
    /// is testable off-machine: the largest rung that can still hold the
    /// default tier's frame count, capped by `autoCanvasCapPixels`, and the
    /// smallest rung when the model does not comfortably fit at all.
    func recommendedResolution(totalGB: Int) -> ResolutionOption {
        let frames = settings(defaultQuality).numFrames
        let area = { (r: ResolutionOption) in r.width * r.height }
        let fits = resolutions.filter {
            area($0) <= Self.autoCanvasCapPixels
                && RAMChecker.safeFrameCap(model: self, width: $0.width, height: $0.height,
                                           available: totalGB) >= frames
        }
        // Ties are the portrait twin of the same canvas — resolve them by
        // LADDER ORDER (landscape first), never by whichever the sort emitted
        // last, or a fresh install opens in portrait for no stated reason.
        let target = fits.map(area).max() ?? resolutions.map(area).min()
        guard let want = target else { return defaultResolution }
        return resolutions.first { area($0) == want } ?? defaultResolution
    }

    /// LTX-2.3 frame ladder — every valid `8N+1` count from 9 up to
    /// `maxFrames`. 193 is the practical cap (≈8s at 24 fps); beyond that
    /// needs a 64 GB+ Mac. The preset defaults (49, 97) must land on this
    /// ladder or the Frames picker renders blank.
    private static func frameLadder(maxFrames: Int) -> [Int] {
        var values: [Int] = []
        var n = 9
        while n <= maxFrames { values.append(n); n += 8 }
        if !values.contains(maxFrames) { values.append(maxFrames) }
        return values
    }

    static let ltx23Q4: VideoModelPreset = {
        let cap = 193
        return VideoModelPreset(
            id: "dgrauet/ltx-2.3-mlx-q4",
            name: "LTX-Video 2.3 Q4 (with audio, ~26 GB)",
            repo: "dgrauet/ltx-2.3-mlx-q4",
            // Bundle pulls ONLY the 3 safetensors the engine reads (~18 GB) —
            // not the repo's ~50 GB of LoRAs/upscalers/alt transformers — plus
            // the ~8 GB Gemma-3-12B text encoder.
            approxDownloadGB: 18,
            approxFirstRunDownloadGB: 26,
            approxRAMGB: 24,
            resolutions: ltxResolutions,
            defaultResolution: ltxResolutions[0],
            fps: 24,
            qualityProfiles: [
                .fast:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 49),
                // One-stage runs the distilled transformer, whose sigma table
                // is fixed at 8 — the server clamps anything else and logs it,
                // so asking for 12 only made the pane's hint lie.
                .good:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 97),
                .quality:      .init(mode: .twoStage,   steps: 30, cfgScale: 3.0, stgScale: 1.0, numFrames: 97),
                .superQuality: .init(mode: .twoStageHQ, steps: 15, cfgScale: 3.0, stgScale: 0.0, numFrames: 97),
            ],
            defaultQuality: .good,
            maxFrames: cap,
            frameOptions: frameLadder(maxFrames: cap),
            description: "Generates short video clips from a text prompt (and optionally a starting image or audio track), with sound built in. The heaviest model here — it also pulls a Gemma text encoder on first use.",
            supportsLastFrame: true
        )
    }()

    /// LTX-2.5 (August 2026). The DiT is 2.3's key template minus the 96
    /// video-FF biases plus one `keyframes_abs_pos_embedding`, and the
    /// connector, both VAEs, the vocoder and both upscalers re-ship
    /// byte-identical — so every resolution, frame and quality number here is
    /// deliberately 2.3's. What changed is the text encoder: a Lightricks
    /// fine-tune of Gemma-4-12B, shipped INSIDE the pack, which is why this
    /// one pulls nothing extra on first run.
    static let ltx25Q4: VideoModelPreset = {
        let cap = 193
        return VideoModelPreset(
            id: "ddalcu/LTX-2.5-MLX-Serve-4bit",
            name: "LTX-Video 2.5 Q4 (with audio, ~36 GB)",
            repo: "ddalcu/LTX-2.5-MLX-Serve-4bit",
            // Self-contained: the ~6.7 GB encoder is part of the pack, so the
            // first-run figure is the same number rather than +8 GB.
            approxDownloadGB: 36,
            approxFirstRunDownloadGB: 36,
            approxRAMGB: 24,
            resolutions: ltxResolutions,
            defaultResolution: ltxResolutions[0],
            fps: 24,
            qualityProfiles: [
                .fast:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 49),
                // One-stage runs the distilled transformer, whose sigma table
                // is fixed at 8 — the server clamps anything else and logs it,
                // so asking for 12 only made the pane's hint lie.
                .good:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 97),
                .quality:      .init(mode: .twoStage,   steps: 30, cfgScale: 3.0, stgScale: 1.0, numFrames: 97),
                .superQuality: .init(mode: .twoStageHQ, steps: 15, cfgScale: 3.0, stgScale: 0.0, numFrames: 97),
            ],
            defaultQuality: .good,
            maxFrames: cap,
            frameOptions: frameLadder(maxFrames: cap),
            description: "The newest LTX. Generates short video clips with sound from a text prompt, and optionally a starting image or audio track. Ships its own text encoder, so nothing extra downloads on first use.",
            supportsLastFrame: true,
            shipsOwnTextEncoder: true
        )
    }()

    /// LTX-2.5 at 8 bits — the quality pack. Same weights, same recipe, same
    /// files as the 4-bit one; only the DiT/text-encoder width differs.
    ///
    /// Affine 4-bit group-64 injects ~9.9% relative noise into every one of the
    /// 1632 quantized linears (measured off the packs: quantizer step over
    /// per-group weight std); 8 bits is ~0.6%, and the same clip at the same
    /// seed keeps a face, legs and fur the 4-bit render loses. It costs 3.5% of
    /// generation time (measured 175 s vs 169 s, 97f at 768x512 one-stage) — the
    /// DiT is compute-bound at these token counts, so the wider weights are
    /// nearly free. 4-bit stays for Macs that cannot hold this one; every
    /// community LTX int4 pack uses ConvRot/W4A8 rather than plain affine.
    static let ltx25Q8: VideoModelPreset = {
        let cap = 193
        return VideoModelPreset(
            id: "ddalcu/LTX-2.5-MLX-Serve-8bit",
            name: "LTX-Video 2.5 (8-bit, best quality, ~59 GB)",
            repo: "ddalcu/LTX-2.5-MLX-Serve-8bit",
            approxDownloadGB: 59,
            approxFirstRunDownloadGB: 59,
            approxRAMGB: 42,
            resolutions: ltxResolutions,
            defaultResolution: ltxResolutions[2],
            fps: 24,
            qualityProfiles: [
                .fast:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 49),
                .good:         .init(mode: .oneStage,   steps: 8,  cfgScale: 1.0, stgScale: 0.0, numFrames: 97),
                .quality:      .init(mode: .twoStage,   steps: 30, cfgScale: 3.0, stgScale: 1.0, numFrames: 97),
                .superQuality: .init(mode: .twoStageHQ, steps: 15, cfgScale: 3.0, stgScale: 0.0, numFrames: 97),
            ],
            defaultQuality: .good,
            maxFrames: cap,
            frameOptions: frameLadder(maxFrames: cap),
            description: "The sharpest LTX we ship. Same model as the 4-bit pack at twice the weight precision — noticeably more detail in faces, fur and fine texture, for about the same generation time. Needs a Mac with plenty of memory.",
            supportsLastFrame: true,
            shipsOwnTextEncoder: true,
            supportsDiffusionDecoder: true
        )
    }()

    /// The server sends width/height straight to the DiT with no resampling,
    /// so these must already be on the model's trained canvas — no smaller
    /// tier exists (MiniMax's H3-Base generates natively at 768p; 2K needs a
    /// separate regenerate stage we haven't converted). Computed via
    /// `adapt_canvas`/`minimax_h3.adaptCanvas`'s own math (768px short edge,
    /// ≤768×1344 area, /32) over MiniMax's stated six aspect ratios (21:9 to
    /// 9:16). 1344×768 is the reference node's default and the confirmed-good
    /// rap demo's resolution. Speed labels are pixel-count ratios vs the
    /// smallest option (768×768 = 0.59MP), squared — the DiT attends over one
    /// packed sequence, so cost is roughly quadratic in pixel count: 4:3/3:4
    /// (0.79MP) ≈1.8x, and 16:9/9:16/21:9 all land on the same area cap
    /// (1.03MP) ≈3.1x. Estimates, not measured per-resolution timings.
    /// Speed labels are RELATIVE TO 960x544, the cheapest canvas on the list.
    ///
    /// Cost is not proportional to pixels: the DiT runs full bidirectional
    /// attention over the packed [text | cond | audio | video] sequence, so the
    /// projections scale with the row count and attention scales with its
    /// SQUARE. Measured on an M5 Max at a matched 124 frames, 1344x768 costs
    /// 2.9x the time of 960x544 for 1.98x the pixels — the gap is the S² term.
    /// The remaining ratios come from that same model (row count = w/32 × h/32
    /// per latent frame), which reproduces the measured pair within 6%.
    ///
    /// 960x544 is below the model's 768 native short edge, which is why it is
    /// offered as the long-form canvas rather than made the default: at 124
    /// frames 1344x768 resolves genuinely more detail (+25% high-frequency
    /// energy at matched display size). It is what makes the top of the 17k+5
    /// ladder — 362 frames, 15 s in ONE generation — practical at all.
    private static let h3Resolutions: [ResolutionOption] = [
        .init(width: 1344, height: 768,  label: "1344 × 768 (16:9 widescreen) — most detail, 2.9x slower",
              ratio: "16:9 widescreen", note: "most detail, 2.9x slower"),
        .init(width: 960,  height: 544,  label: "960 × 544 (16:9 widescreen) — fastest, best for long clips",
              ratio: "16:9 widescreen", note: "fastest, best for long clips"),
        .init(width: 768,  height: 768,  label: "768 × 768 (square) — 1.2x slower",
              ratio: "1:1", note: "1.2x slower"),
        .init(width: 1024, height: 768,  label: "1024 × 768 (4:3 landscape) — 1.8x slower",
              ratio: "4:3", note: "1.8x slower"),
        .init(width: 768,  height: 1024, label: "768 × 1024 (3:4 portrait) — 1.8x slower",
              ratio: "3:4", note: "1.8x slower"),
        .init(width: 544,  height: 960,  label: "544 × 960 (9:16 portrait) — fastest, best for long clips",
              ratio: "9:16", note: "fastest, best for long clips"),
        .init(width: 768,  height: 1344, label: "768 × 1344 (9:16 portrait) — 2.9x slower",
              ratio: "9:16", note: "2.9x slower"),
        .init(width: 1536, height: 672,  label: "1536 × 672 (21:9 cinematic) — 2.9x slower",
              ratio: "21:9 cinematic", note: "2.9x slower"),
    ]

    /// H3's frame ladder is `17k + 5`, NOT LTX's `8N + 1` (its VAE folds 17
    /// source frames into 5 latent tokens) — offering a count off it means the
    /// server silently snaps it. The floor is the ENGINE's (5, from
    /// `temporalShape`'s `max(5, length)`), not the reference node's
    /// trained-range start: 124 frames at 960x544 is a 20-minute job, so
    /// "shorter is off-distribution" made the cheapest way to try a prompt or
    /// a step count — a one-second clip — unreachable at any setting, and left
    /// the server's OWN default length (56) off the slider. Below the stated
    /// range the pane says so (`testedFrameFloor`).
    private static func h3FrameLadder(minFrames: Int, maxFrames: Int) -> [Int] {
        var out: [Int] = []
        var n = minFrames
        while n <= maxFrames {
            out.append(n)
            n += 17
        }
        return out
    }

    /// Both H3 packs share everything except repo/size/RAM: same engine, same
    /// frame ladder, same fast recipe. One factory so they cannot drift.
    private static func minimaxH3Preset(repo: String, name: String,
                                        downloadGB: Int, ramGB: Int, ditGB: Double, stagedGB: Double,
                                        description: String,
                                        supportsReferences: Bool = false,
                                        trainedSteps: Int? = nil,
                                        stepCostScale: Double = 1.0) -> VideoModelPreset {
        // The model's own range: MiniMax states 4-15 s at 24 fps, and the
        // reference node's trained range is ~124-362 on the 17k+5 ladder. The
        // SLIDER goes down to the engine's floor anyway and warns below the
        // stated range; the quality tiers below still start at 124, so the
        // short end is somewhere you steer to, never somewhere you land.
        //
        // The ceiling used to be 209 (the rap demo, the longest clip we had
        // shipped a verdict on) with a comment calling 362 "untested-by-us" —
        // stale by the time it was read: 362 frames at 960x544 ran in ONE
        // generation on an M5 Max at 139.6 s/step. Length is bounded by MEMORY
        // and TIME, and both are now modelled and shown (`H3Plan`,
        // `H3TimeEstimate`) instead of hidden behind a cap.
        let minF = 5
        let cap = 362
        // Where the tiers and the stale-value clamp start: the reference
        // node's trained-range start, and the lowest rung at or above
        // MiniMax's stated 4 s (107 = 4.5 s; 90 = 3.75 s is under it).
        let tierMin = 124
        let statedMin = 107
        // What the quality TIERS pick. Deliberately not `cap`: the ladder going
        // to 362 is the slider's reach, but a preset is a default, and at
        // 1344x768 the top of the ladder is a five-hour job. Picking "Quality"
        // must not silently start one — the user gets there by moving the
        // slider, with the estimate under it saying what it costs.
        let tierMax = 209
        // A distilled student runs its trained count on every tier; its tiers pick the trained
        // clip lengths (5, 10, 15 s) instead.
        let tierSteps = { (full: Int) in trainedSteps ?? full }
        let tierFrames = { (full: Int, distilled: Int) in trainedSteps == nil ? full : distilled }
        return VideoModelPreset(
            id: repo,
            name: name,
            repo: repo,
            approxDownloadGB: downloadGB,
            // Self-contained: weights, both VAEs and the tokenizer ship in the
            // one repo, so there is no separate text-encoder pull.
            approxFirstRunDownloadGB: downloadGB,
            // The text encoder and the DiT are staged sequentially (they cannot
            // both be resident), so the peak is the larger of the two plus
            // activations, not their sum.
            approxRAMGB: ramGB,
            resolutions: h3Resolutions,
            defaultResolution: h3Resolutions[0],
            fps: 24,
            // .good = the eyeballed capstone A/B; .quality = the rap demo's
            // longer 209-frame run.
            qualityProfiles: [
                .fast:         .init(mode: .oneStage, steps: tierSteps(16), cfgScale: 1.0, stgScale: 0.0, numFrames: tierMin),
                .good:         .init(mode: .oneStage, steps: tierSteps(30), cfgScale: 1.0, stgScale: 0.0, numFrames: tierMin),
                .quality:      .init(mode: .oneStage, steps: tierSteps(30), cfgScale: 1.0, stgScale: 0.0, numFrames: tierFrames(tierMax, 243)),
                .superQuality: .init(mode: .oneStage, steps: tierSteps(50), cfgScale: 1.0, stgScale: 0.0, numFrames: tierFrames(tierMax, cap)),
            ],
            defaultQuality: .good,
            maxFrames: cap,
            frameOptions: h3FrameLadder(minFrames: minF, maxFrames: cap),
            description: description,
            backend: .minimaxH3,
            // Both partitions take stacked adapters: the server resolves them
            // against H3's own module names and sums them with Turbo. No
            // community H3 LoRA exists yet beyond the distillation, so this is
            // a capability, not a recommendation.
            supportsLoRA: true,
            supportsCFG: false,
            supportsPipelineModes: false,
            supportsAudioInput: false,
            generatesAudio: true,
            // The server keeps the recipe off on a distilled student: it skips trained steps.
            supportsFastRecipe: trainedSteps == nil,
            supportsReferences: supportsReferences,
            // Turbo and chaining both ride fl2va machinery (the LoRA is
            // untested on the REF2VA DiT; a reference has no keyframe row to
            // chain through), so both flags are the partition's complement —
            // derived here so the two fl2va presets cannot drift apart.
            supportsTurbo: !supportsReferences,
            supportsChainedWindows: !supportsReferences,
            supportsLastFrame: !supportsReferences,
            // MiniMax publishes no step count at all — no default, no range, no
            // maximum — so this range is OURS. It used to START at 16, the
            // lowest tier we had a verdict on, which locked out every distilled
            // few-step adapter the pane's own LoRA slot can load — including
            // REF2VA Turbo distillations, on the one pack whose Turbo toggle
            // does not exist (#254). The floor is now the server's (4, turbo's
            // own), and 16 survives as `testedStepsFloor` advice. Below ~6 the
            // fast recipe's warmup and tail windows still cover the whole
            // schedule, so an undistilled run there pays full price per step
            // while looking like the cheap option — which is what the note says.
            stepsRange: trainedSteps.map { $0...$0 } ?? 4...50,
            stepsHelp: trainedSteps.map { "This model is distilled to run exactly \($0) steps; it takes no other count." }
                ?? "More steps mean more detail and steadier motion, and cost time in direct proportion. 16 is the fast tier, 30 is the default, 50 is for a final render. Fewer than 16 only works with a distilled few-step adapter.",
            testedStepsFloor: trainedSteps == nil ? 16 : 0,
            testedStepsFloorNote: "Under 16 steps this model needs a distilled few-step adapter — the engine-owned Turbo LoRA, or a community one attached under Style LoRAs. Without one the picture is rough and the soundtrack usually comes out garbled, and the fast recipe means those steps are not much cheaper each.",
            testedFrameFloor: statedMin,
            testedFrameFloorNote: "below MiniMax's stated 4-second minimum. Good for trying a prompt or a step count cheaply; motion and the soundtrack degrade outside the trained range.",
            ditResidentGB: ditGB,
            stagedPeakGB: stagedGB,
            stepCostScale: stepCostScale
        )
    }

    static let minimaxH3: VideoModelPreset = minimaxH3Preset(
        repo: "ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit",
        name: "MiniMax-H3 (Hailuo 3.0) 8-bit — video + native audio",
        downloadGB: 69,
        ramGB: 44,
        ditGB: 20.46,
        stagedGB: 38.24,
        description: "Generates video with a matching stereo soundtrack from one prompt — the sound is produced jointly with the picture, not dubbed on after. Describe the scene, then the audio you want after 'overall_soundscape:'. Clips run from 5 to 15 seconds. It is slow, and how slow depends heavily on the settings — the estimate under the Generate button is live, and 960 × 544 is several times quicker than the widescreen canvas."
    )

    /// The 4-bit pack: same speed (the DiT is compute-bound), ~40 GB download
    /// and a ~25 GB staged peak — the pick for 32-48 GB Macs.
    static let minimaxH3Q4: VideoModelPreset = minimaxH3Preset(
        repo: "ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit",
        name: "MiniMax-H3 (Hailuo 3.0) 4-bit — video + native audio, low RAM",
        downloadGB: 40,
        ramGB: 26,
        ditGB: 11.11,
        stagedGB: 22.82,
        description: "The 4-bit build of MiniMax-H3: same generation speed, a 40 GB download instead of 69, and it fits comfortably on 32 GB Macs. Slightly softer detail than the 8-bit build — pick that one if you have 48 GB or more."
    )

    /// The REF2VA partition: same engine and geometry, a DiT trained to follow
    /// reference images / videos / audio for character, style and scene
    /// continuity. It cannot do first/last-frame conditioning, and FL2VA cannot
    /// do references — they are two checkpoints, not two modes of one.
    static let minimaxH3Ref2VA: VideoModelPreset = minimaxH3Preset(
        repo: "ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit",
        name: "MiniMax-H3 (Hailuo 3.0) REF2VA 8-bit — references + native audio",
        downloadGB: 69,
        ramGB: 44,
        ditGB: 20.46,
        stagedGB: 38.24,
        description: "The reference-conditioned MiniMax-H3: attach up to 9 images, 3 clips and 3 audio references and the generation follows them for character, style and scene continuity. Refer to them in the prompt as <Picture 1>, <Video 1>, <Audio 1>. Same speed and soundtrack as the standard pack; every reference adds tokens to every sampling step, so more references means slower.",
        supportsReferences: true
    )

    /// FastVideo's 8-step PDD student of REF2VA: the same references and soundtrack in 8 steps
    /// instead of 30, each a little cheaper for its trained sparse attention. It needs at least one
    /// image or video reference (no text-only video) and has no Turbo, chaining or fast recipe.
    static let fastH3Omni: VideoModelPreset = minimaxH3Preset(
        repo: "ddalcu/FastH3-Omni-MLX-Serve-8bit",
        name: "FastH3 Omni 8-bit — references + native audio in 8 steps",
        downloadGB: 71,
        ramGB: 46,
        ditGB: 22.07,
        stagedGB: 40.15,
        description: "FastVideo's 8-step distillation of MiniMax-H3 REF2VA: video with a matching stereo soundtrack that follows your reference images, clips and audio, several times faster than the full model. Attach at least one image or video and refer to it in the prompt as <Picture 1> or <Video 1>; it cannot generate from text alone. It was trained on 5, 10 and 15 second clips.",
        supportsReferences: true,
        trainedSteps: 8,
        stepCostScale: 0.85
    )

    // 8-bit first: it is the one to reach for on a Mac that can hold it, and
    // the picker features the first entry of each capability group.
    static let all: [VideoModelPreset] = [.ltx25Q8, .ltx25Q4, .ltx23Q4, .minimaxH3, .minimaxH3Q4, .minimaxH3Ref2VA, .fastH3Omni]
}

// MARK: - Audio presets (TTS / voice cloning)

/// A neural text-to-speech model served by mlx-serve's NATIVE Qwen3-TTS engine
/// (`src/plugins/qwen3_tts/tts.zig`). Only the `qwen3_tts` architecture is supported — the engine
/// dispatches on `config.json`'s `model_type`, so non-Qwen3-TTS checkpoints
/// (e.g. the old gpt2-based MOSS-TTS) can't load and aren't offered here.
///
/// We deliberately don't surface the macOS system voices here — those live in
/// Voice mode. This panel is neural-only.
struct AudioModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    /// Open `mlx-community` Qwen3-TTS repo (downloaded via DownloadManager).
    var repo: String
    /// Rough on-disk weight size, GB (first-run download). Shown in the picker.
    let approxDownloadGB: Double
    /// Peak unified-memory footprint, GB — drives the soft RAM gate.
    let approxRAMGB: Int
    /// Suggested reference-clip length for good cloning, in seconds. Surfaced
    /// as a hint next to the record button.
    let recommendedRefSeconds: Int
    /// Plain-English explanation shown under the model in the Media pane.
    let description: String
    /// Whether the backend can clone from a reference clip. Kokoro CANNOT —
    /// asking it to is a named 400, not a silently plain-voiced answer — so the
    /// preset declares it and the UI hides the clip control rather than
    /// offering a dead one (the `ImageModelPreset.supportsImg2Img` rule).
    var supportsCloning: Bool = true
    /// Built-in voice ids, empty when the backend has none. A comma-separated
    /// selection BLENDS them server-side.
    var builtInVoices: [String] = []
    /// A Ming-3.0-tts pack: picks the download bundle, whose files differ from Qwen3-TTS.
    var isMing: Bool = false

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    /// Qwen3-TTS 0.6B (Base) 8-bit — the lightest supported model. Default.
    /// Affine 8-bit talker + code predictor; the codec decoder and speaker
    /// encoder stay unquantized, so cloning fidelity is unchanged.
    static let qwen3TTS06B8bit = AudioModelPreset(
        id: "mlx-audio/qwen3-tts-0.6b-base-8bit",
        name: "Qwen3-TTS 0.6B 8-bit (balanced, ~2 GB)",
        repo: "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
        approxDownloadGB: 2.0,
        approxRAMGB: 3,
        recommendedRefSeconds: 8,
        description: "The lightest voice model — quick to generate speech and clone a voice from a short reference clip, with a small memory footprint."
    )

    /// Qwen3-TTS 0.6B (Base) bf16 — full-precision fidelity fallback.
    static let qwen3TTS06B = AudioModelPreset(
        id: "mlx-audio/qwen3-tts-0.6b-base",
        name: "Qwen3-TTS 0.6B bf16 (full precision, ~2.5 GB)",
        repo: "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
        approxDownloadGB: 2.5,
        approxRAMGB: 4,
        recommendedRefSeconds: 8,
        description: "The same small voice model at full precision — slightly more accurate output than the 8-bit build, at a bit more memory."
    )

    /// Qwen3-TTS 1.7B (Base) 8-bit — the quality pick: ~30% smaller download
    /// than bf16 and lower RAM, with near-identical output.
    static let qwen3TTS17B8bit = AudioModelPreset(
        id: "mlx-audio/qwen3-tts-1.7b-base-8bit",
        name: "Qwen3-TTS 1.7B 8-bit (quality, ~3.1 GB)",
        repo: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        approxDownloadGB: 3.1,
        approxRAMGB: 5,
        recommendedRefSeconds: 8,
        description: "A larger voice model for more natural, expressive speech — 8-bit keeps the download and memory reasonable."
    )

    /// Qwen3-TTS 1.7B (Base) bf16 — highest fidelity here; best for
    /// expressive, long-form cloning when the Mac has the headroom.
    static let qwen3TTS17B = AudioModelPreset(
        id: "mlx-audio/qwen3-tts-1.7b-base",
        name: "Qwen3-TTS 1.7B bf16 (max fidelity, ~4.5 GB)",
        repo: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
        approxDownloadGB: 4.5,
        approxRAMGB: 8,
        recommendedRefSeconds: 8,
        description: "The highest-fidelity voice model here, at full precision — best for expressive, long-form narration when you have the RAM to spare."
    )

    /// Ming-3.0-tts 0.5B 8-bit — 44.1 kHz speech with cloning. The default Ming
    /// download: affine 8-bit weights, dense norms and CAM++.
    static let mingTTS8bit = AudioModelPreset(
        id: "mlx-audio/ming-3.0-tts-0.5b-8bit",
        name: "Ming-3.0-tts 0.5B 8-bit (44.1 kHz, ~1.6 GB)",
        repo: "mlx-community/Ming-3.0-tts-0.5B-8bit",
        approxDownloadGB: 1.6,
        approxRAMGB: 4,
        recommendedRefSeconds: 10,
        description: "Clear 44.1 kHz speech in English, Chinese, French and more, faster than real time, with voice cloning from a clip of up to 20 seconds.",
        isMing: true
    )

    /// Ming-3.0-tts 0.5B bf16 — the quality reference, on the fused kernels.
    static let mingTTS = AudioModelPreset(
        id: "mlx-audio/ming-3.0-tts-0.5b",
        name: "Ming-3.0-tts 0.5B bf16 (full precision, ~2.9 GB)",
        repo: "mlx-community/Ming-3.0-tts-0.5B-bf16",
        approxDownloadGB: 2.9,
        approxRAMGB: 6,
        recommendedRefSeconds: 10,
        description: "The same Ming voice model at full precision — the fastest Ming build on a Mac GPU, at more memory than the 8-bit build.",
        isMing: true
    )

    /// Kokoro-82M — the fast path. Non-autoregressive, so it is ~17x realtime
    /// against Qwen3-TTS's ~1.3x, at a fifth of the download and a tenth of the
    /// RAM. No cloning; instead 54 built-in voices that BLEND by naming several
    /// (`"af_bella,af_sky"`).
    ///
    /// VOICE MODE ONLY — deliberately absent from `all` (see below). Everything
    /// that speaks with it names this preset directly.
    static let kokoro82M = AudioModelPreset(
        id: "kokoro/kokoro-82m",
        name: "Kokoro 82M (fastest, ~330 MB)",
        repo: "ddalcu/Kokoro-82M-MLX-Serve",
        approxDownloadGB: 0.35,
        approxRAMGB: 1,
        recommendedRefSeconds: 0,
        description: "A tiny, very fast voice model with 54 built-in voices you can blend together. No cloning — pick or mix a voice instead.",
        supportsCloning: false,
        builtInVoices: kokoroVoices
    )

    /// The 54 published Kokoro voices. Prefix = language + gender
    /// (a=American, b=British, e/f/h/i/j/p/z = other languages; f/m = female/male).
    static let kokoroVoices: [String] = [
        "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
        "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
        "am_onyx", "am_puck", "am_santa",
        "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
        "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        "ef_dora", "em_alex", "em_santa", "ff_siwis",
        "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
        "if_sara", "im_nicola",
        "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo",
        "pf_dora", "pm_alex", "pm_santa",
        "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
        "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
    ]

    /// Presets the MEDIA panes may offer, ordered lightest → heaviest. Default
    /// (`first`) is the 8-bit Qwen3-TTS 0.6B; bf16 builds stay as fidelity
    /// fallbacks.
    ///
    /// Cloning-capable ONLY: AudioGenView's reference-clip control and
    /// AudioGenService's `ref_audio` both assume it, and Kokoro answers
    /// `ref_audio` with a named 400. Keeping Kokoro out makes that impossible
    /// BY CONSTRUCTION rather than by list ordering.
    static let all: [AudioModelPreset] = [.qwen3TTS06B8bit, .qwen3TTS06B, .mingTTS8bit, .qwen3TTS17B8bit, .mingTTS, .qwen3TTS17B]

    /// Every audio preset including voice-mode-only backends — for the model
    /// browser and the catalogue guards, never for a media pane's picker.
    static let allIncludingVoiceOnly: [AudioModelPreset] = all + [.kokoro82M]
}

// MARK: - 3D presets (image → mesh)

/// A single-image-to-3D model served by mlx-serve's NATIVE Hunyuan3D engine.
/// The engine dispatches on `config.json`'s `model_type`, so only converted
/// Hunyuan3D checkpoints load here.
///
/// ONE combined HF repo carries both stages: shape weights at the root and
/// the paint (texture) stage in `paint/` — a single download lights up
/// shape + texture (the server resolves the subdir via
/// `gen.findStageModelDir`). A `local/` repo prefix still marks a
/// convert-on-device build (`tests/convert_hunyuan3d_weights.py` et al.),
/// for which the pane shows a "convert locally" hint instead of a Download
/// button.
struct Model3DModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    /// Model directory under `~/.mlx-serve/models`. A `local/` prefix marks a
    /// convert-on-device model (no HF pull); any other prefix is a normal repo.
    var repo: String
    /// Peak unified-memory footprint, GB — drives the soft RAM gate. The paint
    /// stage is the peak (shape frees before it loads).
    let approxRAMGB: Int
    /// Full bundle download size, GB (shape + paint).
    let approxDownloadGB: Double
    /// Which backend answers `/v1/3d/generations` for this checkpoint; it decides the request fields,
    /// the pane's controls and how the photo is cut out.
    var family: Model3DFamily = .hunyuan3d
    /// What the Models browser says under the model: set for the presets it lists (`modelBrowserCatalog`), empty for the rest.
    var description: String = ""

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    /// The 1536 cascade peaks well above the 1024 one. Pixal3D shares the cascade; its peak is TRELLIS.2's, not
    /// separately measured.
    func approxRAMGB(trellisResolution: Int) -> Int {
        family.hasCascadeControls && trellisResolution >= 1536 ? 35 : approxRAMGB
    }

    /// True when the model has no published HF repo yet and must be converted
    /// locally — the pane shows a "convert locally" hint instead of a download
    /// button while its weights are absent.
    var isLocalOnly: Bool { repo.hasPrefix("local/") }

    /// Hunyuan3D 2.1, 8-bit — the combined shape + paint repo.
    static let hunyuan3d21_8bit = Model3DModelPreset(
        id: "hunyuan3d-2-1-8bit",
        name: "Hunyuan3D 2.1 (8-bit)",
        repo: "ddalcu/Hunyuan3D-2.1-MLX-Serve-8bit",
        approxRAMGB: 5,
        approxDownloadGB: 8.5
    )

    /// TRELLIS.2-4B, 8-bit. The pane downloads the single-view set: 8.2 GB of the repo's 9.6.
    static let trellis2_8bit = Model3DModelPreset(
        id: "trellis2-8bit", name: "TRELLIS.2 (8-bit)", repo: "ddalcu/TRELLIS.2-4B-MLX-Serve-8bit",
        approxRAMGB: 22, approxDownloadGB: 8.2, family: .trellis2)

    /// Pixal3D, 8-bit. The pane downloads the single-view set: 8.7 GB of the repo's 14.8 (the rest is multi-view).
    static let pixal3d_8bit = Model3DModelPreset(
        id: "pixal3d-8bit", name: "Pixal3D (8-bit)", repo: "ddalcu/Pixal3D-MLX-Serve-8bit",
        approxRAMGB: 22, approxDownloadGB: 8.7, family: .pixal3d)

    /// Idol, 8-bit: one photo to a 3D Gaussian splat, background cutout and both image encoders included. 3.0 GB,
    /// ~3.6 GB resident at peak (a float16 pack, `ddalcu/Idol-MLX-Serve-fp16`, is the quality reference).
    static let idol_8bit = Model3DModelPreset(
        id: "idol-8bit", name: "Idol (8-bit)", repo: "ddalcu/Idol-MLX-Serve-8bit",
        approxRAMGB: 6, approxDownloadGB: 3.0, family: .idol,
        description: "Recommended. Turns one photo or render into a 3D Gaussian splat: a cloud of coloured points you can orbit in the app, save as .ply or open in any viewer. It cuts the subject out of the picture itself and is light on memory.")

    /// Family templates for a pack on disk: it joins the picker through `CustomMediaModels`, synthesized from these.
    static let trellis2Family = Model3DModelPreset(
        id: "trellis2", name: "TRELLIS.2", repo: "", approxRAMGB: 22, approxDownloadGB: 0, family: .trellis2)
    static let pixal3dFamily = Model3DModelPreset(
        id: "pixal3d", name: "Pixal3D", repo: "", approxRAMGB: 22, approxDownloadGB: 0, family: .pixal3d)
    static let idolFamily = Model3DModelPreset(
        id: "idol", name: "Idol", repo: "", approxRAMGB: 6, approxDownloadGB: 0, family: .idol)

    /// The recommended model: first in the picker, and what a pane nobody has used (or whose saved model is gone) starts on.
    static let recommended = idol_8bit

    /// Catalog. Order matters: the picker leads with the first of the largest that fits (`MediaModelPicks.featured`).
    static let all: [Model3DModelPreset] = [.recommended, .hunyuan3d21_8bit, .trellis2_8bit, .pixal3d_8bit]

    /// What the Models browser's Media tab lists for 3D: the recommended model alone.
    static let modelBrowserCatalog: [Model3DModelPreset] = [.recommended]
}

/// The 3D backends behind one endpoint. They share `image` and `seed` and nothing else.
enum Model3DFamily: Hashable {
    case hunyuan3d, trellis2, pixal3d, idol

    /// Hunyuan3D textures in a separate paint pass; TRELLIS.2 and Pixal3D always texture (Idol makes splats).
    var hasPaintStage: Bool { self == .hunyuan3d }

    /// TRELLIS.2 and Pixal3D read the cutout's alpha as the subject (a white background would become part of
    /// the object); Hunyuan3D composites on white itself.
    var cutoutKeepsAlpha: Bool { self == .trellis2 || self == .pixal3d }

    /// Idol cuts the subject out itself (BiRefNet), so it gets the photo as it is.
    var sendsRawPhoto: Bool { self == .idol }

    /// TRELLIS.2 and Pixal3D share one cascade and its request fields: resolution, faces, texture size, finish.
    var hasCascadeControls: Bool { self == .trellis2 || self == .pixal3d }

    /// Direct3D-V3 refines a mesh; Idol makes a splat, which it cannot read.
    var refinable: Bool { self != .idol }
}

/// Direct3D-V3's refinement of a generated mesh: off, or the last stage of its 512 -> 1024 -> 1536 cascade.
enum Model3DRefine: Int, CaseIterable, Codable {
    case off = 0, r512 = 512, r1024 = 1024, r1536 = 1536

    var title: String { self == .off ? "Off" : "\(rawValue)" }

    /// Seconds each part takes on an M5 Ultra, one figure at the default 15 steps: loading the refiner and reading
    /// the photo, each stage, then the finish (decimation, UV unwrap and texture).
    static let setupSeconds = 2
    static let finishSeconds = 25
    static func stageSeconds(_ res: Int) -> Int {
        switch res {
        case 512: 12
        case 1024: 85
        default: 337
        }
    }

    private var stages: [Int] { [512, 1024, 1536].filter { $0 <= rawValue } }

    /// What the refinement adds, M5 Ultra seconds.
    var addedSeconds: Int {
        self == .off ? 0 : Self.setupSeconds + stages.map(Self.stageSeconds).reduce(0, +) + Self.finishSeconds
    }

    /// Peak unified memory, GB: one stage's transformer and its activations (stages run one at a time).
    var approxRAMGB: Int {
        switch self {
        case .off: 0
        case .r512: 11
        case .r1024: 20
        case .r1536: 34
        }
    }

    /// The levels this Mac can run.
    static func offered(totalRAMGB: Int) -> [Model3DRefine] {
        allCases.filter { $0.approxRAMGB <= totalRAMGB }
    }

    /// Seconds left at `step` of `total` in stage `res`, `elapsed` seconds in: the table's share still to run,
    /// scaled by how this Mac kept up with the share already run.
    func secondsLeft(stage res: Int, step: Int, total: Int, elapsed: Double) -> Int {
        let all = Double(addedSeconds)
        var done = Double(Self.setupSeconds)
        for r in stages where r < res { done += Double(Self.stageSeconds(r)) }
        done += Double(Self.stageSeconds(res)) * Double(step) / Double(max(total, 1))
        return Int(((all - done) * elapsed / done).rounded())
    }

    /// The resolution in a progress event's `direct3d-<res>` stage.
    static func stageResolution(_ stage: String?) -> Int? {
        guard let stage, stage.hasPrefix("direct3d-") else { return nil }
        return Int(stage.dropFirst("direct3d-".count))
    }

    /// M:SS.
    static func clock(_ seconds: Int) -> String {
        let s = max(seconds, 0)
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// Direct3D-V3-1.1, 8-bit: it refines another model's mesh from the same photo, so it is no pick of its own.
enum Direct3DRefiner {
    static let repo = "ddalcu/Direct3D-V3-1.1-MLX-Serve-8bit"
    static let bundle = MediaBundle.direct3d(repo: repo, displayName: "Direct3D-V3 (8-bit)", sizeGB: 6.1)
}

/// What kind of picture Idol is given: the crop it leaves around the subject (the server's `mode`).
enum Model3DPhotoKind: String, CaseIterable, Codable {
    case render, photo

    var title: String { self == .render ? "Render" : "Photo" }

    /// The server's `mode`: `synthetic` fills the frame, `real` leaves room around a photographed object.
    var serverMode: String { self == .render ? "synthetic" : "real" }
}

/// How shiny a TRELLIS.2 or Pixal3D model looks. The model predicts one roughness per texel and its map is
/// nearly flat (paint, trim and wheels all about 0.58), so a finish scales the whole map and adds a clearcoat
/// rather than guessing which part is paint. Raw values are what the pane persists.
enum Model3DFinish: String, CaseIterable, Codable {
    case model, satin, glossy, carPaint

    /// The server's `roughness_scale`: 1 keeps the model's roughness, below 1 is glossier.
    var roughnessScale: Double {
        switch self {
        case .model: 1.0
        case .satin: 0.7
        case .glossy: 0.5
        case .carPaint: 0.4
        }
    }

    /// The server's `clearcoat` strength, 0 for none.
    var clearcoat: Double {
        switch self {
        case .model, .satin: 0
        case .glossy: 0.5
        case .carPaint: 1.0
        }
    }

    var title: String {
        switch self {
        case .model: "As generated"
        case .satin: "Satin"
        case .glossy: "Glossy"
        case .carPaint: "Car paint"
        }
    }
}

/// Which music ENGINE a checkpoint drives. The families share the
/// endpoint and nothing else: ACE-Step reads the whole musical-metadata knob
/// set, MiniMax Music 3 and YuE2 reject every one of those fields BY NAME and
/// require lyrics — so the family gates the FIELDS (request body + sidecar),
/// not just the pane's controls.
enum MusicEngineFamily {
    case acestep
    case minimaxMusic3
    case yue2
    case heartmula
    /// ACE Music's ACE-Music-V1-Flash: a looped LM plans the song (tempo, key,
    /// meter, length) and writes music codes, a DiT renders them.
    case acemusic
}

/// Whether YuE2 plans an ABC score before it sings (server `cot`). Raw values
/// are the wire spelling.
enum MusicPlan: String, CaseIterable, Codable {
    case full, melody, off

    var label: String {
        switch self {
        case .full: return "Melody + chords"
        case .melody: return "Melody only"
        case .off: return "No score"
        }
    }
    var hint: String {
        switch self {
        case .full: return "The model writes a chord-annotated score first, then plays it. Best songs, and you can edit the score."
        case .melody: return "A melody-only score, without chords. The right choice for a cover: paste the original melody below."
        case .off: return "Straight to audio with no score. Fastest, and the least coherent."
        }
    }
}

/// Music-generation checkpoints (ACE-Step + MiniMax Music 3, the music arms
/// of the audio backend). Same local-convert convention as `Model3DModelPreset`.
struct MusicModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    /// Model directory under `~/.mlx-serve/models`. A `local/` prefix marks a
    /// convert-on-device model (no HF pull); any other prefix is a normal repo.
    var repo: String
    /// Engine family — decides the knob set, duration range and bundle layout.
    var family: MusicEngineFamily = .acestep
    /// Peak unified-memory footprint, GB — drives the soft RAM gate
    /// (DiT + Qwen3-Embedding text encoder + Oobleck VAE resident together).
    let approxRAMGB: Int
    /// On-disk weight size, GB.
    let approxDownloadGB: Double
    /// Turbo checkpoints are distillation-fixed at 8 steps — not user-editable
    /// (the LTX distilled-sigmas convention).
    let fixedSteps: Int
    /// Whether the checkpoint conditions on lyrics (all ACE-Step 1.5 do).
    let supportsLyrics: Bool
    /// Plain-English explanation shown under the model in the Media pane.
    let description: String

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    /// True when the model has no published HF repo yet and must be converted
    /// locally — the pane shows a "convert locally" hint instead of a download
    /// button while its weights are absent.
    var isLocalOnly: Bool { repo.hasPrefix("local/") }

    /// timesignature/vocal_language — ACE-Step conditioning fields MiniMax's
    /// card documents no equivalent for, so the server still names each a 400
    /// on Music 3 and the pane hides them there.
    var supportsMusicalMeta: Bool { family == .acestep || family == .acemusic }

    /// Tempo and key, which BOTH engines support — they are conditioning
    /// fields on ACE-Step and caption text on Music 3 (Global Metadata on
    /// MiniMax's card; its example caption reads "BPM: 96. Key: C major."").
    /// The pane used to hide them on Music 3 along with the two genuinely
    /// unsupported knobs, which read as "this model can't do tempo".
    /// YuE2 has no tempo or key field and no caption text for them: the score
    /// carries both, and the server names the fields a 400.
    var supportsTempoAndKey: Bool { family != .yue2 && family != .heartmula }
    /// Music 3 and YuE2 are lyric-conditioned; the server 400s empty lyrics.
    /// ACE-Step defaults empty lyrics to "[Instrumental]".
    var requiresLyrics: Bool { family != .acestep && family != .acemusic }
    /// A wordless track: ACE-Step marks it, Music 3 asks in text. YuE2 and
    /// HeartMuLa have no such mode, and the server names `instrumental` a 400.
    var supportsInstrumental: Bool { family != .yue2 && family != .heartmula }
    /// Server-valid duration bounds (ACE [10,600]; Music 3 [1,360], floored
    /// at 5 for a usable slider).
    var durationRange: ClosedRange<Double> {
        switch family {
        case .acestep: return 10...600
        case .acemusic: return 5...600
        default: return 5...360
        }
    }

    /// Music 3 takes `steps` in [4,100] — the flow-match refinement passes.
    /// ACE-Step Turbo is distillation-fixed at 8 and the server IGNORES the
    /// field there, so exposing it would be a control that visibly does
    /// nothing. `fixedSteps` stays the per-checkpoint default either way.
    var supportsSteps: Bool { family != .acestep }
    /// YuE2 ends its own song (an end token after the last lyric); its duration is only a cap, so
    /// the pane can leave the cap off. ACE-Step and Music 3 make exactly the length asked.
    var supportsAutoLength: Bool { family == .yue2 || family == .heartmula || family == .acemusic }
    /// YuE2 and HeartMuLa end the song on their own, so a set length is only a
    /// cap and gets grace. ACE-Music writes the length it is given into its plan.
    var endsOwnSong: Bool { family == .yue2 || family == .heartmula }
    /// HeartMuLa's sampler knobs (server `cfg_scale`, `temperature`, `top_k`); nil values are the
    /// server's defaults (3.0, 1.0, 50) and are omitted.
    var supportsSampling: Bool { family == .heartmula }
    static let cfgRange: ClosedRange<Double> = 1...10
    static let temperatureRange: ClosedRange<Double> = 0.1...5
    static let topKRange: ClosedRange<Int> = 1...1000
    var stepsRange: ClosedRange<Int> {
        switch family {
        case .yue2: return 1...100
        case .heartmula: return 4...50
        case .acemusic: return 1...100
        default: return 4...100
        }
    }
    /// YuE2's score: the plan mode and the ABC text that replaces the model's
    /// own. Gates the controls AND the `cot`/`abc` fields.
    var supportsScore: Bool { family == .yue2 }
    /// Reference audio (server `ref_audio`, #259): ACE-Step feeds a 30 s
    /// window of the clip's VAE latent into its timbre slot — ONE pooled
    /// token among hundreds of lyric/text tokens, so it is style/timbre
    /// guidance, never a cover (that mode needs the FSQ codes we don't
    /// ship). Music 3 has no such slot and names the field a 400. Gates the
    /// control AND the field.
    var supportsReferenceAudio: Bool { family == .acestep }
    /// Source-audio tasks (server `task` + `src_audio`): ACE-Step's `cover`
    /// (the source's melody/structure through its FSQ codes, new caption) and
    /// `complete` (vocal-to-BGM: the source latent as context, an instrument
    /// list in the instruction). Music 3 names both fields a 400. Gates the
    /// mode control AND every field it brings.
    var supportsSourceAudio: Bool { family == .acestep }

    /// ACE-Step v1.5 XL Turbo, 8-bit — 4B-class DiT, 8-step distilled.
    /// Published converted repo (DiT+encoders, Oobleck VAE, Qwen3-Embedding
    /// text encoder in one bundle) — one-click download in the Music tab.
    static let acestepXLTurbo8bit = MusicModelPreset(
        id: "acestep-v15-xl-turbo-8bit",
        name: "ACE-Step 1.5 XL Turbo (8-bit)",
        repo: "ddalcu/ACE-Step-1.5-XL-Turbo-MLX-Serve-8bit",
        approxRAMGB: 9,
        approxDownloadGB: 6.3,
        fixedSteps: 8,
        supportsLyrics: true,
        description: "Generates full songs — instrumental or with sung lyrics — from a style description in just 8 steps. One self-contained download."
    )

    /// ACE-Step v1.5 XL Turbo, 4-bit — the same bundle at half the download
    /// size (4.0 GB of blobs), for Macs that want the music model without
    /// the 8-bit payload.
    static let acestepXLTurbo4bit = MusicModelPreset(
        id: "acestep-v15-xl-turbo-4bit",
        name: "ACE-Step 1.5 XL Turbo (4-bit)",
        repo: "ddalcu/ACE-Step-1.5-XL-Turbo-MLX-Serve-4bit",
        approxRAMGB: 6,
        approxDownloadGB: 4.0,
        fixedSteps: 8,
        supportsLyrics: true,
        description: "The 8-bit ACE-Step bundle above, requantized to 4-bit — same 8-step songs at half the download size, trading a little consistency for a lighter footprint."
    )

    /// MiniMax Music 3, 8-bit — hierarchical AR (8B LLM + depth decoder)
    /// driving a flow-matching DiT; full songs with sung lyrics at 44.1 kHz.
    static let miniMaxMusic3_8bit = MusicModelPreset(
        id: "minimax-music3-8bit",
        name: "MiniMax Music 3 (8-bit)",
        repo: "ddalcu/MiniMax-Music3-MLX-Serve-8bit",
        family: .minimaxMusic3,
        approxRAMGB: 20,
        approxDownloadGB: 13.6,
        fixedSteps: 30,
        supportsLyrics: true,
        description: "MiniMax's full-song model: an 8B language model writes the music frame by frame from your style prompt and lyrics, then a diffusion decoder renders it. Slower than ACE-Step, strongest vocals."
    )

    /// YuE2 3B, 8-bit — plans a score, writes semantic codec tokens, then
    /// flow-matches 48 kHz stereo acoustics. Weights are CC BY-NC 4.0.
    static let yue2_3B_8bit = MusicModelPreset(
        id: "yue2-3b-8bit",
        name: "YuE2 3B (8-bit)",
        repo: "ddalcu/YuE2-3B-MLX-Serve-8bit",
        family: .yue2,
        approxRAMGB: 10,
        approxDownloadGB: 4.5,
        fixedSteps: 32,
        supportsLyrics: true,
        description: "Full songs with vocals in English and Chinese, planned from an editable score: it writes the melody and chords first, then sings them in 48 kHz stereo. Non-commercial license (CC BY-NC 4.0)."
    )

    /// HeartMuLa-oss-3B, 8-bit — a Llama-3.2-3B backbone + depth decoder
    /// writes 12.5 Hz codec frames, HeartCodec renders 48 kHz stereo. Apache-2.0.
    static let heartMuLa3B_8bit = MusicModelPreset(
        id: "heartmula-3b-8bit",
        name: "HeartMuLa 3B (8-bit)",
        repo: "ddalcu/HeartMuLa-3B-MLX-Serve-8bit",
        family: .heartmula,
        approxRAMGB: 12,
        approxDownloadGB: 7.0,
        fixedSteps: 10,
        supportsLyrics: true,
        description: "Full songs with sung lyrics in almost any language, from comma-separated style tags, in 48 kHz stereo. Apache-2.0."
    )

    /// ACE-Music-V1-Flash by ACE Music (https://acemusic.ai), loaded from
    /// ACE Music's own repo as published: the LM is quantized to 4-bit at load.
    static let aceMusicV1Flash = MusicModelPreset(
        id: "ace-music-v1-flash",
        name: "ACE-Music V1 Flash",
        repo: "ACE-Music/ACE-Music-V1-Flash",
        family: .acemusic,
        approxRAMGB: 15,
        approxDownloadGB: 13.6,
        fixedSteps: 15,
        supportsLyrics: true,
        description: "ACE Music's song model (acemusic.ai): it plans tempo, key and length from your prompt, then sings or plays songs up to 10 minutes in 48 kHz stereo."
    )

    /// Catalog, best-first per family.
    static let all: [MusicModelPreset] = [.acestepXLTurbo8bit, .acestepXLTurbo4bit, .miniMaxMusic3_8bit, .yue2_3B_8bit, .heartMuLa3B_8bit, .aceMusicV1Flash]
}

/// Text-to-audio checkpoints (Stable Audio 3), served on
/// `/v1/audio/sound-generations`. The official repo loads as published: no
/// converter, no `config.json` (the server classifies `model_config.json`).
struct SoundModelPreset: Identifiable, Hashable {
    var id: String
    var name: String
    var repo: String
    let approxRAMGB: Int
    let approxDownloadGB: Double
    let description: String

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    /// The server's bounds: (0, 120] seconds (the small models' longest
    /// generation), 1–50 sampler steps, 8 by default (the distilled schedule).
    var durationRange: ClosedRange<Double> { 0.5...120 }
    var stepsRange: ClosedRange<Int> { 1...50 }
    var defaultSteps: Int { 8 }

    static let stableAudio3SmallSFX = SoundModelPreset(
        id: "stable-audio-3-small-sfx",
        name: "Stable Audio 3 Small SFX",
        repo: "ddalcu/Stable-Audio-3-Small-SFX-MLX-Serve",
        approxRAMGB: 5,
        approxDownloadGB: 3.5,
        description: "Sound effects and ambiences from a description — footsteps, rain, engines, impacts — up to two minutes, in about a second. Mirror of Stability AI's Stable Audio 3 Small SFX (Stability AI Community License), no Hugging Face login needed."
    )

    static let all: [SoundModelPreset] = [.stableAudio3SmallSFX]
}

struct SoundGenRequest {
    var model: SoundModelPreset
    var prompt: String
    var durationSeconds: Double = 10
    /// nil = the server's default schedule.
    var steps: Int? = nil
    /// -1 = a fresh random seed, resolved when the body is built.
    var seed: Int = -1
    var keepResident: Bool = false
    var lanModelId: String? = nil
}

extension MusicGenRequest {
    /// Is the lyrics requirement met? Music 3 is lyric-conditioned and the
    /// server 400s an empty block — but ticking instrumental LIFTS that, or the
    /// checkbox would be unreachable on the one model that most needs it.
    /// The pane's Generate gate and the service's pre-flight read this ONE
    /// answer so they cannot disagree about what is sendable.
    static func lyricsSatisfied(model: MusicModelPreset, lyrics: String,
                                instrumental: Bool) -> Bool {
        if !model.requiresLyrics || (instrumental && model.supportsInstrumental) { return true }
        return !lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}

/// Dropdown catalogs for the Music tab's advanced options. Users shouldn't
/// have to know the server's value grammar — every entry here is a value the
/// engine accepts verbatim (languages ⊆ the reference VALID_LANGUAGES, bpm in
/// [30,300], keyscales in note+accidental+mode form, time signatures in
/// {2,3,4,6}). "Auto" rows map to nil/"" → the field is omitted from the
/// request and the model decides.
enum MusicOptions {
    /// (label, language code). Codes are the reference pipeline's VALID_LANGUAGES.
    static let languages: [(label: String, code: String)] = [
        ("Auto", "unknown"),
        ("English", "en"), ("Spanish", "es"), ("French", "fr"),
        ("German", "de"), ("Italian", "it"), ("Portuguese", "pt"),
        ("Japanese", "ja"), ("Korean", "ko"), ("Chinese", "zh"),
        ("Cantonese", "yue"), ("Russian", "ru"), ("Hindi", "hi"),
        ("Arabic", "ar"), ("Dutch", "nl"), ("Polish", "pl"),
        ("Turkish", "tr"), ("Vietnamese", "vi"), ("Swedish", "sv"),
    ]

    /// The section tags the checkpoints were trained on, verbatim from
    /// MiniMaxAI/MiniMax-Music3's model card. Nothing in the app listed them,
    /// so the vocabulary was guesswork — the helper text said "like [verse] or
    /// [chorus]" and left the other seven undiscoverable.
    static let sectionTags: [String] = [
        "[intro]", "[verse]", "[pre-chorus]", "[chorus]", "[post-chorus]",
        "[bridge]", "[instrumental]", "[solo]", "[outro]",
    ]
    static let sectionTagHint: String = sectionTags.joined(separator: " ")

    /// The tags YuE2's model card writes its lyrics with, capitalized.
    static let yue2SectionTags: [String] = [
        "[Intro]", "[Verse]", "[Pre-Chorus]", "[Chorus]", "[Interlude]", "[Bridge]", "[Outro]",
    ]

    static func sectionTagHint(for family: MusicEngineFamily) -> String {
        (family == .yue2 || family == .heartmula ? yue2SectionTags : sectionTags).joined(separator: " ")
    }

    /// What the server accepts for `bpm`. The pane used to offer only the ten
    /// anchors below, so 92 was unaskable while the chat tool could send it.
    static let bpmRange: ClosedRange<Int> = 30...300

    /// (label, bpm). Labels carry the genre anchor so non-musicians can pick.
    static let bpms: [(label: String, bpm: Int)] = [
        ("60 — slow ballad", 60),
        ("75 — downtempo", 75),
        ("85 — hip-hop", 85),
        ("95 — groove", 95),
        ("105 — mid-tempo pop", 105),
        ("120 — pop / house", 120),
        ("128 — EDM", 128),
        ("140 — trap / techno", 140),
        ("160 — punk / footwork", 160),
        ("174 — drum & bass", 174),
    ]

    /// All 24 conventional keys (12 pitch classes × major/minor).
    static let keyscales: [String] = {
        let notes = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        return notes.map { "\($0) major" } + notes.map { "\($0) minor" }
    }()

    /// The character a key is conventionally associated with, so the dropdown
    /// reads like the BPM one (whose labels carry a genre anchor) instead of
    /// asking a non-musician to pick between 24 bare note names.
    ///
    /// These are the common Western associations, not physics — equal
    /// temperament makes every major key acoustically identical to every other,
    /// and the associations survive from unequal historical tunings plus
    /// instrument register and repertoire. Useful as a nudge, not a rule; only
    /// the twelve most-used keys get one, the rest show bare.
    /// One word each. Two-word moods made the longest row
    /// ("A minor — natural, plain sad") wider than any sane menu, and a
    /// truncated label is worse than no label.
    static let keyMoods: [String: String] = [
        "C major": "open",
        "G major": "pastoral",
        "D major": "triumphant",
        "A major": "sunny",
        "E major": "brilliant",
        "F major": "gentle",
        "Bb major": "brassy",
        "Eb major": "heroic",
        "A minor": "plain sad",
        "E minor": "wistful",
        "D minor": "solemn",
        "C minor": "stormy",
        "B minor": "yearning",
        "F# minor": "moody",
        "G minor": "restless",
    ]

    /// "C major — open", or just "C major" where we have no association. The
    /// picker renders this verbatim, so the mood is looked up here; the key name
    /// itself is musical notation and stays Latin.
    static func keyLabel(_ key: String) -> String {
        guard let mood = keyMoods[key] else { return key }
        return L10n.format("%@ — %@", key, L10n.text(mood))
    }

    /// (label, wire value). The engine takes the beats-per-bar number.
    static let timeSignatures: [(label: String, value: String)] = [
        ("4/4", "4"), ("3/4", "3"), ("2/4", "2"), ("6/8", "6"),
    ]
}

/// A reusable named prompt for the Music tab's Examples menus — a built-in
/// starter or a user-saved one (persisted via `MusicPromptLibrary`). Used for
/// BOTH the style-prompt and lyrics fields; `title` is the display + dedup key.
struct MusicPrompt: Codable, Equatable, Identifiable {
    let title: String
    let body: String
    var id: String { title }

    /// Style starters for the pane's Examples menu, per engine family.
    /// ACE-Step reads a one-line genre/mood description and takes tempo, key
    /// and meter from its own controls. Music 3 has none of those controls
    /// (the server 400s the fields) and was trained on a structured caption —
    /// so the caption is the ONLY place its tempo, key and arrangement can be
    /// stated, and a one-liner leaves every one of those to the model.
    static func builtinStyles(for family: MusicEngineFamily) -> [MusicPrompt] {
        switch family {
        case .acestep, .acemusic: return builtinStyles
        case .minimaxMusic3: return music3Styles
        case .yue2: return yue2Styles
        case .heartmula: return heartmulaStyles
        }
    }

    /// Lyrics starters per family: YuE2 was trained on capitalized section
    /// tags ([Verse], [Pre-Chorus]) where the others take lowercase.
    static func builtinLyrics(for family: MusicEngineFamily) -> [MusicPrompt] {
        family == .yue2 || family == .heartmula ? yue2Lyrics : builtinLyrics
    }

    /// HeartMuLa's tag line as training wrote it (paper, Table 6): at most one short tag per category,
    /// in the order genre, timbre, gender, mood, instrument, scene, region, topic; lowercase,
    /// comma-separated with no spaces. One genre only: a second competes with the first.
    static let heartmulaStyles: [MusicPrompt] = [
        MusicPrompt(title: "Pop", body: "pop,bright,female,happy,piano,party"),
        MusicPrompt(title: "Hip-hop", body: "hip-hop,deep,male,confident,drums,workout"),
        MusicPrompt(title: "R&B ballad", body: "r&b,smooth,female,melancholic,synthesizer,night,heartbreak"),
        MusicPrompt(title: "Rock", body: "rock,raspy,male,energetic,electric guitar,driving"),
        MusicPrompt(title: "Folk", body: "folk,warm,male,nostalgic,acoustic guitar,campfire,memory"),
        MusicPrompt(title: "Latin", body: "pop,sweet,female,joyful,guitar,beach,latin,love"),
    ]

    /// YuE2 takes a comma-separated tag line: language or genre first, then
    /// instruments, mood and the lead vocal. Three are the model card's own.
    static let yue2Styles: [MusicPrompt] = [
        MusicPrompt(title: "City pop",
            body: "City Pop, upbeat, danceable, groovy bass, electric guitar, synth, energetic, joyful, neon city night"),
        MusicPrompt(title: "Jazz-funk",
            body: "Jazz-funk, warm lead vocal, Rhodes piano, electric bass, tight drums"),
        MusicPrompt(title: "Jazz ballad",
            body: "Jazz, expressive lead vocal, piano, tenor saxophone, upright bass, brushed drums, no guitar, spacious modern harmony"),
        MusicPrompt(title: "Indie pop",
            body: "English, indie pop, bright acoustic guitar, soft drums, warm lead vocal"),
    ]

    /// The model card's own demo lyrics (今晚不眠), and a short English song
    /// in the same shape.
    static let yue2Lyrics: [MusicPrompt] = [
        MusicPrompt(title: "Short song (English)", body: """
            [Verse]
            Soft morning light is touching the window
            Coffee on the table and the radio low
            I hear your footsteps coming down the hall
            Every little moment feels like it is all

            [Chorus]
            Stay with the rhythm, let it carry us home
            We are not alone, we are not alone
            Sing it to the sky and it will sing right back
            Stay with the rhythm, never look back

            [Outro]
            Stay with the rhythm, let it carry us home
            """),
        MusicPrompt(title: "今晚不眠 (Mandarin)", body: """
            [Intro]

            [Verse]
            路灯眨着眼睛 偷看谁的身影
            街道哼着小调 节奏多轻盈
            晚风染成霓虹 吹乱发际线
            脚步踩着鼓点 不需要终点

            [Pre-Chorus]
            旋转的唱片 划破了寂静
            气泡在上升 快乐在飞行
            把烦恼抛去 别再去在意
            这里的空气 充满了魔力

            [Chorus]
            今晚不眠 快乐无限
            城市在狂欢 我们在中间
            自由摇摆 光芒盛开
            跟着这节拍 把心打开

            今晚不眠 快乐无限
            城市在狂欢 我们在中间
            自由摇摆 光芒盛开
            跟着这节拍 把心打开

            [Interlude]

            [Bridge]
            像橘子汽水 充满了微醺的甜
            像流星划过 点亮了夜的天
            不需要理由 只要你感觉
            这一刻就是 永恒的瞬间

            [Chorus]
            今晚不眠 快乐无限
            城市在狂欢 我们在中间
            自由摇摆 光芒盛开
            跟着这节拍 把心打开

            [Outro]
            霓虹色的风 吹向那梦
            摇摆
            闪耀
            Yeah
            """),
    ]

    /// Built-in style-prompt starters (genre / mood / instrumentation).
    static let builtinStyles: [MusicPrompt] = [
        MusicPrompt(title: "Synthwave",
            body: "Upbeat 80s synthwave with a driving analog bass line, dreamy lush pads, punchy retro drum machine, and a catchy soaring lead synth melody. Retro-futuristic, neon night-drive mood."),
        MusicPrompt(title: "Lo-fi study beats",
            body: "Chill lo-fi hip hop with a dusty vinyl texture, warm mellow Rhodes piano chords, soft boom-bap drums, gentle tape saturation, and a relaxed nostalgic late-night mood."),
        MusicPrompt(title: "Epic orchestral",
            body: "Epic cinematic orchestral trailer music with thunderous taiko drums, soaring string ostinatos, heroic brass fanfares, and a choir swelling to a triumphant climax."),
        MusicPrompt(title: "Modern pop",
            body: "Bright modern pop with punchy drums, shimmering synths, a bouncy bass groove, and a catchy female vocal hook. Radio-ready, feel-good summer energy."),
        MusicPrompt(title: "Acoustic folk",
            body: "Intimate acoustic folk ballad with fingerpicked guitar, soft warm male vocals, gentle harmonies, and a touch of cello. Quiet fireside atmosphere, honest and tender."),
        MusicPrompt(title: "Stadium rock",
            body: "High-energy stadium rock anthem with crunchy electric guitars, pounding drums, a driving bass, and powerful raspy male vocals building into a huge singalong chorus."),
        MusicPrompt(title: "Deep house",
            body: "Warm deep house with a rolling four-on-the-floor kick, deep sub bass, silky filtered chords, soft vocal chops, and a hypnotic late-night club groove."),
        MusicPrompt(title: "Jazz trio",
            body: "Relaxed late-night jazz trio with brushed drums, walking upright bass, and warm improvised piano. Smoky lounge atmosphere, tender and swinging."),
        MusicPrompt(title: "Trap",
            body: "Hard-hitting trap beat with booming 808 bass, crisp rattling hi-hats, dark atmospheric bells, and punchy snappy snares. Confident, cinematic, modern."),
        MusicPrompt(title: "Cinematic ambient",
            body: "Slow cinematic ambient with evolving warm synth pads, distant piano, soft field-recording textures, and a gentle emotional swell. Spacious, reflective, calm."),
    ]

    /// MiniMax Music 3 captions — the checkpoint's own three-block format
    /// (Global Metadata / Vocal Details / Arrangement) with its labelled
    /// lines, written out in full so a user can edit one line and re-run.
    static let music3Styles: [MusicPrompt] = [
        MusicPrompt(title: "Synthwave", body: """
            Global Metadata
            Basic Attributes: bpm is 118. key is F, and scale is minor. Retro Synthwave / Outrun.
            Global Emotional Progression: Opens cool and mechanical, warms through the first chorus into something wistful and wide-eyed, peaks in a euphoric final chorus, then empties out into calm.
            Application Scenarios & Imagery: A night drive along an empty coastal highway, neon signs smearing past the windscreen.
            Sonics & Production Profile: Wide analog stereo field, warm saturated low end, glassy chorused highs, gated reverb on the snare, a light tape flutter across the whole mix.

            Vocal Details
            Vocal Gender & Timbre: A single female lead, breathy and cool in a comfortable mid register, slightly detached.
            Vocal Style: Long sustained phrases riding over the pulse, conversational in the verses and fully open in the choruses.
            Harmony/Backing Vocals: Octave-up doubles and soft airy thirds in the choruses only.
            Vocal FX: Lush plate reverb and a slow quarter-note delay, always kept intelligible.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: An arpeggiated analog synth runs from the first bar to the last, joined by a soaring lead synth in the choruses.
            Secondary: Analog bass and a punchy drum machine enter at the first verse, warm pads sit underneath, extra percussion arrives for the final chorus.
            Groove & Foundation Progression: A steady eighth-note pulse under a driving four-on-the-floor kick, with the bass locking to the arpeggio and opening into longer notes in the chorus.
            Embellishments, Textures & Spatial FX: Slow filter sweeps open each section, a snare fill lifts the pre-chorus, the bridge drops the drums for a single held pad, and the outro strips back to the arpeggio and tape hiss.
            """),
        MusicPrompt(title: "Lo-fi study beats", body: """
            Global Metadata
            Basic Attributes: bpm is 82. key is Eb, and scale is major. Lo-fi Hip Hop / Chillhop.
            Global Emotional Progression: Nostalgic and unhurried from the first bar, drifting a little brighter in the middle and settling back into stillness.
            Application Scenarios & Imagery: Rain on a window at 2am, a desk lamp, a half-finished page.
            Sonics & Production Profile: Narrow warm mix, rolled-off highs, dusty vinyl crackle throughout, gentle tape saturation and soft sidechain breathing on the pads.

            Vocal Details
            Vocal Gender & Timbre: Largely instrumental — the Rhodes piano carries the melody.
            Vocal Style: Occasional wordless female vocal fragments, soft and half-buried.
            Harmony/Backing Vocals: None beyond those fragments.
            Vocal FX: Heavy low-pass and long reverb, used as texture rather than as a lead.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: Warm mellow Rhodes chords with a loose swung feel, present the whole track.
            Secondary: Soft boom-bap drums and a round upright bass enter after the intro; a muted guitar figure joins in the middle third and drops away for the outro.
            Groove & Foundation Progression: Laid-back swung sixteenths, snare slightly behind the beat, bass walking simply under the chord changes without ever pushing the tempo.
            Embellishments, Textures & Spatial FX: Vinyl crackle and distant room tone run underneath, a tape-stop marks the halfway point, and the final bars fade to crackle alone.
            """),
        MusicPrompt(title: "Epic orchestral", body: """
            Global Metadata
            Basic Attributes: bpm is 96. key is D, and scale is minor. Cinematic Orchestral / Trailer.
            Global Emotional Progression: Ominous and sparse at the start, gathering tension in waves, breaking into a triumphant, overwhelming climax before a quiet, exhausted resolution.
            Application Scenarios & Imagery: An army cresting a ridge at dawn; the last shot before the credits.
            Sonics & Production Profile: Huge concert-hall depth, deep sub-heavy percussion, wide string sections panned across the stage, generous natural reverb tails and enormous dynamic range.

            Vocal Details
            Vocal Gender & Timbre: A mixed choir, no soloist — deep basses under bright sopranos.
            Vocal Style: Wordless sustained vowels in the build, shifting to hard rhythmic syllables at the climax.
            Harmony/Backing Vocals: Dense block harmony doubling the brass line an octave above.
            Vocal FX: Nothing beyond the hall — the space is the effect.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: Low strings open alone with a repeating ostinato that survives every section and returns at the end.
            Secondary: Taiko drums and low brass enter for the first build, horns and full strings for the second, choir and cymbals at the climax, solo cello for the resolution.
            Groove & Foundation Progression: A driving ostinato pulse that doubles in rhythmic density each build, with the percussion moving from a slow half-time thud into hammered eighth notes.
            Embellishments, Textures & Spatial FX: Rising string runs and braams mark each transition, a full silence lands one bar before the climax, and the last thirty seconds decay into a single sustained note.
            """),
        MusicPrompt(title: "Modern pop", body: """
            Global Metadata
            Basic Attributes: bpm is 112. key is A, and scale is major. Contemporary Pop / Dance Pop.
            Global Emotional Progression: Bright and confident from the first line, building anticipation through the pre-chorus and landing on an open, celebratory chorus that gets bigger every time it returns.
            Application Scenarios & Imagery: Windows down in late summer, a city that stays warm after dark.
            Sonics & Production Profile: Loud, tight and radio-forward — punchy compressed drums, a clean wide top end, shimmering synths and a bass that sits right under the vocal.

            Vocal Details
            Vocal Gender & Timbre: A female lead, bright and forward with a light rasp at the top of her range.
            Vocal Style: Rhythmic and clipped in the verses, sustained and belted in the choruses.
            Harmony/Backing Vocals: Stacked thirds and fifths on every chorus line, plus short answering ad-libs between phrases.
            Vocal FX: Tight doubling, a clean short slap delay and a bright plate — polished but not processed into glass.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: A bouncy synth bass and the lead vocal drive the whole song.
            Secondary: Muted plucks and finger snaps carry the verses, full drums and shimmering pad chords land at each chorus, a guitar counter-line appears only in the last chorus.
            Groove & Foundation Progression: A four-on-the-floor kick with an offbeat bass bounce, the verse groove stripped to kick and snaps and the chorus opening into full kit with a clap layer.
            Embellishments, Textures & Spatial FX: Riser sweeps and a drum drop-out set up each chorus, the bridge cuts to vocal and pad alone, and the final chorus adds an octave-up vocal stack.
            """),
        MusicPrompt(title: "Acoustic folk", body: """
            Global Metadata
            Basic Attributes: bpm is 72. key is G, and scale is major. Acoustic Folk / Singer-Songwriter.
            Global Emotional Progression: Intimate and tentative at first, growing in warmth and certainty as the arrangement fills, then returning to the quiet it started in.
            Application Scenarios & Imagery: A wooden room, one microphone, rain outside and a fire that has been going a while.
            Sonics & Production Profile: Close, dry and honest — natural room sound, minimal compression, full mid-range, breaths and string noise left in.

            Vocal Details
            Vocal Gender & Timbre: A male lead, soft and warm in a low-to-mid register, a little air on every phrase.
            Vocal Style: Storytelling delivery, close to the microphone, gentle and unhurried, lifting only slightly at the emotional peak.
            Harmony/Backing Vocals: A single female harmony a third above, entering at the second chorus and staying to the end.
            Vocal FX: A short natural room reverb, nothing else.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: Fingerpicked steel-string acoustic guitar from the first note to the last.
            Secondary: An upright bass joins the first chorus, a cello enters in the second verse and holds long notes underneath, brushed drums arrive only for the final chorus.
            Groove & Foundation Progression: A steady fingerpicked pattern acts as the pulse, with the bass outlining the roots and the brushes adding a soft swing at the end rather than a beat.
            Embellishments, Textures & Spatial FX: Occasional harmonics and a slide into each chorus, one bar of guitar alone before the last verse, and a final chord left to ring out into the room.
            """),
        MusicPrompt(title: "Trap", body: """
            Global Metadata
            Basic Attributes: bpm is 140. key is C#, and scale is minor. Trap / Dark Cinematic Hip Hop.
            Global Emotional Progression: Cold and menacing from the opening bar, tightening as the hats accelerate, opening into a wide, cinematic hook and dropping back to near silence at the close.
            Application Scenarios & Imagery: Empty parking garage, headlights, rain on concrete.
            Sonics & Production Profile: Sub-heavy and modern — long distorted 808s, sharp transient drums, a dark and mostly empty midrange, wide reverb on the melodic layer only.

            Vocal Details
            Vocal Gender & Timbre: A male lead, low and half-spoken, with a relaxed confident delivery.
            Vocal Style: Rhythmic triplet phrasing in the verses, longer melodic lines on the hook.
            Harmony/Backing Vocals: Doubled hook lines an octave down and short ad-libs answering the ends of phrases.
            Vocal FX: Light autotune on the hook only, tight doubling and a dark reverb.

            Arrangement
            Instrument Lifecycle Description (Primary/Secondary Layering):
            Primary: A booming 808 bass and a dark bell melody carry the track end to end.
            Secondary: Rattling hi-hats and snappy snares enter after the intro, a low string pad joins for the hook, and a detuned pluck answers the vocal in the second verse.
            Groove & Foundation Progression: Half-time snare on the third beat against triplet hat rolls that double in speed into each hook, the 808 sliding between roots rather than repeating them.
            Embellishments, Textures & Spatial FX: Reverse cymbals mark transitions, the beat cuts out entirely for two bars before the final hook, and the outro leaves the bell melody alone in the reverb.
            """),
    ]

    /// Built-in lyric templates — ORIGINAL, royalty-free skeletons across the
    /// song types people reach for most, meant as editable starting points.
    /// (These are original placeholder lyrics, NOT reproductions of any
    /// existing song — real lyrics are copyrighted and users add their own.)
    static let builtinLyrics: [MusicPrompt] = [
        MusicPrompt(title: "Pop hook", body: """
            [Verse]
            Woke up with the sunlight spilling on the floor
            Got that feeling something good is knocking at my door
            Phone down, head up, stepping into gold
            Every little moment worth a hundred more

            [Chorus]
            We're alive tonight, hearts on fire
            Dancing till the stars retire
            Turn it up, don't let it fade
            This is the memory we made
            """),
        MusicPrompt(title: "Acoustic ballad", body: """
            [Verse]
            The kettle hums a tired song, the winter's at the door
            Your letters in a shoebox that I don't read anymore
            But the garden that we planted still comes up every spring
            Some things keep their promises without us doing anything

            [Chorus]
            So I'll leave the porch light burning, like the old days
            Half the town away from you, and half a life too late
            If you ever wander home, you won't have to knock
            The door was never locked
            """),
        MusicPrompt(title: "Rock anthem", body: """
            [Verse]
            Concrete under worn-out shoes, we've been running all our lives
            Every no we ever heard just sharpened up our knives
            They said settle, we said never, wrote it on the wall

            [Chorus]
            We are the thunder, hear us roar
            Kicking down that closed door
            Louder than they've ever known
            Tonight we take the throne
            """),
        MusicPrompt(title: "Love song", body: """
            [Verse]
            You found me in the noise of an ordinary day
            Quiet as a Sunday, you just took my breath away
            No grand parade, no fireworks, no scene
            Just your hand in mine and everything between

            [Chorus]
            And I'd choose you, I'd choose you again
            Every version of this world I'm ever in
            Come the highs, come the lows, come whatever's true
            I would still, I would always choose you
            """),
        MusicPrompt(title: "Breakup song", body: """
            [Verse]
            I still take the long way, drive right past your street
            Left your hoodie in the closet, couldn't fold it up so neat
            Everybody says that time is gonna set me free
            But the clocks all move so slow when you're not here with me

            [Chorus]
            So I'm learning how to miss you and let you go
            Two things I never thought that I could hold
            You were half of every plan I ever made
            Now I'm building something new out of the shade
            """),
        MusicPrompt(title: "Party anthem", body: """
            [Verse]
            Lights down low, the whole room starting to move
            Bassline hitting like it's got something to prove
            No worries left outside on the floor
            Hands to the ceiling, then we ask for more

            [Chorus]
            Turn it up, turn it up, let the whole night ring
            We came here to dance, we came here to sing
            Nobody's tired, nobody's slow
            Tonight we let it all go
            """),
    ]
}

/// Pure helpers for the Music tab's saved-prompt library. Deduped by title
/// (case-sensitive), newest-first; uncapped (prompts are small text).
enum MusicPromptStore {
    /// Auto-title from a body: the first non-empty, non-`[section]` line,
    /// collapsed and capped at 40 chars. "" → "Untitled".
    static func autoTitle(from body: String) -> String {
        let lines = body.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
        let first = lines.first { line in
            !line.isEmpty && !(line.hasPrefix("[") && line.hasSuffix("]"))
        } ?? ""
        let collapsed = first.split(whereSeparator: { $0 == " " || $0 == "\t" }).joined(separator: " ")
        if collapsed.isEmpty { return "Untitled" }
        if collapsed.count > 40 {
            return String(collapsed.prefix(40)).trimmingCharacters(in: .whitespaces) + "…"
        }
        return collapsed
    }

    /// Front-insert `prompt`, removing any earlier entry with the same title.
    static func adding(_ prompt: MusicPrompt, to list: [MusicPrompt]) -> [MusicPrompt] {
        var out = list
        out.removeAll { $0.title == prompt.title }
        out.insert(prompt, at: 0)
        return out
    }

    static func removing(title: String, from list: [MusicPrompt]) -> [MusicPrompt] {
        list.filter { $0.title != title }
    }
}
// MARK: - Requests

struct ImageGenRequest {
    var model: ImageModelPreset
    var prompt: String
    var seed: Int = -1
    var width: Int
    var height: Int
    var steps: Int
    /// Keep the model resident after this generation (default off → unload
    /// when done, freeing GPU memory). On → instant reuse for the next gen.
    var keepResident: Bool = false
    /// Set when the pane picked a network model: the LAN routing id
    /// (`<model>@<peer>`). The gen service then skips local resolve/load/
    /// unload — the hosting Mac loads on demand and manages its own memory.
    var lanModelId: String? = nil
    /// Image-to-image: path to a source PNG/JPEG. The server resizes it to the
    /// requested resolution, VAE-encodes it, and partially renoises.
    var initImagePath: String? = nil
    /// How far to renoise the source (1 = ignore it, low = small change).
    /// Only meaningful with `initImagePath` in variation mode.
    var strength: Double = 0.6
    /// Instruction editing (FLUX.2 only): condition on the source as a clean
    /// in-context reference — "make the hair blue" keeps the same person.
    /// false = variation (renoise) mode.
    var editMode: Bool = false
    /// Extra in-context reference images for edit mode (FLUX.2
    /// multi-reference): "replace the face in image 1 with the face from
    /// image 2". Sent as `ref_images` beside the primary source; the server
    /// takes at most `ImageModelPreset.maxReferenceImages`.
    var refImagePaths: [String] = []
    /// Conditioning rebalance (Advanced): global multiplier on the prompt
    /// embeddings. 1.0 = off.
    var condGain: Double = 1.0
    /// Conditioning rebalance (Advanced): per-tapped-encoder-layer weights as
    /// the user typed them — comma/space separated, `condWeightCount` values
    /// (12 for Krea, 3 for FLUX). Empty = off.
    var condWeightsText: String = ""
    /// Style LoRAs (Advanced): stacked `.safetensors` adapters applied to the
    /// DiT at runtime (sent as `lora_paths`/`lora_scales` — mirrors mflux).
    /// Empty = none. Rows with an empty `path` are dropped before sending.
    var loras: [LoraAdapter] = []
    /// Classifier-free guidance (Advanced, `model.supportsGuidance` only);
    /// nil = the backend's own default (`defaultGuidance`).
    var guidanceScale: Double? = nil
    /// What to steer AWAY from — only meaningful alongside `guidanceScale`
    /// != 1.0. Empty = the server's own unconditioning (empty-string prompt).
    var negativePrompt: String = ""
    /// Per-step latent previews (`preview`). Off by default so clients that never
    /// opt in pay no per-step x0 solve or host copy.
    var livePreview: Bool = false
}

extension ImageModelPreset {
    /// Number of tapped text-encoder layers the backend fuses — the count
    /// `cond_weights` must supply (Krea stacks 12 layers; FLUX concatenates 3;
    /// Mage-Flow uses the single final hidden state — no rebalance, matching
    /// gen.zig `condWeightCount` == 0, so the rebalance UI hides).
    var condWeightCount: Int {
        switch variant {
        case .krea2Turbo, .krea2Raw: return 12
        case .mageFlowTurbo, .mageFlowEditTurbo, .qwenImage21, .qwenImage21Turbo, .mossImage, .minimaxH3Image, .mingImage: return 0
        default: return 3
        }
    }

    /// The grid this backend samples on, mirroring `gen.zig`'s per-backend
    /// clamps. Derived from the variant, never from the id: a new preset of an
    /// existing variant inherits the right grid instead of defaulting to one.
    var resolutionGrid: ResolutionGrid {
        switch variant {
        // `clampKreaDim` — VAE ×8 + DiT patch ×2. Mage-Flow is native-resolution
        // with a ×16 VAE downsample and shares the same clamp server-side.
        case .krea2Turbo, .krea2Raw, .mageFlowTurbo, .mageFlowEditTurbo, .qwenImage21, .qwenImage21Turbo, .mossImage:
            return ResolutionGrid(alignment: 16, minDim: 256, maxDim: 2048)
        // `clampFluxDim` — klein's /32 crop granularity, 1536 covering the
        // widest preset edge.
        case .flux2Klein4B, .flux2Klein9B, .flux2Klein9BBase:
            return ResolutionGrid(alignment: 32, minDim: 256, maxDim: 1536)
        // The plugin resizes its 32-pixel canvas back to the requested size, so nothing is rounded.
        case .minimaxH3Image:
            return ResolutionGrid(alignment: 1, minDim: 16, maxDim: 6272)
        // The release's buckets: /16 sides from 256 (4:1 at 512²) to 4096 (4:1 at 2048²).
        case .mingImage:
            return ResolutionGrid(alignment: 16, minDim: 256, maxDim: 4096)
        }
    }

    /// Instruction editing (in-context reference conditioning) is a trained
    /// capability: FLUX.2-klein, the Mage-Flow-Edit checkpoint, and
    /// Qwen-Image-2.1 (a unified t2i + edit checkpoint). Krea and Mage-Flow
    /// Turbo (txt2img) can only do renoise variations.
    var supportsReferenceEdit: Bool {
        switch variant {
        case .flux2Klein4B, .flux2Klein9B, .flux2Klein9BBase, .mageFlowEditTurbo, .qwenImage21, .qwenImage21Turbo,
             .minimaxH3Image, .mingImage:
            return true
        case .krea2Turbo, .krea2Raw, .mageFlowTurbo, .mossImage:
            return false
        }
    }

    /// Reference images an edit takes beside the source — the server's
    /// `gen.editRefCap` minus the source itself (10 total for Qwen-Image, 4
    /// for the other editors).
    var maxReferenceImages: Int {
        switch variant {
        case .qwenImage21, .qwenImage21Turbo: return 9
        case .minimaxH3Image: return 15
        case .mingImage: return 0
        default: return 3
        }
    }

    /// Real classifier-free guidance (`guidance_scale` + negative prompt) —
    /// `gen.ImageEngine.supportsGuidance()` is FLUX-generic server-side (1.0
    /// is a no-op there), but only the undistilled base checkpoint has an
    /// unconditional pathway worth opposing a prompt against; distilled klein
    /// collapsed it into the weights, so the field stays hidden for it.
    /// Qwen-Image-2.1 is undistilled too: 1.0 (its recommended default) runs
    /// one forward per step, anything else two.
    var supportsGuidance: Bool {
        variant == .flux2Klein9BBase || variant == .qwenImage21 || variant == .mossImage || variant == .krea2Raw
    }

    /// The server's `guidance_scale` when the request omits it
    /// (`gen.ImageEngine.defaultGuidance`): MOSS-Image's authors run CFG 3, Krea 2 Raw Krea's cfg 3.5 (4.5 here).
    var defaultGuidance: Double {
        switch variant {
        case .mossImage: return 3.0
        case .krea2Raw: return 4.5
        default: return 1.0
        }
    }

    /// The negative tags MOSS-Image's guide recommends; the pane pre-fills them
    /// and chat generations send them.
    var defaultNegativePrompt: String {
        variant == .mossImage ? "nsfw, worst quality, bad anatomy, watermark, jpeg artifact" : ""
    }

    // ── Capability flags: what the Advanced panel is allowed to offer ──
    // Each mirrors a CONCRETE server-side fact, because a control the backend
    // ignores is worse than a missing one — the user pays for a setting that
    // silently does nothing (Mage-Flow shipped with five of them).

    /// Renoise variations (`image` + `strength`) need the backend's VAE encoder
    /// — `gen.ImageEngine.supportsImg2Img`. Mage-Flow has no variation path at
    /// all: sending a source without `mode:"edit"` is a 400.
    var supportsImg2Img: Bool {
        switch variant {
        case .mageFlowTurbo, .mageFlowEditTurbo, .mossImage, .minimaxH3Image, .mingImage: return false
        default: return true
        }
    }

    /// Runtime LoRA adapters attach to the DiT (`gen.ImageEngine.setLoras`).
    /// Mage-Flow has no LoRA path, so a picked adapter matches 0 modules → 400.
    var supportsLoRA: Bool {
        switch variant {
        case .mageFlowTurbo, .mageFlowEditTurbo, .minimaxH3Image, .mingImage: return false
        default: return true
        }
    }

    /// Steps are a real knob only where the schedule isn't distilled shut.
    /// Mage-Flow Turbo is distillation-fixed at 4: measured on an M-series Mac,
    /// 8 steps costs 2× and 12 costs 4× for a DIFFERENT image, not a better one.
    var stepsAreFixed: Bool {
        switch variant {
        case .mageFlowTurbo, .mageFlowEditTurbo, .qwenImage21Turbo, .minimaxH3Image: return true
        default: return false
        }
    }

    /// The pack's own sampling grid sets the step count server-side, so a
    /// `steps` field would be a control that does nothing.
    var stepsSetByCheckpoint: Bool { variant == .qwenImage21Turbo || variant == .minimaxH3Image }

    /// The Steps control's top: Krea 2 Raw's own tiers run past 50 (the server takes up to 100).
    var maxSteps: Int { variant == .krea2Raw ? 100 : 50 }

    /// An edit is sized from the picture (Ming-Image: its aspect at about 1 MP); the server refuses a `size`.
    var editSizedBySource: Bool { variant == .mingImage }

    /// Per-step Latent2RGB previews during sampling (all families except Mage-Flow).
    var supportsLivePreview: Bool {
        switch variant {
        case .mageFlowTurbo, .mageFlowEditTurbo: return false
        default: return true
        }
    }

    /// The fixed step count for a distilled preset (its `.good` profile).
    var fixedSteps: Int { settings(.good).steps }

    /// MiniMax-H3-Image's prompts name the pictures of an edit `<Picture i>`, as its release does.
    var namesPicturesInPrompt: Bool { variant == .minimaxH3Image }

    /// How the prompt refers to the n-th picture of an edit (the source is 1).
    func referenceName(_ n: Int) -> String { namesPicturesInPrompt ? "<Picture \(n)>" : "image \(n)" }

    /// Lays out whole pages of text (infographics, slides, posters), verified
    /// live: the Infographics templates and Enhance's layout rules follow it.
    var rendersDenseText: Bool { variant == .qwenImage21 || variant == .qwenImage21Turbo }

    /// Starter prompts for the Examples menu, for the mode the pane is in.
    /// An instruction-tuned editor's repertoire IS its prompt vocabulary — the
    /// only way to discover that it can produce a depth map or de-rain a photo
    /// is to be shown the sentence that does it.
    func promptExamples(editing: Bool) -> [ImagePromptExampleGroup] {
        if variant == .minimaxH3Image && !editing { return [ImagePromptExamples.minimaxH3] }
        guard editing && supportsReferenceEdit else {
            if variant == .mossImage { return ImagePromptExamples.textToImage + [ImagePromptExamples.mossImage] }
            return rendersDenseText ? ImagePromptExamples.textToImage + [ImagePromptExamples.infographics]
                                    : ImagePromptExamples.textToImage
        }
        switch variant {
        case .mageFlowEditTurbo: return ImagePromptExamples.mageFlowEdit
        default: return ImagePromptExamples.genericEdit
        }
    }

    /// The resolution menu for the current mode. In EDIT mode an edit-capable
    /// model offers "Match source" first — the reference pipeline's default and
    /// the only choice that can't distort the picture the user handed over.
    func resolutionOptions(editMode: Bool) -> [ResolutionOption] {
        if editMode && editSizedBySource { return [.matchSource] }
        let base = (editMode && supportsReferenceEdit) ? [.matchSource] + resolutions : resolutions
        // Last, so the fixed buckets stay the obvious pick and the fields only
        // appear for someone who went looking for them.
        return base + [.custom]
    }

    /// Keep a persisted selection valid when the mode changes (leaving edit mode
    /// removes "Match source" from the menu — a stale selection would otherwise
    /// leave the picker showing nothing).
    func validResolution(_ current: ResolutionOption, editMode: Bool) -> ResolutionOption {
        let opts = resolutionOptions(editMode: editMode)
        return opts.contains(current) ? current : (editMode && supportsReferenceEdit ? .matchSource : defaultResolution)
    }
}

extension ImageGenRequest {
    /// Number of values `condWeightsText` must supply — one per tapped text
    /// encoder layer (Krea stacks 12 layers; FLUX concatenates 3).
    var condWeightCount: Int { model.condWeightCount }

    /// Parse a comma/space-separated weights string → doubles. Empty tokens
    /// are skipped; any unparseable token (or no tokens) → nil.
    static func parseCondWeights(_ text: String) -> [Double]? {
        let tokens = text.split(whereSeparator: { $0 == "," || $0.isWhitespace })
        guard !tokens.isEmpty else { return nil }
        var out: [Double] = []
        out.reserveCapacity(tokens.count)
        for t in tokens {
            guard let v = Double(t), v.isFinite else { return nil }
            out.append(v)
        }
        return out
    }
}

struct VideoGenRequest {
    var model: VideoModelPreset
    var prompt: String
    var seed: Int = 42
    var width: Int
    var height: Int
    var numFrames: Int
    var fps: Int
    var mode: VideoPipelineMode
    var steps: Int
    var cfgScale: Double
    var stgScale: Double = 0.0
    /// Optional first-frame image for image-to-video conditioning — supported
    /// by every pipeline mode (the server VAE-encodes it and pins it as the
    /// clean first latent frame).
    var firstFrameImagePath: String? = nil
    /// Optional last-frame image (H3 fl2va): the frame the clip lands on. The
    /// first frame sets the geometry and this one follows it, so a pair with
    /// mismatched aspects still produces a clean landing.
    var lastFrameImagePath: String? = nil
    /// Optional speech/audio clip for audio-to-video: the soundtrack is frozen
    /// as conditioning (voices, lip sync and performance follow it) and the
    /// ORIGINAL clip is muxed into the mp4. Any AVFoundation-readable format;
    /// forces a two-stage pipeline.
    var audioPath: String? = nil
    /// Keep the model resident after this generation (default off → unload).
    var keepResident: Bool = false
    /// Max-quality opt-out of the server's fast recipe ("fast": false — every
    /// forward dense, ~2.8x slower at 768p, "just a smidge better").
    var bestQuality: Bool = false
    /// Decode the final latent with LTX's DiffVAE instead of the conv decoder
    /// ("decoder": "diffusion"). Only sent on a preset that declares it.
    var diffusionDecoder: Bool = false
    /// Set when the pane picked a network model: the LAN routing id
    /// (`<model>@<peer>`). The gen service then skips local resolve/load/
    /// unload — the hosting Mac loads on demand and manages its own memory.
    var lanModelId: String? = nil
    /// Style LoRAs (Advanced): stacked `.safetensors` adapters applied to the
    /// DiT at runtime (sent as `lora_paths`/`lora_scales` — mirrors mflux).
    /// Empty = none. Rows with an empty `path` are dropped before sending.
    var loras: [LoraAdapter] = []
    /// Turbo distillation LoRA (H3 fl2va): 4-step sampling, fast recipe off.
    var turbo: Bool = false
    /// Chained windows (H3 fl2va): number of `numFrames`-frame windows joined
    /// by keyframe conditioning. 1 = a single ordinary window.
    var chainWindows: Int = 1
    /// Steps for LTX's two-stage refine pass (`stage2_steps`). 0 = Auto, which
    /// is the server's own "all 3" — sent only when the user picks a number,
    /// so the absent field keeps meaning the default everywhere.
    var stage2Steps: Int = 0
    /// Audio-guidance strength for audio-to-video (`cfg_audio_scale`). Only
    /// meaningful with a clip attached: without one there is no audio guider
    /// to scale.
    var cfgAudioScale: Double = 7.0
    /// ref2va references (REF2VA pack only). Images the generation follows for
    /// character/style, clips for motion and scene, audio for voice and score.
    /// Paths, resolved to base64 at request time.
    var refImagePaths: [String] = []
    var refVideoPaths: [String] = []
    var refAudioPaths: [String] = []
    /// How a reference IMAGE is sized. `.match` scales it (down only) to the
    /// generation's pixel area; `.max` uses a 2048 short edge for identity
    /// fidelity and is several times slower — reference tokens ride through
    /// every sampling step.
    var refImageSize: RefImageSizing = .match
    /// Per-step latent previews (`preview`). Off by default: it is not free
    /// (an x0 solve and a host copy of the previewed frames, per step), so the
    /// absent field keeps meaning "no previews" for every other client too.
    var livePreview: Bool = false
}

/// ref2va references already encoded for the wire. Kept apart from
/// `VideoGenRequest` (which holds PATHS) so `requestBody` stays pure — reading
/// files and pulling frames out of a movie is the caller's job.
struct VideoRefPayloads {
    /// One reference clip: its base64 PNG frames and, optionally, the base64
    /// WAV soundtrack that belongs to it. The soundtrack rides ON the clip
    /// rather than in a parallel array, so a silent clip cannot shift the
    /// pairing of the ones that have sound.
    struct Video {
        var frames: [String]
        var audio: String?
    }
    var images: [String] = []
    var videos: [Video] = []
    var audios: [String] = []

    var isEmpty: Bool { images.isEmpty && videos.isEmpty && audios.isEmpty }
}

/// `ref_image_size` on the wire.
enum RefImageSizing: String, CaseIterable, Hashable, Codable {
    case match, max

    var label: String {
        switch self {
        case .match: return "Match generation size"
        case .max:   return "Maximum detail (several times slower)"
        }
    }
}

struct AudioGenRequest {
    var model: AudioModelPreset
    /// The text to speak.
    var text: String
    /// Path to a normalized 24 kHz mono WAV of the voice to clone. `nil` falls
    /// back to the model's default voice (no cloning).
    var refAudioPath: String? = nil
    /// Transcript of the reference clip. Optional — supplying it can make voice
    /// cloning more stable.
    var refText: String = ""
    /// Playback speed multiplier.
    var speed: Double = 1.0
    /// Sampling temperature — higher is more expressive/varied.
    var temperature: Double = 0.7
    /// Keep the model resident after this generation (default off → unload).
    var keepResident: Bool = false
    /// Max-quality opt-out of the server's fast recipe ("fast": false — every
    /// forward dense, ~2.8x slower at 768p, "just a smidge better").
    var bestQuality: Bool = false
    /// Set when the pane picked a network model: the LAN routing id
    /// (`<model>@<peer>`). The gen service then skips local resolve/load/
    /// unload — the hosting Mac loads on demand and manages its own memory.
    var lanModelId: String? = nil

    /// The reference clip this request may actually send: a model with its own
    /// built-in voices takes no `ref_audio` (a named 400 server-side), and a
    /// clip left behind by a model switch must not reach one from the pane OR
    /// from the chat tool. Nil for no clip and for a model that cannot clone.
    static func clonableReference(_ request: AudioGenRequest) -> String? {
        guard request.model.supportsCloning else { return nil }
        guard let path = request.refAudioPath, !path.isEmpty else { return nil }
        return path
    }
}

struct MusicGenRequest {
    var model: MusicModelPreset
    /// Style/genre/mood description — the "in the style of…" prompt.
    var prompt: String
    /// Optional lyrics; empty → the server's "[Instrumental]" convention.
    var lyrics: String = ""
    /// Wordless track. Sent as `instrumental: true` with the lyrics field
    /// OMITTED — the server names the pair a 400 on both backends, and on
    /// Music 3 an omitted lyrics field is the only spelling it accepts.
    var instrumental: Bool = false
    /// Vocal language code ("en", "zh", …) — only meaningful with lyrics.
    var vocalLanguage: String = "en"
    /// Optional musical metadata; nil/empty → the model decides ("N/A").
    var bpm: Int? = nil
    var keyscale: String = ""
    var timesignature: String = ""
    /// Track length in seconds (server-valid 10–600).
    var durationSeconds: Int = 60
    /// YuE2: send no cap, so the model ends the song after the last lyric instead of being cut at
    /// `durationSeconds`. Ignored by models that make exactly the length asked.
    var autoLength: Bool = false
    /// -1 = fresh random seed per generation.
    var seed: Int = -1
    /// Flow-match refinement passes; nil = the server's own default. Only sent
    /// on backends whose `supportsSteps` is true.
    var steps: Int? = nil
    /// Keep the model resident after this generation (default off → unload).
    var keepResident: Bool = false
    /// YuE2: whether the model plans a score first, and the ABC text that
    /// replaces its own plan (empty = let it write one). Only sent where
    /// `supportsScore`.
    var plan: MusicPlan = .full
    var score: String = ""
    /// Max-quality opt-out of the server's fast recipe ("fast": false — every
    /// forward dense, ~2.8x slower at 768p, "just a smidge better").
    var bestQuality: Bool = false
    /// Optional reference clip (48 kHz stereo WAV prepared by
    /// `AudioReference.referenceWav`) whose style/timbre the track follows.
    /// Only sent where `supportsReferenceAudio`.
    var refAudioPath: String? = nil
    /// What the track is made FROM. Anything but `.text2music` needs
    /// `srcAudioPath` and is only sent where `supportsSourceAudio`.
    var task: MusicTask = .text2music
    /// The cover / complete source (48 kHz stereo WAV, full length — the
    /// server makes the track exactly as long as this clip).
    var srcAudioPath: String? = nil
    /// Cover: share of the denoise steps that follow the source (1 = all).
    var coverStrength: Double = 1.0
    /// Cover: start from a blend with the source instead of pure noise (0 = off).
    var coverNoiseStrength: Double = 0.0
    /// Complete: instruments to add, from `MusicTask.trackClasses`; empty =
    /// the model decides.
    var trackClasses: [String] = []
    /// HeartMuLa's sampler (`supportsSampling`); nil = the server default, omitted.
    var cfgScale: Double? = nil
    var temperature: Double? = nil
    var topK: Int? = nil
    /// Set when the pane picked a network model: the LAN routing id
    /// (`<model>@<peer>`). The gen service then skips local resolve/load/
    /// unload — the hosting Mac loads on demand and manages its own memory.
    var lanModelId: String? = nil
}

/// ACE-Step generation tasks (server `task`). Raw values are the wire spelling.
enum MusicTask: String, CaseIterable, Codable {
    case text2music, cover, complete

    var label: String {
        switch self {
        case .text2music: return "Text to music"
        case .cover: return "Cover"
        case .complete: return "Vocal to BGM"
        }
    }
    var needsSource: Bool { self != .text2music }

    /// The instrument vocabulary the `complete` instruction accepts (the
    /// server refuses anything else by name).
    static let trackClasses = ["woodwinds", "brass", "fx", "synth", "strings", "percussion",
                               "keyboard", "guitar", "bass", "drums", "backing_vocals", "vocals"]
}

struct Model3DGenRequest {
    var model: Model3DModelPreset
    /// Path to the source photo (PNG/JPEG). The subject is cut out and
    /// composited on white before encoding (the reference pipeline's rembg step).
    var photoPath: String
    /// Denoising steps for the shape flow.
    var steps: Int = 30
    /// Classifier-free guidance scale.
    var guidanceScale: Double = 5.0
    /// Marching-cubes octree resolution — higher = finer mesh, more memory/time.
    var octreeResolution: Int = 384
    /// Generation seed. -1 → a random seed is drawn per request.
    var seed: Int = -1
    /// Keep the model resident after this generation (default off → unload).
    var keepResident: Bool = false
    /// Max-quality opt-out of the server's fast recipe ("fast": false — every
    /// forward dense, ~2.8x slower at 768p, "just a smidge better").
    var bestQuality: Bool = false
    /// Set when the pane picked a network model: the LAN routing id
    /// (`<model>@<peer>`). The gen service then skips local resolve/load/
    /// unload — the hosting Mac loads on demand and manages its own memory.
    var lanModelId: String? = nil
    /// Run the P2 paint stage (full PBR texture) after shape generation.
    /// Off by default until the paint port is validated end to end.
    var texture: Bool = false
    /// TRELLIS.2 only: the cascade resolution (1024, or 1536 for a finer mesh).
    var trellisResolution: Int = 1024
    /// TRELLIS.2 only: faces kept after decimation.
    var decimationTarget: Int = 300_000
    /// TRELLIS.2 only: side of the baked texture, pixels.
    var textureSize: Int = 2048
    /// TRELLIS.2 and Pixal3D: how shiny the model looks (`.model` sends nothing).
    var finish: Model3DFinish = .model
    /// Idol only: sampler steps, guidance, Gaussians generated and the kind of picture.
    var splatSteps: Int = 50
    var splatGuidance: Double = 3.0
    var splatGaussians: Int = 262_144
    var splatPhoto: Model3DPhotoKind = .render
    /// Refine the generated mesh with Direct3D-V3 from the same photo (`.off` keeps it as generated).
    var refine: Model3DRefine = .off
}

// MARK: - RAM checks

enum RAMChecker {
    /// Total physical memory in GB. Used for the rough "do you have enough
    /// RAM for this model" gate shown before generation starts.
    static var totalGB: Int {
        Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))
    }

    /// Free + inactive memory in GB (pages we can reclaim without paging).
    /// Close enough for the "do you have headroom" gate before kicking a
    /// multi-GB model load.
    ///
    /// Was a `/usr/bin/vm_stat` subprocess; now `host_statistics64` directly
    /// (`SystemMetrics.availableBytes`), which vm_stat is itself a printer for.
    /// The binary isn't reachable inside the App Sandbox container.
    static var availableGB: Int {
        let bytes = SystemMetrics.availableBytes()
        guard bytes > 0 else { return totalGB } // kernel query failed; assume headroom
        return Int(bytes / (1024 * 1024 * 1024))
    }

    /// Frame count a run can safely fit at the chosen resolution.
    ///
    /// The formula below is LTX's — a fixed load cost plus roughly 12 GB per
    /// megapixel per 100 frames of VAE decode staging — and it was applied to
    /// EVERY video backend. On H3 that is not an approximation, it is a
    /// different model: the frame-dependent term there is the fast recipe's
    /// attention-broadcast cache, so the LTX formula computed 677 frames on a
    /// 128 GB Mac (warning never fires) and 32 on a 48 GB one (below H3's own
    /// 124-frame floor, so it fires always). A backend with its own memory
    /// model answers for itself.
    static func safeFrameCap(model: VideoModelPreset, width: Int, height: Int, available: Int,
                             fast: Bool = true) -> Int {
        if model.backend == .minimaxH3 {
            return H3Plan.frameCap(model: model, width: width, height: height,
                                   availableGB: available, fast: fast)
        }
        let pixelMP = Double(width * height) / 1_000_000.0
        let headroom = max(0, available - model.approxRAMGB)
        let perHundred = max(2.0, pixelMP * 12.0)
        let framesByRAM = Int((Double(headroom) / perHundred) * 100)
        return min(model.maxFrames, max(9, framesByRAM))
    }
}
