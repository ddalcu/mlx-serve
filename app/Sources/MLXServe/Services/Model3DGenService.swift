import Foundation
import SwiftUI
import AppKit

/// Drives single-image-to-3D generation (Hunyuan3D 2.1 shape stage) on the
/// native mlx-serve server. Mirrors `ImageGenService` / `AudioGenService`: same
/// `Phase` lifecycle, same JSON-event stream, writes a `.glb` under
/// `~/.mlx-serve/generations/models3d`.
///
/// The source photo's subject is cut out and composited on white (`SubjectCutout`)
/// off the main actor before base64 encoding — matching the reference pipeline's
/// rembg step. The engine returns the GLB bytes in the `complete` event.
@MainActor
final class Model3DGenService: ObservableObject {

    enum Phase: Equatable {
        case idle
        case running(step: Int, total: Int, message: String)
        case completed(path: String)
        case failed(String)
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var recent: [String] = []  // recent output paths, newest first
    @Published private(set) var log: [String] = []

    private var task: Task<Void, Never>?
    private let api = APIClient()

    init() {
        loadRecent()
    }

    var isRunning: Bool {
        if case .running = phase { return true }
        return false
    }

    /// Generate through the ONE main server: ensure it's running (headless if
    /// needed), load the 3D model on demand, stream `/v1/3d/generations`, save
    /// the returned GLB, then unload unless the user pinned "Keep loaded".
    func generate(_ request: Model3DGenRequest, server: ServerManager) {
        guard !request.photoPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            phase = .failed("Choose a photo first.")
            return
        }
        guard request.lanModelId != nil || ServerManager.resolveModelDir(repo: request.model.repo) != nil else {
            phase = .failed("Model \(request.model.repo) isn't available locally. Convert it first.")
            return
        }

        task?.cancel()
        phase = .running(step: 0, total: request.steps, message: L10n.text("Loading model…"))
        log = []

        let outputPath = Self.makeOutputPath(photoPath: request.photoPath)
        let photoPath = request.photoPath
        let keepsAlpha = request.model.family.cutoutKeepsAlpha
        let rawPhoto = request.model.family.sendsRawPhoto
        let steps = request.steps
        // Send a concrete seed so "random" (-1) actually varies per run.
        let seedToSend = request.seed >= 0 ? request.seed : Int.random(in: 0...0xFFFF_FFFF)
        let keep = request.keepResident

        task = Task {
            var loadedId: String? = nil
            func releaseIfNeeded() async {
                if !keep, let id = loadedId { try? await server.unloadModel(id: id) }
            }
            do {
                // Subject cutout + base64 OFF the main actor: reading a multi-MB
                // photo and running Vision synchronously would block the UI
                // (VideoGenService's first-frame pattern). Falls back to the raw
                // bytes if Vision finds no subject — the server composites
                // alpha-on-white itself.
                let imageB64: String? = await Task.detached(priority: .userInitiated) {
                    guard let raw = try? Data(contentsOf: URL(fileURLWithPath: photoPath)) else { return nil }
                    if rawPhoto { return raw.base64EncodedString() }
                    let cut = keepsAlpha ? SubjectCutout.cutoutKeepingAlpha(imageData: raw) : SubjectCutout.cutoutOnWhite(imageData: raw)
                    return cut.base64EncodedString()
                }.value
                guard let imageB64 else {
                    phase = .failed("Couldn't read the photo. Pick a PNG or JPEG.")
                    return
                }
                let (port, modelId, unloadId) = try await server.prepareGenModel(
                    lanModelId: request.lanModelId, repo: request.model.repo)
                loadedId = unloadId
                if Task.isCancelled { await releaseIfNeeded(); phase = .idle; return }
                // SSE: per-step `progress` events drive a determinate bar, then a
                // `complete` event carries the GLB as base64.
                var glb: Data? = nil
                let genJson = Self.requestJson(for: request, modelName: modelId, imageB64: imageB64, seed: seedToSend)
                for try await ev in api.streamGeneration(
                    port: port, path: "/v1/3d/generations",
                    json: genJson) {
                    switch ev["type"] as? String {
                    case "progress":
                        let step = ev["step"] as? Int ?? 0
                        let total = ev["total"] as? Int ?? steps
                        let stage = ev["stage"] as? String ?? L10n.text("Generating")
                        phase = .running(step: step, total: max(total, 1),
                                         message: L10n.format("%@…", L10n.text(stage)))
                    case "complete":
                        glb = Self.decodeGlb(ev)
                    case "error":
                        await releaseIfNeeded()
                        phase = .failed(ev["message"] as? String ?? L10n.text("Generation failed."))
                        return
                    default:
                        break
                    }
                }
                await releaseIfNeeded()
                guard let glb, glb.count > 12 else {
                    phase = .failed("Server returned no 3D model data.")
                    return
                }
                try save(glb, to: outputPath)
                // The mesh as generated stays on the shelf; the refined one is shown.
                if request.refine != .off && request.model.family.refinable {
                    let refined = try await runRefine(glb: glb, photoPath: photoPath, level: request.refine, keep: keep, server: server)
                    try save(refined, to: Self.refinedPath(for: outputPath))
                }
            } catch is CancellationError {
                await releaseIfNeeded()
                phase = .idle
            } catch {
                await releaseIfNeeded()
                phase = .failed(error.localizedDescription)
            }
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
    }

    // MARK: - Refine (Direct3D-V3)

    /// Refine a finished mesh from the photo it was made from, without generating it again.
    func refine(glbPath: String, photoPath: String, level: Model3DRefine, keepResident: Bool, server: ServerManager) {
        guard level != .off, let glb = FileManager.default.contents(atPath: glbPath) else { return }
        task?.cancel()
        log = []
        task = Task {
            do {
                let refined = try await runRefine(glb: glb, photoPath: photoPath, level: level, keep: keepResident, server: server)
                try save(refined, to: Self.refinedPath(for: glbPath))
            } catch is CancellationError {
                phase = .idle
            } catch {
                phase = .failed(error.localizedDescription)
            }
        }
    }

    /// Loads the refiner (the mesh model is released first), streams its stages with a live ETA, unloads it.
    private func runRefine(glb: Data, photoPath: String, level: Model3DRefine, keep: Bool, server: ServerManager) async throws -> Data {
        phase = .running(step: 0, total: 1, message: L10n.text("Loading refiner…"))
        // The refiner crops to the subject's alpha, whichever cutout the mesh model was given.
        let imageB64: String? = await Task.detached(priority: .userInitiated) {
            guard let raw = try? Data(contentsOf: URL(fileURLWithPath: photoPath)) else { return nil }
            return SubjectCutout.cutoutKeepingAlpha(imageData: raw).base64EncodedString()
        }.value
        guard let imageB64 else { throw RefineError("Couldn't read the photo. Pick a PNG or JPEG.") }
        let (port, modelId, unloadId) = try await server.prepareGenModel(lanModelId: nil, repo: Direct3DRefiner.repo)
        func release() async {
            if !keep, let id = unloadId { try? await server.unloadModel(id: id) }
        }
        let started = Date()
        var out: Data? = nil
        do {
            for try await ev in api.streamGeneration(port: port, path: "/v1/3d/generations",
                                                     json: Self.refineJson(modelName: modelId, imageB64: imageB64, glb: glb, level: level)) {
                switch ev["type"] as? String {
                case "progress":
                    let step = ev["step"] as? Int ?? 0
                    let total = max(ev["total"] as? Int ?? 1, 1)
                    let res = Model3DRefine.stageResolution(ev["stage"] as? String) ?? level.rawValue
                    let left = level.secondsLeft(stage: res, step: step, total: total, elapsed: Date().timeIntervalSince(started))
                    phase = .running(step: step, total: total,
                                     message: L10n.format("Refining at %lld… about %@ left", res, Model3DRefine.clock(left)))
                case "complete":
                    out = Self.decodeGlb(ev)
                case "error":
                    throw RefineError(ev["message"] as? String ?? L10n.text("Refinement failed."))
                default:
                    break
                }
            }
        } catch {
            await release()
            throw error
        }
        await release()
        guard let out, out.count > 12 else { throw RefineError("The refiner returned no 3D model data.") }
        return out
    }

    struct RefineError: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { L10n.text(message) }
    }

    /// The `/v1/3d/generations` body that refines `glb`: the photo's cutout and the mesh, to `level`.
    static func refineJson(modelName: String, imageB64: String, glb: Data, level: Model3DRefine) -> [String: Any] {
        ["model": modelName, "image": imageB64, "mesh": glb.base64EncodedString(), "resolution": level.rawValue]
    }

    /// `<file>-refined.glb` beside the mesh it refines.
    nonisolated static func refinedPath(for glbPath: String) -> String {
        (glbPath as NSString).deletingPathExtension + "-refined.glb"
    }

    /// Writes a GLB, shows it and puts it on the shelf.
    private func save(_ glb: Data, to path: String) throws {
        try glb.write(to: URL(fileURLWithPath: path))
        phase = .completed(path: path)
        insertRecent(path)
        // History-shelf thumbnail, rendered off the main actor (SceneKit offscreen). Best-effort: a failed render
        // leaves the shelf's cube placeholder.
        Task.detached(priority: .utility) {
            Model3DThumbnailer.ensure(glbPath: path)
        }
    }

    // MARK: - Request / response (pure so tests pin the wire contract)

    /// Build the `/v1/3d/generations` body. Pure + static so the contract is
    /// unit-testable; `imageB64` is the already-encoded (cutout-on-white) photo
    /// so the file I/O + Vision stay off the main actor. `stream` is injected by
    /// `APIClient.streamGeneration`, not here (mirrors image/video/audio).
    static func requestJson(for request: Model3DGenRequest, modelName: String, imageB64: String, seed: Int) -> [String: Any] {
        switch request.model.family {
        case .hunyuan3d:
            return [
                "model": modelName,
                "image": imageB64,
                "steps": request.steps,
                "guidance_scale": request.guidanceScale,
                "octree_resolution": request.octreeResolution,
                "seed": seed,
                "texture": request.texture,
            ]
        case .trellis2, .pixal3d:
            // `steps` is left out on purpose: omitted keeps the published recipe.
            var body: [String: Any] = [
                "model": modelName,
                "image": imageB64,
                "seed": seed,
                "resolution": request.trellisResolution,
                "decimation_target": request.decimationTarget,
                "texture_size": request.textureSize,
            ]
            // The model's own finish sends nothing, so the server keeps what it predicted.
            if request.finish != .model {
                body["roughness_scale"] = request.finish.roughnessScale
                body["clearcoat"] = request.finish.clearcoat
            }
            return body
        case .idol:
            return [
                "model": modelName,
                "image": imageB64,
                "seed": seed,
                "steps": request.splatSteps,
                "guidance_scale": request.splatGuidance,
                "num_gaussians": request.splatGaussians,
                "mode": request.splatPhoto.serverMode,
                // The pane draws its own discs and saves a PLY from the splat attributes; the server's default (a disc
                // mesh for other viewers) would carry neither.
                "geometry": "splat",
            ]
        }
    }

    /// Extract the base64 GLB from a `{format:"glb", data:…}` response body.
    /// Pure + static so it's unit-testable without a running server.
    static func decodeGlb(_ body: Data) -> Data? {
        guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else { return nil }
        return decodeGlb(obj)
    }

    /// Same, from an already-parsed object (the SSE `complete` event).
    static func decodeGlb(_ obj: [String: Any]) -> Data? {
        guard obj["format"] as? String == "glb",
              let b64 = obj["data"] as? String,
              let glb = Data(base64Encoded: b64)
        else { return nil }
        return glb
    }

    // MARK: - History shelf

    /// Thumbnail sibling for a generated GLB: `<file>.glb.thumb.png`. The
    /// non-.glb suffix keeps it invisible to the history scan.
    nonisolated static func thumbnailPath(for glbPath: String) -> String {
        glbPath + ".thumb.png"
    }

    /// Show a previously generated model in the preview pane. A file that has
    /// vanished (user cleaned the folder) is pruned from the shelf instead.
    func showHistoryItem(_ path: String) {
        guard !isRunning else { return }
        if FileManager.default.fileExists(atPath: path) {
            phase = .completed(path: path)
        } else {
            recent.removeAll { $0 == path }
        }
    }

    // MARK: - Private

    private func insertRecent(_ path: String) {
        recent.removeAll { $0 == path }
        recent.insert(path, at: 0)
        if recent.count > 40 { recent.removeLast(recent.count - 40) }
    }

    /// Scan the generations/models3d/ tree for existing files so the history
    /// shelf shows something on first launch.
    private func loadRecent() {
        let root = MediaStorage.models3dRoot
        let fm = FileManager.default
        guard let days = try? fm.contentsOfDirectory(atPath: root) else { return }
        var paths: [(String, Date)] = []
        for day in days.sorted(by: >) {
            let dayDir = (root as NSString).appendingPathComponent(day)
            guard let files = try? fm.contentsOfDirectory(atPath: dayDir) else { continue }
            for f in files where f.hasSuffix(".glb") {
                let full = (dayDir as NSString).appendingPathComponent(f)
                let date = (try? fm.attributesOfItem(atPath: full)[.modificationDate] as? Date) ?? .distantPast
                paths.append((full, date))
            }
        }
        recent = paths.sorted { $0.1 > $1.1 }.prefix(40).map(\.0)
    }

    /// Slug + dated `.glb` path under `models3dRoot`, mirroring the image/video/
    /// audio output layout. The slug comes from the source photo's name.
    /// `internal static` so a unit test can pin the shape.
    static func makeOutputPath(photoPath: String) -> String {
        let df = DateFormatter()
        df.dateFormat = "yyyy-MM-dd"
        let day = df.string(from: Date())
        let dayDir = (MediaStorage.models3dRoot as NSString).appendingPathComponent(day)
        try? FileManager.default.createDirectory(atPath: dayDir, withIntermediateDirectories: true)
        let tf = DateFormatter()
        tf.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let stem = ((photoPath as NSString).lastPathComponent as NSString).deletingPathExtension
            .lowercased()
            .replacingOccurrences(of: #"[^a-z0-9]+"#, with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
            .prefix(40)
        let slug = stem.isEmpty ? "model" : String(stem)
        let filename = "\(tf.string(from: Date()))_\(slug).glb"
        return (dayDir as NSString).appendingPathComponent(filename)
    }
}
