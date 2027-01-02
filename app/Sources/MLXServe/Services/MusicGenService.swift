import Foundation
import SwiftUI
import AppKit

/// Drives prompt-based music generation (ACE-Step) on the native mlx-serve
/// server. Mirrors `AudioGenService`: same `Phase` lifecycle, same JSON-event
/// stream, writes a `.wav` under `~/.mlx-serve/generations/music`.
@MainActor
final class MusicGenService: ObservableObject {

    enum Phase: Equatable {
        case idle
        case running(step: Int, total: Int, message: String)
        case completed(path: String)
        case failed(String)
    }

    @Published private(set) var phase: Phase = .idle {
        didSet {
            switch phase {
            case .running: if notifies { longJob.running() }
            case .completed(let path): longJob.ended(.song, file: path)
            case .failed(let message): longJob.ended(.song, failure: message)
            case .idle: longJob.reset()
            }
        }
    }
    private var longJob = LongJob()
    /// False for AI Radio, whose tracks arrive by themselves.
    private var notifies = true
    @Published private(set) var recent: [String] = []
    @Published private(set) var log: [String] = []
    /// The ABC score the last YuE2 song was rendered from, for the pane's
    /// "use last score" button; nil until a score-planning model finishes.
    @Published private(set) var lastScore: String?

    private var task: Task<Void, Never>?
    /// The cover-weights fetch a cover run is waiting on: `id` tells its
    /// completion it is still the pending one, `stop` lets Cancel end the transfer.
    private var coverFetch: (id: UUID, stop: () -> Void)?
    private let api = APIClient()

    init() {
        loadRecent()
    }

    var isRunning: Bool {
        if case .running = phase { return true }
        return false
    }

    /// The `/v1/audio/music-generations` request body. Static + pure so unit
    /// tests pin the wire contract (omit-empty fields, seed resolution).
    nonisolated static func requestBody(_ request: MusicGenRequest, modelName: String, refAudioB64: String? = nil, srcAudioB64: String? = nil) -> [String: Any] {
        // Sticky settings outlive a model switch: clamp the duration into THIS
        // model's server-valid range rather than earn a 400.
        let range = request.model.durationRange
        var duration = Int(min(max(Double(request.durationSeconds), range.lowerBound), range.upperBound))
        var body: [String: Any] = [
            "model": modelName,
            "prompt": request.prompt,
            "stream": true,
        ]
        // YuE2's duration is a cap the model ends the song before. Auto sends none (the server's own
        // ceiling applies); a set length gets grace so the last line can finish rather than be cut.
        if request.model.endsOwnSong {
            duration = min(duration + Self.lengthGrace(duration), Int(range.upperBound))
        }
        if !(request.model.supportsAutoLength && request.autoLength) { body["duration_seconds"] = duration }
        // `instrumental` and lyrics are a named 400 on BOTH backends, so the
        // flag WINS here rather than letting the pair reach the server. On
        // Music 3 an omitted lyrics field is the only spelling of "no words"
        // that is accepted at all.
        // YuE2 has no wordless mode (a named 400), so a flag left over from
        // another model's session yields to the lyrics.
        if request.instrumental && request.model.supportsInstrumental {
            body["instrumental"] = true
        } else {
            let lyrics = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
            if !lyrics.isEmpty { body["lyrics"] = lyrics }
        }
        // Only the backend that reads `steps` gets it — ACE-Step Turbo ignores
        // the field. Clamping mirrors the duration clamp above: sticky settings
        // outlive a model switch and must not earn a 400.
        if request.model.supportsSteps, let steps = request.steps {
            let r = request.model.stepsRange
            body["steps"] = min(max(steps, r.lowerBound), r.upperBound)
        }
        // The musical-metadata knob set is ACE-Step's; Music 3 names each
        // field a 400 — gate the FIELDS here, not just the pane's controls
        // (values may linger from an ACE session).
        // Tempo and key go to BOTH engines; the server decides whether they
        // are conditioning fields (ACE-Step) or caption text (Music 3).
        if request.model.supportsTempoAndKey {
            if let bpm = request.bpm { body["bpm"] = bpm }
            let ks = request.keyscale.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ks.isEmpty { body["keyscale"] = ks }
        }
        // These two remain ACE-Step-only and are a named 400 elsewhere, so the
        // FIELDS are gated here and not just the pane's controls — values
        // linger in @State across a model switch.
        if request.model.supportsMusicalMeta {
            let lang = request.vocalLanguage.trimmingCharacters(in: .whitespacesAndNewlines)
            if !lang.isEmpty { body["vocal_language"] = lang }
            let ts = request.timesignature.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ts.isEmpty { body["timesignature"] = ts }
        }
        // Reference audio is ACE-Step's timbre slot; Music 3 names the field a
        // 400, so the FIELD is gated like `steps` (a clip lingers in @State
        // across a model switch).
        if request.model.supportsReferenceAudio, let refAudioB64, !refAudioB64.isEmpty {
            body["ref_audio"] = refAudioB64
        }
        // Source-audio tasks are ACE-Step's; the task decides which of its
        // knobs travel (the server names a stray one a 400), and without a
        // source clip the request stays plain text2music.
        if request.model.supportsSourceAudio, request.task.needsSource, let srcAudioB64, !srcAudioB64.isEmpty {
            body["task"] = request.task.rawValue
            body["src_audio"] = srcAudioB64
            switch request.task {
            case .cover:
                body["cover_strength"] = min(max(request.coverStrength, 0), 1)
                body["cover_noise_strength"] = min(max(request.coverNoiseStrength, 0), 1)
            case .complete:
                let classes = request.trackClasses.filter { MusicTask.trackClasses.contains($0) }
                if !classes.isEmpty { body["track_classes"] = classes }
            case .text2music:
                break
            }
        }
        // The plan mode and any hand-written score are YuE2's; an edited score
        // needs a plan that reads one, so `off` drops it.
        if request.model.supportsScore {
            body["cot"] = request.plan.rawValue
            let abc = request.score.trimmingCharacters(in: .whitespacesAndNewlines)
            if request.plan != .off, !abc.isEmpty { body["abc"] = abc }
        }
        if request.model.supportsAceMusicScore {
            let abc = request.score.trimmingCharacters(in: .whitespacesAndNewlines)
            if request.task == .cover {
                body["task"] = MusicTask.cover.rawValue
                if !abc.isEmpty { body["abc"] = abc }
            } else if request.useAbc {
                body["use_abc"] = true
            }
        }
        if request.model.supportsSampling {
            if let v = request.cfgScale { body["cfg_scale"] = min(max(v, MusicModelPreset.cfgRange.lowerBound), MusicModelPreset.cfgRange.upperBound) }
            if let v = request.temperature { body["temperature"] = min(max(v, MusicModelPreset.temperatureRange.lowerBound), MusicModelPreset.temperatureRange.upperBound) }
            if let v = request.topK { body["top_k"] = min(max(v, MusicModelPreset.topKRange.lowerBound), MusicModelPreset.topKRange.upperBound) }
        }
        // -1 = fresh random seed, resolved HERE so the log can show it.
        body["seed"] = request.seed >= 0 ? request.seed : Int.random(in: 0..<1_000_000_000)
        return body
    }

    /// The `<track>.txt` settings sidecar written beside each generated WAV so
    /// a track is reproducible/documented. `resolvedSeed` is the concrete seed
    /// actually used (never -1). Omits fields the request left to the model.
    nonisolated static func settingsText(_ request: MusicGenRequest, resolvedSeed: Int, modelName: String) -> String {
        var lines: [String] = [
            "model: \(modelName)",
            "duration_seconds: \(request.durationSeconds)",
            "seed: \(resolvedSeed)",
        ]
        // A setting that changed the output but not the sidecar is a silent
        // setting — the .txt is what makes a track reproducible.
        if request.instrumental && request.model.supportsInstrumental { lines.append("instrumental: true") }
        if request.model.supportsScore {
            lines.append("score: \(request.plan.rawValue)")
            if request.plan != .off, !request.score.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                lines.append("score_source: edited")
            }
        }
        if request.model.supportsAceMusicScore {
            if request.task == .cover {
                lines.append("task: cover")
                if !request.score.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    lines.append("score_source: edited")
                }
            } else if request.useAbc {
                lines.append("use_abc: true")
            }
        }
        if request.model.supportsSteps, let steps = request.steps {
            let r = request.model.stepsRange
            lines.append("steps: \(min(max(steps, r.lowerBound), r.upperBound))")
        }
        if request.model.supportsSampling {
            if let v = request.cfgScale { lines.append("cfg_scale: \(v)") }
            if let v = request.temperature { lines.append("temperature: \(v)") }
            if let v = request.topK { lines.append("top_k: \(v)") }
        }
        if request.model.supportsTempoAndKey {
            if let bpm = request.bpm { lines.append("bpm: \(bpm)") }
            let ks = request.keyscale.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ks.isEmpty { lines.append("keyscale: \(ks)") }
        }
        if request.model.supportsMusicalMeta {
            let lang = request.vocalLanguage.trimmingCharacters(in: .whitespacesAndNewlines)
            if !lang.isEmpty, lang != "unknown" { lines.append("vocal_language: \(lang)") }
            let ts = request.timesignature.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ts.isEmpty { lines.append("timesignature: \(ts)") }
        }
        if request.model.supportsReferenceAudio, let ref = request.refAudioPath, !ref.isEmpty {
            lines.append("ref_audio: \((ref as NSString).lastPathComponent)")
        }
        if request.model.supportsSourceAudio, request.task.needsSource, let src = request.srcAudioPath, !src.isEmpty {
            lines.append("task: \(request.task.rawValue)")
            lines.append("src_audio: \((src as NSString).lastPathComponent)")
            if request.task == .cover {
                lines.append("cover_strength: \(request.coverStrength)")
                lines.append("cover_noise_strength: \(request.coverNoiseStrength)")
            } else if !request.trackClasses.isEmpty {
                lines.append("track_classes: \(request.trackClasses.joined(separator: ", "))")
            }
        }
        var out = lines.joined(separator: "\n")
        out += "\n\n# Style prompt\n" + request.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyr = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let wordless = request.instrumental && request.model.supportsInstrumental
        out += "\n\n# Lyrics\n" + (wordless || lyr.isEmpty ? "[Instrumental]" : lyr)
        return out + "\n"
    }

    /// The reference clip (already a 48 kHz stereo WAV from
    /// `AudioReference.referenceWav`) as base64 for `ref_audio`; nil when the
    /// model has no timbre slot or no clip is attached.
    nonisolated static func referenceB64(_ request: MusicGenRequest) -> String? {
        guard request.model.supportsReferenceAudio, let path = request.refAudioPath, !path.isEmpty else { return nil }
        return (try? Data(contentsOf: URL(fileURLWithPath: path)))?.base64EncodedString()
    }

    /// The cover / complete source as base64; nil unless the model and task
    /// take one.
    nonisolated static func sourceB64(_ request: MusicGenRequest) -> String? {
        guard request.model.supportsSourceAudio, request.task.needsSource,
              let path = request.srcAudioPath, !path.isEmpty else { return nil }
        return (try? Data(contentsOf: URL(fileURLWithPath: path)))?.base64EncodedString()
    }

    /// Cover mode reads the FSQ tokenizer, shipped as `fsq.safetensors` beside
    /// `model.safetensors`. Packs downloaded before it exist without the file.
    /// `CoverWeightsFetch` owns the name — one spelling, or the app fetches a
    /// file the server never looks for.
    nonisolated static let coverWeightsFile = CoverWeightsFetch.fileName
    nonisolated static func coverWeightsMissing(packDir: String) -> Bool {
        !FileManager.default.fileExists(atPath: (packDir as NSString).appendingPathComponent(coverWeightsFile))
    }

    /// `<track>.wav` → `<track>.txt` companion path.
    nonisolated static func sidecarPath(forWav wavPath: String) -> String {
        (wavPath as NSString).deletingPathExtension + ".txt"
    }

    /// Seconds a YuE2 length cap is stretched by: a few seconds past the asked length is fine, a lyric
    /// cut mid-word is not.
    nonisolated static func lengthGrace(_ seconds: Int) -> Int { max(10, seconds / 4) }

    /// `<track>.wav` → `<track>.abc`: the score a planning model rendered from.
    nonisolated static func scorePath(forWav wavPath: String) -> String {
        (wavPath as NSString).deletingPathExtension + ".abc"
    }

    /// Generate through the ONE main server: ensure running (headless if
    /// needed), load the music model on demand, stream
    /// `/v1/audio/music-generations`, then unload unless "Keep loaded" is set.
    func generate(_ request: MusicGenRequest, server: ServerManager, downloads: DownloadManager? = nil,
                  notifies: Bool = true) {
        self.notifies = notifies
        guard !request.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            phase = .failed("Prompt is empty.")
            return
        }
        if request.model.supportsSourceAudio, request.task.needsSource, request.srcAudioPath == nil {
            phase = .failed("\(request.task.label) needs a source audio file.")
            return
        }
        if request.model.supportsAceMusicScore, request.task == .cover,
           request.score.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            phase = .failed(L10n.text("Cover needs an ABC score."))
            return
        }
        // TEMPORARY migration (2026-08-22): a pack downloaded before cover mode
        // lacks fsq.safetensors; fetch just that file into the pack from the
        // same repo, then generate. Drop once installs have re-downloaded.
        if let downloads, request.model.supportsSourceAudio, request.lanModelId == nil, request.task == .cover,
           let dir = ServerManager.resolveModelDir(repo: request.model.repo),
           Self.coverWeightsMissing(packDir: dir) {
            let repo = request.model.repo
            fetchCoverWeights(
                start: { downloads.startPackFile(repoId: repo, fileName: Self.coverWeightsFile, onFinish: $0) },
                stop: { downloads.cancelPackFile(repoId: repo) },
                then: { [weak self] in self?.generate(request, server: server) })
            return
        }
        if !MusicGenRequest.lyricsSatisfied(model: request.model, lyrics: request.lyrics,
                                            instrumental: request.instrumental) {
            phase = .failed("\(request.model.name) needs lyrics — put structure tags like [verse] on their own lines, or tick Instrumental.")
            return
        }
        guard request.lanModelId != nil || ServerManager.resolveModelDir(repo: request.model.repo) != nil else {
            phase = .failed("Model \(request.model.repo) is not installed. Convert or download it first.")
            return
        }

        task?.cancel()
        longJob.prompt = request.prompt
        phase = .running(step: 0, total: 3, message: L10n.text("Loading model…"))
        log = []
        lastScore = nil

        let outputPath = Self.makeOutputPath(prompt: request.prompt)
        let keep = request.keepResident
        let refB64 = Self.referenceB64(request)
        let srcB64 = Self.sourceB64(request)

        task = Task {
            var loadedId: String? = nil
            func releaseIfNeeded() async {
                if !keep, let id = loadedId { try? await server.unloadModel(id: id) }
            }
            do {
                let (port, modelId, unloadId) = try await server.prepareGenModel(
                    lanModelId: request.lanModelId, repo: request.model.repo, announce: false)
                loadedId = unloadId
                if Task.isCancelled { await releaseIfNeeded(); phase = .idle; return }
                // SSE stages: encode (conditioning) → diffuse (8 turbo steps)
                // → decode (VAE chunks); the `complete` event carries the WAV.
                var wav: Data? = nil
                var score: String? = nil
                let reqJson = Self.requestBody(request, modelName: modelId, refAudioB64: refB64, srcAudioB64: srcB64)
                let resolvedSeed = reqJson["seed"] as? Int ?? request.seed
                for try await ev in api.streamGeneration(
                    port: port, path: "/v1/audio/music-generations",
                    json: reqJson) {
                    switch ev["type"] as? String {
                    case "progress":
                        let step = ev["step"] as? Int ?? 0
                        let total = ev["total"] as? Int ?? 0
                        let stage = ev["stage"] as? String ?? L10n.text("Generating")
                        let label: String
                        switch stage {
                        case "encode", "prefill": label = L10n.text("Encoding prompt…")
                        case "frames": label = "Composing (frame \(step)/\(total))…"
                        case "abc": label = L10n.text("Writing the score…")
                        case "semantic": label = L10n.format("Composing (%d s so far)…", step / 25)
                        case "song": label = L10n.format("Composing (%d s so far)…", step)
                        case "nar": label = "Rendering (step \(step)/\(total))…"
                        case "diffuse": label = "Composing (step \(step)/\(total))…"
                        case "decode": label = "Rendering audio (\(step)/\(total))…"
                        default: label = L10n.format("%@…", L10n.text(stage))
                        }
                        phase = .running(step: step, total: total, message: label)
                    case "complete":
                        if let b64 = ev["data"] as? String { wav = await offMain { Data(base64Encoded: b64) } }
                        score = ev["abc"] as? String
                    case "error":
                        await releaseIfNeeded()
                        phase = .failed(ev["message"] as? String ?? "Music generation failed.")
                        return
                    default:
                        break
                    }
                }
                try Task.checkCancellation()
                await releaseIfNeeded()
                guard let wav, wav.count > 44 else {
                    phase = .failed("Server returned an empty audio response.")
                    return
                }
                try wav.write(to: URL(fileURLWithPath: outputPath))
                // Settings sidecar: <track>.txt with the prompt/lyrics/params,
                // so every generated track is documented + reproducible.
                let settings = Self.settingsText(request, resolvedSeed: resolvedSeed, modelName: modelId)
                try? settings.write(to: URL(fileURLWithPath: Self.sidecarPath(forWav: outputPath)),
                                    atomically: true, encoding: .utf8)
                if let score {
                    try? score.write(to: URL(fileURLWithPath: Self.scorePath(forWav: outputPath)),
                                     atomically: true, encoding: .utf8)
                    lastScore = score
                }
                phase = .completed(path: outputPath)
                insertRecent(outputPath)
            } catch is CancellationError {
                await releaseIfNeeded()
                phase = .idle
            } catch {
                await releaseIfNeeded()
                phase = .failed(error.localizedDescription)
            }
        }
    }

    /// Awaitable generation for the agent's `generate_music` tool. Same load →
    /// stream → write → unload pipeline as `generate`, returning the output WAV
    /// path (or throwing), but WITHOUT touching this service's UI state
    /// (`phase`/`task`/`recent`) — so a chat generation never hijacks the Music
    /// window. `onProgress` drives the chat's own meter.
    func generateForAgent(_ request: MusicGenRequest, server: ServerManager,
                          onProgress: ((MediaGenProgress) -> Void)? = nil) async throws -> String {
        guard !request.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw MediaGenError.emptyInput("Prompt")
        }
        if !MusicGenRequest.lyricsSatisfied(model: request.model, lyrics: request.lyrics,
                                            instrumental: request.instrumental) {
            throw MediaGenError.emptyInput("Lyrics (this model is lyric-conditioned; or set instrumental)")
        }
        guard request.lanModelId != nil || ServerManager.resolveModelDir(repo: request.model.repo) != nil else {
            throw MediaGenError.notDownloaded(request.model.name)
        }

        let outputPath = Self.makeOutputPath(prompt: request.prompt)
        let keep = request.keepResident
        let refB64 = Self.referenceB64(request)
        let startedAt = Date()
        func report(_ step: Int, _ total: Int, _ message: String) {
            onProgress?(MediaGenProgress(kind: .music, step: step, total: total,
                                         message: message, startedAt: startedAt))
        }
        report(0, 0, "Loading model")

        let (port, modelId, unloadId) = try await server.prepareGenModel(
            lanModelId: request.lanModelId, repo: request.model.repo)
        func releaseIfNeeded() async {
            if !keep, let id = unloadId { try? await server.unloadModel(id: id) }
        }
        do {
            var wav: Data? = nil
            var score: String? = nil
            let reqJson = Self.requestBody(request, modelName: modelId, refAudioB64: refB64)
            let resolvedSeed = reqJson["seed"] as? Int ?? request.seed
            for try await ev in api.streamGeneration(
                port: port, path: "/v1/audio/music-generations", json: reqJson) {
                switch MediaSSE.classify(ev) {
                case .progress(let step, let total, let stage):
                    report(step, total, MediaSSE.stageLabel(stage))
                case .complete:
                    if let b64 = ev["data"] as? String { wav = await offMain { Data(base64Encoded: b64) } }
                    score = ev["abc"] as? String
                case .failed(let m):
                    throw MediaGenError.server(m)
                case .ignored:
                    break
                }
            }
            try Task.checkCancellation()
            guard let wav, wav.count > 44 else {
                throw MediaGenError.server("Server returned an empty audio response.")
            }
            try wav.write(to: URL(fileURLWithPath: outputPath))
            try? Self.settingsText(request, resolvedSeed: resolvedSeed, modelName: modelId)
                .write(to: URL(fileURLWithPath: Self.sidecarPath(forWav: outputPath)),
                       atomically: true, encoding: .utf8)
            if let score {
                try? score.write(to: URL(fileURLWithPath: Self.scorePath(forWav: outputPath)),
                                 atomically: true, encoding: .utf8)
            }
            await releaseIfNeeded()
            return outputPath
        } catch {
            await releaseIfNeeded()
            throw error
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
        if let fetch = coverFetch {
            coverFetch = nil
            fetch.stop()
            phase = .idle
        }
    }

    /// Fetch the tokenizer a pre-cover pack lacks, then run `then`. `start`'s
    /// completion also fires when the transfer is cancelled or fails, so it
    /// runs the job only while this fetch is still the pending one: Cancel, or
    /// a newer fetch, has replaced it otherwise.
    func fetchCoverWeights(start: (@escaping @MainActor () -> Void) -> Void,
                           stop: @escaping () -> Void, then: @escaping () -> Void) {
        task?.cancel()
        phase = .running(step: 0, total: 0, message: L10n.format("Downloading cover weights (%@)…", Self.coverWeightsFile))
        let id = UUID()
        coverFetch = (id, stop)
        start { [weak self] in
            guard let self, self.coverFetch?.id == id else { return }
            self.coverFetch = nil
            then()
        }
    }

    // MARK: - Private

    private func insertRecent(_ path: String) {
        recent = MediaRecents.inserting(path, into: recent)
    }

    private func loadRecent() {
        recent = MediaRecents.scan(root: MediaStorage.musicRoot, suffix: ".wav")
    }

    /// Slug + dated `.wav` path under `musicRoot`, mirroring the audio output
    /// layout. `internal static` so a unit test can pin the slug contract.
    nonisolated static func makeOutputPath(prompt: String) -> String {
        MediaStorage.datedPath(root: MediaStorage.musicRoot, prompt: prompt, ext: "wav")
    }
}
