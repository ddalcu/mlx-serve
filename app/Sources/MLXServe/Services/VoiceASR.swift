import Foundation

/// Speech-to-text on our own server through `/v1/audio/transcriptions`. Voice mode, the Audio pane's
/// dictation and Telegram voice notes all transcribe here; the audio never leaves this Mac.
@MainActor
enum VoiceASR {
    /// The app whose server and models transcribe; set at launch, nil in tests.
    static weak var app: AppState?
    static var selectedEngine: ServerOptions.TranscribeEngine { app?.serverOptions.transcribeEngine ?? .combo }

    /// The pack to transcribe with (Qwen3-ASR, or Nemotron Transcribe when Settings ▸ Voice picks it): on disk, whole,
    /// not still arriving.
    nonisolated static func modelPath(_ models: [LocalModel], engine: ServerOptions.TranscribeEngine = .combo) -> String? {
        TrayTranscript.asrPath(models, engine: engine)
    }

    /// Qwen can be downloaded on request. Nemotron requires a locally converted pack.
    nonisolated static func canSelect(_ engine: ServerOptions.TranscribeEngine, in models: [LocalModel]) -> Bool {
        engine == .combo || modelPath(models, engine: engine) != nil
    }

    /// Keep the saved tag while its disk is offline. Only installed choices and Qwen can be selected afresh.
    nonisolated static func pickerEngines(in models: [LocalModel], selected: ServerOptions.TranscribeEngine) -> [ServerOptions.TranscribeEngine] {
        ServerOptions.TranscribeEngine.allCases.filter { $0 == selected || canSelect($0, in: models) }
    }

    /// A setup notice can outlive a change of engine or the arrival of its pack.
    nonisolated static func downloadRepo(for issue: VoicePreflight.Issue, engine: ServerOptions.TranscribeEngine, models: [LocalModel]) -> String? {
        guard issue == .asrMissing, engine == .combo, modelPath(models, engine: engine) == nil else { return nil }
        return TrayTranscript.asrRepo
    }

    static var ready: Bool { app.flatMap { modelPath($0.localModels, engine: $0.serverOptions.transcribeEngine) } != nil }

    /// What `pcm` (16 kHz mono) says; nil for no words, no speech model, or a failed request.
    static func transcribe(_ pcm: [Float]) async -> String? {
        guard let app, let model = modelPath(app.localModels, engine: app.serverOptions.transcribeEngine), !pcm.isEmpty else { return nil }
        let wav = AudioReference.wavData(fromMonoFloat: pcm, sampleRate: UtteranceAudio.sampleRate)
        let server = app.server.baseURL
        guard let data = try? await TrayTranscript.post(wav, model: model, server: server, format: "json") else { return nil }
        return text(fromResponse: data)
    }

    /// The `json` response's `text`, trimmed; nil when it holds no words.
    nonisolated static func text(fromResponse data: Data) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let t = (obj["text"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty else { return nil }
        return t
    }
}

/// The transcription packs as one Models ▸ Media row: the same set the tray's Transcript switch needs.
struct SpeechToTextPreset: MediaModelPreset {
    let id = "speech-to-text"
    let name = "Qwen3-ASR"
    let description = "Turns speech into text, with timestamps and speaker names."
    let approxRAMGB = 4

    var bundle: MediaBundle {
        MediaBundle(id: id, displayName: name, components: TrayTranscript.requiredPacks(for: .combo).map {
            MediaComponent(repo: $0.repo, selection: .chatDefault, readyMarkers: ["config.json"])
        }, sizeEstimateGB: 2.4)
    }
}
