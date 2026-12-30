import SwiftUI

struct GNMVoicePanel: View {
    @ObservedObject var voice: VoiceModeController
    @Binding var performance: GNMVoiceMotion.Frame?
    @EnvironmentObject private var app: AppState
    @EnvironmentObject private var server: ServerManager
    @State private var session: UUID?
    @State private var issue: String?
    @State private var transcription = ""
    @State private var speech = CustomVoice(model: "")

    private var inputs: [LocalModel] {
        app.localModels.filter { model in
            model.defect == nil && !model.isDownloading &&
            ServerOptions.TranscribeEngine.allCases.contains { $0.asrModelTypes.contains(model.modelType) }
        }
    }

    private var outputs: [ModelInfo] { VoiceCloneMenuModel.speechModels(server.allModels) }

    private var unavailable: Bool {
        (!transcription.isEmpty && !inputs.contains { $0.path == transcription }) ||
        (!speech.model.isEmpty && !outputs.contains { $0.name == speech.model })
    }

    private var models: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Speech to text").font(.app(.callout))
            Picker("Speech to text", selection: $transcription) {
                Text("Chat default").tag("")
                ForEach(inputs) { Text(verbatim: $0.name).tag($0.path) }
            }.labelsHidden()
            Text("Text to speech").font(.app(.callout))
            Picker("Text to speech", selection: Binding(get: { speech.model }, set: { name in
                let first = outputs.first { $0.name == name }?.voices.first ?? VoicePack.read(name)?.speakers.first
                speech = CustomVoice(model: name, voice: first ?? "")
            })) {
                Text("Chat default").tag("")
                ForEach(outputs, id: \.name) { Text(verbatim: $0.name).tag($0.name) }
            }.labelsHidden()
            if !speech.model.isEmpty {
                let voices = outputs.first { $0.name == speech.model }?.voices ?? []
                if voices.isEmpty {
                    TextField("Speaker (optional)", text: $speech.voice)
                } else {
                    Picker("Speaker", selection: $speech.voice) {
                        ForEach(voices, id: \.self) { Text(verbatim: $0).tag($0) }
                    }
                }
            }
            if unavailable {
                Text("Choose an available speech model.").font(.app(.callout)).foregroundStyle(.orange)
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let session {
                HStack {
                    Button("End voice") { disconnect() }
                    if voice.canInterrupt { Button("Interrupt") { voice.bargeIn() } }
                    if voice.isActive {
                        Button { voice.toggleMute() } label: {
                            Image(systemName: voice.isMuted ? "mic.slash.fill" : "mic.fill")
                        }.accessibilityLabel(voice.isMuted ? "Unmute" : "Mute")
                    }
                }
                Text(status).font(.app(.callout))
                if let chat = app.chatSessions.first(where: { $0.id == session }) {
                    Text(chat.title).font(.app(.caption)).lineLimit(1).foregroundStyle(.secondary)
                    if let reply = VoiceModeController.messageToVoice(in: chat.messages), voice.state == .speaking {
                        Text(SpeechSanitizer.spokenText(from: reply.content)).lineLimit(4).textSelection(.enabled)
                    }
                }
                if let req = voice.pendingApproval {
                    ToolApprovalSheet(request: req, onAllow: { voice.resolve(.allow) },
                                      onDeny: { voice.resolve(.deny) },
                                      onAllowAll: { voice.resolve(.allow, allowAll: true) })
                }
            } else {
                models
                Button {
                    issue = nil
                    session = app.activeChatId.flatMap { id in app.chatSessions.contains { $0.id == id } ? id : nil }
                        ?? app.newChatSession()
                } label: { Label("Talk to avatar", systemImage: "waveform") }
                    .buttonStyle(.borderedProminent)
                    .disabled(voice.isActive || server.status != .running || unavailable)
                Text(voice.isActive ? "End chat voice before starting here." :
                     server.status != .running ? "Start the server to talk." :
                     "Uses the current chat and tools. Speech choices apply only to this avatar session.")
                    .font(.app(.caption)).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if let issue { Text(issue).font(.app(.caption)).foregroundStyle(.orange) }
        }
        .task(id: session) {
            guard let id = session else { return }
            let started = await voice.begin(session: id,
                transcription: transcription.isEmpty ? nil : transcription,
                speech: speech.model.isEmpty ? nil : .customTTS(speech))
            guard !Task.isCancelled else { return }
            guard started else {
                issue = status
                disconnect()
                return
            }
            var motion = GNMVoiceMotion()
            let start = CACurrentMediaTime()
            while !Task.isCancelled && voice.isActive && voice.boundSessionId == id {
                let now = CACurrentMediaTime() - start
                performance = motion.step(time: now, cue: voice.speechCue)
                try? await Task.sleep(for: .milliseconds(32))
            }
            if !Task.isCancelled { disconnect() }
        }
        .onDisappear { disconnect() }
    }

    private var status: String {
        switch voice.state {
        case .idle: return "Starting…"
        case .listening: return voice.isMuted ? "Muted" : voice.listeningPrompt
        case .recognizing: return "Listening…"
        case .thinking: return "Thinking…"
        case .speaking: return "Speaking…"
        case .error(let message): return message
        }
    }

    private func disconnect() {
        if let session, voice.boundSessionId == session { voice.end() }
        performance = nil
        session = nil
    }
}
