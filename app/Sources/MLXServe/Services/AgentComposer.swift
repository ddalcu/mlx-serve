import Foundation

/// One-shot completions without a chat conversation. Agent writing follows
/// the chat selection; media prompt rewriting may name its own text model.
@MainActor
enum AgentComposer {

    enum ComposerError: LocalizedError {
        case noModel
        case modelUnavailable(String)
        case invalidImage

        var errorDescription: String? {
            switch self {
            case .noModel:
                return "No chat model is running yet — start the server (or pick a model) and try again."
            case .modelUnavailable(let id):
                return "Prompt writer \(id) is unavailable. Choose an available text model and try again."
            case .invalidImage:
                return "Couldn't read an image for the prompt writer. Choose a readable image file."
            }
        }
    }

    struct Target {
        let modelId: String?
        let info: ModelInfo?
        let usesChatSelection: Bool
    }

    nonisolated static func writerModels(_ models: [ModelInfo]) -> [ModelInfo] {
        let groups: [String: [ModelInfo]] = Dictionary(grouping: models, by: { $0.name })
        var choices: [ModelInfo] = []
        for entries in groups.values {
            let local = entries.first { $0.provider == nil && $0.lanPeer == nil }
            let provider = entries.first { $0.provider != nil }
            guard var chosen = local ?? provider ?? entries.first, chosen.servesChat else { continue }
            // A provider list may report only chat. The same peer's discovery
            // record also advertises its vision input capability.
            if let peer = chosen.provider, entries.contains(where: {
                $0.provider == nil && $0.lanPeer == peer && $0.servesChat && $0.supportsVision
            }) { chosen.supportsVision = true }
            choices.append(chosen)
        }
        return choices.sorted { $0.name < $1.name }
    }

    nonisolated static func resolveWriter(_ id: String, in choices: [ModelInfo]) -> ModelInfo? {
        if let exact = choices.first(where: { $0.name == id }) { return exact }
        // Older catalogs saved the basename. Never cross peers or guess a namespace.
        guard !id.contains("/"), let at = id.lastIndex(of: "@") else { return nil }
        let peer = String(id[id.index(after: at)...])
        guard !peer.isEmpty else { return nil }
        let matches = choices.filter { $0.lanPeer == peer && $0.name.hasSuffix("/" + id) }
        return matches.count == 1 ? matches.first : nil
    }

    static func target(server: ServerManager, selectedPath: String, modelId: String?) throws -> Target {
        if let modelId {
            guard let info = resolveWriter(modelId, in: writerModels(server.allModels)) else {
                throw ComposerError.modelUnavailable(modelId)
            }
            return Target(modelId: info.name, info: info, usesChatSelection: false)
        }
        return Target(modelId: server.chatRequestModelId(selectedPath: selectedPath),
                      info: server.chatModelInfo, usesChatSelection: true)
    }

    /// Run one prompt to completion and return the whole reply.
    static func complete(userText: String, systemPrompt: String,
                         appState: AppState, maxTokens: Int = 512) async throws -> String {
        var reply = ""
        for try await event in events(userText: userText, systemPrompt: systemPrompt,
                                      appState: appState, maxTokens: maxTokens) {
            if case .content(let delta) = event { reply += delta }
        }
        return reply
    }

    /// What a request goes through, as it happens: a slow load or a long think
    /// is normal, and a sheet that shows nothing meanwhile reads as a hang.
    enum Event: Equatable {
        /// The chat model is being hot-loaded first (its name).
        case loading(String)
        /// The request is with the server: reading the prompt, or a cold load there.
        case sent
        case reasoning(String)
        case content(String)
        /// The reply was cut at its token budget.
        case truncated
    }

    /// Whether the model that will answer can see a picture: the resident
    /// chat model's live capabilities, else the picked model's config.
    static func seesImages(appState: AppState, model: ModelInfo? = nil) -> Bool {
        model?.supportsVision ?? appState.server.chatModelInfo?.supportsVision
            ?? appState.localModels.first { $0.path == appState.selectedModelPath }?.hasVision
            ?? false
    }

    /// Same request, every stage as it arrives. `image` rides the user turn.
    static func events(userText: String, systemPrompt: String, images: [Data] = [], appState: AppState,
                       maxTokens: Int = 512, reasoningEffort: String? = nil,
                       modelId: String? = nil) -> AsyncThrowingStream<Event, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let server = appState.server
                    guard server.status == .running else { throw ComposerError.noModel }
                    let path = appState.selectedModelPath
                    var target = try Self.target(server: server, selectedPath: path, modelId: modelId)
                    let imageData = try await Task.detached(priority: .userInitiated) {
                        try images.map { data -> Data in
                            guard let encoded = AttachmentStore.serverImageData(data) else {
                                throw ComposerError.invalidImage
                            }
                            return encoded
                        }
                    }.value
                    try Task.checkCancellation()
                    if target.usesChatSelection {
                        if server.chatLoadNeeded(selectedModelPath: path) {
                            continuation.yield(.loading((path as NSString).lastPathComponent))
                        }
                        await server.ensureDefaultChatModel(selectedModelPath: path)
                        target = try Self.target(server: server, selectedPath: path, modelId: nil)
                    } else if target.info?.loaded == false {
                        continuation.yield(.loading(target.info?.lanDisplayName ?? modelId ?? ""))
                    }
                    continuation.yield(.sent)
                    let user: Any = imageData.isEmpty ? userText
                        : MultimodalContent.build(text: userText, images: imageData.map { ChatImage(data: $0) },
                                                  serverPreprocess: MultimodalContent.wantsServerPreprocess(
                                                      architecture: target.info?.architecture ?? ""))
                    let messages: [[String: Any]] = [
                        ["role": "system", "content": systemPrompt],
                        ["role": "user", "content": user],
                    ]
                    let stream = APIClient().streamChat(
                        port: server.port,
                        messages: messages,
                        maxTokens: maxTokens,
                        temperature: 0.7,
                        enableThinking: reasoningEffort != nil,
                        reasoningEffort: reasoningEffort,
                        defaults: APIClient.RequestDefaults.from(appState.serverOptions),
                        modelId: target.modelId)
                    for try await event in stream {
                        switch event {
                        case .content(let delta): continuation.yield(.content(delta))
                        case .reasoning(let delta): continuation.yield(.reasoning(delta))
                        case .truncated: continuation.yield(.truncated)
                        default: break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Describe an agent, get back a name and a system prompt.
    ///
    /// Never throws for a model that answered badly: an unparseable reply falls
    /// back to the user's own words, because losing what they typed to a small
    /// model's bad day is the worse outcome. It DOES throw when there's no model
    /// at all, so the window can say so.
    static func draftAgent(brief: String, appState: AppState) async throws -> AgentWriter.Draft {
        let reply = try await complete(userText: AgentWriter.request(brief: brief),
                                      systemPrompt: AgentWriter.instructions,
                                      appState: appState)
        let draft = AgentWriter.parse(reply, brief: brief) ?? AgentWriter.fallbackDraft(brief: brief)
        // AI-written prompts carry a length instruction — the model's own when it
        // wrote one, ours appended otherwise. A prompt the user types (or edits)
        // is never touched, and there's no setting to find: the line is right
        // there in the editor.
        return AgentWriter.concise(draft)
    }
}
