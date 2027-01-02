import AppKit
import Network
import XCTest
@testable import MLXCore

/// What a chat, and the surfaces without an error card, do when the server runs out of memory.
@MainActor
final class MemoryFailureRecoveryTests: XCTestCase {

    private static let refusalText = "Prompt does not fit. Reduce the prompt length."
    private static let outOfMemoryText = "The engine ran out of GPU memory."

    private static func frame(_ content: String) -> String {
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\(content)\"}}]}\n\n"
    }

    /// A reply that streams `parts` and then stops normally.
    private static func answer(_ parts: String...) -> FakeServer.Reply {
        .init(status: "200 OK", body: parts.map(frame).joined()
              + "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
    }

    private static func outOfMemory(after parts: String...) -> FakeServer.Reply {
        .init(status: "200 OK", body: parts.map(frame).joined()
              + "data: {\"error\":{\"message\":\"\(outOfMemoryText)\",\"type\":\"server_error\",\"param\":null,\"code\":503,\"reason\":\"out_of_memory\"},\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n")
    }

    private static let refusal = FakeServer.Reply(status: "400 Bad Request", body:
        "{\"error\":{\"message\":\"\(refusalText)\",\"type\":\"invalid_request_error\",\"code\":400,\"reason\":\"memory_refused\"}}")

    private final class QuietAppState: AppState {
        override func saveChatHistory() {}
    }

    private var savedLogPath = ""

    override func setUp() async throws {
        _ = NSApplication.shared
        savedLogPath = APIClient.debugLogPath
        APIClient.debugLogPath = NSTemporaryDirectory() + "memory-recovery-\(UUID().uuidString).log"
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(atPath: APIClient.debugLogPath)
        APIClient.debugLogPath = savedLogPath
    }

    // MARK: - Out of memory during a reply

    func testOutOfMemoryMidReplyKeepsTheTextAndOffersTheMemoryCard() async throws {
        for tools in [false, true] {
            let chat = try await chat([Self.outOfMemory(after: "one ", "two ", "three")], tools: tools)
            try await chat.send("go")

            XCTAssertEqual(chat.messages.map(\.content), ["go", "one two three", ""], "tools \(tools)")
            XCTAssertEqual(chat.messages.last?.errorNotice?.kind, .memory, "tools \(tools)")
            XCTAssertEqual(chat.messages.last?.errorNotice?.message, Self.outOfMemoryText, "tools \(tools)")
            XCTAssertFalse(chat.messages.contains { $0.isStreaming }, "tools \(tools)")
        }
    }

    // MARK: - The previous answer survives failed tries

    func testRegenerateAndRetryNeverLoseThePreviousAnswer() async throws {
        for tools in [false, true] {
            let chat = try await chat([Self.answer("first"), Self.refusal, Self.refusal, Self.refusal,
                                       Self.answer("second")], tools: tools)
            try await chat.send("go")
            for attempt in 1...3 {
                try await chat.regenerate()
                XCTAssertEqual(chat.messages.map(\.content), ["go", "first", ""], "tools \(tools), try \(attempt)")
                XCTAssertEqual(chat.messages.last?.errorNotice?.kind, .memory, "tools \(tools), try \(attempt)")
            }
            try await chat.regenerate()

            XCTAssertEqual(chat.messages.map(\.content), ["go", "second"], "tools \(tools)")
            XCTAssertEqual(chat.messages.last?.revisions.map(\.content), ["first", "second"], "tools \(tools)")
        }
    }

    func testATryThatSpendsItsTokensThinkingIsNotShownAsTheOldAnswer() async throws {
        let thinkingOnly = FakeServer.Reply(status: "200 OK", body:
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n\n"
            + "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n")
        let chat = try await chat([Self.answer("first"), thinkingOnly, Self.answer("second")], tools: false)
        try await chat.send("go")
        try await chat.regenerate()
        XCTAssertEqual(chat.messages.last?.content, "")
        XCTAssertNotNil(chat.messages.last?.truncationNotice)
        XCTAssertEqual(chat.messages.last?.revisions.map(\.content), ["first"])
        try await chat.regenerate()
        XCTAssertEqual(chat.messages.last?.revisions.map(\.content), ["first", "second"])
    }

    func testAFailedContinueAndItsRetriesKeepTheAnswer() async throws {
        let chat = try await chat([Self.answer("first"), Self.refusal, Self.refusal, Self.refusal,
                                   Self.answer("second")], tools: false)
        try await chat.send("go")
        try await chat.resumeReply()
        XCTAssertEqual(chat.messages.map(\.content), ["go", "first", ""])
        for attempt in 1...2 {
            try await chat.regenerate()
            XCTAssertEqual(chat.messages.map(\.content), ["go", "first", ""], "try \(attempt)")
        }
        try await chat.regenerate()

        XCTAssertEqual(chat.messages.map(\.content), ["go", "second"])
        XCTAssertEqual(chat.messages.last?.revisions.map(\.content), ["first", "second"])
    }

    // MARK: - The card

    private static func row(_ name: String) -> ModelInfo {
        ModelInfo(name: name, quantBits: 4, layers: 1, hiddenSize: 1, vocabSize: 1, contextLength: 1,
                  modelMaxTokens: 1, loaded: true, state: "ready", bytesResident: 1 << 30)
    }

    func testTheChatsOwnModelIsNeverOfferedForUnloading() {
        let cases: [(path: String, name: String?, served: String)] = [
            ("/c/hub/models--org--repo/snapshots/ed79daeb7c1adab095e5079c4552ae678398eb8f", "org/repo", "org/repo"),
            ("/m/loose/Model-Q4_K_M.gguf", "loose", "Model-Q4_K_M"),
            ("/m/org/repo-GGUF/Model-Q4_K_M.gguf", "org/repo-GGUF", "org/repo-GGUF"),
            ("/m/org/repo", "org/repo", "org/repo"),
        ]
        for c in cases {
            let notice = MediaErrorNotice.resolveChat(
                message: Self.refusalText, path: c.path, name: c.name, requestModelId: c.path,
                models: [Self.row(c.served), Self.row("other/model")], isRemote: false)
            XCTAssertEqual(notice.otherModelIds, ["other/model"], c.path)
        }
    }

    func testAnUnloadOfferKeepsTheServersAdvice() {
        let offer = MediaErrorNotice.resolveChat(
            message: Self.refusalText, path: "/m/org/repo", name: "org/repo", requestModelId: "/m/org/repo",
            models: [Self.row("other/model")], isRemote: false)
        XCTAssertTrue(offer.chatMessage.contains(Self.refusalText), offer.chatMessage)
        XCTAssertTrue(offer.chatMessage.contains(offer.displayMessage), offer.chatMessage)

        let alone = MediaErrorNotice.resolveChat(
            message: Self.refusalText, path: "/m/org/repo", name: "org/repo", requestModelId: "/m/org/repo",
            models: [], isRemote: false)
        XCTAssertEqual(alone.chatMessage, Self.refusalText)
    }

    // MARK: - Surfaces without an error card

    func testQuickLauncherShowsWhatArrivedAndWhyItStopped() async throws {
        let chat = try await chat([Self.outOfMemory(after: "half"), Self.refusal], tools: false)
        try await chat.send("go")
        var shown = ChatMessage.latestReply(in: chat.messages)
        XCTAssertEqual(shown.reply?.content, "half")
        XCTAssertEqual(shown.failure, Self.outOfMemoryText)

        try await chat.send("again")
        shown = ChatMessage.latestReply(in: chat.messages)
        XCTAssertNil(shown.reply, "the earlier turn's answer is not this one's")
        XCTAssertEqual(shown.failure, Self.refusalText)
    }

    func testATaskRunThatRanOutOfMemoryFails() async throws {
        for reply in [Self.refusal, Self.outOfMemory(after: "half")] {
            let chat = try await chat([reply], tools: true)
            try await chat.send("go")

            let outcome = TaskScheduler.outcome(of: chat.messages)
            XCTAssertEqual(outcome.status, .failed)
            XCTAssertEqual(outcome.summary, chat.messages.last?.errorNotice?.message)

            var run = TaskRun(taskId: UUID(), status: outcome.status)
            run.summary = outcome.summary
            let half = chat.messages.contains { $0.content == "half" }
            XCTAssertEqual(TelegramBridge.taskResultBody(run, chat.messages),
                           (half ? "half\n\n" : "") + (outcome.summary ?? ""))
        }
    }

    func testTelegramIsToldWhyThereIsNoAnswer() async throws {
        let server = try await FakeServer.start([Self.answer("earlier"), Self.refusal, Self.outOfMemory(after: "half")])
        addTeardownBlock { server.stop() }
        let app = QuietAppState(startServerAtLaunch: false)
        let saved = app.serverOptions
        defer { app.serverOptions = saved }
        app.serverOptions.telegram = .init()
        app.serverOptions.telegram.allowedChatIds = [42]
        app.selectedModelPath = ""
        app.server.port = server.port
        app.server.status = .running
        let bridge = TelegramBridge(appState: app)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubTelegram.self]
        bridge.session = URLSession(configuration: configuration)
        StubTelegram.sent = []

        for text in ["one", "two", "three"] {
            await bridge.handle(TelegramUpdate(updateId: 1, chatId: 42, text: text, senderName: "x", attachment: nil),
                                token: "1:x")
        }

        XCTAssertEqual(StubTelegram.sent, ["earlier", "⚠️ \(Self.refusalText)",
                                           "half\n\n⚠️ \(Self.outOfMemoryText)"])
    }

    func testVoiceModeSaysWhyThereIsNoAnswer() async throws {
        let server = try await FakeServer.start([Self.refusal])
        addTeardownBlock { server.stop() }
        let app = QuietAppState(startServerAtLaunch: false)
        app.selectedModelPath = ""
        app.server.port = server.port
        app.server.status = .running
        let session = ChatSession(title: "voice")
        app.chatSessions.append(session)
        let recognizer = VoiceModeControllerTests.FakeRecognizer()
        let synth = VoiceModeControllerTests.FakeSynth()
        let voice = VoiceModeController(recognizer: recognizer, synthesizer: synth,
                                        loadingCue: VoiceModeControllerTests.FakeCue(),
                                        chime: VoiceModeControllerTests.FakeWakeChime(), chatMode: true)
        voice.bind(appState: app)
        _ = await voice.begin(session: session.id)
        recognizer.onFinalTranscript?("what is up")
        try await wait { !synth.enqueued.isEmpty }

        XCTAssertEqual(synth.enqueued.joined(separator: " "), Self.refusalText)
        voice.end()
    }

    // MARK: - Harness

    private func wait(_ done: () -> Bool) async throws {
        for _ in 0..<1200 where !done() { try await Task.sleep(nanoseconds: 50_000_000) }
    }

    @MainActor
    private struct Chat {
        let app: AppState
        let id: UUID
        let config: ChatTurnEngine.TurnConfig

        var messages: [ChatMessage] { app.chatSessions.first { $0.id == id }?.messages ?? [] }

        func settle() async throws {
            for _ in 0..<1200 where app.chatEngine.isGenerating { try await Task.sleep(nanoseconds: 50_000_000) }
            XCTAssertFalse(app.chatEngine.isGenerating)
        }

        func send(_ text: String) async throws {
            app.chatEngine.runTurn(sessionId: id, userText: text, images: nil, videos: nil, audio: nil,
                                   config: config, approval: { _ in false })
            try await settle()
        }

        func regenerate() async throws {
            app.chatEngine.regenerate(sessionId: id, config: config, approval: { _ in false })
            try await settle()
        }

        func resumeReply() async throws {
            app.chatEngine.continueReply(sessionId: id, config: config)
            try await settle()
        }
    }

    private func chat(_ replies: [FakeServer.Reply], tools: Bool) async throws -> Chat {
        let server = try await FakeServer.start(replies)
        addTeardownBlock { server.stop() }
        let app = QuietAppState(startServerAtLaunch: false)
        app.selectedModelPath = ""
        app.server.port = server.port
        app.server.status = .running
        let session = ChatSession(title: "memory")
        app.chatSessions.append(session)
        return Chat(app: app, id: session.id,
                    config: ChatTurnEngine.TurnConfig(agentMode: tools, mcpMode: false, enableThinking: false,
                                                      voiceStyle: false, workingDirectory: nil, tools: [], maxTokens: 16))
    }

    /// Answers chat requests with the scripted replies in order; anything else is a 404.
    private final class FakeServer: @unchecked Sendable {
        struct Reply: Sendable { let status: String; let body: String }

        private let lock = NSLock()
        private var replies: [Reply]
        private var listener: NWListener?
        private(set) var port: UInt16 = 0

        private init(_ replies: [Reply]) { self.replies = replies }

        private func next() -> Reply? {
            lock.lock()
            defer { lock.unlock() }
            return replies.isEmpty ? nil : replies.removeFirst()
        }

        static func start(_ replies: [Reply]) async throws -> FakeServer {
            let server = FakeServer(replies)
            let listener = try NWListener(using: .tcp, on: .any)
            listener.newConnectionHandler = { connection in
                connection.start(queue: .global())
                connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, _, _ in
                    let chat = String(decoding: data ?? Data(), as: UTF8.self).hasPrefix("POST /v1/chat/completions")
                    let reply = (chat ? server.next() : nil) ?? Reply(status: "404 Not Found", body: "")
                    let text = "HTTP/1.1 \(reply.status)\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\(reply.body)"
                    connection.send(content: Data(text.utf8), isComplete: true,
                                    completion: .contentProcessed { _ in connection.cancel() })
                }
            }
            await withCheckedContinuation { (ready: CheckedContinuation<Void, Never>) in
                listener.stateUpdateHandler = { [weak listener] state in
                    if case .ready = state { listener?.stateUpdateHandler = nil; ready.resume() }
                }
                listener.start(queue: .global())
            }
            server.listener = listener
            server.port = listener.port?.rawValue ?? 0
            return server
        }

        func stop() { listener?.cancel() }
    }

    /// Answers every Bot API call locally and keeps what the bot said.
    private final class StubTelegram: URLProtocol {
        nonisolated(unsafe) static var sent: [String] = []
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            var body = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                var buffer = [UInt8](repeating: 0, count: 4096)
                while stream.hasBytesAvailable {
                    let n = stream.read(&buffer, maxLength: buffer.count)
                    if n <= 0 { break }
                    body.append(contentsOf: buffer[0..<n])
                }
                stream.close()
            }
            if request.url?.lastPathComponent == "sendMessage",
               let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
               let text = json["text"] as? String {
                Self.sent.append(text)
            }
            let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(#"{"ok":true}"#.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }
}
