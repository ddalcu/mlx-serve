import XCTest
@testable import MLXCore

/// Who gets to own a bot with an empty allow-list, driven through the bridge's message handler.
@MainActor
final class TelegramPairingTests: XCTestCase {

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
            if let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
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

    private func message(_ chatId: Int64, _ text: String) -> TelegramUpdate {
        TelegramUpdate(updateId: 1, chatId: chatId, text: text, senderName: "x", attachment: nil)
    }

    func testAStrangerCannotAdoptTheBot() async {
        _ = NSApplication.shared   // AppState's launch wiring reads NSApp
        StubTelegram.sent = []
        let app = AppState(startServerAtLaunch: false)
        let saved = app.serverOptions
        defer { app.serverOptions = saved }
        app.serverOptions.telegram = .init()
        let bridge = TelegramBridge(appState: app)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubTelegram.self]
        bridge.session = URLSession(configuration: configuration)

        await bridge.handle(message(666, "hi"), token: "1:x")
        XCTAssertEqual(app.serverOptions.telegram.allowedChatIds, [], "a stranger became the owner: \(StubTelegram.sent)")

        let code = bridge.pairingCode
        await bridge.handle(message(42, code), token: "1:x")
        XCTAssertEqual(app.serverOptions.telegram.allowedChatIds, [42])
        XCTAssertNotEqual(bridge.pairingCode, code, "a spent code must not adopt the next chat")
        XCTAssertEqual(StubTelegram.sent.count, 2, "the code itself is not a prompt: \(StubTelegram.sent)")
    }

    func testAFailedTaskSendsTheReasonAndThePartialAnswer() async throws {
        _ = NSApplication.shared
        let app = AppState(startServerAtLaunch: false)
        let saved = app.serverOptions
        defer { app.serverOptions = saved }
        app.serverOptions.telegram = .init()
        app.serverOptions.telegram.botToken = "1:x"
        let bridge = TelegramBridge(appState: app)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubTelegram.self]
        bridge.session = URLSession(configuration: configuration)

        let goal = ChatMessage(role: .user, content: "go")
        let partial = ChatMessage(role: .assistant, content: "half an answer")
        var looped = partial
        looped.truncationNotice = .init(cause: .repetitionLoop, maxTokens: 16)
        var card = ChatMessage(role: .assistant, content: "")
        card.errorNotice = ChatErrorNotice(kind: .generic, message: "HTTP 500: boom")
        var gaveUp = ChatMessage(role: .assistant, content: ChatTurnEngine.roundLimitText)
        gaveUp.agentGiveUp = .roundLimit
        var errored = ChatMessage(role: .assistant, content: "half an answer\n\n[Server Error: GPU gave up]")
        errored.serverError = "GPU gave up"
        var errorOnly = ChatMessage(role: .assistant, content: "\n\n[Server Error: GPU gave up]")
        errorOnly.serverError = "GPU gave up"
        var toolResult = ChatMessage(role: .system, content: "file contents")
        toolResult.toolCallId = "call-1"

        for (transcript, extra) in [([goal, looped], "\n\nhalf an answer"),
                                    ([goal, partial, card], "\n\nhalf an answer"),
                                    ([goal, errored], "\n\nhalf an answer"),
                                    ([goal, errorOnly], ""),
                                    ([goal, partial, gaveUp], ""),
                                    ([goal, partial, toolResult], "")] {
            let task = ScheduledTask(title: "Digest", goal: "go", trigger: .dailyAt(hour: 9, minute: 0))
            let outcome = TaskScheduler.outcome(of: transcript)
            XCTAssertEqual(outcome.status, .failed)
            var run = TaskRun(taskId: task.id, status: outcome.status)
            run.summary = outcome.summary
            let file = TaskPaths.transcriptFile(task.id, run.id)
            try FileManager.default.createDirectory(atPath: TaskPaths.runDir(task.id, run.id),
                                                    withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(atPath: TaskPaths.taskDir(task.id)) }
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            try encoder.encode(transcript).write(to: URL(fileURLWithPath: file))

            StubTelegram.sent = []
            bridge.deliverTaskResult(chatId: 42, task: task, run: run)
            for _ in 0..<100 where StubTelegram.sent.isEmpty {
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            XCTAssertEqual(StubTelegram.sent, ["⚠️ Task “Digest” failed\n\n\(run.summary ?? "")\(extra)"])
        }
    }
}
