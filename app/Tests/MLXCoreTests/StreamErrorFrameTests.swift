import AppKit
import Network
import XCTest
@testable import MLXCore

/// A server `error` frame after the stream has started.
@MainActor
final class StreamErrorFrameTests: XCTestCase {

    private static func frame(content: String) -> String {
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\(content)\"}}]}"
    }
    private static let errorFrame = "data: {\"error\":{\"message\":\"GPU gave up\",\"type\":\"server_error\",\"code\":503},\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}"

    func testAnErrorFrameIsMarkedAndItsTextStillArrives() async throws {
        let input = AsyncStream<String> { continuation in
            for line in [Self.frame(content: "half"), Self.errorFrame, "data: [DONE]"] { continuation.yield(line) }
            continuation.finish()
        }
        let output = AsyncThrowingStream<SSEEvent, Error>.makeStream()
        try await APIClient.consumeChatLines(input, continuation: output.continuation)
        var text = "", errors: [String] = [], done = false
        for try await event in output.stream {
            if case .content(let delta) = event { text += delta }
            if case .serverError(let message) = event { errors.append(message) }
            if case .done = event { done = true }
        }
        XCTAssertEqual(text, "half\n\n[Server Error: GPU gave up]")
        XCTAssertEqual(errors, ["GPU gave up"])
        XCTAssertTrue(done)
    }

    private func parse(_ lines: [String]) async throws -> (text: String, errors: Int) {
        let input = AsyncStream<String> { continuation in
            for line in lines { continuation.yield(line) }
            continuation.finish()
        }
        let output = AsyncThrowingStream<SSEEvent, Error>.makeStream()
        try await APIClient.consumeChatLines(input, continuation: output.continuation)
        var text = "", errors = 0
        for try await event in output.stream {
            if case .content(let delta) = event { text += delta }
            if case .serverError = event { errors += 1 }
        }
        return (text, errors)
    }

    func testAStreamThatJustStopsIsMarkedWithoutAddingText() async throws {
        let cut = try await parse([Self.frame(content: "half")])
        XCTAssertEqual(cut.text, "half")
        XCTAssertEqual(cut.errors, 1)
    }

    func testEitherEndSignalOrAToolCallCountsAsFinished() async throws {
        let stop = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}"
        let call = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"shell\",\"arguments\":\"{}\"}}]}}]}"
        for lines in [[Self.frame(content: "x"), stop], [Self.frame(content: "x"), "data: [DONE]"], [call]] {
            let parsed = try await parse(lines)
            XCTAssertEqual(parsed.errors, 0, "\(lines)")
        }
    }

    func testACancelledStreamIsNotMarked() async throws {
        let input = AsyncStream<String> { $0.yield(Self.frame(content: "half")) }
        let output = AsyncThrowingStream<SSEEvent, Error>.makeStream()
        let reading = Task { try await APIClient.consumeChatLines(input, continuation: output.continuation) }
        var events = output.stream.makeAsyncIterator()
        _ = try await events.next()
        reading.cancel()
        while let event = try await events.next() {
            if case .serverError = event { XCTFail("marked a cancelled stream") }
        }
    }

    private final class QuietAppState: AppState {
        override func saveChatHistory() {}
    }

    func testAChatKeepsTheErrorTextAndTheSameTurnAsATaskFails() async throws {
        _ = NSApplication.shared
        let body = [Self.frame(content: "one "), Self.frame(content: "two "), Self.frame(content: "three"),
                    Self.errorFrame].map { $0 + "\n\n" }.joined()
        let listener = try await Self.serve(body)
        defer { listener.cancel() }
        for tools in [false, true] {
            let messages = try await turn(listener, tools: tools)
            XCTAssertEqual(messages.map(\.content), ["go", "one two three\n\n[Server Error: GPU gave up]"],
                           "tools \(tools)")
            XCTAssertFalse(messages.contains { $0.isStreaming }, "tools \(tools)")
            let outcome = TaskScheduler.outcome(of: messages)
            XCTAssertEqual(outcome.status, .failed, "tools \(tools)")
            XCTAssertEqual(outcome.summary, "GPU gave up", "tools \(tools)")
        }
    }

    func testAReplyCutByADeadServerFailsTheTask() async throws {
        _ = NSApplication.shared
        let listener = try await Self.serve(Self.frame(content: "half") + "\n\n")
        defer { listener.cancel() }
        for tools in [false, true] {
            let messages = try await turn(listener, tools: tools)
            XCTAssertEqual(messages.map(\.content), ["go", "half"], "tools \(tools)")
            XCTAssertEqual(TaskScheduler.outcome(of: messages).status, .failed, "tools \(tools)")
        }
    }

    func testABrokenToolCallAfterItsRetryFailsTheTaskAndAddsNoRow() async throws {
        _ = NSApplication.shared
        let markup = "<tool_call>broken"
        let listener = try await Self.serve(Self.frame(content: markup) + "\n\ndata: [DONE]\n\n")
        defer { listener.cancel() }
        let messages = try await turn(listener, tools: true)
        XCTAssertEqual(messages.filter { $0.role == .assistant }.map(\.content), [markup, markup])
        XCTAssertEqual(messages.last?.content, markup)
        XCTAssertEqual(TaskScheduler.outcome(of: messages).status, .failed)
    }

    func testAnAnswerThatOnlyNamesAToolTagCompletes() async throws {
        _ = NSApplication.shared
        for answer in ["Each call is wrapped in `<tool_call>` tags.",
                       "It opens with **<tool_call>** and closes after the arguments.",
                       "The raw <tool_call> tag leaks sometimes.",
                       "A call opens with <tool_call>.",
                       "Example:\n```\n<tool_call>\n{\"name\": \"shell\"}\n</tool_call>\n```",
                       "Write <function=NAME> first, then the arguments."] {
            let messages = try await turn(replying: answer)
            XCTAssertEqual(messages.last?.content, answer)
            XCTAssertEqual(TaskScheduler.outcome(of: messages).status, .completed, answer)
        }
    }

    func testACallShapedTagStillFails() async throws {
        _ = NSApplication.shared
        for reply in ["<tool_call>\n{\"name\": \"shell\", \"arguments\":",
                      "Let me look.\n<|tool_call>call:shell{command:",
                      "<function=shell>\n<parameter=command>\nls"  + "\n</function>"] {
            let messages = try await turn(replying: reply)
            XCTAssertEqual(TaskScheduler.outcome(of: messages).status, .failed, reply)
        }
    }

    /// An agent turn whose every reply is `text`.
    private func turn(replying text: String) async throws -> [ChatMessage] {
        let chunk = try JSONSerialization.data(withJSONObject: ["choices": [["delta": ["content": text]]]])
        let listener = try await Self.serve("data: " + String(decoding: chunk, as: UTF8.self) + "\n\ndata: [DONE]\n\n")
        defer { listener.cancel() }
        return try await turn(listener, tools: true)
    }

    /// One turn against the stub, returned as a saved transcript would read back.
    private func turn(_ listener: NWListener, tools: Bool) async throws -> [ChatMessage] {
        let app = QuietAppState(startServerAtLaunch: false)
        app.server.port = try XCTUnwrap(listener.port).rawValue
        app.server.status = .running
        app.selectedModelPath = ""
        let session = ChatSession(title: "stub")
        app.chatSessions.append(session)
        let config = ChatTurnEngine.TurnConfig(agentMode: tools, mcpMode: false, enableThinking: false,
                                               voiceStyle: false, workingDirectory: nil, tools: [], maxTokens: 16)
        app.chatEngine.runTurn(sessionId: session.id, userText: "go", images: nil, videos: nil, audio: nil,
                               config: config, approval: { _ in false })
        func messages() -> [ChatMessage] { app.chatSessions.first { $0.id == session.id }?.messages ?? [] }
        for _ in 0..<100 where messages().count < 2 || app.chatEngine.isGenerating {
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        return try JSONDecoder().decode([ChatMessage].self, from: JSONEncoder().encode(messages()))
    }

    /// Answers chat requests with `events`; anything else is a 404.
    private static func serve(_ events: String) async throws -> NWListener {
        let listener = try NWListener(using: .tcp, on: .any)
        listener.newConnectionHandler = { connection in
            connection.start(queue: .global())
            connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, _, _ in
                let chat = String(decoding: data ?? Data(), as: UTF8.self).hasPrefix("POST /v1/chat/completions")
                let head = chat ? "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" : "HTTP/1.1 404 Not Found\r\n"
                let reply = head + "Connection: close\r\n\r\n" + (chat ? events : "")
                connection.send(content: Data(reply.utf8), isComplete: true,
                                completion: .contentProcessed { _ in connection.cancel() })
            }
        }
        await withCheckedContinuation { (ready: CheckedContinuation<Void, Never>) in
            listener.stateUpdateHandler = { [weak listener] state in
                if case .ready = state { listener?.stateUpdateHandler = nil; ready.resume() }
            }
            listener.start(queue: .global())
        }
        return listener
    }
}
