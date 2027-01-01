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
            let app = QuietAppState(startServerAtLaunch: false)
            app.server.port = try XCTUnwrap(listener.port).rawValue
            app.server.status = .running
            app.selectedModelPath = ""
            let session = ChatSession(title: "error frame")
            app.chatSessions.append(session)
            let config = ChatTurnEngine.TurnConfig(agentMode: tools, mcpMode: false, enableThinking: false,
                                                   voiceStyle: false, workingDirectory: nil, tools: [], maxTokens: 16)
            app.chatEngine.runTurn(sessionId: session.id, userText: "go", images: nil, videos: nil, audio: nil,
                                   config: config, approval: { _ in false })
            func messages() -> [ChatMessage] { app.chatSessions.first { $0.id == session.id }?.messages ?? [] }
            for _ in 0..<100 where messages().count < 2 || app.chatEngine.isGenerating {
                try await Task.sleep(nanoseconds: 100_000_000)
            }
            XCTAssertEqual(messages().map(\.content), ["go", "one two three\n\n[Server Error: GPU gave up]"],
                           "tools \(tools)")
            XCTAssertFalse(messages().contains { $0.isStreaming }, "tools \(tools)")
            let saved = try JSONDecoder().decode([ChatMessage].self, from: JSONEncoder().encode(messages()))
            let outcome = TaskScheduler.outcome(of: saved)
            XCTAssertEqual(outcome.status, .failed, "tools \(tools)")
            XCTAssertEqual(outcome.summary, "GPU gave up", "tools \(tools)")
        }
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
