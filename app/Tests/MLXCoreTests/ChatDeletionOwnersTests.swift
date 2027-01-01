import AppKit
import XCTest
@testable import MLXCore

/// Delete and Undo against the Telegram bridge, which runs its turns on its own engine.
@MainActor
final class ChatDeletionOwnersTests: XCTestCase {

    private final class IsolatedAppState: AppState {
        override func loadChatHistory() {}
        override func saveChatHistory() {}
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

    /// A turn holds its app unowned, so one that outlives a failed test must still find it.
    private static var kept: [IsolatedAppState] = []
    private var app: IsolatedAppState!
    private var savedOptions: ServerOptions!
    private var listener: Int32 = -1

    override func setUp() async throws {
        _ = NSApplication.shared
        app = IsolatedAppState(startServerAtLaunch: false)
        Self.kept.append(app)
        app.undoWindow = .seconds(600)
        savedOptions = app.serverOptions
        app.serverOptions.telegram = .init()
        app.serverOptions.telegram.allowedChatIds = [42]
        app.serverOptions.telegram.agentMode = false
        app.server.port = try silentServer()
        app.server.status = .running
        StubTelegram.sent = []
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubTelegram.self]
        app.telegramBridge.session = URLSession(configuration: configuration)
    }

    override func tearDown() async throws {
        app.chatEngine.stop()
        app.deleteSessions(Set(app.chatSessions.map(\.id)))
        try await wait { !self.app.telegramBridge.isProcessing }
        app.serverOptions = savedOptions
        app = nil
        close(listener)
    }

    /// Accepts connections and never answers, so a turn stays in flight until it is stopped.
    private func silentServer() throws -> UInt16 {
        listener = socket(AF_INET, SOCK_STREAM, 0)
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(listener, $0, length) == 0 && listen(listener, 16) == 0 && getsockname(listener, $0, &length) == 0
            }
        }
        XCTAssertTrue(bound)
        return UInt16(bigEndian: address.sin_port)
    }

    /// From here on, every request to the silent server gets a whole reply.
    private func answerRequests(_ reply: String) {
        let server = listener
        Thread.detachNewThread {
            let response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                + "data: {\"choices\":[{\"delta\":{\"content\":\"\(reply)\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
            var buffer = [UInt8](repeating: 0, count: 65536)
            while true {
                let client = accept(server, nil, nil)
                if client < 0 { return }
                var on: Int32 = 1
                setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
                _ = read(client, &buffer, buffer.count)
                _ = write(client, response, response.utf8.count)
                shutdown(client, SHUT_WR)
                while read(client, &buffer, buffer.count) > 0 {}
                close(client)
            }
        }
    }

    private func wait(file: StaticString = #filePath, line: UInt = #line, _ done: () -> Bool) async throws {
        for _ in 0..<200 where !done() { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertTrue(done(), "timed out", file: file, line: line)
    }

    /// A message from the phone whose answer is still being written.
    private func ask(_ text: String) async throws -> UUID {
        let bridge = app.telegramBridge
        let known = Set(app.chatSessions.map(\.id))
        let update = TelegramUpdate(updateId: 1, chatId: 42, text: text, senderName: "x", attachment: nil)
        Task { await bridge.handle(update, token: "1:x") }
        try await wait { self.app.chatSessions.contains { !known.contains($0.id) && $0.messages.count == 2 } }
        return try XCTUnwrap(app.chatSessions.first { !known.contains($0.id) }?.id)
    }

    func testDeletingATelegramChatStopsItsTurn() async throws {
        let id = try await ask("question")
        app.updateLastMessage(in: id, content: "half an ans")

        app.deleteSession(id)

        try await wait { !self.app.telegramBridge.isProcessing }
        XCTAssertEqual(StubTelegram.sent, [], "nothing goes to the phone for a deleted chat")
        app.undoDeleteChats()
        XCTAssertEqual(app.chatSessions.first?.messages.map(\.content), ["question", "half an ans"])
        XCTAssertEqual(app.chatSessions.first?.messages.last?.isStreaming, false)
    }

    func testUndoingAtOnceStillSendsNoCutOffReply() async throws {
        let id = try await ask("question")
        app.updateLastMessage(in: id, content: "half an ans")

        app.deleteSession(id)
        app.undoDeleteChats()

        try await wait { !self.app.telegramBridge.isProcessing }
        XCTAssertEqual(StubTelegram.sent, [])
    }

    /// A bridge restart gives up the wait while the turn runs on.
    func testAnAbandonedTurnsDeleteDoesNotSilenceTheNextReply() async throws {
        let bridge = app.telegramBridge
        func handle(_ text: String) -> Task<Void, Never> {
            let update = TelegramUpdate(updateId: 1, chatId: 42, text: text, senderName: "x", attachment: nil)
            return Task { await bridge.handle(update, token: "1:x") }
        }
        let waiting = handle("one")
        try await wait { self.app.chatSessions.first?.messages.count == 2 }
        let id = app.chatSessions[0].id
        waiting.cancel()
        try await wait { !bridge.isProcessing }
        app.deleteSession(id)
        app.undoDeleteChats()
        answerRequests("answer")

        _ = handle("two")
        try await wait { StubTelegram.sent.contains("answer") }
        XCTAssertEqual(app.chatSessions.map(\.id), [id])
    }

    func testAPhoneMessageBeforeUndoKeepsBothConversations() async throws {
        let first = try await ask("one")
        app.deleteSession(first)
        try await wait { !self.app.telegramBridge.isProcessing }

        let second = try await ask("two")
        app.undoDeleteChats()

        XCTAssertNotEqual(first, second)
        let asked = Dictionary(uniqueKeysWithValues: app.chatSessions.map { ($0.id, $0.messages.first?.content) })
        XCTAssertEqual(asked, [first: "one", second: "two"])
        XCTAssertTrue(app.telegramBridge.isProcessing, "the new turn carries on")
    }
}
