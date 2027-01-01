import AppKit
import XCTest
@testable import MLXCore

/// Undo against the other things that touch chats: the Telegram bridge's own engine, and
/// the empty chat the window opens when the last one is deleted.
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

    private func wait(_ done: () -> Bool) async throws {
        for _ in 0..<200 where !done() { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertTrue(done(), "timed out")
    }

    // MARK: - Telegram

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

    // MARK: - The empty chat the window opens

    private var titles: [String] { app.chatSessions.map(\.title) }

    private func onlyChat() -> UUID {
        let chat = ChatSession(title: "real")
        app.chatSessions = [chat]
        app.activeChatId = chat.id
        return chat.id
    }

    func testUndoTakesBackTheEmptyChat() {
        let id = onlyChat()
        app.deleteSession(id)
        app.openFillerChat()

        app.undoDeleteChats()

        XCTAssertEqual(titles, ["real"])
        XCTAssertEqual(app.activeChatId, id)
    }

    func testDeletingTheEmptyChatTooStillReturnsToTheRealOne() {
        let id = onlyChat()
        app.deleteSession(id)
        app.openFillerChat()
        app.deleteSession(app.activeChatId!)
        app.openFillerChat()

        app.undoDeleteChats()

        XCTAssertEqual(titles, ["real"])
        XCTAssertEqual(app.activeChatId, id)
    }

    func testAnEmptyChatWithSomethingInItStays() {
        let uses: [(String, (UUID) -> Void)] = [
            ("a message", { self.app.appendMessage(to: $0, message: ChatMessage(role: .assistant, content: "hi")) }),
            ("a draft or attachment", { _ in self.app.composerHoldsInput = true }),
            ("an attached folder", { id in
                let i = self.app.chatSessions.firstIndex { $0.id == id }!
                self.app.chatSessions[i].attachedFolderPath = "/tmp"
            }),
        ]
        for (what, use) in uses {
            app.composerHoldsInput = false
            let id = onlyChat()
            app.deleteSession(id)
            app.openFillerChat()
            let filler = app.activeChatId!
            use(filler)

            app.undoDeleteChats()

            XCTAssertEqual(app.chatSessions.map(\.id), [filler, id], what)
            XCTAssertEqual(app.activeChatId, id, what)
        }
    }

    func testAChatTheUserStartedStays() {
        let id = onlyChat()
        app.deleteSession(id)
        let started = app.newChatSession()

        app.undoDeleteChats()

        XCTAssertEqual(app.chatSessions.map(\.id), [started, id])
    }
}
