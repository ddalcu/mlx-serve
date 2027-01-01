import AppKit
import XCTest
@testable import MLXCore

/// Delete, Undo and the end of the offer, through `AppState`. The history is never
/// opened and attachments live in a temporary folder.
@MainActor
final class ChatDeletionUndoTests: XCTestCase {

    private final class IsolatedAppState: AppState {
        override func loadChatHistory() {}
        override func saveChatHistory() {}
    }

    private var root = ""
    private var app: IsolatedAppState!

    override func setUp() async throws {
        _ = NSApplication.shared
        root = (NSTemporaryDirectory() as NSString).appendingPathComponent("undo-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        app = IsolatedAppState(startServerAtLaunch: false)
        app.attachmentRoot = root
        app.undoWindow = .seconds(600)
        app.server.port = 1   // nothing listens
        app.server.status = .running
    }

    override func tearDown() async throws {
        app.chatEngine.stop()
        app = nil
        try? FileManager.default.removeItem(atPath: root)
    }

    private var titles: [String] { app.chatSessions.map(\.title) }

    private func file(_ name: String) throws -> String {
        let path = (root as NSString).appendingPathComponent(name)
        try Data(name.utf8).write(to: URL(fileURLWithPath: path))
        return path
    }

    private func exists(_ path: String) -> Bool { FileManager.default.fileExists(atPath: path) }

    private func message(_ files: [String]) -> ChatMessage {
        var message = ChatMessage(role: .user, content: "picture")
        message.images = files.map { ChatImage(data: Data(), path: $0) }
        return message
    }

    /// Chats in the order given, the first one open.
    @discardableResult
    private func chats(_ names: String...) -> [UUID] {
        app.chatSessions = names.map { ChatSession(title: $0) }
        app.activeChatId = app.chatSessions.first?.id
        return app.chatSessions.map(\.id)
    }

    // MARK: - More than one delete

    func testASecondDeleteCanStillBeUndoneWithTheFirst() throws {
        let ids = chats("a", "b", "c")
        let ofA = try file("a.png"), ofB = try file("b.png")
        app.chatSessions[0].messages = [message([ofA])]
        app.chatSessions[1].messages = [message([ofB])]

        app.deleteSession(ids[1])
        app.deleteSession(ids[0])
        XCTAssertEqual(app.deletedChats?.ids, [ids[0], ids[1]])
        XCTAssertTrue(exists(ofB), "the first delete is not final while the bar is up")

        app.undoDeleteChats()
        XCTAssertEqual(titles, ["a", "b", "c"])
        XCTAssertNil(app.deletedChats)
        app.commitChatDeletion()
        XCTAssertTrue(exists(ofA) && exists(ofB))
    }

    func testUndoReopensTheChatThatWasOpen() {
        let ids = chats("a", "b", "c")
        app.activeChatId = ids[1]
        app.deleteSession(ids[1])
        app.deleteSession(ids[0])   // opened only because b went
        app.undoDeleteChats()
        XCTAssertEqual(app.activeChatId, ids[1])
    }

    func testUndoReturnsToTheChatOpenAtTheFirstDelete() {
        let ids = chats("a", "b", "c")
        app.activeChatId = ids[1]
        app.deleteSession(ids[1])
        app.activeChatId = ids[2]
        app.deleteSession(ids[2])
        app.undoDeleteChats()
        XCTAssertEqual(app.activeChatId, ids[1])
    }

    func testUndoLeavesYouInTheChatYouAreInWhenTheOpenOneWasNotDeleted() {
        let ids = chats("a", "b", "c")
        app.deleteSession(ids[1])
        app.activeChatId = ids[2]
        app.undoDeleteChats()
        XCTAssertEqual(app.activeChatId, ids[2])

        app.deleteSession(ids[1])
        app.deleteSession(ids[2])   // the open one, deleted second
        app.undoDeleteChats()
        XCTAssertEqual(app.activeChatId, ids[2])
    }

    func testAChatStartedBeforeUndoDoesNotReorderTheOthers() {
        let ids = chats("a", "b", "c", "d")
        app.deleteSessions([ids[1], ids[2]])
        app.chatSessions.insert(ChatSession(title: "new"), at: 0)
        app.deleteSession(ids[0])
        app.undoDeleteChats()
        XCTAssertEqual(titles, ["new", "a", "b", "c", "d"])
    }

    // MARK: - The end of the offer

    func testALaterDeleteRestartsTheTimeAndFilesGoWhenItIsUp() async throws {
        app.undoWindow = .seconds(5)
        let ids = chats("a", "b")
        let ofA = try file("a.png")
        app.chatSessions[0].messages = [message([ofA])]

        app.deleteSession(ids[0])
        try await Task.sleep(for: .seconds(3))
        app.deleteSession(ids[1])
        try await Task.sleep(for: .seconds(3))
        XCTAssertEqual(app.deletedChats?.ids.count, 2, "6s after the first delete, 3s after the last")
        XCTAssertTrue(exists(ofA))

        try await wait { self.app.deletedChats == nil }
        XCTAssertFalse(exists(ofA))
    }

    func testOnlyFilesNoOtherChatUsesAreRemoved() throws {
        let ids = chats("a", "b", "keeper")
        let ofA = try file("a.png"), ofB = try file("b.png"), shared = try file("shared.png")
        app.chatSessions[0].messages = [message([ofA, shared])]
        app.chatSessions[1].messages = [message([ofB])]
        app.chatSessions[2].messages = [message([shared])]

        app.deleteSession(ids[0])
        app.deleteSession(ids[1])
        XCTAssertTrue(exists(ofA) && exists(ofB) && exists(shared))
        app.commitChatDeletion()
        XCTAssertFalse(exists(ofA) || exists(ofB))
        XCTAssertTrue(exists(shared))
    }

    func testARestoredChatKeepsItsFilesPastTheTime() async throws {
        app.undoWindow = .milliseconds(100)
        let ids = chats("a")
        let ofA = try file("a.png")
        app.chatSessions[0].messages = [message([ofA])]
        app.deleteSession(ids[0])
        app.undoDeleteChats()
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertTrue(exists(ofA))
    }

    // MARK: - A chat that is still replying

    private func config(mcp: Bool = false) -> ChatTurnEngine.TurnConfig {
        ChatTurnEngine.TurnConfig(agentMode: false, mcpMode: mcp, enableThinking: false,
                                  voiceStyle: false, workingDirectory: nil, tools: [], maxTokens: 16)
    }

    private func deleteAndUndo(_ id: UUID) {
        app.deleteSession(id)
        app.undoDeleteChats()
    }

    func testDeleteDuringRegenerateKeepsThePreviousReply() throws {
        let id = chats("a")[0]
        app.chatSessions[0].messages = [ChatMessage(role: .user, content: "question"),
                                        ChatMessage(role: .assistant, content: "first")]
        app.chatEngine.regenerate(sessionId: id, config: config(), approval: { _ in false })
        app.updateLastMessage(in: id, content: "second")

        deleteAndUndo(id)

        let reply = try XCTUnwrap(app.chatSessions.first?.messages.last)
        XCTAssertEqual(reply.content, "second")
        XCTAssertEqual(reply.revisions.map(\.content), ["first", "second"])
        XCTAssertEqual(reply.activeRevision, 1)
        XCTAssertFalse(reply.isStreaming)
        XCTAssertFalse(app.chatEngine.isGenerating)
    }

    func testDeleteDuringContinueKeepsTheExtensionInTheVersionShown() throws {
        let id = chats("a")[0]
        var reply = ChatMessage(role: .assistant, content: "two")
        reply.revisions = [MessageRevision(content: "one"), MessageRevision(content: "two")]
        reply.activeRevision = 1
        app.chatSessions[0].messages = [ChatMessage(role: .user, content: "question"), reply]
        app.chatEngine.continueReply(sessionId: id, config: config())
        app.updateLastMessage(in: id, content: " more")

        deleteAndUndo(id)

        let restored = try XCTUnwrap(app.chatSessions.first?.messages.last)
        XCTAssertEqual(restored.content, "two more")
        XCTAssertEqual(restored.revisions.map(\.content), ["one", "two more"])
    }

    func testAQueuedSteeringNoteComesBackWithTheChat() {
        let id = chats("a", "b")[1]
        app.chatEngine.runTurn(sessionId: id, userText: "go", images: nil, videos: nil, audio: nil,
                               config: config(), approval: { _ in false })
        app.chatEngine.setSteeringNote("and then this", for: id)

        deleteAndUndo(id)

        XCTAssertEqual(app.chatEngine.steering.note(for: id), "and then this")
        XCTAssertFalse(app.chatEngine.activity.unseen.contains(id))
    }

    func testASteeringNoteGoesWhenTheOfferEnds() {
        let id = chats("a")[0]
        app.chatEngine.setSteeringNote("never sent", for: id)
        app.deleteSession(id)
        app.commitChatDeletion()
        XCTAssertNil(app.chatEngine.steering.note(for: id))
    }

    func testTheWaitingBubbleDoesNotComeBack() async throws {
        let mcp = try file("mcp.json")
        try Data(#"{"mcpServers":{"slow":{"command":"/bin/sleep","args":["2"]}}}"#.utf8)
            .write(to: URL(fileURLWithPath: mcp))
        let previous = ProcessInfo.processInfo.environment["MCP_CONFIG_PATH"]
        setenv("MCP_CONFIG_PATH", mcp, 1)
        defer {
            if let previous { setenv("MCP_CONFIG_PATH", previous, 1) } else { unsetenv("MCP_CONFIG_PATH") }
        }
        let id = chats("a")[0]
        app.chatEngine.runTurn(sessionId: id, userText: "go", images: nil, videos: nil, audio: nil,
                               config: config(mcp: true), approval: { _ in false })
        try await wait { self.app.mcpManager.isStarting }
        XCTAssertEqual(app.chatSessions[0].messages.map(\.content), ["go", ""])

        app.deleteSession(id)
        try await wait { !self.app.mcpManager.isStarting }
        app.undoDeleteChats()

        XCTAssertEqual(app.chatSessions.first?.messages.map(\.content), ["go"])
    }

    private func wait(_ done: () -> Bool) async throws {
        for _ in 0..<200 where !done() { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertTrue(done(), "timed out")
    }
}
