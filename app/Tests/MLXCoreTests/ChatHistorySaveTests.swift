import AppKit
import XCTest
@testable import MLXCore

/// When the chat history is handed to disk. `RecordingAppState` stands in for
/// the database, so nothing here writes the real `~/.mlx-serve`.
@MainActor
final class ChatHistorySaveTests: XCTestCase {

    private final class RecordingAppState: AppState {
        var saved: [[ChatSession]] = []
        override func saveChatHistory() { saved.append(chatSessions) }
        func savedMessages(_ id: UUID) -> [ChatMessage]? { saved.last?.first { $0.id == id }?.messages }
    }

    func testThePromptIsSavedAsTheTurnStarts() {
        for tools in [false, true] {
            let (app, id) = startTurn(tools: tools)
            XCTAssertEqual(app.savedMessages(id)?.map(\.content), ["keep me"], "tools \(tools)")
            app.chatEngine.stop(sessionId: id)
        }
    }

    func testQuittingMidReplySavesWhatArrived() {
        let (app, id) = startTurn(tools: false)
        app.updateLastMessage(in: id, content: "half an ans")
        app.saved = []

        NotificationCenter.default.post(name: NSApplication.willTerminateNotification, object: NSApp)

        XCTAssertEqual(app.savedMessages(id)?.map(\.content), ["keep me", "half an ans"])
        XCTAssertEqual(app.savedMessages(id)?.last?.isStreaming, false)
    }

    private func startTurn(tools: Bool) -> (RecordingAppState, UUID) {
        _ = NSApplication.shared
        let app = RecordingAppState(startServerAtLaunch: false)
        app.server.port = 1   // nothing listens: the turn is stopped before it asks
        app.server.status = .running
        let session = ChatSession(title: "save")
        app.chatSessions.append(session)
        let config = ChatTurnEngine.TurnConfig(agentMode: tools, mcpMode: false, enableThinking: false,
                                               voiceStyle: false, workingDirectory: nil, tools: [], maxTokens: 16)
        app.chatEngine.runTurn(sessionId: session.id, userText: "keep me", images: nil, videos: nil, audio: nil,
                               config: config, approval: { _ in false })
        return (app, session.id)
    }
}
