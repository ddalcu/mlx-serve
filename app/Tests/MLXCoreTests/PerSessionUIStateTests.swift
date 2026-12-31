import XCTest
@testable import MLXCore

/// Per-tab UI-state regressions. The text-chat window reuses one `ChatDetailView`
/// across `sessionId` changes (SwiftUI swaps the `sessionId` `let` rather than
/// rebuilding the view), so any app-wide `@State`/engine flag that isn't keyed by
/// session id leaks — or gets wiped — across chat tabs. Two such flags bit users:
///
///  1. "Allow all tools this session" was a single `Bool` that an explicit
///     `.onChange(of: sessionId)` reset on every tab switch → granting it in tab A
///     was forgotten the moment you looked at tab B (and on return to A).
///  2. The Stop button read the engine's single `isGenerating` → every tab showed
///     Stop while ANY chat was mid-turn.
///
/// Both fixes scope the decision to the session id; these pin the pure helpers.
final class PerSessionUIStateTests: XCTestCase {

    // MARK: - "Allow all this session" is remembered per tab

    func testAllowAllIsScopedPerSession() {
        let a = UUID(); let b = UUID()
        var store = SessionToolAllowList()
        XCTAssertFalse(store.allowsAll(a))
        store.allowAll(a)
        XCTAssertTrue(store.allowsAll(a), "granting allow-all for A is remembered")
        XCTAssertFalse(store.allowsAll(b), "allow-all must NOT leak into another tab")
    }

    func testSwitchingTabsAndBackPreservesAllowAll() {
        // The live bug: allow-all in A, switch to B, switch back to A → A forgot.
        // A keyed store has nothing to wipe on a switch, so A survives any number
        // of switches; only an explicit re-arm clears a session's entry.
        let a = UUID(); let b = UUID()
        var store = SessionToolAllowList()
        store.allowAll(a)
        // (viewing B then returning to A performs no mutation on the store)
        XCTAssertTrue(store.allowsAll(a), "A still trusted after switching away and back")
        XCTAssertFalse(store.allowsAll(b), "B was never granted")
    }

    func testRearmReprompsOnlyThatSession() {
        let a = UUID(); let b = UUID()
        var store = SessionToolAllowList()
        store.allowAll(a); store.allowAll(b)
        store.rearm(a)   // e.g. user toggled Agent off in tab A
        XCTAssertFalse(store.allowsAll(a), "re-arming A makes A prompt again")
        XCTAssertTrue(store.allowsAll(b), "B is untouched by A's re-arm")
    }

    // MARK: - Pending approvals belong to the chat that asked

    @MainActor
    func testApprovalsQueueAndGrantPerChat() async {
        let approvals = ToolApprovals()
        let a = UUID(); let b = UUID()
        let call = APIClient.ToolCall(id: "1", name: "shell", arguments: [:], rawArguments: "{}")
        func ask(_ session: UUID, waiting: Int) async -> Task<Bool, Never> {
            let task = Task { await approvals.request(call, for: session) }
            for _ in 0..<1_000 where approvals.pending.count < waiting { await Task.yield() }
            XCTAssertEqual(approvals.pending.count, waiting)
            return task
        }

        let first = await ask(a, waiting: 1)
        let second = await ask(b, waiting: 2)
        XCTAssertEqual(approvals.pending.map(\.sessionId), [a, b], "a later chat queues behind the first")

        approvals.resolve(approvals.pending[0].id, .allow, allowAll: true)
        let allowed = await first.value
        XCTAssertTrue(allowed)
        XCTAssertEqual(approvals.pending.map(\.sessionId), [b], "answering A leaves B's question up")
        let again = Task { await approvals.request(call, for: a) }
        for _ in 0..<100 { await Task.yield() }
        approvals.withdraw(a)   // refuses it, had it queued instead of passing
        let granted = await again.value
        XCTAssertTrue(granted, "A was granted all tools")

        approvals.withdraw(b)   // B's turn was stopped
        let withdrawn = await second.value
        XCTAssertFalse(withdrawn)
        XCTAssertTrue(approvals.pending.isEmpty)

        let third = await ask(b, waiting: 1)   // B was never granted
        approvals.withdraw(b)
        _ = await third.value
        approvals.rearm(a)
        let fourth = await ask(a, waiting: 1)
        approvals.withdraw(a)
        _ = await fourth.value
    }

    // MARK: - Stop / generating indicator scoped per chat

    func testComposerIdleWhenNothingGenerating() {
        let s = UUID()
        XCTAssertEqual(ChatTurnEngine.composerState(activeTurnSessionIds: [], for: s), .idle)
    }

    func testComposerGeneratingHereOnlyForSessionsOwningATurn() {
        let a = UUID(); let b = UUID()
        XCTAssertEqual(ChatTurnEngine.composerState(activeTurnSessionIds: [a], for: a), .generatingHere,
                       "the chat that owns an in-flight turn shows Stop")
        XCTAssertEqual(ChatTurnEngine.composerState(activeTurnSessionIds: [a], for: b), .idle,
                       "another chat's turn no longer blocks this chat's Send (multi-turn engine)")
    }

    // MARK: - Think / MCP toggles persist per session (ChatSession migration)

    func testThinkAndMCPToggleSurviveCodableRoundTrip() throws {
        var s = ChatSession(title: "t")
        s.enableThinking = true
        s.useMCP = true
        s.mode = .agent
        let data = try JSONEncoder().encode(s)
        let back = try JSONDecoder().decode(ChatSession.self, from: data)
        XCTAssertTrue(back.enableThinking, "Think toggle is remembered per chat across save/load")
        XCTAssertTrue(back.useMCP, "MCP toggle is remembered per chat across save/load")
        XCTAssertEqual(back.mode, .agent)
    }

    /// The attached document folder (mini RAG) persists per session so it can be
    /// re-indexed after a relaunch — under the App Sandbox the matching
    /// security-scoped bookmark is what makes the path reachable again.
    func testAttachedFolderPathSurvivesCodableRoundTrip() throws {
        var s = ChatSession(title: "t")
        s.attachedFolderPath = "/Users/someone/Documents/papers"
        let back = try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(s))
        XCTAssertEqual(back.attachedFolderPath, "/Users/someone/Documents/papers")
    }

    func testLegacySessionWithoutAttachedFolderDecodesToNil() throws {
        let legacy = """
        {"id":"\(UUID().uuidString)","title":"old","messages":[],
         "createdAt":0,"updatedAt":0,"mode":"chat","isExternalBridge":false}
        """.data(using: .utf8)!
        let back = try JSONDecoder().decode(ChatSession.self, from: legacy)
        XCTAssertNil(back.attachedFolderPath, "missing key → no folder, not a decode failure")
    }

    func testLegacySessionWithoutTogglesDecodesToOff() throws {
        // A chat saved before these fields existed must still decode (no throw),
        // defaulting both toggles off — same back-compat pattern as workingDirectory.
        let legacy = """
        {"id":"\(UUID().uuidString)","title":"old","messages":[],
         "createdAt":0,"updatedAt":0,"mode":"chat","isExternalBridge":false}
        """.data(using: .utf8)!
        let dec = JSONDecoder()
        let back = try dec.decode(ChatSession.self, from: legacy)
        XCTAssertFalse(back.enableThinking, "missing Think key → off, not a decode failure")
        XCTAssertFalse(back.useMCP, "missing MCP key → off, not a decode failure")
    }

    /// The brain disc's right-click effort pick belongs to the chat, like the
    /// toggle itself. Absent (every session saved before it existed) and unknown
    /// (a future build's level) both read as the default, never a decode failure.
    func testReasoningEffortSurvivesRoundTripAndDefaultsLow() throws {
        var s = ChatSession(title: "t")
        s.reasoningEffort = .high
        let back = try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(s))
        XCTAssertEqual(back.reasoningEffort, .high, "effort pick is remembered per chat")

        let legacy = """
        {"id":"\(UUID().uuidString)","title":"old","messages":[],
         "createdAt":0,"updatedAt":0,"mode":"chat","isExternalBridge":false}
        """.data(using: .utf8)!
        XCTAssertEqual(try JSONDecoder().decode(ChatSession.self, from: legacy).reasoningEffort, .low)

        let unknown = """
        {"id":"\(UUID().uuidString)","title":"old","messages":[],
         "createdAt":0,"updatedAt":0,"mode":"chat","isExternalBridge":false,
         "reasoningEffort":"xhigh"}
        """.data(using: .utf8)!
        XCTAssertEqual(try JSONDecoder().decode(ChatSession.self, from: unknown).reasoningEffort, .low)
    }

    // MARK: - Which agent a tab is talking to

    func testAgentIdSurvivesACodableRoundTrip() throws {
        // Same per-tab story as Think/MCP: the picked agent belongs to the chat,
        // not to the reused detail view or an app-wide flag.
        var s = ChatSession(title: "t")
        let agentId = UUID()
        s.agentId = agentId
        let back = try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(s))
        XCTAssertEqual(back.agentId, agentId, "the tab remembers who it's talking to across a relaunch")
    }

    func testLegacySessionWithoutAnAgentDecodesToNoAgent() throws {
        let legacy = """
        {"id":"\(UUID().uuidString)","title":"old","messages":[],
         "createdAt":0,"updatedAt":0,"mode":"chat","isExternalBridge":false}
        """.data(using: .utf8)!
        let back = try JSONDecoder().decode(ChatSession.self, from: legacy)
        XCTAssertNil(back.agentId, "absent key → no agent → today's behavior, unchanged on upgrade")
    }

    func testNewSessionsStartWithNoAgent() {
        XCTAssertNil(ChatSession().agentId, "the default is still \"None (app defaults)\"")
    }

    // (The composer's create mode — a third instance of this class, with its
    // progress/held-prompt state view-local — was removed outright: media
    // chips navigate to the Create pane, and in-chat generation is the agent
    // tools' job.)
}
