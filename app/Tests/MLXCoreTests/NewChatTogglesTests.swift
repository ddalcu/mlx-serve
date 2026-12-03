import XCTest
@testable import MLXCore

/// New chats start with the Think/Tools/MCP switches the last message was sent with.
final class NewChatTogglesTests: XCTestCase {

    private func suite(_ name: String = #function) -> UserDefaults {
        let d = UserDefaults(suiteName: "NewChatTogglesTests.\(name)")!
        d.removePersistentDomain(forName: "NewChatTogglesTests.\(name)")
        return d
    }

    func testRecordedSwitchesRoundTrip() {
        let d = suite()
        XCTAssertNil(NewChatToggles.last(defaults: d))
        let t = NewChatToggles(tools: true, thinking: true, reasoningEffort: .high, mcp: true)
        t.record(defaults: d)
        XCTAssertEqual(NewChatToggles.last(defaults: d), t)
    }

    func testANewChatStartsWithTheLastSentSwitches() {
        var s = ChatSession()
        NewChatToggles.seed(&s, last: NewChatToggles(tools: true, thinking: true, reasoningEffort: .medium, mcp: true),
                            globalMCP: false, toolsOnlyWhenAsked: false)
        XCTAssertEqual(s.mode, .agent)
        XCTAssertTrue(s.enableThinking)
        XCTAssertEqual(s.reasoningEffort, .medium)
        XCTAssertTrue(s.useMCP)
    }

    func testSwitchesTurnedOffLastTimeStayOff() {
        var s = ChatSession()
        NewChatToggles.seed(&s, last: NewChatToggles(tools: false, thinking: false, reasoningEffort: .low, mcp: false),
                            globalMCP: true, toolsOnlyWhenAsked: false)
        XCTAssertEqual(s.mode, .chat)
        XCTAssertFalse(s.enableThinking)
        XCTAssertFalse(s.useMCP)
    }

    func testWithNothingRecordedTheOldDefaultsApply() {
        var s = ChatSession()
        NewChatToggles.seed(&s, last: nil, globalMCP: true, toolsOnlyWhenAsked: false)
        XCTAssertEqual(s.mode, .chat)
        XCTAssertFalse(s.enableThinking)
        XCTAssertTrue(s.useMCP)
    }

    func testAnAgentChatIsLeftToTheAgent() {
        var s = ChatSession()
        s.agentId = UUID()
        NewChatToggles.seed(&s, last: NewChatToggles(tools: true, thinking: true, reasoningEffort: .high, mcp: true),
                            globalMCP: true, toolsOnlyWhenAsked: false)
        XCTAssertEqual(s.mode, .chat)
        XCTAssertFalse(s.enableThinking)
        XCTAssertFalse(s.useMCP)
    }

    func testToolsOnlyWhenAskedKeepsToolsAndMCPOffInANewChat() {
        var s = ChatSession()
        NewChatToggles.seed(&s, last: NewChatToggles(tools: true, thinking: true, reasoningEffort: .high, mcp: true),
                            globalMCP: false, toolsOnlyWhenAsked: true)
        XCTAssertEqual(s.mode, .chat)
        XCTAssertFalse(s.useMCP)
        XCTAssertTrue(s.enableThinking)
        XCTAssertEqual(s.reasoningEffort, .high)
    }
}
