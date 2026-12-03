import Foundation

/// The Think / Tools / MCP switches a NEW chat starts with: the ones the last
/// message was sent with. Recorded at send time, not on every toggle, so
/// browsing other tabs (which re-syncs the toolbar) never changes it.
/// Agent chats and bridge mirrors are not recorded: an agent decides its own
/// switches and would otherwise leak them into plain chats.
struct NewChatToggles: Codable, Equatable {
    var tools: Bool
    var thinking: Bool
    var reasoningEffort: ReasoningEffort
    var mcp: Bool

    static let key = "newChatToggles"

    static func last(defaults: UserDefaults = .standard) -> NewChatToggles? {
        guard let data = defaults.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(NewChatToggles.self, from: data)
    }

    func record(defaults: UserDefaults = .standard) {
        guard let data = try? JSONEncoder().encode(self) else { return }
        defaults.set(data, forKey: Self.key)
    }

    /// Seed a fresh session. With nothing recorded yet the old behaviour
    /// stays: Think and Tools off, MCP from the app's global default.
    /// With "Only use tools when I ask" on, Tools and MCP are never inherited:
    /// they reach the model only where the user turns them on in that chat.
    static func seed(_ session: inout ChatSession, last: NewChatToggles?, globalMCP: Bool,
                     toolsOnlyWhenAsked: Bool = false) {
        guard session.agentId == nil else { return }
        session.useMCP = globalMCP
        guard let last else { return }
        session.enableThinking = last.thinking
        session.reasoningEffort = last.reasoningEffort
        guard !toolsOnlyWhenAsked else { return }
        session.mode = last.tools ? .agent : .chat
        session.useMCP = last.mcp
    }
}
