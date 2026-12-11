import Foundation

/// The empty, streaming reply shown from the moment a tool turn starts, while
/// MCP servers connect and the request is built. Keyed by the TURN: a turn that
/// a newer one supersedes in the same chat removes only its own placeholder.
struct PendingReplyPlaceholders {
    private var byTurn: [UUID: (session: UUID, message: UUID)] = [:]

    /// The placeholder to append, or nil when this turn already shows one.
    mutating func show(turn: UUID, in session: UUID) -> ChatMessage? {
        guard byTurn[turn] == nil else { return nil }
        var placeholder = ChatMessage(role: .assistant, content: "")
        placeholder.isStreaming = true
        byTurn[turn] = (session, placeholder.id)
        return placeholder
    }

    /// The placeholder to remove, once; nil when this turn shows none.
    mutating func drop(turn: UUID) -> (session: UUID, message: UUID)? {
        byTurn.removeValue(forKey: turn)
    }
}
