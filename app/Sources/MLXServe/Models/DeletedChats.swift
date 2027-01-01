import Foundation

/// Chats just deleted, held while the delete can be undone. The history drops them at once;
/// what they own outside it is removed only when the offer ends.
struct DeletedChats {
    /// Each with the ids that came after it: positions would drift as chats come and go.
    private var entries: [(session: ChatSession, followers: [UUID])]
    /// The open chat, when it was one of them.
    private(set) var activeId: UUID?
    /// The chat opened in its place. Deleting that one too does not change where Undo returns.
    var standInId: UUID?
    /// Empty chats the window opened because no chat was open.
    private(set) var fillers: Set<UUID> = []

    init(_ ids: Set<UUID>, from sessions: [ChatSession], activeId: UUID?) {
        entries = sessions.indices.filter { ids.contains(sessions[$0].id) }
            .map { (sessions[$0], sessions[($0 + 1)...].map(\.id)) }
        self.activeId = activeId.flatMap { ids.contains($0) ? $0 : nil }
    }

    mutating func add(_ later: DeletedChats) {
        entries += later.entries
        if let id = later.activeId, !fillers.contains(id), activeId == nil || id != standInId { activeId = id }
    }

    mutating func openedFiller(_ id: UUID) {
        fillers.insert(id)
        standInId = id
    }

    var sessions: [ChatSession] { entries.map(\.session) }
    var ids: Set<UUID> { Set(sessions.map(\.id)) }

    func restored(into current: [ChatSession], without dropped: Set<UUID> = [],
                  groups: SidebarGroups) -> [ChatSession] {
        var out = current
        // Last deleted first, so the chats each one stood before are back already.
        for (stored, followers) in entries.reversed() where !dropped.contains(stored.id) {
            var session = stored
            // The delete stopped its turn.
            session.messages = session.messages.map { var m = $0; m.isStreaming = false; return m }
            // A group deleted meanwhile would leave the row nowhere to show.
            if let group = session.groupId, !groups.groups.contains(where: { $0.id == group }) {
                session.groupId = nil
                session.sidebarPosition = nil
            }
            let next = followers.lazy.compactMap { id in out.firstIndex { $0.id == id } }.first
            out.insert(session, at: next ?? out.count)
        }
        return out
    }

    /// Files nothing else names, judged against the chats that exist when the offer ends.
    func removableAttachments(surviving: [ChatSession], root: String = AttachmentStore.root) -> [String] {
        AttachmentStore.removablePaths(deleting: ids, in: sessions + surviving, root: root)
    }
}
