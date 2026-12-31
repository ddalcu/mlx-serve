import Foundation

/// Chats just deleted, held while the delete can be undone. The history drops them at once;
/// what they own outside it is removed only when the offer ends.
struct DeletedChats {
    private let entries: [(index: Int, session: ChatSession)]
    /// The open chat, when it was one of them.
    let activeId: UUID?

    init(_ ids: Set<UUID>, from sessions: [ChatSession], activeId: UUID?) {
        entries = sessions.enumerated().filter { ids.contains($0.element.id) }.map { ($0.offset, $0.element) }
        self.activeId = activeId.flatMap { ids.contains($0) ? $0 : nil }
    }

    var sessions: [ChatSession] { entries.map(\.session) }
    var ids: Set<UUID> { Set(sessions.map(\.id)) }

    func restored(into current: [ChatSession], groups: SidebarGroups) -> [ChatSession] {
        var out = current
        for (index, stored) in entries {
            var session = stored
            // The delete stopped its turn.
            session.messages = session.messages.map { var m = $0; m.isStreaming = false; return m }
            // A group deleted meanwhile would leave the row nowhere to show.
            if let group = session.groupId, !groups.groups.contains(where: { $0.id == group }) {
                session.groupId = nil
                session.sidebarPosition = nil
            }
            out.insert(session, at: min(index, out.count))
        }
        return out
    }

    /// Files nothing else names, judged against the chats that exist when the offer ends.
    func removableAttachments(surviving: [ChatSession], root: String = AttachmentStore.root) -> [String] {
        AttachmentStore.removablePaths(deleting: ids, in: sessions + surviving, root: root)
    }
}
