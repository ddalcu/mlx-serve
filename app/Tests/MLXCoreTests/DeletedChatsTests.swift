import XCTest
@testable import MLXCore

final class DeletedChatsTests: XCTestCase {

    private func chat(_ title: String, image: String? = nil, streaming: Bool = false) -> ChatSession {
        var session = ChatSession(title: title)
        var message = ChatMessage(role: .assistant, content: title)
        message.isStreaming = streaming
        if let image { message.images = [ChatImage(data: Data(), path: image)] }
        session.messages = [message]
        return session
    }

    func testUndoPutsChatsBackWhereTheyWere() {
        var all = [chat("a"), chat("b", streaming: true), chat("c"), chat("d")]
        all[1].groupId = UUID()
        let deleted = DeletedChats([all[1].id, all[3].id], from: all, activeId: all[1].id)
        let back = deleted.restored(into: [all[0], all[2]], groups: SidebarGroups())
        XCTAssertEqual(back.map(\.title), ["a", "b", "c", "d"])
        XCTAssertEqual(back[1].messages.map(\.content), ["b"])
        XCTAssertFalse(back[1].messages[0].isStreaming)
        XCTAssertNil(back[1].groupId, "its group no longer exists")
        XCTAssertEqual(deleted.activeId, all[1].id)
    }

    func testFilesAnotherChatStillNamesAreKept() {
        let root = "/tmp/attachments"
        let gone = chat("gone", image: root + "/only.png")
        var shared = gone
        shared.messages.append(contentsOf: chat("x", image: root + "/shared.png").messages)
        let fork = chat("fork", image: root + "/shared.png")
        let deleted = DeletedChats([shared.id], from: [shared, fork], activeId: nil)
        XCTAssertEqual(deleted.removableAttachments(surviving: [fork], root: root), [root + "/only.png"])
    }

    func testAnUndoneDeleteIsBackInTheHistoryOnDisk() throws {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("undo-\(UUID().uuidString).db").path
        defer { ["", "-wal", "-shm"].forEach { try? FileManager.default.removeItem(atPath: path + $0) } }
        let store = try ChatStore(path: path, legacyHistoryPath: nil, legacySidebar: nil)
        let chats = [chat("newer"), chat("older")]
        store.save(chats)
        let deleted = DeletedChats([chats[0].id], from: chats, activeId: nil)
        store.save([chats[1]])
        let reopened = try ChatStore(path: path, legacyHistoryPath: nil, legacySidebar: nil)
        XCTAssertEqual(reopened.load().map(\.title), ["older"], "quitting before Undo leaves it deleted")
        store.save(deleted.restored(into: [chats[1]], groups: SidebarGroups()))
        let back = try ChatStore(path: path, legacyHistoryPath: nil, legacySidebar: nil).load()
        XCTAssertEqual(Set(back.map(\.title)), ["newer", "older"])
        XCTAssertEqual(back.first { $0.id == chats[0].id }?.messages.map(\.content), ["newer"])
    }
}
