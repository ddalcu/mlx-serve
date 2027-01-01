import XCTest
@testable import MLXCore

@MainActor
final class AppBridgeAPITests: XCTestCase {
    func testUnauthenticatedRequestDoesNotReadSessions() throws {
        var didRead = false
        let result = AppBridgeAPI.handle(method: "GET", path: "/app/v1/chats",
                                          authorization: .denied) {
            didRead = true
            return []
        }
        XCTAssertEqual(result.status, 401)
        XCTAssertFalse(didRead)
    }

    func testListFiltersTransientChatsAndDoesNotExposePathsOrMessages() throws {
        var chat = ChatSession(title: "Visible")
        chat.workingDirectory = "/private/work"
        chat.messages = [ChatMessage(role: .user, content: "private message")]
        var task = ChatSession(title: "Task")
        task.taskRunId = UUID()
        var external = ChatSession(title: "External")
        external.isExternalBridge = true
        let result = AppBridgeAPI.handle(method: "GET", path: "/app/v1/chats",
                                          authorization: .readChats) { [chat, task, external] }
        XCTAssertEqual(result.status, 200)
        let object = try json(result)
        let rows = try XCTUnwrap(object["chats"] as? [[String: Any]])
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?["id"] as? String, chat.id.uuidString)
        XCTAssertEqual(rows.first?["title"] as? String, "Visible")
        XCTAssertNil(rows.first?["messages"])
        XCTAssertNil(rows.first?["workingDirectory"])
        let body = String(decoding: result.body, as: UTF8.self)
        XCTAssertFalse(body.contains("private message"))
        XCTAssertFalse(body.contains("/private/work"))
    }

    func testDetailReturnsOnlyExplicitTranscriptFieldsAndRejectsHiddenSessions() throws {
        var chat = ChatSession()
        var toolSummary = ChatMessage(role: .assistant, content: "internal tool result")
        toolSummary.isAgentSummary = true
        chat.messages = [ChatMessage(role: .system, content: "internal prompt"),
                         toolSummary,
                         ChatMessage(role: .user, content: "Hello"),
                         ChatMessage(role: .assistant, content: "Hi", reasoningContent: "private reasoning")]
        let path = "/app/v1/chats/" + chat.id.uuidString
        let result = AppBridgeAPI.handle(method: "GET", path: path,
                                         authorization: .readChats) { [chat] }
        XCTAssertEqual(result.status, 200)
        let object = try json(result)
        let messages = try XCTUnwrap(object["messages"] as? [[String: Any]])
        XCTAssertEqual(messages.compactMap { $0["content"] as? String }, ["Hello", "Hi"])
        XCTAssertNil(messages.last?["reasoningContent"])
        XCTAssertNil(messages.last?["toolResults"])
        chat.isExternalBridge = true
        XCTAssertEqual(AppBridgeAPI.handle(method: "GET", path: path,
                                            authorization: .readChats) { [chat] }.status, 404)
    }

    func testReadAPIRejectsWritesAndUnknownPathsWithoutReadingSessions() {
        for (method, path, status) in [
            ("POST", "/app/v1/chats", 405),
            ("GET", "/app/v1/unknown", 404),
            ("GET", "/app/v1/chats/not-a-uuid", 404)
        ] {
            let response = AppBridgeAPI.handle(method: method, path: path,
                                                authorization: .readChats) {
                XCTFail("Unexpected access to the chat store")
                return []
            }
            XCTAssertEqual(response.status, status)
        }
    }

    func testCapabilitiesDoNotClaimUnimplementedOperations() throws {
        let response = AppBridgeAPI.handle(method: "GET", path: "/app/v1/capabilities",
                                            authorization: .readChats) { [] }
        let object = try json(response)
        XCTAssertEqual(object["version"] as? Int, 1)
        XCTAssertEqual(object["capabilities"] as? [String], ["chats.list", "chats.read"])
    }

    private func json(_ response: AppBridgeAPI.Response) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }
}
