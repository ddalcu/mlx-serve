import Foundation

/// Read-only application API. The transport must authenticate a caller before
/// granting readChats; inference API authentication alone is not that grant.
@MainActor
enum AppBridgeAPI {
    enum Authorization {
        case denied
        case readChats
    }

    struct Response {
        let status: Int
        let body: Data
    }

    private struct Failure: Encodable {
        let error: String
    }

    private struct Capabilities: Encodable {
        let version = 1
        let capabilities = ["chats.list", "chats.read"]
    }

    private struct ChatSummary: Encodable {
        let id: UUID
        let title: String
        let createdAt: Date
        let updatedAt: Date
        let agentId: UUID?
        let groupId: UUID?

        init(_ chat: ChatSession) {
            id = chat.id
            title = chat.title
            createdAt = chat.createdAt
            updatedAt = chat.updatedAt
            agentId = chat.agentId
            groupId = chat.groupId
        }
    }

    private struct ChatList: Encodable {
        let chats: [ChatSummary]
    }

    private struct Message: Encodable {
        let id: UUID
        let role: String
        let content: String
        let timestamp: Date
        let streaming: Bool

        init(_ message: ChatMessage) {
            id = message.id
            role = message.role.rawValue
            content = message.content
            timestamp = message.timestamp
            streaming = message.isStreaming
        }
    }

    private struct Transcript: Encodable {
        let chat: ChatSummary
        let messages: [Message]
    }

    static func handle(method: String, path: String, authorization: Authorization,
                       sessions: () -> [ChatSession]) -> Response {
        guard case .readChats = authorization else {
            return reply(401, Failure(error: "unauthorized"))
        }
        guard method == "GET" else {
            return reply(405, Failure(error: "method_not_allowed"))
        }
        switch path {
        case "/app/v1/capabilities":
            return reply(200, Capabilities())
        case "/app/v1/chats":
            let chats = persistent(sessions()).map(ChatSummary.init)
            return reply(200, ChatList(chats: chats))
        default:
            let prefix = "/app/v1/chats/"
            guard path.hasPrefix(prefix),
                  let id = UUID(uuidString: String(path.dropFirst(prefix.count))),
                  let chat = persistent(sessions()).first(where: { $0.id == id }) else {
                return reply(404, Failure(error: "not_found"))
            }
            let messages = chat.messages
                .filter { ($0.role == .user || $0.role == .assistant) && !$0.isAgentSummary && $0.toolCallId == nil }
                .map(Message.init)
            return reply(200, Transcript(chat: ChatSummary(chat), messages: messages))
        }
    }

    private static func persistent(_ sessions: [ChatSession]) -> [ChatSession] {
        sessions.filter { $0.taskRunId == nil && !$0.isExternalBridge }
    }

    private static func reply(_ status: Int, _ value: some Encodable) -> Response {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(value) else {
            return Response(status: 500, body: Data(#"{"error":"encoding_failed"}"#.utf8))
        }
        return Response(status: status, body: data)
    }
}

extension AppState {
    /// Keep the live app as the owner of sessions rather than opening a second
    /// SQLite writer. A later authenticated transport can invoke this entry point.
    func appBridgeResponse(method: String, path: String,
                           authorization: AppBridgeAPI.Authorization) -> AppBridgeAPI.Response {
        AppBridgeAPI.handle(method: method, path: path, authorization: authorization) {
            self.chatSessions
        }
    }
}
