import XCTest
@testable import MLXCore

@MainActor
final class ViewImageHistoryTests: XCTestCase {
    func testPreviewTravelsWithItsToolCallOnly() throws {
        let ask = ChatMessage(role: .user, content: "Inspect the file")
        var call = ChatMessage(role: .assistant, content: "")
        call.toolCalls = [MLXCore.SerializedToolCall(id: "c1", name: "viewImage", arguments: "{}")]
        var result = ChatMessage(role: .system, content: "Preview")
        result.toolCallId = "c1"
        result.toolName = "viewImage"
        let image = ChatImage(data: Data([137, 80, 78, 71]))
        var previews = AgentEngine.ImagePreviews()
        func history(_ messages: [ChatMessage]) -> [[String: Any]] {
            AgentEngine.buildAgentHistory(messages: messages, contextLength: 32768, maxTokens: 4096,
                buildMultimodalContent: { text, msg in
                    MultimodalContent.build(text: text, images: msg.images ?? [], serverPreprocess: true)
                }, historyImages: true, previews: previews)
        }
        let messages = [ask, call, result]
        XCTAssertEqual(history(messages).last?["content"] as? String, "Preview")
        previews.insert([image, image], for: result.id)
        let wire = history(messages)
        XCTAssertEqual(wire.count, 3)
        XCTAssertEqual(wire.last?["role"] as? String, "tool")
        XCTAssertEqual(wire.last?["tool_call_id"] as? String, "c1")
        let blocks = try XCTUnwrap(wire.last?["content"] as? [[String: Any]])
        XCTAssertEqual(blocks.compactMap { $0["type"] as? String }, ["image_url", "image_url", "text"])
        XCTAssertEqual(history([ask, result]).count, 1)
        previews.insert([image], for: UUID())
        previews.insert([image], for: UUID())
        XCTAssertEqual(history(messages).last?["content"] as? String, "Preview")
    }
}
