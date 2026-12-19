import XCTest
@testable import MLXCore

/// Model capability for workspace previews must follow the actual request
/// destination (the model id and server it reaches), not the turn's start.
@MainActor
final class AgentImageCapabilityTests: XCTestCase {

    private func info(_ id: String, _ capabilities: [String], loaded: Bool = true) -> ModelInfo {
        APIClient.parseModelInfo([
            "id": id,
            "capabilities": capabilities,
            "loaded": loaded,
        ])
    }

    func testPreviewRouteFollowsActualModelAndDropsOnSwitch() {
        let server = ServerManager()
        defer { server.lanChatModelId = nil }

        let vision = info("mlx-community/vision", ["chat", "vision"])
        let textOnly = info("mlx-community/text", ["chat"])
        server.allModels = [vision]
        server.modelInfo = vision
        XCTAssertTrue(AgentComposer.canInspectImages(
            server: server, localModels: [], selectedModelPath: vision.name,
            modelId: vision.name))

        XCTAssertFalse(AgentComposer.canInspectImages(
            server: server, localModels: [], selectedModelPath: vision.name,
            modelId: textOnly.name),
            "the request's own model decides vision, even with a vision model resident")

        server.lanChatModelId = "qwen3@studio"
        let lanRequest = server.chatRequestModelId(selectedPath: vision.name)
        XCTAssertFalse(AgentComposer.canInspectImages(
            server: server, localModels: [], selectedModelPath: vision.name,
            modelId: lanRequest),
            "a LAN/provider switch revokes previews")

        server.lanChatModelId = nil
        XCTAssertFalse(AgentComposer.canInspectImages(
            server: server, localModels: [], selectedModelPath: vision.name,
            modelId: "qwen3@studio"),
            "a pinned LAN id is remote even when the picker is local")

        server.allModels = [textOnly]
        server.modelInfo = textOnly
        XCTAssertFalse(AgentComposer.canInspectImages(
            server: server, localModels: [], selectedModelPath: textOnly.name,
            modelId: nil))
    }
}
