import XCTest
@testable import MLXCore

@MainActor
final class PromptWriterModelTests: XCTestCase {
    func testDuplicateWriterIdsUseTheSameMetadataAsRequestRouting() throws {
        let server = ServerManager()
        let lan = APIClient.parseModelInfo(["id": "writer@chud", "lan_peer": "chud", "capabilities": ["chat", "vision"]])
        let provider = APIClient.parseModelInfo(["id": "writer@chud", "provider": "chud", "capabilities": ["chat"]])
        server.allModels = [lan, provider]
        XCTAssertEqual(AgentComposer.writerModels(server.allModels).count, 1)
        let remote = try AgentComposer.target(server: server, selectedPath: "", modelId: "writer@chud")
        XCTAssertEqual(remote.info?.provider, "chud")
        XCTAssertTrue(remote.info?.supportsVision == true)
        let local = APIClient.parseModelInfo(["id": "writer@chud", "capabilities": ["chat"], "meta": ["architecture": "local-chat"]])
        server.allModels.append(local)
        XCTAssertEqual(try AgentComposer.target(server: server, selectedPath: "", modelId: "writer@chud").info?.architecture, "local-chat")
    }

    func testSavedShortWriterResolvesOnlyOnSamePeerAndWithoutAmbiguity() throws {
        let server = ServerManager()
        func writer(_ name: String, _ peer: String) -> ModelInfo {
            APIClient.parseModelInfo(["id": name + "@" + peer, "lan_peer": peer, "capabilities": ["chat"]])
        }
        server.allModels = [writer("org/writer", "other")]
        func resolve() throws -> String? {
            try AgentComposer.target(server: server, selectedPath: "", modelId: "writer@chud").modelId
        }
        XCTAssertThrowsError(try resolve())
        server.allModels.append(writer("org/writer", "chud"))
        XCTAssertEqual(try resolve(), "org/writer@chud")
        server.allModels.append(writer("another/writer", "chud"))
        XCTAssertThrowsError(try resolve())
        server.allModels.append(writer("writer", "chud"))
        XCTAssertEqual(try resolve(), "writer@chud")
    }

    func testProviderMediaRowShadowsLANWriterWithSameID() {
        let media = APIClient.parseModelInfo(["id": "same@remote", "provider": "remote", "capabilities": ["image"], "lora_dir": "/models/styles"])
        let chat = APIClient.parseModelInfo(["id": "same@remote", "lan_peer": "remote", "capabilities": ["chat"]])
        XCTAssertEqual(media.loraDirectory, "/models/styles")
        XCTAssertTrue(AgentComposer.writerModels([chat, media]).isEmpty)
    }

    func testExplicitWriterUsesRemoteVisionMetadataWithoutChangingChatSelection() throws {
        let server = ServerManager()
        let saved = server.lanChatModelId
        defer { server.lanChatModelId = saved }
        server.lanChatModelId = "chat@chud"
        server.allModels = [
            APIClient.parseModelInfo(["id": "chat@chud", "lan_peer": "chud", "capabilities": ["chat"]]),
            APIClient.parseModelInfo(["id": "writer@chud", "lan_peer": "chud", "capabilities": ["chat", "vision"], "loaded": false]),
            APIClient.parseModelInfo(["id": "flux@chud", "lan_peer": "chud", "capabilities": ["image"]]),
        ]
        let target = try AgentComposer.target(server: server, selectedPath: "/local/chat", modelId: "writer@chud")
        XCTAssertEqual(target.modelId, "writer@chud")
        XCTAssertTrue(target.info?.supportsVision == true)
        XCTAssertFalse(target.usesChatSelection)
        XCTAssertEqual(server.lanChatModelId, "chat@chud")
        let chat = try AgentComposer.target(server: server, selectedPath: "/local/chat", modelId: nil)
        XCTAssertEqual(chat.modelId, "chat@chud")
        XCTAssertTrue(chat.usesChatSelection)
        XCTAssertFalse(chat.info?.supportsVision ?? true)
        XCTAssertThrowsError(try AgentComposer.target(server: server, selectedPath: "", modelId: "flux@chud"))
        XCTAssertThrowsError(try AgentComposer.target(server: server, selectedPath: "", modelId: "missing@chud"))
    }
}
