import XCTest
@testable import MLXCore

@MainActor
final class ModelReadyNoticeTests: XCTestCase {
    private final class StubAPI: APIClient {
        override func loadModel(port: UInt16, id: String, setDefault: Bool = false) async throws -> ModelInfo {
            APIClient.parseModelInfo(["id": (id as NSString).lastPathComponent, "loaded": true])
        }
        override func fetchModelList(port: UInt16) async throws
            -> (models: [ModelInfo], lanNeedsKey: [String], lanPeers: [String: LanPeer]) { ([], [], [:]) }
    }

    private final class RecordingServer: ServerManager {
        var said: [String] = []
        override func announceReady(_ name: String, since started: Date) { said.append(name) }
    }

    func testTheLoadBehindACreationSaysNothingItself() async throws {
        let server = RecordingServer(resolveModelDir: { _ in "/models/acme/video" }, api: StubAPI())
        server.status = .running
        _ = try await server.prepareGenModel(lanModelId: nil, repo: "acme/video", announce: false)
        XCTAssertEqual(server.said, [], "the finished creation is the notice")

        _ = try await server.prepareGenModel(lanModelId: nil, repo: "acme/video")
        XCTAssertEqual(server.said.count, 1, "a chat tool has no notice of its own")
    }
}
