import XCTest
@testable import MLXCore

@MainActor
final class NetworkMediaRequestTests: XCTestCase {
    func testRemoteModelsDoNotUseClientRamForTheGenerationWarning() {
        XCTAssertFalse(RAMChecker.exceedsLocalMemory(requiredGB: 64, totalGB: 16, isRemote: true))
        XCTAssertTrue(RAMChecker.exceedsLocalMemory(requiredGB: 64, totalGB: 16, isRemote: false))
        XCTAssertFalse(RAMChecker.exceedsLocalMemory(requiredGB: 16, totalGB: 16, isRemote: false))
    }

    func testNetworkPreparationNeedsNoLocalWeightsAndDoesNotUnloadThePeer() async throws {
        let server = ServerManager()
        server.status = .running
        for id in ["flux@chud", "ltx@chud"] {
            let target = try await server.prepareGenModel(lanModelId: id, repo: "not-downloaded-on-client")
            XCTAssertEqual(target.port, server.port)
            XCTAssertEqual(target.modelId, id)
            XCTAssertNil(target.unloadId)
        }
    }

    func testTextToImageAndImageToVideoCarryPeerIdsAndUploadedImageBytes() throws {
        let image = ImageGenRequest(model: .flux2Klein9BBase_Q4, prompt: "A lighthouse.",
                                    width: 1024, height: 1024, steps: 4)
        let imageBody = ImageGenService.requestJson(for: image, modelName: "flux@chud", seed: 7)
        XCTAssertEqual(imageBody["model"] as? String, "flux@chud")
        XCTAssertEqual(imageBody["prompt"] as? String, image.prompt)
        XCTAssertNil(imageBody["image"])

        let video = VideoGenRequest(model: .ltx25Q8, prompt: "Waves break against the rocks.",
                                    width: 704, height: 480, numFrames: 97, fps: 24,
                                    mode: .oneStage, steps: 8, cfgScale: 1.0)
        let frame = Data([137, 80, 78, 71]).base64EncodedString()
        let videoBody = VideoGenService.requestBody(model: "ltx@chud", prompt: video.prompt,
                                                    request: video, firstFrameB64: frame)
        XCTAssertEqual(videoBody["model"] as? String, "ltx@chud")
        XCTAssertEqual(videoBody["first_frame_image"] as? String, frame)
        XCTAssertNil(videoBody["first_frame_image_path"])
    }
}
