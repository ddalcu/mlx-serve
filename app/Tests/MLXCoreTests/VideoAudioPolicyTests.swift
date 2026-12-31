import AVFoundation
import XCTest
@testable import MLXCore

@MainActor
final class VideoAudioPolicyTests: XCTestCase {
    func testSilenceInstructionsKeepTheFrameAndDesiredVisualPrompt() throws {
        let frame = Data([137, 80, 78, 71])
        let rewrite = PromptRewriter.video(text: "Two people dance.", format: .h3Base,
                                           seconds: 3, firstFrame: frame, disableAudio: true)
        XCTAssertEqual(rewrite.images, [frame])
        XCTAssertTrue(rewrite.user(seeingImage: true).contains("Two people dance."))
        XCTAssertTrue(rewrite.user(seeingImage: true).contains("first frame"))
        XCTAssertTrue(rewrite.system.contains("silent"))
        XCTAssertTrue(rewrite.system.contains("N/A"))
        XCTAssertFalse(rewrite.system.contains("rapped line word for word"))
        var request = VideoGenRequest(model: .minimaxH3Q4, prompt: "Two people dance.",
                                      width: 640, height: 640, numFrames: 73, fps: 24,
                                      mode: .oneStage, steps: 4, cfgScale: 1)
        request.disableAudio = true
        let body = VideoGenService.requestBody(model: "movie@remote", prompt: request.prompt,
                                               request: request, firstFrameB64: "FRAME", audioB64: "AUDIO")
        XCTAssertTrue((body["prompt"] as? String)?.contains("silent") == true)
        XCTAssertNil(body["audio"])
        let legacy = try JSONDecoder().decode(VideoGenSettings.self, from: Data("{}".utf8))
        XCTAssertFalse(legacy.disableAudio)
        var settings = legacy
        settings.disableAudio = true
        XCTAssertTrue(try JSONDecoder().decode(VideoGenSettings.self, from: JSONEncoder().encode(settings)).disableAudio)
    }

    func testDisabledAudioNeverCreatesAnAudioTrack() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let rgb = Data(repeating: 100, count: 32 * 32 * 3 * 24)
        let pcm = Data(repeating: 0, count: 16_000 * 2)
        for disabled in [false, true] {
            let path = root.appendingPathComponent(disabled ? "silent.mp4" : "audio.mp4")
            try VideoGenService.writeMP4(rgb: rgb, frames: 24, width: 32, height: 32, fps: 24,
                                         to: path, audioPCM: pcm, audioSampleRate: 16_000,
                                         audioChannels: 1, disableAudio: disabled)
            let tracks = try await AVURLAsset(url: path).loadTracks(withMediaType: .audio)
            XCTAssertEqual(tracks.count, disabled ? 0 : 1)
        }
    }
}
