import XCTest
@testable import MLXCore

final class VideoSpeechVoiceTests: XCTestCase {

    @MainActor
    func testCreateSpeechUsesABuiltInVoiceWhenItIsTheOnlyOneOnDisk() {
        for only in [AudioModelPreset.kokoro82M, .phonon31M] {
            XCTAssertEqual(VideoGenView.speechPreset(models: []) { $0 == only }, only)
        }
        XCTAssertEqual(VideoGenView.speechPreset(models: []) { _ in true }, .qwen3TTS06B8bit)
        XCTAssertEqual(VideoGenView.speechVoice(for: .kokoro82M, kokoro: "bm_george", phonon: "", phononGroups: []),
                       "bm_george")
        XCTAssertNil(VideoGenView.speechVoice(for: .qwen3TTS06B8bit, kokoro: "bm_george", phonon: "x", phononGroups: []))
    }

    @MainActor
    func testASavedPhononVoiceThePackDoesNotOfferFallsBackToTheDefault() {
        let groups = [PhononVoiceCatalog.Group(id: "built-in", voices: [.init(id: "ada", name: "Ada")])]
        func voice(_ saved: String) -> String? {
            VideoGenView.speechVoice(for: .phonon31M, kokoro: "af_heart", phonon: saved, phononGroups: groups)
        }
        XCTAssertEqual(voice("ada"), "ada")
        XCTAssertNil(voice("gone"))
    }
}
