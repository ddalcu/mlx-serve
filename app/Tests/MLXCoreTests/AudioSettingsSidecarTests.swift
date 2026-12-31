import XCTest
@testable import MLXCore

/// The `<clip>.txt` settings sidecar written beside each generated voice clip.
final class AudioSettingsSidecarTests: XCTestCase {
    func testVoiceSidecarDocumentsTextAndVoiceParams() {
        let req = AudioGenRequest(
            model: .qwen3TTS06B8bit,
            text: "  Hello there.  ",
            refAudioPath: "/clips/my-voice.wav",
            speed: 1.1
        )
        let txt = AudioGenService.settingsText(req, modelName: "qwen3-tts")
        XCTAssertTrue(txt.contains("model: qwen3-tts"))
        XCTAssertTrue(txt.contains("speed: 1.10"))
        XCTAssertTrue(txt.contains("reference_voice: my-voice.wav"), "basename only, not full path")
        XCTAssertTrue(txt.contains("# Text\nHello there."), "text trimmed")
        XCTAssertEqual(AudioGenService.sidecarPath(forWav: "/a/clip.wav"), "/a/clip.txt")
    }

    func testBuiltInVoiceIsSentAndRecordedWithoutAReferenceClip() {
        let req = AudioGenRequest(model: .kokoro82M, text: "hello", voice: "af_bella")
        let body = AudioGenService.requestBody(modelName: req.model.repo, text: req.text, speed: req.speed,
                                               refAudioB64: "stale", voice: req.voice)
        XCTAssertEqual(body["voice"] as? String, "af_bella")
        XCTAssertNil(body["ref_audio"])
        XCTAssertTrue(AudioGenService.settingsText(req, modelName: req.model.name).contains("voice: af_bella"))
    }

    func testVoiceSidecarOmitsAbsentReference() {
        let req = AudioGenRequest(model: .qwen3TTS06B8bit, text: "hi")
        let txt = AudioGenService.settingsText(req, modelName: "m")
        XCTAssertFalse(txt.contains("reference_voice:"))
    }

    /// Both send paths build the body here: the request's speed (the agent
    /// tool's argument) reaches the server, the reference clip only when set.
    func testSpeechRequestBodyCarriesSpeedAndOptionalReference() {
        let withRef = AudioGenService.requestBody(
            modelName: "qwen3-tts", text: "hello", speed: 1.25, refAudioB64: "QUJD")
        XCTAssertEqual(withRef["model"] as? String, "qwen3-tts")
        XCTAssertEqual(withRef["input"] as? String, "hello")
        XCTAssertEqual(withRef["speed"] as? Double, 1.25)
        XCTAssertEqual(withRef["ref_audio"] as? String, "QUJD")

        let withoutRef = AudioGenService.requestBody(
            modelName: "m", text: "hi", speed: 1.0, refAudioB64: nil)
        XCTAssertNil(withoutRef["ref_audio"])
        XCTAssertEqual(withoutRef["speed"] as? Double, 1.0)
    }
}
