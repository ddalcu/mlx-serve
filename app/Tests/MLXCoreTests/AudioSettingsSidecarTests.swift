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

    func testVoxCPM2DirectionAndRecordingTravelTogether() throws {
        var saved = AudioGenSettings()
        saved.modelId = AudioModelPreset.voxcpm2.id
        saved.direction = "  quiet, thoughtful  "
        let restored = try JSONDecoder().decode(AudioGenSettings.self, from: JSONEncoder().encode(saved))
        var req = AudioGenRequest(model: restored.resolvedModel, text: "Hello.", refAudioPath: "clip.wav",
                                  direction: restored.direction)
        let body = try AudioGenService.requestBody(modelName: req.model.repo, request: req, refAudioB64: "QUJD")
        XCTAssertEqual(body["instructions"] as? String, "quiet, thoughtful")
        XCTAssertEqual(body["ref_audio"] as? String, "QUJD")
        XCTAssertEqual(body["input"] as? String, "Hello.")
        XCTAssertNil(body["ref_text"])
        XCTAssertNil(body["voice"])
        XCTAssertTrue(AudioGenService.settingsText(req, modelName: "m").contains("instructions: quiet, thoughtful"))
        XCTAssertThrowsError(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: nil))
        req.refAudioPath = nil
        let directed = try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: nil)
        XCTAssertEqual(directed["instructions"] as? String, "quiet, thoughtful")
        XCTAssertNil(directed["ref_audio"])
        req.model = .mingTTS
        XCTAssertNil(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: nil)["instructions"])
        XCTAssertFalse(AudioGenService.settingsText(req, modelName: "m").contains("instructions"))
    }

    func testBuiltInVoiceIsSentAndRecordedWithoutAReferenceClip() throws {
        let req = AudioGenRequest(model: .kokoro82M, text: "hello", voice: "af_bella")
        let body = try AudioGenService.requestBody(modelName: req.model.repo, request: req, refAudioB64: "stale")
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
    func testSpeechRequestBodyCarriesSpeedAndOptionalReference() throws {
        let req = AudioGenRequest(model: .qwen3TTS06B8bit, text: "hello", refAudioPath: "clip.wav", speed: 1.25)
        let withRef = try AudioGenService.requestBody(modelName: "qwen3-tts", request: req, refAudioB64: "QUJD")
        XCTAssertEqual(withRef["model"] as? String, "qwen3-tts")
        XCTAssertEqual(withRef["input"] as? String, "hello")
        XCTAssertEqual(withRef["speed"] as? Double, 1.25)
        XCTAssertEqual(withRef["ref_audio"] as? String, "QUJD")

        let withoutRef = try AudioGenService.requestBody(
            modelName: "m", request: AudioGenRequest(model: .qwen3TTS06B8bit, text: "hi"), refAudioB64: nil)
        XCTAssertNil(withoutRef["ref_audio"])
        XCTAssertEqual(withoutRef["speed"] as? Double, 1.0)
    }
}
