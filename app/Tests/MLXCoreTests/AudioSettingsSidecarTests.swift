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

    func testDrama3ReferenceRequiresATranscriptAndOnlyTravelsWithThatClip() throws {
        var req = AudioGenRequest(model: .drama3_4bit, text: "<|speaker:0|>[laughs] Hello.", refAudioPath: "clip.wav")
        XCTAssertThrowsError(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: "QUJD"))
        req.refText = "  Words in the recording.  "
        XCTAssertThrowsError(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: nil))
        let body = try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: "QUJD")
        XCTAssertEqual(body["input"] as? String, req.text)
        XCTAssertEqual(body["ref_audio"] as? String, "QUJD")
        XCTAssertEqual(body["ref_text"] as? String, "Words in the recording.")
        req.model = .mingTTS
        XCTAssertNil(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: "QUJD")["ref_text"])
        req.model = .drama3
        req.refAudioPath = nil
        XCTAssertNil(try AudioGenService.requestBody(modelName: "m", request: req, refAudioB64: nil)["ref_text"])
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
