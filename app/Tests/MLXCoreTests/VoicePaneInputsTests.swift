import XCTest
@testable import MLXCore

/// A reference clip only reaches a model that can clone a voice. The pane
/// hides the control, but the pane is not the only door: the chat tool builds
/// its own `AudioGenRequest` from the same saved path, so the REQUEST is where
/// the rule has to hold.
final class VoicePaneInputsTests: XCTestCase {

    private func request(_ model: AudioModelPreset, path: String?) -> AudioGenRequest {
        AudioGenRequest(model: model, text: "hello", refAudioPath: path)
    }

    func testDrama3FrameRateDeterminesGeneratedDuration() {
        let model = AudioModelPreset.drama3_4bit.asCustom(id: "mine")
        XCTAssertEqual(model.generatedSeconds(frames: 100), 204800.0 / 44100, accuracy: 1e-6)
        XCTAssertEqual(AudioModelPreset.qwen3TTS06B.generatedSeconds(frames: 100), 8)
    }

    func testACloningModelSendsTheClip() {
        let req = request(.qwen3TTS06B8bit, path: "/tmp/voice.wav")
        XCTAssertEqual(AudioGenRequest.clonableReference(req), "/tmp/voice.wav")
    }

    /// Kokoro speaks in its own built-in voices; `ref_audio` is a named 400
    /// server-side, so a clip left behind by a model switch must not travel.
    func testAModelThatCannotCloneSendsNothing() {
        let req = request(.kokoro82M, path: "/tmp/voice.wav")
        XCTAssertNil(AudioGenRequest.clonableReference(req))
    }

    func testNoClipIsNoClip() {
        XCTAssertNil(AudioGenRequest.clonableReference(request(.qwen3TTS06B8bit, path: nil)))
        XCTAssertNil(AudioGenRequest.clonableReference(request(.qwen3TTS06B8bit, path: "")))
    }

    /// The pane's own gate reads the same capability, so the control and the
    /// request cannot disagree about whether a clip is wanted.
    func testThePaneAsksForAClipOnExactlyThoseModels() {
        let customPlain = AudioModelPreset.customSpeech(id: "ext/my-plain-tts")
        XCTAssertTrue(VoiceGenInputs.showsReference(.qwen3TTS06B8bit))
        XCTAssertTrue(VoiceGenInputs.showsReference(.mingTTS8bit))
        XCTAssertFalse(VoiceGenInputs.showsReference(customPlain))
        XCTAssertFalse(VoiceGenInputs.showsReference(.supertonic))
        XCTAssertFalse(VoiceGenInputs.showsReference(.kokoro82M))

        XCTAssertEqual(AudioGenRequest.clonableReference(request(.mingTTS8bit, path: "/tmp/voice.wav")),
                       "/tmp/voice.wav")
        XCTAssertNil(AudioGenRequest.clonableReference(request(customPlain, path: "/tmp/voice.wav")))
        XCTAssertNil(AudioGenRequest.clonableReference(request(.supertonic, path: "/tmp/voice.wav")))
    }

    func testIncompleteManagedSpeechPackDoesNotBecomeReadyViaAServerStub() {
        let model = AudioModelPreset.drama3
        let row = ModelInfo(name: model.id, quantBits: 0, layers: 0, hiddenSize: 0,
                            vocabSize: 0, contextLength: 0, modelMaxTokens: 0, loaded: false)
        XCTAssertFalse(VoiceGenInputs.isReady(model: model, lanModel: nil, bundleReady: false,
                                             serverModels: [row], managed: true))
        XCTAssertTrue(VoiceGenInputs.isReady(model: model, lanModel: nil, bundleReady: false,
                                            serverModels: [row], managed: false))
    }

    func testVoicePaneReadinessAcceptsDiscoveredServerModels() {
        let custom = AudioModelPreset.customSpeech(id: "ext/my-tts")
        let row = ModelInfo(name: "ext/my-tts", quantBits: 0, layers: 0, hiddenSize: 0,
                            vocabSize: 0, contextLength: 0, modelMaxTokens: 0,
                            architecture: "my_tts", capabilities: ["audio"], modality: "speech")
        XCTAssertFalse(VoiceGenInputs.isReady(model: custom, lanModel: nil, bundleReady: false, serverModels: []))
        XCTAssertTrue(VoiceGenInputs.isReady(model: custom, lanModel: nil, bundleReady: false, serverModels: [row]))
        XCTAssertTrue(VoiceGenInputs.isReady(model: custom, lanModel: nil, bundleReady: true, serverModels: []))
        XCTAssertTrue(VoiceGenInputs.isReady(model: custom, lanModel: "ext/my-tts@peer", bundleReady: false, serverModels: []))
    }
}
