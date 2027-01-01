import XCTest
@testable import MLXCore

/// Voice needs two things: the microphone and our own speech-to-text model (Qwen3-ASR). Apple's dictation is gone.
final class VoicePreflightTests: XCTestCase {

    func testTheMicComesFirstThenTheSpeechModel() {
        XCTAssertNil(VoicePreflight.firstIssue(.init(micAuthorized: true, asrReady: true)))
        XCTAssertEqual(VoicePreflight.firstIssue(.init(micAuthorized: false, asrReady: false)), .microphoneDenied)
        XCTAssertEqual(VoicePreflight.firstIssue(.init(micAuthorized: true, asrReady: false)), .asrMissing)
    }

    /// The chat window with a model that hears the recording asks for no words, so it needs no Qwen3-ASR.
    func testNoSpeechModelIsNeededWhereNoWordsAreAsked() {
        XCTAssertTrue(VoicePreflight.asrReady(wantsWords: false, onDisk: false))
        XCTAssertFalse(VoicePreflight.asrReady(wantsWords: true, onDisk: false))
        XCTAssertTrue(VoicePreflight.asrReady(wantsWords: true, onDisk: true))
    }

    func testNemotronStillChecksMicrophoneFirstAndAllowsDirectAudio() {
        XCTAssertEqual(VoicePreflight.firstIssue(.init(micAuthorized: false, asrReady: false, engine: .nemotron)), .microphoneDenied)
        let ready = VoicePreflight.asrReady(wantsWords: false, onDisk: false)
        XCTAssertNil(VoicePreflight.firstIssue(.init(micAuthorized: true, asrReady: ready, engine: .nemotron)))
        XCTAssertNil(VoicePreflight.settingsURLString(for: .nemotronMissing))
    }

    func testTheMissingSpeechModelOffersItsDownloadNotASettingsPane() {
        XCTAssertNil(VoicePreflight.settingsURLString(for: .asrMissing))
        XCTAssertTrue(VoicePreflight.actionLabel(for: .asrMissing).contains("Download"))
        XCTAssertTrue(VoicePreflight.detail(for: .asrMissing).contains("Qwen3-ASR"))
        let mic = try? XCTUnwrap(VoicePreflight.settingsURLString(for: .microphoneDenied))
        XCTAssertTrue(mic?.contains("Privacy_Microphone") == true)
    }

    func testAVoiceThatIsNotOnDiskIsNamedWithTheDownloadThatBringsIt() {
        func missing(_ v: NeuralVoice?, onDisk: Bool = false) -> VoicePreflight.MissingVoice? {
            VoicePreflight.missingVoice(v, cloneModel: .kokoro82M) { _ in onDisk }
        }
        XCTAssertEqual(missing(.kokoro(voice: "af_heart"))?.bundle, AudioModelPreset.kokoro82M.bundle)
        XCTAssertEqual(missing(.phonon)?.bundle, AudioModelPreset.phonon31M.bundle)
        XCTAssertEqual(missing(.clone(clipPath: "/a.wav"))?.bundle, AudioModelPreset.qwen3TTS06B8bit.bundle)
        XCTAssertEqual(missing(.lfm3(voice: "x"))?.repo, LFM3Voice.repo)
        XCTAssertNil(missing(.kokoro(voice: "af_heart"), onDisk: true))
        XCTAssertNil(missing(nil), "the system voice needs no pack")
    }

    @MainActor
    func testAPackThatCannotCloneDoesNotCountAsTheClonedVoice() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("VoiceNotice-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let id = "local/some-qwen3-tts"
        let dir = root.appendingPathComponent(id)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let models = [ModelInfo(name: id, quantBits: 8, layers: 0, hiddenSize: 0, vocabSize: 0, contextLength: 0,
                                modelMaxTokens: 0, architecture: "qwen3_tts", capabilities: ["audio"])]
        func ready(_ type: String) throws -> Bool {
            try Data(#"{"model_type":"qwen3_tts","tts_model_type":"\#(type)"}"#.utf8)
                .write(to: dir.appendingPathComponent("config.json"))
            return VoiceFallbackNotice.cloneReady(models: models, roots: [root.path])
        }
        XCTAssertTrue(try ready("base"))
        XCTAssertFalse(try ready("custom_voice"))
        XCTAssertFalse(try ready("voice_design"))
    }

    func testTheCloneDownloadOfferedIsNeverAPackAlreadyOnThisMac() {
        let onDisk = AudioModelPreset.qwen3TTS06B8bit.asCustom(id: "local/custom-voice")
        func offered(_ model: AudioModelPreset) -> MediaBundle? {
            VoicePreflight.missingVoice(.clone(clipPath: "/a.wav"), cloneModel: model) { _ in false }?.bundle
        }
        XCTAssertEqual(offered(onDisk), AudioModelPreset.qwen3TTS06B8bit.bundle)
        XCTAssertEqual(offered(.mingTTS8bit), AudioModelPreset.mingTTS8bit.bundle)
    }
}
