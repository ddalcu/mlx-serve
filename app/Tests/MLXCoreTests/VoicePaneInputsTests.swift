import SwiftUI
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

@MainActor
final class VoicePaneModelPickTests: XCTestCase {

    func testGeneratingWithTheModelThePaneOpenedOnKeepsIt() async throws {
        _ = NSApplication.shared
        let defaults = UserDefaults.standard
        let saved = defaults.data(forKey: "audioGenSettings")
        defer { defaults.set(saved, forKey: "audioGenSettings") }
        var settings = AudioGenSettings()
        settings.text = "hello"
        settings.save()
        let root = NSTemporaryDirectory() + "voice-pick-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: root) }

        // Too big for any Mac, so Generate stops at the RAM warning and starts no server.
        let id = "local/pick-\(UUID().uuidString)"
        let server = ServerManager()
        server.allModels = [ModelInfo(name: id, quantBits: 8, layers: 0, hiddenSize: 0, vocabSize: 0,
                                      contextLength: 0, modelMaxTokens: 0, architecture: "some_tts",
                                      capabilities: ["audio"], bytesOnDisk: 100_000_000_000_000,
                                      modality: "speech")]
        let view = VoiceGenView()
            .environmentObject(AudioGenService())
            .environmentObject(server)
            .environmentObject(DownloadManager(modelsRoot: root))
            .environmentObject(AppState(startServerAtLaunch: false))
        let window = NSWindow(contentViewController: NSHostingController(rootView: view))
        window.isReleasedWhenClosed = false
        window.setContentSize(NSSize(width: 900, height: 700))
        window.makeKeyAndOrderFront(nil)
        defer {
            window.attachedSheet.map { window.endSheet($0) }
            window.close()
        }
        try await Task.sleep(nanoseconds: 700_000_000)
        XCTAssertEqual(AudioGenSettings.load().modelId, "", "opening the page picks nothing")

        let commandReturn = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: .command,
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
            characters: "\r", charactersIgnoringModifiers: "\r", isARepeat: false, keyCode: 36))
        var handled = false
        for _ in 0..<50 where !handled {
            handled = window.performKeyEquivalent(with: commandReturn)
            try await Task.sleep(nanoseconds: 200_000_000)
        }

        XCTAssertTrue(handled, "Generate never took the key")
        XCTAssertEqual(AudioGenSettings.load().modelId, id)
        XCTAssertEqual(AudioGenSettings.load().resolvedModel(models: server.allModels) { _ in true }.id, id,
                       "a pack downloaded later does not take over")
    }
}
