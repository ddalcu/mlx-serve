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

    func testCancellingTheRAMWarningPicksNothing() async throws {
        try await answerRAMWarning("Cancel") { _ in
            XCTAssertEqual(AudioGenSettings.load().modelId, "")
        }
    }

    func testGeneratingAnywayKeepsTheModelThePaneOpenedOn() async throws {
        try await answerRAMWarning("Generate Anyway") { server in
            let id = server.allModels[0].name
            XCTAssertEqual(AudioGenSettings.load().modelId, id)
            XCTAssertEqual(AudioGenSettings.load().resolvedModel(models: server.allModels) { _ in true }.id, id,
                           "a pack downloaded later does not take over")
        }
    }

    func testAnUnfinishedPackDoesNotBeatAFinishedOne() throws {
        let root = NSTemporaryDirectory() + "voice-unfinished-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: root) }
        func write(_ path: String) throws {
            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                    withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: URL(fileURLWithPath: path))
        }
        let unfinished = AudioModelPreset.qwen3TTS06B8bit
        for file in ["config.json", "speech_tokenizer/model.safetensors", "model.safetensors.partial"] {
            try write(root + "/" + unfinished.repo + "/" + file)
        }
        let kokoro = try XCTUnwrap(AudioModelPreset.kokoro82M.bundle.components.first)
        for file in kokoro.readyMarkers.map({ $0.contains(".") ? $0 : $0 + "/x" }) + ["model.safetensors"] {
            try write(root + "/" + kokoro.repo + "/" + file)
        }
        let downloads = DownloadManager(modelsRoot: root)
        let server = ServerManager()
        server.allModels = [ModelInfo(name: unfinished.repo, quantBits: 8, layers: 0, hiddenSize: 0, vocabSize: 0,
                                      contextLength: 0, modelMaxTokens: 0, architecture: "qwen3_tts",
                                      capabilities: ["audio"], modality: "speech")]
        let picked = AudioGenSettings().resolvedModel(models: server.allModels, roots: [root]) {
            VoiceGenView.isAvailable($0, downloads: downloads, server: server)
        }
        XCTAssertEqual(picked, .kokoro82M)

        // Stopped between files: no partial is left, and only the codec has weights.
        try FileManager.default.removeItem(atPath: root + "/" + unfinished.repo + "/model.safetensors.partial")
        XCTAssertFalse(VoiceGenView.isAvailable(unfinished, downloads: DownloadManager(modelsRoot: root),
                                                server: server))
        XCTAssertTrue(VoiceGenView.isAvailable(unfinished, downloads: DownloadManager(modelsRoot: root + "/none"),
                                               server: server), "a pack only the server can see still counts")
    }

    private func answerRAMWarning(_ button: String, check: (ServerManager) -> Void) async throws {
        _ = NSApplication.shared
        let defaults = UserDefaults.standard
        let saved = defaults.data(forKey: "audioGenSettings")
        defer { defaults.set(saved, forKey: "audioGenSettings") }
        var settings = AudioGenSettings()
        settings.text = "hello"
        settings.save()
        let root = NSTemporaryDirectory() + "voice-pick-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: root) }

        // Too big for any Mac, so Generate stops at the RAM warning.
        let id = "local/pick-\(UUID().uuidString)"
        let server = ServerManager()
        // "Starting" makes a generation wait instead of launching a server.
        server.status = .starting
        let service = AudioGenService()
        defer { service.cancel() }
        server.allModels = [ModelInfo(name: id, quantBits: 8, layers: 0, hiddenSize: 0, vocabSize: 0,
                                      contextLength: 0, modelMaxTokens: 0, architecture: "some_tts",
                                      capabilities: ["audio"], bytesOnDisk: 100_000_000_000_000,
                                      modality: "speech")]
        let view = VoiceGenView()
            .environmentObject(service)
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
        func buttons(_ view: NSView) -> [NSButton] {
            ((view as? NSButton).map { [$0] } ?? []) + view.subviews.flatMap(buttons)
        }
        let sheet = try XCTUnwrap(window.attachedSheet?.contentView, "no RAM warning")
        try XCTUnwrap(buttons(sheet).first { $0.title == button }).performClick(nil)
        try await Task.sleep(nanoseconds: 500_000_000)
        check(server)
    }
}
