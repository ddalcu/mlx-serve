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
    func testTheUsersCloningPackRanksAfterTheBuiltInCloningOnesAndBeforeTheFixedVoices() {
        let models = [info("local/a-plain", arch: "supertonic"), info("local/z-clone", arch: "qwen3_tts")]
        func pick(_ onDisk: [AudioModelPreset], _ customs: [String]) -> String? {
            let repos = Set(onDisk.map(\.repo) + customs)
            return VideoGenView.speechPreset(models: models) { repos.contains($0.repo) }?.repo
        }
        let both = ["local/a-plain", "local/z-clone"]
        XCTAssertEqual(pick([.mingTTS, .kokoro82M, .phonon31M], both), AudioModelPreset.mingTTS.repo)
        XCTAssertEqual(pick([.kokoro82M, .phonon31M], both), "local/z-clone")
        XCTAssertEqual(pick([.kokoro82M, .phonon31M], ["local/a-plain"]), AudioModelPreset.kokoro82M.repo)
        XCTAssertEqual(pick([.phonon31M], ["local/a-plain"]), AudioModelPreset.phonon31M.repo)
        XCTAssertEqual(pick([], ["local/a-plain"]), "local/a-plain")
    }

    @MainActor
    func testAHalfDownloadedBuiltInVoiceIsNotOffered() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("VideoSpeech-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let packs: [(AudioModelPreset, [String])] = [
            (.qwen3TTS06B8bit, ["config.json", "model.safetensors", "speech_tokenizer/model.safetensors"]),
            (.kokoro82M, AudioModelPreset.kokoro82M.bundle.components[0].readyMarkers),
            (.phonon31M, AudioModelPreset.phonon31M.bundle.components[0].readyMarkers),
        ]
        for (preset, files) in packs {
            let dir = root.appendingPathComponent(preset.repo)
            func write(_ names: [String]) throws {
                try? fm.removeItem(at: dir)
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                if preset.backend == .qwen3 {
                    // The codec's folder appears with its first small file.
                    try fm.createDirectory(at: dir.appendingPathComponent("speech_tokenizer"),
                                           withIntermediateDirectories: true)
                }
                for name in names { try Data("{}".utf8).write(to: dir.appendingPathComponent(name)) }
            }
            for missing in files {
                try write(files.filter { $0 != missing })
                XCTAssertNil(VideoGenView.resolveSpeechPreset(roots: [root.path]), "\(preset.name) without \(missing)")
            }
            try write(files)
            XCTAssertEqual(VideoGenView.resolveSpeechPreset(roots: [root.path]), preset)
            try fm.removeItem(at: dir)
        }
    }

    private func info(_ name: String, arch: String) -> ModelInfo {
        ModelInfo(name: name, quantBits: 4, layers: 0, hiddenSize: 0, vocabSize: 0,
                  contextLength: 0, modelMaxTokens: 0, architecture: arch, capabilities: ["audio"])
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
