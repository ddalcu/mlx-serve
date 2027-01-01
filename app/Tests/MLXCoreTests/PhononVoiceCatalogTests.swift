import XCTest
@testable import MLXCore

final class PhononVoiceCatalogTests: XCTestCase {
    func testOnlyModelLanguagesAndValidSpeakerIDsReachPicker() throws {
        let index = """
        {"voice_id":"en-A","name":"A","language":"en","locale":"en-us"}
        {"voice_id":"fr_B","name":"B","language":"fr","locale":"fr-fr"}
        {"voice_id":"../file","name":"C","language":"en","locale":"en-us"}
        {"voice_id":"elf","name":"Elf","language":"en","locale":"characters"}
        """
        let english = try PhononVoiceCatalog.parse(Data(index.utf8), languages: ["en"])
        XCTAssertEqual(english.map(\.id), ["en-us", "characters"])
        XCTAssertEqual(english.flatMap(\.voices).map(\.id), ["en-A", "elf"])
        let both = try PhononVoiceCatalog.parse(Data(index.utf8), languages: ["en", "fr"])
        XCTAssertEqual(both.flatMap(\.voices).map(\.name), ["A", "B", "Elf"])
    }

    func testVoiceTableWorksOffline() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let dir = root.appending(path: "test-phonon")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var preset = AudioModelPreset.phonon31M
        preset.repo = "test-phonon"
        let component = preset.bundle.components[0]
        for file in ["config.json", "model.safetensors", "tokenizer.json"] {
            try Data("{}".utf8).write(to: dir.appending(path: file))
        }
        XCTAssertFalse(DownloadManager.componentReady(component, modelsRoot: root.path))
        let config = #"{"conditioners":[{"name":"voice_name","lut":{"possible_values":["Ada","Ben"]}}]}"#
        try Data(config.utf8).write(to: dir.appending(path: "config.json"))
        XCTAssertTrue(DownloadManager.componentReady(component, modelsRoot: root.path))
        let groups = try await PhononVoiceCatalog.groups(in: dir)
        XCTAssertEqual(groups.flatMap(\.voices).map(\.id), ["Ada", "Ben"])
        try await PhononVoiceCatalog.prepare("Ben", in: dir)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appending(path: "voices").path))
    }

    /// A config-only copy in the first root must not supply the picker's voices:
    /// generation prepares the voice in the complete copy a later root holds.
    @MainActor
    func testPhononPickerAndGenerationUseTheSameCompleteRoot() async throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("phonon-roots-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: base) }
        let shadowRoot = base.appendingPathComponent("shadow")
        let fullRoot = base.appendingPathComponent("full")
        let preset = AudioModelPreset.phonon31M
        let shadowDir = shadowRoot.appendingPathComponent(preset.repo)
        let fullDir = fullRoot.appendingPathComponent(preset.repo)
        try fm.createDirectory(at: shadowDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: fullDir, withIntermediateDirectories: true)
        let shadowConfig = #"{"conditioners":[{"name":"voice_name","lut":{"possible_values":["Ada"]}}]}"#
        let fullConfig = #"{"conditioners":[{"name":"voice_name","lut":{"possible_values":["Bob"]}}]}"#
        try Data(shadowConfig.utf8).write(to: shadowDir.appendingPathComponent("config.json"))
        try Data(fullConfig.utf8).write(to: fullDir.appendingPathComponent("config.json"))
        for file in ["model.safetensors", "tokenizer.json", "default-voice.safetensors"] {
            try Data([0, 1, 2]).write(to: fullDir.appendingPathComponent(file))
        }

        let roots = [shadowRoot.path, fullRoot.path]
        XCTAssertEqual(ServerManager.resolveModelDir(repo: preset.repo, roots: roots), shadowDir.path)
        guard let catalogDir = VoiceGenInputs.phononVoiceDir(model: preset, roots: roots) else {
            return XCTFail("expected the complete copy")
        }
        XCTAssertEqual(catalogDir, fullDir.path)
        let request = AudioGenRequest(model: preset, text: "hello", voice: "Ada")
        XCTAssertEqual(AudioGenService.modelDir(for: request, roots: roots), catalogDir)

        let groups = try await PhononVoiceCatalog.groups(in: URL(fileURLWithPath: catalogDir))
        XCTAssertEqual(groups.flatMap(\.voices).map(\.id), ["Bob"])
    }
}
