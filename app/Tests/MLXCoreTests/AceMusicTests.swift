import XCTest
@testable import MLXCore

/// ACE-Music-V1-Flash in the Music pane: ACE-Step's knob set without its audio inputs, steps, and a length the
/// model may pick itself. A given length is written into the plan, so it travels without grace.
final class AceMusicTests: XCTestCase {

    private let am = MusicModelPreset.aceMusicV1Flash

    func testThePackDeclaresItsKnobSet() {
        XCTAssertEqual(am.family, .acemusic)
        XCTAssertEqual(am.repo, "ACE-Music/ACE-Music-V1-Flash")
        XCTAssertTrue(MusicModelPreset.all.contains(am))
        XCTAssertFalse(am.requiresLyrics)
        XCTAssertTrue(am.supportsInstrumental)
        XCTAssertTrue(am.supportsTempoAndKey)
        XCTAssertTrue(am.supportsMusicalMeta)
        XCTAssertTrue(am.supportsSteps)
        XCTAssertTrue(am.supportsAutoLength)
        XCTAssertFalse(am.endsOwnSong)
        XCTAssertFalse(am.supportsReferenceAudio)
        XCTAssertFalse(am.supportsSourceAudio)
        XCTAssertEqual(am.availableTasks, [.text2music, .cover])
        XCTAssertTrue(am.supportsAceMusicScore)
        XCTAssertFalse(am.supportsScore)
        XCTAssertFalse(am.supportsSampling)
        XCTAssertEqual(am.durationRange, 5...600)
        XCTAssertEqual(am.stepsRange, 1...100)
    }

    func testItsTypeReadsAsAMusicPack() {
        XCTAssertTrue(isMediaModelType("acemusic"))
        XCTAssertEqual(MediaModality(modelType: "acemusic"), .music)
    }

    func testRequestBodyCarriesTheMetadataAndAnExactLength() {
        let req = MusicGenRequest(
            model: am, prompt: "lofi piano", lyrics: "",
            instrumental: true, vocalLanguage: "en", bpm: 80, keyscale: "C major",
            timesignature: "4", durationSeconds: 90, autoLength: false, seed: 7, steps: 500)
        let body = MusicGenService.requestBody(req, modelName: "acemusic", refAudioB64: "AAAA", srcAudioB64: "AAAA")
        XCTAssertEqual(body["duration_seconds"] as? Int, 90, "the plan takes the length as given")
        XCTAssertEqual(body["steps"] as? Int, 100, "clamped into the server's [1,100]")
        XCTAssertEqual(body["instrumental"] as? Bool, true)
        XCTAssertEqual(body["bpm"] as? Int, 80)
        XCTAssertEqual(body["keyscale"] as? String, "C major")
        XCTAssertEqual(body["timesignature"] as? String, "4")
        XCTAssertEqual(body["vocal_language"] as? String, "en")
        for key in ["ref_audio", "src_audio", "task", "cot", "cfg_scale"] {
            XCTAssertNil(body[key], "\(key) is another backend's field; the server names it a 400")
        }
        var auto = req
        auto.autoLength = true
        XCTAssertNil(MusicGenService.requestBody(auto, modelName: "acemusic")["duration_seconds"],
                     "Auto lets the model plan the length")
    }

    func testThePublishedRepoReadsIncompleteUntilItsDiTWeightsLand() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("acemusic-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("dit"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try #"{"model": "ace-music-v1-flash", "components": {}}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(DownloadManager.markerModelType(inDir: dir.path), "acemusic")
        XCTAssertFalse(DownloadManager.holdsCompleteMediaPack(dir.path))
        try Data().write(to: dir.appendingPathComponent("dit/weights.safetensors"))
        XCTAssertTrue(DownloadManager.holdsCompleteMediaPack(dir.path))
    }

    func testTheBundleFetchesOnlyThePartsTheServerLoads() {
        let selection = am.bundle.components[0].selection
        for skipped in ["lm-int4/model.safetensors", "assets/overview.png"] {
            XCTAssertTrue(selection.excludeSubstrings.contains { skipped.contains($0) }, skipped)
        }
        for kept in ["lm/model.safetensors", "dit/weights.safetensors", "decoder/weights.safetensors",
                     "drafter/model.safetensors", "drafter/config.json"] {
            XCTAssertFalse(selection.excludeSubstrings.contains { kept.contains($0) }, kept)
        }
    }

    func testAnOlderPackWithoutTheDrafterWeightsFetchesThemIntoItsOwnDrafterFolder() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("acemusic-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("drafter"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data("{}".utf8).write(to: dir.appendingPathComponent("drafter/config.json"))
        XCTAssertTrue(AceMusicDrafter.missing(packDir: dir.path), "a config without weights is still missing")
        try Data().write(to: dir.appendingPathComponent("drafter/model.safetensors"))
        XCTAssertFalse(AceMusicDrafter.missing(packDir: dir.path))
        let gem = AceMusicDrafter.gem(repo: am.repo)
        XCTAssertEqual(gem.subfolder, "drafter")
        XCTAssertEqual(gem.repo, am.repo)
    }

    func testCoverRequestSendsSymbolicAbcAndDropsAudioFields() {
        let abc = "X:1\nM:4/4\nK:C\nC4D4E4F4|"
        var req = MusicGenRequest(model: am, prompt: "warm acoustic jazz", seed: 9)
        req.task = .cover
        req.score = "  \(abc)\n"
        let body = MusicGenService.requestBody(req, modelName: "acemusic", refAudioB64: "AAAA", srcAudioB64: "BBBB")
        XCTAssertEqual(body["task"] as? String, "cover")
        XCTAssertEqual(body["abc"] as? String, abc)
        for key in ["src_audio", "ref_audio", "cover_strength", "cover_noise_strength", "track_classes", "use_abc"] {
            XCTAssertNil(body[key], "\(key) must not travel on ACE-Music symbolic cover")
        }
        let settings = MusicGenService.settingsText(req, resolvedSeed: 9, modelName: "acemusic")
        XCTAssertTrue(settings.contains("task: cover"))
        XCTAssertTrue(settings.contains("score_source: edited"))
    }

    func testTextToMusicUseAbcOptInOmitsLeftoverCoverScore() {
        var req = MusicGenRequest(model: am, prompt: "lofi piano", seed: 11)
        req.task = .text2music
        req.useAbc = true
        req.score = "X:1\nM:4/4\nK:C\nC4D4E4F4|"
        let body = MusicGenService.requestBody(req, modelName: "acemusic")
        XCTAssertEqual(body["use_abc"] as? Bool, true)
        XCTAssertNil(body["task"])
        XCTAssertNil(body["abc"])
        let settings = MusicGenService.settingsText(req, resolvedSeed: 11, modelName: "acemusic")
        XCTAssertTrue(settings.contains("use_abc: true"))
        XCTAssertFalse(settings.contains("task: cover"))
    }
}
