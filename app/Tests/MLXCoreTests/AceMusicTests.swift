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

    func testTheBundleFetchesOnlyThePartsTheServerLoads() {
        let selection = am.bundle.components[0].selection
        for skipped in ["lm-int4/model.safetensors", "drafter/model.safetensors", "assets/overview.png"] {
            XCTAssertTrue(selection.excludeSubstrings.contains { skipped.contains($0) }, skipped)
        }
        for kept in ["lm/model.safetensors", "dit/weights.safetensors", "decoder/weights.safetensors"] {
            XCTAssertFalse(selection.excludeSubstrings.contains { kept.contains($0) }, kept)
        }
    }
}
