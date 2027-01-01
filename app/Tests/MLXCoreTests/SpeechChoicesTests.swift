import XCTest
@testable import MLXCore

/// The Voice pane offers what the model's `/v1/models` row reports, and what the app always knew when it reports nothing.
final class SpeechChoicesTests: XCTestCase {

    private func row(_ id: String, arch: String, _ fields: [String: Any] = [:]) -> ModelInfo {
        var json: [String: Any] = ["id": id, "modality": "speech", "capabilities": ["audio"], "meta": ["architecture": arch]]
        json.merge(fields) { $1 }
        return APIClient.parseModelInfo(json)
    }

    private func choices(_ row: ModelInfo) throws -> SpeechChoices {
        SpeechChoices(try XCTUnwrap(CustomMediaModels.audioPreset(for: row.name, from: [row])), lanModel: nil, rows: [row])
    }

    func testSupertonicOffersItsVoicesAndLanguages() throws {
        let c = try choices(row("local/supertonic", arch: "supertonic",
                                ["voices": ["F1", "M1"], "languages": ["en", "ko"], "voice_cloning": false]))
        XCTAssertEqual(c.voices, ["F1", "M1"])
        XCTAssertEqual(c.languages, ["en", "ko"])
        XCTAssertFalse(c.clones)
        XCTAssertEqual(c.voice("M1"), "M1")
        XCTAssertNil(c.voice(nil), "the server picks this pack's default")
        XCTAssertEqual(c.language("ko"), "ko")
        XCTAssertNil(c.language("xx"), "a language of another model is not sent")
    }

    func testACustomVoicePackNamesASpeakerAndAsksForNoClip() throws {
        let pack = row("org/tts-CustomVoice", arch: "qwen3_tts",
                       ["voices": ["ryan", "uncle_fu"], "languages": ["english"], "voice_cloning": false])
        let c = try choices(pack)
        XCTAssertFalse(c.clones)
        XCTAssertEqual(c.voice(nil), "ryan", "the server refuses this pack without a speaker")
        let preset = try XCTUnwrap(CustomMediaModels.audioPreset(for: pack.name, from: [pack]))
        XCTAssertNil(AudioGenRequest.clonableReference(AudioGenRequest(model: preset, text: "hi", refAudioPath: "/tmp/a.wav")))
        XCTAssertFalse(preset.description.contains("clone"))
        XCTAssertEqual(SpeechChoices.voiceName("uncle_fu"), "Uncle Fu")
    }

    func testAModelThatClonesCanGoWithoutAVoice() {
        let ming = row(AudioModelPreset.mingTTS8bit.repo, arch: "dense", ["voices": ["US_Emma"], "voice_cloning": true])
        let c = SpeechChoices(.mingTTS8bit, lanModel: nil, rows: [ming])
        XCTAssertTrue(c.clones)
        XCTAssertNil(c.voice(nil))
        XCTAssertEqual(c.voice("US_Emma"), "US_Emma")
        XCTAssertNil(c.voice("ryan"), "another model's voice is not sent")
    }

    @MainActor
    func testPickingAModelNamesAVoiceOnlyWhenThePackRequiresOne() {
        let ming = row("org/ming", arch: "dense", ["voices": ["US_Emma"], "voice_cloning": false])
        XCTAssertNil(SpeechChoices(.mingTTS8bit.asCustom(id: ming.name), lanModel: nil, rows: [ming]).voice(nil),
                     "a named voice would stop Ming going by the language")
        let pack = row("org/tts-CustomVoice", arch: "qwen3_tts", ["voices": ["ryan"], "voice_cloning": false])
        XCTAssertEqual(CustomVoiceFields.picking(ming.name, from: [ming, pack]).voice, "")
        XCTAssertEqual(CustomVoiceFields.picking(pack.name, from: [ming, pack]).voice, "ryan")
    }

    func testDefaultIsNotAlsoListedAsAVoice() {
        let there = row("local/phonon@studio", arch: "gradium_phonon_tts",
                        ["voices": ["default", "v1"], "voice_cloning": false, "lan_peer": "studio"])
        let c = SpeechChoices(.phonon31M.asCustom(id: "local/phonon"), lanModel: there.name, rows: [there])
        XCTAssertEqual(c.voices, ["v1"])
        XCTAssertNil(c.voice("default"))
    }

    func testAnotherMacsModelReadsItsOwnRow() {
        let here = row("local/supertonic", arch: "supertonic", ["voices": ["F1"], "voice_cloning": false])
        let there = row("local/supertonic@studio", arch: "supertonic",
                        ["voices": ["F2"], "voice_cloning": false, "lan_peer": "studio"])
        let preset = AudioModelPreset.supertonic.asCustom(id: "local/supertonic")
        XCTAssertEqual(SpeechChoices(preset, lanModel: "local/supertonic@studio", rows: [here, there]).voices, ["F2"])
        XCTAssertEqual(SpeechChoices(preset, lanModel: nil, rows: [there, here]).voices, ["F1"])
    }

    func testWithoutAReportTheAppGoesByTheFamily() throws {
        let kokoro = SpeechChoices(.kokoro82M, lanModel: nil, rows: [])
        XCTAssertEqual(kokoro.voices.count, 54)
        XCTAssertFalse(kokoro.clones)
        let older = try choices(row("org/qwen-tts", arch: "qwen3_tts"))
        XCTAssertTrue(older.clones)
        XCTAssertEqual(older.voices, [])
        XCTAssertNil(older.voice(nil))
    }

    func testTheRequestCarriesTheLanguage() {
        let body = AudioGenService.requestBody(modelName: "m", text: "t", speed: 1, refAudioB64: nil, voice: "F1", language: "ko")
        XCTAssertEqual(body["voice"] as? String, "F1")
        XCTAssertEqual(body["language"] as? String, "ko")
        XCTAssertNil(AudioGenService.requestBody(modelName: "m", text: "t", speed: 1, refAudioB64: nil)["language"])
    }

    func testPicksSurviveARelaunchAndOlderSettingsStillLoad() throws {
        let old = try JSONDecoder().decode(AudioGenSettings.self, from: Data(#"{"modelId":"m","text":"draft"}"#.utf8))
        XCTAssertEqual(old.text, "draft")
        XCTAssertEqual(old.voices, [:])
        var s = AudioGenSettings()
        s.voices = ["m": "M1"]
        s.languages = ["m": "ko"]
        XCTAssertEqual(try JSONDecoder().decode(AudioGenSettings.self, from: JSONEncoder().encode(s)), s)
    }

    func testLanguagesReadAsNames() {
        XCTAssertEqual(SpeechChoices.languageName("ko", locale: Locale(identifier: "en")), "Korean")
        XCTAssertEqual(SpeechChoices.languageName("chinese", locale: Locale(identifier: "en")), "Chinese")
        XCTAssertEqual(SpeechChoices.languageName("german", locale: Locale(identifier: "ko")), "독일어")
    }
}
