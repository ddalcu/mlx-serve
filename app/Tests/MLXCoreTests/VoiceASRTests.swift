import XCTest
@testable import MLXCore

/// Speech-to-text runs on our server (Qwen3-ASR): which pack it uses, and what it reads back.
final class VoiceASRTests: XCTestCase {

    private func pack(_ type: String, downloading: Bool = false, defect: ModelDefect? = nil) -> LocalModel {
        var m = LocalModel(id: type, name: type, path: "/m/\(type)", sizeFormatted: "1 GB", modelType: type, source: .mlxServe, kind: .base)
        m.isDownloading = downloading
        m.defect = defect
        return m
    }

    func testOnlyAWholeQwen3ASRTranscribes() {
        XCTAssertEqual(VoiceASR.modelPath([pack("qwen3_forced_aligner"), pack("qwen3_asr")]), "/m/qwen3_asr")
        XCTAssertNil(VoiceASR.modelPath([pack("qwen3_asr", downloading: true)]))
        XCTAssertNil(VoiceASR.modelPath([pack("qwen3_asr", defect: .interruptedDownload)]))
        XCTAssertNil(VoiceASR.modelPath([pack("lfm3_audio")]), "the speech model is Qwen3-ASR, whatever else hears")
    }

    func testNemotronSelectionRequiresACompleteLocalPack() {
        XCTAssertTrue(VoiceASR.canSelect(.combo, in: []))
        XCTAssertFalse(VoiceASR.canSelect(.nemotron, in: [pack("qwen3_asr")]))
        for type in ["nemo_speechlm", "nemotron_transcribe"] {
            XCTAssertFalse(VoiceASR.canSelect(.nemotron, in: [pack(type, downloading: true)]))
            XCTAssertFalse(VoiceASR.canSelect(.nemotron, in: [pack(type, defect: .interruptedDownload)]))
            XCTAssertTrue(VoiceASR.canSelect(.nemotron, in: [pack(type)]))
            XCTAssertEqual(VoiceASR.pickerEngines(in: [pack(type)], selected: .combo), [.combo, .nemotron])
            XCTAssertEqual(VoiceASR.modelPath([pack(type)], engine: .nemotron), "/m/\(type)")
        }
    }

    func testPickerRetainsAMissingSavedTagOnlyUntilTheUserSwitches() throws {
        let saved = Data(#"{"transcribeEngine":"nemotron"}"#.utf8)
        let engine = try JSONDecoder().decode(ServerOptions.self, from: saved).transcribeEngine
        let models = [pack("qwen3_asr"), pack("nemo_speechlm", downloading: true)]
        XCTAssertEqual(VoiceASR.pickerEngines(in: models, selected: engine), [.combo, .nemotron])
        XCTAssertFalse(VoiceASR.canSelect(engine, in: models))
        XCTAssertEqual(VoiceASR.pickerEngines(in: models, selected: .combo), [.combo])
        XCTAssertEqual(VoiceASR.pickerEngines(in: [], selected: .combo), [.combo])
    }

    func testMissingNemotronCannotOfferQwenEvenWithQwenInstalled() throws {
        let engine = ServerOptions.TranscribeEngine.nemotron
        let models = [pack("qwen3_asr")]
        XCTAssertNil(VoiceASR.modelPath(models, engine: engine))
        let issue = try XCTUnwrap(VoicePreflight.firstIssue(.init(micAuthorized: true, asrReady: false, engine: engine)))
        XCTAssertEqual(issue, .nemotronMissing)
        XCTAssertTrue(VoicePreflight.detail(for: issue).contains("Nemotron 3.5 Transcribe"))
        XCTAssertEqual(VoicePreflight.actionLabel(for: issue), "Change in Settings…")
        XCTAssertNil(VoiceASR.downloadRepo(for: issue, engine: engine, models: []))
        XCTAssertNil(VoiceASR.downloadRepo(for: issue, engine: .combo, models: []))
    }

    func testOnlyACurrentMissingQwenNoticeCanStartItsDownload() {
        XCTAssertEqual(VoiceASR.downloadRepo(for: .asrMissing, engine: .combo, models: []), TrayTranscript.asrRepo)
        XCTAssertNil(VoiceASR.downloadRepo(for: .asrMissing, engine: .nemotron, models: []))
        XCTAssertNil(VoiceASR.downloadRepo(for: .asrMissing, engine: .combo, models: [pack("qwen3_asr")]))
        XCTAssertNil(VoiceASR.downloadRepo(for: .microphoneDenied, engine: .combo, models: []))
    }

    func testTheTranscriptIsTheResponsesTextTrimmed() {
        XCTAssertEqual(VoiceASR.text(fromResponse: Data(#"{"text":"  Hey Loki, what time is it? "}"#.utf8)), "Hey Loki, what time is it?")
        XCTAssertNil(VoiceASR.text(fromResponse: Data(#"{"text":"  "}"#.utf8)), "silence is no transcript")
        XCTAssertNil(VoiceASR.text(fromResponse: Data("oops".utf8)))
    }
}
