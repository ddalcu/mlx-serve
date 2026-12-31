import XCTest
@testable import MLXCore

final class SystemDictationTests: XCTestCase {
    func testHoldAndToggleIgnoreRepeatAndStrayRelease() {
        var keys = DictationKeys()
        XCTAssertNil(keys.event(down: false, hold: true))
        XCTAssertEqual(keys.event(down: true, hold: true), .start)
        XCTAssertNil(keys.event(down: true, hold: true))
        XCTAssertEqual(keys.event(down: false, hold: true), .finish)
        XCTAssertEqual(keys.event(down: true, hold: false), .start)
        XCTAssertNil(keys.event(down: false, hold: false))
        XCTAssertEqual(keys.event(down: true, hold: false), .finish)
    }

    func testOldSettingsStayOffAndNewSettingsPersist() throws {
        var options = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertFalse(options.dictation.enabled)
        XCTAssertTrue(options.dictation.model.isEmpty)
        options.dictation.enabled = true
        options.dictation.hold = false
        options.dictation.model = "/local/model"
        options.dictation.prompt = "只改标点"
        let data = try JSONEncoder().encode(options)
        XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: data).dictation, options.dictation)
    }

    func testOnlyCompleteNonEmptyRefinementReplacesOriginal() {
        func result(_ text: String, _ reason: String) -> String {
            let reply = #"{"choices":[{"finish_reason":"\#(reason)","message":{"content":"\#(text)"}}]}"#
            return DictationRefinement.result(Data(reply.utf8), original: "嗯，明天")
        }
        XCTAssertEqual(result(" 明天。 ", "stop"), "明天。")
        XCTAssertEqual(result(" ", "stop"), "嗯，明天")
        XCTAssertEqual(result("明", "length"), "嗯，明天")
        XCTAssertEqual(DictationRefinement.result(Data(), original: "原文"), "原文")
    }

    func testSecureOrChangedFocusNeverReceivesText() {
        XCTAssertFalse(DictationTarget.canInsert(secure: true, sameField: true, sameSelection: true))
        XCTAssertFalse(DictationTarget.canInsert(secure: false, sameField: false, sameSelection: true))
        XCTAssertFalse(DictationTarget.canInsert(secure: false, sameField: true, sameSelection: false))
        XCTAssertTrue(DictationTarget.canInsert(secure: false, sameField: true, sameSelection: true))
    }

    func testReleaseDuringPermissionPromptDoesNotRestartRecording() {
        var keys = DictationKeys()
        XCTAssertEqual(keys.event(down: true, hold: true), .start)
        XCTAssertEqual(keys.event(down: false, hold: true), .finish)
        XCTAssertFalse(keys.active)
        XCTAssertEqual(keys.event(down: true, hold: false), .start)
        keys.end()
        XCTAssertNil(keys.event(down: true, hold: false))
        XCTAssertNil(keys.event(down: false, hold: false))
        XCTAssertEqual(keys.event(down: true, hold: false), .start)
    }

    func testRawModeSkipsModelAndOnlyInstalledChatPathsCanRefine() {
        var options = DictationOptions()
        XCTAssertFalse(options.shouldRefine(localPaths: ["/local"]))
        options.model = "remote/model"
        XCTAssertFalse(options.shouldRefine(localPaths: ["/local"]))
        options.model = "/local"
        XCTAssertTrue(options.shouldRefine(localPaths: ["/local"]))
        XCTAssertFalse(options.shouldRefine(localPaths: []))
    }

    func testRefinementCannotSilentlyChangeMeetingTimes() {
        let original = "嗯，三点改到四点，15 分钟"
        for edited in ["四点改到四点，15 分钟", "三点改到四点，50 分钟"] {
            let data = Data(#"{"choices":[{"finish_reason":"stop","message":{"content":"\#(edited)"}}]}"#.utf8)
            XCTAssertEqual(DictationRefinement.result(data, original: original), original)
        }
    }
}
