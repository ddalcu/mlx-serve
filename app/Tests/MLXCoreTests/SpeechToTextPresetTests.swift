import XCTest
@testable import MLXCore

@MainActor
final class SpeechToTextPresetTests: XCTestCase {
    func testTheRowHoldsThePacksATranscriptNeedsModelFirst() {
        XCTAssertEqual(SpeechToTextPreset().bundle.components.map(\.repo),
                       [TrayTranscript.asrRepo, DownloadManager.alignerRepo, DownloadManager.diarizerRepo])
    }

    func testTheMediaCountIncludesTheRow() {
        XCTAssertEqual(ModelBrowserPane.mediaReadyCount { $0.id == SpeechToTextPreset().bundle.id }, 1)
    }
}
