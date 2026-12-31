import XCTest
@testable import MLXCore

final class ComposerDraftsTests: XCTestCase {

    private let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("drafts-\(UUID().uuidString).json")

    override func tearDown() {
        try? FileManager.default.removeItem(at: url)
    }

    func testEachChatKeepsItsOwnDraftAndTextSurvivesARelaunch() {
        let (a, b) = (UUID(), UUID())
        let drafts = ComposerDrafts(url: url)
        let doc = PendingTextDoc(name: "n.txt", text: "x", kind: .text)
        drafts.stash(ComposerDraft(text: "half a thought", docs: [doc]), for: a)
        XCTAssertEqual(drafts.draft(for: b).text, "", "another chat starts empty")
        XCTAssertEqual(drafts.draft(for: a).docs, [doc])
        XCTAssertEqual(ComposerDrafts(url: url).draft(for: a).text, "half a thought")
    }

    func testClearedAndDeletedDraftsStayGone() {
        let (a, b) = (UUID(), UUID())
        let drafts = ComposerDrafts(url: url)
        drafts.stash(ComposerDraft(text: "one"), for: a)
        drafts.stash(ComposerDraft(text: "two"), for: b)
        drafts.stash(ComposerDraft(text: "  "), for: a)
        drafts.forget([b])
        let next = ComposerDrafts(url: url)
        XCTAssertEqual(next.draft(for: a).text, "")
        XCTAssertEqual(next.draft(for: b).text, "")
    }
}
