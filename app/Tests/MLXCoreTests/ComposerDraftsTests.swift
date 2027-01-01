import SwiftUI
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

    func testALateAttachmentJoinsItsChatsDraftUnlessTheComposerTakesIt() {
        let (a, b) = (UUID(), UUID())
        let drafts = ComposerDrafts(url: url)
        let docs = ["1", "2"].map { PendingTextDoc(name: $0, text: $0, kind: .text) }
        drafts.stash(ComposerDraft(text: "typed", docs: [docs[0]]), for: a)
        drafts.attach(ComposerDraft(docs: [docs[1]]), to: a)
        XCTAssertEqual(drafts.draft(for: a).docs, docs)
        XCTAssertEqual(drafts.draft(for: a).text, "typed")

        let composer = drafts.arrivals.sink { if $0.chat == b { $0.taken = true } }
        drafts.attach(ComposerDraft(docs: docs), to: b)
        XCTAssertTrue(drafts.draft(for: b).isEmpty, "the composer holds it now")
        composer.cancel()
    }

    @MainActor
    func testTheComposerHandleKeepsACompositionAndForgetsUndoOnASwap() throws {
        _ = NSApplication.shared
        let handle = ComposerHandle()
        let host = NSHostingView(rootView: GrowingTextEditor(
            text: .constant(""), isFocused: .constant(false), measuredHeight: .constant(40),
            isIdle: true, handle: handle, onSend: {}))
        host.frame = NSRect(x: 0, y: 0, width: 320, height: 80)
        host.layout()
        func find(_ view: NSView) -> ComposerTextView? {
            (view as? ComposerTextView) ?? view.subviews.lazy.compactMap { find($0) }.first
        }
        let tv = try XCTUnwrap(find(host))
        XCTAssertNil(handle.commitComposition())
        tv.setMarkedText("にほん", selectedRange: NSRange(location: 3, length: 0),
                         replacementRange: NSRange(location: NSNotFound, length: 0))
        XCTAssertEqual(handle.commitComposition(), "にほん")
        XCTAssertFalse(tv.hasMarkedText())

        tv.insertText(" typed", replacementRange: NSRange(location: NSNotFound, length: 0))
        XCTAssertEqual(tv.undoManager?.canUndo, true)
        handle.swapDraft(to: "another")
        XCTAssertEqual(tv.string, "another")
        XCTAssertEqual(tv.undoManager?.canUndo, false)
    }
}
