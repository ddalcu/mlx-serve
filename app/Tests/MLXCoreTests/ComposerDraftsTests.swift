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

        drafts.onScreen = { _, chat in chat == b }
        drafts.attach(ComposerDraft(docs: docs), to: b)
        XCTAssertTrue(drafts.draft(for: b).isEmpty, "the composer holds it now")
    }

    /// A store that will not decode is kept aside, not rewritten from the
    /// empty list it loaded as: the other chats' drafts are still in it.
    func testAnUnreadableStoreIsKeptAsideSoTheNextSaveCannotOverwriteIt() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("composer-drafts.json")
        let original = #"{"not a chat id":"still typed"}"#
        try Data(original.utf8).write(to: url)

        let drafts = ComposerDrafts(url: url)
        XCTAssertTrue(drafts.draft(for: UUID()).isEmpty)
        let kept = try XCTUnwrap(drafts.unreadableURL, "kept nothing")
        XCTAssertEqual(try String(contentsOf: kept, encoding: .utf8), original)
        XCTAssertNotNil(drafts.lastError, "the unreadable store is surfaced")

        let c = UUID()
        drafts.stash(ComposerDraft(text: "new"), for: c)
        XCTAssertEqual(try String(contentsOf: kept, encoding: .utf8), original,
                       "the next save must not destroy the unreadable drafts")
        XCTAssertEqual(ComposerDrafts(url: url).draft(for: c).text, "new")
    }

    /// When the unreadable store could not be moved or copied yet, no save may
    /// replace it; once the backup can land, the next save keeps it aside first.
    func testAnUnreadableStoreThatCouldNotBeKeptAsideIsNotOverwritten() throws {
        let dir = try tempDir()
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
            try? FileManager.default.removeItem(at: dir)
        }
        let url = dir.appendingPathComponent("composer-drafts.json")
        let original = #"{"not a chat id":"still typed"}"#
        try Data(original.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: dir.path)

        let drafts = ComposerDrafts(url: url)
        XCTAssertNil(drafts.unreadableURL, "nothing could be backed up yet")
        XCTAssertNotNil(drafts.lastError)

        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
        let c = UUID()
        drafts.stash(ComposerDraft(text: "new"), for: c)
        let kept = try XCTUnwrap(drafts.unreadableURL, "the original was not kept")
        XCTAssertEqual(try String(contentsOf: kept, encoding: .utf8), original)
        XCTAssertEqual(ComposerDrafts(url: url).draft(for: c).text, "new")
    }

    /// Sending clears the draft; a failed write must be surfaced rather than
    /// dropped, and the next save must retry the clear instead of the old text.
    func testAFailedClearIsSurfacedAndTheNextSaveRetriesIt() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("composer-drafts.json")
        let (a, b) = (UUID(), UUID())
        let drafts = ComposerDrafts(url: url)
        drafts.stash(ComposerDraft(text: "sent"), for: a)
        XCTAssertNil(drafts.lastError)

        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: dir.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path) }

        drafts.forget([a])
        XCTAssertTrue(drafts.draft(for: a).isEmpty)
        XCTAssertNotNil(drafts.lastError, "a failed clear must not be silent")
        XCTAssertEqual(ComposerDrafts(url: url).draft(for: a).text, "sent",
                       "the failed write left the old text on disk")

        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
        drafts.stash(ComposerDraft(text: "other"), for: b)
        XCTAssertNil(drafts.lastError)
        let next = ComposerDrafts(url: url)
        XCTAssertEqual(next.draft(for: a).text, "", "the retried save dropped the sent text")
        XCTAssertEqual(next.draft(for: b).text, "other")
    }

    /// An access error hides the store at init; the first save must not treat
    /// it as empty, and must merge the drafts already on disk once it can read them.
    func testAStoreHiddenByAnAccessErrorIsMergedBeforeTheNextSave() throws {
        let dir = try tempDir()
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
            try? FileManager.default.removeItem(at: dir)
        }
        let url = dir.appendingPathComponent("composer-drafts.json")
        let (a, b) = (UUID(), UUID())
        let drafts = ComposerDrafts(url: url)
        drafts.stash(ComposerDraft(text: "first"), for: a)
        XCTAssertNil(drafts.lastError)

        try FileManager.default.setAttributes([.posixPermissions: 0o400], ofItemAtPath: dir.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path) }

        let reopened = ComposerDrafts(url: url)
        XCTAssertNotNil(reopened.lastError, "the access error is surfaced")
        reopened.stash(ComposerDraft(text: "second"), for: b)
        XCTAssertNotNil(reopened.lastError, "no save may land while the store is unread")

        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
        reopened.stash(ComposerDraft(text: "second"), for: b)
        XCTAssertNil(reopened.lastError)
        let next = ComposerDrafts(url: url)
        XCTAssertEqual(next.draft(for: a).text, "first", "the earlier draft was overwritten")
        XCTAssertEqual(next.draft(for: b).text, "second")
    }

    private func tempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("drafts-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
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
