import XCTest
@testable import MLXCore

/// The "preparing" reply placeholder belongs to the turn that showed it.
final class PendingReplyPlaceholdersTests: XCTestCase {

    func testATurnShowsOnePlaceholderAndDropsItOnce() {
        var p = PendingReplyPlaceholders()
        let session = UUID(), turn = UUID()
        let shown = p.show(turn: turn, in: session)
        XCTAssertNotNil(shown)
        XCTAssertTrue(shown!.isStreaming)
        XCTAssertNil(p.show(turn: turn, in: session))
        XCTAssertEqual(p.drop(turn: turn)?.message, shown!.id)
        XCTAssertNil(p.drop(turn: turn))
    }

    func testASupersededTurnDropsOnlyItsOwnPlaceholder() {
        var p = PendingReplyPlaceholders()
        let session = UUID(), a = UUID(), b = UUID()
        let shownA = p.show(turn: a, in: session)!
        let shownB = p.show(turn: b, in: session)
        XCTAssertNotNil(shownB)
        XCTAssertEqual(p.drop(turn: a)?.message, shownA.id)
        XCTAssertEqual(p.drop(turn: b)?.message, shownB!.id)
    }

    func testDropNamesTheSessionToRemoveItFrom() {
        var p = PendingReplyPlaceholders()
        let session = UUID(), turn = UUID()
        _ = p.show(turn: turn, in: session)
        XCTAssertEqual(p.drop(turn: turn)?.session, session)
    }
}
