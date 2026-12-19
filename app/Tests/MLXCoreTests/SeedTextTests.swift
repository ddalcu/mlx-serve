import XCTest
@testable import MLXCore

/// Reading a seed a user typed or PASTED.
///
/// The media panes share ONE seed box (`SeedField`); its parser, formatter and
/// dice are pinned here against a range with a random sentinel and one
/// without, so behavior does not depend on which pane calls it.
final class SeedTextTests: XCTestCase {

    private let unsignedRange = 0...Int.max
    private let signedRange = -1...Int.max

    func testPlainDigitsAreRead() {
        XCTAssertEqual(SeedText.parse("3847592", in: unsignedRange), 3847592)
        XCTAssertEqual(SeedText.parse("0", in: unsignedRange), 0)
        XCTAssertEqual(SeedText.parse("  42  ", in: unsignedRange), 42)
    }

    /// The whole point is pasting, and people paste seeds out of captions and
    /// filenames, not out of a numeric field. Being strict here would reject
    /// exactly the input this exists to accept.
    func testPastedJunkAroundTheNumberIsForgiven() {
        XCTAssertEqual(SeedText.parse("Seed: 3847592", in: unsignedRange), 3847592)
        XCTAssertEqual(SeedText.parse("3,847,592", in: unsignedRange), 3847592)
        XCTAssertEqual(SeedText.parse("seed=1234\n", in: unsignedRange), 1234)
        // A filename holds several numbers; the seed is the longest run, and
        // the resolution and the container's own "4" are not part of it.
        XCTAssertEqual(SeedText.parse("video_1234_768p.mp4", in: unsignedRange), 1234)
        XCTAssertEqual(SeedText.parse("h3_3847592_1344x768.mp4", in: unsignedRange), 3847592)
    }

    /// Nothing readable must leave the current value alone rather than becoming
    /// zero — clearing the field to type a new number is the normal way to use
    /// it, and a field that snaps to 0 mid-edit fights the user.
    func testUnreadableInputIsNilRatherThanZero() {
        XCTAssertNil(SeedText.parse("", in: unsignedRange))
        XCTAssertNil(SeedText.parse("   ", in: unsignedRange))
        XCTAssertNil(SeedText.parse("abc", in: unsignedRange))
        XCTAssertNil(SeedText.parse("-", in: signedRange))
        // Past what an Int can hold: refused, never silently truncated to some
        // other number the user did not ask for.
        XCTAssertNil(SeedText.parse("99999999999999999999999", in: unsignedRange))
    }

    /// `-1` means "random" in a range with a negative half and means nothing
    /// in an unsigned range, so the range decides whether the sign is readable.
    func testTheSignIsOnlyReadWhereItMeansSomething() {
        XCTAssertEqual(SeedText.parse("-1", in: signedRange), -1)
        // Where the range has no negative half the `-` is just a character, the
        // same as it is inside a filename — so "-1" reads as 1 and the box then
        // SHOWS 1, which is the seed that will run. Nothing is hidden.
        XCTAssertEqual(SeedText.parse("-1", in: unsignedRange), 1)
        // A minus inside the text is not a sign — it is a filename separator.
        XCTAssertEqual(SeedText.parse("clip-1234", in: signedRange), 1234)
    }

    func testValuesAreClampedIntoTheRange() {
        XCTAssertEqual(SeedText.parse("-500", in: signedRange), -1)
        XCTAssertEqual(SeedText.parse("7", in: 0...5), 5)
    }

    /// What the field shows for the value it holds. `-1` reads as empty so the
    /// placeholder ("random") does the explaining — a literal "-1" in a seed box
    /// looks like a broken value.
    func testFormattingRoundTrips() {
        XCTAssertEqual(SeedText.format(3847592, in: unsignedRange), "3847592")
        XCTAssertEqual(SeedText.format(0, in: unsignedRange), "0")
        XCTAssertEqual(SeedText.format(-1, in: signedRange), "")
        // A -1 restored into a range with no random path shows the seed that
        // will run, not a blank box that reads as random.
        XCTAssertEqual(SeedText.format(-1, in: unsignedRange), "0")
        for v in [0, 1, 42, 3847592, Int(UInt32.max)] {
            XCTAssertEqual(SeedText.parse(SeedText.format(v, in: unsignedRange), in: unsignedRange), v)
        }
    }

    /// The dice hands back a CONCRETE seed. Rolling the random sentinel would
    /// mean the dice sometimes rolls "surprise me", which is the one value it
    /// cannot be allowed to produce — the whole point is getting a number you
    /// can read off and paste back later.
    func testTheDiceNeverRollsTheRandomSentinel() {
        for _ in 0..<500 {
            let v = SeedText.randomSeed(in: signedRange)
            XCTAssertGreaterThanOrEqual(v, 0)
            XCTAssertTrue(signedRange.contains(v))
        }
    }

    /// Seeds are shared as 32-bit numbers, and a 19-digit one is unpasteable in
    /// practice even though `Int` would hold it.
    func testDiceRollsStayInTheRangeSeedsAreSharedIn() {
        for _ in 0..<500 {
            let v = SeedText.randomSeed(in: unsignedRange)
            XCTAssertTrue((0...Int(UInt32.max)).contains(v), "\(v) is outside the 32-bit seed range")
        }
        // A range tighter than the convention still binds.
        for _ in 0..<50 {
            XCTAssertTrue((0...5).contains(SeedText.randomSeed(in: 0...5)))
        }
    }

    /// A dice that returns the same number is not a dice. (Two identical draws
    /// in a row are legal; 200 are not.)
    func testTheDiceActuallyVaries() {
        let draws = Set((0..<200).map { _ in SeedText.randomSeed(in: unsignedRange) })
        XCTAssertGreaterThan(draws.count, 100)
    }

    /// Whatever it rolls has to survive the round trip through the box, or the
    /// user reads a number off the screen that is not the one that ran.
    func testADiceRollRoundTripsThroughTheField() {
        for _ in 0..<200 {
            let v = SeedText.randomSeed(in: unsignedRange)
            XCTAssertEqual(SeedText.parse(SeedText.format(v, in: unsignedRange), in: unsignedRange), v)
        }
    }

    /// Clearing the box must go back to random where random exists — the mirror
    /// of `-1` rendering blank. Without it a pane would silently keep the last
    /// number, losing behaviour it already shipped with.
    func testAnEmptyBoxMeansRandomOnlyWhereRandomExists() {
        XCTAssertEqual(SeedText.emptyValue(in: signedRange), -1)
        XCTAssertNil(SeedText.emptyValue(in: unsignedRange))
        // Round trip through the blank: -1 formats to "", and "" reads back
        // as -1 rather than as a number the user never typed.
        XCTAssertEqual(SeedText.emptyValue(in: signedRange), SeedText.parse("-1", in: signedRange))
        XCTAssertNil(SeedText.parse(SeedText.format(-1, in: signedRange), in: signedRange))
    }

    /// Every media pane reads the ONE range: random at the bottom, 32-bit at
    /// the top. A pane that spells its own range is how video lost -1 and
    /// music gained a different ceiling.
    func testTheSharedRangeAdmitsRandomAndThe32BitSeed() {
        XCTAssertEqual(SeedText.range.lowerBound, -1)
        XCTAssertEqual(SeedText.range.upperBound, Int(UInt32.max))
        XCTAssertEqual(SeedText.emptyValue(in: SeedText.range), -1)
        XCTAssertEqual(SeedText.parse("-1", in: SeedText.range), -1)
        for v in [0, 42, Int(UInt32.max)] {
            XCTAssertEqual(SeedText.parse(SeedText.format(v, in: SeedText.range), in: SeedText.range), v)
        }
    }

    /// The wire only understands a concrete seed: resolving the sentinel is
    /// what makes "-1" mean a new run instead of the backend's own default.
    func testResolvingTheSentinelDrawsAConcreteSeedAndLeavesRealOnesAlone() {
        XCTAssertEqual(SeedText.resolved(0), 0)
        XCTAssertEqual(SeedText.resolved(42), 42)
        XCTAssertEqual(SeedText.resolved(Int(UInt32.max)), Int(UInt32.max))
        let draws = (0..<200).map { _ in SeedText.resolved(-1) }
        XCTAssertTrue(draws.allSatisfy { (0...Int(UInt32.max)).contains($0) })
        XCTAssertGreaterThan(Set(draws).count, 100, "the sentinel must vary per run")
    }
}
