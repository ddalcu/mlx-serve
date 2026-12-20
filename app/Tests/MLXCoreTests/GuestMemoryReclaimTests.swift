import XCTest
@testable import MLXCore

final class GuestMemoryReclaimTests: XCTestCase {
    private let gib = 1 << 20 // in kB
    private let mem: UInt64 = 4 << 30
    private let t0 = Date(timeIntervalSince1970: 1_000)

    /// A report of `used` GiB in use (cache included), of which `cache` GiB the guest could drop.
    private func report(_ r: inout GuestMemoryReclaim, used: Double, cache: Double, at s: TimeInterval) -> UInt64? {
        let total = 4 * gib
        let free = total - Int(used * Double(gib))
        return r.next(totalKB: total, freeKB: free, availableKB: free + Int(cache * Double(gib)),
                      now: t0.addingTimeInterval(s))
    }

    func testAGuestThatTouchedPagesIsPulsedAndReleased() throws {
        var r = GuestMemoryReclaim(memoryBytes: mem)
        XCTAssertNil(report(&r, used: 0.3, cache: 0.1, at: 0), "the first report only sets the baseline")
        // It ran npm install and dropped back: 2 GiB free, 1.4 GiB cache, all held by the Mac.
        let target = try XCTUnwrap(report(&r, used: 2.0, cache: 1.4, at: 1))
        let availableKB = 2 * gib + Int(1.4 * Double(gib))
        let spare = UInt64(availableKB) << 10 - (512 << 20)
        XCTAssertEqual(target, mem - (spare & ~UInt64((1 << 20) - 1)))
        XCTAssertEqual(target % (1 << 20), 0, "VZ takes MiB")
        // Still inflating: the balloon is held.
        XCTAssertNil(report(&r, used: 3.0, cache: 0.4, at: 2))
        // Full: the guest has nothing left to spare, so the RAM goes back to it.
        XCTAssertEqual(report(&r, used: 3.6, cache: 0.05, at: 3), mem)
    }

    func testAnIdleGuestIsNotPulsedAgain() {
        var r = GuestMemoryReclaim(memoryBytes: mem)
        _ = report(&r, used: 0.3, cache: 0.1, at: 0)
        XCTAssertNil(report(&r, used: 0.4, cache: 0.1, at: 120), "nothing new touched: the Mac holds nothing to take")
    }

    func testABalloonThatNeverFillsIsReleasedAfterTheHold() {
        var r = GuestMemoryReclaim(memoryBytes: mem)
        _ = report(&r, used: 0.3, cache: 0.1, at: 0)
        XCTAssertNotNil(report(&r, used: 2.0, cache: 1.0, at: 1))
        XCTAssertNil(report(&r, used: 2.0, cache: 1.0, at: 5))
        XCTAssertEqual(report(&r, used: 2.0, cache: 1.0, at: 11), mem)
        XCTAssertNil(report(&r, used: 2.0, cache: 1.0, at: 80), "nothing new touched since: no second pulse")
    }

    func testPulsesWaitOutTheCooldown() {
        var r = GuestMemoryReclaim(memoryBytes: mem)
        _ = report(&r, used: 0.3, cache: 0.1, at: 0)
        XCTAssertNotNil(report(&r, used: 2.0, cache: 1.0, at: 1))
        XCTAssertEqual(report(&r, used: 3.6, cache: 0.0, at: 2), mem)
        // Busy again straight away: no second pulse inside the minute.
        XCTAssertNil(report(&r, used: 2.0, cache: 1.0, at: 30))
        XCTAssertNotNil(report(&r, used: 2.0, cache: 1.0, at: 63))
    }

    func testAGuestWithLittleToSpareIsLeftAlone() {
        var r = GuestMemoryReclaim(memoryBytes: mem)
        _ = report(&r, used: 0.3, cache: 0.0, at: 0)
        XCTAssertNil(report(&r, used: 3.4, cache: 0.1, at: 1), "0.7 GiB available is under keep + step")
    }
}
