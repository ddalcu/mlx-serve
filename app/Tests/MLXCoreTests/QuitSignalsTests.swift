import XCTest
@testable import MLXCore

/// A `kill` or a closed terminal must quit the app the way ⌘Q does, so `willTerminate` stops the server it started.
final class QuitSignalsTests: XCTestCase {
    func testASignalRunsTheQuitInsteadOfKillingTheProcess() {
        let quit = expectation(description: "quit ran")
        let sources = QuitSignals.install([SIGUSR2]) { quit.fulfill() }
        defer { sources.forEach { $0.cancel() }; signal(SIGUSR2, SIG_DFL) }
        kill(getpid(), SIGUSR2)
        wait(for: [quit], timeout: 2)
    }

    /// AppKit refuses terminate while a sheet is open; a signal still tears down and exits.
    func testARefusedTerminateStillTearsDownAndExits() {
        var events: [String] = []
        let observer = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: nil
        ) { _ in events.append("willTerminate") }
        defer { NotificationCenter.default.removeObserver(observer) }
        QuitSignals.quit(terminate: { events.append("terminate") }, exit: { events.append("exit") })
        XCTAssertEqual(events, ["terminate", "willTerminate", "exit"])
    }
}
