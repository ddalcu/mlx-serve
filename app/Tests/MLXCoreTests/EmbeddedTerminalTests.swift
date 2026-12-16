import XCTest
@testable import MLXCore

/// The embedded terminal's process side: a real child on a PTY, its output on the screen, its exit code.
final class EmbeddedTerminalTests: XCTestCase {

    /// One agent turn's diff or test output scrolls past a few hundred lines.
    @MainActor
    func testATerminalSessionKeepsTwentyThousandLinesOfScrollback() {
        let handle = EmbeddedTerminalView.Handle(executable: "/bin/cat", args: [], onExit: { _ in })
        defer { handle.terminate() }
        XCTAssertEqual(handle.scrollbackLines, 20_000)
    }

    func testTheOSC52ClipboardGateIsOffUnlessTheUserTurnedItOn() {
        let suite = "EmbeddedTerminalTests.clipboard"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        XCTAssertFalse(EmbeddedTerminalView.Handle.clipboardAllowed(defaults), "output alone — a sandbox guest's included — must not replace the host clipboard")
        defaults.set(true, forKey: InterfacePrefKey.terminalClipboard)
        XCTAssertTrue(EmbeddedTerminalView.Handle.clipboardAllowed(defaults))
        defaults.removePersistentDomain(forName: suite)
    }

    func testExitCodeIsDecodedFromTheRawWaitStatus() {
        XCTAssertEqual(EmbeddedTerminalView.exitCode(waitStatus: 256), 1)
        XCTAssertEqual(EmbeddedTerminalView.exitCode(waitStatus: 0), 0)
        XCTAssertEqual(EmbeddedTerminalView.exitCode(waitStatus: 15), 128 + 15, "killed by SIGTERM")
        XCTAssertNil(EmbeddedTerminalView.exitCode(waitStatus: nil))
    }

    @MainActor
    func testTheChildsOutputReachesTheScreenAndItsExitCodeTheCallback() {
        let exited = expectation(description: "exit")
        var code: Int32?
        let handle = EmbeddedTerminalView.Handle(executable: "/bin/sh", args: ["-c", "printf 'hello\\r\\nworld'; exit 3"]) {
            code = $0; exited.fulfill()
        }
        wait(for: [exited], timeout: 10)
        XCTAssertEqual(code, 3)
        XCTAssertTrue(handle.screen.text().hasPrefix("hello\nworld"), "the output printed just before the exit is not lost")
    }

    @MainActor
    func testTerminateEndsTheChildAsSigterm() {
        let exited = expectation(description: "exit")
        var code: Int32?
        let handle = EmbeddedTerminalView.Handle(executable: "/bin/sleep", args: ["30"]) { code = $0; exited.fulfill() }
        handle.terminate()
        wait(for: [exited], timeout: 10)
        XCTAssertEqual(code, 128 + SIGTERM)
    }

    @MainActor
    func testTypedInputReachesTheProgramAndItsEchoTheScreen() {
        let handle = EmbeddedTerminalView.Handle(executable: "/bin/cat", args: [], onExit: { _ in })
        defer { handle.terminate() }
        handle.terminalView.send(Array("ping\r".utf8))
        let deadline = Date().addingTimeInterval(10)
        while !handle.screen.text().contains("ping\nping"), Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.02))
        }
        XCTAssertTrue(handle.screen.text().hasPrefix("ping\nping"), "the tty echoes the line, then cat prints it: \(handle.screen.text())")
    }

    @MainActor
    func testTheChildRunsInAUTF8XtermEnvironment() {
        let exited = expectation(description: "exit")
        let handle = EmbeddedTerminalView.Handle(executable: "/bin/sh", args: ["-c", "printf '%s|%s' \"$TERM\" \"$COLORTERM\""]) { _ in exited.fulfill() }
        wait(for: [exited], timeout: 10)
        XCTAssertTrue(handle.screen.text().hasPrefix("xterm-256color|truecolor"))
    }
}
