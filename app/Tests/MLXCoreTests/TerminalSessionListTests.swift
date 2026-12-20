import XCTest
@testable import MLXCore

/// The sidebar's terminal rows — pure, no terminal, no VM. Several
/// pi/hermes/shell sessions run concurrently (each its own ssh into the shared
/// guest); this model owns ordering, stable display names and phases. Which
/// one is SHOWING is `ChatWorkspace.terminal(id)`, not this list.
final class TerminalSessionListTests: XCTestCase {

    private func list() -> TerminalSessionList { TerminalSessionList() }

    func testAddPreparingRecordsAgentAndWorkspace() {
        var m = list()
        let id = m.addPreparing(label: "pi", agentId: "pi", workspace: "/Users/x/proj")
        XCTAssertEqual(m.sessions.count, 1)
        XCTAssertEqual(m.sessions.first?.phase, .preparing)
        XCTAssertEqual(m.sessions.first?.agentId, "pi")
        XCTAssertEqual(m.sessions.first?.workspace, "/Users/x/proj")
        m.markLive(id)
        XCTAssertEqual(m.sessions.first?.phase, .live)
    }

    func testConcurrentSameAgentSessionsGetStableNumberedNames() {
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        let c = m.addPreparing(label: "hermes", agentId: "hermes", workspace: "/c")
        XCTAssertEqual(m.displayName(a), "pi")
        XCTAssertEqual(m.displayName(b), "pi 2")
        XCTAssertEqual(m.displayName(c), "hermes")
        // Names are assigned at creation and NEVER renumber — "pi 2" turning
        // into "pi" mid-session would gaslight the user about which is which.
        m.close(a)
        XCTAssertEqual(m.displayName(b), "pi 2")
        let d = m.addPreparing(label: "pi", agentId: "pi", workspace: "/d")
        XCTAssertEqual(m.displayName(d), "pi 3")
    }

    func testExitKeepsTheSessionWithAnHonestNotice() {
        var m = list()
        let id = m.addPreparing(label: "hermes", agentId: "hermes", workspace: "/a")
        m.markLive(id)
        m.markExited(id, exitCode: 7)
        XCTAssertEqual(m.sessions.count, 1, "an exited session stays until closed — its notice explains what happened")
        XCTAssertEqual(m.exitNotice(id), "hermes session ended (exit 7)")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markExited(b, exitCode: 0)
        XCTAssertEqual(m.exitNotice(b), "pi session ended")
        let c = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markExited(c, exitCode: nil)
        XCTAssertEqual(m.exitNotice(c), "pi 2 session ended")
    }

    func testCloseConfirmationOnlyWhenASessionWouldActuallyDie() {
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        XCTAssertTrue(m.closeNeedsConfirmation(a), "preparing: a session is being created — closing abandons it")
        m.markLive(a)
        XCTAssertTrue(m.closeNeedsConfirmation(a), "live: closing terminates the session")
        m.markExited(a, exitCode: 0)
        XCTAssertFalse(m.closeNeedsConfirmation(a), "exited: nothing to lose, no nag")
        XCTAssertFalse(m.closeNeedsConfirmation(UUID()))
    }

    func testCloseConfirmationOnlyForTheLastActiveSandboxSession() {
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        let h = m.addPreparing(label: "pi", agentId: nil, workspace: "/h", kind: .host)
        m.markLive(a); m.markLive(b); m.markLive(h)
        XCTAssertFalse(m.closeNeedsConfirmation(h), "host sessions have no VM to pause")
        XCTAssertFalse(m.closeNeedsConfirmation(a), "another sandbox tab still holds the VM")
        m.markExited(b, exitCode: 0)
        XCTAssertTrue(m.closeNeedsConfirmation(a), "last sandbox tab: offer Pause/End")
    }

    func testFailedSessionsCloseWithoutConfirmAndNeverCountAsActive() {
        // A preflight/boot failure is a ROW now (the message + fix sit inline
        // where the window's alert used to be). Nothing is running behind it.
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markFailed(a, message: "guest networking is off")
        XCTAssertEqual(m.sessions.first?.phase, .failed("guest networking is off"))
        XCTAssertFalse(m.closeNeedsConfirmation(a))
        XCTAssertNil(m.mostRecentActive(label: "pi"))
        XCTAssertNil(m.exitNotice(a))
        m.restart(a)
        XCTAssertEqual(m.sessions.first?.phase, .failed("guest networking is off"),
                       "a remount respawns living sessions only")
    }

    func testRetryTakesAFailedRowBackToPreparingAndNothingElse() {
        // "Start Server" / "Retry" on a failed row re-runs the launch IN PLACE:
        // same row, same name — never a second numbered row for the user's one
        // attempt. Living and exited rows are not retry targets.
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markFailed(a, message: "the server isn't running")
        m.retry(a)
        XCTAssertEqual(m.sessions.first?.phase, .preparing)
        XCTAssertEqual(m.displayName(a), "pi")
        m.markExited(a, exitCode: 0)
        m.retry(a)
        XCTAssertEqual(m.sessions.first?.phase, .exited(0))
    }

    func testMostRecentActiveFindsTheNewestLivingSessionOfAnAgent() {
        var m = list()
        XCTAssertNil(m.mostRecentActive(label: "pi"))
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markLive(a)
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        m.markLive(b)
        _ = m.addPreparing(label: "hermes", agentId: "hermes", workspace: "/c")
        XCTAssertEqual(m.mostRecentActive(label: "pi"), b, "newest living session wins")
        m.markExited(b, exitCode: 0)
        XCTAssertEqual(m.mostRecentActive(label: "pi"), a, "an exited session is not a focus target")
        m.markExited(a, exitCode: 0)
        XCTAssertNil(m.mostRecentActive(label: "pi"))
        let c = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        XCTAssertEqual(m.mostRecentActive(label: "pi"), c)
    }

    func testRestartKeepsIdentityAndReturnsToPreparing() {
        // A workspace remount (Settings pick under live sessions) restarts
        // each session IN PLACE: same row, same display name.
        var m = list()
        let pi = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markLive(pi)
        m.restart(pi)
        XCTAssertEqual(m.sessions.first?.phase, .preparing)
        XCTAssertEqual(m.displayName(pi), "pi", "restart must not renumber")
    }

    func testRestartLeavesExitedSessionsAlone() {
        var m = list()
        let pi = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.markLive(pi)
        m.markExited(pi, exitCode: 0)
        m.restart(pi)
        XCTAssertEqual(m.sessions.first?.phase, .exited(0))
    }

    func testCloseOfUnknownIdIsANoop() {
        var m = list()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        m.close(UUID())
        XCTAssertEqual(m.sessions.map(\.id), [a])
    }

    // MARK: - Source audit

    /// The whole reason terminals moved out of their window: dismantling the
    /// hosting view used to `terminate()` the ssh, so closing the chat window
    /// (or any re-layout that unmounted the view) killed a live TUI. The
    /// process is owned by `EmbeddedTerminalView.Handle`, which outlives the
    /// view; dismantle only un-parents the terminal.
    func testDismantlingTheTerminalHostNeverTerminatesTheProcess() {
        let src = SourceScan.source("Views/EmbeddedTerminalView.swift", from: #filePath)
        guard let body = SourceScan.declarationBody(from: "static func dismantleNSView", in: src) else {
            return XCTFail("EmbeddedTerminalView.dismantleNSView moved — re-anchor this scan")
        }
        XCTAssertFalse(body.contains("terminate("), """
            dismantleNSView must never terminate the terminal's process — the \
            view is re-parented across windows; the Handle owns the ssh.
            """)
    }
}

extension TerminalSessionListTests {
    func testAPerSessionThemeIsRememberedOnTheRow() {
        var m = TerminalSessionList()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        XCTAssertNil(m.session(a)?.themeId, "new rows follow the Settings default")
        m.setTheme(a, themeId: "dracula")
        XCTAssertEqual(m.session(a)?.themeId, "dracula")
        m.setTheme(a, themeId: nil)
        XCTAssertNil(m.session(a)?.themeId)
    }
}

extension TerminalSessionListTests {
    func testMovingATerminalToItsOwnWindowIsRememberedOnTheRow() {
        // "Move Tab to New Window": the row stays in the sidebar (it is still a
        // session) but points at the window; closing the window moves it back.
        var m = TerminalSessionList()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        XCTAssertFalse(m.session(a)?.isInOwnWindow ?? true)
        m.setInOwnWindow(a, true)
        XCTAssertTrue(m.session(a)?.isInOwnWindow ?? false)
        m.setInOwnWindow(a, false)
        XCTAssertFalse(m.session(a)?.isInOwnWindow ?? true)
    }
}

extension TerminalSessionListTests {
    func testRenameOverridesTheAutoNameAndBlankRestoresIt() {
        var m = TerminalSessionList()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        _ = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        m.rename(a, to: "  backend  ")
        XCTAssertEqual(m.displayName(a), "backend")
        XCTAssertEqual(m.exitNotice(a), nil)
        m.markExited(a, exitCode: 0)
        XCTAssertEqual(m.exitNotice(a), "backend session ended", "notices use the name on the row")
        m.rename(a, to: "   ")
        XCTAssertEqual(m.displayName(a), "pi", "blank = back to the numbered auto name")
    }
}

extension TerminalSessionListTests {
    func testRowsSurviveARestartSuspendedAndResuming() throws {
        var m = TerminalSessionList()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        let c = m.addPreparing(label: "Claude Code", agentId: "claude", workspace: "/c", kind: .host)
        m.markLive(a); m.markExited(b, exitCode: 0); m.markFailed(c, message: "x")
        m.rename(b, to: "backend")
        m.setTheme(a, themeId: "dracula")

        let stored = try JSONDecoder().decode([TerminalSessionList.Session].self, from: JSONEncoder().encode(m.sessions))
        var r = TerminalSessionList(restoring: stored)
        XCTAssertEqual(r.sessions.map(\.id), [a, b, c])
        XCTAssertEqual(r.sessions.map(\.displayName), ["pi", "backend", "Claude Code"])
        XCTAssertEqual(r.session(c)?.kind, .host)
        XCTAssertEqual(r.session(a)?.themeId, "dracula")
        // No process outlives a quit: every row waits to be opened, and closing one kills nothing.
        XCTAssertTrue(r.sessions.allSatisfy { $0.phase == .suspended && $0.resumes })
        XCTAssertFalse(r.closeNeedsConfirmation(a))
        r.retry(a)
        XCTAssertEqual(r.session(a)?.phase, .preparing, "opening a restored row starts it in place")
        let d = r.addPreparing(label: "pi", agentId: "pi", workspace: "/d")
        XCTAssertEqual(r.displayName(d), "pi 3", "numbering carries over")
    }
}

extension TerminalSessionListTests {
    /// The counter is not stored: the names on the rows are the record of what was used.
    func testNumberingIsReadBackFromTheNamesOnTheRows() {
        var m = TerminalSessionList()
        _ = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        let c = m.addPreparing(label: "pi", agentId: "pi", workspace: "/c")
        _ = m.addPreparing(label: "pi 2", agentId: nil, workspace: "/d", kind: .host)
        m.rename(b, to: "backend")
        m.close(c)

        let hermes = TerminalSessionList.Session(id: UUID(), label: "hermes", autoName: "hermes 5", agentId: "hermes",
                                                 workspace: "/h", createdAt: Date(), phase: .suspended)
        var r = TerminalSessionList(restoring: m.sessions + [hermes])
        let e = r.addPreparing(label: "pi", agentId: "pi", workspace: "/e")
        let f = r.addPreparing(label: "pi 2", agentId: nil, workspace: "/f")
        let g = r.addPreparing(label: "hermes", agentId: "hermes", workspace: "/g")
        XCTAssertEqual(r.displayName(e), "pi 3", "a renamed row still holds its number; a closed one gives its number back")
        XCTAssertEqual(r.displayName(f), "pi 2 2", "a label is counted by its own names only")
        XCTAssertEqual(r.displayName(g), "hermes 6", "the number on the row, not a count of rows")
    }

    func testARowCarriesItsPlaceInTheSidebar() {
        var m = TerminalSessionList()
        let a = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a")
        let b = m.addPreparing(label: "pi", agentId: "pi", workspace: "/b")
        let group = UUID()
        m.setPlacements([a: .init(group: group, position: 2), UUID(): .init(group: nil, position: 0)])
        XCTAssertEqual(m.session(a)?.groupId, group)
        XCTAssertEqual(m.session(a)?.position, 2)
        XCTAssertNil(m.session(b)?.groupId)
        XCTAssertNil(m.session(b)?.position)
    }

    func testSuspendMovesActiveSessionToSuspendedWithResumeAndTracksActiveSandboxCount() {
        var m = TerminalSessionList()
        let sb = m.addPreparing(label: "pi", agentId: "pi", workspace: "/a", kind: .sandbox)
        let host = m.addPreparing(label: "claude", agentId: "claude", workspace: "/b", kind: .host)
        m.markLive(sb)
        m.markLive(host)
        m.setInOwnWindow(sb, true)
        XCTAssertTrue(m.hasActiveSandboxSession)

        XCTAssertTrue(m.suspend(sb))
        XCTAssertEqual(m.session(sb)?.phase, .suspended)
        XCTAssertEqual(m.session(sb)?.resumes, true)
        XCTAssertEqual(m.session(sb)?.isInOwnWindow, false)
        XCTAssertFalse(m.closeNeedsConfirmation(sb))
        XCTAssertFalse(m.hasActiveSandboxSession, "host sessions do not keep the VM alive")
        XCTAssertFalse(m.suspend(sb), "already suspended")

        // Resuming starts in place back to .preparing.
        XCTAssertTrue(m.retry(sb))
        XCTAssertEqual(m.session(sb)?.phase, .preparing)
        XCTAssertTrue(m.hasActiveSandboxSession)

        // Preparing sessions cannot be suspended (avoids racing bootLock / launch).
        XCTAssertEqual(m.session(sb)?.canSuspend, false)
        XCTAssertFalse(m.suspend(sb))
        XCTAssertEqual(m.session(sb)?.phase, .preparing)

        // Exited/failed sessions cannot be suspended.
        m.markExited(host, exitCode: 0)
        XCTAssertFalse(m.suspend(host))
    }

    func testSuspendedPopOutPaneDismissesInsteadOfResuming() {
        // Paused in this run -> dismiss the pop-out window.
        XCTAssertEqual(TerminalPane.suspendedAction(isPopOut: true, pausedByUser: true, isInOwnWindow: false), .dismiss)
        // Relaunch with a restored pop-out window (pausedByUser is false) -> resume.
        XCTAssertEqual(TerminalPane.suspendedAction(isPopOut: true, pausedByUser: false, isInOwnWindow: false), .resume)
        // User moved a paused row to a new window (isInOwnWindow set true) -> resume.
        XCTAssertEqual(TerminalPane.suspendedAction(isPopOut: true, pausedByUser: true, isInOwnWindow: true), .resume)
        // Opening a paused row inside the chat window -> resume.
        XCTAssertEqual(TerminalPane.suspendedAction(isPopOut: false, pausedByUser: true, isInOwnWindow: false), .resume)
    }
}
