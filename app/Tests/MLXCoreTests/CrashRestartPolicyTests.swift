import XCTest
@testable import MLXCore

/// A serving server that exits is relaunched after 1-16 s, five times; a failed load, an OOM or the setting off alert.
final class CrashRestartPolicyTests: XCTestCase {

    private func crash(_ policy: inout CrashRestartPolicy, enabled: Bool = true, wasRunning: Bool = true,
                       log: String = "segfault", uptime: TimeInterval = 5) -> CrashRestartPolicy.Decision {
        policy.onExit(enabled: enabled, wasRunning: wasRunning, log: log, uptime: uptime)
    }

    func testOffNeverRestarts() {
        var policy = CrashRestartPolicy()
        XCTAssertEqual(crash(&policy, enabled: false), .giveUp)
    }

    func testBackoffIsOneTwoFourEightSixteenThenGiveUp() {
        var policy = CrashRestartPolicy()
        let decisions = (0..<6).map { _ in crash(&policy) }
        XCTAssertEqual(decisions, [
            .restart(after: 1, attempt: 1), .restart(after: 2, attempt: 2), .restart(after: 4, attempt: 3),
            .restart(after: 8, attempt: 4), .restart(after: 16, attempt: 5), .giveUp,
        ])
        XCTAssertEqual(crash(&policy), .restart(after: 1, attempt: 1), "giving up ends the streak")
    }

    func testTwoMinutesUpResetsTheStreak() {
        var policy = CrashRestartPolicy()
        _ = crash(&policy)
        _ = crash(&policy)
        XCTAssertEqual(crash(&policy, uptime: 119), .restart(after: 4, attempt: 3))
        XCTAssertEqual(crash(&policy, uptime: 120), .restart(after: 1, attempt: 1))
    }

    func testFailedStartNeverRestarts() {
        var policy = CrashRestartPolicy()
        _ = crash(&policy)
        XCTAssertEqual(crash(&policy, wasRunning: false), .giveUp, "a load that failed fails again")
        XCTAssertEqual(crash(&policy), .restart(after: 1, attempt: 1))
    }

    func testMemoryFailureNeverRestarts() {
        var policy = CrashRestartPolicy()
        XCTAssertEqual(crash(&policy, log: "[METAL] Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"),
                       .giveUp)
        XCTAssertEqual(crash(&policy, log: "Insufficient memory to load model: needs 40 GB"), .giveUp)
    }

    func testManualStartResetsTheStreak() {
        var policy = CrashRestartPolicy()
        _ = crash(&policy)
        _ = crash(&policy)
        policy.reset()
        XCTAssertEqual(crash(&policy), .restart(after: 1, attempt: 1))
    }
}

/// A crash while serving schedules a relaunch without the alert, and Stop cancels it.
@MainActor
final class ServerCrashRestartTests: XCTestCase {

    private func crashedServer(restartOn: Bool) -> ServerManager {
        let server = ServerManager()
        server.restartOnCrash = { restartOn }
        server.status = .running
        server.handleTermination(exitCode: 9)
        return server
    }

    func testACrashWhileServingSchedulesARestartWithoutTheAlert() {
        let server = crashedServer(restartOn: true)
        XCTAssertTrue(server.restartPending)
        XCTAssertEqual(server.status, .error("Restarting after a crash"))
        XCTAssertTrue(server.lastError.contains("1 of 5"), server.lastError)
        server.stop()
    }

    func testStopCancelsAPendingRestart() {
        let server = crashedServer(restartOn: true)
        server.stop()
        XCTAssertFalse(server.restartPending)
        XCTAssertEqual(server.status, .stopped)
    }

    func testRestartOnCrashIsAppOnly() throws {
        var on = ServerOptions()
        on.restartOnCrash = true
        XCTAssertFalse(ServerOptions().restartOnCrash, "off by default")
        XCTAssertTrue(on.serverLaunchEquals(ServerOptions()), "toggling it must never ask for a server restart")
        XCTAssertEqual(on.toCLIArgs(modelDirs: []), ServerOptions().toCLIArgs(modelDirs: []))
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(on))
        XCTAssertTrue(decoded.restartOnCrash)
    }
}
