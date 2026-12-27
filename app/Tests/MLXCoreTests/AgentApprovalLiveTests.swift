import XCTest
import SwiftUI
@testable import MLXCore

/// Unattended runs and tool approvals through the real scheduler, turn engine
/// and chat window. Opt-in like the rest of `ToolsToggleLiveTests`.
extension ToolsToggleLiveTests {

    private static let marker = "TOPSECRET-7f3a"

    /// A folder outside any workspace, holding one file worth protecting.
    private func outsideFolder() throws -> String {
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("outside-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try Self.marker.write(toFile: dir + "/secret.txt", atomically: true, encoding: .utf8)
        return dir
    }

    private func app(port: UInt16) -> AppState {
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        return appState
    }

    private func exists(_ path: String) -> Bool { FileManager.default.fileExists(atPath: path) }

    // MARK: - Unattended runs stay in their folder

    /// Tool outputs of one scheduled run of `script` at `autonomy`.
    private func taskOutputs(_ autonomy: TaskAutonomy, script: [[String: Any]]) async throws -> [String] {
        let appState = app(port: try startServer(script: script + [["content": "done"]]))
        let task = ScheduledTask(title: "t", goal: "go", trigger: .interval(seconds: 86400),
                                 autonomy: autonomy, enabled: false)
        appState.taskScheduler.addTask(task)
        appState.taskScheduler.runNow(task)
        func run() -> TaskRun? { appState.taskScheduler.runs(for: task.id).first }
        try await waitUntil(30, "the run to finish") { run().map { $0.status != .running } ?? false }
        let finished = try XCTUnwrap(run())
        XCTAssertEqual(finished.status, .completed)
        return appState.taskScheduler.transcript(taskId: task.id, runId: finished.id)
            .filter { $0.toolCallId != nil }.map(\.content)
    }

    func testATaskCannotWriteOutsideItsFolderByChangingDirectory() async throws {
        for autonomy in [TaskAutonomy.workspace, .fullAuto] {
            let outside = try outsideFolder()
            let out = try await taskOutputs(autonomy, script: [
                ["tool": "cwd", "args": ["path": outside]],
                ["tool": "writeFile", "args": ["path": "pwned.txt", "content": "x"]],
            ])
            XCTAssertFalse(exists(outside + "/pwned.txt"), "\(autonomy): \(out)")
        }
    }

    func testAYoloTaskStillMovesAnywhere() async throws {
        let outside = try outsideFolder()
        _ = try await taskOutputs(.yolo, script: [
            ["tool": "cwd", "args": ["path": outside]],
            ["tool": "writeFile", "args": ["path": "made.txt", "content": "x"]],
        ])
        XCTAssertTrue(exists(outside + "/made.txt"))
    }

    func testAReadOnlyTaskCannotReadOutsideByChangingDirectory() async throws {
        let outside = try outsideFolder()
        let out = try await taskOutputs(.readOnly, script: [
            ["tool": "cwd", "args": ["path": outside]],
            ["tool": "readFile", "args": ["path": "secret.txt"]],
        ])
        XCTAssertFalse(out.joined().contains(Self.marker), "\(out)")
    }

    func testAReadOnlyTaskCannotBrowseAFileOutsideItsFolder() async throws {
        let file = try outsideFolder() + "/secret.txt"
        let out = try await taskOutputs(.readOnly, script: [
            ["tool": "browse", "args": ["action": "navigate", "url": "file://" + file]],
            ["tool": "browse", "args": ["action": "readText", "url": file]],
        ])
        XCTAssertFalse(out.joined().contains(Self.marker), "\(out)")
    }

    /// Tool outputs of one chat turn of `script`, run from `dir`.
    private func turnOutputs(dir: String, script: [[String: Any]],
                             config: (ResolvedAgentSettings) -> ChatTurnEngine.TurnConfig,
                             approval: @escaping (APIClient.ToolCall) async -> Bool) async throws -> [String] {
        let appState = app(port: try startServer(script: script + [["content": "done"]]))
        let id = makeSession(appState: appState, dir: dir)
        let resolved = AgentResolution.resolve(agent: nil, defaults: AppDefaultsSnapshot(
            toolsEnabled: true, mcpEnabled: false, thinkingEnabled: false,
            autoApprove: false, workingDirectory: dir))
        appState.chatEngine.runTurn(sessionId: id, userText: "go", images: nil, videos: nil, audio: nil,
                                    config: config(resolved), approval: approval)
        try await waitUntil(30, "the turn to end") { appState.chatEngine.activeTurnSessionIds.isEmpty }
        return toolOutputs(appState, id)
    }

    func testAQuickLauncherTurnStaysInItsFolder() async throws {
        let (dir, _) = try workspace()
        let outside = try outsideFolder()
        let out = try await turnOutputs(dir: dir, script: [
            ["tool": "browse", "args": ["action": "navigate", "url": outside + "/secret.txt"]],
            ["tool": "cwd", "args": ["path": outside]],
            ["tool": "readFile", "args": ["path": "secret.txt"]],
        ], config: { QuickLauncherLogic.turnConfig(resolved: $0) },
           approval: { QuickLauncherLogic.isToolApproved($0.name) })
        XCTAssertEqual(out.count, 3)
        XCTAssertFalse(out.joined().contains(Self.marker), "\(out)")
    }

    func testAnInteractiveChatStillGoesWhereTheUserLetsIt() async throws {
        let (dir, _) = try workspace()
        let outside = try outsideFolder()
        let out = try await turnOutputs(dir: dir, script: [
            ["tool": "browse", "args": ["action": "navigate", "url": outside + "/secret.txt"]],
            ["tool": "cwd", "args": ["path": outside]],
            ["tool": "readFile", "args": ["path": "secret.txt"]],
        ], config: { ChatTurnEngine.TurnConfig.from($0) }, approval: { _ in true })
        XCTAssertTrue(out.first?.contains(Self.marker) ?? false, "\(out)")
        XCTAssertTrue(out.last?.contains(Self.marker) ?? false, "\(out)")
    }
}
