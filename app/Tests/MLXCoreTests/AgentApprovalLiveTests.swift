import Combine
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
           approval: { QuickLauncherLogic.isToolApproved($0.name, arguments: $0.arguments) })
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

    // MARK: - Deleting a task ends its runs

    private func addTask(_ appState: AppState, autonomy: TaskAutonomy = .yolo,
                         modelPath: String? = nil, deleteAfterRun: Bool = false) -> ScheduledTask {
        let task = ScheduledTask(title: "t-\(UUID().uuidString)", goal: "go", trigger: .interval(seconds: 86400),
                                 autonomy: autonomy, modelPath: modelPath, enabled: false,
                                 deleteAfterRun: deleteAfterRun)
        appState.taskScheduler.addTask(task)
        return task
    }

    private func status(_ appState: AppState, _ task: ScheduledTask) -> RunStatus? {
        appState.taskScheduler.runs(for: task.id).first?.status
    }

    /// Long enough for anything the deleted task left behind to run.
    private func assertGone(_ appState: AppState, _ task: ScheduledTask, after seconds: Double = 4,
                            file: StaticString = #filePath, line: UInt = #line) async throws {
        try await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
        XCTAssertFalse(exists(TaskPaths.taskDir(task.id)), "the folder came back", file: file, line: line)
        XCTAssertNil(appState.taskScheduler.activeRun, file: file, line: line)
        XCTAssertFalse(appState.chatSessions.contains { $0.title == "Task: \(task.title)" },
                       "the run's session stayed", file: file, line: line)
    }

    /// A workspace task stopped at the approval prompt for the first scripted call.
    private func pausedTask(_ appState: AppState) async throws -> (ScheduledTask, UUID) {
        let task = addTask(appState, autonomy: .workspace)
        appState.taskScheduler.runNow(task)
        try await waitUntil(30, "the approval pause") { status(appState, task) == .needsApproval }
        return (task, try XCTUnwrap(appState.taskScheduler.runs(for: task.id).first).id)
    }

    func testDeletingARunningTaskStopsIt() async throws {
        let made = try outsideFolder() + "/made.txt"
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(made)'"], "delay": 2], ["content": "done"],
        ]))
        let task = addTask(appState)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the request") { requestCount() == 1 }
        appState.taskScheduler.deleteTask(task.id)
        try await assertGone(appState, task)
        XCTAssertFalse(exists(made), "the deleted task's call ran")
        XCTAssertEqual(requestCount(), 1)
    }

    func testDeletingATaskDropsItsQueuedRunAndLeavesTheOthers() async throws {
        let appState = app(port: try startServer(script: [["content": "done", "delay": 2]]))
        let first = addTask(appState), second = addTask(appState)
        appState.taskScheduler.runNow(first)
        appState.taskScheduler.runNow(second)
        try await waitUntil(20, "the first request") { requestCount() == 1 }
        appState.taskScheduler.deleteTask(second.id)
        try await waitUntil(20, "the first run") { status(appState, first) == .completed }
        try await assertGone(appState, second)
        XCTAssertEqual(requestCount(), 1, "the dropped run reached the model")
    }

    func testDeletingATaskWhileItsModelLoadsNeverStartsTheRun() async throws {
        let appState = app(port: try startServer(script: [["content": "done"]]))
        let task = addTask(appState, modelPath: "/models/pinned")
        appState.taskScheduler.runNow(task)
        try await Task.sleep(nanoseconds: 500_000_000)   // the fake takes 2 s to load
        appState.taskScheduler.deleteTask(task.id)
        try await assertGone(appState, task)
        XCTAssertEqual(requestCount(), 0)
    }

    func testDeletingAPausedTaskLeavesNothingToApprove() async throws {
        let made = try outsideFolder() + "/made.txt"
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(made)'"]], ["content": "done"],
        ]))
        let (task, run) = try await pausedTask(appState)
        appState.taskScheduler.deleteTask(task.id)
        appState.taskScheduler.resume(runId: run, approved: true)
        try await assertGone(appState, task, after: 2)
        XCTAssertFalse(exists(made))
        XCTAssertEqual(requestCount(), 1)
    }

    /// An approved call queued behind a chat reply, then `change` before its turn comes.
    private func approveBehindAChat(_ change: (TaskScheduler, UUID, UUID) -> Void)
        async throws -> (AppState, ScheduledTask, made: String) {
        let (dir, _) = try workspace()
        let made = try outsideFolder() + "/made.txt"
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(made)'"]],
            ["content": "chat reply", "delay": 2],
            ["content": "done"],
        ]))
        let (task, run) = try await pausedTask(appState)
        let resolved = AgentResolution.resolve(agent: nil, defaults: AppDefaultsSnapshot(
            toolsEnabled: false, mcpEnabled: false, thinkingEnabled: false,
            autoApprove: false, workingDirectory: dir))
        appState.chatEngine.runTurn(sessionId: makeSession(appState: appState, dir: dir), userText: "hi",
                                    images: nil, videos: nil, audio: nil,
                                    config: ChatTurnEngine.TurnConfig.from(resolved), approval: { _ in true })
        appState.taskScheduler.resume(runId: run, approved: true)
        change(appState.taskScheduler, task.id, run)
        try await waitUntil(20, "the chat reply") { appState.chatEngine.activeTurnSessionIds.isEmpty }
        try await Task.sleep(nanoseconds: 2_000_000_000)
        XCTAssertFalse(exists(made), "the approved call ran")
        XCTAssertEqual(requestCount(), 2)
        return (appState, task, made)
    }

    func testDeletingATaskDropsItsApprovedCallWaitingBehindAChat() async throws {
        let (appState, task, _) = try await approveBehindAChat { scheduler, task, _ in scheduler.deleteTask(task) }
        try await assertGone(appState, task, after: 0)
    }

    func testDeletingARunDropsItsApprovedCallWaitingBehindAChat() async throws {
        let (appState, task, _) = try await approveBehindAChat { $0.deleteRun(taskId: $1, runId: $2) }
        XCTAssertEqual(appState.taskScheduler.runs(for: task.id), [], "the run came back")
    }

    func testStoppingARunDropsItsApprovedCallWaitingBehindAChat() async throws {
        let (appState, task, _) = try await approveBehindAChat { $0.cancelRun(taskId: $1, runId: $2) }
        XCTAssertEqual(status(appState, task), .cancelled)
    }

    func testStoppingAFreshRunWhileItsModelLoadsNeverStartsIt() async throws {
        let appState = app(port: try startServer(script: [["content": "done"]]))
        appState.server.currentModelPath = "/models/other"
        let task = addTask(appState, modelPath: "/models/pinned")
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the run") { appState.taskScheduler.runs(for: task.id).first != nil }
        let run = try XCTUnwrap(appState.taskScheduler.runs(for: task.id).first).id
        try await Task.sleep(nanoseconds: 500_000_000)   // the fake takes 2 s to load
        XCTAssertEqual(status(appState, task), .running)
        appState.taskScheduler.cancelRun(taskId: task.id, runId: run)
        try await waitUntil(20, "the run to be cancelled") { status(appState, task) == .cancelled }
        try await Task.sleep(nanoseconds: 2_500_000_000)   // past the load
        XCTAssertEqual(requestCount(), 0, "the cancelled run reached the model")
        XCTAssertNil(appState.taskScheduler.activeRun)
    }

    func testStoppingARunWhileItsModelLoadsNeverRunsTheApprovedCall() async throws {
        let made = try outsideFolder() + "/made.txt"
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(made)'"]], ["content": "done"],
        ]))
        let task = addTask(appState, autonomy: .workspace, modelPath: "/models/pinned")
        appState.taskScheduler.runNow(task)
        try await waitUntil(30, "the approval pause") { status(appState, task) == .needsApproval }
        let run = try XCTUnwrap(appState.taskScheduler.runs(for: task.id).first).id
        appState.server.currentModelPath = "/models/other"
        appState.taskScheduler.resume(runId: run, approved: true)
        try await Task.sleep(nanoseconds: 500_000_000)   // the fake takes 2 s to load
        XCTAssertEqual(status(appState, task), .running)
        appState.taskScheduler.cancelRun(taskId: task.id, runId: run)
        try await waitUntil(20, "the run to be cancelled") { status(appState, task) == .cancelled }
        XCTAssertFalse(exists(made), "the approved call ran")
        XCTAssertEqual(requestCount(), 1)
    }

    func testStoppingAResumedRunWhoseModelLoadFailsCancelsIt() async throws {
        let made = try outsideFolder() + "/made.txt"
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(made)'"]], ["content": "done"],
        ]))
        let (task, run) = try await pausedTask(appState)
        appState.server.status = .stopped
        appState.selectedModelPath = ""
        let stopOnStart = appState.taskScheduler.$runsByTask.sink { runs in
            if runs[task.id]?.contains(where: { $0.id == run && $0.status == .running }) == true {
                appState.taskScheduler.cancelRun(taskId: task.id, runId: run)
            }
        }
        defer { stopOnStart.cancel() }
        appState.taskScheduler.resume(runId: run, approved: true)
        try await waitUntil(20, "the resumed run to finish") { status(appState, task)?.isTerminal == true }
        XCTAssertEqual(status(appState, task), .cancelled)
    }

    func testApprovingTwiceRunsTheCallOnce() async throws {
        let outside = try outsideFolder()
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "echo x >> '\(outside)/first'"]],
            ["tool": "shell", "args": ["command": "echo x >> '\(outside)/second'"]],
            ["content": "done"],
        ]))
        let (task, run) = try await pausedTask(appState)
        appState.taskScheduler.resume(runId: run, approved: true)
        appState.taskScheduler.resume(runId: run, approved: true)
        try await waitUntil(20, "the second pause") { requestCount() == 2 && status(appState, task) == .needsApproval }
        try await Task.sleep(nanoseconds: 2_000_000_000)
        XCTAssertEqual(try String(contentsOfFile: outside + "/first", encoding: .utf8), "x\n")
        XCTAssertEqual(requestCount(), 2)
        appState.taskScheduler.resume(runId: run, approved: true)
        try await waitUntil(20, "the run to finish") { status(appState, task) == .completed }
        XCTAssertEqual(try String(contentsOfFile: outside + "/second", encoding: .utf8), "x\n")
    }

    func testDeletingATaskKillsTheApprovedCallItIsRunning() async throws {
        let outside = try outsideFolder()
        let appState = app(port: try startServer(script: [
            ["tool": "shell", "args": ["command": "touch '\(outside)/started'; sleep 3; touch '\(outside)/made'"]],
            ["content": "done"],
        ]))
        let (task, run) = try await pausedTask(appState)
        appState.taskScheduler.resume(runId: run, approved: true)
        try await waitUntil(20, "the approved call") { exists(outside + "/started") }
        appState.taskScheduler.deleteTask(task.id)
        try await assertGone(appState, task, after: 5)
        XCTAssertFalse(exists(outside + "/made"), "the call outlived its task")
        XCTAssertEqual(requestCount(), 1)
    }

    func testAOneShotTaskStillDeletesItselfAfterItsRun() async throws {
        let appState = app(port: try startServer(script: [["content": "done"]]))
        let task = addTask(appState, deleteAfterRun: true)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the task to remove itself") {
            !appState.taskScheduler.tasks.contains { $0.id == task.id }
        }
        try await assertGone(appState, task, after: 1)
        XCTAssertEqual(requestCount(), 1)
    }

    // MARK: - Deleting a task stops the commands it left running

    private var serverInBackground: [String: Any] {
        ["tool": "shell", "args": ["command": "sleep 60", "run_in_background": "true"]]
    }
    private var serverWithAmpersand: [String: Any] { ["tool": "shell", "args": ["command": "sleep 60 &"]] }

    private func backgroundPid(_ appState: AppState) async throws -> Int32 {
        try await waitUntil(20, "the background command") { !appState.processRegistry.processes.isEmpty }
        return try XCTUnwrap(appState.processRegistry.processes.first).pid
    }

    private func isRunning(_ pid: Int32) -> Bool { Darwin.kill(pid, 0) == 0 }

    func testDeletingARunningTaskStopsItsBackgroundCommand() async throws {
        let appState = app(port: try startServer(script: [serverInBackground, ["content": "done", "delay": 3]]))
        defer { appState.processRegistry.killAll() }
        let task = addTask(appState)
        appState.taskScheduler.runNow(task)
        let pid = try await backgroundPid(appState)
        try await waitUntil(20, "the next request") { requestCount() == 2 }
        appState.taskScheduler.deleteTask(task.id)
        try await waitUntil(10, "the command to die") { !isRunning(pid) }
        try await assertGone(appState, task, after: 1)
    }

    func testDeletingARunningTaskLeavesItsSandboxedCommandAlone() async throws {
        let appState = app(port: try startServer(script: [["content": "done", "delay": 3]]))
        let task = addTask(appState)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the run's session") {
            requestCount() == 1 && appState.chatSessions.contains { $0.title == "Task: \(task.title)" }
        }
        let sessionId = try XCTUnwrap(appState.chatSessions.first { $0.title == "Task: \(task.title)" }).id
        let registry = appState.processRegistry
        let host = registry.start(command: "sleep 30", workingDirectory: nil, sessionId: sessionId)
        defer { registry.kill(handle: host.handle) }
        let guest = registry.registerSandboxed(
            command: "python3 -m http.server", guestPID: 4242,
            logPath: NSTemporaryDirectory() + "mlx-bg-\(UUID().uuidString).log", sessionId: sessionId)
        appState.taskScheduler.deleteTask(task.id)
        try await waitUntil(20, "the deleted run's session") {
            !appState.chatSessions.contains { $0.id == sessionId }
        }
        XCTAssertFalse(registry.isAlive(handle: host.handle))
        XCTAssertTrue(registry.isAlive(handle: guest.handle),
                      "discard killed a sandboxed process it does not own")
    }

    func testDeletingATaskStopsAFinishedRunsBackgroundCommand() async throws {
        let appState = app(port: try startServer(script: [serverWithAmpersand, ["content": "done"]]))
        defer { appState.processRegistry.killAll() }
        let task = addTask(appState)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the run to finish") { status(appState, task) == .completed }
        let pid = try await backgroundPid(appState)
        XCTAssertTrue(isRunning(pid), "finishing a run leaves its command up")
        appState.taskScheduler.deleteTask(task.id)
        try await waitUntil(10, "the command to die") { !isRunning(pid) }
    }

    func testDeletingATaskStopsABackgroundCommandYouApproved() async throws {
        let appState = app(port: try startServer(script: [serverWithAmpersand, ["content": "done"]]))
        defer { appState.processRegistry.killAll() }
        let (task, run) = try await pausedTask(appState)
        appState.taskScheduler.resume(runId: run, approved: true)
        let pid = try await backgroundPid(appState)
        try await waitUntil(20, "the run to finish") { status(appState, task) == .completed }
        XCTAssertTrue(isRunning(pid), "finishing a run leaves its command up")
        appState.taskScheduler.deleteTask(task.id)
        try await waitUntil(10, "the command to die") { !isRunning(pid) }
    }

    func testStoppingARunKillsTheApprovedForegroundCommand() async throws {
        let outside = try outsideFolder()
        let shellPidPath = outside + "/shell-pid"
        let commandPidPath = outside + "/command-pid"
        let finishedPath = outside + "/finished"
        let appState = app(port: try startServer(script: [[
            "tool": "shell",
            "args": ["command": "echo $$ > '\(shellPidPath)'; sleep 30 & echo $! > '\(commandPidPath)'; wait; touch '\(finishedPath)'"]
        ], ["content": "this model turn must not happen"]]))
        let (task, run) = try await pausedTask(appState)
        appState.taskScheduler.resume(runId: run, approved: true)
        try await waitUntil(10, "the approved command") { exists(commandPidPath) }
        let shellPid = try XCTUnwrap(Int32(try String(contentsOfFile: shellPidPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)))
        let commandPid = try XCTUnwrap(Int32(try String(contentsOfFile: commandPidPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)))
        defer { ProcessRegistry.terminateTree(leader: shellPid) }

        XCTAssertTrue(isRunning(commandPid), "the approved command was not running")
        appState.taskScheduler.cancelRun(taskId: task.id, runId: run)
        try await waitUntil(5, "the run to be cancelled") { status(appState, task) == .cancelled }
        try await waitUntil(5, "the approved command to stop") { !isRunning(commandPid) }
        XCTAssertFalse(exists(finishedPath), "the approved command continued after Stop")
        XCTAssertEqual(requestCount(), 1, "stopping the run requested another model turn")
    }

    func testDeletingAPausedTaskStopsItsBackgroundCommand() async throws {
        let outside = try outsideFolder()
        let appState = app(port: try startServer(script: [
            serverInBackground, ["tool": "writeFile", "args": ["path": outside + "/x", "content": "x"]],
        ]))
        defer { appState.processRegistry.killAll() }
        let task = addTask(appState, autonomy: .fullAuto)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the approval pause") { status(appState, task) == .needsApproval }
        let pid = try await backgroundPid(appState)
        XCTAssertTrue(isRunning(pid))
        appState.taskScheduler.deleteTask(task.id)
        try await waitUntil(10, "the command to die") { !isRunning(pid) }
    }

    func testAOneShotTasksBackgroundCommandOutlivesIt() async throws {
        let appState = app(port: try startServer(script: [serverInBackground, ["content": "done"]]))
        defer { appState.processRegistry.killAll() }
        let task = addTask(appState, deleteAfterRun: true)
        appState.taskScheduler.runNow(task)
        try await waitUntil(20, "the task to remove itself") {
            !appState.taskScheduler.tasks.contains { $0.id == task.id }
        }
        let pid = try await backgroundPid(appState)
        try await Task.sleep(nanoseconds: 1_000_000_000)
        XCTAssertTrue(isRunning(pid))
    }

    // MARK: - Approvals in the chat window

    /// An app whose window has nothing to gate on: one chat model on disk.
    private func windowApp(script: [[String: Any]]) throws -> AppState {
        let model = NSHomeDirectory() + "/.mlx-serve/models/fake/model"
        try FileManager.default.createDirectory(atPath: model, withIntermediateDirectories: true)
        try #"{"model_type":"llama"}"#.write(toFile: model + "/config.json", atomically: true, encoding: .utf8)
        try Data(count: 2 << 20).write(to: URL(fileURLWithPath: model + "/model.safetensors"))
        return app(port: try startServer(script: script))
    }

    private func agentChat(_ appState: AppState, dir: String, title: String) -> UUID {
        var s = ChatSession(title: title)
        s.mode = .agent
        s.workingDirectory = dir
        s.messages = [ChatMessage(role: .user, content: "go")]
        appState.chatSessions.append(s)
        return s.id
    }

    /// The chat window's root view with the objects its scene injects.
    private func chatWindow(_ a: AppState) -> NSWindow {
        _ = NSApplication.shared
        let root = ChatView()
            .environmentObject(a).environmentObject(HFSearchService()).environmentObject(a.downloads)
            .environmentObject(a.imageGen).environmentObject(a.videoGen).environmentObject(a.audioGen)
            .environmentObject(a.musicGen).environmentObject(a.soundGen).environmentObject(a.model3dGen)
            .environmentObject(a.taskScheduler).environmentObject(a.terminals).environmentObject(a.agents)
            .environmentObject(a.server).environmentObject(a.toolExecutor).environmentObject(a.agentMemory)
            .environmentObject(a.mcpManager).environmentObject(a.chatEngine).environmentObject(a.voice)
            .environmentObject(a.processRegistry)
        let window = NSWindow(contentViewController: NSHostingController(rootView: root))
        window.isReleasedWhenClosed = false
        window.setContentSize(NSSize(width: 1160, height: 780))
        window.makeKeyAndOrderFront(nil)
        return window
    }

    private func key(_ characters: String, _ code: UInt16, _ flags: NSEvent.ModifierFlags, in window: NSWindow) {
        let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags,
                                     timestamp: ProcessInfo.processInfo.systemUptime,
                                     windowNumber: window.windowNumber, context: nil,
                                     characters: characters, charactersIgnoringModifiers: characters,
                                     isARepeat: false, keyCode: code)!
        _ = window.performKeyEquivalent(with: event)
    }

    /// ⌘R on `session`: a turn the view itself starts, so its own approval gate runs.
    private func regenerate(_ session: UUID, _ appState: AppState, _ window: NSWindow) async throws {
        appState.activeChatId = session
        try await Task.sleep(nanoseconds: 700_000_000)
        let before = requestCount()
        key("r", 15, .command, in: window)
        try await waitUntil(10, "the model request") { requestCount() > before }
    }

    /// SwiftUI hosts a sheet in a window of its own, which `attachedSheet` misses.
    private func sheet(on window: NSWindow) -> NSWindow? {
        NSApp.windows.first { $0.isSheet && $0.isVisible && $0.sheetParent === window }
    }

    /// Return is Allow; "Allow all tools" is the middle one of the three buttons.
    private func answer(_ window: NSWindow, allowAll: Bool = false) async throws {
        let shown = try XCTUnwrap(sheet(on: window))
        try await Task.sleep(nanoseconds: 500_000_000)
        if allowAll {
            let buttons = (shown.contentView?.subviews ?? []).filter { "\(type(of: $0))" == "KeyViewProxy" }
                .sorted { $0.frame.minX < $1.frame.minX }
            let button = try XCTUnwrap(buttons.count == 3 ? buttons[1] : nil, "\(buttons.count) buttons")
            let middle = button.convert(NSPoint(x: button.bounds.midX, y: button.bounds.midY), to: nil)
            for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                shown.sendEvent(NSEvent.mouseEvent(
                    with: type, location: middle, modifierFlags: [],
                    timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: shown.windowNumber,
                    context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!)
            }
        } else {
            key("\r", 36, [], in: shown)
        }
    }

    func testAToolCallStillAsksAfterTheChatLeavesTheScreen() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [
            ["tool": "shell", "args": ["command": "touch made.txt"], "delay": 2],
            ["content": "done"],
        ])
        let id = agentChat(appState, dir: dir, title: "A")
        let window = chatWindow(appState)
        defer { window.close() }

        try await regenerate(id, appState, window)
        appState.showSettings()
        try await waitUntil(12, "the approval sheet") { sheet(on: window) != nil }
        guard sheet(on: window) != nil else { return appState.chatEngine.stop() }
        try await answer(window)
        try await waitUntil(12, "the turn to end") { appState.chatEngine.activeTurnSessionIds.isEmpty }
        XCTAssertTrue(exists(dir + "/made.txt"))
    }

    func testStoppingATurnTakesItsQuestionDown() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [["tool": "shell", "args": ["command": "touch made.txt"]]])
        let id = agentChat(appState, dir: dir, title: "A")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }

        try await regenerate(id, appState, window)
        try await waitUntil(12, "the approval sheet") { sheet(on: window) != nil }
        appState.chatEngine.stop(sessionId: id)
        try await waitUntil(12, "the sheet to close") { sheet(on: window) == nil }
        XCTAssertTrue(appState.chatEngine.approvals.pending.isEmpty)
        XCTAssertFalse(exists(dir + "/made.txt"))
    }

    func testASecondChatsApprovalDoesNotReplaceTheFirst() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [
            ["tool": "shell", "args": ["command": "touch a.txt"], "delay": 4],
            ["tool": "shell", "args": ["command": "touch b.txt"], "delay": 4],
            ["content": "done"],
        ])
        let a = agentChat(appState, dir: dir, title: "A")
        let b = agentChat(appState, dir: dir, title: "B")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }

        try await regenerate(a, appState, window)
        try await regenerate(b, appState, window)
        try await waitUntil(12, "both calls to be waiting") {
            [a, b].allSatisfy { id in
                appState.chatSessions.first { $0.id == id }?.messages.contains { $0.isAgentSummary } ?? false
            }
        }
        // A started first, so it asks first; B's request then takes over the sheet.
        for made in ["/a.txt", "/b.txt"] {
            try await waitUntil(12, "an approval sheet") { sheet(on: window) != nil }
            guard sheet(on: window) != nil else { break }
            try await answer(window)
            try await waitUntil(12, made) { exists(dir + made) }
        }
        try await waitUntil(12, "both turns to end") { appState.chatEngine.activeTurnSessionIds.isEmpty }
        XCTAssertTrue(exists(dir + "/a.txt"), "the first chat's call")
        XCTAssertTrue(exists(dir + "/b.txt"), "the second chat's call")
    }

    func testAllowAllGrantsTheAskingChatNotTheVisibleOne() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [
            ["tool": "shell", "args": ["command": "touch a.txt"], "delay": 2], ["content": "done"],
            ["tool": "shell", "args": ["command": "touch b.txt"]], ["content": "done"],
            ["tool": "shell", "args": ["command": "touch c.txt"]], ["content": "done"],
        ])
        let a = agentChat(appState, dir: dir, title: "A")
        let b = agentChat(appState, dir: dir, title: "B")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }
        func idle() -> Bool { appState.chatEngine.activeTurnSessionIds.isEmpty }

        try await regenerate(a, appState, window)
        appState.activeChatId = b   // the user is looking at B when A asks
        try await waitUntil(12, "A's approval") { sheet(on: window) != nil }
        try await answer(window, allowAll: true)
        try await waitUntil(12, "A's turn") { idle() }

        try await regenerate(b, appState, window)
        try await waitUntil(12, "B's approval or turn end") { sheet(on: window) != nil || idle() }
        XCTAssertNotNil(sheet(on: window), "B was never granted anything")
        XCTAssertFalse(exists(dir + "/b.txt"), "B's call ran unasked")
        if sheet(on: window) != nil { try await answer(window) }
        try await waitUntil(12, "B's turn") { idle() }

        try await regenerate(a, appState, window)
        try await waitUntil(12, "A's turn") { idle() || sheet(on: window) != nil }
        XCTAssertNil(sheet(on: window), "A was granted all tools")
        XCTAssertTrue(exists(dir + "/c.txt"))
    }

    // MARK: - Keys act on what is on screen

    /// Shows `first`, then `second`: the views are reused, so `second` is what
    /// a key must act on.
    private func show(_ first: ChatWorkspace, then second: ChatWorkspace, chats: [UUID] = [],
                      in appState: AppState) async throws {
        for (i, workspace) in [first, second].enumerated() {
            if i < chats.count { appState.activeChatId = chats[i] }
            appState.chatWorkspace = workspace
            try await Task.sleep(nanoseconds: 700_000_000)
        }
    }

    func testRegenerateActsOnTheChatOnScreen() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [["content": "again", "delay": 3]])
        let ids = ["A", "B"].map { agentChat(appState, dir: dir, title: $0) }
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }

        try await show(.conversation, then: .conversation, chats: ids, in: appState)
        key("r", 15, .command, in: window)
        try await waitUntil(10, "the turn") { !appState.chatEngine.activeTurnSessionIds.isEmpty }
        XCTAssertEqual(appState.chatEngine.activeTurnSessionIds, [ids[1]])
    }

    func testPastingAFolderAttachesItToTheChatOnScreen() async throws {
        let (dir, _) = try workspace()
        let folder = URL(fileURLWithPath: try outsideFolder())
        let appState = try windowApp(script: [])
        let ids = ["A", "B"].map { agentChat(appState, dir: dir, title: $0) }
        let window = chatWindow(appState)
        defer { window.close() }

        try await show(.conversation, then: .conversation, chats: ids, in: appState)
        holdingOnClipboard(folder) {
            // The paste monitor sees events the application dispatches, not the window.
            NSApp.sendEvent(NSEvent.keyEvent(
                with: .keyDown, location: .zero, modifierFlags: .command,
                timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                context: nil, characters: "v", charactersIgnoringModifiers: "v", isARepeat: false, keyCode: 9)!)
        }
        XCTAssertEqual(appState.chatSessions.filter { $0.attachedFolderPath != nil }.map(\.title), ["B"])
    }

    /// Runs `body` with `url` as the clipboard. Stands in for it: the real one is
    /// the user's, and a headless session has none.
    private func holdingOnClipboard(_ url: URL, _ body: () -> Void) {
        let general = class_getClassMethod(NSPasteboard.self, NSSelectorFromString("generalPasteboard"))!
        let clipboard = Clipboard(url)
        let stub: @convention(block) (AnyObject) -> AnyObject = { _ in clipboard }
        let real = method_setImplementation(general, imp_implementationWithBlock(stub))
        defer { method_setImplementation(general, real) }
        body()
    }

    func testReturnRetriesTheTerminalOnScreen() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [])
        let cli = try XCTUnwrap(CLILauncher.cli(id: "claude"))
        appState.server.status = .stopped   // both rows fail and offer Start Server
        let ids = [0, 1].map { _ in appState.terminals.startHost(cli: cli, workspace: dir) }
        let window = chatWindow(appState)
        defer { window.close(); ids.forEach { appState.closeTerminal($0) } }

        try await show(.terminal(ids[0]), then: .terminal(ids[1]), in: appState)
        appState.server.status = .running
        key("\r", 36, [], in: window)
        // Read before the retry task runs; closing the rows keeps it from launching.
        let retried = ids.filter { appState.terminals.sessions.session($0)?.phase == .preparing }
        ids.forEach { appState.closeTerminal($0) }
        XCTAssertEqual(retried, [ids[1]])
    }
}

private final class Clipboard: NSObject {
    let url: URL
    init(_ url: URL) { self.url = url }
    @objc(readObjectsForClasses:options:)
    func readObjects(classes: NSArray, options: NSDictionary?) -> NSArray? { [url as NSURL] }
}
