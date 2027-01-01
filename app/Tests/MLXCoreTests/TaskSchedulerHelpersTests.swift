import XCTest
@testable import MLXCore

/// Pure helpers on TaskScheduler. The full headless-run flow needs a live server
/// (covered by manual e2e + the Phase 3 fake-engine integration test); these pin
/// the small, server-free seams.
final class TaskSchedulerHelpersTests: XCTestCase {

    func testDeriveTitleUsesFirstLineAndTrims() {
        XCTAssertEqual(TaskScheduler.deriveTitle(from: "Check HN\nand email me"), "Check HN")
        XCTAssertEqual(TaskScheduler.deriveTitle(from: "   spaced out   "), "spaced out")
        XCTAssertEqual(TaskScheduler.deriveTitle(from: ""), "Untitled task")
    }

    func testDeriveTitleTruncatesLongGoal() {
        let long = String(repeating: "x", count: 80)
        let title = TaskScheduler.deriveTitle(from: long)
        XCTAssertTrue(title.hasSuffix("…"))
        XCTAssertLessThanOrEqual(title.count, 49)
    }

    func testEveryAutonomyLevelGetsARealWorkingDirectory() {
        // The old contract passed nil for yolo ("unconfined") — file tools now
        // REQUIRE a working directory in every mode, so yolo anchors at the
        // user's default agent workspace (approval stays unrestricted; the
        // per-run folder still confines the other levels).
        let taskId = UUID(), runId = UUID()
        XCTAssertEqual(TaskScheduler.workDir(for: .yolo, taskId: taskId, runId: runId),
                       ChatSession.defaultWorkingDirectory)
        for level in [TaskAutonomy.readOnly, .workspace, .fullAuto] {
            XCTAssertEqual(TaskScheduler.workDir(for: level, taskId: taskId, runId: runId),
                           TaskPaths.runDir(taskId, runId),
                           "\(level) must confine to the per-run folder")
        }
    }

    func testLastAssistantTextPicksLatestNonEmpty() {
        let msgs = [
            ChatMessage(role: .user, content: "do it"),
            ChatMessage(role: .assistant, content: "first"),
            ChatMessage(role: .assistant, content: "   "),     // empty/whitespace skipped
        ]
        XCTAssertEqual(TaskScheduler.lastAssistantText(msgs), "first")
    }

    func testLastAssistantTextNilWhenNoAssistant() {
        XCTAssertNil(TaskScheduler.lastAssistantText([ChatMessage(role: .user, content: "hi")]))
    }

    // MARK: - Full vs. capped result text

    func testFullLastAssistantTextIsNotTruncatedButTimelineRowIs() {
        let long = String(repeating: "y", count: 1000)
        let msgs = [ChatMessage(role: .user, content: "go"),
                    ChatMessage(role: .assistant, content: long)]
        // The Telegram/export path gets the whole answer…
        XCTAssertEqual(TaskScheduler.fullLastAssistantText(msgs)?.count, 1000)
        // …while the in-app timeline row stays capped at 280.
        XCTAssertEqual(TaskScheduler.lastAssistantText(msgs)?.count, 280)
    }

    func testFullLastAssistantTextNilWhenNoAssistant() {
        XCTAssertNil(TaskScheduler.fullLastAssistantText([ChatMessage(role: .user, content: "hi")]))
    }

    // MARK: - Run outcome

    private let goal = ChatMessage(role: .user, content: "go")

    private func toolResult(_ content: String) -> ChatMessage {
        var message = ChatMessage(role: .system, content: content)
        message.toolCallId = "call-1"
        message.toolName = "readFile"
        return message
    }

    func testRunEndingOnAnErrorFails() {
        var failure = ChatMessage(role: .assistant, content: "")
        failure.errorNotice = ChatErrorNotice(kind: .generic, message: "HTTP 500: boom")
        let failed = TaskScheduler.outcome(of: [goal, failure])
        XCTAssertEqual(failed.status, .failed)
        XCTAssertEqual(failed.summary, "HTTP 500: boom")
    }

    func testRunThatRecoveredFromAFailedToolCompletes() {
        let recovered = TaskScheduler.outcome(of: [
            goal, toolResult("Error: no such file"), ChatMessage(role: .assistant, content: "done")])
        XCTAssertEqual(recovered.status, .completed)
        XCTAssertEqual(recovered.summary, "done")
    }

    func testAnAnswerQuotingAGiveUpMessageCompletes() {
        for answer in ["The log says: couldn't generate a response. Restarting fixes it.",
                       "It printed \"(Agent stopped after 150 tool call rounds)\" and quit."] {
            let outcome = TaskScheduler.outcome(of: [goal, ChatMessage(role: .assistant, content: answer)])
            XCTAssertEqual(outcome.status, .completed, answer)
        }
    }

    /// A give-up row is a failure because the loop marked it, not because of
    /// its words — the model can write those very words as its answer.
    private static let giveUpRows: [(AgentGiveUp, String)] = [
        (.noResponse, ChatTurnEngine.noResponseText),
        (.stuck, ChatTurnEngine.stuckText),
        (.roundLimit, ChatTurnEngine.roundLimitText),
    ]

    func testAnAnswerWithTheExactWordsOfAGiveUpMessageCompletes() {
        for (_, text) in Self.giveUpRows {
            let outcome = TaskScheduler.outcome(of: [goal, ChatMessage(role: .assistant, content: text)])
            XCTAssertEqual(outcome.status, .completed, text)
            XCTAssertEqual(outcome.summary, text)
        }
    }

    func testRunTheEngineGaveUpOnFails() {
        for (reason, text) in Self.giveUpRows {
            var row = ChatMessage(role: .assistant, content: text)
            row.agentGiveUp = reason
            let outcome = TaskScheduler.outcome(of: [goal, row])
            XCTAssertEqual(outcome.status, .failed, text)
            XCTAssertEqual(outcome.summary, text)
        }
    }

    func testRunCutByARepetitionLoopFails() {
        var looped = ChatMessage(role: .assistant, content: "again again again")
        looped.truncationNotice = TruncationNotice.Notice(cause: .repetitionLoop, maxTokens: 16)
        let outcome = TaskScheduler.outcome(of: [goal, looped])
        XCTAssertEqual(outcome.status, .failed)
        XCTAssertEqual(outcome.summary, "Stopped because the model kept repeating itself.")

        looped.truncationNotice = TruncationNotice.Notice(cause: .maxTokens, maxTokens: 16)
        XCTAssertEqual(TaskScheduler.outcome(of: [goal, looped]).status, .completed)
    }

    func testRunEndingOnABlankReplyFails() {
        for content in ["", "  \n", "<pad><pad>"] {
            let outcome = TaskScheduler.outcome(of: [goal, ChatMessage(role: .assistant, content: content)])
            XCTAssertEqual(outcome.status, .failed, content)
            XCTAssertEqual(outcome.summary, "Run ended before the model answered.", content)
        }
    }

    func testRunEndingOnGeneratedMediaCompletes() {
        var picture = ChatMessage(role: .assistant, content: "")
        picture.media = [ChatMediaRef(kind: .image, path: "/tmp/a.png", prompt: "a cat")]
        XCTAssertEqual(TaskScheduler.outcome(of: [goal, toolResult("[image generated]"), picture]).status, .completed)
    }

    func testRunEndingOnAToolResultFails() {
        let outcome = TaskScheduler.outcome(of: [goal, toolResult("file contents")])
        XCTAssertEqual(outcome.status, .failed)
        XCTAssertEqual(outcome.summary, "Run ended before the model answered.")
    }

    func testAFailedRunReportsWhyToTelegram() {
        let outcome = TaskScheduler.outcome(of: [goal, toolResult("file contents")])
        let text = TelegramBridge.taskResultText(title: "Digest", completed: outcome.status == .completed,
                                                 body: outcome.summary)
        XCTAssertEqual(text, "⚠️ Task “Digest” failed\n\nRun ended before the model answered.")
    }

    func testRunWithNoOutputAtAllFails() {
        let empty = TaskScheduler.outcome(of: [])
        XCTAssertEqual(empty.status, .failed)
        XCTAssertEqual(empty.summary, "Run produced no output.")
    }

    func testRunWithOnlyTheUserGoalFails() {
        let outcome = TaskScheduler.outcome(of: [goal])
        XCTAssertEqual(outcome.status, .failed)
        XCTAssertEqual(outcome.summary, "Run ended before the model answered.")
    }

    // MARK: - Stale-run reconciliation (startup heal)

    func testReconcileStaleRunsFailsOrphanedRunningRuns() {
        let now = Date()
        let tid = UUID()
        let running = TaskRun(taskId: tid, status: .running)
        let needs = TaskRun(taskId: tid, status: .needsApproval)
        let done = TaskRun(taskId: tid, status: .completed, summary: "ok")
        let swept = TaskScheduler.reconcileStaleRuns([running, needs, done], now: now)

        XCTAssertEqual(swept[0].status, .failed, "an interrupted .running run heals to .failed")
        XCTAssertNotNil(swept[0].finishedAt)
        XCTAssertNotNil(swept[0].summary)
        XCTAssertEqual(swept[1].status, .needsApproval, "a paused run is durable, not stale")
        XCTAssertEqual(swept[2].status, .completed, "terminal runs are untouched")
        XCTAssertEqual(swept[2].summary, "ok")
    }

    // MARK: - Clear-finished partition

    func testClearFinishedRemovesTerminalButKeepsActiveAndLive() {
        let tid = UUID()
        let active = TaskRun(taskId: tid, status: .completed)   // currently active → keep
        let done = TaskRun(taskId: tid, status: .completed)
        let failed = TaskRun(taskId: tid, status: .failed)
        let cancelled = TaskRun(taskId: tid, status: .cancelled)
        let needs = TaskRun(taskId: tid, status: .needsApproval)
        let running = TaskRun(taskId: tid, status: .running)
        let (keep, removed) = TaskScheduler.runsAfterClearingFinished(
            [active, done, failed, cancelled, needs, running], activeRunId: active.id)

        XCTAssertEqual(Set(removed.map(\.id)), Set([done.id, failed.id, cancelled.id]))
        XCTAssertEqual(Set(keep.map(\.id)), Set([active.id, needs.id, running.id]))
    }

    func testRunStatusIsTerminal() {
        XCTAssertTrue(RunStatus.completed.isTerminal)
        XCTAssertTrue(RunStatus.failed.isTerminal)
        XCTAssertTrue(RunStatus.cancelled.isTerminal)
        XCTAssertFalse(RunStatus.running.isTerminal)
        XCTAssertFalse(RunStatus.needsApproval.isTerminal)
        XCTAssertFalse(RunStatus.scheduled.isTerminal)
    }
}
