import XCTest
import SwiftUI
import AVFoundation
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

    // MARK: - Drafts stay with their chat

    private func composer(in window: NSWindow) throws -> ComposerTextView {
        func find(_ view: NSView) -> ComposerTextView? {
            (view as? ComposerTextView) ?? view.subviews.lazy.compactMap { find($0) }.first
        }
        return try XCTUnwrap(window.contentView.flatMap(find))
    }

    private func open(_ id: UUID, _ appState: AppState) async throws {
        appState.showConversation()
        appState.activeChatId = id
        try await Task.sleep(nanoseconds: 700_000_000)
    }

    /// Two chats in the chat window, the first on screen.
    private func twoChats() async throws -> (AppState, a: UUID, b: UUID, NSWindow) {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [])
        let a = agentChat(appState, dir: dir, title: "A")
        let b = agentChat(appState, dir: dir, title: "B")
        let window = chatWindow(appState)
        try await open(a, appState)
        return (appState, a, b, window)
    }

    private func compose(_ text: String, in tv: NSTextView) {
        tv.setMarkedText(text, selectedRange: NSRange(location: (text as NSString).length, length: 0),
                         replacementRange: NSRange(location: NSNotFound, length: 0))
    }

    private func enter(_ text: String, in tv: NSTextView) {
        tv.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
    }

    func testAComposedStringStaysWithTheChatItWasTypedIn() async throws {
        for (other, focused) in [("b draft", true), ("", true), ("b draft", false)] {
            let (appState, a, b, window) = try await twoChats()
            defer { window.close() }
            appState.composerDrafts.stash(ComposerDraft(text: other), for: b)
            compose("にほん", in: try composer(in: window))
            if !focused { window.makeFirstResponder(nil) }

            try await open(b, appState)
            let tv = try composer(in: window)
            XCTAssertEqual(tv.string, other, "B's draft, focused: \(focused)")
            XCTAssertFalse(tv.hasMarkedText())
            try await open(a, appState)
            XCTAssertEqual(try composer(in: window).string, "にほん", "A keeps it, other: \(other)")
            XCTAssertEqual(appState.composerDrafts.draft(for: b).text, other)
        }
    }

    func testAComposedStringSurvivesASwitchToAChatWithNoComposer() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        appState.chatSessions[try XCTUnwrap(appState.chatSessions.firstIndex { $0.id == b })].isExternalBridge = true
        compose("にほん", in: try composer(in: window))
        try await open(b, appState)
        XCTAssertEqual(appState.composerDrafts.draft(for: a).text, "にほん")
        try await open(a, appState)
        XCTAssertEqual(try composer(in: window).string, "にほん")
    }

    func testLeavingForSettingsKeepsAComposedString() async throws {
        let (appState, a, _, window) = try await twoChats()
        defer { window.close() }
        compose("にほん", in: try composer(in: window))
        appState.showSettings()
        try await Task.sleep(nanoseconds: 700_000_000)
        XCTAssertEqual(appState.composerDrafts.draft(for: a).text, "にほん")
        try await open(a, appState)
        XCTAssertEqual(try composer(in: window).string, "にほん")
    }

    func testUndoDoesNotCarryIntoAnotherChatsDraft() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        appState.composerDrafts.stash(ComposerDraft(text: "b draft"), for: b)
        /// ⌘Z with the caret in the composer.
        func undo(_ tv: NSTextView) {
            XCTAssertTrue(window.makeFirstResponder(tv))
            _ = tv.tryToPerform(Selector(("undo:")), with: nil)
        }
        let elsewhere = try XCTUnwrap(window.undoManager)
        elsewhere.registerUndo(withTarget: window) { _ in }
        enter("from A", in: try composer(in: window))

        try await open(b, appState)
        let tv = try composer(in: window)
        undo(tv)
        XCTAssertEqual(tv.string, "b draft")
        XCTAssertTrue(elsewhere.canUndo, "only the composer's own history goes")

        try await open(a, appState)
        let back = try composer(in: window)
        enter(" again", in: back)
        undo(back)
        XCTAssertEqual(back.string, "from A", "undo still works in the chat being typed in")
    }

    /// An audio file long enough that the chat can change while it decodes.
    private func longRecording() throws -> URL {
        let url = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("\(UUID().uuidString).wav")
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44_100 * 120))
        buffer.frameLength = buffer.frameCapacity
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
        return url
    }

    /// Pastes a recording into the chat on screen and returns while it still decodes.
    private func pasteRecording(_ appState: AppState, _ window: NSWindow) throws {
        appState.server.modelInfo = APIClient.parseModelInfo(["id": "m", "capabilities": ["chat", "audio"]])
        let file = try longRecording()
        holdingOnClipboard(file) {
            NSApp.sendEvent(NSEvent.keyEvent(
                with: .keyDown, location: .zero, modifierFlags: .command,
                timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                context: nil, characters: "v", charactersIgnoringModifiers: "v", isARepeat: false, keyCode: 9)!)
        }
    }

    private func attached(_ appState: AppState, _ id: UUID) -> Int {
        appState.composerDrafts.draft(for: id).audio.count
    }

    func testAnAttachmentStillLoadingLandsInItsOwnChat() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        try await Task.sleep(nanoseconds: 300_000_000)
        try pasteRecording(appState, window)
        try await open(b, appState)
        try await Task.sleep(nanoseconds: 3_000_000_000)
        try await open(a, appState)
        XCTAssertEqual(attached(appState, b), 0, "B was given nothing")
        try await open(b, appState)
        XCTAssertEqual(attached(appState, a), 1)
    }

    func testAnAttachmentFinishingInSettingsIsKeptForItsChat() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        try pasteRecording(appState, window)
        appState.showSettings()
        try await Task.sleep(nanoseconds: 3_000_000_000)
        XCTAssertEqual(attached(appState, a), 1)
        try await open(a, appState)
        try await open(b, appState)
        XCTAssertEqual(attached(appState, a), 1)
    }

    func testAnAttachmentFinishingAfterAReturnShowsInTheNewComposer() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        try pasteRecording(appState, window)
        appState.showSettings()
        await Task.yield()
        window.contentView?.layoutSubtreeIfNeeded()
        appState.showConversation()
        window.contentView?.layoutSubtreeIfNeeded()
        try await Task.sleep(nanoseconds: 3_000_000_000)
        try await open(b, appState)
        XCTAssertEqual(attached(appState, a), 1)
    }

    func testAnAttachmentForADeletedChatIsDropped() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        try pasteRecording(appState, window)
        appState.activeChatId = b
        appState.deleteSessions([a])
        try await Task.sleep(nanoseconds: 3_000_000_000)
        XCTAssertEqual(attached(appState, a), 0)
        try await open(a, appState)
        try await open(b, appState)
        XCTAssertEqual(attached(appState, b), 0)
    }

    private func pressReturn(in tv: NSTextView) {
        tv.doCommand(by: #selector(NSResponder.insertNewline(_:)))
    }

    func testTheToolsQuestionDoesNotFollowToAnotherChat() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close(); appState.chatEngine.stop() }
        appState.serverOptions.toolsOnlyWhenAsked = false
        appState.composerDrafts.stash(ComposerDraft(text: "b draft"), for: b)
        appState.chatSessions[try XCTUnwrap(appState.chatSessions.firstIndex { $0.id == a })].mode = .chat
        try await open(b, appState)
        try await open(a, appState)

        let tv = try composer(in: window)
        enter("run the tests", in: tv)
        pressReturn(in: tv)
        try await waitUntil(10, "the question") { sheet(on: window) != nil }
        try await open(b, appState)
        XCTAssertNil(sheet(on: window), "it asks about A's message")
        XCTAssertEqual(try composer(in: window).string, "b draft")
    }

    func testANoteHandedToTheAgentIsNotKeptAsADraft() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [["content": "done", "delay": 8], ["content": "done"]])
        let a = agentChat(appState, dir: dir, title: "A")
        let b = agentChat(appState, dir: dir, title: "B")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }
        try await open(b, appState)
        let doc = PendingTextDoc(name: "n.txt", text: "x", kind: .text)
        appState.composerDrafts.stash(ComposerDraft(text: "also check the tests", docs: [doc]), for: a)
        try await open(a, appState)
        XCTAssertEqual(ComposerDrafts().draft(for: a).text, "also check the tests", "saved")

        try await regenerate(a, appState, window)
        pressReturn(in: try composer(in: window))
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(ComposerDrafts().draft(for: a).text, "", "a relaunch must not bring it back")
        XCTAssertEqual(appState.composerDrafts.draft(for: a).docs, [doc])
    }

    func testAWaitingNoteGoesIntoItsOwnChatAfterABusyOne() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [["content": "done", "delay": 8]])
        let a = agentChat(appState, dir: dir, title: "A")
        let b = agentChat(appState, dir: dir, title: "B")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }
        try await open(a, appState)
        appState.composerDrafts.stash(ComposerDraft(text: "b draft"), for: b)
        try await regenerate(a, appState, window)
        enter("a draft", in: try composer(in: window))
        appState.chatEngine.setSteeringNote("for b", for: b)

        XCTAssertEqual(appState.chatEngine.activeTurnSessionIds, [a], "A is still busy")
        try await open(b, appState)
        XCTAssertEqual(try composer(in: window).string, "for b\n\nb draft")
        XCTAssertEqual(appState.composerDrafts.draft(for: a).text, "a draft")
        try await open(a, appState)
        XCTAssertEqual(try composer(in: window).string, "a draft")
    }

    /// What closing the app's window does to its views: they disappear, keep their state, and come back.
    private func closedMeanwhile(_ window: NSWindow, _ body: () async throws -> Void) async throws {
        let host = window.contentViewController
        window.contentViewController = nil
        try await Task.sleep(nanoseconds: 500_000_000)
        try await body()
        window.contentViewController = host
        window.setContentSize(NSSize(width: 1160, height: 780))
        try await Task.sleep(nanoseconds: 700_000_000)
    }

    func testAnAttachmentFinishingWhileTheWindowIsClosedIsKeptForItsChat() async throws {
        for switching in [false, true] {
            let (appState, a, b, window) = try await twoChats()
            defer { window.close() }
            try pasteRecording(appState, window)
            try await closedMeanwhile(window) {
                try await Task.sleep(nanoseconds: 3_000_000_000)
                if switching { appState.activeChatId = b }
            }
            try await open(b, appState)
            XCTAssertEqual(attached(appState, a), 1, "another chat opened while closed: \(switching)")
        }
    }

    func testANoteWhoseReplyStopsWhileTheWindowIsClosedComesBack() async throws {
        let (dir, _) = try workspace()
        let appState = try windowApp(script: [["content": "done", "delay": 20]])
        let a = agentChat(appState, dir: dir, title: "A")
        let window = chatWindow(appState)
        defer { window.close(); appState.chatEngine.stop() }
        try await open(a, appState)
        try await regenerate(a, appState, window)
        appState.chatEngine.setSteeringNote("also check the tests", for: a)
        try await closedMeanwhile(window) { appState.chatEngine.stop(sessionId: a) }
        XCTAssertEqual(try composer(in: window).string, "also check the tests")
    }

    /// Drops a picture on the middle of the chat, the way a drag ends.
    private func dropPicture(on window: NSWindow) throws {
        let bitmap = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: 4, pixelsHigh: 4, bitsPerSample: 8, samplesPerPixel: 4,
            hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        let pasteboard = NSPasteboard(name: .init(UUID().uuidString))
        pasteboard.clearContents()
        pasteboard.setData(try XCTUnwrap(bitmap.representation(using: .png, properties: [:])), forType: .png)
        let drag = Drag(window, pasteboard, NSPoint(x: 700, y: 400))
        let content = try XCTUnwrap(window.contentView)
        func targets(_ view: NSView) -> [NSView] {
            view.subviews.flatMap(targets) + (view.registeredDraggedTypes.isEmpty ? [] : [view])
        }
        let target = try XCTUnwrap(targets(content).first {
            !($0 is NSTextView) && $0.bounds.contains($0.convert(drag.draggingLocation, from: nil))
                && $0.draggingEntered(drag) != []
        })
        XCTAssertTrue(target.prepareForDragOperation(drag) && target.performDragOperation(drag))
    }

    func testAPictureDroppedOnAChatReachedByASwitchIsThatChats() async throws {
        let (appState, a, b, window) = try await twoChats()
        defer { window.close() }
        try await open(b, appState)
        try dropPicture(on: window)
        try await Task.sleep(nanoseconds: 1_000_000_000)
        try await open(a, appState)
        XCTAssertEqual(appState.composerDrafts.draft(for: b).images.count, 1)
        XCTAssertTrue(appState.composerDrafts.draft(for: a).images.isEmpty)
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

private final class Drag: NSObject, NSDraggingInfo {
    let draggingDestinationWindow: NSWindow?
    let draggingPasteboard: NSPasteboard
    let draggingLocation: NSPoint

    init(_ window: NSWindow, _ pasteboard: NSPasteboard, _ location: NSPoint) {
        draggingDestinationWindow = window
        draggingPasteboard = pasteboard
        draggingLocation = location
    }

    var draggingSourceOperationMask: NSDragOperation { .copy }
    var draggedImageLocation: NSPoint { draggingLocation }
    var draggedImage: NSImage? { nil }
    var draggingSource: Any? { nil }
    var draggingSequenceNumber: Int { 1 }
    var draggingFormation: NSDraggingFormation = .default
    var animatesToDestination = false
    var numberOfValidItemsForDrop = 1
    var springLoadingHighlight: NSSpringLoadingHighlight { .none }
    func slideDraggedImage(to screenPoint: NSPoint) {}
    func enumerateDraggingItems(options: NSDraggingItemEnumerationOptions, for view: NSView?,
                                classes: [AnyClass],
                                searchOptions: [NSPasteboard.ReadingOptionKey: Any],
                                using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void) {}
    func resetSpringLoading() {}
}
