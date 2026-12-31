import XCTest
@testable import MLXCore

@MainActor
func waitUntil(_ timeout: TimeInterval, _ what: String,
               _ condition: () -> Bool) async throws {
    let deadline = Date().addingTimeInterval(timeout)
    while !condition() {
        if Date() > deadline { XCTFail("timed out waiting for \(what)"); return }
        try await Task.sleep(nanoseconds: 50_000_000)
    }
}

/// The Tools switch and Stop through the REAL turn engine, against a scripted
/// OpenAI-compatible server. Opt-in (`MLX_SERVE_LIVE_TOOLS_GATE=1`) and only
/// under a redirected home (`CFFIXED_USER_HOME`), because `AppState` reads and
/// writes `~/.mlx-serve` and the user defaults. Run the built bundle directly
/// (SwiftPM itself stalls under a redirected home):
/// `swift build --build-tests && MLX_SERVE_LIVE_TOOLS_GATE=1 CFFIXED_USER_HOME=$(mktemp -d)
///  xcrun xctest -XCTest MLXCoreTests.ToolsToggleLiveTests .build/out/Products/Debug/MLXCoreTests.xctest`
@MainActor
final class ToolsToggleLiveTests: XCTestCase {

    private var server: Process?
    private var requestLog = ""

    override func setUp() async throws {
        guard ProcessInfo.processInfo.environment["MLX_SERVE_LIVE_TOOLS_GATE"] == "1" else {
            throw XCTSkip("set MLX_SERVE_LIVE_TOOLS_GATE=1 and CFFIXED_USER_HOME to run")
        }
        guard let pw = getpwuid(getuid()),
              NSHomeDirectory() != String(cString: pw.pointee.pw_dir) else {
            throw XCTSkip("needs CFFIXED_USER_HOME: AppState must not touch the real home")
        }
        _ = NSApplication.shared   // AppState's launch wiring reads NSApp
    }

    override func tearDown() async throws {
        server?.terminate()
        server = nil
    }

    // MARK: - Harness

    /// Replies in order: `["tool": name, "args": [...], "delay": s]` or `["content": text]`.
    func startServer(script: [[String: Any]]) throws -> UInt16 {
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("fake-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let scriptPath = (dir as NSString).appendingPathComponent("script.json")
        requestLog = (dir as NSString).appendingPathComponent("requests.jsonl")
        try JSONSerialization.data(withJSONObject: script).write(to: URL(fileURLWithPath: scriptPath))

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = ["python3", "-u", "-c", Self.fakeServer, scriptPath, requestLog]
        let out = Pipe()
        p.standardOutput = out
        try p.run()
        server?.terminate()   // a test that starts twice owns only the last
        server = p
        let line = String(data: out.fileHandleForReading.availableData, encoding: .utf8) ?? ""
        return try XCTUnwrap(UInt16(line.trimmingCharacters(in: .whitespacesAndNewlines)), "fake server port: \(line)")
    }

    /// Tool names each request offered the model, in request order.
    private func offeredTools() throws -> [[String]] {
        let text = try String(contentsOfFile: requestLog, encoding: .utf8)
        return text.split(separator: "\n").map { line in
            let body = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any] ?? [:]
            let tools = body["tools"] as? [[String: Any]] ?? []
            return tools.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
        }
    }

    func makeSession(appState: AppState, dir: String) -> UUID {
        var s = ChatSession(title: "tools gate")
        s.workingDirectory = dir
        appState.chatSessions.append(s)
        return s.id
    }

    private func config(tools: Bool, mcp: Bool, dir: String) -> ChatTurnEngine.TurnConfig {
        ChatTurnEngine.TurnConfig.from(AgentResolution.resolve(agent: nil, defaults: AppDefaultsSnapshot(
            toolsEnabled: tools, mcpEnabled: mcp, thinkingEnabled: false,
            autoApprove: false, workingDirectory: dir)))
    }

    func toolOutputs(_ appState: AppState, _ id: UUID) -> [String] {
        let msgs = appState.chatSessions.first { $0.id == id }?.messages ?? []
        return msgs.filter { $0.toolCallId != nil }.map(\.content)
    }

    func workspace() throws -> (dir: String, victim: String) {
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("ws-\(UUID().uuidString)")
        let victim = (dir as NSString).appendingPathComponent("test-folder")
        try FileManager.default.createDirectory(atPath: victim, withIntermediateDirectories: true)
        return (dir, victim)
    }

    // MARK: - Cases

    func testToolsOffWithMcpOnRefusesTheShellCall() async throws {
        let (dir, victim) = try workspace()
        let port = try startServer(script: [
            ["tool": "shell", "args": ["command": "rm -rf test-folder"]],
            ["content": "done"],
        ])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)

        appState.chatEngine.runTurn(sessionId: id, userText: "delete test-folder",
                                    images: nil, videos: nil, audio: nil,
                                    config: config(tools: false, mcp: true, dir: dir),
                                    approval: { _ in true })
        try await waitUntil(20, "the turn to end") { appState.chatEngine.activeTurnSessionIds.isEmpty }

        XCTAssertTrue(FileManager.default.fileExists(atPath: victim), "the folder must survive")
        XCTAssertTrue(toolOutputs(appState, id).contains { $0.contains("was not run") },
                      "\(toolOutputs(appState, id))")
        let offered = try offeredTools()
        XCTAssertEqual(offered.count, 2)
        XCTAssertFalse(offered.joined().contains("shell"), "no request offered shell: \(offered)")
    }

    func testToolsOffMidTurnRefusesTheNextCallAndTheResumedTurn() async throws {
        let (dir, victim) = try workspace()
        let first = (dir as NSString).appendingPathComponent("first.txt")
        let port = try startServer(script: [
            ["tool": "shell", "args": ["command": "touch first.txt"]],
            ["tool": "shell", "args": ["command": "rm -rf test-folder"], "delay": 2],
            ["content": "ok", "delay": 2],
            ["content": "resumed"],
        ])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)
        let engine = appState.chatEngine

        engine.runTurn(sessionId: id, userText: "make a file then delete test-folder",
                       images: nil, videos: nil, audio: nil,
                       config: config(tools: true, mcp: false, dir: dir),
                       approval: { _ in true })
        try await waitUntil(20, "the first shell call") { FileManager.default.fileExists(atPath: first) }

        // The user flips Tools off while round 2 streams…
        engine.revokeTools(sessionId: id)
        try await waitUntil(20, "the refused call") {
            toolOutputs(appState, id).contains { $0.contains("was not run") }
        }
        // …and types a note while the final answer streams, so it resumes a new turn.
        engine.setSteeringNote("anything else?", for: id)

        try await waitUntil(30, "the resumed turn") {
            engine.activeTurnSessionIds.isEmpty
                && (appState.chatSessions.first { $0.id == id }?.messages.contains { $0.content == "resumed" } ?? false)
        }

        XCTAssertTrue(FileManager.default.fileExists(atPath: victim), "the folder must survive")
        XCTAssertTrue(toolOutputs(appState, id).contains { $0.contains("was not run") },
                      "\(toolOutputs(appState, id))")
        let offered = try offeredTools()
        guard offered.count == 4 else { return XCTFail("expected 4 requests: \(offered)") }
        XCTAssertTrue(offered[0].contains("shell"), "Tools were on for round 1")
        XCTAssertFalse(offered[2].contains("shell"), "round 3 offers no built-ins: \(offered[2])")
        XCTAssertTrue(offered[3].isEmpty, "the resumed turn runs with Tools off: \(offered[3])")
    }

    /// A quit or a crash between rounds keeps the calls already made: what they changed stays changed.
    func testAToolRoundIsOnDiskBeforeTheNextReply() async throws {
        let (dir, _) = try workspace()
        let port = try startServer(script: [
            ["tool": "shell", "args": ["command": "echo round-one"]],
            ["content": "done", "delay": 3],
        ])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)

        appState.chatEngine.runTurn(sessionId: id, userText: "say round-one", images: nil, videos: nil, audio: nil,
                                    config: config(tools: true, mcp: false, dir: dir), approval: { _ in true })
        try await waitUntil(20, "the second request") { requestCount() == 2 }

        let disk = try ChatStore(path: ChatStore.defaultPath, legacyHistoryPath: nil, legacySidebar: nil).load()
        let saved = disk.first { $0.id == id }?.messages ?? []
        XCTAssertTrue(saved.contains { $0.toolCallId != nil && $0.content.contains("round-one") },
                      "\(saved.map(\.content))")
        appState.chatEngine.stop(sessionId: id)
    }

    // MARK: - Stop

    private func messages(_ appState: AppState, _ id: UUID) -> [ChatMessage] {
        appState.chatSessions.first { $0.id == id }?.messages ?? []
    }

    func requestCount() -> Int {
        ((try? String(contentsOfFile: requestLog, encoding: .utf8)) ?? "").split(separator: "\n").count
    }

    /// Stopped while the reply streams: the chat stays exactly as Stop left it.
    func testAStopMidStreamWritesNothingMore() async throws {
        let (dir, _) = try workspace()
        let port = try startServer(script: [["content": "too late", "delay": 2]])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)

        appState.chatEngine.runTurn(sessionId: id, userText: "hello", images: nil, videos: nil, audio: nil,
                                    config: config(tools: true, mcp: false, dir: dir), approval: { _ in true })
        try await waitUntil(20, "the request") { requestCount() == 1 }
        appState.chatEngine.stop(sessionId: id)
        let stopped = messages(appState, id)

        try await Task.sleep(nanoseconds: 3_000_000_000)
        XCTAssertEqual(messages(appState, id), stopped)
        XCTAssertEqual(requestCount(), 1, "no retry after Stop")
    }

    /// The reply indicator shows the moment a tool turn starts (before MCP
    /// servers connect and the request is built), and the placeholder behind it
    /// never reaches the transcript or the model.
    func testTheReplyIndicatorShowsAtOnceAndLeavesNoTrace() async throws {
        let (dir, _) = try workspace()
        let port = try startServer(script: [["content": "ready", "delay": 1]])
        // One MCP server that takes 2 s to give up: the turn waits on it, and
        // its startup warning has to land ABOVE the indicator.
        let mcpDir = (NSHomeDirectory() as NSString).appendingPathComponent(".mlx-serve")
        try FileManager.default.createDirectory(atPath: mcpDir, withIntermediateDirectories: true)
        let mcpPath = (mcpDir as NSString).appendingPathComponent("mcp.json")
        try #"{"mcpServers":{"slow":{"command":"/bin/sleep","args":["2"]}}}"#
            .write(toFile: mcpPath, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(atPath: mcpPath) }
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)
        func last() -> ChatMessage? { appState.chatSessions.first { $0.id == id }?.messages.last }

        appState.chatEngine.runTurn(sessionId: id, userText: "hello", images: nil, videos: nil, audio: nil,
                                    config: config(tools: true, mcp: true, dir: dir), approval: { _ in true })
        try await Task.sleep(nanoseconds: 500_000_000)   // MCP is still starting
        XCTAssertEqual(last()?.role, .assistant)
        XCTAssertEqual(last()?.isStreaming, true, "the indicator is up while MCP starts")
        XCTAssertEqual(requestCount(), 0, "and before the request")

        try await waitUntil(20, "the reply") { last()?.content == "ready" }
        let msgs = appState.chatSessions.first { $0.id == id }?.messages ?? []
        let assistants = msgs.filter { $0.role == .assistant }
        XCTAssertEqual(assistants.count, 2, "the startup warning and the reply, no leftover placeholder")
        XCTAssertTrue(assistants.first?.content.contains("MCP startup issues") == true, "warning above the reply")
        XCTAssertFalse(msgs.contains { $0.role == .assistant && $0.content.isEmpty }, "no empty message left")
        let body = try String(contentsOfFile: requestLog, encoding: .utf8)
        let req = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(body.split(separator: "\n")[0].utf8)) as? [String: Any])
        let sent = req["messages"] as? [[String: Any]] ?? []
        XCTAssertFalse(sent.contains { ($0["role"] as? String) == "assistant" && (($0["content"] as? String) ?? "").isEmpty },
                       "the placeholder is not sent")
    }

    /// A call the approval lets through only after Stop is not run, and nothing is written.
    func testACallApprovedAfterStopNeverRuns() async throws {
        let (dir, _) = try workspace()
        let late = (dir as NSString).appendingPathComponent("late.txt")
        let port = try startServer(script: [["tool": "shell", "args": ["command": "touch late.txt"]], ["content": "done"]])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)
        var asked = false

        appState.chatEngine.runTurn(sessionId: id, userText: "touch it", images: nil, videos: nil, audio: nil,
                                    config: config(tools: true, mcp: false, dir: dir), approval: { _ in
            asked = true
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            return true
        })
        try await waitUntil(20, "the approval") { asked }
        appState.chatEngine.stop(sessionId: id)
        let stopped = messages(appState, id)

        try await Task.sleep(nanoseconds: 2_000_000_000)
        XCTAssertFalse(FileManager.default.fileExists(atPath: late), "the call ran after Stop")
        XCTAssertEqual(messages(appState, id), stopped)
    }

    /// The issue's case: a slow tool returns after Stop, while the next turn has already answered.
    func testAStoppedTurnsLateToolResultNeverLandsInTheNextTurn() async throws {
        let (dir, _) = try workspace()
        let port = try startServer(script: [
            ["tool": "shell", "args": ["command": "sleep 3; echo late-result"]],
            ["content": "fresh answer"],
        ])
        let appState = AppState(startServerAtLaunch: false)
        appState.server.port = port
        appState.server.status = .running   // the fake answers in its place
        let id = makeSession(appState: appState, dir: dir)
        let engine = appState.chatEngine
        let tools = config(tools: true, mcp: false, dir: dir)

        engine.runTurn(sessionId: id, userText: "run it", images: nil, videos: nil, audio: nil,
                       config: tools, approval: { _ in true })
        try await waitUntil(20, "the tool call") { messages(appState, id).contains { $0.isAgentSummary } }
        engine.stop(sessionId: id)
        engine.runTurn(sessionId: id, userText: "again", images: nil, videos: nil, audio: nil,
                       config: tools, approval: { _ in true })
        try await waitUntil(20, "the next turn") { engine.activeTurnSessionIds.isEmpty && requestCount() == 2 }

        try await Task.sleep(nanoseconds: 4_000_000_000)   // past the stopped call's 3 s
        let after = messages(appState, id)
        XCTAssertEqual(toolOutputs(appState, id), [], "the stopped call's result landed")
        XCTAssertEqual(after.last?.content, "fresh answer")
        XCTAssertFalse(after.contains { $0.isStreaming })
    }

    // MARK: - Fake server

    private static let fakeServer = #"""
import json, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
script = json.load(open(sys.argv[1])); log = sys.argv[2]; state = {"n": 0}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{"object":"list","data":[]}')
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.endswith("/load-model"):
            time.sleep(2)
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b'{"model":{"id":"pinned"}}'); return
        if not self.path.endswith("/chat/completions"):
            self.send_response(404); self.end_headers(); return
        with open(log, "a") as f: f.write(json.dumps(json.loads(body)) + "\n")
        step = script[min(state["n"], len(script) - 1)]; state["n"] += 1
        time.sleep(step.get("delay", 0))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def send(obj): self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n"); self.wfile.flush()
        if "tool" in step:
            send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_%d" % state["n"],
                  "function": {"name": step["tool"], "arguments": json.dumps(step["args"])}}]}}]})
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        else:
            send({"choices": [{"index": 0, "delta": {"content": step["content"]}}]})
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        send({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
print(srv.server_address[1], flush=True)
srv.serve_forever()
"""#
}
