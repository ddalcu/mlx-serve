import XCTest
import Foundation
@testable import MLXCore

/// Verifies the spawn-time fast-fail path: when an MCP server dies during init (as docker-mcp does
/// when the Docker daemon is down), `startEnabled` must return promptly with a clear error — not
/// hang for 30s+ waiting for an `initialize` reply that will never arrive.
///
/// Fully hermetic — nothing here talks to Docker (or any real MCP server): the dying server is a
/// local shell script that reproduces docker-mcp's stderr + exit. The file was named
/// MCPDockerSpawnTests and printed the captured error on every run, which read as a Docker
/// dependency failing in CI output; renamed (and de-printed) 2026-08-04 so it can't be mistaken
/// for one again.
@MainActor
final class MCPFailFastTests: XCTestCase {

    /// Sandbox the mcp.json path so tests never clobber the user's real `~/.mlx-serve/mcp.json`.
    /// Honored by `MCPConfigStore.path` via the `MCP_CONFIG_PATH` env var.
    private var sandboxPath: String!

    override func setUp() async throws {
        let dir = NSTemporaryDirectory().appending("mcp-tests-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        sandboxPath = (dir as NSString).appendingPathComponent("mcp.json")
        setenv("MCP_CONFIG_PATH", sandboxPath, 1)
    }

    override func tearDown() async throws {
        if let p = sandboxPath {
            let dir = (p as NSString).deletingLastPathComponent
            try? FileManager.default.removeItem(atPath: dir)
        }
        unsetenv("MCP_CONFIG_PATH")
    }

    func testProjectSwitchRoutesRelativeWritesAndRejectsStaleTurns() async throws {
        try XCTSkipUnless(BuildFeatures.current.hostShell, "needs host stdio")
        let base = URL(fileURLWithPath: sandboxPath).deletingLastPathComponent().resolvingSymlinksInPath()
        let a = base.appendingPathComponent("A"), b = base.appendingPathComponent("B")
        for folder in [a, b] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        }
        // Tiny local stdio fixture. Only accept the two test directories.
        let script = #"""
        [ . -ef "$1/A" ] || [ . -ef "$1/B" ] || { echo "unexpected folder $(pwd -P) under $1" >&2; exit 1; }
        while IFS= read -r line; do
            id=$(printf '%s\n' "$line" | /usr/bin/sed -E 's/.*"id"[ ]*:[ ]*("[^"]*"|[0-9]+).*/\1/')
            case "$line" in
              *'"initialize"'*) result='{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"test","version":"1"}}' ;;
              *list*) result='{"tools":[{"name":"mark","inputSchema":{"type":"object"}}]}' ;;
              *call*) echo mark >> marks; result='{"content":[{"type":"text","text":"ok"}]}' ;;
              *) continue ;;
            esac
            printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$result"
        done
        """#
        let manager = MCPManager()
        var config = MCPConfig()
        config.mcpServers["local"] = MCPServerEntry(
            command: "/bin/sh", args: ["-c", script, "test", base.path], env: nil, disabled: false)
        try manager.saveConfig(config)
        let first = manager.router(for: a.path)
        await manager.startEnabled(in: .init(directory: a.path, isProject: true))
        let original = try XCTUnwrap(manager.sessions["local"], "\(manager.startErrors)")
        await manager.startEnabled(in: .init(directory: a.path, isProject: true))
        XCTAssertTrue(manager.sessions["local"] === original)
        let outA = await first.executeToolCall(name: "local__mark", arguments: [:], rawArguments: "{}")
        XCTAssertEqual(outA, "ok")
        await manager.startEnabled(in: .init(directory: b.path, isProject: true))
        XCTAssertFalse(manager.sessions["local"] === original)
        let stale = await first.executeToolCall(name: "local__mark", arguments: [:], rawArguments: "{}")
        XCTAssertTrue(stale.contains("working folder changed"), stale)
        let outB = await manager.router(for: b.path).executeToolCall(
            name: "local__mark", arguments: [:], rawArguments: "{}")
        XCTAssertEqual(outB, "ok")

        // Reconciliation can suspend during startup. Overlapping requests must leave
        // one live child in the last requested workspace, even with the same server ID.
        var requested: [String] = []
        let switchToA = Task { @MainActor in
            requested.append(a.path)
            await manager.startEnabled(in: .init(directory: a.path, isProject: true))
        }
        let switchToB = Task { @MainActor in
            requested.append(b.path)
            await manager.startEnabled(in: .init(directory: b.path, isProject: true))
        }
        await switchToA.value
        await switchToB.value
        let current = try XCTUnwrap(manager.sessions["local"])
        XCTAssertEqual(current.launchDirectory, requested.last)

        // A pinned server stays in its folder across a chat switch.
        config.mcpServers["local"]?.cwd = current.launchDirectory
        try manager.saveConfig(config)
        await manager.startEnabled(in: .init(directory: requested.first, isProject: true))
        XCTAssertTrue(manager.sessions["local"] === current)
        await manager.stopAll()
        for folder in [a, b] {
            XCTAssertEqual(try String(contentsOf: folder.appendingPathComponent("marks"), encoding: .utf8), "mark\n")
        }
    }

    func testStartEnabledFailsFastWhenServerDiesDuringInit() async throws {
        try XCTSkipUnless(BuildFeatures.current.hostShell, "spawns a host script; the App Store build routes MCP into the guest")
        // Hermetic stand-in for docker-mcp's daemon-down behavior: print the failure to stderr and
        // exit non-zero before ever speaking MCP. The real `npx -y docker-mcp` proved too
        // environment-dependent for CI (cold npx cache or a hung child outlives the 30s connect
        // timeout); the code path under test — connectOrFailFast's terminationHandler race — is
        // identical for any stdio server that dies during init.
        let dir = (sandboxPath as NSString).deletingLastPathComponent
        let script = (dir as NSString).appendingPathComponent("dying-mcp-server.sh")
        try """
        #!/bin/sh
        sleep 0.05
        echo 'Error: Docker daemon is not accessible' >&2
        exit 1
        """.write(toFile: script, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script)

        let manager = MCPManager()
        var config = MCPConfig()
        config.mcpServers["docker"] = MCPServerEntry(
            command: script, args: [], env: nil, disabled: false
        )
        try manager.saveConfig(config)

        // Child dies in ~0.5s; anything approaching the 30s connect timeout means the
        // terminationHandler fast-fail path didn't fire.
        let cap: TimeInterval = 10
        let started = Date()
        await manager.startEnabled()
        let elapsed = Date().timeIntervalSince(started)

        XCTAssertLessThan(elapsed, cap, "startEnabled didn't fail-fast on dead child (took \(elapsed)s, cap \(cap)s)")
        XCTAssertNil(manager.sessions["docker"], "Session should not be present for a server that crashed during init")

        guard let err = manager.startErrors["docker"] else {
            return XCTFail("Expected docker startup error, got nothing. Sessions: \(manager.sessions.keys)")
        }
        let lower = err.lowercased()
        // Must mention either the daemon issue (server's stderr captured) or the fact that the server exited.
        let mentionsRoot = lower.contains("daemon")
            || lower.contains("not accessible")
            || lower.contains("exited")
            || lower.contains("docker")
        XCTAssertTrue(mentionsRoot, "Error message doesn't surface the underlying cause: \(err)")
    }

    /// Case A: the user configured an MCP server whose command isn't on PATH at all.
    /// Pre-flight `command -v` check should reject it instantly with a typed `commandNotFound` error.
    func testStartEnabledFailsFastWhenCommandIsMissing() async throws {
        let manager = MCPManager()
        var config = MCPConfig()
        config.mcpServers["bogus"] = MCPServerEntry(
            command: "definitely-not-a-real-binary-xyz", args: [], env: nil, disabled: false
        )
        try manager.saveConfig(config)

        let started = Date()
        await manager.startEnabled()
        let elapsed = Date().timeIntervalSince(started)

        // Pre-flight only spawns a 1-shot zsh; should be sub-second.
        XCTAssertLessThan(elapsed, 5, "Missing-command precheck shouldn't take \(elapsed)s")
        XCTAssertNil(manager.sessions["bogus"])
        guard let err = manager.startErrors["bogus"] else {
            return XCTFail("Expected error for missing command, got nothing")
        }
        XCTAssertTrue(err.contains("not found"), "Error should say 'not found'; got: \(err)")
        XCTAssertTrue(err.contains("definitely-not-a-real-binary-xyz"), "Error should name the missing command; got: \(err)")
    }

    /// Case B: the command exists (npx) but the package it's asked to run doesn't.
    /// npx itself prints "404 Not Found" to stderr and exits — terminationHandler fast-fails for us.
    func testStartEnabledFailsFastWhenNpxPackageIsMissing() async throws {
        #if MAS_BUILD
        throw XCTSkip("host npx spawn is compiled out of the App Store build")
        #else
        guard await HostMCPSpawner().commandExists("npx") else {
            throw XCTSkip("npx not on PATH")
        }
        let manager = MCPManager()
        var config = MCPConfig()
        config.mcpServers["nopkg"] = MCPServerEntry(
            command: "npx", args: ["--offline", "-y", "@absolutely/no-such-package-9z9z9z@0.0.0"], env: nil, disabled: false
        )
        try manager.saveConfig(config)

        let started = Date()
        await manager.startEnabled()
        let elapsed = Date().timeIntervalSince(started)

        // npm registry check + 404 takes a few seconds at worst on a slow connection.
        XCTAssertLessThan(elapsed, 30, "Missing-package failure shouldn't take \(elapsed)s")
        XCTAssertNil(manager.sessions["nopkg"])
        guard let err = manager.startErrors["nopkg"] else {
            return XCTFail("Expected error for missing npm package, got nothing")
        }
        // The error should reflect either npm's 404 or our exit-early surface.
        let lower = err.lowercased()
        let recognized = lower.contains("exit") || lower.contains("404") || lower.contains("not found") || lower.contains("error")
        XCTAssertTrue(recognized, "Error should surface npm failure; got: \(err)")
        #endif
    }

    /// Regression: when an entry that previously failed to start is later disabled, the stale error
    /// from the failed attempt was lingering and showing up in the inline chat warning even though
    /// the user had toggled it off. `startEnabled` now purges errors for non-enabled entries.
    func testStartEnabledClearsStaleErrorsForDisabledEntries() async throws {
        let manager = MCPManager()
        var config = MCPConfig()
        config.mcpServers["nopkg"] = MCPServerEntry(
            command: "definitely-not-real-xyz", args: [], env: nil, disabled: false
        )
        try manager.saveConfig(config)
        await manager.startEnabled()
        XCTAssertNotNil(manager.startErrors["nopkg"], "Should have an error after first failure")

        // Now disable it (mirrors what the user does in the marketplace toggle).
        var disabled = config
        disabled.mcpServers["nopkg"]?.disabled = true
        try manager.saveConfig(disabled)
        await manager.startEnabled()
        XCTAssertNil(manager.startErrors["nopkg"],
                     "Disabled entries shouldn't keep showing stale errors; got: \(manager.startErrors)")
    }
}
