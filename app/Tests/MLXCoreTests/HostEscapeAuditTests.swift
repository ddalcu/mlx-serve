import XCTest
@testable import MLXCore

/// CLASS GUARD — "a host binary spawn that breaks the sandbox".
///
/// Spawning a binary from `/bin`, `/usr/bin`, `/usr/sbin` or `/opt/homebrew` is
/// a defect in two independent ways:
///
///  1. App Sandbox the binary is unreachable,
///     so the feature silently dies in the container.
///  2. With the Agent Sandbox ON, it runs on the HOST — escaping the very
///     confinement the shield icon promises the user.
///
/// Phase 0 removed four of these (`rg`/`grep`, `tar`, `lsof`/`ps`, `vm_stat`)
/// in favor of `FileSearcher`, `TarReader` and `SystemMetrics`. The rest are
/// tracked below with an explicit disposition. Adding a new one — or a new
/// spawn in a file not on this list — fails this test.
///
/// When a file's disposition is discharged (gated out under `MAS_BUILD`, or
/// moved into the guest), delete its entry. The list only shrinks.
final class HostEscapeAuditTests: XCTestCase {

    /// file name → why its spawns are still here.
    private static let known: [String: String] = [
        "ClusterSetup.swift":
            "ibv_devinfo to list the Thunderbolt RDMA ports, and ifconfig behind the macOS admin prompt to give one its cluster address — Settings ▸ Cluster only. RDMA (JACCL) is unreachable from the App Sandbox anyway, so the Thunderbolt cluster is a Developer-ID feature.",
        "CLIInstaller.swift":
            "osascript + login shell to symlink into /usr/local/bin. Runtime-gated on the compile-time BuildFeatures.cliInstaller flag (false under MAS_BUILD); UI hidden with it.",
        "CLILauncher.swift":
            "login zsh to detect+launch claude/pi/opencode. Runtime-gated on the compile-time BuildFeatures.cliLauncher flag (false under MAS_BUILD); UI hidden with it.",
        "AppRelaunch.swift":
            "sleep + /usr/bin/open to relaunch the app's own bundle after a change that only lands on the next start — the Settings ▸ Interface ▸ Language row and UpdateChecker's swap-in-place share this one helper, and the bundle path rides as a positional argument. MAS live behavior is a release-validation item.",
        "UpdateChecker.swift":
            "hdiutil/ditto to swap the installed .app. Runtime-gated on the compile-time BuildFeatures.selfUpdate flag (false under MAS_BUILD); UI hidden with it.",
        "LoginShellEnv.swift":
            "login zsh to read the user's HF_HOME / HF_HUB_CACHE / XDG_CACHE_HOME — a Finder-launched bundle has no shell environment. Callers gate it: primeHuggingFace() on the compile-time BuildFeatures.customModelFolders flag (false under MAS_BUILD, where an out-of-container cache is unreadable anyway); CLIInstaller on its own flag.",
        "MCPSpawner.swift":
            "HostMCPSpawner's login zsh, used only when the Agent Sandbox is OFF. Compiled out under MAS_BUILD.",
        "PluginManager.swift":
            "Model Browser ▸ Plugins: git clone/fetch, xcode-select, the catalog's build.sh (the pinned Zig compile) and this app's `mlx-serve plugin install` on the host. Needs the Xcode Command Line Tools, so it cannot work in the App Sandbox; the pane is not yet hidden under MAS_BUILD.",
        "CaseSensitiveVolume.swift":
            "/usr/bin/hdiutil creates and mounts the case-sensitive APFS sparse bundle the guest rootfs lives on (#1409). Developer ID only: AgentSandbox.imageDir never reaches it under MAS_BUILD.",
        "ProcessRegistry.swift":
            "login zsh for the agent's host shell tool. Guest-only under MAS_BUILD (Phase 4).",
        "SandboxSSH.swift":
            "ssh-keygen (one-time app-owned keypair) + /usr/bin/ssh, which the embedded terminal spawns to enter the sandbox GUEST — the inversion of a host escape. Key + known_hosts are container-scoped; MAS live behavior is a release-validation item (if blocked → Developer-ID-only with an explicit message).",
    ]

    /// Matches a string literal naming an absolute path into a system bin dir.
    private static let spawnPattern = #""(/bin/|/usr/bin/|/usr/sbin/|/opt/homebrew/)"#

    private var sourcesRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // MLXCoreTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // app
            .appendingPathComponent("Sources/MLXServe")
    }

    func testNoNewHostBinarySpawns() throws {
        let fm = FileManager.default
        let regex = try NSRegularExpression(pattern: Self.spawnPattern)

        var offenders: [String: [String]] = [:]
        let walker = try XCTUnwrap(fm.enumerator(at: sourcesRoot, includingPropertiesForKeys: nil))
        for case let url as URL in walker where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for (number, rawLine) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                let line = String(rawLine)
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") { continue } // prose, not code
                // Indices must come from `line` itself, not from the Substring.
                let range = NSRange(line.startIndex..., in: line)
                guard regex.firstMatch(in: line, range: range) != nil else { continue }
                offenders[url.lastPathComponent, default: []].append("\(number + 1): \(trimmed)")
            }
        }

        // Guard against a vacuous pass: the walk must have seen the real tree.
        XCTAssertGreaterThan(try fileCount(), 50, "source walk found too few files")

        let unexpected = offenders.keys.filter { Self.known[$0] == nil }.sorted()
        XCTAssertTrue(unexpected.isEmpty, """
            New host-binary spawn(s) introduced in: \(unexpected.joined(separator: ", "))

            \(unexpected.flatMap { name in offenders[name]!.map { "  \(name):\($0)" } }.joined(separator: "\n"))

            A spawned /bin, /usr/bin, /usr/sbin or /opt/homebrew binary is unreachable
            inside the App Sandbox container AND escapes the Agent Sandbox onto the host.
            Use FileSearcher / TarReader / SystemMetrics, or route the command into the
            guest. If it is genuinely unavoidable, add the file to `known` with a reason.
            """)
    }

    /// Entries in `known` that no longer spawn anything must be deleted, or the
    /// list rots into a permanent excuse.
    func testKnownEscapeListHasNoStaleEntries() throws {
        let regex = try NSRegularExpression(pattern: Self.spawnPattern)

        var stale: [String] = []
        for name in Self.known.keys.sorted() {
            let url = sourcesRoot.appendingPathComponent("Services/\(name)")
            guard let text = try? String(contentsOf: url, encoding: .utf8) else {
                stale.append("\(name) (file no longer exists)")
                continue
            }
            let code = text.split(separator: "\n", omittingEmptySubsequences: false)
                .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
                .joined(separator: "\n")
            if regex.firstMatch(in: code, range: NSRange(code.startIndex..., in: code)) == nil {
                stale.append("\(name) (no spawns left — remove it from `known`)")
            }
        }
        XCTAssertTrue(stale.isEmpty, stale.joined(separator: "\n"))
    }

    private func fileCount() throws -> Int {
        let walker = FileManager.default.enumerator(at: sourcesRoot, includingPropertiesForKeys: nil)
        var n = 0
        for case let url as URL in walker! where url.pathExtension == "swift" { n += 1 }
        return n
    }
}
