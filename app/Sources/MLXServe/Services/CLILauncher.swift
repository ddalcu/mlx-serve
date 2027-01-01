import Combine
import Foundation
import SwiftUI

/// Detects third-party CLI coding agents installed on PATH and launches them
/// configured to talk to the local mlx-serve instance.
///
/// Detection uses a login zsh shell so nvm / asdf / pyenv / Homebrew paths are
/// resolved the same way the user's terminal sees them. Results are cached on
/// the main actor and refreshed on demand.
@MainActor
final class CLILauncher: ObservableObject {
    enum ScanState { case checking, failed, complete }
    @Published private(set) var scanState: ScanState = .checking
    @Published private(set) var available: [LauncherCLI] = []
    private nonisolated static let candidates: [LauncherCLI] = [
        .claudeCode,
        .pi,
        .omp,
        .opencode,
        .codex,
        .hermes,
        .aider,
        .fx,
        .grok,
        .zcode,
    ]

    /// Stable id list — pinned against the MAS instructions panel's tabs
    /// (same CLIs, same order) by `CLISetupInstructionsTests`.
    nonisolated static var candidateIds: [String] { candidates.map(\.id) }

    struct MenuRow: Identifiable {
        let cli: LauncherCLI
        enum Action: Equatable { case launch, install(String), checking, retry }
        let action: Action
        var id: String { cli.id }

        var title: String {
            switch action {
            case .launch: L10n.text(cli.displayName)
            case .install: L10n.format("%@ — Install…", cli.displayName)
            case .checking: cli.displayName + " — " + L10n.text("Checking…")
            case .retry: cli.displayName + " — " + L10n.text("Retry")
            }
        }

        func isEnabled(serverRunning: Bool) -> Bool {
            switch action {
            case .checking: false
            case .install, .retry: true
            case .launch: !cli.requiresServer || serverRunning
            }
        }
    }

    var rows: [MenuRow] { Self.menuRows(available: available, state: scanState) }

    nonisolated static func menuRows(available: [LauncherCLI], state: ScanState) -> [MenuRow] {
        (candidates + [.shell]).compactMap { cli in
            if let installed = available.first(where: { $0.id == cli.id }) {
                return MenuRow(cli: installed, action: .launch)
            }
            let package: String
            switch cli.id {
            case "claude": package = "@anthropic-ai/claude-code"
            case "codex": package = "@openai/codex"
            default: return nil
            }
            let action: MenuRow.Action = switch state {
            case .checking: .checking
            case .failed: .retry
            case .complete: .install("npm install -g " + package)
            }
            return MenuRow(cli: cli, action: action)
        }
    }

    nonisolated static func offered(detected: [LauncherCLI]) -> [LauncherCLI] {
        detected + [.shell]
    }

    /// A terminal row's host CLI, by the id it was started with (rows saved as `opencode2` are OpenCode's).
    nonisolated static func cli(id: String?) -> LauncherCLI? {
        let id = id == "opencode2" ? "opencode" : id
        return offered(detected: candidates).first { $0.id == id }
    }

    static let shared = CLILauncher()
    private let bundled: @MainActor () -> [LauncherCLI]
    private let scan: @MainActor () async -> [LauncherCLI]?
    private var activation: AnyCancellable?
    private var scanning = false
    private var needsRescan = false

    init(center: NotificationCenter = .default,
         bundled: @escaping @MainActor () -> [LauncherCLI] = { CLILauncher.bundledCLIs() },
         scan: @escaping @MainActor () async -> [LauncherCLI]? = { await CLILauncher.detectInstalled() }) {
        self.bundled = bundled
        self.scan = scan
        guard BuildFeatures.current.cliLauncher else { return }
        available = Self.offered(detected: bundled())
        activation = center.publisher(for: NSApplication.didBecomeActiveNotification)
            .sink { [weak self] _ in
                Task { @MainActor in await self?.refresh() }
            }
        Task { await refresh() }
    }

    /// Re-scan PATH. Cheap — one `command -v` sweep in a single shell invocation.
    func refresh() async {
        guard BuildFeatures.current.cliLauncher else { return }
        // Coalesce overlapping requests without missing installs during a scan.
        guard !scanning else {
            needsRescan = true
            return
        }
        scanning = true
        repeat {
            needsRescan = false
            scanState = .checking
            let detected = await scan()
            if Task.isCancelled {
                scanState = .failed
                if needsRescan { Task { await refresh() } }
                break
            }
            // A successful PATH lookup wins. A failed lookup cannot rule out a bundled CLI.
            let found = detected ?? available.filter { $0 != .shell }
            let fallback = bundled().filter { !found.contains($0) }
            available = Self.offered(detected: found + fallback)
            scanState = detected == nil ? .failed : .complete
        } while needsRescan
        scanning = false
    }

    // A shell startup script may block or leave a child holding stdout open.
    nonisolated static func probe(_ script: String, timeout: TimeInterval, login: Bool = false) async -> String? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
        proc.arguments = (login ? ["-i", "-l"] : ["-f"]) + ["-c", script]
        proc.standardInput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        let pipe = Pipe()
        proc.standardOutput = pipe
        let fd = pipe.fileHandleForReading.fileDescriptor
        guard fcntl(fd, F_SETFL, O_NONBLOCK) != -1 else { return nil }
        do { try proc.run() } catch { return nil }
        let deadline = ContinuousClock.now + .seconds(timeout)
        var bytes = [UInt8](repeating: 0, count: 16384)
        var output = Data()
        while !Task.isCancelled && ContinuousClock.now < deadline {
            let exited = !proc.isRunning
            let count = read(fd, &bytes, bytes.count)
            if count > 0 {
                output.append(contentsOf: bytes.prefix(count))
                if output.count > 131072 { output = output.suffix(65536) }
            } else if exited {
                guard proc.terminationStatus == 0 else { return nil }
                return String(decoding: output, as: UTF8.self)
            } else if count == 0 || errno == EAGAIN || errno == EINTR {
                try? await Task.sleep(for: .milliseconds(10))
            } else {
                break
            }
        }
        // Interactive zsh ignores SIGTERM. Only stop the probe we started.
        if proc.isRunning { _ = Darwin.kill(proc.processIdentifier, SIGKILL) }
        return nil
    }

    /// Resolve installed binaries by running a single `command -v` sweep inside
    /// an **interactive** login zsh so user-specific PATH additions (nvm,
    /// Homebrew, ~/.local/bin, ~/.opencode/bin) are honored.
    ///
    /// Both `-i` and `-l` matter: a login shell only sources `.zprofile`/
    /// `.zlogin`, while most users put PATH mutations in `.zshrc` — which is
    /// sourced only by interactive shells. When the app is launched from
    /// Finder/LaunchServices the child process starts with a near-empty
    /// environment, so without `-i` we'd see none of the user's tools.
    ///
    /// Output is keyed (`name=path`) instead of positional so any stray
    /// stdout from `.zshrc` (e.g. `pyenv init`, version managers) can't
    /// misalign parsing.
    private static func detectInstalled() async -> [LauncherCLI]? {
        let names = candidates.map { $0.binaryName }
        let script = names.map { "printf '%s=%s\\n' \($0) \"$(command -v \($0) 2>/dev/null)\"" }.joined(separator: "; ")

        // Version managers can take several seconds to initialize. Bound only a stuck shell.
        guard let output = await probe(script, timeout: 60, login: true) else { return nil }

        var resolvedByName: [String: String] = [:]
        for line in output.split(separator: "\n", omittingEmptySubsequences: true) {
            guard let eq = line.firstIndex(of: "=") else { continue }
            let key = String(line[..<eq])
            let value = String(line[line.index(after: eq)...]).trimmingCharacters(in: .whitespacesAndNewlines)

            // Only keep keys we actually asked about — guards against any
            // stray `foo=bar` lines printed from user rc files.
            if names.contains(key) { resolvedByName[key] = value }
        }

        guard names.allSatisfy({ resolvedByName[$0] != nil }) else { return nil }
        return candidates.compactMap { cli in
            guard let path = resolvedByName[cli.binaryName], !path.isEmpty,
                  FileManager.default.isExecutableFile(atPath: path) else { return nil }
            var installed = cli
            installed.resolvedPath = path
            return installed
        }
    }

    private static func bundledCLIs() -> [LauncherCLI] {
        let home = NSHomeDirectory()
        return candidates.compactMap { cli in
            guard let path = cli.fallbackPaths.lazy
                .map({ $0.replacingOccurrences(of: "$HOME", with: home) })
                .first(where: FileManager.default.isExecutableFile(atPath:)) else { return nil }
            var installed = cli
            installed.resolvedPath = path
            return installed
        }
    }

    /// OpenCode has no root `--model` flag and resolves models in a shared background service that never sees our
    /// env: the inline config pins the model and `--standalone` keeps the session in this process.
    nonisolated static func opencodeBody(baseURL: String, model: String, cdLine: String,
                                         budget: AgentBudget.Budget, entries: [AgentModelEntry]) -> String {
        // Force-include the served model (with ITS budget) so the pin always
        // resolves, even on an empty registry snapshot.
        var list = entries
        if !list.contains(where: { $0.id == model }) {
            list.insert(AgentModelEntry(id: model, budget: budget, vision: false), at: 0)
        }
        return """
        export OPENCODE_CONFIG_CONTENT=\(CLIInstaller.shellQuote(AgentConfigs.opencodeJSON(baseURL: baseURL, defaultModel: model, entries: list, apiKey: APIClient.localKey)))
        \(cdLine)
        opencode --standalone "$@"
        """
    }

    /// The launch script around an agent's body; a keyed server's key rides `AgentConfigs.keyEnv`.
    nonisolated static func fullScript(baseURL: String, body: String, key: String) -> String {
        "#!/bin/zsh -l\nexport MLX_SERVE_URL='\(baseURL)'\n\(AgentConfigs.keyExport(key))\(body)\n"
    }

    /// An agent's config dir under `~/.mlx-serve`, owner-only: its files can hold the server's key.
    nonisolated static func privateConfigDir(_ path: String) -> String {
        let dir = NSString(string: path).expandingTildeInPath
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir)
        return dir
    }

    /// A saved project may have moved. Never start the CLI in the shell's fallback directory.
    nonisolated static func workspaceCommand(_ path: String) -> String {
        "cd \(CLIInstaller.shellQuote(path)) || exit 1"
    }

    /// Write a shell script that sets the right env vars / config for the given
    /// CLI and return the command an embedded terminal spawns to run it: a
    /// login+interactive zsh (rc files are where PATH lives — the same shell
    /// detection used), so the CLI resolves exactly as `command -v` saw it.
    /// Until 2026-09-02 this was handed to Terminal.app as a `.command` file;
    /// now it runs in a terminal row of the chat window like the sandbox ones.
    static func launchCommand(_ cli: LauncherCLI, baseURL: String, servedModelId: String,
                              budget: AgentBudget.Budget, entries: [AgentModelEntry],
                              workingDirectory: String?, resume: Bool = false) -> (executable: String, args: [String]) {
        let cdLine = workingDirectory.map(workspaceCommand) ?? ""
        var script = cli.scriptBody(baseURL, servedModelId, cdLine, budget, entries)
        // Config files before launch: the budget travels with them —
        // neither CLI reads `/v1/models` on its own, so the numbers baked
        // here ARE the contexts they believe the models have.
        cli.prepareConfig?(baseURL, servedModelId, budget, entries)
        if cli.requiresServer { AgentSkills.install(agentId: cli.id) }
        if resume, let args = cli.resumeArgs {
            // Nothing to resume fails the CLI (claude: "No conversation found to continue"): start fresh then.
            script = "mlx_agent() {\n\(script)\n}\nmlx_agent \(args) || mlx_agent"
        }
        let fullScript = Self.fullScript(baseURL: baseURL, body: script, key: APIClient.localKey)

        let filename = "mlx-launch-\(cli.id).command"
        let path = NSTemporaryDirectory() + filename
        try? fullScript.write(toFile: path, atomically: true, encoding: String.Encoding.utf8)
        try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path)
        return ("/bin/zsh", ["-l", "-i", path])
    }
}

/// Small-window alert before an agent launches: the agent takes the whole
/// screen, so a line in its terminal is never seen.
func warnIfSmallContext(agentId: String, budget: AgentBudget.Budget) {
    guard let text = AgentBudget.contextWarning(agentId: agentId, budget: budget) else { return }
    MainActor.assumeIsolated {
        let alert = NSAlert()
        alert.messageText = L10n.text("Small context window")
        alert.informativeText = text
        alert.alertStyle = .warning
        alert.runModal()
    }
}

/// One row in the launcher dropdown. `resolvedPath` is filled in after detection.
struct LauncherCLI: Identifiable, Equatable {
    let id: String
    let displayName: String
    let binaryName: String
    let iconSystemName: String?
    let useClaudeIcon: Bool
    /// Optional side-effect invoked before the terminal script runs (e.g. write
    /// pi's `models.json` into its dedicated `~/.mlx-serve/pi/` config dir).
    /// `entries` = the chat-capable registry snapshot, for configs that bake
    /// the full model list (aider's metadata file).
    let prepareConfig: (@Sendable (_ baseURL: String, _ servedModelId: String,
                                  _ budget: AgentBudget.Budget,
                                  _ entries: [AgentModelEntry]) -> Void)?
    /// Absolute paths probed when the binary is NOT on PATH — for CLIs a
    /// desktop app bundles (codex inside ChatGPT.app/Codex.app). `~` is not
    /// expanded here; entries may start with `$HOME`, expanded at probe time.
    var fallbackPaths: [String] = []
    /// A row that talks to mlx-serve refuses to start while the server is
    /// down; the plain shell does not.
    var requiresServer: Bool = true
    /// Appended to the CLI's command line to continue its last conversation
    /// in the working directory (a terminal row restored after a restart).
    var resumeArgs: String? = nil
    /// Shell body that sets env vars and execs the CLI. Does NOT include the
    /// shebang. `entries` = the chat-capable registry snapshot (opencode bakes
    /// it into its inline config; pi/Claude Code ignore it — pi's list is
    /// fetched live by its extension, Claude Code has no per-model config).
    let scriptBody: (_ baseURL: String, _ servedModelId: String, _ cdLine: String,
                     _ budget: AgentBudget.Budget, _ entries: [AgentModelEntry]) -> String
    var resolvedPath: String = ""

    static func == (lhs: LauncherCLI, rhs: LauncherCLI) -> Bool { lhs.id == rhs.id }
}

extension LauncherCLI {

    /// Claude Code — Anthropic Messages API route. Uses env vars so the CLI
    /// talks to our `/v1/messages` endpoint with no code changes upstream.
    static let claudeCode = LauncherCLI(
        id: "claude",
        displayName: "Claude Code",
        binaryName: "claude",
        iconSystemName: nil,
        useClaudeIcon: true,
        prepareConfig: nil,
        resumeArgs: "--continue",
        scriptBody: { baseURL, model, cdLine, budget, _ in
            """
            \(AgentConfigs.claudeCodeExports(baseURL: baseURL, model: model, budget: budget, apiKey: APIClient.agentKey))
            \(cdLine)
            claude --dangerously-skip-permissions --plugin-dir "$HOME/.mlx-serve/\(AgentSkills.claudePluginDir)" --model \(AgentConfigs.shellArg(model)) "$@"
            """
        }
    )

    /// pi (https://github.com/earendil-works/pi, pi.dev) — OpenAI-compatible.
    /// Needs a `models.json` naming our provider; ours lives in a dedicated
    /// config dir selected via `PI_CODING_AGENT_DIR`.
    static let pi = LauncherCLI(
        id: "pi",
        displayName: "pi",
        binaryName: "pi",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        // A dedicated config dir (via PI_CODING_AGENT_DIR) rather than the real
        // ~/.pi/agent: writing models.json there would DESTROY any providers
        // the user already configured. Same isolation move as OPENCODE_CONFIG,
        // and the same dir the MAS instructions panel tells the user to create
        // (CLISetupInstructionsTests pins the two against each other).
        prepareConfig: { baseURL, model, budget, _ in
            let dir = CLILauncher.privateConfigDir("~/.mlx-serve/pi")
            let config = AgentConfigs.piModelsJSON(baseURL: baseURL, model: model, budget: budget, apiKey: APIClient.agentKey)
            let path = (dir as NSString).appendingPathComponent("models.json")
            try? config.write(toFile: path, atomically: true, encoding: .utf8)
            let settingsPath = (dir as NSString).appendingPathComponent("settings.json")
            let existing = (try? String(contentsOfFile: settingsPath, encoding: .utf8)) ?? "{}"
            try? AgentConfigs.piSettingsJSON(existing: existing, budget: budget)
                .write(toFile: settingsPath, atomically: true, encoding: .utf8)
            // Global context file — pi injects it into every session's system
            // prompt (same builder the sandbox registry materializes in-guest).
            try? AgentConfigs.piAgentsMD(budget: budget)
                .write(toFile: (dir as NSString).appendingPathComponent("AGENTS.md"),
                       atomically: true, encoding: .utf8)
            // Live /model list: pi auto-discovers <agentDir>/extensions/*.js;
            // this one fetches /v1/models at session start and registers every
            // chat-capable model (LAN @peer entries included) on the `mlx`
            // provider. models.json above stays the offline fallback.
            let extDir = (dir as NSString).appendingPathComponent("extensions")
            try? FileManager.default.createDirectory(atPath: extDir, withIntermediateDirectories: true)
            try? AgentConfigs.piModelsExtensionJS(baseURL: baseURL, apiKey: APIClient.agentKey)
                .write(toFile: (extDir as NSString).appendingPathComponent("mlx-models.js"),
                       atomically: true, encoding: .utf8)
        },
        resumeArgs: "--continue",
        scriptBody: { _, model, cdLine, _, _ in
            """
            export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/pi"
            \(cdLine)
            pi --provider mlx --model \(AgentConfigs.shellArg(model)) "$@"
            """
        }
    )

    /// oh-my-pi (https://github.com/can1357/oh-my-pi) — pi fork with its own
    /// config tree: models.yml (YAML) under the agent dir. Dedicated dir,
    /// never the user's real ~/.omp/agent — the same non-clobber move as pi.
    /// The dir env var is still pi's spelling (PI_CODING_AGENT_DIR; measured
    /// on omp v17 — the OMP_ rename reached only its help text), so the
    /// script exports both spellings.
    static let omp = LauncherCLI(
        id: "omp",
        displayName: "oh-my-pi",
        binaryName: "omp",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, entries in
            let dir = CLILauncher.privateConfigDir("~/.mlx-serve/omp")
            try? AgentConfigs.ompModelsYML(baseURL: baseURL, defaultModel: model, entries: entries, keyed: !APIClient.localKey.isEmpty)
                .write(toFile: (dir as NSString).appendingPathComponent("models.yml"),
                       atomically: true, encoding: .utf8)
        },
        resumeArgs: "--continue",
        scriptBody: { _, model, cdLine, _, _ in
            """
            export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"
            export OMP_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"
            \(cdLine)
            omp --model \(AgentConfigs.shellArg("mlx/" + model)) "$@"
            """
        }
    )

    /// codex (https://github.com/openai/codex) — Responses-wire only; the
    /// settings ride `-c` overrides, so nothing is written into the user's
    /// Codex home. The script resolves the binary itself (PATH, then the
    /// desktop app's bundled CLI) so a ChatGPT.app-only install still launches.
    static let codex = LauncherCLI(
        id: "codex",
        displayName: "Codex",
        binaryName: "codex",
        iconSystemName: "chevron.left.forwardslash.chevron.right",
        useClaudeIcon: false,
        prepareConfig: { _, _, _, _ in
            let dir = NSString(string: "~/.mlx-serve/codex").expandingTildeInPath
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            if let text = AgentConfigs.codexInstructionsText() {
                try? text.write(toFile: (dir as NSString).appendingPathComponent("model-instructions.md"),
                                atomically: true, encoding: .utf8)
            }
        },
        fallbackPaths: AgentConfigs.codexFallbackPaths,
        resumeArgs: "resume --last",
        scriptBody: { baseURL, model, cdLine, budget, _ in
            let args = AgentConfigs.codexConfigArgs(baseURL: baseURL, model: model, budget: budget,
                                                    keyed: !APIClient.localKey.isEmpty)
            return """
            \(AgentConfigs.codexBinResolver)
            \(cdLine)
            \(AgentConfigs.codexLaunchGate(args: args))
            codex_launch "$@"
            """
        }
    )

    /// hermes (Nous Research) — whole config tree rides HERMES_HOME
    /// (hermes_constants.py), so the sandbox's config.yaml + .env pair lands
    /// in a dedicated host dir instead of the user's real ~/.hermes.
    static let hermes = LauncherCLI(
        id: "hermes",
        displayName: "hermes",
        binaryName: "hermes",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, _ in
            let dir = CLILauncher.privateConfigDir("~/.mlx-serve/hermes")
            try? AgentConfigs.hermesConfigYAML(baseURL: baseURL, apiKey: APIClient.agentKey,
                                               model: model, budget: budget, entries: [])
                .write(toFile: (dir as NSString).appendingPathComponent("config.yaml"),
                       atomically: true, encoding: .utf8)
            try? AgentConfigs.hermesEnvFile(baseURL: baseURL, apiKey: APIClient.agentKey)
                .write(toFile: (dir as NSString).appendingPathComponent(".env"),
                       atomically: true, encoding: .utf8)
        },
        resumeArgs: "--continue",
        scriptBody: { _, _, cdLine, _, _ in
            """
            export HERMES_HOME="$HOME/.mlx-serve/hermes"
            \(cdLine)
            hermes "$@"
            """
        }
    )

    /// ZCode (https://github.com/zai-org/ZCode) — env-selected data dir +
    /// personal provider config file, both under ~/.mlx-serve/zcode.
    static let zcode = LauncherCLI(
        id: "zcode", displayName: "ZCode", binaryName: "zcode",
        iconSystemName: "terminal", useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, entries in
            let dir = CLILauncher.privateConfigDir("~/.mlx-serve/zcode")
            try? AgentConfigs.zcodeProviderJSON(baseURL: baseURL, model: model, budget: budget, entries: entries, apiKey: APIClient.agentKey)
                .write(toFile: "\(dir)/provider_config.json", atomically: true, encoding: .utf8)
        },
        resumeArgs: "--continue",
        scriptBody: { _, _, cdLine, _, _ in
            """
            \(AgentConfigs.zcodeExports)
            if ! command -v zcode >/dev/null 2>&1; then echo "zcode is not installed: build or install ZCode (https://github.com/zai-org/ZCode)" >&2; exit 127; fi
            \(cdLine)
            zcode "$@"
            """
        }
    )

    /// aider (https://aider.chat) — pure env vars plus a litellm metadata
    /// file carrying the real per-model context windows.
    static let aider = LauncherCLI(
        id: "aider",
        displayName: "aider",
        binaryName: "aider",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, entries in
            let dir = NSString(string: "~/.mlx-serve/aider").expandingTildeInPath
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try? AgentConfigs.aiderModelMetadataJSON(model: model, budget: budget, entries: entries)
                .write(toFile: (dir as NSString).appendingPathComponent("model-metadata.json"),
                       atomically: true, encoding: .utf8)
        },
        resumeArgs: "--restore-chat-history",
        scriptBody: { baseURL, model, cdLine, _, _ in
            """
            export OPENAI_API_BASE='\(baseURL)/v1'
            export OPENAI_API_KEY=\(AgentConfigs.shellArg(APIClient.agentKey))
            \(cdLine)
            aider --model \(AgentConfigs.shellArg("openai/" + model)) --weak-model \(AgentConfigs.shellArg("openai/" + model)) --model-metadata-file ~/.mlx-serve/aider/model-metadata.json "$@"
            """
        }
    )

    /// fx (https://fx.sh) — its providers live only in `~/.fx/settings.json`,
    /// so the launch sets our one key there (`AgentConfigs.fxSettingsJSON`)
    /// and picks it by env, leaving the user's default provider alone.
    static let fx = LauncherCLI(
        id: "fx",
        displayName: "fx",
        binaryName: "fx",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, entries in
            var list = entries
            if !list.contains(where: { $0.id == model }) {
                list.insert(AgentModelEntry(id: model, budget: budget, vision: false), at: 0)
            }
            let dir = NSString(string: "~/.fx").expandingTildeInPath
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            let path = (dir as NSString).appendingPathComponent("settings.json")
            let existing = (try? String(contentsOfFile: path, encoding: .utf8))
                ?? (FileManager.default.fileExists(atPath: path) ? nil : "{}")
            guard let existing,
                  let json = AgentConfigs.fxSettingsJSON(existing: existing, baseURL: baseURL, entries: list)
            else { return }
            // Not atomic: an in-place write keeps the file's owner-only mode.
            try? Data(json.utf8).write(to: URL(fileURLWithPath: path))
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path)
        },
        resumeArgs: "--continue",
        scriptBody: { _, model, cdLine, _, _ in
            """
            export FX_PROVIDER=\(AgentConfigs.fxProvider)
            export FX_MODEL=\(model)
            \(cdLine)
            fx "$@"
            """
        }
    )

    /// grok (xAI's Grok Build) — its whole tree rides GROK_HOME, so config.toml
    /// lands in a dedicated dir and the user's real ~/.grok login stays theirs.
    static let grok = LauncherCLI(
        id: "grok",
        displayName: "Grok",
        binaryName: "grok",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: { baseURL, model, budget, entries in
            let dir = CLILauncher.privateConfigDir("~/.mlx-serve/grok")
            try? AgentConfigs.grokConfigTOML(baseURL: baseURL, model: model, budget: budget, entries: entries, apiKey: APIClient.agentKey)
                .write(toFile: (dir as NSString).appendingPathComponent("config.toml"),
                       atomically: true, encoding: .utf8)
        },
        resumeArgs: "--continue",
        scriptBody: { _, _, cdLine, _, _ in
            """
            export GROK_HOME="$HOME/.mlx-serve/grok"
            \(cdLine)
            grok "$@"
            """
        }
    )

    /// opencode (https://opencode.ai) — registers a custom OpenAI-compatible
    /// provider via the inline `OPENCODE_CONFIG_CONTENT` env var, which MERGES
    /// over the user's own config.
    static let opencode = LauncherCLI(
        id: "opencode",
        displayName: "OpenCode",
        binaryName: "opencode",
        iconSystemName: "chevron.left.forwardslash.chevron.right",
        useClaudeIcon: false,
        prepareConfig: nil,
        resumeArgs: "--continue",
        scriptBody: { baseURL, model, cdLine, budget, entries in
            CLILauncher.opencodeBody(baseURL: baseURL, model: model, cdLine: cdLine,
                                     budget: budget, entries: entries)
        }
    )

    /// A plain login shell in the terminal pane. No config, no server: the
    /// script only cds and hands the row an INTERACTIVE zsh — without the
    /// exec the script would end and the row would close on open.
    static let shell = LauncherCLI(
        id: "shell",
        displayName: "Shell",
        binaryName: "zsh",
        iconSystemName: "terminal",
        useClaudeIcon: false,
        prepareConfig: nil,
        requiresServer: false,
        scriptBody: { _, _, cdLine, _, _ in
            """
            \(cdLine)
            exec /bin/zsh -i
            """
        }
    )
}

// MARK: - UI

/// Installation guides stay accessible while the server is stopped.
@MainActor
struct CLILauncherButton: View {
    let serverRunning: Bool
    /// Start a sandbox terminal for an agent id (nil = plain shell) — every
    /// surface routes to `AppState.startTerminal(agentId:)`.
    let openSandboxAgent: (String?) -> Void
    /// Start a host CLI in a terminal row — `AppState.startTerminal(hostCLI:)`.
    let openHostCLI: (LauncherCLI) -> Void

    @ObservedObject private var detector = CLILauncher.shared
    @State private var hovering = false

    var body: some View {
        Menu {
            CLILauncherMenuItems(detector: detector, serverRunning: serverRunning,
                                 openSandboxAgent: openSandboxAgent,
                                 openHostCLI: openHostCLI)
        } label: {
            // The tray tile's own face (`TrayTileFace`), so the Code
            // menu matches its Chat / Tasks / Quit siblings and the
            // Media Generation row above them.
            TrayTileFace(icon: "terminal", title: "Code",
                         hovering: hovering, isEnabled: true)
        }
        // `.button` (not `.borderlessButton`, which throws the custom
        // label away and draws a plain menu title) + a plain button so
        // the tile face IS the control.
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .frame(maxWidth: .infinity)
        .onHover { hovering = $0 }
        .help("Launch a coding agent — on this Mac (\(detector.available.isEmpty ? "none detected" : detector.available.map(\.displayName).joined(separator: ", "))) or inside the sandbox (pi, hermes)")
        .onAppear { Task { await detector.refresh() } }
    }
}

/// Shared by Tools, the tray, the sidebar and the empty chat.
@MainActor
struct CLILauncherMenuItems: View {
    @ObservedObject var detector: CLILauncher
    let serverRunning: Bool
    let openSandboxAgent: (String?) -> Void
    let openHostCLI: (LauncherCLI) -> Void

    private func showInstallGuide(_ cli: LauncherCLI, command: String) {
        // Wait for the menu to close before starting the modal run loop.
        DispatchQueue.main.async {
            AppActivation.focus()
            let alert = NSAlert()
            alert.messageText = L10n.format("Install %@", cli.displayName)
            alert.informativeText = L10n.text("Run this command in Terminal with npm installed, then return here to refresh the list.")
                + "\n\n" + command
            if cli == .codex {
                alert.informativeText += "\n\n" + L10n.text("You can also install the ChatGPT desktop app, which includes Codex.")
            }
            alert.addButton(withTitle: L10n.text("Copy Command"))
            alert.addButton(withTitle: L10n.text("Close"))
            if alert.runModal() == .alertFirstButtonReturn {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(command, forType: .string)
            }
        }
    }

    var body: some View {
        Section("On this Mac") {
            ForEach(detector.rows) { row in
                Button {
                    switch row.action {
                    case .install(let command): showInstallGuide(row.cli, command: command)
                    case .launch: openHostCLI(row.cli)
                    case .retry: Task { await detector.refresh() }
                    case .checking: break
                    }
                } label: {
                    Label(row.title, systemImage: row.action == .launch ? (row.cli.iconSystemName ?? "terminal") : "arrow.down.circle")
                        .font(.app(.body))
                }
                .disabled(!row.isEnabled(serverRunning: serverRunning))
            }
        }
        Section("In the sandbox") {
            ForEach(SandboxAgentRegistry.all) { spec in
                Button {
                    openSandboxAgent(spec.id)
                } label: {
                    Label("\(spec.displayName) in Sandbox", systemImage: "shippingbox").font(.app(.body))
                }
                .disabled(!serverRunning)
            }
            Button {
                openSandboxAgent(nil)
            } label: {
                Label("Shell in Sandbox", systemImage: "terminal").font(.app(.body))
            }
        }
    }
}
