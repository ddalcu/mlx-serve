import XCTest
@testable import MLXCore

final class CLISetupInstructionsTests: XCTestCase {

    private let budget = AgentBudget.Budget(context: 90112, output: 16384, compactionReserve: 20000)
    private var tabs: [CLISetupInstructions.Tab] {
        CLISetupInstructions.tabs(baseURL: "http://localhost:11234",
                                  servedModelId: "gemma-4-e4b-it-4bit",
                                  budget: budget)
    }

    func testZCodeConfigForceIncludesTheServedModelWithItsBudget() throws {
        let served = "served/model\"with-quote"
        let other = AgentModelEntry(id: "other", budget: AgentBudget.Budget(context: 8192, output: 4096, compactionReserve: 2048), vision: true)
        let json = AgentConfigs.zcodeProviderJSON(baseURL: "http://localhost:11234", model: served,
                                                 budget: budget, entries: [other])
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let config = try XCTUnwrap(root["config"] as? [String: Any])
        let selection = try XCTUnwrap(config["defaultModelSelection"] as? [String: Any])
        XCTAssertEqual(selection["modelId"] as? String, served)
        let providerRules = try XCTUnwrap((config["providerConfigRules"] as? [String: Any])?["providerRules"] as? [[String: Any]])
        let provider = try XCTUnwrap(providerRules.first)
        XCTAssertEqual(provider["providerName"] as? String, "mlx-serve")
        let providerConfig = try XCTUnwrap(provider["config"] as? [String: Any])
        XCTAssertEqual(providerConfig["personalModelIds"] as? [String], [served, "other"])
        XCTAssertEqual((providerConfig["api"] as? [String: Any])?["baseUrl"] as? String, "http://localhost:11234/v1")
        let rules = try XCTUnwrap((config["modelConfigRules"] as? [String: Any])?["providerModelRules"] as? [[String: Any]])
        let first = try XCTUnwrap(rules.first?["config"] as? [String: Any])
        XCTAssertEqual(rules.first?["modelId"] as? String, served)
        XCTAssertEqual((first["properties"] as? [String: Any])?["contextWindow"] as? Int, budget.context)
    }

    func testZCodeGuardsAMissingBinaryOnlyInTheLauncherScript() throws {
        let script = LauncherCLI.zcode.scriptBody("http://localhost:11234", "m", "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains("exit 127"), script)
        XCTAssertTrue(script.contains("zcode \"$@\""), script)
        let tab = try XCTUnwrap(tabs.first { $0.id == "zcode" })
        // Pasted into the user's own interactive shell: an `exit` closes it.
        XCTAssertFalse(tab.command.contains("exit"), tab.command)
        XCTAssertTrue(tab.command.contains("ZCODE_PERSONAL_PROVIDER_CONFIG_FILE"), tab.command)
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/zcode/provider_config.json <<'EOF'"), tab.command)
    }

    func testTabsHaveStableIdsInLauncherOrder() {
        XCTAssertEqual(tabs.map(\.id),
                       ["claude", "pi", "omp", "opencode", "codex", "hermes", "aider", "fx", "grok", "zcode"],
                       "same CLIs, same order as the DMG launcher dropdown")
        for tab in tabs {
            XCTAssertFalse(tab.command.isEmpty, tab.id)
            XCTAssertFalse(tab.installHint.isEmpty, tab.id)
        }
    }

    /// The two surfaces must offer the SAME CLIs in the SAME order — a CLI the
    /// launcher gains that the panel never shows is the silent-hole class.
    func testPanelAndLauncherOfferTheSameCLIs() {
        XCTAssertEqual(tabs.map(\.id), CLILauncher.candidateIds)
    }

    func testPlainShellLauncherNeedsNoServerAndKeepsTheShellAlive() {
        let shell = LauncherCLI.shell
        XCTAssertFalse(shell.requiresServer)
        let script = shell.scriptBody("http://localhost:11234", "m1", "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains("cd '/tmp'"), script)
        // Without an exec the script would run to the end and the row would
        // close the moment it opened.
        XCTAssertTrue(script.contains("exec"), script)
    }

    func testProjectShellEntersQuotedFolderAndStopsIfItDisappears() throws {
        let root = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
            .appendingPathComponent("Sam's project \(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let command = CLILauncher.workspaceCommand(root.path)
        XCTAssertEqual(try shell(command + "\nprintf %s \"$PWD\""), root.path)
        try FileManager.default.removeItem(at: root)
        XCTAssertEqual(try shell(command + "\nprintf started"), "")
    }

    /// The plain shell rides beside the detected CLIs but is not a candidate:
    /// there is no binary to probe and no instructions tab for it.
    func testShellIsOfferedButNotDetected() {
        XCTAssertFalse(CLILauncher.candidateIds.contains("shell"))
        XCTAssertEqual(CLILauncher.offered(detected: [.claudeCode]).map(\.id),
                       ["claude", "shell"])
    }

    func testLauncherProbeDrainsNoisyShellAndTimesOut() async {
        let noisy = await CLILauncher.probe("printf '%1048576s' x >&2; printf '%1048576s\\n' x; echo codex=/bin/sh", timeout: 4)
        XCTAssertTrue(noisy?.hasSuffix("codex=/bin/sh\n") == true)
        let start = ContinuousClock.now
        let hung = await CLILauncher.probe("exec /bin/sleep 10", timeout: 0.2)
        XCTAssertNil(hung)
        XCTAssertLessThan(start.duration(to: .now), .seconds(3))
    }

    func testProbeWithClosedOutputStillEnforcesTimeout() async throws {
        let marker = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: marker) }
        let script = "exec >/dev/null; /bin/sleep 1; echo late > " + AgentConfigs.shellArg(marker.path)
        _ = await CLILauncher.probe(script, timeout: 0.3)
        try await Task.sleep(for: .seconds(1))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testTimedOutProbeCannotKeepRunningAfterIgnoringTerm() async throws {
        let marker = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: marker) }
        let script = "trap '' TERM; /bin/sleep 1; echo late > " + AgentConfigs.shellArg(marker.path)
        _ = await CLILauncher.probe(script, timeout: 0.3)
        try await Task.sleep(for: .seconds(1))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testMissingLaunchersOfferInstallationEvenWhenStopped() {
        let rows = CLILauncher.menuRows(available: [.shell], state: .complete)
        XCTAssertEqual(rows.map(\.id), ["claude", "codex", "shell"])
        XCTAssertEqual(rows.map(\.action), [.install("npm install -g @anthropic-ai/claude-code"),
                                           .install("npm install -g @openai/codex"), .launch])
        XCTAssertTrue(rows.allSatisfy { $0.isEnabled(serverRunning: false) })
        XCTAssertEqual(rows[0].title, L10n.format("%@ — Install…", "Claude Code"))
        XCTAssertEqual(rows[1].title, L10n.format("%@ — Install…", "Codex"))
    }

    func testInstalledLaunchersReplaceGuidesAndKeepTheirPaths() throws {
        var installed = LauncherCLI.codex
        installed.resolvedPath = "/Applications/Codex.app/Contents/Resources/codex"
        let rows = CLILauncher.menuRows(available: [.pi, installed, .shell], state: .complete)
        XCTAssertEqual(rows.map(\.id), ["claude", "pi", "codex", "shell"])
        let codex = try XCTUnwrap(rows.first { $0.id == "codex" })
        XCTAssertEqual(codex.cli.resolvedPath, installed.resolvedPath)
        XCTAssertEqual(codex.action, .launch)
        XCTAssertFalse(codex.isEnabled(serverRunning: false))
        XCTAssertTrue(codex.isEnabled(serverRunning: true))
        XCTAssertTrue(CLILauncher.menuRows(available: [.claudeCode, .codex, .shell], state: .complete)
            .allSatisfy { $0.action == .launch })
    }

    func testEveryOtherLauncherStillRequiresTheServer() {
        for cli in [LauncherCLI.claudeCode, .pi, .omp, .opencode, .codex, .hermes, .aider, .fx, .grok, .zcode] {
            XCTAssertTrue(cli.requiresServer, cli.id)
        }
    }

    func testClaudeTabExportsTheEnvAndLaunches() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "claude" })
        // Verbatim reuse of the launcher's env block — the drift guard.
        XCTAssertTrue(tab.command.contains(AgentConfigs.claudeCodeExports(
            baseURL: "http://localhost:11234", model: "gemma-4-e4b-it-4bit", budget: budget)))
        XCTAssertTrue(tab.command.contains("claude --model gemma-4-e4b-it-4bit"))
    }

    /// pi has no env-var/flag route for a custom base URL — a models.json is
    /// required — but `PI_CODING_AGENT_DIR` relocates the whole config dir. We
    /// use a dedicated dir so the instructions NEVER overwrite a user's real
    /// `~/.pi/agent/models.json` (a `cat >` there would destroy any providers
    /// they already configured).
    func testPiTabWritesAnIsolatedConfigDirNeverTheUsersRealOne() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "pi" })
        XCTAssertTrue(tab.command.contains("mkdir -p ~/.mlx-serve/pi"))
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/pi/models.json <<'EOF'"),
                      "heredoc must be quoted or the shell expands the JSON's contents")
        XCTAssertTrue(tab.command.contains(#"export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/pi""#))
        // The embedded config is the launcher's builder output, byte for byte.
        XCTAssertTrue(tab.command.contains(AgentConfigs.piModelsJSON(
            baseURL: "http://localhost:11234", model: "gemma-4-e4b-it-4bit", budget: budget)))
        XCTAssertTrue(tab.command.contains("pi --provider mlx --model gemma-4-e4b-it-4bit"))
        // The budget the server advertised travels into the user's config.
        XCTAssertTrue(tab.command.contains("\"contextWindow\": 90112"))
        // The non-clobber guarantee itself.
        XCTAssertFalse(tab.command.contains("~/.pi"), "must never touch the user's real pi config")
    }

    /// The DMG one-click launcher must make the same non-clobber move: its
    /// script exports PI_CODING_AGENT_DIR at the SAME dir the instructions use,
    /// or the two surfaces configure two different pis.
    func testDMGLauncherUsesTheSameIsolatedPiConfigDir() {
        let script = LauncherCLI.pi.scriptBody("http://localhost:11234", "gemma-4-e4b-it-4bit",
                                               "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains(#"export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/pi""#), script)
        XCTAssertTrue(script.contains("pi --provider mlx --model gemma-4-e4b-it-4bit"))
    }

    /// opencode needs NO file at all: `OPENCODE_CONFIG_CONTENT` carries the
    /// config inline and MERGES over the user's global/project config (docs:
    /// "Configuration files are merged together, not replaced"), so their own
    /// settings and plugins keep working with our provider added on top.
    func testOpencodeTabInlinesTheConfigWithNoFileWrites() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "opencode" })
        let json = AgentConfigs.opencodeJSON(
            baseURL: "http://localhost:11234", model: "gemma-4-e4b-it-4bit", budget: budget)
        XCTAssertTrue(tab.command.contains("export OPENCODE_CONFIG_CONTENT='\(json)'"))
        // No root --model flag: the model is pinned in the config.
        XCTAssertTrue(tab.command.contains("\nopencode --standalone"), tab.command)
        XCTAssertFalse(tab.command.contains("--model mlx/"), tab.command)
        XCTAssertTrue(json.contains(#""model": "mlx/gemma-4-e4b-it-4bit""#), json)
        // No file mechanism left — nothing to create, nothing to clobber.
        XCTAssertFalse(tab.command.contains("cat >"), tab.command)
        XCTAssertFalse(tab.command.contains("opencode.json"), tab.command)
        // The inline export is single-quoted; a quote INSIDE the JSON would
        // truncate it silently in the user's shell.
        XCTAssertFalse(json.contains("'"), "opencodeJSON must stay single-quote-free")
    }

    /// The DMG one-click launcher makes the same move: inline env var in the
    /// script, no prepareConfig side-effect writing temp files.
    func testDMGLauncherInlinesTheOpencodeConfigToo() {
        XCTAssertNil(LauncherCLI.opencode.prepareConfig,
                     "no file writes — the config rides OPENCODE_CONFIG_CONTENT")
        let script = LauncherCLI.opencode.scriptBody("http://localhost:11234",
                                                     "gemma-4-e4b-it-4bit", "cd '/tmp'", budget, [])
        let json = AgentConfigs.opencodeJSON(
            baseURL: "http://localhost:11234", model: "gemma-4-e4b-it-4bit", budget: budget)
        XCTAssertTrue(script.contains("export OPENCODE_CONFIG_CONTENT='\(json)'"), script)
        XCTAssertTrue(script.contains("\nopencode --standalone \"$@\""), script)
        XCTAssertFalse(script.contains("--version"), "nothing probes the installed OpenCode")
    }

    /// A terminal row saved under the retired `opencode2` id still starts OpenCode.
    func testASavedOpencode2RowStartsOpenCode() {
        XCTAssertEqual(CLILauncher.cli(id: "opencode2")?.id, "opencode")
        XCTAssertNil(CLILauncher.cli(id: "nonesuch"))
    }

    /// omp (oh-my-pi) is a pi fork with its own config tree: models.yml (YAML,
    /// not models.json) under the agent dir. The env read is still pi's
    /// PI_CODING_AGENT_DIR spelling (measured on omp v17 — the changelog's
    /// OMP_ rename reached only its help text), so both spellings are
    /// exported. Same isolation move as pi — never the user's real ~/.omp.
    func testOmpTabWritesAnIsolatedConfigDirNeverTheUsersRealOne() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "omp" })
        XCTAssertTrue(tab.command.contains("mkdir -p ~/.mlx-serve/omp"))
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/omp/models.yml <<'EOF'"))
        XCTAssertTrue(tab.command.contains(#"export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp""#))
        XCTAssertTrue(tab.command.contains(#"export OMP_CODING_AGENT_DIR="$HOME/.mlx-serve/omp""#))
        XCTAssertTrue(tab.command.contains(AgentConfigs.ompModelsYML(
            baseURL: "http://localhost:11234", model: "gemma-4-e4b-it-4bit", budget: budget)))
        XCTAssertTrue(tab.command.contains("omp --model mlx/gemma-4-e4b-it-4bit"))
        XCTAssertTrue(tab.command.contains("contextWindow: 90112"))
        XCTAssertFalse(tab.command.contains("~/.omp"), "must never touch the user's real omp config")
    }

    func testDMGLauncherUsesTheSameIsolatedOmpConfigDir() {
        let script = LauncherCLI.omp.scriptBody("http://localhost:11234", "gemma-4-e4b-it-4bit",
                                                "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains(#"export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp""#), script)
        XCTAssertTrue(script.contains("omp --model mlx/gemma-4-e4b-it-4bit"))
    }

    /// omp's models.yml is a STATIC chat-capable list — deliberately NOT
    /// omp's openai-models-list discovery, which would put every media model
    /// in the coding agent's picker at omp's 128k default context. Each entry
    /// carries its own budget.
    func testOmpConfigBakesTheChatEntriesStatically() {
        let entries = [
            AgentModelEntry(id: "m1", budget: .init(context: 4096, output: 1024, compactionReserve: 1024), vision: false),
            AgentModelEntry(id: "m2", budget: .init(context: 262144, output: 65536, compactionReserve: 20000), vision: true),
        ]
        let yml = AgentConfigs.ompModelsYML(
            baseURL: "http://localhost:11234", defaultModel: "m1", entries: entries)
        XCTAssertFalse(yml.contains("discovery"), yml)
        XCTAssertTrue(yml.contains("baseUrl: http://localhost:11234/v1"), yml)
        XCTAssertTrue(yml.contains("api: openai-completions"), yml)
        XCTAssertTrue(yml.contains("contextWindow: 4096"), yml)
        XCTAssertTrue(yml.contains("contextWindow: 262144"), yml)
        XCTAssertTrue(yml.contains("maxTokens: 65536"), yml)
        XCTAssertTrue(yml.contains("input: [text, image]"), yml)
        XCTAssertTrue(yml.contains("thinkingFormat: openai"), yml)
        XCTAssertTrue(yml.contains("reasoningDisableMode: none-effort"), yml)
        XCTAssertTrue(yml.contains("efforts: [minimal, low, medium, high, xhigh]"), yml)
    }

    /// Tab and launcher share the overrides and the instructions gate; neither writes into ~/.codex.
    func testCodexTabAndLauncherShareTheOverridesAndGate() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "codex" })
        let args = AgentConfigs.codexConfigArgs(baseURL: "http://localhost:11234",
                                                model: "gemma-4-e4b-it-4bit", budget: budget)
        let script = LauncherCLI.codex.scriptBody("http://localhost:11234",
                                                  "gemma-4-e4b-it-4bit", "", budget, [])
        for surface in [tab.command, script] {
            XCTAssertTrue(surface.contains(AgentConfigs.codexLaunchGate(args: args)), surface)
            XCTAssertTrue(surface.contains("codex_launch"), surface)
            XCTAssertFalse(surface.contains("export CODEX_HOME"), surface)
            XCTAssertFalse(surface.contains("> ~/.codex"), "nothing writes into the user's Codex home")
            XCTAssertFalse(surface.contains("mkdir -p ~/.codex"), surface)
        }
    }

    func testCodexConfigArgsOmitsTheContextWhenUnknown() {
        let zero = AgentConfigs.codexConfigArgs(baseURL: "http://x:1", model: "m1",
                                                budget: AgentBudget.Budget(context: 0, output: 0, compactionReserve: 1024))
        XCTAssertFalse(zero.contains("model_context_window"), zero)
        XCTAssertTrue(zero.contains(#"-c 'model_providers.mlx.base_url="http://x:1/v1"'"#), zero)
    }

    /// Byte-identical to launch.zig's "codex overrides escape a model id" test.
    func testCodexConfigArgsEscapeForTOMLThenShell() {
        let args = AgentConfigs.codexConfigArgs(baseURL: "http://x:1", model: #"o'ne"il\m"#,
                                                budget: AgentBudget.Budget(context: 0, output: 0, compactionReserve: 1024))
        XCTAssertTrue(args.hasPrefix(#"-c 'model="o'\''ne\"il\\m"' -c 'model_provider="mlx"'"#), args)
    }

    func testModelArgsAreQuotedOnlyWhenNeeded() {
        XCTAssertEqual(AgentConfigs.shellArg("mlx/ok-m1"), "mlx/ok-m1")
        XCTAssertEqual(AgentConfigs.shellArg("a b'c"), #"'a b'\''c'"#)
    }

    /// Both launch surfaces must resolve the bundled CLI without a PATH entry.
    func testCodexLaunchFallsBackToTheDesktopAppBundledBinary() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "codex" })
        let script = LauncherCLI.codex.scriptBody("http://localhost:11234", "m1",
                                                  "", budget, [])
        for surface in [tab.command, script] {
            XCTAssertTrue(surface.contains(AgentConfigs.codexBinResolver), surface)
            XCTAssertTrue(surface.contains("\"$CODEX_BIN\""), surface)
            XCTAssertFalse(surface.contains("\ncodex\n"), "bare codex would miss the bundled binary")
        }

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("codex probe \(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        // Keep installed apps out of the probe.
        let isolated = AgentConfigs.codexBinResolver
            .replacingOccurrences(of: "\"/Applications/", with: "\"$HOME/system/Applications/")
        let home = AgentConfigs.shellArg(tmp.path)
        for path in LauncherCLI.codex.fallbackPaths {
            let relative = path.hasPrefix("$HOME") ? String(path.dropFirst(5)) : "/system" + path
            let bin = URL(fileURLWithPath: tmp.path + relative)
            try FileManager.default.createDirectory(at: bin.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("#!/bin/sh\n".utf8).write(to: bin)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: bin.path)
            let resolved = try shell("HOME=\(home); PATH=/usr/bin:/bin\n\(isolated)\nprintf %s \"$CODEX_BIN\"")
            XCTAssertEqual(resolved, bin.path)
            try FileManager.default.removeItem(at: bin)
        }
    }

    /// The menu must probe both bundle layouts.
    func testCodexDetectionProbesTheAppBundles() {
        XCTAssertEqual(LauncherCLI.codex.fallbackPaths.count, 8)
        XCTAssertTrue(LauncherCLI.codex.fallbackPaths.contains(
            "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"))
        XCTAssertTrue(LauncherCLI.codex.fallbackPaths.contains(
            "/Applications/ChatGPT.app/Contents/Resources/codex"))
        for cli in [LauncherCLI.claudeCode, .pi, .omp, .opencode, .hermes, .aider, .fx, .grok, .zcode] {
            XCTAssertTrue(cli.fallbackPaths.isEmpty, cli.id)
        }
    }

    func testCodexConfigTargetsOurResponsesAPIAndCarriesTheContext() {
        let args = AgentConfigs.codexConfigArgs(
            baseURL: "http://localhost:11234", model: "m1", budget: budget)
        XCTAssertTrue(args.contains(#"-c 'model_providers.mlx.wire_api="responses"'"#), args)
        XCTAssertTrue(args.contains(#"-c 'model_providers.mlx.base_url="http://localhost:11234/v1"'"#), args)
        XCTAssertTrue(args.contains("-c model_context_window=\(budget.context)"), args)
        XCTAssertTrue(args.contains(#"-c 'model="m1"'"#), args)
        XCTAssertTrue(args.contains(#"-c 'model_provider="mlx"'"#), args)
        XCTAssertFalse(args.contains("env_key"), "keyless — loopback is exempt from --api-key")
    }

    /// hermes reads its whole tree from HERMES_HOME (hermes_constants.py) —
    /// the same config.yaml + .env pair the sandbox materializes in-guest,
    /// relocated to a dedicated dir on the host.
    func testHermesTabWritesAnIsolatedHermesHome() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "hermes" })
        XCTAssertTrue(tab.command.contains("mkdir -p ~/.mlx-serve/hermes"))
        XCTAssertTrue(tab.command.contains(#"export HERMES_HOME="$HOME/.mlx-serve/hermes""#))
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/hermes/config.yaml <<'EOF'"))
        // The .env is the first-run wizard kill switch (OPENAI_BASE_URL set).
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/hermes/.env <<'ENVEOF'"))
        XCTAssertTrue(tab.command.contains("OPENAI_BASE_URL=http://localhost:11234/v1"))
        XCTAssertFalse(tab.command.contains("~/.hermes"), "must never touch the user's real hermes config")
    }

    func testDMGLauncherUsesTheSameIsolatedHermesHome() {
        let script = LauncherCLI.hermes.scriptBody("http://localhost:11234", "gemma-4-e4b-it-4bit",
                                                   "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains(#"export HERMES_HOME="$HOME/.mlx-serve/hermes""#), script)
    }

    /// aider is pure env vars (OPENAI_API_BASE) plus a litellm metadata file
    /// that tells it the real context window — without it aider assumes its
    /// own defaults for unknown openai/<id> models.
    func testAiderTabExportsEnvAndWritesTheMetadataFile() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "aider" })
        XCTAssertTrue(tab.command.contains("export OPENAI_API_BASE='http://localhost:11234/v1'"))
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/aider/model-metadata.json <<'EOF'"))
        XCTAssertTrue(tab.command.contains("aider --model openai/gemma-4-e4b-it-4bit"))
        XCTAssertTrue(tab.command.contains("--model-metadata-file ~/.mlx-serve/aider/model-metadata.json"))
        XCTAssertTrue(tab.command.contains("\"max_input_tokens\": 90112"))
    }

    func testAiderMetadataDeclaresEveryChatEntryWithItsOwnBudget() throws {
        let entries = [
            AgentModelEntry(id: "m1", budget: .init(context: 4096, output: 1024, compactionReserve: 1024), vision: false),
            AgentModelEntry(id: "m2", budget: .init(context: 262144, output: 65536, compactionReserve: 20000), vision: true),
        ]
        let json = AgentConfigs.aiderModelMetadataJSON(
            model: "m1", budget: .init(context: 4096, output: 1024, compactionReserve: 1024), entries: entries)
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(json.utf8)) as? [String: [String: Any]])
        XCTAssertEqual(obj["openai/m1"]?["max_input_tokens"] as? Int, 4096)
        XCTAssertEqual(obj["openai/m2"]?["max_input_tokens"] as? Int, 262144)
        XCTAssertEqual(obj["openai/m2"]?["max_output_tokens"] as? Int, 65536)
        XCTAssertEqual(obj["openai/m1"]?["litellm_provider"] as? String, "openai")
    }

    /// fx reads custom providers only from `~/.fx/settings.json`: we own the
    /// `providers.mlx-serve` key there and leave everything else as found.
    func testFxSettingsMergeOwnsOnlyOurProvider() throws {
        let existing = #"{"provider":"gateway","models":{"gateway":"x/y"},"providers":{"other":{"base_url":"https://o/v1"},"mlx-serve":{"base_url":"stale"}}}"#
        let entries = [
            AgentModelEntry(id: "org/m1", budget: .init(context: 32768, output: 16384, compactionReserve: 8192), vision: false),
            AgentModelEntry(id: "org/m2", budget: .init(context: 262144, output: 65536, compactionReserve: 20000), vision: true),
        ]
        let json = try XCTUnwrap(AgentConfigs.fxSettingsJSON(
            existing: existing, baseURL: "http://127.0.0.1:11234", entries: entries))
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(obj["provider"] as? String, "gateway")
        XCTAssertEqual((obj["models"] as? [String: String])?["gateway"], "x/y")
        let providers = try XCTUnwrap(obj["providers"] as? [String: Any])
        XCTAssertEqual((providers["other"] as? [String: Any])?["base_url"] as? String, "https://o/v1")
        let ours = try XCTUnwrap(providers["mlx-serve"] as? [String: Any])
        XCTAssertEqual(ours["protocol"] as? String, "openai-chat-completions")
        XCTAssertEqual(ours["base_url"] as? String, "http://127.0.0.1:11234/v1")
        XCTAssertEqual((ours["auth"] as? [String: String])?["type"], "none")
        let m2 = try XCTUnwrap((ours["model_metadata"] as? [String: [String: Any]])?["org/m2"])
        XCTAssertEqual(m2["context_window"] as? Int, 262144)
        XCTAssertEqual(m2["max_output_tokens"] as? Int, 65536)
        XCTAssertEqual(m2["supports_tool_use"] as? Bool, true)
        XCTAssertEqual(m2["supports_vision"] as? Bool, true)
        XCTAssertFalse(json.contains(#"\/"#), "slashes in model ids stay unescaped")
    }

    func testFxSettingsMergeNeverReplacesAFileItCannotRead() {
        let entries = [AgentModelEntry(id: "m1", budget: budget, vision: false)]
        XCTAssertNotNil(AgentConfigs.fxSettingsJSON(existing: " \n", baseURL: "http://x:1", entries: entries))
        XCTAssertNil(AgentConfigs.fxSettingsJSON(existing: #"{"provider": "#, baseURL: "http://x:1", entries: entries))
        XCTAssertNil(AgentConfigs.fxSettingsJSON(existing: "[]", baseURL: "http://x:1", entries: entries))
    }

    /// Selection rides env, so the user's own default provider never moves.
    func testFxLauncherSelectsOurProviderByEnv() {
        let script = LauncherCLI.fx.scriptBody("http://localhost:11234", "org/m1", "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains("export FX_PROVIDER=mlx-serve\nexport FX_MODEL=org/m1\ncd '/tmp'\nfx \"$@\""), script)
        XCTAssertEqual(LauncherCLI.fx.resumeArgs, "--continue")
    }

    /// The panel writes a fresh settings file, never over an existing one.
    func testFxTabNeverOverwritesExistingSettings() throws {
        let tab = try XCTUnwrap(tabs.first { $0.id == "fx" })
        XCTAssertTrue(tab.command.contains("if [ -s ~/.fx/settings.json ]; then"), tab.command)
        XCTAssertTrue(tab.command.contains("FX_PROVIDER=mlx-serve FX_MODEL=gemma-4-e4b-it-4bit fx"), tab.command)
        XCTAssertTrue(tab.command.contains(#""context_window" : 90112"#), tab.command)
    }

    /// A dummy XAI_API_KEY fails grok's probe against xAI, so each model carries
    /// its own key; xAI-named helper models are pinned to the launched one.
    func testGrokConfigDeclaresEveryModelAndPinsTheHelpers() {
        let entries = [
            AgentModelEntry(id: "org/m1", budget: .init(context: 32768, output: 16384, compactionReserve: 8192), vision: false),
            AgentModelEntry(id: "org/m2", budget: .init(context: 262144, output: 65536, compactionReserve: 20000), vision: true),
        ]
        let toml = AgentConfigs.grokConfigTOML(baseURL: "http://127.0.0.1:11234", model: "org/m2", budget: budget, entries: entries)
        for key in ["default", "session_summary", "image_description", "prompt_suggestion"] {
            XCTAssertTrue(toml.contains("\(key) = \"org/m2\"\n"), key)
        }
        XCTAssertTrue(toml.contains("""
            [model."org/m1"]
            model = "org/m1"
            base_url = "http://127.0.0.1:11234/v1"
            name = "org/m1 (mlx-serve)"
            api_key = "mlx-serve"
            context_window = 32768
            max_completion_tokens = 16384
            supports_reasoning_effort = true
            """), toml)
        XCTAssertTrue(toml.contains("context_window = 262144\nmax_completion_tokens = 65536\n"), toml)
    }

    func testGrokLauncherAndTabUseTheSameIsolatedHome() throws {
        let script = LauncherCLI.grok.scriptBody("http://localhost:11234", "m1", "cd '/tmp'", budget, [])
        XCTAssertTrue(script.contains(#"export GROK_HOME="$HOME/.mlx-serve/grok""#), script)
        XCTAssertTrue(script.contains(#"grok "$@""#), script)
        XCTAssertEqual(LauncherCLI.grok.resumeArgs, "--continue")
        XCTAssertEqual(AgentSkills.linkPath(agentId: "grok"), "grok/skills/mlx-serve")
        let tab = try XCTUnwrap(tabs.first { $0.id == "grok" })
        XCTAssertTrue(tab.command.contains("cat > ~/.mlx-serve/grok/config.toml <<'EOF'"), tab.command)
        XCTAssertTrue(tab.command.contains(#"export GROK_HOME="$HOME/.mlx-serve/grok""#), tab.command)
        XCTAssertFalse(tab.command.contains("~/.grok"), "must never touch the user's real grok home")
    }

    /// A heredoc body containing its own delimiter line would truncate the
    /// config silently — assert the builders never emit one.
    func testHeredocBodiesNeverContainTheDelimiterLine() {
        for tab in tabs where tab.command.contains("<<'EOF'\n") {
            let body = tab.command
                .components(separatedBy: "<<'EOF'\n")[1]
                .components(separatedBy: "\nEOF")[0]
            XCTAssertFalse(body.split(separator: "\n").contains("EOF"), tab.id)
        }
    }

    /// The tray shows the one-click launcher where it can (DMG) and the
    /// instructions panel where it can't (MAS) — never both, never neither.
    func testInstructionsPanelReplacesTheLauncherExactlyWhereLaunchingIsGone() {
        XCTAssertTrue(CLISetupInstructions.replacesLauncher(features: .mas))
        XCTAssertFalse(CLISetupInstructions.replacesLauncher(features: .developerID))
    }

    func testLaunchedAgentsCarryTheServersKeyOnlyWhenOneIsSet() {
        defer { APIClient.localKey = "" }
        let url = "http://localhost:11234"
        APIClient.localKey = ""
        XCTAssertTrue(LauncherCLI.claudeCode.scriptBody(url, "m", "", budget, []).contains("ANTHROPIC_AUTH_TOKEN=mlx-serve"))
        XCTAssertFalse(LauncherCLI.codex.scriptBody(url, "m", "", budget, []).contains("env_key"))
        XCTAssertFalse(LauncherCLI.opencode.scriptBody(url, "m", "", budget, []).contains("apiKey"))
        XCTAssertFalse(CLILauncher.fullScript(baseURL: url, body: "x", key: "").contains(AgentConfigs.keyEnv))

        APIClient.localKey = "k"
        XCTAssertTrue(LauncherCLI.claudeCode.scriptBody(url, "m", "", budget, []).contains("ANTHROPIC_AUTH_TOKEN=k"))
        XCTAssertTrue(LauncherCLI.aider.scriptBody(url, "m", "", budget, []).contains("OPENAI_API_KEY=k"))
        let codex = LauncherCLI.codex.scriptBody(url, "m", "", budget, [])
        XCTAssertTrue(codex.contains("model_providers.mlx.env_key=\"MLX_SERVE_API_KEY\""), codex)
        XCTAssertFalse(codex.contains("=k"), "the key rides the env, never the command line")
        XCTAssertTrue(LauncherCLI.opencode.scriptBody(url, "m", "", budget, []).contains("\"apiKey\": \"k\""))
    }

    /// A key with every character the formats treat specially.
    private let nastyKey = #"!a'b"c\d$HOME e#f"#

    private func shell(_ script: String) throws -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = ["-c", script]
        p.environment = ["PATH": "/usr/bin:/bin"]
        let out = Pipe()
        p.standardOutput = out
        try p.run()
        p.waitUntilExit()
        return String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    }

    func testEveryShellPlacementCarriesTheKeyVerbatim() throws {
        let export = AgentConfigs.keyExport(nastyKey)
        XCTAssertEqual(try shell(export + "printf %s \"$MLX_SERVE_API_KEY\""), nastyKey)
        let claude = AgentConfigs.claudeCodeExports(baseURL: "http://h:1", model: "m", budget: budget, apiKey: nastyKey)
        XCTAssertEqual(try shell(claude + "\nprintf %s \"$ANTHROPIC_AUTH_TOKEN\""), nastyKey)
        defer { APIClient.localKey = "" }
        APIClient.localKey = nastyKey
        let body = CLILauncher.opencodeBody(baseURL: "http://h:1", model: "m", cdLine: "", budget: budget, entries: [])
        let line = try XCTUnwrap(body.components(separatedBy: "\nopencode --standalone").first)
        let json = try shell(line + "\nprintf %s \"$OPENCODE_CONFIG_CONTENT\"")
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let options = ((obj["provider"] as? [String: Any])?["mlx"] as? [String: Any])?["options"] as? [String: Any]
        XCTAssertEqual(options?["apiKey"] as? String, nastyKey)
    }

    func testConfigFilesCarryTheKeyInTheirOwnSyntax() throws {
        // pi reads `!cmd` and `$VAR` in a key; its escapes keep the key literal.
        XCTAssertEqual(AgentConfigs.piLiteral("!x$y"), "$!x$$y")
        XCTAssertEqual(AgentConfigs.piLiteral("mlx-serve"), "mlx-serve")
        let pi = AgentConfigs.piModelsJSON(baseURL: "http://h:1", model: "m", budget: budget, apiKey: nastyKey)
        let piObj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(pi.utf8)) as? [String: Any])
        let mlx = (piObj["providers"] as? [String: Any])?["mlx"] as? [String: Any]
        XCTAssertEqual(mlx?["apiKey"] as? String, AgentConfigs.piLiteral(nastyKey))
        let ext = AgentConfigs.piModelsExtensionJS(baseURL: "http://h:1", apiKey: nastyKey)
        XCTAssertTrue(ext.contains("const API_KEY = \(AgentConfigs.quoted(nastyKey));"), "the fetch header sends the raw key")
        XCTAssertTrue(ext.contains("apiKey: \(AgentConfigs.quoted(AgentConfigs.piLiteral(nastyKey))),"))
        // omp resolves an env var by name and runs `!cmd`, so a keyed launch names ours.
        XCTAssertTrue(AgentConfigs.ompModelsYML(baseURL: "http://h:1", defaultModel: "m", entries: [], keyed: true)
            .contains("apiKey: MLX_SERVE_API_KEY"))
        XCTAssertTrue(AgentConfigs.ompModelsYML(baseURL: "http://h:1", defaultModel: "m", entries: [])
            .contains("apiKey: mlx-serve"))
        XCTAssertTrue(AgentConfigs.grokConfigTOML(baseURL: "http://h:1", model: "m", budget: budget, entries: [], apiKey: nastyKey)
            .contains("api_key = \(AgentConfigs.quoted(nastyKey))"))
        let zcode = AgentConfigs.zcodeProviderJSON(baseURL: "http://h:1", model: "m", budget: budget, entries: [], apiKey: nastyKey)
        let zObj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(zcode.utf8)) as? [String: Any])
        let rules = ((zObj["config"] as? [String: Any])?["providerConfigRules"] as? [String: Any])?["providerRules"] as? [[String: Any]]
        let access = (rules?.first?["config"] as? [String: Any])?["access"] as? [String: Any]
        XCTAssertEqual(access?["apiKey"] as? String, nastyKey)
        XCTAssertTrue(AgentConfigs.hermesConfigYAML(baseURL: "http://h:1", apiKey: nastyKey, model: "m", budget: budget, entries: [])
            .contains("api_key: \(AgentConfigs.quoted(nastyKey))"))
        // python-dotenv expands `${VAR}` outside single quotes.
        XCTAssertEqual(AgentConfigs.dotenvValue("mlx-serve"), "mlx-serve")
        XCTAssertEqual(AgentConfigs.dotenvValue("a b$c"), "'a b$c'")
        XCTAssertEqual(AgentConfigs.dotenvValue("a'b"), AgentConfigs.quoted("a'b"))
    }

    func testInstructionsCarryTheKeyWhenTheServerHasOne() throws {
        let keyed = CLISetupInstructions.tabs(baseURL: "http://localhost:11234", servedModelId: "m",
                                              budget: budget, apiKey: "k")
        func cmd(_ id: String) throws -> String { try XCTUnwrap(keyed.first { $0.id == id }).command }
        XCTAssertTrue(try cmd("codex").hasPrefix("export MLX_SERVE_API_KEY=k\n"))
        XCTAssertTrue(try cmd("codex").contains("env_key"))
        XCTAssertTrue(try cmd("omp").hasPrefix("export MLX_SERVE_API_KEY=k\n"))
        XCTAssertTrue(try cmd("claude").contains("ANTHROPIC_AUTH_TOKEN=k"))
        XCTAssertTrue(try cmd("aider").contains("OPENAI_API_KEY=k"))
        XCTAssertTrue(try cmd("opencode").contains("\"apiKey\": \"k\""))
        XCTAssertTrue(try cmd("hermes").contains("OPENAI_API_KEY=k"))
        XCTAssertFalse(tabs.contains { $0.command.contains(AgentConfigs.keyEnv) }, "no key, no export")
    }

    func testOnlyFxIsRefusedAndOnlyByAStrictRunningServer() {
        var strict = ServerOptions()
        strict.apiKey = "k"; strict.apiKeyStrict = true
        XCTAssertNotNil(TerminalSessionStore.keylessRefusal(.fx, launched: strict))
        XCTAssertNil(TerminalSessionStore.keylessRefusal(.fx, launched: nil), "a stopped server refuses nothing")
        var keyless = strict
        keyless.apiKey = " "
        XCTAssertNil(TerminalSessionStore.keylessRefusal(.fx, launched: keyless))
        XCTAssertNil(TerminalSessionStore.keylessRefusal(.claudeCode, launched: strict))
    }

    func testAgentConfigDirsAreOwnerOnly() throws {
        let dir = NSTemporaryDirectory() + "mlx-private-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: dir) }
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o755])
        XCTAssertEqual(CLILauncher.privateConfigDir(dir), dir)
        let mode = try FileManager.default.attributesOfItem(atPath: dir)[.posixPermissions] as? Int
        XCTAssertEqual(mode, 0o700)
    }
}
