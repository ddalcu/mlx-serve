import Foundation
import AppKit
import Darwin

@MainActor
class ServerManager: ObservableObject {
    @Published var status: ServerStatus = .stopped
    @Published var modelInfo: ModelInfo?
    /// Plan 05 Phase G — full registry snapshot, refreshed on the slow-poll
    /// loop. UI uses this for the "Loaded Models" section and the model
    /// picker. First entry mirrors `modelInfo` (server sorts default first).
    @Published var allModels: [ModelInfo] = [] {
        didSet {
            if let chatGLP, !allModels.contains(where: { $0.glpID == chatGLP.id }) { self.chatGLP = nil }
        }
    }
    @Published var chatGLP: GLPVariant?
    /// Each model mid-load, by path, whichever client asked for it, while the server process is up.
    @Published private(set) var loadProgress: [String: LoadProgress] = [:]
    private var loadsInFlight = 0
    /// `/props` `registry_generation` as last read (`modelListMoved`).
    private var seenRegistryGeneration: UInt64?
    private var loadProgressPoll: Task<Void, Never>?
    /// LAN peers running with --api-key that we hold no working key for.
    @Published var lanPeersNeedingKey: [String] = []
    /// Every LAN peer, with what it says about itself (its kind, a Thunderbolt pair it leads).
    @Published var lanPeers: [String: LanPeer] = [:]
    /// Chat target when the user picked a LAN model in the tray: the remote
    /// routing id (`<model>@<peer>`). nil = the local server's default model.
    /// Persisted so the choice survives relaunch; cleared by picking a local
    /// model. The local server (running with --lan-discover) proxies requests
    /// naming this id to the hosting peer.
    @Published var lanChatModelId: String? = UserDefaults.standard.string(forKey: "lanChatModelId") {
        didSet { UserDefaults.standard.set(lanChatModelId, forKey: "lanChatModelId") }
    }
    /// The model id chat requests should carry: the LAN selection when set,
    /// else the local default. Every chat surface reads THIS, never
    /// `modelInfo?.name` directly, so a LAN selection applies everywhere.
    var chatModelId: String? { lanChatModelId ?? residentChatModel?.name }
    /// The model a chat REQUEST names: the picker's selection, the local pick by
    /// PATH (the server cold-loads it, or waits out a load in flight). Never the
    /// bare alias while something is picked: a headless server has no default.
    func chatRequestModelId(selectedPath: String) -> String? {
        if let lanChatModelId { return lanChatModelId }
        if let chatGLP, chatGLP.path == selectedPath { return chatGLP.id }
        return selectedPath.isEmpty ? residentChatModel?.name : selectedPath
    }
    /// Metadata for the chat model (context length, vision, architecture):
    /// the LAN entry when one is selected and discovered, else the local
    /// model that can actually hold a conversation.
    var chatModelInfo: ModelInfo? {
        if let lan = lanChatModelId, let info = allModels.first(where: { $0.name == lan }) { return info }
        return residentChatModel
    }
    /// This server answers the chat (no provider, no LAN peer), so its generation defaults apply.
    var chatIsLocal: Bool { chatModelInfo?.provider == nil && lanChatModelId == nil }
    /// The local entry that can ANSWER a chat request. Also the benchmark
    /// target: `modelInfo` is whatever loaded first (an image model counts),
    /// and a LAN entry would measure another Mac under this one's hardware row.
    var residentChatModel: ModelInfo? {
        if let m = modelInfo, m.servesChat, m.loaded { return m }
        return allModels.first { $0.servesChat && $0.loaded && $0.lanPeer == nil }
    }
    /// Discovered LAN models advertising `capability` ("chat", "image",
    /// "video", "music", "audio", "3d"). Empty when the server is down or
    /// discovery is off — pickers then show local models only.
    /// What is resident on THIS Mac — the tray's "In Memory" list. A remote
    /// row (LAN peer or provider) may report `loaded` from where it runs, but
    /// nothing here holds it and nothing here can eject it.
    var residentModels: [ModelInfo] {
        allModels.filter { $0.loaded && $0.lanPeer == nil }
    }

    func lanModels(capability: String) -> [ModelInfo] {
        var choices: [ModelInfo] = []
        var indices: [String: Int] = [:]
        for model in allModels where model.lanAdvertises(capability) {
            if let index = indices[model.name] {
                if model.provider != nil { choices[index] = model }
            } else {
                indices[model.name] = choices.count
                choices.append(model)
            }
        }
        return choices
    }

    func loraDirectory(modelID: String?, capability: String) -> String? {
        guard let modelID else { return allModels.first { $0.lanPeer == nil }?.loraDirectory }
        return lanModels(capability: capability).first { $0.name == modelID }?.loraDirectory
    }
    @Published var memoryInfo: MemoryInfo?
    /// What the server's measured spec-decode cost model resolved for the
    /// resident model. nil = the per-silicon tables applied.
    @Published var specCost: SpecCostInfo?
    @Published var batching: BatchingInfo?
    /// The Thunderbolt cluster this server hosts, from `/props`; nil when it hosts none.
    @Published var cluster: ClusterInfo?
    @Published var port: UInt16 = 11234
    @Published var currentModelPath: String = ""
    @Published var lastError: String = ""

    private var process: Process?
    private var healthTimer: Timer?
    private var healthTask: Task<Void, Never>?
    private var pollSource: DispatchSourceTimer?
    let api = APIClient()
    /// What this server serves, counted day by day for the dashboard: polled for as long as the process runs. The one
    /// reader of `/metrics.json`: the tray and the chat window's strip both show its rates.
    private(set) lazy var usage = UsageTracker { [weak self] in
        guard let self else { return nil }
        return try? await self.api.fetchThroughput(port: self.port)
    }
    /// True while the tray popover is on screen. Drives the live /props
    /// ticker — when the popover is closed there's nothing to render, so we
    /// stop polling entirely instead of burning 3 s ticks in the background.
    /// Toggled via `setMenuVisible(_:)` from `StatusMenuView`'s
    /// `onAppear`/`onDisappear`.
    private var menuIsVisible = false

    /// Off-main raw stderr buffer. **There is no `@Published` mirror.**
    let logBuffer = ThrottledLogBuffer(maxBytes: serverLogMaxBytes)
    /// Hard cap on the retained stderr tail shown in the Server Log window.
    /// Was 64 KB (~800 lines) — a single chunked-prefill trace or a model-load
    /// dump scrolled everything else away. The FULL history now lives on disk
    /// at `~/.mlx-serve/logs/mlx-serve-<port>.log` (32 MB, rotating); this is
    /// just the live tail, so it only needs to be big enough to read back a
    /// long agent session. `ThrottledLogBuffer` trims with hysteresis, so the
    /// raised cap costs one amortized copy per 256 KB appended, not one scan
    /// per write.
    nonisolated static let serverLogMaxBytes = 1_048_576           // 1 MB retained tail

    /// Snapshot of the ServerOptions used the last time `start()` was called.
    /// Settings UI compares this against the current options to decide whether
    /// the restart banner should appear.
    @Published var lastLaunchedOptions: ServerOptions?

    /// What the last launch ran, replayed as is when a crash is restarted.
    private var lastLaunchArgs: [String] = []
    /// When the server last became `.running`: a load's own time is not uptime.
    private var runningSince = Date()
    private var crashRestart = CrashRestartPolicy()
    private var restartTask: Task<Void, Never>?
    var restartPending: Bool { restartTask != nil }
    /// Read at each exit, so the Settings toggle applies to the server already running.
    var restartOnCrash: () -> Bool = { ServerOptions.load().restartOnCrash }

    var baseURL: String { "http://localhost:\(port)" }

    /// Diff base for the Settings restart banner + per-row dirty dots: the
    /// last-launched options while the process is LIVE, nil once it stops or
    /// errors out. A dead server has nothing to restart — edited launch
    /// flags simply apply on the next start, so showing "Restart Now" there
    /// is a lie (live bite: the banner appeared on a stopped server).
    var liveLaunchedOptions: ServerOptions? {
        switch status {
        case .running, .starting: return lastLaunchedOptions
        case .stopped, .error: return nil
        }
    }

    /// True when the user has edited any server-launch field since the running
    /// process was started. Per-request defaults never trigger this — they
    /// apply on the next chat request. Always false for a stopped server.
    func needsRestartFor(_ current: ServerOptions) -> Bool {
        guard let last = liveLaunchedOptions else { return false }
        return !last.serverLaunchEquals(current)
    }

    func start(modelPath: String, options: ServerOptions) {
        guard status != .running, status != .starting else { return }
        cancelCrashRestart()

        let resolvedModel = Self.launchModelPath(modelPath)
        currentModelPath = resolvedModel

        var args = ["--model", resolvedModel]
        // Discover the user's WHOLE model library at startup so `/v1/models`
        // matches the app's model dropdown — not just the selected model's org
        // folder. The server scans the models root two levels deep
        // (`<root>/<org>/<model>`); the selected model still loads via `--model`
        // and dedups against its discovered entry by path. (Was: the selected
        // model's parent dir, which scoped discovery to one org.)
        args += options.toCLIArgs(modelDirs: Self.launchModelDirs(selectedModel: resolvedModel))
        launch(args: args, options: options)
    }

    /// Should a chat surface hot-load the selected model before its turn?
    /// True exactly when: the server is running, it was launched HEADLESS
    /// (media-first — no `--model`, so the registry has NO default and the
    /// "mlx-serve" alias 503s with no_model), no chat model is resident (an unload
    /// or idle eviction drops the default, so a once-per-process latch 503'd),
    /// and the app actually has a selected model to offer. Pure + static so
    /// the gen-first→chat-later hole (live 2026-07-05) stays unit-pinned.
    nonisolated static func shouldEnsureChatDefault(running: Bool, launchedModelPath: String,
                                                    chatResident: Bool, selectedModelPath: String) -> Bool {
        running && launchedModelPath.isEmpty && !chatResident && !selectedModelPath.isEmpty
    }

    /// The local model a chat surface may load or start with: none while chat goes to a provider
    /// or LAN peer (`lanChatModelId` carries both), whatever local model is remembered underneath.
    func localChatLoadPath(selectedPath: String) -> String? {
        lanChatModelId == nil && !selectedPath.isEmpty ? selectedPath : nil
    }

    /// Whether `ensureDefaultChatModel` would load the selected model first.
    func chatLoadNeeded(selectedModelPath: String) -> Bool {
        guard localChatLoadPath(selectedPath: selectedModelPath) != nil else { return false }
        return Self.shouldEnsureChatDefault(running: status == .running, launchedModelPath: currentModelPath,
                                            chatResident: residentChatModel != nil, selectedModelPath: selectedModelPath)
    }

    /// Called by chat surfaces (chat window / quick launcher via
    /// ChatTurnEngine, the avatar) before a turn: when the running server was
    /// started headless for media generation, hot-load the user's selected
    /// chat model by ABSOLUTE PATH (works for org/name two-level dirs; the
    /// server dedups by path and promotes the latest chat-capable load to its
    /// default, so the alias-addressed request that follows resolves).
    /// Failures are left to the request itself to surface.
    func ensureDefaultChatModel(selectedModelPath: String) async {
        guard chatLoadNeeded(selectedModelPath: selectedModelPath) else { return }
        if (try? await loadModel(id: selectedModelPath)) != nil {
            // Recorded here, not in `loadModel`: this hot-load passes no `setDefault`.
            StartupModelChoice.recordLoaded(path: selectedModelPath)
        }
    }

    /// Start the server HEADLESS — no `--model`, just `--model-dir` so the
    /// registry discovers chat models while media + chat load on demand via
    /// `/v1/load-model`. Used by `ensureRunning(forGenModelDir:)` when the user
    /// generates media before any chat server is up. One process hosts
    /// chat + image + audio + video under one memory budget.
    func startHeadless(modelsDir: String, options: ServerOptions) {
        guard status != .running, status != .starting else { return }
        cancelCrashRestart()
        currentModelPath = ""
        // `modelsDir` is the caller's primary root; the rest of the library's
        // folders ride along so a headless boot discovers everything the picker
        // shows, not just one folder (`launchModelDirs` de-dups).
        var dirs = ModelRoots().scanRoots(toolRoots: ToolModelRoots.detected())
        if !modelsDir.isEmpty, !dirs.contains(modelsDir) { dirs.insert(modelsDir, at: 0) }
        let args = options.toCLIArgs(modelDirs: Array(dirs.prefix(ModelRoots.serverRootLimit)))
        launch(args: args, options: options)
    }

    /// Shared process launch for `start` / `startHeadless`. `args` already
    /// carries `--model`/`--model-dir`; this wires the env, stderr capture,
    /// termination handler, and health polling.
    private func launch(args: [String], options: ServerOptions, logPreface: String = "") {
        lastLaunchArgs = args
        do { try GenerationDefaultsFile.migrate(options) }
        catch {
            lastError = "Could not save generation defaults: \(error.localizedDescription)"
            status = .error(lastError)
            return
        }
        port = options.port
        api.host = options.host
        AgentSandbox.shared.setLocalServer(port: ServerOptions.isThisMacOnly(options.bindHost) ? options.port : nil)
        APIClient.localKey = options.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        status = .starting
        lastError = ""
        clearServerLog()

        // Reap orphaned mlx-serve processes still bound to our port (e.g. left
        // behind after a crash). We only target processes whose command name is
        // `mlx-serve` so we never kill an unrelated app that happens to be on
        // the port.
        killOrphanedServers(on: port)

        let binaryPath = Self.resolveBinaryPath()
        guard FileManager.default.fileExists(atPath: binaryPath) else {
            status = .error("Binary not found at: \(binaryPath)")
            lastError = "mlx-serve binary not found"
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: binaryPath)
        proc.arguments = args
        lastLaunchedOptions = options

        var environment = Self.launchEnvironment()
        environment[AgentConfigs.keyEnv] = APIClient.localKey.isEmpty ? nil : APIClient.localKey
        proc.environment = environment

        // Echo the launch command at the top of the log (the buffer was just
        // cleared, so this lands above the server's own first line). Lets the
        // user see and reproduce the exact invocation.
        logBuffer.append(logPreface + Self.launchCommandLine(binaryPath: binaryPath, args: args) + "\n\n")

        // Capture stderr to show errors in the UI
        let errPipe = Pipe()
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = errPipe

        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }  // EOF: see ProcessRegistry.capture
            guard let str = String(data: data, encoding: .utf8) else { return }
            // Pure off-main append. No `Task @MainActor`, no `DispatchQueue.main`,
            // no `@Published` publish — none of which the inference path can
            // afford. The log views poll `currentServerLogSnapshot()` on their
            // own clock to pick this up.
            self?.logBuffer.append(str)
        }

        proc.terminationHandler = { [weak self] proc in
            Task { @MainActor in
                self?.handleTermination(exitCode: proc.terminationStatus)
            }
        }

        do {
            try proc.run()
            process = proc
            startHealthPolling()
            startLoadProgressPolling()
            usage.start()
        } catch {
            status = .error(error.localizedDescription)
            lastError = error.localizedDescription
        }
    }

    private let modelDirResolver: @MainActor (String) -> String?

    /// The server is a CHILD PROCESS, so quitting the app has to signal it or
    /// it survives with the whole model resident (#133: ⌘Q and the Quit menu
    /// left `mlx-serve` holding gigabytes; the tray's power button was the only
    /// path that worked, because it was the only one calling `stop()` first).
    /// The teardown belongs here rather than on a button or in the app
    /// delegate: this object spawned the process, and there is exactly one of
    /// it, so every quit route is covered by construction.
    init(resolveModelDir: @escaping @MainActor (String) -> String? = ServerManager.resolveModelDir(repo:)) {
        self.modelDirResolver = resolveModelDir
        quitObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: nil
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.stop() }
        }
    }

    private var quitObserver: NSObjectProtocol?

    func stop() {
        cancelCrashRestart()
        pollSource?.cancel()
        pollSource = nil
        stopLoadProgressPolling()
        usage.stop()
        healthTask?.cancel()
        healthTask = nil
        healthTimer?.invalidate()
        healthTimer = nil

        if let proc = process, proc.isRunning {
            // Intentional shutdown: detach handlers so the trailing exit and any
            // final stderr (e.g. "Shutting down gracefully...") can't bleed into
            // the next server's serverLog or trigger handleTermination's error path
            // if start() runs before the old process has fully exited.
            proc.terminationHandler = nil
            if let pipe = proc.standardError as? Pipe {
                pipe.fileHandleForReading.readabilityHandler = nil
            }
            proc.terminate()
            DispatchQueue.global().asyncAfter(deadline: .now() + 3) {
                if proc.isRunning { proc.interrupt() }
            }
        }
        process = nil
        // The guest's relay must not forward to whatever takes the port next.
        AgentSandbox.shared.setLocalServer(port: nil)
        status = .stopped
        modelInfo = nil
        // `residentChatModel` falls back to `allModels.first { loaded }` when
        // `modelInfo` is nil — leaving this stale after a stop meant a picker
        // switch made while stopped still reported the OLD model resident
        // (nothing had reloaded `allModels` yet), so the pill kept naming the
        // model that was resident before the stop instead of the one just
        // picked, and Start looked like it might launch either one.
        allModels = []
        lanPeersNeedingKey = []
        memoryInfo = nil
        specCost = nil
        batching = nil
    }

    /// Distill a crashed server's stderr tail into one human-meaningful line for
    /// the menu-bar error. A blind `suffix(N)` lands mid-native-backtrace (e.g.
    /// "…wqthread + 8") and buries the real cause; this surfaces the actual fatal
    /// line — GPU OOM, our own pre-flight refusal, or a recognized error
    /// signature — falling back to the last non-empty line. Pure + testable.
    nonisolated static func summarizeCrash(_ log: String, exitCode: Int32) -> String {
        let trimmed = log.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "exit code \(exitCode)" }
        let lines = trimmed.split(whereSeparator: \.isNewline).map(String.init)

        // Our own pre-flight already emits a clean, actionable line — prefer it.
        if let l = lines.last(where: { $0.contains("Insufficient memory to load model") }) {
            return l
        }
        // A Metal GPU out-of-memory crash → friendly, actionable message. Match
        // the Metal/IOGPU marker specifically so we don't catch unrelated lines
        // that merely contain "insufficient memory".
        if lines.contains(where: {
            $0.contains("kIOGPUCommandBufferCallbackErrorOutOfMemory")
                || ($0.contains("[METAL]") && $0.localizedCaseInsensitiveContains("Insufficient Memory"))
        }) {
            return "Out of GPU memory while loading the model — free memory (close other models/apps) and try again."
        }
        // Otherwise surface the most meaningful fatal line, scanning from the end.
        // Request/tool-result preview lines are conversation text, never a cause.
        let needles = ["terminating due to", "MLX error", "MISSING WEIGHT", "[fatal]", "panic", "error:"]
        for line in lines.reversed() where !isRequestPreviewLine(line) {
            if needles.contains(where: { line.localizedCaseInsensitiveContains($0) }) {
                // Strip the C++ "...uncaught exception of type T: " preamble.
                if let r = line.range(of: "std::runtime_error: ") {
                    return String(line[r.upperBound...])
                }
                return line
            }
        }
        return lines.last(where: { !isRequestPreviewLine($0) }) ?? "exit code \(exitCode)"
    }

    /// A server request/tool-result preview line (`> "..."`) echoes the
    /// conversation's own text into the log — its content can match any error
    /// needle without being the crash cause.
    nonisolated static func isRequestPreviewLine(_ line: String) -> Bool {
        // Past the server's `HH:MM:SS.mmm LEVEL #id` prefix, when the line has one.
        line.replacing(#/^\d\d:\d\d:\d\d\.\d{3} [A-Z]+ +(#\d+ )?/#, with: "")
            .trimmingCharacters(in: .whitespaces).hasPrefix("> \"")
    }

    /// Whether a crashed server's log is a memory failure — either our own
    /// pre-flight refusal or a Metal GPU out-of-memory. Mirrors the two
    /// memory branches of `summarizeCrash`; drives the "here's what's using
    /// memory" advice in the crash alert. Pure + testable.
    nonisolated static func isMemoryFailure(_ log: String) -> Bool {
        if log.contains("Insufficient memory to load model") { return true }
        return log.contains("kIOGPUCommandBufferCallbackErrorOutOfMemory")
            || (log.contains("[METAL]") && log.localizedCaseInsensitiveContains("Insufficient Memory"))
    }

    func handleTermination(exitCode: Int32) {
        pollSource?.cancel()
        pollSource = nil
        stopLoadProgressPolling()
        usage.stop()
        healthTask?.cancel()
        healthTask = nil
        healthTimer?.invalidate()
        healthTimer = nil
        process = nil

        // Read straight from the locked buffer — the throttled `serverLog`
        // can be up to one flush-interval (~100 ms) behind, which on a fast
        // crash means we'd present the alert before the fatal stderr line
        // made it to @Published.
        let errSnippet = currentServerLogSnapshot()
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let shortErr = Self.summarizeCrash(errSnippet, exitCode: exitCode)
        let fullLog = errSnippet.isEmpty ? "(no stderr captured — exit code \(exitCode))" : errSnippet

        if status == .running || status == .starting,
           case .restart(let delay, let attempt) = crashRestart.onExit(
               enabled: restartOnCrash(), wasRunning: status == .running, log: errSnippet,
               uptime: Date().timeIntervalSince(runningSince)) {
            scheduleCrashRestart(after: delay, attempt: attempt, exitCode: exitCode, reason: shortErr)
        } else if case .running = status {
            status = .error("Exited unexpectedly")
            lastError = shortErr
            presentCrashAlert(title: L10n.text("mlx-serve exited unexpectedly"), log: fullLog, exitCode: exitCode)
        } else if case .starting = status {
            status = .error("Failed to start")
            lastError = shortErr
            presentCrashAlert(title: L10n.text("mlx-serve failed to start"), log: fullLog, exitCode: exitCode)
        } else {
            status = .stopped
        }
    }

    /// Relaunch with the dead process's own arguments after `delay`; Stop, Start and Quit cancel it.
    private func scheduleCrashRestart(after delay: TimeInterval, attempt: Int, exitCode: Int32, reason: String) {
        let tries = CrashRestartPolicy.delays.count
        status = .error("Restarting after a crash")
        lastError = L10n.format("Restarting after a crash (try %lld of %lld): %@", attempt, tries, reason)
        if attempt == 1 { TaskNotifier.shared.notifyServerRestarting(reason: reason) }
        // `launch` clears the log, so the exit that caused this rides at the top of the next one.
        let preface = "[app] server exited (code \(exitCode)): \(reason)\n[app] restart \(attempt) of \(tries)\n"
        let args = lastLaunchArgs, options = lastLaunchedOptions ?? ServerOptions()
        restartTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
            guard let self, !Task.isCancelled else { return }
            self.restartTask = nil
            self.launch(args: args, options: options, logPreface: preface)
        }
    }

    private func cancelCrashRestart() {
        restartTask?.cancel()
        restartTask = nil
        crashRestart.reset()
    }

    // MARK: - Server log (throttled)

    /// Read the current raw buffer. Safe from any thread. Use this when you
    /// need the *latest* stderr (e.g. crash reporting, Copy/Save in the log
    /// window); the @Published `serverLog` view-mirror can be up to ~100 ms
    /// behind.
    nonisolated func currentServerLogSnapshot() -> String {
        logBuffer.snapshot()
    }

    /// Wipe the raw buffer. Log views will see the empty result on their
    /// next poll tick (typically within 500 ms). Called from `start()` and
    /// the log window's Clear button.
    nonisolated func clearServerLog() {
        logBuffer.clear()
    }

    /// Pure helper: clamp `buf` to at most `maxBytes` characters by keeping
    /// the tail. Mirrors `String(buf.suffix(maxBytes))` but avoids the
    /// alloc when already in range, and well-defined at the degenerate
    /// `maxBytes == 0` boundary. Lives on the type (not the instance) so
    /// tests can drive it without standing up a real `ServerManager`, and
    /// is `nonisolated` so the off-main `ThrottledLogBuffer` can call it
    /// inside its lock.
    nonisolated static func trimLogTail(_ buf: inout String, toAtMost maxBytes: Int) {
        if maxBytes <= 0 {
            buf = ""
            return
        }
        if buf.count > maxBytes {
            buf = String(buf.suffix(maxBytes))
        }
    }

    /// A copy-pasteable launch command line, shown at the top of the server log
    /// so the user can see (and reproduce) exactly how mlx-serve was invoked.
    /// Every launch knob is a CLI flag (already in `args`); bundle-internal
    /// dylib env (DYLD_LIBRARY_PATH / MLX_METAL_PATH) is intentionally omitted
    /// as per-install noise that isn't reproducible outside the app. Args
    /// containing whitespace (e.g. a model path with spaces) are quoted.
    nonisolated static func launchCommandLine(binaryPath: String, args: [String]) -> String {
        func q(_ s: String) -> String {
            (s.isEmpty || s.contains(where: { $0 == " " || $0 == "\t" })) ? "\"\(s)\"" : s
        }
        return ([q(binaryPath)] + args.map(q)).joined(separator: " ")
    }

    /// Builds the scrollable, selectable, monospaced log view shown in the
    /// crash alert. Lines WRAP to the visible width instead of scrolling
    /// horizontally — a horizontal scroller cuts off the tail of long
    /// backtrace / exception lines, and the real crash cause (e.g.
    /// "…execution failed: Insufficient Memory") sits at the far right where
    /// it's unreachable. Factored out so the wrapping configuration is
    /// unit-testable without running the modal alert.
    @MainActor
    static func makeCrashLogScrollView(log: String, width: CGFloat, height: CGFloat) -> NSScrollView {
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.borderType = .bezelBorder
        scroll.autohidesScrollers = false

        let textView = NSTextView(frame: NSRect(origin: .zero, size: scroll.contentSize))
        textView.isEditable = false
        textView.isSelectable = true
        textView.font = AppType.monospaced(.subheadline)
        textView.string = log
        // Wrap lines to the visible width instead of horizontal-scrolling.
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude,
                                  height: CGFloat.greatestFiniteMagnitude)
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.containerSize = NSSize(
            width: scroll.contentSize.width,
            height: CGFloat.greatestFiniteMagnitude
        )
        textView.scrollToEndOfDocument(nil)

        scroll.documentView = textView
        return scroll
    }

    /// Modal alert for server crashes — surfaces the full stderr log in a
    /// scrollable, selectable text view so the user can copy/paste it into
    /// a bug report instead of digging through the menu-bar log icon.
    private func presentCrashAlert(title: String, log: String, exitCode: Int32) {
        let alert = NSAlert()
        alert.messageText = title

        var info = ""
        // A memory failure is fixable from here, so lead with what to do about
        // it — which apps to quit (with how much that frees), and the two other
        // levers — before the raw exit-code/log line.
        if Self.isMemoryFailure(log) {
            let apps = RunningAppsMemory.topApps(limit: 4)
            if apps.isEmpty {
                info = L10n.text("Not enough free memory to load the model. Quit some other apps to free memory, or turn on Settings ▸ Skip memory preflight, or pick a smaller model.\n\n")
            } else {
                let freed = MemoryInfo.format(RunningAppsMemory.totalBytes(apps))
                info = L10n.format("Not enough free memory to load the model. Using the most right now: %@ — quitting these frees about %@. You can also turn on Settings ▸ Skip memory preflight, or pick a smaller model.\n\n", RunningAppsMemory.summaryLine(apps), freed)
            }
        }
        info += L10n.format("Exit code %lld. Full server log below — select & copy, or use the Copy Log button.", Int(exitCode))
        alert.informativeText = info
        alert.alertStyle = .warning

        // Scrollable, selectable, monospaced log view as the accessory.
        alert.accessoryView = Self.makeCrashLogScrollView(log: log, width: 640, height: 280)

        alert.addButton(withTitle: L10n.text("Copy Log"))
        alert.addButton(withTitle: L10n.text("OK"))

        // LSUIElement app: surface the alert above any focused app.
        NSApp.activate(ignoringOtherApps: true)
        let response = alert.runModal()
        if response == .alertFirstButtonReturn {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(log, forType: .string)
        }
    }

    private func startHealthPolling() {
        healthTask?.cancel()
        let checkPort = port
        let healthURL = api.serverURL(port: checkPort, path: "/health")
        // Use a GCD timer on the main queue — guaranteed to fire even during init.
        // URLSession completion runs on a background queue and dispatches back to main.
        let source = DispatchSource.makeTimerSource(queue: .main)
        source.schedule(deadline: .now() + 1, repeating: 1.0)
        source.setEventHandler { [weak self] in
            guard let self else { source.cancel(); return }
            let url = healthURL
            URLSession.shared.dataTask(with: url) { [weak self] data, response, error in
                guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                      let data, let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      json["status"] as? String == "ok" else { return }
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    if self.status != .running {
                        self.transitionToRunning()
                    }
                    // Health handshake done — cancel the 1 Hz health source.
                    // The /props slow-poll is started by transitionToRunning
                    // (only when the menu is open) or by setMenuVisible(true).
                    source.cancel()
                }
            }.resume()
        }
        source.resume()
        self.pollSource = source
    }

    private func startSlowPolling() {
        // Idempotent — cancel any in-flight ticker before installing a new one,
        // so back-to-back calls (e.g. popover-open + transition-to-running
        // racing) can't leave two timers feeding /props at 2× the rate.
        pollSource?.cancel()
        let source = DispatchSource.makeTimerSource(queue: .main)
        source.schedule(deadline: .now() + 3, repeating: 3.0)
        source.setEventHandler { [weak self] in
            guard let self else { source.cancel(); return }
            Task { await self.refreshStatus() }
        }
        source.resume()
        self.pollSource = source
    }

    private func transitionToRunning() {
        guard status != .running else { return }
        status = .running
        runningSince = Date()
        // A `--model` launch gets here only once loaded; headless leaves the path empty.
        StartupModelChoice.recordLoaded(path: currentModelPath)
        Task { await self.refreshModels() }
        // If the user has the menu open at the exact moment the server comes
        // up, start the live /props ticker now so the GPU-memory bar fills in
        // immediately. Otherwise it'll start the next time they open the menu.
        if menuIsVisible {
            Task { await self.refreshStatus() }
            startSlowPolling()
        }
    }

    /// Called by TestServer when it detects health is ok but status is still starting
    func forceRunning() {
        transitionToRunning()
    }

    /// Wire the popover's open/close into the live-polling state. Called
    /// from `StatusMenuView`'s `onAppear`/`onDisappear`. Drives the /props
    /// ticker so it only runs when there's a UI on screen to consume it.
    func setMenuVisible(_ visible: Bool) {
        guard menuIsVisible != visible else { return }
        menuIsVisible = visible
        guard status == .running else { return }
        if visible {
            Task { await self.refreshStatus() }
            // One-shot registry snapshot so the model slots are fresh when the
            // popover opens (covers loads/unloads made outside this app). The
            // 3 s ticker still deliberately skips /v1/models — see
            // refreshStatus for the rationale.
            Task { await self.refreshModels() }
            startSlowPolling()
        } else {
            pollSource?.cancel()
            pollSource = nil
        }
    }

    private func refreshStatus() async {
        if let props = try? await api.fetchProps(port: port) {
            var memory = props.memory
            memory.gpuLimitBytes = SystemMetrics.gpuMemoryLimitBytes()
            if memoryInfo != memory { memoryInfo = memory }
            if specCost != props.specCost { specCost = props.specCost }
            if batching != props.batching { batching = props.batching }
            noteCluster(props.cluster)
            await noteRegistryGeneration(props.registryGeneration)
        }
        // `/v1/models` reads every model's config, so it is re-read only when
        // `registry_generation` says a load, unload or eviction (from any
        // client) has changed it.
    }

    /// Takes `/props`' pair state, stored only when it moved (as `noteLoadProgress`).
    func noteCluster(_ reading: ClusterInfo?) {
        if reading != cluster { cluster = reading }
    }

    private func noteRegistryGeneration(_ reported: UInt64?) async {
        let moved = Self.modelListMoved(seen: seenRegistryGeneration, reported: reported)
        seenRegistryGeneration = reported ?? seenRegistryGeneration
        if moved { await refreshModels() }
    }

    /// The Thunderbolt pair's state from `/props`, and `/v1/models` only when it moved (a load,
    /// or a network machine coming, going or changing): cheap enough to run in the background,
    /// where the tray's `/props` ticker does not.
    func refreshPairState() async {
        guard status == .running, let props = try? await api.fetchProps(port: port) else { return }
        noteCluster(props.cluster)
        await noteRegistryGeneration(props.registryGeneration)
    }

    /// Whether the registry changed since the last `/props`: the first reading only records it
    /// (opening the tray re-reads the list anyway).
    nonisolated static func modelListMoved(seen: UInt64?, reported: UInt64?) -> Bool {
        guard let seen, let reported else { return false }
        return seen != reported
    }

    func refreshModels() async {
        if let (all, needsKey, peers) = try? await api.fetchModelList(port: port) {
            allModels = all
            lanPeersNeedingKey = needsKey
            lanPeers = peers
            // Headless servers sort no default first, so the head row can be an unloaded stub.
            modelInfo = all.first { $0.loaded && $0.lanPeer == nil }
        }
    }

    /// Fire-and-forget: have the running server pick up models downloaded
    /// after it booted (POST /v1/models/rescan), then refresh the list so the
    /// media panes' "On This Mac" rows see them. No-op when stopped — the
    /// next boot's discovery covers it.
    /// Ask the running server to re-read providers.json and re-probe, then
    /// pick up the new rows.
    func reloadProviders() async {
        guard status == .running else { return }
        try? await api.reloadProviders(port: port)
        await refreshModels()
    }

    func providerStatus() async -> [ProviderStatus] {
        guard status == .running else { return [] }
        return (try? await api.providerStatus(port: port)) ?? []
    }

    func rescanModels() {
        guard status == .running else { return }
        Task {
            try? await api.rescanModels(port: port)
            await refreshModels()
        }
    }

    /// Plan 05 Phase G — explicit hot-load. Posts /v1/load-model and
    /// refreshes the model list on success. Throws on 404/500/timeout so
    /// callers can fall back to a server restart if hot-switch fails.
    /// `setDefault` = a model SWITCH: the server re-points its default, so
    /// the refreshed list sorts the new model first (`modelInfo` follows) and
    /// aliased requests route to it — the parts a restart used to provide.
    func loadModel(id: String, setDefault: Bool = false) async throws -> ModelInfo {
        watchLoads(1)
        defer { watchLoads(-1) }
        let started = Date()
        let info = try await api.loadModel(port: port, id: id, setDefault: setDefault)
        if LoadProgress.notifiesReady(after: Date().timeIntervalSince(started), appActive: NSApp?.isActive ?? true) {
            TaskNotifier.shared.notifyModelReady(name: ModelDisplayName.pretty(info.name))
        }
        // A switch moves what the process is serving without restarting it;
        // keep `currentModelPath` honest for the readers that gate on it
        // (TaskScheduler's pinned-model check, TestServer's status).
        if setDefault, id.hasPrefix("/") {
            currentModelPath = id
            // Only a chat switch records: media models hot-load through here too.
            StartupModelChoice.recordLoaded(path: id)
        }
        await refreshModels()
        return info
    }

    /// A load this app asks for reads progress from its first moment, not the next slow poll.
    private func watchLoads(_ delta: Int) {
        loadsInFlight += delta
        if delta > 0, loadsInFlight == 1, process != nil { startLoadProgressPolling() }
    }

    /// How often `/v1/load-progress` is read: often while anything loads, else a slow look for a
    /// load another client starts. It reads no configs, so the slow look costs next to nothing.
    nonisolated static func loadProgressInterval(loading: Bool) -> Duration {
        loading ? .milliseconds(400) : .seconds(2)
    }

    /// From launch (the startup load answers too) until the process stops.
    private func startLoadProgressPolling() {
        loadProgressPoll?.cancel()
        loadProgressPoll = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                if let p = try? await self.api.loadProgress(port: self.port), !Task.isCancelled {
                    // Another client's load ended: the model list moved.
                    if self.noteLoadProgress(p), self.loadsInFlight == 0, self.status == .running { await self.refreshModels() }
                }
                let loading = !self.loadProgress.isEmpty || self.loadsInFlight > 0
                try? await Task.sleep(for: Self.loadProgressInterval(loading: loading))
            }
        }
    }

    /// Takes one reading of `/v1/load-progress`; true when the last load just ended. Stored only when it moved:
    /// `@Published` announces every assignment, and `AppState` passes each one on to every view.
    func noteLoadProgress(_ reading: [String: LoadProgress]) -> Bool {
        let ended = !loadProgress.isEmpty && reading.isEmpty
        if reading != loadProgress { loadProgress = reading }
        return ended
    }

    private func stopLoadProgressPolling() {
        loadProgressPoll?.cancel()
        loadProgressPoll = nil
        loadProgress = [:]
    }

    func resolveModelDir(_ repo: String) -> String? {
        modelDirResolver(repo)
    }

    /// Free a model's resident GPU state (registry keeps the stub). Used by the
    /// media-gen load→generate→unload flow. Idempotent.
    func unloadModel(id: String, ifIdle: Bool = false) async throws {
        try await api.unloadModel(port: port, id: id, ifIdle: ifIdle)
        await refreshModels()
    }

    nonisolated static func hasLocalModel(_ id: String, in models: [ModelInfo]) -> Bool {
        models.contains { $0.lanPeer == nil && $0.name == id }
    }

    func hasLocalModel(_ id: String) -> Bool {
        Self.hasLocalModel(id, in: allModels)
    }

    /// Media-gen model prep shared by all five gen services. A LAN model id
    /// passes straight through — the hosting PEER loads on demand and manages
    /// its own memory, so there is nothing to resolve, load, or unload here.
    /// A local preset repo resolves to its downloaded dir and hot-loads.
    /// Returns the id for the request body plus the id to unload afterward
    /// (nil for LAN models).
    func prepareGenModel(lanModelId: String?, repo: String) async throws -> (port: UInt16, modelId: String, unloadId: String?) {
        if let lan = lanModelId {
            let port = try await ensureRunning(forGenModelDir: "")
            return (port, lan, nil)
        }
        if let dir = resolveModelDir(repo) {
            let port = try await ensureRunning(forGenModelDir: dir)
            let info = try await loadModel(id: dir)  // registry id = dir basename
            return (port, info.name, info.name)
        }
        // A discovered local model (e.g. an external plugin's pack whose layout
        // differs from standard safetensors) loads directly by its registry id.
        if hasLocalModel(repo) {
            let port = try await ensureRunning(forGenModelDir: "")
            let info = try await loadModel(id: repo)
            return (port, info.name, info.name)
        }
        throw GenServerError.modelMissing(repo)
    }

    /// Errors surfaced to the media-gen services.
    enum GenServerError: LocalizedError {
        case binaryMissing(String)
        case modelMissing(String)
        case startFailed(String)
        var errorDescription: String? {
            switch self {
            case .binaryMissing(let p): return "mlx-serve binary not found at \(p)."
            case .modelMissing(let r): return "Model \(r) is not downloaded. Download it first."
            case .startFailed(let s): return "Server did not start: \(s)"
            }
        }
    }

    /// Ensure the main server is running so a media model can load on demand,
    /// then return its port. Reuses an already-running server (so a chat model
    /// and a gen model coexist on ONE process); otherwise starts the server
    /// HEADLESS (no `--model`) against the models root. The caller then
    /// `loadModel(id:)`s the media model by path. `dir` is accepted for symmetry
    /// / future per-model routing; the headless `--model-dir` is the models root
    /// so chat models stay discoverable.
    func ensureRunning(forGenModelDir dir: String) async throws -> UInt16 {
        _ = dir
        if status == .running { return port }
        if status != .starting {
            startHeadless(modelsDir: Self.modelsRoot, options: lastLaunchedOptions ?? ServerOptions())
        }
        try await waitUntilRunning(timeout: 240)
        return port
    }

    /// Poll `status` until the health loop flips it to `.running`. `.error` and
    /// `.stopped` end the wait: every caller starts the server first, so a stop
    /// seen here ended the launch being waited on.
    func waitUntilRunning(timeout: TimeInterval) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            switch status {
            case .running: return
            case .error(let m): throw GenServerError.startFailed(m)
            case .stopped: throw GenServerError.startFailed("server was stopped")
            case .starting: break
            }
            try await Task.sleep(nanoseconds: 300_000_000)
        }
        throw GenServerError.startFailed("server did not become ready in time")
    }

    /// The canonical download store — the SINGLE source of truth for models the
    /// app manages. `--model-dir` points here so discovery sees everything.
    /// Where the app's own downloads live. Reads the configured destination
    /// (`ModelRoots`) rather than hardcoding the path a second time — this was
    /// a private copy of `DownloadManager`'s string, and two copies of a path
    /// the user can now change is one that gets missed.
    nonisolated static var modelsRoot: String { ModelRoots().downloadRoot }

    /// The `--model` spelling of the selected model path. Standardizes (`~`,
    /// `..`, `//`) but NEVER follows symlinks: an HF-cache GGUF quant is a
    /// `<quant>.gguf` symlink to an extensionless `blobs/<sha256>` file, and
    /// the server routes GGUF by the `.gguf` extension — the resolved blob
    /// path fell through to the MLX directory loader and died `NotDir` (#158).
    nonisolated static func launchModelPath(_ selected: String) -> String {
        (selected as NSString).standardizingPath
    }

    /// Every `--model-dir` a launch should carry: all configured library
    /// folders, plus the selected model's own parent when it lives outside all
    /// of them.
    nonisolated static func launchModelDirs(selectedModel: String,
                                            roots: [String]? = nil) -> [String] {
        var dirs = roots ?? ModelRoots().scanRoots(toolRoots: ToolModelRoots.detected())
        let model = (selectedModel as NSString).standardizingPath
        guard !model.isEmpty else { return dirs }
        let covered = dirs.contains { root in
            let r = (root as NSString).standardizingPath
            return model == r || model.hasPrefix(r + "/")
        }
        if !covered, dirs.count < ModelRoots.serverRootLimit {
            let parent = (selectedModel as NSString).deletingLastPathComponent
            if !parent.isEmpty, !dirs.contains(parent) { dirs.append(parent) }
        }
        return dirs
    }

    /// Resolve a HuggingFace repo id to its local model directory, checking
    /// every SERVED root (`ModelRoots.readRoots`) — the download destination
    /// first, then the built-in `~/.mlx-serve/models`, LM Studio and the
    /// custom scan folder, so a pack in any folder the server serves doesn't
    /// read as `.modelMissing` and get offered as a full re-download. No
    /// HF-cache fallback: the app owns downloads (chat + media), so a model
    /// the user hasn't downloaded through us simply isn't available. nil when
    /// no root holds it. The media-gen services call this before loading.
    static func resolveModelDir(repo: String) -> String? {
        resolveModelDir(repo: repo, roots: ModelRoots.readRoots())
    }

    /// Multi-root form of the pure core below; first root holding the repo wins.
    nonisolated static func resolveModelDir(repo: String, roots: [String]) -> String? {
        for root in roots {
            if let dir = resolveModelDir(repo: repo, modelsRoot: root) { return dir }
        }
        return nil
    }

    /// Pure, root-injectable core (testable against a temp dir). "Is it on
    /// disk?" is `DownloadManager.holdsWeightLayout` — the ONE predicate, not a
    /// second copy of the marker list. The re-check exists only to reject a
    /// GGUF-only folder, which `existingModelDir` also accepts and no media
    /// engine can load. Listing the markers here instead is what made a
    /// fully-present Mage-Flow, and later a fully-present FLUX.2-klein 9B, throw
    /// `.modelMissing` from every gen service.
    nonisolated static func resolveModelDir(repo: String, modelsRoot: String) -> String? {
        guard let dir = DownloadManager.existingModelDir(rootDir: modelsRoot, repoId: repo) else { return nil }
        guard DownloadManager.holdsWeightLayout(dir), DownloadManager.holdsCompleteMediaPack(dir) else { return nil }
        return dir
    }

    private func killOrphanedServers(on port: UInt16) {
        let pids = pidsListening(on: port)
        let myPid = ProcessInfo.processInfo.processIdentifier
        for pid in pids where pid != myPid {
            guard processName(pid: pid).hasPrefix("mlx-serve") else { continue }
            kill(pid, SIGTERM)
            if !waitForExit(pid) {
                // A large resident model can take seconds to tear down after SIGKILL too;
                // launching before it is gone fails the new server's port check.
                kill(pid, SIGKILL)
                _ = waitForExit(pid)
            }
        }
    }

    private func waitForExit(_ pid: pid_t, seconds: Double = 2) -> Bool {
        for _ in 0..<Int(seconds * 10) {
            if kill(pid, 0) != 0 { return true }
            Thread.sleep(forTimeInterval: 0.1)
        }
        return kill(pid, 0) != 0
    }

    /// Was `/usr/sbin/lsof -nP -iTCP:<port> -sTCP:LISTEN -t`; now libproc, which
    /// is what lsof itself reads. `lsof` is not reachable from inside the App
    /// Sandbox container. See `SystemMetrics`.
    private func pidsListening(on port: UInt16) -> [pid_t] {
        SystemMetrics.pidsListening(onTCPPort: port)
    }

    /// Was `/bin/ps -p <pid> -o comm=` plus `lastPathComponent`; now
    /// `proc_pidpath`. Note the two can report different *paths* for the same
    /// process (ps reports the launch path, proc_pidpath resolves symlinks) —
    /// the last component, which is all this compares, agrees.
    private func processName(pid: pid_t) -> String {
        SystemMetrics.processName(pid: pid)
    }

    /// Resolve the `mlx-serve` binary the app runs — bundled beside the Swift
    /// executable, else the dev `zig-out/bin/mlx-serve`, else the bare name.
    /// `nonisolated static` so version probing (`EngineVersions.probe`) can find
    /// it without touching `@MainActor` server state.
    /// The app's environment plus the bundled frameworks the engine loads its dylibs from.
    nonisolated static func launchEnvironment(process: [String: String] = ProcessInfo.processInfo.environment,
                                              hubSetting: String = HubEndpointSetting.current) -> [String: String] {
        var env = process
        // The server's own pulls (`/api/pull`, `run`) must reach the hub the app uses: a Finder launch
        // has no shell environment to inherit it from.
        let hf = LoginShellEnv.huggingFaceEnvironment(process: env, hubSetting: hubSetting)
        for name in ["HF_ENDPOINT", "HF_TOKEN"] { env[name] = hf[name] }
        if let frameworksPath = Bundle.main.privateFrameworksPath {
            let existing = env["DYLD_LIBRARY_PATH"] ?? ""
            env["DYLD_LIBRARY_PATH"] = existing.isEmpty ? frameworksPath : "\(frameworksPath):\(existing)"
            env["MLX_METAL_PATH"] = frameworksPath
        }
        return env
    }

    nonisolated static func resolveBinaryPath() -> String {
        // 1. Bundled: Contents/MacOS/mlx-serve (same dir as the Swift binary)
        if let execURL = Bundle.main.executableURL {
            let bundled = execURL.deletingLastPathComponent().appendingPathComponent("mlx-serve").path
            if FileManager.default.fileExists(atPath: bundled) {
                return bundled
            }
        }
        // 2. Development: the checkout's own build.
        if FileManager.default.fileExists(atPath: sourceBuildBinaryPath) {
            return sourceBuildBinaryPath
        }
        return "mlx-serve"
    }

    /// `zig-out/bin/mlx-serve` at the checkout root, which sits four folders above this file
    /// (app/Sources/MLXServe/Services/).
    nonisolated static var sourceBuildBinaryPath: String {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        return root.appendingPathComponent("zig-out/bin/mlx-serve").path
    }

    /// Note this never runs at app exit — a `@StateObject` is not deallocated
    /// on termination, the process simply goes away. That is why killing the
    /// child on quit rides `willTerminateNotification` (see `init`) and not
    /// this; deinit only covers a ServerManager that is genuinely discarded.
    deinit {
        if let o = quitObserver { NotificationCenter.default.removeObserver(o) }
        pollSource?.cancel()
        healthTask?.cancel()
        healthTimer?.invalidate()
        if let proc = process, proc.isRunning {
            proc.terminate()
        }
    }
}

/// Lock-guarded string buffer that holds the recent server stderr tail.
/// Lives outside `ServerManager`'s `@MainActor` isolation so the stderr
/// readability handler (running on a background `FileHandle` queue) can
/// append without hopping to main on every chunk — that hop was the
/// per-token bottleneck that starved ChatView's SSE loop when the log
/// window was open.
final class ThrottledLogBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var content = ""
    /// Kept incrementally. `String.count` walks grapheme clusters — O(n) — and
    /// at a 1 MB tail that is far too expensive to pay on every stderr chunk.
    private var length = 0
    private let maxBytes: Int

    /// Only re-trim once the buffer exceeds the cap by 25%, then cut back to
    /// the cap. That amortizes the O(n) `suffix` copy over `maxBytes / 4`
    /// appended characters instead of paying it on every append.
    var maxRetained: Int { maxBytes + maxBytes / 4 }
    private var highWater: Int { maxRetained }

    init(maxBytes: Int) {
        self.maxBytes = maxBytes
    }

    func append(_ str: String) {
        lock.lock()
        defer { lock.unlock() }
        content.append(str)
        length += str.count
        guard length > highWater else { return }
        ServerManager.trimLogTail(&content, toAtMost: maxBytes)
        length = content.count
    }

    func snapshot() -> String {
        lock.lock()
        defer { lock.unlock() }
        return content
    }

    /// Retained character count, O(1). The log window renders this as a byte
    /// readout every tick — recomputing it from the string would re-walk 1 MB.
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return length
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        content = ""
        length = 0
    }
}

/// Pull-based bridge from `ThrottledLogBuffer` (off-main, lock-guarded
/// source of truth) to a SwiftUI view that wants to render the log.
@MainActor
final class LogPoller: ObservableObject {
    /// Latest snapshot fetched from the source. Only assigned when
    /// changed, so no-op ticks don't trigger view re-renders.
    @Published private(set) var text: String = ""

    /// `text.count`, computed once per change. `String.count` walks grapheme
    /// clusters (O(n)); reading it straight from the view body would re-walk
    /// the whole 1 MB tail on every render, twice a second.
    @Published private(set) var characterCount: Int = 0

    private var timer: DispatchSourceTimer?
    private let interval: TimeInterval
    private var snapshot: () -> String

    /// - Parameters:
    ///   - interval: poll interval in seconds. 0.5 (2 Hz) is the default —
    ///     smooth-enough for human reading, cheap for the main thread.
    ///   - snapshot: closure returning the latest content. Injected so
    ///     tests can drive deterministically without spinning up a real
    ///     `ServerManager`. In production this is
    ///     `{ [weak server] in server?.currentServerLogSnapshot() ?? "" }`.
    init(interval: TimeInterval = 0.5, snapshot: @escaping () -> String) {
        self.interval = interval
        self.snapshot = snapshot
    }

    /// Begin periodic polling. Safe to call repeatedly — cancels any
    /// previous timer first. Fires one immediate `refresh()` so the view
    /// shows content without waiting an interval.
    func start() {
        stop()
        refresh()
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now() + interval, repeating: interval)
        t.setEventHandler { [weak self] in self?.refresh() }
        t.resume()
        timer = t
    }

    /// Cancel polling. Idempotent.
    func stop() {
        timer?.cancel()
        timer = nil
    }

    /// Swap the snapshot source. Useful for `@StateObject` SwiftUI views
    /// that can't pass an environment-injected dependency through the
    /// `init` closure — they construct the poller with a placeholder, then
    /// `bind` to the real source on `onAppear`.
    func bind(_ snapshot: @escaping () -> String) {
        self.snapshot = snapshot
    }

    /// Pull the current snapshot. Only assigns `text` when the value
    /// actually changed, so unchanged ticks cost one closure call and a
    /// string compare — no SwiftUI work.
    func refresh() {
        let new = snapshot()
        guard new != text else { return }
        text = new
        characterCount = new.count
    }

    deinit {
        // Cancel without touching `self.timer` (deinit is nonisolated).
        timer?.cancel()
    }
}
