import SwiftUI
import AppKit

/// Process entry point. Normally hands off to the SwiftUI app, but first honors
/// an opt-in diagnostic: `SANDBOX_SMOKE=1` boots the agent-sandbox Linux guest
/// (Virtualization.framework) and runs a few commands through it, then exits —
/// a way to prove the sandbox path end-to-end from a properly-entitled binary
/// (VZ needs the virtualization entitlement on the *process*, which the signed
/// MLXCore binary has but the `xctest` host does not). No effect on normal
/// launches. `CONTAIN_SMOKE=1` is honored as a legacy alias. `MLXCore bench`
/// runs the Benchmarks ladder headless (`BenchmarkCLI`) and exits.
@main
struct MLXCoreEntryPoint {
    static func main() {
        // Before anything localizes a string: a catalog is read per process.
        AppLanguageOverride.install(
            preference: UserDefaults.standard.string(forKey: InterfacePrefKey.language),
            localizations: Bundle.main.localizations)
        let args = CommandLine.arguments.dropFirst()
        if args.first == "bench" { BenchmarkCLI.main(Array(args.dropFirst())) }
        let env = ProcessInfo.processInfo.environment
        if env["SANDBOX_SMOKE"] == "1" || env["CONTAIN_SMOKE"] == "1" {
            SandboxSmoke.run()
        }
        MLXCoreApp.main()
    }
}

struct MLXCoreApp: App {
    private static let menuBarIcon: NSImage = {
        guard let img = BundledAsset.image("tray.png") else {
            return NSImage(systemSymbolName: "brain.head.profile", accessibilityDescription: "MLX-Serve")!
        }
        img.size = NSSize(width: 18, height: 18)
        img.isTemplate = true
        return img
    }()

    @NSApplicationDelegateAdaptor(MLXCoreAppDelegate.self) private var appDelegate
    /// The View ▸ Interface menu writes the same keys the Settings rows do.
    @AppStorage(InterfacePrefKey.chatColumn) private var chatColumnRaw = ChatColumnWidth.wide.rawValue
    @AppStorage(InterfacePrefKey.compactMode) private var compactMode = false
    /// Held, NOT observed: `AppState` publishes every streamed chat delta, and
    /// an observing App body rebuilds every scene root per delta. What the
    /// scene graph reads from it lives in the small observing views below.
    @State private var roots = Roots()
    private var appState: AppState { roots.appState }
    private var hfSearch: HFSearchService { roots.hfSearch }

    /// Built at first body, as `@StateObject` did: `AppState.init` needs `NSApp`,
    /// which does not exist yet during `App.init`.
    @MainActor private final class Roots {
        lazy var appState = AppState()
        lazy var hfSearch = HFSearchService()
    }
    @Environment(\.openWindow) private var openWindow

    private static func tinted(_ color: NSColor) -> NSImage {
        let base = menuBarIcon
        let tinted = NSImage(size: base.size, flipped: false) { rect in
            base.draw(in: rect)
            color.set()
            rect.fill(using: .sourceAtop)
            return true
        }
        tinted.isTemplate = false
        return tinted
    }

    private static let startingMenuBarIcon = tinted(.systemOrange)
    private static let stoppedMenuBarIcon = tinted(.systemRed)
    /// Accent-tinted variant of the tray icon, shown while the voice assistant
    /// is running so the menu bar reflects the active session at a glance.
    private static let activeMenuBarIcon = tinted(.controlAccentColor)

    fileprivate static func menuBarIcon(for status: ServerStatus) -> NSImage {
        switch status {
        case .running: return menuBarIcon
        case .starting: return startingMenuBarIcon
        case .stopped, .error: return stoppedMenuBarIcon
        }
    }

    /// Opening a window used to be `openWindow(id:)` → `activate()` while the
    /// app was still `.accessory` — the inverted order that left the window
    /// semi-focused until the user clicked or typed. `AppActivation` flips to
    /// `.regular` first; see the ordering rule in that file.
    private func openAndFocus(_ id: String) {
        AppActivation.openWindow(id: id, using: openWindow)
    }

    var body: some Scene {
        MenuBarExtra {
            StatusMenuView(
                openChat: { appState.showChat() },
                openModelBrowser: { appState.showModels() },
                openImageGen: { appState.showCreate(.image) },
                openVideoGen: { appState.showCreate(.video) },
                openAudioGen: { appState.showCreate(.audio) },
                openModel3DGen: { appState.showCreate(.model3d) },
                openSettings: { appState.showSettings() },
                openServerLog: { openAndFocus("serverLog") },
                openModelSettings: {
                    let path = appState.selectedModelPath
                    appState.modelSettingsRequest = ModelSettingsRequest(
                        path: path, title: ModelDisplayName.pretty((path as NSString).lastPathComponent))
                    openAndFocus("modelSettings")
                },
                openAgents: { openAndFocus("agents") },
                openBenchmarks: { openAndFocus("benchmarks") }
            )
                .environmentObject(appState)
                .environmentObject(appState.server)
                .environmentObject(appState.downloads)
                .environmentObject(appState.voice)
        } label: {
            // Observe the voice controller so the tray icon picks up the accent
            // tint the instant a hands-free session starts or stops.
            MenuBarLabel(activeIcon: Self.activeMenuBarIcon,
                         appState: appState,
                         server: appState.server,
                         voice: appState.voice,
                         updates: appState.updates,
                         browser: BrowserManager.shared,
                         open: openAndFocus)
        }
        .menuBarExtraStyle(.window)

        Window("MLX-Serve", id: "chat") {
            ChatView()
                .environmentObject(appState)
                // The Model Browser is a MODE of this window now
                // (`ChatWorkspace`), so everything its panes read has to be
                // injected HERE — there is no second window to inject it into,
                // and SwiftUI reports a missing one as a render-time trap, not
                // a compile error (live crash 2026-08-08 on `downloads`).
                // Pinned by `testTheChatWindowInjectsEveryObjectTheBrowserPaneReads`.
                .environmentObject(hfSearch)
                .environmentObject(appState.downloads)
                // The four media generators are PAGES of this window now
                // (`ChatWorkspace.create`), not windows of their own.
                .environmentObject(appState.imageGen)
                .environmentObject(appState.videoGen)
                .environmentObject(appState.audioGen)
                .environmentObject(appState.musicGen)
                .environmentObject(appState.soundGen)
                .environmentObject(appState.model3dGen)
                // Settings, Tasks and Agents render here as modes too, so their
                // objects ride this scene (`ChatWorkspace`).
                .environmentObject(appState.taskScheduler)
                .environmentObject(appState.terminals)
                .environmentObject(appState.agents)
                .environmentObject(appState.server)
                .environmentObject(appState.toolExecutor)
                .environmentObject(appState.agentMemory)
                .environmentObject(appState.mcpManager)
                .environmentObject(appState.chatEngine)
                .environmentObject(appState.voice)
                .environmentObject(appState.processRegistry)
                // 1070: this window hosts Models/Settings/Create panes and the
                // composer row carries the model pill now — smaller floors
                // clipped them.
                .frame(minWidth: 1070, minHeight: 500)
                .modifier(WelcomePresenter(appState: appState))
                .onDisappear {
                    Task { await appState.mcpManager.stopAll() }
                }
                .appAppearance()
        }
        // Roomier than the old 900x650: this window is three things now
        // (transcript, model browser, media generators) and the two it gained
        // were 960pt-wide windows in their own right.
        .defaultSize(width: 1160, height: 780)
        // Principal, or an LSUIElement app's scene is an auxiliary window that cannot go full screen.
        .windowManagerRole(.principal)

        Window("Browser", id: "browser") {
            BrowserView()
                .appAppearance()
        }
        .defaultSize(width: 1024, height: 768)
        .windowManagerRole(.principal)

        // Dedicated terminal-style window for the server's live stderr.
        // The inline log on the tray popover is still there for a glance;
        // this is the one you keep open for long sessions where copy/paste
        // and a roomy scroll-back matter.
        Window("Server Log", id: "serverLog") {
            ServerLogWindowView()
                .environmentObject(appState.server)
                .appAppearance()
        }
        .defaultSize(width: 900, height: 560)
        .windowManagerRole(.principal)

        // Benchmarks: run a pinned suite against the loaded model, keep the
        // history locally, and compare against what other people measured.
        // Its own window rather than a tray popover because a run takes
        // minutes and a popover dismisses the moment you click away.
        Window("Benchmarks", id: "benchmarks") {
            BenchmarkView()
                .environmentObject(appState)
                .environmentObject(appState.server)
                .appAppearance()
        }
        .defaultSize(width: 1040, height: 680)
        .windowManagerRole(.principal)

        Window("Decisions", id: "decisions") {
            DecisionsWindow()
                .environmentObject(appState)
                .environmentObject(appState.server)
                .appAppearance()
        }
        .defaultSize(width: 980, height: 720)
        .windowManagerRole(.principal)

        // Per-model settings for the tray's selected model. A window, not a
        // sheet: the MenuBarExtra popover cannot host one.
        Window("Model Settings", id: "modelSettings") {
            ModelSettingsWindowRoot(appState: appState)
        }
        .windowResizability(.contentSize)

        // A sandbox terminal moved out of the chat window ("Move Tab to New
        // Window", 2026-09-02). One window per session id; the session itself
        // stays in `appState.terminals` — the window only hosts its view, so
        // closing the window puts the terminal back in the sidebar's detail
        // column and ends nothing.
        WindowGroup("Terminal", id: "terminalWindow", for: UUID.self) { $sessionId in
            if let sessionId {
                TerminalWindowView(sessionId: sessionId)
                    .environmentObject(appState)
                    .environmentObject(appState.server)
                    .environmentObject(appState.terminals)
                    .frame(minWidth: 560, minHeight: 360)
                    .appAppearance()
            }
        }
        .defaultSize(width: 900, height: 600)
        .windowManagerRole(.principal)

        // Agents (personas): who you're talking to, and the settings that
        // conversation runs under. Configuration only — chatting with an agent
        // happens in the Chat window.
        Window("Agents", id: "agents") {
            AgentsWindow()
                .environmentObject(appState)
                .environmentObject(appState.agents)
                .environmentObject(appState.server)
                .frame(minWidth: 760, minHeight: 520)
                .appAppearance()
        }
        .defaultSize(width: 900, height: 640)
        .windowManagerRole(.principal)

        .commands {
            // After About: `replacing: .appInfo` would delete it. The App Store
            // build cannot self-update (App Review 2.5.2), so it has no item.
            if BuildFeatures.current.selfUpdate {
                CommandGroup(after: .appInfo) {
                    Button("Check for Updates…") {
                        Task {
                            let update = await appState.updates.check(userInitiated: true)
                            UpdateCheckPrompt.outcome(
                                update: update, phase: appState.updates.phase,
                                currentVersion: appState.updates.currentVersion)?
                                .present(updates: appState.updates)
                        }
                    }
                }
            }

            CommandGroup(replacing: .appTermination) {
                Button { QuitCommand.perform() } label: { Text("Quit MLX-Serve")
                    .font(.app(.body)) }
                    .keyboardShortcut("q", modifiers: [.command])
            }
            CommandGroup(replacing: .newItem) {
                    Button {
                        openAndFocus("chat")
                        _ = appState.newChatSession()
                    } label: { Text("New Chat")
                        .font(.app(.body)) }
                    .keyboardShortcut("n", modifiers: [.command])

                    // ⌘⌫, Finder's own "move to trash". A MENU command rather
                    // than a key handler on the sidebar: `.onDeleteCommand`
                    // there only fires while that view is first responder, and
                    // a ScrollView of plain Buttons never is — see the note in
                    // `ChatSidebar.conversationsSidebar`. It also makes the
                    // shortcut discoverable, which a bare key never was.
                    DeleteChatCommand(appState: appState)
                }
            CommandMenu("Agent") {
                Button { openAndFocus("agents") } label: { Text("Agents…")
                    .font(.app(.body)) }
                    .keyboardShortcut("a", modifiers: [.command, .shift])

                Button { openAndFocus("browser") } label: { Text("Browser")
                    .font(.app(.body)) }
                    .keyboardShortcut("b", modifiers: [.command, .shift])

                // The tray button is disabled until the server is running;
                // this stays reachable so the History and Community panes can
                // be opened without a live server.
                Button { openAndFocus("benchmarks") } label: { Text("Benchmarks…")
                    .font(.app(.body)) }
                    .keyboardShortcut("k", modifiers: [.command, .shift])

                Button { appState.showSettings() } label: { Text("Settings…")
                    .font(.app(.body)) }
                    .keyboardShortcut(",", modifiers: [.command])

                Button {
                    AgentPrompt.openSystemPromptInEditor()
                } label: { Text("Edit System Prompt")
                    .font(.app(.body)) }
                .keyboardShortcut("p", modifiers: [.command, .shift])

                // Pull in the latest built-in prompt and skills when ours have moved
                // ahead of the on-disk copies. Backs up the user's edits first.
                // Always enabled: this scene observes nothing, so a disabled
                // check would go stale; the flow says when nothing is outdated.
                Button {
                    AgentPrompt.runSystemPromptUpdateFlow()
                } label: { Text("Update System Prompt and Skills to Latest…")
                    .font(.app(.body)) }

                Button {
                    let path = NSString(string: "~/.mlx-serve/memory.md").expandingTildeInPath
                    if !FileManager.default.fileExists(atPath: path) {
                        try? "".write(toFile: path, atomically: true, encoding: .utf8)
                    }
                    NSWorkspace.shared.open(URL(fileURLWithPath: path))
                } label: { Text("Open Memory File")
                    .font(.app(.body)) }

                Button {
                    // Accessing the shared manager seeds the example skill on
                    // first run; the create is a no-op if it already exists.
                    let path = AgentPrompt.skillManager.skillsDirectory
                    try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(URL(fileURLWithPath: path))
                } label: { Text("Open Skills Folder")
                    .font(.app(.body)) }

                Button {
                    let path = NSString(string: "~/.mlx-serve").expandingTildeInPath
                    NSWorkspace.shared.open(URL(fileURLWithPath: path))
                } label: { Text("Open MLX Serve Folder")
                    .font(.app(.body)) }
            }

            // Menu-bar twin of the chat's empty-state discovery chips
            // (ChatEmptyState): every feature that otherwise lives only in
            // the tray popover, reachable from the menu bar and Help-menu
            // search. The media section iterates the SAME catalog as the
            // chips so the two lists cannot drift.
            // View ▸ Interface: the same `@AppStorage` keys the Settings rows
            // write. `CommandGroup`, not `CommandMenu("View")`, which would
            // build a second View menu beside the system one.
            CommandGroup(after: .sidebar) {
                Menu {
                    ForEach(ChatColumnWidth.allCases) { width in
                        Toggle(isOn: Binding(
                            get: { chatColumnRaw == width.rawValue },
                            set: { if $0 { chatColumnRaw = width.rawValue } }
                        )) {
                            Text("\(width.label) chat column")
                        }
                        .keyboardShortcut(width.menuShortcut, modifiers: [.command, .option])
                    }

                    Divider()

                    // Never a bare Control combo: menu key equivalents run
                    // before keyDown, so ⌃C would be stolen from the embedded
                    // terminal.
                    Toggle("Compact mode", isOn: $compactMode)
                        .keyboardShortcut("c", modifiers: [.command, .option])
                } label: {
                    Label("Interface", systemImage: "paintbrush")
                }
            }

            CommandMenu("Tools") {
                // ⌘L: the model switcher, over the same rows the composer's
                // pill offers. A menu key equivalent so it works from every
                // window, and it goes through AppState's door — which raises
                // the picker AND brings the chat window forward.
                Button { appState.showModelPalette() } label: { Text("Switch Model…")
                    .font(.app(.body)) }
                    .keyboardShortcut("l", modifiers: [.command])

                Button { appState.showModels() } label: { Text("Browse Models…")
                    .font(.app(.body)) }
                    .keyboardShortcut("m", modifiers: [.command, .shift])

                Button { appState.showTasks() } label: { Text("Scheduled Tasks…")
                    .font(.app(.body)) }
                    .keyboardShortcut("t", modifiers: [.command, .shift])

                Divider()

                // The four generators are PAGES of the chat window now
                // (`.create(...)` actions, windowId nil) — dispatch through the
                // one door, `AppState.showCreate`.
                ForEach(ChatEmptyState.mediaItems) { item in
                    if case .create(let experiment) = item.action {
                        Button { appState.showCreate(experiment) } label: { Text(verbatim: "\(L10n.text(item.title))…")
                            .font(.app(.body)) }
                    }
                }

                Divider()

                ToolsCodeLauncherMenu(appState: appState, server: appState.server)

                // No .keyboardShortcut here: ⌃Space is registered as a GLOBAL
                // Carbon hotkey (QuickLauncherController); a menu key
                // equivalent on the same combo would race it while the app is
                // frontmost, so the combo rides the title instead.
                Button {
                    appState.setQuickLauncherEnabled(true)
                    appState.quickLauncher.show()
                } label: { Text("Quick Launcher (\(QuickLauncherHotKey.display))")
                    .font(.app(.body)) }
            }
        }
    }
}

/// Menu-bar label: server-status tint, accent tint while the voice assistant
/// runs, and a dot when an update is waiting. It is always present, so it is also the bridge for requests that
/// arrive with no SwiftUI environment (notification taps, the quick launcher,
/// tool handlers).
private struct MenuBarLabel: View {
    let activeIcon: NSImage
    @ObservedObject var appState: AppState
    @ObservedObject var server: ServerManager
    @ObservedObject var voice: VoiceModeController
    /// Observed directly: `updates` is nested in AppState, whose own
    /// objectWillChange never fires for it.
    @ObservedObject var updates: UpdateChecker
    @ObservedObject var browser: BrowserManager
    /// A transcript can start by itself (camera on), so the icon says when one is recording.
    @ObservedObject var transcript = TrayTranscript.shared
    let open: (String) -> Void

    var body: some View {
        Image(nsImage: voice.isActive || transcript.isRecording ? activeIcon : MLXCoreApp.menuBarIcon(for: server.status))
            // The icon is a template NSImage, so a baked-in dot would be tinted
            // with the glyph; the badge is an overlay instead.
            .overlay(alignment: .topTrailing) {
                if updates.available != nil {
                    Circle()
                        .fill(Color(nsColor: .systemOrange))
                        .frame(width: 6, height: 6)
                        .offset(x: 1, y: -1)
                }
            }
            // A tapped task notification: the Tasks pane is part of the chat
            // window, so this brings that window up on it and TaskListPane
            // consumes the id in .onAppear/.onChange.
            .onChange(of: appState.pendingTaskDeepLink) { _, taskId in
                if taskId != nil { appState.showTasks() }
            }
            // Quick launcher "Open in chat" (⌘↩): the launcher panel can't
            // reach SwiftUI's openWindow itself.
            .onChange(of: appState.pendingChatOpenTick) { _, _ in
                open("chat")
            }
            // The launch plan can bump the tick before this label mounts (a fast
            // library scan), and onChange never sees a change from before it.
            .onAppear {
                if appState.pendingChatOpenTick > 0 { open("chat") }
            }
            // browse{show} bumps this on the manager and the scene opens the window.
            .onChange(of: browser.showRequestTick) { _, _ in
                open("browser")
            }
    }
}

/// The intro screen, as a DIALOG over the chat window. The injections are NOT
/// redundant: a sheet does not inherit the environment of the view it hangs on
/// (`SheetEnvironmentAuditTests`).
private struct WelcomePresenter: ViewModifier {
    @ObservedObject var appState: AppState

    func body(content: Content) -> some View {
        content
            .sheet(isPresented: $appState.showWelcome) {
                WelcomeView(onDismiss: { appState.showWelcome = false },
                            hasChatModels: appState.welcomeHasChatModels,
                            onOpenModelBrowser: { appState.showModels() },
                            onOpenChat: { appState.pendingChatOpenTick += 1 })
                    .environmentObject(appState)
                    .environmentObject(appState.downloads)
                    .environmentObject(appState.server)
            }
    }
}

private struct ModelSettingsWindowRoot: View {
    @ObservedObject var appState: AppState

    var body: some View {
        if let request = appState.modelSettingsRequest {
            ModelSettingsSheet(request: request)
                .environmentObject(appState)
                .environmentObject(appState.server)
                .environmentObject(appState.downloads)
                .appAppearance()
        }
    }
}

private struct DeleteChatCommand: View {
    @ObservedObject var appState: AppState

    var body: some View {
        Button { appState.requestChatDeletionFromMenu() } label: { Text("Delete Chat")
            .font(.app(.body)) }
            .keyboardShortcut(.delete, modifiers: [.command])
            .disabled(appState.chatDeletionTarget == nil)
    }
}

private struct ToolsCodeLauncherMenu: View {
    @ObservedObject var appState: AppState
    @ObservedObject var server: ServerManager
    @ObservedObject private var detector = CLILauncher.shared

    var body: some View {
        if BuildFeatures.current.cliLauncher {
            Menu {
                CLILauncherMenuItems(
                    detector: detector,
                    serverRunning: server.status == .running,
                    openSandboxAgent: { appState.startTerminal(agentId: $0) },
                    openHostCLI: { appState.startTerminal(hostCLI: $0) })
            } label: { Text("Code Launcher")
                .font(.app(.body)) }
            .onChange(of: server.status) { _, status in
                if status == .running { Task { await detector.refresh() } }
            }
        }
    }
}
