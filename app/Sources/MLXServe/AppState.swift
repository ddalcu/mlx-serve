import AppKit
import Combine
import Foundation
import SwiftUI

/// Selection repair for `refreshModels`: keep a still-pickable selection,
/// swap to the first pickable model otherwise, and CLEAR a dangling one when
/// nothing pickable remains — a deleted models directory otherwise leaves the
/// dead path persisted, and every start site (autostart, the LAN share boot,
/// the tray Start button) launches `--model <gone>` into an instant
/// FileNotFound.
func reconciledModelSelection(current: String, pickablePaths: [String]) -> String {
    if pickablePaths.contains(current) { return current }
    return pickablePaths.first ?? ""
}

@MainActor
class AppState: ObservableObject {
    @Published var server = ServerManager()
    private var cancellables = Set<AnyCancellable>()
    @Published var downloads = DownloadManager()
    @Published var localModels: [LocalModel] = []
    /// The last scan, before the server's rows mark what it serves each pack as (`withServedModalities`).
    private var scannedModels: [LocalModel] = []

    private let libraryRefresher = ModelLibraryRefresher()
    private var repairingSelection = false
    @Published var selectedModelPath: String = "" {
        didSet {
            UserDefaults.standard.set(selectedModelPath, forKey: "selectedModelPath")
            guard oldValue != selectedModelPath else { return }
            server.chatGLP = nil
            // Library refreshes must save the corrected selection without triggering a hot load or restart.
            guard !repairingSelection, !selectedModelPath.isEmpty else { return }
            // The drafter follows the model: the server reads its `drafter`
            // entry in model-settings.json at every load, hot switch included.
            switch Self.modelSwitchAction(forStatus: server.status, path: selectedModelPath) {
            case .hotSwitch(let id):
                hotSwitchRunningServer(to: id)
            case .restart:
                // A restart moves `server.status`, so `ChatServerStartControl`
                // already reports it — this flag is only for the switch that
                // leaves the status alone.
                pendingModelLoadTask = nil
                loadingModelPath = nil
                server.stop()
                server.start(modelPath: selectedModelPath, options: serverOptions)
            case .leaveStopped:
                pendingModelLoadTask = nil
                loadingModelPath = nil
            }
        }
    }

    /// Hot-load `path` into an already-running server as its default chat model,
    /// falling back to a full restart if `/v1/load-model` fails.
    private func hotSwitchRunningServer(to path: String) {
        let mgr = server
        // Tracked so `useModelAndAwaitReady` can await this exact switch: a
        // hot-switch never moves `server.status` off `.running` and
        // `chatModelInfo` keeps reporting the old model until the new one is
        // resident, so `loadingModelPath` names and spins the pill while it loads.
        // Generation-tagged because a replaced task keeps running (nothing
        // cancels it) and an unconditional clear in its defer would wipe the
        // flag while a newer switch is still loading. A path compare is not
        // enough (A -> B -> A: the stale A task's path matches the new flag),
        // so only the latest switch's task clears it or falls back to restart.
        modelSwitchGeneration += 1
        let generation = modelSwitchGeneration
        loadingModelPath = path
        pendingModelLoadTask = Task { @MainActor in
            defer { if self.modelSwitchGeneration == generation { self.loadingModelPath = nil } }
            do {
                _ = try await mgr.loadModel(id: path, setDefault: true)
            } catch {
                // Register-by-path failed or the load 503'd: fall back to a
                // full restart unless a later switch or remote pick took over.
                guard self.modelSwitchGeneration == generation, mgr.lanChatModelId == nil,
                      self.selectedModelPath == path else { return }
                print("[AppState] hot-switch failed (\(error)) — falling back to restart")
                mgr.stop()
                mgr.start(modelPath: self.selectedModelPath, options: self.serverOptions)
            }
        }
    }

    /// How `selectedModelPath`'s `didSet` makes the server serve the new pick.
    /// A RUNNING server is hot-switched in place via /v1/load-model — no
    /// restart. The id is the model's ABSOLUTE PATH, never the dir basename:
    /// registry ids are two-level `org/name`, so a basename 404s, while
    /// register-by-path resolves either shape (and models outside every
    /// `--model-dir`). `setDefault` rides along so the server re-points the
    /// "mlx-serve" alias and /v1/models' default-first sort — without it a
    /// hot-load leaves every aliased request on the OLD model.
    /// (The old `hotSwitchEnabled` gate shipped default-off with no UI, so
    /// every picker change restarted the server, for everyone, forever.)
    enum ModelSwitchAction: Equatable {
        case hotSwitch(id: String)
        /// Mid-boot: the process is still loading the OLD pick — restart
        /// with the new one.
        case restart
        /// Stopped/error: nothing to switch; explicit starts
        /// (`useModelAndAwaitReady`, the launch gate) own that.
        case leaveStopped
    }

    nonisolated static func modelSwitchAction(forStatus status: ServerStatus, path: String) -> ModelSwitchAction {
        switch status {
        case .running: return .hotSwitch(id: path)
        case .starting: return .restart
        case .stopped, .error: return .leaveStopped
        }
    }
    /// Set only while a hot-switch triggered by `selectedModelPath`'s `didSet`
    /// is in flight — see `useModelAndAwaitReady`.
    private var pendingModelLoadTask: Task<Void, Never>?
    /// The model path a hot-switch is loading right now, or nil. Published so
    /// the composer's picker can name the model it is switching TO and spin
    /// while it arrives (`ChatModelSelection.pillState`): the server answers on
    /// the previous model for the whole load, so nothing else says a switch is
    /// in flight. A RESTART is not tracked here — that one moves the server
    /// status, which the Start control already reports.
    @Published var loadingModelPath: String?
    /// The model the "Model Settings" window edits (tray button); nil = closed.
    @Published var modelSettingsRequest: ModelSettingsRequest?
    /// Bumped per hot-switch; each switch task captures its value so only the
    /// LATEST switch's completion clears `loadingModelPath` (see the didSet).
    private var modelSwitchGeneration = 0
    @Published var chatSessions: [ChatSession] = []
    @Published var activeChatId: UUID?
    /// Sidebar selection (multi-select). Bind the sidebar List to this set so
    /// macOS-style multi-selection (Cmd/Shift click, drag) works naturally.
    @Published var sidebarSelection: Set<UUID> = []
    /// Chats waiting on the delete confirmation. It lives out here rather than
    /// in the sidebar because the File menu's ⌘⌫ has to reach it too, and two
    /// confirmations for one decision is how they start disagreeing; the
    /// sidebar owns the single dialog that presents it.
    @Published var pendingChatDeletion: Set<UUID>?
    /// Set when a task notification is tapped — the Tasks window observes this to
    /// focus the relevant task, then clears it.
    @Published var pendingTaskDeepLink: UUID?
    /// Set by the menu bar's Voice action; the chat detail view consumes it to
    /// auto-start Voice mode (whether the window was already open or just opened).
    @Published var pendingVoiceLaunch = false
    /// Sandbox terminals (pi / hermes / shell in the guest): rows of the
    /// Chats section, owned here so closing the chat window ends nothing.
    lazy var terminals = TerminalSessionStore(server: server,
                                              options: { [unowned self] in self.serverOptions },
                                              store: sidebarStore)

    /// Projects use the sidebar's existing group IDs and row placements.
    @Published var sidebarGroups = SidebarGroups() {
        didSet { sidebarStore?.saveGroups(sidebarGroups) }
    }

    /// Conversations and terminals in sidebar order, before the split into groups.
    var sidebarRows: [SidebarChatRows.Row] {
        SidebarChatRows.merge(chats: visibleChatSessions, terminals: terminals.sessions.sessions)
    }

    func sidebarGroup(of row: UUID) -> UUID? {
        chatSessions.first { $0.id == row }?.groupId ?? terminals.sessions.session(row)?.groupId
    }

    /// Drag-to-reorder: `visible` is the whole panel in its current visual order.
    func moveSidebarRow(_ id: UUID, onto target: UUID, visible: [UUID]) {
        let rows = Dictionary(uniqueKeysWithValues: sidebarRows.map { ($0.id, $0) })
        setSidebarPlacements(SidebarChatRows.dropped(id, onto: target, in: visible.compactMap { rows[$0] }))
    }

    /// Move to Project, a drop on a project's heading, nil = out of every project.
    /// The rows land among the group's undragged ones, by date.
    func moveToSidebarGroup(_ ids: some Sequence<UUID>, group: UUID?) {
        let moving = Set(ids).filter { sidebarGroup(of: $0) != group }
        setSidebarPlacements(Dictionary(uniqueKeysWithValues: moving.map { ($0, .init(group: group, position: nil)) }))
    }

    func createProject(at folder: URL, moving ids: Set<UUID> = []) {
        guard let id = sidebarGroups.createProject(at: folder) else { return }
        SecurityScopedBookmark.store(folder, name: SecurityScopedBookmark.projectFolderName(id))
        if !ids.isEmpty { moveToSidebarGroup(ids, group: id) }
        showConversation()
        newChatSession(group: id)
    }

    func setProjectFolder(_ folder: URL, for id: UUID) {
        let slot = SecurityScopedBookmark.projectFolderName(id)
        if !SecurityScopedBookmark.store(folder, name: slot) { SecurityScopedBookmark.clear(name: slot) }
        sidebarGroups.setRoot(id, to: folder.path)
        syncProjectChats(in: id)
    }

    @discardableResult
    private func syncProjectChat(_ chat: inout ChatSession) -> Bool {
        guard let id = chat.groupId, sidebarGroups.root(of: id) != nil else { return false }
        SecurityScopedBookmark.inheritProjectFolder(id, for: chat.id)
        return sidebarGroups.syncWorkspace(of: &chat)
    }

    private func syncProjectChats(in project: UUID? = nil) {
        var chats = chatSessions
        var changed = false
        for i in chats.indices where project == nil || chats[i].groupId == project {
            if syncProjectChat(&chats[i]) { changed = true }
        }
        if changed {
            chatSessions = chats
            saveChatHistory()
        }
    }

    /// Its rows and subgroups move up to its parent; nothing in it is deleted.
    func deleteSidebarGroup(_ id: UUID) {
        let parent = sidebarGroups.parent(of: id)
        setSidebarPlacements(SidebarChatRows.dissolving(id, into: parent, rows: sidebarRows))
        sidebarGroups.delete(id)
        SecurityScopedBookmark.clear(name: SecurityScopedBookmark.projectFolderName(id))
    }

    private func setSidebarPlacements(_ placements: [UUID: SidebarChatRows.Placement]) {
        guard !placements.isEmpty else { return }
        var changed = false
        for i in chatSessions.indices {
            guard let p = placements[chatSessions[i].id] else { continue }
            if chatSessions[i].groupId != p.group {
                chatSessions[i].groupId = p.group
                syncProjectChat(&chatSessions[i])
            }
            chatSessions[i].sidebarPosition = p.position
            changed = true
        }
        if changed { saveChatHistory() }
        terminals.setPlacements(placements)
    }

    /// "Rename…" on a sidebar row (a chat or a terminal): the sidebar's one
    /// rename dialog edits this id. nil = none open.
    @Published var pendingRename: UUID?

    /// Rename a session row. A chat keeps the name (the auto-titler only
    /// renames placeholders, so a user's title sticks); blank puts a chat back
    /// to the placeholder and a terminal back to its numbered auto name.
    func renameSession(_ id: UUID, to name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if let idx = chatSessions.firstIndex(where: { $0.id == id }) {
            chatSessions[idx].title = trimmed.isEmpty
                ? ChatSessionTitle.placeholder(hasAgent: chatSessions[idx].agentId != nil)
                : trimmed
            saveChatHistory()
        } else {
            terminals.rename(id, to: trimmed)
        }
    }

    /// A terminal row's ✕ on a live/preparing session — the sidebar's dialog
    /// asks first. nil = no confirm pending.
    @Published var pendingTerminalClose: UUID?
    @Published var agentMemory = AgentMemory()
    /// Saved personas (`~/.mlx-serve/agents/index.json`) plus the read-only
    /// starters. Views observe it directly (`.environmentObject(appState.agents)`),
    /// the same way they observe `server` — see `AppStateAgents` for what picking
    /// one does.
    let agents = AgentStore()
    /// The agent used where there's no per-conversation pick: the voice tray and
    /// the Quick Launcher. nil = none (app defaults), which is the default.
    @Published var defaultAgentId: UUID? {
        didSet {
            UserDefaults.standard.set(defaultAgentId?.uuidString, forKey: "defaultAgentId")
            // The tray/launcher speak with this agent's voice from the next
            // sentence; a chat tab's own pick overrides it when a turn runs there.
            Task { await applyAgentSelection(defaultAgentId, previousWorkingDirectory: nil) }
        }
    }
    /// The agent the Agents window should open ON, set by whoever deep-links
    /// into it (`openAgentSettings`) and consumed by the window. Not persisted —
    /// it's a one-shot request, not a setting.
    @Published var pendingAgentSelection: UUID?
    @Published var toolExecutor = ToolExecutor()
    /// Owns every agent-spawned background process (started via shell
    /// run_in_background, or adopted by the foreground timeout backstop).
    /// In-memory only — all processes die with the app (and are reaped on quit
    /// by the registry's own willTerminate observer).
    @Published var processRegistry = ProcessRegistry()
    /// Per-session attached document folders (mini RAG). In-memory only — an
    /// index dies with the app and is rebuilt by re-attaching the folder.
    @Published var documentIndexes: [UUID: DocumentIndex] = [:]
    let testServer = TestServer()
    lazy var imageGen = ImageGenService()
    /// `mlx-serve worker` while Settings ▸ Cluster makes this Mac a worker.
    let clusterWorker = ClusterWorker()
    lazy var videoGen = VideoGenService()
    lazy var audioGen = AudioGenService()
    lazy var musicGen: MusicGenService = {
        let service = MusicGenService()
        MusicTransport.shared.attach(service)
        return service
    }()
    lazy var soundGen = SoundGenService()
    lazy var model3dGen = Model3DGenService()
    /// The server always starts with the app; tests that build an AppState opt out.
    private let startServerAtLaunch: Bool
    /// Whether launch loads a model with the server (`StartupModelChoice.launch`).
    /// Default OFF, with no migration: auto-start alone must not read a checkpoint.
    @Published var loadModelAtStart: Bool {
        didSet { UserDefaults.standard.set(loadModelAtStart, forKey: "loadModelAtStart") }
    }
    /// Which model `loadModelAtStart` loads; its own key, never a sentinel in a path field.
    @Published var startupModelMode: StartupModelChoice.Mode {
        didSet {
            UserDefaults.standard.set(startupModelMode.rawValue, forKey: "startupModelMode")
            // An empty pin matches no dropdown row and would render blank.
            guard startupModelMode == .pinned, startupModelPinnedPath.isEmpty else { return }
            startupModelPinnedPath = StartupModelChoice.seedPin(
                lastUsed: StartupModelChoice.lastUsed(),
                installedPaths: localModels.filter(\.isChatPickable).map(\.path)
            )
        }
    }
    /// The `.pinned` startup model, empty until one is pinned. Not `selectedModelPath`,
    /// whose `didSet` would swap the running server's model mid-conversation.
    @Published var startupModelPinnedPath: String {
        didSet { UserDefaults.standard.set(startupModelPinnedPath, forKey: "startupModelPinnedPath") }
    }
    /// All server-launch flags + per-request defaults, mirrored to UserDefaults.
    /// Auto-saves on every mutation. Prefer this over the legacy single-key
    /// `maxTokens`/`contextSize` defaults — those forward into here.
    @Published var serverOptions: ServerOptions {
        didSet {
            serverOptions.save()
            if oldValue.dictation != serverOptions.dictation {
                systemDictation.configure(serverOptions.dictation)
            }
            clusterWorker.reconcile(serverOptions)
            // Reconcile the Telegram bridge whenever options change (cheap no-op
            // unless the bot token / enabled flag actually moved).
            telegramBridge.reconcile()
            // Push the agent-sandbox setting to the shared manager so the next
            // shell command routes to the guest (or the host) accordingly.
            AgentSandbox.shared.configure(enabled: serverOptions.sandbox.enabled,
                                          network: serverOptions.sandbox.network)
            // Turning LAN sharing/discovery ON means "the server runs" — boot
            // it (headless if no model is selected) on the transition only, so
            // unrelated settings edits never start anything.
            let lanOn = serverOptions.lanShareEnabled || serverOptions.lanDiscoverEnabled
            let lanWasOn = oldValue.lanShareEnabled || oldValue.lanDiscoverEnabled
            if lanOn && !lanWasOn { ensureServerForLan() }
        }
    }
    /// Legacy bridge: `maxTokens` is now stored in `serverOptions.defaultMaxTokens`.
    /// Existing call sites (StatusMenuView max-tokens slider, TestServer agent
    /// loops) keep the old name — both reads and writes route through the new
    /// canonical field so changes show up in Settings instantly.
    var maxTokens: Int {
        get { serverOptions.defaultMaxTokens }
        set { serverOptions.defaultMaxTokens = newValue }
    }
    /// Legacy bridge: `contextSize` is now `serverOptions.ctxSize`.
    var contextSize: Int {
        get { serverOptions.ctxSize }
        set { serverOptions.ctxSize = newValue }
    }
    @Published var mcpMode: Bool {
        didSet { UserDefaults.standard.set(mcpMode, forKey: "mcpMode") }
    }
    let mcpManager = MCPManager()

    /// In-app updater against the GitHub releases page. App-level (not a view)
    /// so the daily background check runs with every window closed; views
    /// observe it directly (`UpdateTrayRow(updates:)`), same pattern as
    /// `telegramBridge`.
    let updates = UpdateChecker()

    @Published private(set) var quickLauncherEnabled = false
    lazy var shortcutNotice = ShortcutHUD()

    func setQuickLauncherEnabled(_ enabled: Bool, interactive: Bool = true) {
        guard enabled != quickLauncherEnabled else { return }
        if enabled {
            let key = ShortcutChord.launcher
            let system = ShortcutChord.systemShortcuts
            let approved = ShortcutOwner.launcher.approval(for: key, other: activeDictationShortcut, system: system, interactive: interactive)
            let conflict = key.activate(other: activeDictationShortcut, system: system, approved: approved,
                                        available: key.availableForRegistration) {
                quickLauncher.setEnabled(true)
            }
            // A refusal leaves the saved choice alone, so a launch that loses the chord retries next time.
            if let conflict {
                showShortcutConflict(conflict, dictation: false)
                quickLauncherEnabled = false
                return
            }
            ShortcutOwner.launcher.saveApproval(approved)
        } else {
            quickLauncher.setEnabled(false)
        }
        quickLauncherEnabled = enabled
        UserDefaults.standard.set(enabled, forKey: "quickLauncherEnabled")
    }

    /// "Open the chat window" for callers that can't reach SwiftUI's
    /// `openWindow`: the quick launcher's "Open in chat" (a non-activating
    /// NSPanel) and the launch path. The menu-bar label observes it — the label
    /// is always installed, so this works with no window open, same bridge as
    /// the task-notification deep-link. An Int tick so every bump fires
    /// onChange, no reset dance. ONE bridge for both callers rather than a
    /// second near-identical tick: they want the same window.
    @Published var pendingChatOpenTick = 0

    /// Is the welcome screen up? It is a SHEET on the chat window (see
    /// `LaunchDecision`), so this is a flag the scene binds rather than a
    /// window somebody has to remember to close — which is what it was, with
    /// its own `NSHostingView` inheriting no environment and a `.floating`
    /// level that could leave it over an empty desktop.
    @Published var showWelcome = false
    /// What the welcome screen should say about this Mac's library, sampled at
    /// launch. Held beside the flag because the sheet's content is built by the
    /// scene, which has no business re-deriving it.
    @Published var welcomeHasChatModels = false

    /// What the chat window's detail column is showing: the transcript, or the
    /// model browser (`ChatWorkspace`). App-level rather than view-local
    /// because the surfaces that ask for the browser live OUTSIDE that window —
    /// the tray popover, the welcome screen, the Tools menu.
    @Published var chatWorkspace: ChatWorkspace = .conversation
    /// The task showing in the Tasks pane's detail column. App-level because the
    /// list and the detail are SEPARATE columns of the chat window's own
    /// `NavigationSplitView` — neither can own the other's state.
    @Published var selectedTaskId: UUID?

    /// Is the ⌘L model switcher up? A popover on the composer's pill — the flag lives here because
    /// the thing that opens it is a menu command with no view to talk to.
    @Published var modelPalettePresented = false

    /// Is the usage dashboard up? A sheet on the chat window, opened from the status strip's speed line.
    @Published var usageDashboardPresented = false

    /// Refused while the welcome sheet is up, for the one-sheet rule.
    func showUsageDashboard() {
        guard !showWelcome else { return }
        usageDashboardPresented = true
    }

    /// Open the model switcher — the ONE way in, same shape as `showModels()`:
    /// it switches to the conversation (the pill the popover hangs off lives in
    /// its composer) AND brings the chat window forward.
    ///
    /// Refused while the welcome sheet is up: that screen is the first-run
    /// model picker.
    func showModelPalette() {
        guard !showWelcome else { return }
        showConversation()
        modelPalettePresented = true
        pendingChatOpenTick += 1
    }

    var chatModelTag: String {
        ChatModelSelection.tag(localPath: server.chatGLP?.tag ?? selectedModelPath,
                               lanChatModelId: server.lanChatModelId)
    }

    /// Apply a `ChatModelSelection` tag — what picking a model MEANS, in one
    /// place. The tray, the composer's pill and the ⌘L palette all call this:
    /// each had its own copy of "clear the LAN id, then set the path", which is
    /// the per-surface-copy class the tag semantics were centralised to avoid.
    func applyChatModelPick(_ tag: String) {
        switch ChatModelSelection.action(for: tag) {
        case .selectLan(let id):
            server.chatGLP = nil
            selectLanModel(id)
        case .selectGLP(let path):
            guard let variant = localModels.first(where: { $0.path == path })?.glpVariant(in: server.allModels) else { return }
            server.lanChatModelId = nil
            selectedModelPath = path
            server.chatGLP = variant
        case .selectLocal(let path):
            server.chatGLP = nil
            // Picking a local model always clears the LAN choice, or the chat
            // keeps being answered by the other Mac.
            server.lanChatModelId = nil
            selectedModelPath = path
        }
    }

    /// Open microphone privacy settings, offer another transcription model, or start the requested Qwen download.
    func fixVoiceSetup(_ issue: VoicePreflight.Issue) {
        if let s = VoicePreflight.settingsURLString(for: issue), let url = URL(string: s) {
            NSWorkspace.shared.open(url)
            return
        }
        guard let repo = VoiceASR.downloadRepo(for: issue, engine: serverOptions.transcribeEngine, models: localModels) else {
            showSettings()
            return
        }
        downloads.start(repoId: repo) { [weak self] in
            self?.refreshModels()
            self?.server.rescanModels()
        }
        showModels(.downloads)
    }

    /// Show the model browser — the ONE way in.
    func showModels(_ section: ModelBrowserSection? = nil) {
        chatWorkspace = .modelBrowserEntry(section: section, localModels: localModels)
        pendingChatOpenTick += 1
    }

    /// Show the Tasks pane — the one way in, same shape as `showModels()`.
    func showTasks() {
        chatWorkspace = .tasks
        pendingChatOpenTick += 1
    }

    /// The checkpoint dir the Decisions window shows.
    @Published var decisionsModelPath: String?

    /// Show a sandbox terminal — the one way in, same shape as `showTasks()`.
    func showTerminal(_ id: UUID) {
        chatWorkspace = .terminal(id)
        pendingChatOpenTick += 1
    }

    /// Start a sandbox terminal (pi / hermes, or a plain shell for nil),
    /// hot-mounted into the guest. Outside a project, agents ask for a folder
    /// and a plain shell opens in the Settings folder.
    /// The ONE door for every "… in Sandbox" entry (tray, chip, sidebar).
    func startTerminal(agentId: String?, group: UUID? = nil) {
        let agent = SandboxAgentRegistry.all.first { $0.id == agentId }
        // Every caller is a MENU item. A modal panel run inside the menu's own
        // click handler races the menu's dismissal and sometimes never shows,
        // so the picker opens one run-loop turn later, once the menu is gone.
        DispatchQueue.main.async { [self] in
            guard let workspace = sidebarGroups.terminalWorkspace(in: group, askingFor: agent?.displayName,
                                                                 pick: pickTerminalFolder) else { return }
            let id = terminals.start(agent: agent, workspace: workspace)
            moveToSidebarGroup([id], group: group)
            showTerminal(id)
        }
    }

    /// A host CLI (Claude Code, opencode, …) or a plain shell in a terminal
    /// row of the chat window — the same door shape as the sandbox one;
    /// Terminal.app is no longer involved.
    func startTerminal(hostCLI cli: LauncherCLI, group: UUID? = nil) {
        DispatchQueue.main.async { [self] in
            let name = cli == .shell ? nil : cli.displayName
            guard let workspace = sidebarGroups.terminalWorkspace(in: group, askingFor: name,
                                                                 pick: pickTerminalFolder) else { return }
            let id = terminals.startHost(cli: cli, workspace: workspace)
            moveToSidebarGroup([id], group: group)
            showTerminal(id)
        }
    }

    private func pickTerminalFolder(_ name: String) -> String? {
        WorkspacePicker.pickFolder(prompt: "Open Terminal", message: "Choose the folder \(name) works in",
                                   directory: ChatSession.defaultWorkingDirectory)?.path
    }

    /// Close a terminal row (terminating a live session) and leave its pane.
    func closeTerminal(_ id: UUID) {
        terminals.close(id)
        pendingTerminalClose = nil
        if chatWorkspace == .terminal(id) { showConversation() }
    }

    /// Stop a live terminal session (freeing the VM when no sandbox session
    /// remains active) while keeping the row so the user can resume it later.
    func suspendTerminal(_ id: UUID) {
        guard let s = terminals.sessions.session(id), s.canSuspend else { return }
        terminals.suspend(id)
        pendingTerminalClose = nil
        if chatWorkspace == .terminal(id) { showConversation() }
        if s.kind == .sandbox && !terminals.sessions.hasActiveSandboxSession && processRegistry.hasAliveSandboxed {
            Task {
                await processRegistry.reapExitedSandboxed()
                if !terminals.sessions.hasActiveSandboxSession {
                    AgentSandbox.shared.teardownIfUnpinned()
                }
            }
        }
    }

    /// Show the Agents pane. The standalone Agents window still exists for the
    /// composer's "Edit Agent…" deep link; this is the sidebar's route.
    func showAgents() {
        chatWorkspace = .agents
        pendingChatOpenTick += 1
    }

    /// Show Settings in the content area — the ONE way in: the sidebar's row
    /// and the menu bar's ⌘, both land here (the Settings Window scene is
    /// gone; a second surface showing the same form is how the two drift).
    func showSettings() {
        chatWorkspace = .settings
        pendingChatOpenTick += 1
    }

    /// Switch the browser's section. Deliberately a NO-OP outside the models
    /// pane: this is the section bar's setter, and a section bar that could
    /// also ENTER the pane would be a second door in — one that doesn't bring
    /// the window forward. Entering is `showModels()`, and only `showModels()`.
    func selectModelSection(_ section: ModelBrowserSection) {
        guard chatWorkspace.isModels else { return }
        chatWorkspace = .models(section)
    }

    /// What a media pane resolves a model id against: this Mac's rows, a stand-in for each folder the
    /// server has not listed, then the network's. `path` is the folder to prefer among same-named ones.
    func mediaRows(preferring path: String? = nil) -> [ModelInfo] {
        let folders = localModels.filter { $0.path == path } + localModels.filter { $0.path != path }
        let standIns = folders.filter { !$0.mediaModelType.isEmpty && !server.hasLocalModel($0.name) }.map {
            ModelInfo(name: $0.name, quantBits: 0, layers: 0, hiddenSize: 0, vocabSize: 0,
                      contextLength: 0, modelMaxTokens: 0, architecture: $0.mediaModelType)
        }
        // A peer's row with the same id must not stand in for this Mac's folder.
        return server.allModels.filter { $0.lanPeer == nil } + standIns + server.allModels.filter { $0.lanPeer != nil }
    }

    /// Changes when an unknown saved model may be selectable: new server rows or folders, or a generation ending.
    func mediaRowsKey(busy: Bool) -> [[String]] { [server.allModels.map(\.name), localModels.map(\.path), ["\(busy)"]] }

    /// Selects a saved model once it can be found, without restoring fields edited since the pane opened.
    func reselect<P: Identifiable>(_ unresolved: Binding<String?>, _ model: Binding<P>, _ hydrating: Binding<Bool>,
                                   busy: Bool, _ resolve: ([ModelInfo]) -> P) where P.ID == String {
        guard let id = unresolved.wrappedValue, !busy else { return }
        let found = resolve(mediaRows())
        guard found.id == id else { return }
        hydrating.wrappedValue = true
        model.wrappedValue = found
        unresolved.wrappedValue = nil
        DispatchQueue.main.async { hydrating.wrappedValue = false }
    }

    /// The model a "Use" click named, until its pane selects it.
    var mediaPick: (modality: MediaModality, id: String, path: String?)?

    /// What the media panes warn against. Per instance so a test can set it.
    var ramGB = RAMChecker.totalGB

    /// An id the server lists is used as is. Otherwise its own id for the pack at `path` wins over the folder's name.
    func pickMediaModel(_ modality: MediaModality, id: String, path: String? = nil) {
        let served = server.hasLocalModel(id) ? nil : path.flatMap { ModelSettingsApply.row(for: $0, in: server.allModels.filter { $0.lanPeer == nil })?.name }
        mediaPick = (modality, served ?? id, path)
    }

    /// The preset `modality`'s pane should select, once. A pick nothing here knows stays pending until the server lists it.
    func takeMediaPick<P: CustomizableMediaPreset>(_ modality: MediaModality, catalog: [P],
                                                   custom: (String, [ModelInfo]) -> P?) -> P? {
        guard let pick = mediaPick, pick.modality == modality else { return nil }
        let id = pick.id
        // A flat (pre org/name) folder is known by the repo's last component alone.
        guard let preset = catalog.first(where: { $0.repo == id || (!id.contains("/") && $0.repo.hasSuffix("/" + id)) })
                ?? custom(id, mediaRows(preferring: pick.path)) else { return nil }
        mediaPick = nil
        server.pickedModelDirs[preset.repo] = pick.path
        return preset
    }

    /// Show a media generator — the ONE way in, same shape as `showModels()`.
    /// The four used to be four `Window` scenes; they are pages of this window
    /// now, so a request has to both pick the page and bring the window up.
    func showCreate(_ experiment: GenExperiment = .image) {
        chatWorkspace = .create(experiment)
        pendingChatOpenTick += 1
    }

    /// Switch generator page. A no-op outside create mode, for the same reason
    /// `selectModelSection` is: the page list must not be a second door in.
    func selectCreatePage(_ experiment: GenExperiment) {
        guard chatWorkspace.isCreate else { return }
        chatWorkspace = .create(experiment)
    }

    /// Back to the transcript. Selecting a conversation does this too — the
    /// sidebar's mode switcher is the visible version of it.
    func showConversation() {
        chatWorkspace = .conversation
    }

    /// Show the CONVERSATION and bring the window up — the tray's Chat button
    /// and any other outside-the-window caller. `showConversation()` alone is
    /// for switches made INSIDE the window; from the tray it left the window
    /// parked on whatever pane it was showing, so "Chat" just focused Models
    /// (live report 2026-08-09). Same door shape as `showModels()`.
    func showChat() {
        showConversation()
        pendingChatOpenTick += 1
    }

    /// Owns the global hotkey + floating panel. App-level like the voice
    /// controller so it works with every window closed.
    lazy var systemDictation = SystemDictation(app: self)
    lazy var quickLauncher = QuickLauncherController(appState: self)

    /// The single generation engine shared by the text chat window and the voice
    /// assistant — one code path, no behavioural drift. App-level so generation
    /// is independent of any window.
    lazy var chatEngine = ChatTurnEngine(appState: self)

    /// Telegram bot bridge — message the local model from your phone. Lazily
    /// created; runs only while `serverOptions.telegram` is enabled with a token.
    lazy var telegramBridge = TelegramBridge(appState: self)

    /// Runs unattended scheduled/on-demand agent tasks (the "claw" spine). Lazily
    /// created so it only spins up the first time the Tasks window is opened.
    lazy var taskScheduler = TaskScheduler(appState: self)
    /// Asks to join a Mac on the network that waits for a Thunderbolt pair.
    let pairInvites = PairInvites()

    /// The persistent, window-independent voice assistant. Owned here (not in a
    /// view) so it survives chat-window open/close and runs from the menu-bar
    /// tray. `bind` wires it to `chatEngine` and the active session once.
    lazy var voice: VoiceModeController = {
        let controller = VoiceModeController(server: server)
        controller.bind(appState: self)
        return controller
    }()

    /// The chat window's voice (the composer button and orb): its own instance, so turning it on or off never
    /// touches the tray's. While it is on, the tray keeps its toggle but leaves the microphone to it.
    lazy var chatVoice: VoiceModeController = {
        let controller = VoiceModeController(server: server, chatMode: true)
        controller.bind(appState: self)
        controller.$isActive.removeDuplicates().sink { [weak self] on in self?.voice.yieldMicrophone(on) }
            .store(in: &cancellables)
        return controller
    }()

    /// The chats on disk (`~/.mlx-serve/mlx-serve.db`). Nil when the file could
    /// not be opened: nothing is then written over it.
    private var chatStore: ChatStore?
    private var sidebarStore: SidebarStore?

    init(startServerAtLaunch: Bool = true) {
        self.startServerAtLaunch = startServerAtLaunch
        // Defaults to ON when the key is absent — `UserDefaults.bool` would
        // read a never-set key as false, which is why a fresh install used to
        // download a model and then sit there with the server stopped. Safe with
        // no model on disk: the launch gate below starts headless unless told to
        // load. No migration: existing users who never touched the toggle get
        // it turned on, which is the intent.
        self.loadModelAtStart = UserDefaults.standard.bool(forKey: "loadModelAtStart")
        self.startupModelMode = UserDefaults.standard.string(forKey: "startupModelMode")
            .flatMap(StartupModelChoice.Mode.init(rawValue:)) ?? .default
        self.startupModelPinnedPath = UserDefaults.standard.string(forKey: "startupModelPinnedPath") ?? ""
        self.selectedModelPath = UserDefaults.standard.string(forKey: "selectedModelPath") ?? ""
        // Load ServerOptions, then migrate legacy single-key defaults
        // (`maxTokens`, `contextSize`) into it on first run if the dedicated
        // ServerOptions blob hasn't been written yet. After that the bridges
        // above (var maxTokens / var contextSize) keep them in sync.
        // Held until the first model scan: the save below drops these keys.
        if let legacy = ServerOptions.legacyDrafter() {
            UserDefaults.standard.set(["path": legacy.path, "optedOut": legacy.optedOut], forKey: Self.pendingDrafterMigrationKey)
        }
        var opts = ServerOptions.load()
        if UserDefaults.standard.object(forKey: "serverOptions") == nil {
            let storedMax = UserDefaults.standard.integer(forKey: "maxTokens")
            if storedMax > 0 { opts.defaultMaxTokens = storedMax }
            let storedCtx = UserDefaults.standard.integer(forKey: "contextSize")
            if storedCtx > 0 { opts.ctxSize = storedCtx }
            opts.save()
        }
        opts.migrateLegacyPrefixCacheMem()
        opts.migrateLegacyHostDefault()
        opts.save()
        self.serverOptions = opts
        self.mcpMode = UserDefaults.standard.bool(forKey: "mcpMode")
        self.defaultAgentId = UserDefaults.standard.string(forKey: "defaultAgentId")
            .flatMap(UUID.init(uuidString:))
        clusterWorker.reconcile(opts)
        server.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
        // An outside plugin's decision pack is told apart only by the server's row for it.
        server.$allModels
            .sink { [weak self] rows in
                guard let self else { return }
                let marked = LocalModel.withServedModalities(self.scannedModels, rows: rows)
                guard marked != self.localModels else { return }
                self.localModels = marked
                self.repairModelSelection()
            }
            .store(in: &cancellables)
        // A model on MLX only for want of its Splash draft asks once. A turn later: the alert is modal.
        server.$allModels
            .receive(on: DispatchQueue.main)
            .sink { [weak self] rows in self?.offerSplashDraft(rows: rows) }
            .store(in: &cancellables)
        // Same forwarding for the agent store: the chat chip and the tray picker
        // observe AppState, not the store, so a newly created or renamed agent
        // has to reach them without waiting for an unrelated publish.
        agents.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)

        // The launch plan below reads `localModels`, so the first scan is awaited
        // instead of fired: the walk is off-main, and a plan resolved against an
        // empty library would silently stop preloading the pinned model.
        Task { [weak self] in
            guard let self else { return }
            await self.refreshModelsBeforeLaunch()
        }
        // A Finder-launched bundle has no shell environment, so HF_HOME /
        // HF_HUB_CACHE / XDG_CACHE_HOME are invisible until we ask the login
        // shell. Off-main (it spawns one), and rescan only if the cache moved.
        Task { [weak self] in
            guard let self else { return }
            if await self.downloads.refreshHuggingFaceRootFromLoginShell() {
                self.refreshModels()
            }
        }
        loadChatHistory()
        // Edits, revision picks, toggles and folder picks write `chatSessions` without saving:
        // save once any change settles (the store writes only what differs), so a crash keeps it.
        $chatSessions.dropFirst()
            .debounce(for: .seconds(1), scheduler: DispatchQueue.main)
            .sink { [weak self] _ in self?.saveChatHistory() }
            .store(in: &cancellables)
        // A quit mid-turn ends it as Stop does, and keeps the transcript.
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification,
                                               object: nil, queue: nil) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.chatEngine.stop()
                self?.saveChatHistory()
            }
        }
        // Start background task scheduling (catch-up + timer arming). Notifications
        // route back here to resume paused runs / deep-link into the Tasks window.
        TaskNotifier.shared.appState = self
        taskScheduler.start()
        if Bundle.main.bundleURL.pathExtension == "app" { pairInvites.start(appState: self) }
        if ProcessInfo.processInfo.environment["TESTING_MODE"] != nil {
            testServer.start(appState: self)
        }
        AgentEngine.cleanupOverflowFiles()

        // Start the Telegram bridge if the user left it enabled (didSet doesn't
        // fire for the initial serverOptions assignment in init).
        telegramBridge.reconcile()

        // Same for the agent sandbox: apply the persisted setting once at launch.
        AgentSandbox.shared.configure(enabled: serverOptions.sandbox.enabled,
                                      network: serverOptions.sandbox.network)

        // And the quick launcher's global ⌃Space hotkey.
        setQuickLauncherEnabled(UserDefaults.standard.bool(forKey: "quickLauncherEnabled"), interactive: false)

        // The tray transcript starts with the camera, stops after a silence and
        // picks up a recording left behind, without the tray open.
        TrayTranscript.shared.attach(self)
        VoiceASR.app = self
        if serverOptions.dictation.enabled { setDictationEnabled(true, interactive: false) }

        // The app-level agent's voice, applied once at launch (didSet doesn't
        // fire for the init assignment above). Everything else it owns is
        // resolved per turn.
        ActiveAgentVoice.set(agents.agent(id: defaultAgentId)?.resolvedVoice)

        // Auto-update: stop the server child before the installer relaunches
        // the app (the old process's willTerminate doesn't stop it), then
        // start the once-a-day releases/latest check.
        updates.willRelaunch = { [weak self] in self?.server.stop() }
        updates.startAutoCheck()

        // Keep the activation policy in sync with open windows: any real
        // window (Chat, media panes, the intro window) makes the app
        // ⌘Tab-selectable; menu-bar-only → back to accessory.
        ActivationPolicyManager.shared.start()

        // The welcome screen is the app's intro / quick-start screen, carries
        // this release's notes and hosts the CLI install button, so it shows on
        // every launch — unless the user hid it for this release, in which case
        // the launch goes straight to Chat until the next update (`LaunchDecision`).
        //
        // The chat window opens in BOTH branches: the welcome is a SHEET on it,
        // and a sheet with no host window is a screen nobody can see. That is
        // also why the user can no longer end up in front of nothing — whatever
        // dismisses the sheet, a composer is what was already behind it.
    }

    /// Fills the library once, then decides what the launch does with it.
    ///
    /// Both the welcome-vs-chat decision and the preload gate read `localModels`,
    /// which the scan publishes — awaiting it is what keeps them from resolving
    /// against an empty list on every launch.
    private func refreshModelsBeforeLaunch() async {
        adoptDiscoveredModels(await libraryRefresher.scan(inputs: downloads.scanInputs()))

        let hasChat = localModels.contains(where: \.isChatPickable)
        let decision = LaunchDecision.resolve(
            hiddenForVersion: UserDefaults.standard.string(forKey: LaunchDecision.hiddenForVersionKey),
            currentVersion: updates.currentVersion, hasChatModels: hasChat)
        if decision.opensChatWindow { pendingChatOpenTick += 1 }
        if decision.presentsWelcome {
            welcomeHasChatModels = hasChat
            showWelcome = true
        }

        guard startServerAtLaunch else { return }
        // The server starts headless unless "Preload the model when the server starts" resolves an
        // installed model.
        let launchPlan = StartupModelChoice.launch(
            loadModelAtStart: loadModelAtStart,
            mode: startupModelMode,
            pinnedPath: startupModelPinnedPath,
            lastUsed: StartupModelChoice.lastUsed(),
            installedPaths: localModels.filter(\.isChatPickable).map(\.path)
        )
        switch launchPlan {
        case .headless:
            server.startHeadless(modelsDir: ServerManager.modelsRoot, options: serverOptions)
        case .load(let path):
            // Before the start: the server is still stopped, so the pick's
            // didSet only records it (`.leaveStopped`) and loads nothing.
            if let pick = StartupModelChoice.chatPickAfterLaunch(plan: launchPlan,
                                                                lanChatModelId: server.lanChatModelId) {
                selectedModelPath = pick
            }
            server.start(modelPath: path, options: serverOptions)
        }
        // LAN sharing/discovery lives in the server process — with either
        // enabled the server should be up so this Mac shares and sees network
        // models, loading only what the launch plan chose (empty = headless).
        if serverOptions.lanShareEnabled || serverOptions.lanDiscoverEnabled {
            ensureServerForLan(modelPath: StartupModelChoice.lanStartPath(plan: launchPlan))
        }

        // Fallback health detection — runs detached to avoid blocking MainActor
        let checkPort = server.port
        let mgr = server
        Task.detached {
            let api = APIClient()
            for _ in 0..<120 {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if let ok = try? await api.checkHealth(port: checkPort), ok {
                    await mgr.forceRunning()
                    return
                }
            }
        }
    }

    /// Chat on a LAN model: record the remote id and make sure the (proxying)
    /// local server is up — headless when no local model is selected. The
    /// remote id rides every chat request via `server.chatModelId`.
    func selectLanModel(_ id: String) {
        server.lanChatModelId = id
        ensureServerForLan()
    }

    /// Start the server for LAN duty if it isn't running: with `modelPath`
    /// (default: the selected local model, which keeps serving chat AND the
    /// LAN), else headless over the models root. Launch passes its plan's choice.
    func ensureServerForLan(modelPath: String? = nil) {
        guard server.status != .running, server.status != .starting else { return }
        let path = modelPath ?? server.localChatLoadPath(selectedPath: selectedModelPath) ?? ""
        if !path.isEmpty {
            server.start(modelPath: path, options: serverOptions)
        } else {
            server.startHeadless(modelsDir: ServerManager.modelsRoot, options: serverOptions)
        }
    }

    /// Every Start button: headless, then a hot-load of the selection the pill spins
    /// on. Unlike `--model`, the loaded model is not the registry's default, so an
    /// eject sticks. Nothing selected = headless (the model may be a LAN peer's).
    func startServer(loadingSelection: Bool) {
        guard server.status != .running, server.status != .starting else { return }
        server.startHeadless(modelsDir: ServerManager.modelsRoot, options: serverOptions)
        guard loadingSelection, let path = server.localChatLoadPath(selectedPath: selectedModelPath) else { return }
        let mgr = server
        modelSwitchGeneration += 1
        let generation = modelSwitchGeneration
        loadingModelPath = path
        pendingModelLoadTask = Task { @MainActor in
            defer { if self.modelSwitchGeneration == generation { self.loadingModelPath = nil } }
            try? await mgr.waitUntilRunning(timeout: 240)
            await mgr.ensureDefaultChatModel(selectedModelPath: path)
        }
    }

    /// Stop and start again, reloading the chat model only if one was loaded: what applies a launch-time change.
    func restartServer() {
        let reload = !server.currentModelPath.isEmpty
        server.stop()
        startServer(loadingSelection: reload)
    }

    /// Freshen the network-model list for a picker that is about to show it.
    /// No-op when discovery is off; boots the server (headless) when needed.
    func refreshLanModels() async {
        guard serverOptions.lanDiscoverEnabled else { return }
        ensureServerForLan()
        try? await server.waitUntilRunning(timeout: 60)
        await server.refreshModels()
    }

    /// Rescan the model library without blocking the caller: the walk reads every
    /// served root, and this is reached from UI actions. Callers that need the
    /// list caught up observe `localModels`.
    func refreshModels() {
        libraryRefresher.refresh(inputs: downloads.scanInputs()) { [weak self] models in
            self?.adoptDiscoveredModels(models)
        }
    }

    /// Awaited variant for polling loops so a scan slower than the poll interval finishes
    /// and publishes before the next tick starts.
    func refreshModelsAndWait() async {
        await libraryRefresher.refreshAndWait(inputs: downloads.scanInputs()) { [weak self] models in
            self?.adoptDiscoveredModels(models)
        }
    }

    private func adoptDiscoveredModels(_ models: [LocalModel]) {
        scannedModels = models
        localModels = LocalModel.withServedModalities(models, rows: server.allModels)
        repairModelSelection()
        migrateGlobalDrafter()
        Task { await downloads.checkPackUpdates(models: models) }
    }

    /// Auto-select a base model if none selected or the current selection is
    /// invalid. Drafters and media / non-chat models never get auto-picked —
    /// they aren't loadable as the primary chat model (must match the tray
    /// picker's filter, or the selection points at a hidden row).
    func repairModelSelection() {
        let baseModels = localModels.filter { $0.isChatPickable }
        let repaired = reconciledModelSelection(current: selectedModelPath,
                                                pickablePaths: baseModels.map(\.path))
        guard repaired != selectedModelPath else { return }
        repairingSelection = true
        defer { repairingSelection = false }
        selectedModelPath = repaired
    }

    // MARK: - Drafter migration

    private static let pendingDrafterMigrationKey = "pendingDrafterMigration"

    /// Once: the old global drafter becomes per-model `drafter` entries (every
    /// Gemma with its paired drafter on disk, plus the selected model).
    private func migrateGlobalDrafter() {
        guard let pending = UserDefaults.standard.dictionary(forKey: Self.pendingDrafterMigrationKey) else { return }
        UserDefaults.standard.removeObject(forKey: Self.pendingDrafterMigrationKey)
        var pairs: [String: String] = [:]
        for m in localModels where m.isChatPickable {
            let gems = DrafterGems.gems(forRepoId: m.name, packFiles: nil, localDrafter: false, mtpAvailable: false)
            guard gems.contains(where: { $0.kind == .gemmaAssistant }),
                  let d = downloads.recommendedDrafterFromPath(m.path) else { continue }
            pairs[m.path] = d.url.path
        }
        var file = ModelSettingsFile.load()
        DrafterMigration.migrate(&file, pairs: pairs, selected: selectedModelPath,
                                 globalPath: pending["path"] as? String ?? "",
                                 optedOut: pending["optedOut"] as? Bool ?? false)
        try? file.save()
    }

    /// What `useModelAndAwaitReady` must do once `selectedModelPath`'s
    /// `didSet` has run, given the server's state BEFORE that assignment.
    /// Pure so the branch is unit-tested without a real `ServerManager`.
    enum UseModelStartAction: Equatable {
        /// `didSet` leaves stopped/errored servers alone, so start explicitly.
        case startExplicitly
        /// `didSet` skipped because `selectedModelPath` already equalled `targetPath`,
        /// yet `targetPath` is not resident on the running or headless-booting server.
        case hotLoad
        /// `didSet` already kicked off a hot-switch or restart, or `targetPath`
        /// is already loaded/loading on the server.
        case awaitPendingSwitch
    }

    nonisolated static func useModelStartAction(
        forStatusBefore status: ServerStatus,
        selectedBefore: String,
        targetPath: String,
        rows: [ModelInfo],
        launchedModelPath: String,
        loadingModelPath: String? = nil
    ) -> UseModelStartAction {
        let sameLaunched = !launchedModelPath.isEmpty
            && ServerManager.launchModelPath(launchedModelPath) == ServerManager.launchModelPath(targetPath)
        switch status {
        case .stopped, .error:
            return .startExplicitly
        case .running:
            guard !targetPath.isEmpty, selectedBefore == targetPath else { return .awaitPendingSwitch }
            if loadingModelPath == targetPath { return .awaitPendingSwitch }
            if let served = ModelUseState.servedRow(for: targetPath, in: rows) {
                if served.state == "loading" { return .awaitPendingSwitch }
                return served.loaded ? .awaitPendingSwitch : .hotLoad
            }
            return sameLaunched ? .awaitPendingSwitch : .hotLoad
        case .starting:
            guard !targetPath.isEmpty, selectedBefore == targetPath else { return .awaitPendingSwitch }
            if loadingModelPath == targetPath { return .awaitPendingSwitch }
            return sameLaunched ? .awaitPendingSwitch : .hotLoad
        }
    }

    /// Re-decision after awaiting a `.starting` boot before issuing a hot-load:
    /// returns `nil` when the server is no longer running or a newer selection /
    /// LAN pick took over.
    nonisolated static func useModelPostBootAction(
        status: ServerStatus,
        selectedPath: String,
        targetPath: String,
        lanChatModelId: String?,
        rows: [ModelInfo],
        launchedModelPath: String,
        loadingModelPath: String?
    ) -> UseModelStartAction? {
        guard status == .running, selectedPath == targetPath, lanChatModelId == nil else { return nil }
        return useModelStartAction(
            forStatusBefore: status,
            selectedBefore: selectedPath,
            targetPath: targetPath,
            rows: rows,
            launchedModelPath: launchedModelPath,
            loadingModelPath: loadingModelPath
        )
    }

    /// Backs the Model Browser's "Use" button: select `path`, make the server
    /// actually serve it (starting it if stopped, hot-switching/restarting if
    /// already running, or hot-loading when already selected but unloaded), and
    /// return once it's ready. Returns `false` on failure/timeout.
    @MainActor
    @discardableResult
    func useModelAndAwaitReady(atPath path: String) async -> Bool {
        guard !path.isEmpty else { return false }
        let statusBefore = server.status
        let selectedBefore = selectedModelPath
        var action = Self.useModelStartAction(
            forStatusBefore: statusBefore,
            selectedBefore: selectedBefore,
            targetPath: path,
            rows: server.allModels,
            launchedModelPath: server.currentModelPath,
            loadingModelPath: loadingModelPath
        )
        applyChatModelPick(ChatModelSelection.tag(localPath: path, lanChatModelId: nil))
        if action == .hotLoad, statusBefore == .starting {
            do { try await server.waitUntilRunning(timeout: 240) }
            catch { return false }
            guard let postBoot = Self.useModelPostBootAction(
                status: server.status,
                selectedPath: selectedModelPath,
                targetPath: path,
                lanChatModelId: server.lanChatModelId,
                rows: server.allModels,
                launchedModelPath: server.currentModelPath,
                loadingModelPath: loadingModelPath
            ) else { return false }
            action = postBoot
        }
        switch action {
        case .startExplicitly:
            server.start(modelPath: path, options: serverOptions)
        case .hotLoad:
            hotSwitchRunningServer(to: path)
            await pendingModelLoadTask?.value
        case .awaitPendingSwitch:
            await pendingModelLoadTask?.value
        }
        do {
            try await server.waitUntilRunning(timeout: 240)
            return selectedModelPath == path && server.lanChatModelId == nil
        } catch {
            return false
        }
    }

    // MARK: - Splash draft

    /// The question and the download; tests stand in for both.
    var askForSplashDraft: @MainActor (String, SplashDraftOffer) -> Bool = { SplashDraftOffer.ask(model: $0, offer: $1) }
    lazy var fetchSplashDraft: @MainActor (DrafterGem, @escaping @MainActor (Bool) -> Void) -> Void = { [unowned self] gem, done in
        self.downloads.startGem(gem, modelDir: "", onFinish: done)
    }
    static let declinedSplashDraftsKey = "declinedSplashDrafts"
    /// Asked this run, so a row still lacking its draft (downloading, or the download failed) does not ask again.
    private var askedSplashDrafts: Set<String> = []

    /// "Keep MLX" is remembered per model.
    func offerSplashDraft(rows: [ModelInfo]) {
        let declined = Set(UserDefaults.standard.stringArray(forKey: Self.declinedSplashDraftsKey) ?? [])
        guard let row = SplashDraftOffer.row(toAskAbout: rows, skipping: declined.union(askedSplashDrafts)),
              let offer = row.splashDraft, !downloads.isFetchingGem(offer.gem) else { return }
        askedSplashDrafts.insert(row.name)
        guard askForSplashDraft(row.name, offer) else {
            UserDefaults.standard.set(declined.union([row.name]).sorted(), forKey: Self.declinedSplashDraftsKey)
            return
        }
        fetchSplashDraft(offer.gem) { [weak self] ok in
            if ok { Task { await self?.reloadOntoSplash(row.name) } }
        }
    }

    /// What a reload onto Splash takes for the model the server calls `name`.
    func splashReload(_ name: String) -> (plan: ModelSettingsApply.Plan, path: String) {
        let rows = server.allModels
        let path = localModels.first { ModelSettingsApply.row(for: $0.path, name: $0.name, in: rows)?.name == name }?.path ?? name
        return (ModelSettingsApply.plan(serverRunning: server.status == .running,
                                        loaded: rows.first { $0.name == name }?.loaded ?? false,
                                        isStartupModel: server.currentModelPath == path), path)
    }

    /// The server picks an engine at load, so a resident model is loaded again, once no reply is being written.
    private func reloadOntoSplash(_ name: String) async {
        for await busy in chatEngine.$isGenerating.values where !busy { break }
        let (plan, path) = splashReload(name)
        try? await apply(plan, resident: name, path: path)
    }

    /// Make a change to what a load reads take effect, as `ModelSettingsApply.plan` decided.
    func apply(_ plan: ModelSettingsApply.Plan, resident: String, path: String) async throws {
        switch plan {
        case .saveOnly:
            break
        case .refresh:
            await server.refreshModels()
        case .restart:
            server.stop()
            server.start(modelPath: selectedModelPath, options: serverOptions)
        case .reload:
            try await server.unloadModel(id: resident)
            _ = try await server.loadModel(id: path, setDefault: path == selectedModelPath)
        }
    }

    // MARK: - Chat Session Management

    /// Sessions to show in the chat sidebar. Excludes only the transient
    /// task-run vehicles; Telegram bridge sessions ARE shown — as read-only
    /// mirrors, flagged with a badge in the sidebar. Pure helper so the filter
    /// is unit-testable without standing up an AppState.
    nonisolated static func sidebarSessions(from all: [ChatSession]) -> [ChatSession] {
        all.filter { $0.taskRunId == nil }
    }
    var visibleChatSessions: [ChatSession] { Self.sidebarSessions(from: chatSessions) }

    @discardableResult
    func newChatSession(agentId: UUID? = nil, group: UUID? = nil) -> UUID {
        // An agent's thread is called "New agent" until it has something to be
        // named after — the sidebar lists it under Agents, where "New Chat"
        // would describe the wrong thing.
        var session = ChatSession(title: ChatSessionTitle.placeholder(hasAgent: agentId != nil))
        // Seed the new tab's Think/Tools/MCP from the switches the last message
        // was sent with (`NewChatToggles`); before any is recorded, MCP follows
        // the global default and Think/Tools start off. Each tab then remembers
        // its own choice (ChatSession.mode/useMCP/enableThinking).
        session.agentId = agentId
        NewChatToggles.seed(&session, last: NewChatToggles.last(), globalMCP: mcpMode,
                            toolsOnlyWhenAsked: serverOptions.toolsOnlyWhenAsked)
        if let group {
            sidebarGroups.configureNewChat(&session, in: group)
            SecurityScopedBookmark.inheritProjectFolder(group, for: session.id)
        }
        chatSessions.insert(session, at: 0)
        activeChatId = session.id
        saveChatHistory()
        return session.id
    }

    /// Which existing thread a turn for `agentId` belongs in, or nil to start a
    /// fresh one. Every agent keeps its OWN conversation, so speaking to Chef
    /// continues Chef's thread instead of talking into whatever tab was open (and
    /// instead of quietly rebranding that tab as Chef).
    nonisolated static func sessionForAgent(_ agentId: UUID?,
                                           sessions: [ChatSession],
                                           activeId: UUID?) -> UUID? {
        func isConversation(_ s: ChatSession) -> Bool {
            s.taskRunId == nil && !s.isExternalBridge
        }
        let active = sessions.first { $0.id == activeId }.flatMap { isConversation($0) ? $0 : nil }
        guard let agentId else {
            // No agent: today's behavior — keep talking into the active tab.
            return active?.id
        }
        if active?.agentId == agentId { return active?.id }
        return sessions
            .filter { $0.agentId == agentId && isConversation($0) }
            .max { $0.updatedAt < $1.updatedAt }?
            .id
    }

    /// The thread a turn for `agentId` runs in, creating one when the agent
    /// doesn't have a conversation yet. Also makes it the ACTIVE chat: the voice
    /// controller speaks the active session's trailing assistant message, so a
    /// turn running anywhere else would never be read aloud.
    @discardableResult
    func sessionForAgent(_ agentId: UUID?) -> UUID {
        if let existing = Self.sessionForAgent(agentId, sessions: chatSessions, activeId: activeChatId) {
            if activeChatId != existing { activeChatId = existing }
            return existing
        }
        return newChatSession(agentId: agentId)
    }

    /// What the File menu's Delete Chat (⌘⌫) would act on, and nil when that
    /// is nothing — the menu item reads this to disable itself rather than
    /// offer a command that does nothing when you pick it.
    var chatDeletionTarget: Set<UUID>? {
        SidebarDeleteConfirm.target(selection: sidebarSelection, activeChatId: activeChatId)
    }

    /// The File menu's Delete Chat (⌘⌫). A menu command, NOT a key handler:
    /// the sidebar's conversation column is a ScrollView of plain Buttons, so
    /// nothing there ever becomes first responder and a bare `.onDeleteCommand`
    /// never fired. Routed through the same rule every delete control reads, so
    /// the keyboard cannot become the one path that skips the confirmation.
    ///
    /// It also has to give the keystroke BACK when something is being typed
    /// into: a menu key equivalent is offered the event ahead of the first
    /// responder, so this command otherwise stole ⌘⌫ from the composer, where
    /// it deletes to the start of the line (`ChatDeleteShortcut`). Performing
    /// that deletion here rather than returning early is the load-bearing part
    /// — the menu has already swallowed the event, and nothing else will run.
    func requestChatDeletionFromMenu() {
        let responder = NSApp.keyWindow?.firstResponder
        switch ChatDeleteShortcut.route(editingText: KeyboardFocus.isTextEditor(responder),
                                        selectedChats: sidebarSelection.count) {
        case .deleteToLineStart:
            (responder as? NSTextView)?.deleteToBeginningOfLine(nil)
            return
        case .deleteChats:
            break
        }
        guard let ids = chatDeletionTarget else { return }
        if SidebarDeleteConfirm.required(count: ids.count, keyboard: true) {
            pendingChatDeletion = ids
        } else {
            deleteSessions(ids)
        }
    }

    /// Delete one session. Deliberately the bulk path with a set of one rather
    /// than its own copy of the body: the two DID drift — one fell back to
    /// `chatSessions.first`, the other to `visibleChatSessions.first` — so a
    /// single delete could land you on a hidden session the sidebar has no row
    /// for.
    func deleteSession(_ id: UUID) {
        deleteSessions([id])
    }

    /// Delete a set of sessions — the ONE deletion path, whether the sidebar's
    /// multi-select asked or a single row did. Kill any background processes
    /// those sessions started (otherwise they survive untracked for the rest of
    /// the app's life), drop attached indexes and the security-scoped bookmarks
    /// (a deleted chat must not keep durable access to folders it was granted),
    /// then drop the session objects. If the active chat was among them, adopt
    /// the first VISIBLE session — a hidden one is a transcript the sidebar
    /// cannot point at.
    func deleteSessions(_ ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        // Attachments the deleted chats own. Computed BEFORE the sessions go,
        // and spared when a surviving chat still names the same file: a fork
        // COPIES its messages, so two conversations can point at one picture.
        for path in AttachmentStore.removablePaths(deleting: ids, in: chatSessions) {
            AttachmentStore.remove(path)
        }
        for id in ids {
            processRegistry.killSession(id)
            documentIndexes[id]?.cancel()
            documentIndexes.removeValue(forKey: id)
            SecurityScopedBookmark.clear(name: SecurityScopedBookmark.workingFolderName(id))
            SecurityScopedBookmark.clear(name: SecurityScopedBookmark.attachedFolderName(id))
        }
        chatSessions.removeAll { ids.contains($0.id) }
        // Stop the in-flight turns that belonged to these sessions — otherwise
        // they ghost-run invisibly with no Stop control anywhere, and no server
        // restart can clear them. The sweep is per turn: only the deleted
        // chats' turns stop. See ChatTurnEngine.stopIfOrphaned / TurnLedger.orphaned.
        chatEngine.stopIfOrphaned()
        if let active = activeChatId, ids.contains(active) {
            activeChatId = visibleChatSessions.first?.id
        }
        // Remove deleted ids from the sidebar selection so UI state stays sane.
        sidebarSelection.subtract(ids)
        // A pending confirmation naming chats that are already gone would ask
        // about nothing (or, worse, re-present after the deletion it asked for).
        pendingChatDeletion = nil
        saveChatHistory()
    }

    /// Apply a new DEFAULT agent workspace picked in Settings: persist the
    /// setting, keep a security-scoped bookmark so the App Sandbox build can
    /// reach the folder after relaunch, retarget sessions still on the old
    /// default (the chat toolbar folder stays in sync with Settings), and
    /// remount the sandbox. An EXPLICIT pick remounts even under live CLI
    /// sessions (`restartPinnedSessions` — the Sandbox window restarts them
    /// in the new share); without it, a live terminal quietly kept the old
    /// folder mounted until an app restart.
    func setDefaultAgentWorkspace(_ path: String) {
        let old = ChatSession.defaultWorkingDirectory
        ChatSession.setDefaultWorkingDirectory(path)
        SecurityScopedBookmark.store(URL(fileURLWithPath: path),
                                     name: SecurityScopedBookmark.defaultWorkspaceName)
        SecurityScopedBookmark.startAccessOnce(name: SecurityScopedBookmark.defaultWorkspaceName)
        agentMemory.recordDirectory(path)
        chatSessions = ChatSession.retargeted(chatSessions, from: old, to: path, projects: sidebarGroups)
        saveChatHistory()
        AgentSandbox.shared.noteWorkspaceChanged(path, restartPinnedSessions: true)
    }

    var activeSession: ChatSession? {
        get { chatSessions.first { $0.id == activeChatId } }
        set {
            if let newValue, let idx = chatSessions.firstIndex(where: { $0.id == newValue.id }) {
                chatSessions[idx] = newValue
            }
        }
    }

    /// Branch a conversation at a message: the transcript up to that point
    /// becomes a new chat, and the original is left untouched.
    ///
    /// The fork opens immediately — you asked to go somewhere else, so being
    /// left in the old thread wondering whether it worked is the wrong answer
    /// (the same reason regenerate scrolls to the reply it asked for). Both the
    /// active chat and the sidebar selection move, or the panel lights a row
    /// that is not the transcript on screen.
    ///
    /// Returns nil when there is nothing to fork, which is also what stops the
    /// menu item offering it (`ChatFork.isForkable`).
    @discardableResult
    func forkSession(_ sessionId: UUID, from messageId: UUID) -> UUID? {
        guard let source = chatSessions.first(where: { $0.id == sessionId }) else { return nil }
        let messages = ChatFork.prefix(source.messages, through: messageId)
        guard !messages.isEmpty else { return nil }
        var fork = ChatFork.session(from: source, messages: messages)
        syncProjectChat(&fork)
        chatSessions.insert(fork, at: 0)
        activeChatId = fork.id
        sidebarSelection = [fork.id]
        showConversation()
        saveChatHistory()
        return fork.id
    }

    /// The version list a regeneration in flight will put on whatever reply it
    /// produces, per session.
    ///
    /// Held rather than written straight onto a message because the message
    /// does not exist yet. `runPlainTurn` appends its streaming placeholder
    /// synchronously, so the gap there is one statement wide — but
    /// `runAgentLoop` appends one per tool round from inside a Task, and the
    /// reply the pager belongs to is the LAST of them. Writing at the start
    /// landed the seed on the user's own message, where the role guard dropped
    /// it, and the pager silently never appeared with Tools on.
    private var pendingRevisionSeed: [UUID: [MessageRevision]] = [:]

    /// Start a regeneration's revision list, carrying the reply being replaced.
    ///
    /// `regenerate` truncates the transcript back to the last user message, so
    /// the old reply is destroyed before the new one streams. Capturing it here
    /// is what makes the pager possible at all; `finishRevisions` applies it
    /// when the turn ends.
    func seedRevisions(in sessionId: UUID, from prior: ChatMessage) {
        let priorRevision = MessageRevision(content: prior.content,
                                            reasoningContent: prior.reasoningContent)
        let seeded = MessageRevisions.seeding(prior: priorRevision, existing: prior.revisions)
        // An empty seed is the "there was nothing worth stepping back to" case,
        // and leaving a stale one behind would attach it to a later turn.
        if seeded.isEmpty { pendingRevisionSeed.removeValue(forKey: sessionId) }
        else { pendingRevisionSeed[sessionId] = seeded }
    }

    /// Sessions whose in-flight turn EXTENDS the reply already at the end of
    /// the transcript instead of producing a new one.
    ///
    /// The pager counts REGENERATIONS — answers to the same question — and a
    /// continuation is not one of those: it is the reply you are reading,
    /// carrying on. Without this marker `finishRevisions` reached
    /// `MessageRevisions.committing` and filed the extended text as a new
    /// version, so a reply that had been regenerated once went to 3/3 the
    /// moment you finished it, and stepping back to 2/3 showed the same reply
    /// with the ending removed. Same shape as `pendingRevisionSeed`: the turn
    /// exit is the only place that knows the turn is over, so the fact has to
    /// be held from the moment the continuation is asked for.
    private var continuingSessions: Set<UUID> = []

    /// Declare this session's next turn a continuation. Must be called AFTER
    /// `stop(sessionId:)` — stop is a turn exit, and a mark placed before it
    /// would be consumed immediately (the `seedRevisions` ordering hazard).
    func markContinuing(_ sessionId: UUID) {
        continuingSessions.insert(sessionId)
    }

    /// Apply any held seed to the reply this turn produced and record that
    /// reply as the newest version. Called from turn EXITS only — a
    /// per-iteration call inside the agent loop would land the pager on the
    /// first tool round's bubble instead of on the answer.
    ///
    /// Targets the last ASSISTANT message rather than the last message: a turn
    /// stopped mid-tool-execution ends on a `tool` row, and the reply above it
    /// is still the one the pager belongs to.
    func finishRevisions(in sessionId: UUID) {
        let continuing = continuingSessions.remove(sessionId) != nil
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.lastIndex(where: { $0.role == .assistant })
        else {
            // Nothing to attach it to, and holding it would leak the seed onto
            // an unrelated later turn.
            pendingRevisionSeed.removeValue(forKey: sessionId)
            return
        }
        let msg = chatSessions[sIdx].messages[mIdx]
        let seed = pendingRevisionSeed.removeValue(forKey: sessionId)
        // A continuation is an in-place extension of the version being read,
        // exactly like an edit — and for the same reason `applyingEdit` exists:
        // stepping away and back reloads `content` from the stored revision, so
        // an unsynced list silently discards the text the model just added.
        if continuing {
            guard !msg.revisions.isEmpty else { return }
            chatSessions[sIdx].messages[mIdx].revisions =
                MessageRevisions.applyingEdit(msg.content, to: msg.revisions, at: msg.activeRevision)
            return
        }
        guard seed != nil || !msg.revisions.isEmpty else { return }
        let finished = MessageRevision(content: msg.content, reasoningContent: msg.reasoningContent)
        let result = MessageRevisions.finishing(seed: seed, existing: msg.revisions, finished: finished)
        chatSessions[sIdx].messages[mIdx].revisions = result.revisions
        chatSessions[sIdx].messages[mIdx].activeRevision = result.index
    }

    /// Rewrite the model's own reply in place.
    ///
    /// Unlike editing YOUR message — which drops everything after it and
    /// resubmits, because the conversation past that point answered something
    /// you no longer said — editing a reply changes only that reply. It is
    /// putting words in the model's mouth: the turn already happened, and the
    /// point is to steer what comes NEXT (Continue, or the following turn),
    /// not to re-run it. Deleting the rest of the thread would take the choice
    /// away; the messages after it are still there to delete by hand.
    func editAssistantMessage(in sessionId: UUID, messageId: UUID, newText: String) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.firstIndex(where: { $0.id == messageId })
        else { return }
        let msg = chatSessions[sIdx].messages[mIdx]
        chatSessions[sIdx].messages[mIdx].content = newText
        chatSessions[sIdx].messages[mIdx].revisions =
            MessageRevisions.applyingEdit(newText, to: msg.revisions, at: msg.activeRevision)
        // The notice described the text that was there. It is not that text
        // any more, and an edited reply is not a truncated one.
        chatSessions[sIdx].messages[mIdx].truncationNotice = nil
        chatSessions[sIdx].updatedAt = Date()
    }

    /// Show a different version of a reply. `content` is what every reader
    /// uses, so switching writes the selected version into it.
    func selectRevision(in sessionId: UUID, messageId: UUID, index: Int) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.firstIndex(where: { $0.id == messageId })
        else { return }
        let msg = chatSessions[sIdx].messages[mIdx]
        guard index >= 0, index < msg.revisions.count else { return }
        chatSessions[sIdx].messages[mIdx].activeRevision = index
        chatSessions[sIdx].messages[mIdx].content = msg.revisions[index].content
        chatSessions[sIdx].messages[mIdx].reasoningContent = msg.revisions[index].reasoningContent
    }

    /// Drop the "this reply was cut short" footnote from the last message.
    ///
    /// Called when a continuation starts: the notice is a statement about the
    /// reply, and the reply is about to stop being cut. Leaving it would put
    /// "Stopped — hit the output limit" under a paragraph that carried on.
    func clearTruncationNotice(in sessionId: UUID) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.indices.last else { return }
        chatSessions[sIdx].messages[mIdx].truncationNotice = nil
    }

    func appendMessage(to sessionId: UUID, message: ChatMessage) {
        guard let idx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
        chatSessions[idx].messages.append(message)
        chatSessions[idx].updatedAt = Date()
        // Auto-title from the first user message. The gate is "is this still a
        // placeholder", NOT one spelled-out literal: an agent thread starts as
        // "New agent", and a literal compare would leave it that way forever.
        if ChatSessionTitle.isPlaceholder(chatSessions[idx].title),
           message.role == .user,
           let title = ChatSessionTitle.derived(fromFirstMessage: message.content) {
            chatSessions[idx].title = title
        }
    }

    /// Remove a transient message (the reply placeholder shown while a turn
    /// prepares) without the delete path's bookkeeping: it owns no files and
    /// was never part of the conversation.
    func discardTransientMessage(in sessionId: UUID, messageId: UUID) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.firstIndex(where: { $0.id == messageId })
        else { return }
        chatSessions[sIdx].messages.remove(at: mIdx)
    }

    /// Drop one message from a conversation.
    func deleteMessage(in sessionId: UUID, messageId: UUID) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = chatSessions[sIdx].messages.firstIndex(where: { $0.id == messageId })
        else { return }
        var removed = IndexSet(integer: mIdx)
        var i = mIdx + 1
        while i < chatSessions[sIdx].messages.count,
              chatSessions[sIdx].messages[i].toolCallId != nil {
            removed.insert(i)
            i += 1
        }
        // Captured BEFORE the removal, because the transcript is the only record
        // of which files a message owned.
        let dropped = removed.map { chatSessions[sIdx].messages[$0] }
        chatSessions[sIdx].messages.remove(atOffsets: removed)
        // The second and last removal site. A message delete is a FINAL act, so
        // its files go now: leaving them would orphan them for good, since the
        // session-level cleanup reads the messages a session still holds.
        // `truncateMessages` deliberately does not do this - regenerate and
        // edit-and-resend truncate and then rebuild the turn from the very same
        // `ChatImage` values, paths included.
        for path in AttachmentStore.removablePaths(orphanedBy: dropped, in: chatSessions) {
            AttachmentStore.remove(path)
        }
        chatSessions[sIdx].updatedAt = Date()
        saveChatHistory()
    }

    /// Drop the model's turn that ends at `messageId`: that message and
    /// everything above it back to the nearest boundary (`ChatTurn`), so a
    /// tool call never outlives its results and the reader's question stays.
    func deleteTurn(in sessionId: UUID, endingAt messageId: UUID) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              let range = ChatTurn.deletionRange(endingAt: messageId, in: chatSessions[sIdx].messages)
        else { return }
        let dropped = Array(chatSessions[sIdx].messages[range])
        chatSessions[sIdx].messages.removeSubrange(range)
        for path in AttachmentStore.removablePaths(orphanedBy: dropped, in: chatSessions) {
            AttachmentStore.remove(path)
        }
        chatSessions[sIdx].updatedAt = Date()
        saveChatHistory()
    }

    /// Drops every message from `count` onward, keeping only the first `count`.
    /// Used by regenerate (drop the old user turn + reply so `runTurn` can
    /// re-append a fresh copy) and by edit-and-resend (drop everything from
    /// the edited message onward before resubmitting its new text).
    func truncateMessages(in sessionId: UUID, keepingFirst count: Int) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              count < chatSessions[sIdx].messages.count else { return }
        chatSessions[sIdx].messages.removeSubrange(count...)
        chatSessions[sIdx].updatedAt = Date()
        saveChatHistory()
    }

    /// - Parameter addingCompletionTokens: the usage describes a SECOND
    ///   generation into a message that already holds one (a continuation), so
    ///   the completion count is added rather than replaced. `content` is
    ///   appended here by construction, and a footnote reading "42 tokens"
    ///   under a reply of 900 describes only the sentence that finished it.
    ///   The prompt count and the rate stay the latest generation's: the prompt
    ///   for a continuation already includes everything before it, and a rate
    ///   is not a quantity to sum.
    func updateLastMessage(in sessionId: UUID, content: String? = nil, reasoning: String? = nil, streaming: Bool? = nil, usage: TokenUsage? = nil, addingCompletionTokens: Bool = false, truncation: TruncationNotice.Notice? = nil) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }),
              !chatSessions[sIdx].messages.isEmpty else { return }
        let mIdx = chatSessions[sIdx].messages.count - 1
        if let content { chatSessions[sIdx].messages[mIdx].content += content }
        if let truncation { chatSessions[sIdx].messages[mIdx].truncationNotice = truncation }
        if let usage {
            chatSessions[sIdx].messages[mIdx].promptTokens = usage.promptTokens
            chatSessions[sIdx].messages[mIdx].completionTokens = addingCompletionTokens
                ? (chatSessions[sIdx].messages[mIdx].completionTokens ?? 0) + usage.completionTokens
                : usage.completionTokens
            chatSessions[sIdx].messages[mIdx].tokensPerSecond = usage.tokensPerSecond
        }
        if let reasoning { chatSessions[sIdx].messages[mIdx].reasoningContent = (chatSessions[sIdx].messages[mIdx].reasoningContent ?? "") + reasoning }
        if let streaming { chatSessions[sIdx].messages[mIdx].isStreaming = streaming }

        // Thinking ends at the first content delta, or at stream end for a
        // reasoning-only reply. Measured from the message's timestamp, so it
        // includes the prefill (time the user waited on the pulsing brain).
        let msg = chatSessions[sIdx].messages[mIdx]
        let answerStarted = (content?.isEmpty == false) || streaming == false
        if msg.thinkingSeconds == nil, answerStarted, msg.reasoningContent?.isEmpty == false {
            chatSessions[sIdx].messages[mIdx].thinkingSeconds =
                Date().timeIntervalSince(msg.timestamp)
        }
    }

    // MARK: - Agent Helpers

    func updatePlanStatus(in sessionId: UUID, planId: UUID, status: PlanStatus) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
        for mIdx in chatSessions[sIdx].messages.indices {
            if chatSessions[sIdx].messages[mIdx].agentPlan?.id == planId {
                chatSessions[sIdx].messages[mIdx].agentPlan?.status = status
                break
            }
        }
    }

    func appendToolResults(to sessionId: UUID, results: [StepResult]) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
        for mIdx in chatSessions[sIdx].messages.indices.reversed() {
            if chatSessions[sIdx].messages[mIdx].role == .assistant {
                chatSessions[sIdx].messages[mIdx].toolResults = results
                break
            }
        }
    }

    // MARK: - Persistence

    /// Writes what changed since the last save. Task-run and bridge sessions are
    /// never written: their transcripts live elsewhere (`ChatStore.save`).
    func saveChatHistory() {
        sidebarStore?.retryUnsavedGroups()
        chatStore?.save(chatSessions)
    }

    private func loadChatHistory() {
        do {
            let store = try ChatStore(legacySidebar: LegacySidebar(defaults: .standard))
            chatStore = store
            sidebarStore = SidebarStore(database: store.database)
            LegacySidebar.retire(from: .standard, backupPath: LegacySidebar.backupPath)
        } catch {
            NSLog("[chats] %@", "could not open \(ChatStore.defaultPath): \(error)")
        }
        chatSessions = chatStore?.load() ?? []
        sidebarGroups = sidebarStore?.loadGroups() ?? SidebarGroups()
        syncProjectChats()
        activeChatId = chatSessions.first?.id
    }

    // The welcome screen is a SHEET on the chat window (`showWelcome`,
    // presented by the chat scene) — it was a hand-built `NSWindow` around an
    // `NSHostingView` here, which is why it inherited no environment (every
    // object the starter card reads had to be passed in by hand or SwiftUI
    // trapped at first render) and why it could float over an empty desktop.
}
