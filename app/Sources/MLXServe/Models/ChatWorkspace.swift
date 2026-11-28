import Foundation

/// What the chat window's detail column is showing.
enum ChatWorkspace: Equatable {
    /// The transcript for `AppState.activeChatId`.
    case conversation
    /// The model browser, on one of its sections.
    case models(ModelBrowserSection)
    /// A media generator (image / video / audio / 3D). `GenExperiment` is the
    /// catalogue — the SAME one the tray's tiles and the chat's discovery chips
    /// iterate, so the four can never disagree about what exists or in what
    /// order.
    case create(GenExperiment)
    /// Scheduled/on-demand agent tasks. A window until 2026-08-08; the same
    /// argument as the browser applies — a task is something you set up and then
    /// go back to chatting, not a place you live.
    case tasks
    /// The agent list + editor. The sidebar row used to open a MENU of agents,
    /// which made "Agents" mean "start a chat as somebody" — a different verb
    /// from every other row in that column, none of which start anything. It is
    /// a pane like Tasks now: the list is column two, the editor is the detail.
    case agents
    /// App settings. A window until 2026-08-08; the sidebar's row and the
    /// menu bar's ⌘, both switch to this mode now (the Window scene is gone).
    case settings
    /// A sandbox terminal (pi / hermes / shell in the guest VM), a row of the
    /// Chats section. A window until 2026-09-02 — and closing that window
    /// killed every live session, which is the whole reason it moved.
    case terminal(UUID)
    /// The web console's Monitoring view (`MonitoringPane`), hosted here rather
    /// than rebuilt natively, so there is one monitor to maintain.
    case monitoring

    var isMonitoring: Bool { self == .monitoring }

    var isModels: Bool {
        if case .models = self { return true }
        return false
    }

    var isTasks: Bool { self == .tasks }

    var isAgents: Bool { self == .agents }

    /// Whether this mode is laid out as a three-column split (sidebar, list,
    /// detail) rather than sidebar + content. One answer, read by the view: two
    /// separate checks are how one of them ends up on the wrong split.
    var isThreeColumn: Bool { isTasks || isAgents }

    var isSettings: Bool { self == .settings }

    var isTerminal: Bool { terminalId != nil }

    /// The terminal being shown, or nil outside terminal mode.
    var terminalId: UUID? {
        if case .terminal(let id) = self { return id }
        return nil
    }

    var isCreate: Bool {
        if case .create = self { return true }
        return false
    }

    /// The transcript — the only mode the chat gate may cover.
    var isConversation: Bool { self == .conversation }

    /// The generator being used, or nil outside create mode.
    var experiment: GenExperiment? {
        if case .create(let exp) = self { return exp }
        return nil
    }

    /// The section being browsed, or nil in conversation mode.
    var section: ModelBrowserSection? {
        if case .models(let section) = self { return section }
        return nil
    }

    static func modelBrowserEntry(section: ModelBrowserSection? = nil, localModels: [LocalModel]) -> ChatWorkspace {
        .models(section ?? .defaultSection(hasChatModels: localModels.contains(where: \.isChatPickable)))
    }

    /// Whether the "you need a model to chat" gate may cover the window.
    ///
    /// - Parameter palettePresented: the ⌘L model switcher. Two sheets on one
    ///   window is one sheet plus a thing nobody can see, so the gate stands
    ///   down for it exactly as it does for the welcome sheet and the models
    ///   pane — deferred, not dismissed. The usage dashboard is the same case.
    static func gateShouldPresent(gateIsBlocking: Bool,
                                  cancelled: Bool,
                                  workspace: ChatWorkspace,
                                  welcomePresented: Bool,
                                  palettePresented: Bool = false,
                                  usagePresented: Bool = false) -> Bool {
        gateIsBlocking && !cancelled && workspace.isConversation
            && !welcomePresented && !palettePresented && !usagePresented
    }
}
