import Foundation

/// The sandbox terminal rows in the chat sidebar. Pure — pinned by
/// TerminalSessionListTests.
///
/// Several agent sessions run concurrently: each is one more ssh connection
/// into the SAME guest sshd (dropbear multiplexes; one mirror port serves
/// them all). The model owns ordering, phases and stable display names. Which
/// row is SHOWING is `ChatWorkspace.terminal(id)`; the processes live in
/// `TerminalSessionStore`.
struct TerminalSessionList: Equatable, Decodable {

    struct Session: Identifiable, Equatable, Codable {
        /// Where the process runs: ssh into the guest VM, or a host CLI
        /// (Claude Code, opencode, …) spawned on this Mac.
        enum Kind: String, Equatable, Codable { case sandbox, host }

        enum Phase: Equatable {
            /// Restored after an app restart; starts when the row is opened.
            case suspended
            case preparing
            case live
            case exited(Int32?)
            /// Preflight or boot failed; the row shows the message + its fix.
            case failed(String)
        }
        let id: UUID
        let label: String        // registry label: "pi" / "hermes" / "shell"
        let autoName: String     // "pi", "pi 2" — assigned at creation, never renumbered
        /// A user rename ("Rename…" on the row); nil = `autoName`.
        var customName: String? = nil
        var displayName: String { customName ?? autoName }
        let agentId: String?     // sandbox agent or host CLI id; nil = sandbox shell
        let workspace: String    // host folder, hot-mounted in the guest
        let createdAt: Date
        var kind: Kind = .sandbox
        var phase: Phase
        /// A per-session `TerminalTheme` pick; nil = the Settings default.
        var themeId: String? = nil
        /// Shown in its own window ("Move Tab to New Window") rather than the
        /// chat window's detail column. The terminal view has ONE parent, so
        /// the row raises that window instead of showing the pane.
        var isInOwnWindow = false
        /// Launches continue the agent's last conversation (a restored row).
        var resumes = false
        /// Set by `suspend` in this run (not persisted) so a popped-out window
        /// dismisses on pause while a relaunch-restored window still resumes.
        var pausedByUser = false
        /// Its sidebar group (nil = the root) and dragged position (`SidebarChatRows.Placement`).
        var groupId: UUID? = nil
        var position: Int? = nil

        var isActive: Bool {
            switch phase {
            case .preparing, .live: return true
            case .suspended, .exited, .failed: return false
            }
        }

        /// Only a live session can be paused; pausing `.preparing` would race
        /// with the in-flight boot and block on `bootLock`.
        var canSuspend: Bool { phase == .live }

        /// What is stored (`SidebarStore.terminalColumns`); the rest is this run's.
        enum CodingKeys: String, CodingKey, CaseIterable {
            case id, label, autoName, customName, agentId, workspace, createdAt, kind, themeId
            case groupId, position
        }

        init(id: UUID, label: String, autoName: String, agentId: String?, workspace: String,
             createdAt: Date, kind: Kind = .sandbox, phase: Phase) {
            self.id = id; self.label = label; self.autoName = autoName; self.agentId = agentId
            self.workspace = workspace; self.createdAt = createdAt; self.kind = kind; self.phase = phase
        }

        /// No process outlives a quit, so a decoded row waits to be opened.
        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            id = try c.decode(UUID.self, forKey: .id)
            label = try c.decode(String.self, forKey: .label)
            autoName = try c.decode(String.self, forKey: .autoName)
            customName = try c.decodeIfPresent(String.self, forKey: .customName)
            agentId = try c.decodeIfPresent(String.self, forKey: .agentId)
            workspace = try c.decode(String.self, forKey: .workspace)
            createdAt = try c.decode(Date.self, forKey: .createdAt)
            kind = try c.decode(Kind.self, forKey: .kind)
            themeId = try c.decodeIfPresent(String.self, forKey: .themeId)
            groupId = try c.decodeIfPresent(UUID.self, forKey: .groupId)
            position = try c.decodeIfPresent(Int.self, forKey: .position)
            phase = .suspended
            resumes = true
        }
    }

    private(set) var sessions: [Session] = []
    /// Per-label session ordinals. While the app runs a closed "pi" never frees
    /// its number, so "pi 2" can't silently become "pi" mid-session.
    private var ordinals: [String: Int] = [:]

    init() {}

    /// Stored rows after a relaunch. The ordinals are read back from their
    /// auto names, so a number a closed row held may be used again.
    init(restoring sessions: [Session]) {
        self.sessions = sessions
        for s in sessions {
            guard let n = s.autoName == s.label ? 1 : Int(s.autoName.dropFirst(s.label.count + 1)) else { continue }
            ordinals[s.label] = max(ordinals[s.label] ?? 0, n)
        }
    }

    func session(_ id: UUID) -> Session? { sessions.first { $0.id == id } }

    @discardableResult
    mutating func addPreparing(label: String, agentId: String?, workspace: String,
                               kind: Session.Kind = .sandbox) -> UUID {
        let n = (ordinals[label] ?? 0) + 1
        ordinals[label] = n
        let s = Session(id: UUID(), label: label,
                        autoName: n == 1 ? label : "\(label) \(n)",
                        agentId: agentId, workspace: workspace, createdAt: Date(),
                        kind: kind, phase: .preparing)
        sessions.append(s)
        return s.id
    }

    mutating func setTheme(_ id: UUID, themeId: String?) {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[i].themeId = themeId
    }

    /// Blank restores the auto name.
    mutating func rename(_ id: UUID, to name: String) {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        sessions[i].customName = trimmed.isEmpty ? nil : trimmed
    }

    mutating func setPlacements(_ placements: [UUID: SidebarChatRows.Placement]) {
        for i in sessions.indices {
            guard let p = placements[sessions[i].id] else { continue }
            sessions[i].groupId = p.group
            sessions[i].position = p.position
        }
    }

    mutating func setInOwnWindow(_ id: UUID, _ flag: Bool) {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[i].isInOwnWindow = flag
    }

    mutating func markLive(_ id: UUID) { setPhase(id, .live) }

    mutating func markExited(_ id: UUID, exitCode: Int32?) { setPhase(id, .exited(exitCode)) }

    mutating func markFailed(_ id: UUID, message: String) { setPhase(id, .failed(message)) }

    private mutating func setPhase(_ id: UUID, _ phase: Session.Phase) {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[i].phase = phase
    }

    /// A workspace remount restarts a living session IN PLACE: same row, same
    /// display name. Exited/failed rows stay as they are.
    mutating func restart(_ id: UUID) {
        guard let i = sessions.firstIndex(where: { $0.id == id }), sessions[i].isActive else { return }
        sessions[i].phase = .preparing
    }

    /// A failed or restored row starts again in place (the fix button / Retry / opening it).
    @discardableResult
    mutating func retry(_ id: UUID) -> Bool {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return false }
        switch sessions[i].phase {
        case .failed, .suspended:
            sessions[i].phase = .preparing
            sessions[i].pausedByUser = false
            return true
        case .preparing, .live, .exited:
            return false
        }
    }

    mutating func close(_ id: UUID) {
        sessions.removeAll { $0.id == id }
    }

    /// Move a live session to `.suspended` (keeping the row and `resumes = true`)
    /// so the VM can be stopped to free memory and the user can resume later.
    @discardableResult
    mutating func suspend(_ id: UUID) -> Bool {
        guard let i = sessions.firstIndex(where: { $0.id == id }), sessions[i].canSuspend else { return false }
        sessions[i].phase = .suspended
        sessions[i].resumes = true
        sessions[i].isInOwnWindow = false
        sessions[i].pausedByUser = true
        return true
    }

    var hasActiveSandboxSession: Bool {
        sessions.contains { $0.kind == .sandbox && $0.isActive }
    }

    func displayName(_ id: UUID) -> String { session(id)?.displayName ?? "" }

    /// The newest preparing/live session for an agent label.
    func mostRecentActive(label: String) -> UUID? {
        sessions.last { $0.label == label && $0.isActive }?.id
    }

    /// Pause/End only matters for the last active sandbox session: it alone
    /// decides whether the shared VM keeps its memory. Host sessions have no
    /// VM, and other sandbox tabs close silently while one still holds it.
    func closeNeedsConfirmation(_ id: UUID) -> Bool {
        guard let s = session(id), s.kind == .sandbox, s.isActive else { return false }
        return !sessions.contains { $0.id != id && $0.kind == .sandbox && $0.isActive }
    }

    /// Honest per-session exit notice; nil unless the session actually exited.
    func exitNotice(_ id: UUID) -> String? {
        guard let s = session(id), case .exited(let code) = s.phase else { return nil }
        if let code, code != 0 { return "\(s.displayName) session ended (exit \(code))" }
        return "\(s.displayName) session ended"
    }
}
