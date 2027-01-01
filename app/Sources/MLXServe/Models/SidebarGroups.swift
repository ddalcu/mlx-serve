import Foundation

/// Sidebar projects keep the original group IDs and row placements in `sidebar_groups`.
struct SidebarGroups: Equatable {

    struct Group: Identifiable, Equatable {
        let id: UUID
        var name: String
        var parentId: UUID? = nil
        var position: Int
        var collapsed = false
        /// Groups created before projects have no folder until the user assigns one.
        var root: String?
    }

    private(set) var groups: [Group]

    init(_ groups: [Group] = []) {
        self.groups = groups
    }

    /// The parent the group shows under. A link that names a missing group or
    /// closes a cycle is cut, so every group shows somewhere.
    func parent(of id: UUID) -> UUID? {
        guard let group = groups.first(where: { $0.id == id }), let parentId = group.parentId else { return nil }
        var seen = Set<UUID>()
        var current: UUID? = parentId
        while let step = current, seen.insert(step).inserted {
            guard let node = groups.first(where: { $0.id == step }) else { return step == parentId ? nil : parentId }
            if step == id { return nil }
            current = node.parentId
        }
        return parentId
    }

    /// In sidebar order: by position, a tie keeping the stored order.
    func children(of parent: UUID?) -> [Group] {
        groups.filter { self.parent(of: $0.id) == parent }.sorted { $0.position < $1.position }
    }

    /// Every group, each followed by its subtree.
    var ordered: [Group] {
        func subtree(_ parent: UUID?) -> [Group] {
            children(of: parent).flatMap { [$0] + subtree($0.id) }
        }
        return subtree(nil)
    }

    /// Last among its siblings; nil when the name is blank.
    @discardableResult
    mutating func create(_ name: String, in parent: UUID? = nil, root: String? = nil) -> UUID? {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return nil }
        let position = (children(of: parent).map(\.position).max() ?? -1) + 1
        let group = Group(id: UUID(), name: name, parentId: parent, position: position, root: root)
        groups.append(group)
        return group.id
    }

    mutating func createProject(at folder: URL) -> UUID? {
        create(folder.lastPathComponent, root: folder.path)
    }

    func root(of id: UUID?) -> String? {
        guard let id else { return nil }
        return groups.first { $0.id == id }?.root
    }

    mutating func setRoot(_ id: UUID, to path: String) {
        guard let i = groups.firstIndex(where: { $0.id == id }) else { return }
        groups[i].root = path
    }

    /// Apply after the ordinary chat defaults. Moving an existing row never runs this.
    func configureNewChat(_ chat: inout ChatSession, in id: UUID) {
        chat.groupId = id
        chat.mode = .agent
        syncWorkspace(of: &chat)
    }

    @discardableResult
    func syncWorkspace(of chat: inout ChatSession) -> Bool {
        guard let root = root(of: chat.groupId), chat.workingDirectory != root else { return false }
        chat.workingDirectory = root
        return true
    }

    func terminalWorkspace(in id: UUID?, askingFor name: String?, pick: (String) -> String?) -> String? {
        if let root = root(of: id) { return root }
        guard let name else { return ChatSession.defaultWorkingDirectory }
        return pick(name)
    }

    mutating func rename(_ id: UUID, to name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, let i = groups.firstIndex(where: { $0.id == id }) else { return }
        groups[i].name = name
    }

    /// Its subgroups take its place among its siblings. Its rows are the
    /// caller's (`SidebarChatRows.dissolving`).
    mutating func delete(_ id: UUID) {
        guard groups.contains(where: { $0.id == id }) else { return }
        let parent = parent(of: id)
        let order = children(of: parent).flatMap { $0.id == id ? children(of: id) : [$0] }.map(\.id)
        groups.removeAll { $0.id == id }
        for (position, child) in order.enumerated() {
            guard let i = groups.firstIndex(where: { $0.id == child }) else { continue }
            groups[i].parentId = parent
            groups[i].position = position
        }
    }

    mutating func toggleCollapsed(_ id: UUID) {
        guard let i = groups.firstIndex(where: { $0.id == id }) else { return }
        groups[i].collapsed.toggle()
    }

    /// Groups in sidebar order (empty ones too), each with its rows in the
    /// order given; rows naming no known group stay where they were.
    func partition(_ rows: [SidebarChatRows.Row])
        -> (groups: [(group: Group, rows: [SidebarChatRows.Row])], ungrouped: [SidebarChatRows.Row]) {
        let known = Set(groups.map(\.id))
        var byGroup: [UUID: [SidebarChatRows.Row]] = [:]
        var ungrouped: [SidebarChatRows.Row] = []
        for row in rows {
            if let g = row.groupId, known.contains(g) {
                byGroup[g, default: []].append(row)
            } else {
                ungrouped.append(row)
            }
        }
        return (ordered.map { ($0, byGroup[$0.id] ?? []) }, ungrouped)
    }
}
