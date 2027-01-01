import Foundation

/// One section of the Settings screen — and one row of its sidebar.
///
/// The category is the SINGLE source of truth for a section's identity: the
/// sidebar row and the section header both read `title`/`sidebarLabel` from
/// here, so they can't drift, and a section declared without a category would
/// have no sidebar entry at all (pinned by `testEverySettingsSectionDeclaresACategory`).
///
/// Case order IS render order — the sidebar lists them top to bottom exactly as
/// the form lays them out.
enum SettingsCategory: String, CaseIterable, Identifiable, Hashable {
    case server
    case memory
    case lanSharing
    case providers
    case specDecode
    case performance
    case neuralEngine
    case engines
    case requestDefaults
    case interface
    case voice
    case sandbox
    case messaging
    case backup
    case updates
    /// Links out to the project. Deliberately its own category rather than
    /// rows inside Updates: that section is `selfUpdate`-gated, so on a Mac
    /// App Store build these would never render.
    case about

    var id: String { rawValue }

    /// Only sections whose controls all target the same engines need a shared badge.
    var applicableEngines: [ServerEngine] {
        self == .specDecode ? ServerEngine.mlxPaths : []
    }

    var title: String {
        switch self {
        case .server:            return "Server"
        case .lanSharing:        return "Cluster"
        case .providers:         return "Providers"
        case .memory:            return "Memory"
        case .performance:       return "Performance"
        case .neuralEngine:      return "Neural Engine"
        case .specDecode:        return "Speculative Decoding"
        case .engines:           return "Engines"
        case .requestDefaults:   return "Generation Defaults"
        case .interface:         return "Interface"
        case .voice:             return "Voice & Transcribe"
        case .sandbox:           return "Agent Sandbox"
        case .messaging:         return "Messaging — Telegram bot"
        case .backup:            return "Settings Backup"
        case .updates:           return "Updates"
        case .about:             return "About MLX-Serve"
        }
    }

    var sidebarLabel: String {
        switch self {
        case .messaging:         return "Messaging"
        default:                 return title
        }
    }

    /// SF Symbol for the sidebar row (free with the OS — no assets).
    var icon: String {
        switch self {
        case .server:            return "server.rack"
        case .lanSharing:        return "point.3.connected.trianglepath.dotted"
        case .providers:         return "cloud"
        case .memory:            return "memorychip"
        case .performance:       return "speedometer"
        case .neuralEngine:      return "cpu"
        case .specDecode:        return "hare"
        case .engines:           return "engine.combustion"
        case .requestDefaults:   return "slider.horizontal.3"
        case .interface:         return "paintbrush"
        case .voice:             return "waveform"
        case .sandbox:           return "shield.lefthalf.filled"
        case .messaging:         return "paperplane"
        case .backup:            return "externaldrive.badge.timemachine"
        case .updates:           return "arrow.down.circle"
        case .about:             return "star"
        }
    }

    /// Launch options stay editable even when another engine is serving.
    static func visible(selfUpdate: Bool) -> [SettingsCategory] {
        allCases.filter { selfUpdate || $0 != .updates }
    }
}

/// What the Settings sidebar has selected: everything, or one category.
///
/// INVARIANT — a selection and search text never coexist. Typing in the filter
/// forces this back to `.all` (`afterQueryEdit`), and picking a category clears
/// the field. Without that, you could select "Server" while a stale query still
/// narrowed its rows and be shown an empty pane with nothing explaining why.
enum SettingsSelection: Hashable {
    case all
    case category(SettingsCategory)

    /// Should the section for `category` render?
    func shows(_ category: SettingsCategory) -> Bool {
        switch self {
        case .all:               return true
        case .category(let c):   return c == category
        }
    }

    /// The selection after the search field changed. A non-blank query means the
    /// user is searching across everything, so snap back to All. A blank query
    /// changes nothing — clearing the field must not undo the category the user
    /// just picked (picking one is what cleared the field).
    static func afterQueryEdit(query: String, current: SettingsSelection) -> SettingsSelection {
        SettingsSearch.tokens(query).isEmpty ? current : .all
    }
}
