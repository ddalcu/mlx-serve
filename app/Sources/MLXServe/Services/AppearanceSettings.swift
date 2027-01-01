import SwiftUI
import AppKit

/// Client-only display preferences (Settings ▸ Interface). `@AppStorage`-
/// backed rather than on `ServerOptions`: these never touch a launch flag,
/// so they don't belong in the CLI-args mirroring rule that field owns.

/// The one spelling of each UserDefaults key — `ChatMetrics`, the Settings
/// rows and the appearance modifier all read/write through these, so a typo
/// can't split a reader from its writer.
enum InterfacePrefKey {
    static let appearanceMode = "appearanceMode"
    static let accentColor = "accentColorName"
    static let textSize = "chatTextSize"
    /// `InterfaceTextSize`: every size on the `AppType` ladder, outside the chat transcript.
    static let interfaceTextSize = "interfaceTextSize"
    static let compactMode = "compactMode"
    static let chatColumn = "chatColumnWidth"
    /// Default `TerminalTheme` id for new sandbox terminals; a session can
    /// override it from its row's context menu.
    static let terminalTheme = "terminalTheme"
    /// "#RRGGBB" ground painted under the default terminal theme; "" = the
    /// theme's own.
    static let terminalBackground = "terminalBackground"
    /// OSC 52 clipboard writes from terminal output; unset reads false, so a
    /// program printing in a pane (a sandbox guest's included) cannot replace
    /// the host clipboard until the user opts in.
    static let terminalClipboard = "terminalClipboard"
    /// A `Bundle.main.localizations` code, or anything else = follow the Mac.
    static let language = "interfaceLanguage"
    /// The last `AppleLanguages` override this app wrote — the companion that
    /// tells "follow the Mac" which values in the app domain are ours.
    static let languageApplied = "interfaceLanguageApplied"
    /// How the Voice, Music and Sound tabs draw the player (`AudioPlayerStyle`).
    static let audioPlayerStyle = "audioPlayerStyle"
    /// Show the 3D Model row under Create in the sidebar (off by default).
    static let sidebarShow3D = "sidebarShow3D"
    static let sidebarCreateCollapsed = "sidebarCreateCollapsed"
}

/// The look of the player and the history in the Voice, Music and Sound tabs.
/// Both run the same player and AI Radio; only the drawing differs.
enum AudioPlayerStyle: String, CaseIterable, Identifiable, Codable {
    case modern, mlxAmp
    var id: String { rawValue }
    /// What the setting's menu shows. MLX-Amp is a name and stays as written.
    var label: String {
        switch self {
        case .mlxAmp: return "MLX-Amp"
        case .modern: return L10n.text("Modern")
        }
    }

    /// Every view reading the setting starts here.
    static let defaultStyle = AudioPlayerStyle.modern
}

/// How wide a conversation reads: fixed points, so resizing the window spends
/// the margins rather than reflowing the text; a window narrower than the
/// setting wraps to the window.
enum ChatColumnWidth: String, CaseIterable, Identifiable, Codable {
    case narrow, medium, wide
    var id: String { rawValue }
    var label: String {
        switch self {
        case .narrow: return "Narrow"
        case .medium: return "Medium"
        case .wide: return "Wide"
        }
    }
    /// nil = the window decides (`ChatMetrics.contentWidthFraction` of it).
    var proseWidth: CGFloat? {
        switch self {
        case .narrow: return 840
        case .medium: return 1260
        case .wide: return nil
        }
    }

    /// Narrower than the column: a user bubble reaching the reply's left edge
    /// stops reading as the other side of the conversation.
    var userBubbleWidth: CGFloat {
        switch self {
        case .narrow: return 700
        case .medium, .wide: return 900
        }
    }

    /// ⌘⌥1 / ⌘⌥2 / ⌘⌥3, narrowest first, in View ▸ Interface. ⌘ combos never
    /// reach an embedded terminal, unlike bare function or Control keys.
    var menuShortcut: KeyEquivalent {
        switch self {
        case .narrow: return "1"
        case .medium: return "2"
        case .wide: return "3"
        }
    }

    static var current: ChatColumnWidth {
        ChatColumnWidth(rawValue: UserDefaults.standard.string(forKey: InterfacePrefKey.chatColumn) ?? "") ?? .wide
    }
}

enum AppAppearanceMode: String, CaseIterable, Identifiable, Codable {
    case system, light, dark
    var id: String { rawValue }
    var label: String {
        switch self {
        case .system: return "System"
        case .light: return "Light"
        case .dark: return "Dark"
        }
    }
    /// nil = follow the system appearance (no override).
    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
    /// The AppKit twin, for windows whose chrome SwiftUI does not own (the
    /// Quick Launcher's NSPanel + its glass — forced-dark content over a
    /// system-light glass reads as a broken half-theme).
    var nsAppearance: NSAppearance? {
        switch self {
        case .system: return nil
        case .light: return NSAppearance(named: .aqua)
        case .dark: return NSAppearance(named: .darkAqua)
        }
    }

    static var current: AppAppearanceMode {
        AppAppearanceMode(rawValue: UserDefaults.standard.string(forKey: InterfacePrefKey.appearanceMode) ?? "") ?? .system
    }
}

/// Settings ▸ Interface ▸ Language: follow the Mac, or one catalog the app
/// ships. The named rows ARE the bundle's localizations, so a catalog added
/// later is listed without a code change, and a code a build no longer ships
/// reads as following the Mac rather than an unselected picker.
struct AppLanguageChoice: Identifiable, Hashable {
    /// nil = follow the Mac.
    let code: String?
    let label: String
    var id: String { code ?? "" }

    init(code: String?, label: String) {
        self.code = code
        self.label = label
    }

    /// The only row whose label is a word to translate; every other row is a
    /// language's own spelling, shown verbatim in the language itself.
    static let system = AppLanguageChoice(code: nil, label: L10n.text("System Default"))

    /// "System Default" first, then every catalog the bundle ships, each in
    /// its own spelling.
    static var all: [AppLanguageChoice] {
        rows(for: Bundle.main.localizations)
    }

    /// One row per catalog, in the bundle's own order. `Base` is the
    /// storyboard shell, not a language, and the bundle lists a code twice
    /// when it is both declared and shipped — `CFBundleLocalizations` names
    /// `zh-Hans` and `ko` and an `.lproj` of each ships — so the first
    /// sighting of a code wins and no language is drawn twice.
    static func rows(for localizations: [String]) -> [AppLanguageChoice] {
        var rows: [AppLanguageChoice] = [system]
        for code in localizations where code != "Base" && !rows.contains(where: { $0.code == code }) {
            rows.append(AppLanguageChoice(code: code, label: autonym(code)))
        }
        return rows
    }

    private static func autonym(_ code: String) -> String {
        // Each language named in its own spelling, the script spelled out:
        // zh-Hans reads 简体中文, the way System Settings lists it. The locale
        // and the value are the same identifier, so the answer is never a
        // translation of the name into some other language.
        NSLocale(localeIdentifier: code).displayName(forKey: .identifier, value: code) ?? code
    }

    /// The row a stored preference names. Anything the bundle does not ship
    /// — an empty value, a code a previous build had — is the Mac's own.
    init(raw: String, localizations: [String]) {
        if localizations.contains(raw) {
            self.init(code: raw, label: Self.autonym(raw))
        } else {
            self = AppLanguageChoice.system
        }
    }
}

enum ChatTextSize: String, CaseIterable, Identifiable, Codable {
    case small, medium, large, xlarge
    var id: String { rawValue }
    var label: String {
        switch self {
        case .small: return "Small"
        case .medium: return "Default"
        case .large: return "Large"
        case .xlarge: return "Extra Large"
        }
    }
    /// Prose size (`ChatMetrics.transcriptFontSize`). `.medium` is the size
    /// this shipped with before the setting existed — changing it moves
    /// everyone, changing the others doesn't.
    var proseSize: CGFloat {
        switch self {
        case .small: return 12
        case .medium: return 14
        case .large: return 16
        case .xlarge: return 19
        }
    }
    /// Fenced/inline code size (`ChatMetrics.transcriptCodeFontSize`) — kept
    /// 1–2pt under prose at every step (mono glyphs run wide, so code at
    /// prose size reads larger than the sentence around it).
    var codeSize: CGFloat {
        switch self {
        case .small: return 11
        case .medium: return 13
        case .large: return 15
        case .xlarge: return 17
        }
    }
}

/// The rest of the app's text, as `ChatTextSize` is the transcript's: one factor over the
/// `AppType` ladder, so every step moves together and keeps its rank.
enum InterfaceTextSize: String, CaseIterable, Identifiable, Codable {
    case small, medium, large, xlarge
    var id: String { rawValue }
    var label: String {
        switch self {
        case .small: return "Small"
        case .medium: return "Default"
        case .large: return "Large"
        case .xlarge: return "Extra Large"
        }
    }
    var factor: CGFloat {
        switch self {
        case .small: return 0.92
        case .medium: return 1
        case .large: return 1.12
        case .xlarge: return 1.25
        }
    }
}

/// The live interface size. Observable, so a view whose body asks `Font.app` for a size redraws
/// the moment it changes: no relaunch, and no window rebuilt.
@Observable
final class InterfaceTextScale {
    static let shared = InterfaceTextScale()

    @ObservationIgnored private let defaults: UserDefaults
    var size: InterfaceTextSize {
        didSet { defaults.set(size.rawValue, forKey: InterfacePrefKey.interfaceTextSize) }
    }

    /// A column width, in points at the default size, that holds text drawn at this one.
    func width(_ points: CGFloat) -> CGFloat { (points * size.factor).rounded() }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        size = InterfaceTextSize(rawValue: defaults.string(forKey: InterfacePrefKey.interfaceTextSize) ?? "") ?? .medium
    }
}

enum AppAccentColor: String, CaseIterable, Identifiable, Codable {
    case system, blue, purple, pink, red, orange, yellow, green, graphite
    var id: String { rawValue }
    var label: String { self == .system ? "System" : rawValue.capitalized }
    /// nil = follow the system accent color (no `.tint` override).
    var color: Color? {
        switch self {
        case .system: return nil
        case .blue: return .blue
        case .purple: return .purple
        case .pink: return .pink
        case .red: return .red
        case .orange: return .orange
        case .yellow: return .yellow
        case .green: return .green
        case .graphite: return .gray
        }
    }
}

/// Applied to every window scene's root content in `MLXCoreApp.body` — BY
/// HAND per scene, so a new scene CAN forget it; the scan in
/// `AppearanceSettingsTests` is what catches that, the same reasoning as the
/// window-injection rules in app/CLAUDE.md.
struct AppAppearance: ViewModifier {
    @AppStorage(InterfacePrefKey.appearanceMode) private var modeRaw = AppAppearanceMode.system.rawValue
    @AppStorage(InterfacePrefKey.accentColor) private var accentRaw = AppAccentColor.system.rawValue

    func body(content: Content) -> some View {
        let mode = AppAppearanceMode(rawValue: modeRaw) ?? .system
        let accent = AppAccentColor(rawValue: accentRaw) ?? .system
        content
            .preferredColorScheme(mode.colorScheme)
            .tint(accent.color)
    }
}

extension View {
    func appAppearance() -> some View { modifier(AppAppearance()) }
}
