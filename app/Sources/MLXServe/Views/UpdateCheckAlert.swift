import AppKit

/// What a user-initiated update check has to say when it finishes.
///
/// Pure so the wording is testable without a network or a window: the menu
/// item's only job is to turn `UpdateChecker`'s result into one of these and
/// hand it to `present(updates:)`. Without this the menu item would be a
/// control that silently does nothing when there is no update to see.
enum UpdateCheckPrompt: Equatable {
    case update(version: String)
    case upToDate(currentVersion: String)
    case failed(String)

    var title: String {
        switch self {
        case .update(let version):
            return L10n.format("MLX-Serve v%@ is available", version)
        case .upToDate:
            return L10n.text("You're up to date.")
        case .failed:
            return L10n.text("Couldn't check for updates.")
        }
    }

    var message: String {
        switch self {
        case .update:
            return L10n.text("Downloads MLX-Serve.dmg from the release, replaces the app, and relaunches.")
        case .upToDate(let currentVersion):
            return L10n.format("MLX-Serve v%@ is the latest version.", currentVersion)
        case .failed(let message):
            return message
        }
    }

    var primaryButton: String {
        switch self {
        case .update: return L10n.text("Download & Install")
        case .upToDate, .failed: return L10n.text("OK")
        }
    }

    var secondaryButton: String? {
        if case .update = self { return L10n.text("Later") }
        return nil
    }

    /// The outcome of one check, or nil when a check was already in flight
    /// (`check` returns without doing anything then, so there is nothing to
    /// report and an alert would lie). `phase` is read AFTER the await, so a
    /// failure the checker reported is what the user sees.
    static func outcome(
        update: AppUpdate?, phase: UpdateChecker.Phase, currentVersion: String
    ) -> UpdateCheckPrompt? {
        if let update { return .update(version: update.version) }
        switch phase {
        case .failed(let message): return .failed(message)
        case .checking, .downloading, .installing: return nil
        case .idle, .upToDate: return .upToDate(currentVersion: currentVersion)
        }
    }

    /// Present as an alert. An available update's first button starts the
    /// install, so the menu item is a complete path rather than a notification.
    @MainActor
    func present(updates: UpdateChecker) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: primaryButton)
        if let secondaryButton { alert.addButton(withTitle: secondaryButton) }
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        if case .update = self {
            Task { await updates.downloadAndInstall() }
        }
    }
}
