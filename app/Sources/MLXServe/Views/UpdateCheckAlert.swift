import AppKit

/// What a user-initiated update check has to say when it finishes.
///
/// Pure so the mapping is testable without a network or a window.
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

    /// The outcome of one check, or nil when the updater was already busy
    /// (`check` returned without doing anything, so an alert would lie).
    /// `phase` is read AFTER the await, so a reported failure is what the user sees.
    static func outcome(
        update: AppUpdate?, phase: UpdateChecker.Phase, currentVersion: String
    ) -> UpdateCheckPrompt? {
        if let update { return .update(version: update.version) }
        if case .failed(let message) = phase { return .failed(message) }
        return UpdateChecker.isBusy(phase) ? nil : .upToDate(currentVersion: currentVersion)
    }

    /// An available update's first button starts the install.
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
