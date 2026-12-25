import AppKit
import Carbon.HIToolbox

struct ShortcutChord: Equatable, Codable {
    let code: UInt32
    let modifiers: UInt32

    enum Conflict { case otherBinding, system, unavailable }

    static var systemShortcuts: [[String: Any]] {
        var list: Unmanaged<CFArray>?
        guard CopySymbolicHotKeys(&list) == noErr, let list else { return [] }
        return list.takeRetainedValue() as? [[String: Any]] ?? []
    }

    func conflict(other: Self?, system: [[String: Any]]) -> Conflict? {
        if self == other { return .otherBinding }
        let claimed = system.contains {
            $0[kHISymbolicHotKeyEnabled] as? Bool == true &&
            ($0[kHISymbolicHotKeyCode] as? NSNumber)?.uint32Value == code &&
            ($0[kHISymbolicHotKeyModifiers] as? NSNumber)?.uint32Value == modifiers
        }
        return claimed ? .system : nil
    }

    func availableForRegistration() -> Bool {
        // Shared registration can succeed even when another process owns the shortcut exclusively.
        // Probe briefly before enabling or rebinding. This cannot detect shared bindings.
        var ref: EventHotKeyRef?
        let id = EventHotKeyID(signature: 0x4D4C_5851, id: 3)
        let status = RegisterEventHotKey(code, modifiers, id, GetEventDispatcherTarget(),
                                         UInt32(kEventHotKeyExclusive), &ref)
        guard status == noErr, let ref else { return false }
        return UnregisterEventHotKey(ref) == noErr
    }

    func checkChange(from current: Self?, other: Self?, enabled: Bool = true,
                     system: [[String: Any]], approved: Self? = nil, available: () -> Bool) -> Conflict? {
        guard enabled else { return nil }
        if let issue = conflict(other: other, system: system) {
            // Some system shortcuts allow shared registration but reject exclusive probes. App shortcuts always take precedence in conflict checks.
            return issue == .system && self == approved ? nil : issue
        }
        // Probing our own registration would report a false conflict.
        return self == current || available() ? nil : .unavailable
    }

    func activate(other: Self?, system: [[String: Any]], approved: Self? = nil, available: () -> Bool, register: () -> Bool) -> Conflict? {
        if let issue = checkChange(from: nil, other: other, system: system, approved: approved, available: available) {
            return issue
        }
        return register() ? nil : .unavailable
    }

    static var launcher: Self {
        Self(code: QuickLauncherHotKey.keyCode, modifiers: QuickLauncherHotKey.carbonModifiers)
    }
}

enum ShortcutOwner: String {
    case launcher, dictation

    private var preference: String { "approvedSystemShortcut." + rawValue }

    func approval(in defaults: UserDefaults = .standard) -> ShortcutChord? {
        guard let data = defaults.data(forKey: preference) else { return nil }
        return try? JSONDecoder().decode(ShortcutChord.self, from: data)
    }

    func saveApproval(_ key: ShortcutChord?, in defaults: UserDefaults = .standard) {
        defaults.set(key.flatMap { try? JSONEncoder().encode($0) }, forKey: preference)
    }

    @MainActor
    func approval(for key: ShortcutChord, other: ShortcutChord?, system: [[String: Any]],
                  interactive: Bool) -> ShortcutChord? {
        guard key.conflict(other: other, system: system) == .system else { return nil }
        if approval() == key { return key }
        guard interactive else { return nil }
        let label = HotKeyDisplay.string(keyCode: key.code, carbonModifiers: key.modifiers)
        let alert = NSAlert()
        alert.messageText = L10n.format("Use %@ anyway?", label)
        alert.informativeText = L10n.text("macOS also uses this shortcut and may handle it first. Your system settings will stay unchanged.")
        alert.addButton(withTitle: L10n.text("Cancel"))
        alert.addButton(withTitle: L10n.text("Use Anyway"))
        return alert.runModal() == .alertSecondButtonReturn ? key : nil
    }
}

extension DictationOptions {
    var chord: ShortcutChord { ShortcutChord(code: keyCode, modifiers: modifiers) }
}

@MainActor
extension AppState {
    var activeLauncherShortcut: ShortcutChord? { quickLauncherEnabled ? .launcher : nil }
    var activeDictationShortcut: ShortcutChord? { systemDictation.registered ? serverOptions.dictation.chord : nil }

    func setDictationEnabled(_ enabled: Bool, interactive: Bool = true) {
        var next = serverOptions.dictation
        next.enabled = enabled
        if enabled && !systemDictation.registered {
            let key = next.chord
            let system = ShortcutChord.systemShortcuts
            let approved = ShortcutOwner.dictation.approval(for: key, other: activeLauncherShortcut, system: system, interactive: interactive)
            let conflict = key.activate(other: activeLauncherShortcut, system: system, approved: approved,
                                        available: key.availableForRegistration) {
                systemDictation.configure(next)
                return systemDictation.registered
            }
            if let conflict {
                showShortcutConflict(conflict, dictation: true)
                // Keeps the saved choice, like the launcher.
                next = serverOptions.dictation
            } else {
                ShortcutOwner.dictation.saveApproval(approved)
            }
        }
        serverOptions.dictation = next
    }

    func showShortcutConflict(_ issue: ShortcutChord.Conflict, dictation: Bool) {
        let reason: String
        switch issue {
        case .otherBinding:
            reason = L10n.text(dictation ? "Already assigned to Quick Launcher." : "Already assigned to dictation.")
        case .system:
            reason = L10n.text("macOS uses this shortcut. Check System Settings → Keyboard → Keyboard Shortcuts.")
        case .unavailable:
            reason = L10n.text("Shortcut unavailable")
        }
        let title = L10n.text(dictation ? "System dictation" : "Quick Launcher")
        let key = dictation ? serverOptions.dictation.chord : .launcher
        let label = HotKeyDisplay.string(keyCode: key.code, carbonModifiers: key.modifiers)
        shortcutNotice.show(L10n.format("%@ was not enabled (%@). %@", title, label, reason))
    }
}
