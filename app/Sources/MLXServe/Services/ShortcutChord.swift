import Foundation
import Carbon.HIToolbox

struct ShortcutChord: Equatable {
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
        // 普通注册在其他进程独占时仍会成功。仅在启用或改键前短暂请求独占，不能用它识别非独占注册。
        var ref: EventHotKeyRef?
        let id = EventHotKeyID(signature: 0x4D4C_5851, id: 3)
        let status = RegisterEventHotKey(code, modifiers, id, GetEventDispatcherTarget(),
                                         UInt32(kEventHotKeyExclusive), &ref)
        guard status == noErr, let ref else { return false }
        return UnregisterEventHotKey(ref) == noErr
    }

    func checkChange(from current: Self?, other: Self?, enabled: Bool = true,
                     system: [[String: Any]], available: () -> Bool) -> Conflict? {
        guard enabled else { return nil }
        if let conflict = conflict(other: other, system: system) { return conflict }
        // 已注册的当前组合不能再注册一次，否则会把自己当成冲突。
        return self == current || available() ? nil : .unavailable
    }

    func activate(other: Self?, system: [[String: Any]], available: () -> Bool, register: () -> Bool) -> Conflict? {
        if let issue = checkChange(from: nil, other: other, system: system, available: available) {
            return issue
        }
        return register() ? nil : .unavailable
    }

    static var launcher: Self {
        Self(code: QuickLauncherHotKey.keyCode, modifiers: QuickLauncherHotKey.carbonModifiers)
    }
}

extension DictationOptions {
    var chord: ShortcutChord { ShortcutChord(code: keyCode, modifiers: modifiers) }
}

@MainActor
extension AppState {
    var activeLauncherShortcut: ShortcutChord? { quickLauncherEnabled ? .launcher : nil }
    var activeDictationShortcut: ShortcutChord? { systemDictation.registered ? serverOptions.dictation.chord : nil }

    func setDictationEnabled(_ enabled: Bool) {
        var next = serverOptions.dictation
        next.enabled = enabled
        if enabled && !systemDictation.registered {
            let key = next.chord
            let conflict = key.activate(other: activeLauncherShortcut, system: ShortcutChord.systemShortcuts,
                                        available: key.availableForRegistration) {
                systemDictation.configure(next)
                return systemDictation.registered
            }
            if let conflict {
                showShortcutConflict(conflict, dictation: true)
                // Keeps the saved choice, like the launcher.
                next = serverOptions.dictation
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
