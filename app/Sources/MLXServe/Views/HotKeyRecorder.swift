import SwiftUI
import AppKit
import Carbon.HIToolbox

// MARK: - Pure capture rules

/// What one key event means to the recorder — pure so the rules are testable
/// without synthesizing NSEvents.
enum HotKeyCapture {
    enum Verdict: Equatable {
        case captured(keyCode: UInt32, modifiers: UInt32)
        /// A bare letter/digit would fight every other app's typing the
        /// instant this combo won a global registration.
        case needsModifier
        /// A key `HotKeyDisplay` cannot name would render as "Key 47" in
        /// Settings and the tray — refused here rather than bound unnameable.
        case unmapped
    }

    static func verdict(keyCode: UInt32, modifiers: UInt32) -> Verdict {
        guard modifiers != 0 else { return .needsModifier }
        guard HotKeyDisplay.hasName(keyCode) else { return .unmapped }
        return .captured(keyCode: keyCode, modifiers: modifiers)
    }

    static func modifiers(from flags: NSEvent.ModifierFlags) -> UInt32 {
        var mods: UInt32 = 0
        if flags.contains(.control) { mods |= UInt32(controlKey) }
        if flags.contains(.option) { mods |= UInt32(optionKey) }
        if flags.contains(.shift) { mods |= UInt32(shiftKey) }
        if flags.contains(.command) { mods |= UInt32(cmdKey) }
        return mods
    }
}

// MARK: - AppKit capture view

/// Captures the next key chord typed while it holds first responder — the
/// AppKit half of `HotKeyRecorderControl`. A plain SwiftUI `.onKeyPress`
/// can't claim key equivalents or ⎋-to-cancel the way a raw NSView can.
final class HotKeyCaptureView: NSView {
    var onCapture: ((UInt32, UInt32) -> Void)?
    var onCancel: (() -> Void)?

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        handle(event)
    }

    /// ⌘-combos never reach `keyDown`: the window offers every key equivalent
    /// to the view hierarchy and then the menu bar FIRST (the same fact behind
    /// `ChatDeleteShortcut`), so recording ⌘W would close the Settings window
    /// instead of binding it. While this view holds first responder the chord
    /// IS the recording — claim it.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        guard window?.firstResponder === self else { return super.performKeyEquivalent(with: event) }
        handle(event)
        return true
    }

    /// Clicking anywhere else disarms the recorder — without this the button
    /// keeps saying "Press keys…" while the keystrokes go elsewhere.
    override func resignFirstResponder() -> Bool {
        onCancel?()
        return super.resignFirstResponder()
    }

    private func handle(_ event: NSEvent) {
        if event.keyCode == UInt16(kVK_Escape) {
            onCancel?()
            return
        }
        switch HotKeyCapture.verdict(keyCode: UInt32(event.keyCode),
                                     modifiers: HotKeyCapture.modifiers(from: event.modifierFlags)) {
        case .captured(let keyCode, let mods):
            onCapture?(keyCode, mods)
        case .needsModifier, .unmapped:
            NSSound.beep()
        }
    }
}

private struct HotKeyCaptureRepresentable: NSViewRepresentable {
    var isRecording: Bool
    var onCapture: (UInt32, UInt32) -> Void
    var onCancel: () -> Void

    func makeNSView(context: Context) -> HotKeyCaptureView {
        let view = HotKeyCaptureView()
        view.onCapture = onCapture
        view.onCancel = onCancel
        return view
    }

    func updateNSView(_ view: HotKeyCaptureView, context: Context) {
        view.onCapture = onCapture
        view.onCancel = onCancel
        // First responder follows `isRecording` in BOTH directions: leaving it
        // held after a capture would keep swallowing (and beeping at) every
        // later keystroke in the window. The resign fires `onCancel`, which is
        // idempotent by then.
        DispatchQueue.main.async {
            if isRecording {
                if view.window?.firstResponder !== view { view.window?.makeFirstResponder(view) }
            } else {
                if view.window?.firstResponder === view { view.window?.makeFirstResponder(nil) }
            }
        }
    }
}

// MARK: - Settings control

/// The control half of a settings row: a "Record Shortcut" button + Reset.
/// Click to arm, press a combo (must include a modifier) to bind it, or ⎋ to
/// back out unchanged. Pair with `SettingsRow` for the title/explainer.
struct HotKeyRecorderControl: View {
    @EnvironmentObject private var app: AppState
    var dictation: Binding<DictationOptions>? = nil
    /// Applies the stored combo to the live registration; false means the
    /// system refused it (another app already owns the combo).
    let onChange: () -> Bool

    @State private var recording = false
    @State private var launcherDisplay = QuickLauncherHotKey.display
    @State private var refusal: ShortcutChord.Conflict?
    @State private var system = ShortcutChord.systemShortcuts

    private var current: ShortcutChord { dictation?.wrappedValue.chord ?? .launcher }
    private var enabled: Bool { dictation?.wrappedValue.enabled ?? app.quickLauncherEnabled }
    private var other: ShortcutChord? {
        dictation == nil ? app.activeDictationShortcut : app.activeLauncherShortcut
    }

    private func message(_ conflict: ShortcutChord.Conflict) -> String {
        switch conflict {
        case .otherBinding: return L10n.text(dictation == nil ? "Already assigned to dictation." : "Already assigned to Quick Launcher.")
        case .system: return L10n.text("macOS uses this shortcut. Check System Settings → Keyboard → Keyboard Shortcuts.")
        case .unavailable: return L10n.text("Shortcut unavailable. The previous shortcut was kept.")
        }
    }

    private var display: String {
        guard let options = dictation?.wrappedValue else { return launcherDisplay }
        return HotKeyDisplay.string(keyCode: options.keyCode, carbonModifiers: options.modifiers)
    }
    private var isDefault: Bool {
        guard let options = dictation?.wrappedValue else { return QuickLauncherHotKeyStore.isDefault }
        let defaults = DictationOptions()
        return options.keyCode == defaults.keyCode && options.modifiers == defaults.modifiers
    }

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            HStack {
                ZStack {
                    HotKeyCaptureRepresentable(
                        isRecording: recording,
                        onCapture: { keyCode, mods in apply(keyCode: keyCode, carbonModifiers: mods) },
                        onCancel: { recording = false }
                    )
                    .frame(width: 1, height: 1)

                    Button {
                        refusal = nil
                        recording = true
                    } label: { Text(L10n.text(recording ? "Press keys… (⎋ to cancel)" : display))
                        .font(.app(.body)) }
                    .frame(minWidth: 140)
                }
                Button {
                    let defaults = DictationOptions()
                    apply(keyCode: dictation == nil ? QuickLauncherHotKey.defaultKeyCode : defaults.keyCode,
                          carbonModifiers: dictation == nil ? QuickLauncherHotKey.defaultCarbonModifiers : defaults.modifiers,
                          reset: true)
                } label: { Text("Reset")
                    .font(.app(.body)) }
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
                .disabled(isDefault)
            }
            if let issue = refusal ?? (enabled ? current.conflict(other: other, system: system) : nil) {
                Text(verbatim: message(issue)).font(.app(.caption)).foregroundStyle(.orange)
            } else if enabled && dictation != nil && !app.systemDictation.registered {
                Text(L10n.text("Shortcut unavailable")).font(.app(.caption)).foregroundStyle(.orange)
            }
        }
        .onChange(of: enabled) { refusal = nil }
        .onChange(of: other) { refusal = nil }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            system = ShortcutChord.systemShortcuts
        }
    }

    private func apply(keyCode: UInt32, carbonModifiers: UInt32, reset: Bool = false) {
        recording = false
        system = ShortcutChord.systemShortcuts
        let candidate = ShortcutChord(code: keyCode, modifiers: carbonModifiers)
        // The recovery dialog must also reject the other active shortcut.
        guard candidate != other else {
            refusal = .otherBinding
            return
        }
        let owner: ShortcutOwner = dictation == nil ? .launcher : .dictation
        let approved = owner.approval(for: candidate, other: other, system: system, interactive: enabled)
        refusal = candidate.checkChange(from: current, other: other, enabled: enabled, system: system, approved: approved,
                                        available: candidate.availableForRegistration)
        guard refusal == nil else { return }
        if let dictation {
            let previous = dictation.wrappedValue
            var next = previous
            next.keyCode = keyCode
            next.modifiers = carbonModifiers
            dictation.wrappedValue = next
            if !onChange() {
                refusal = .unavailable
                dictation.wrappedValue = previous
            } else {
                owner.saveApproval(approved)
            }
            return
        }
        let hadOverride = !QuickLauncherHotKeyStore.isDefault
        let previous = current
        if reset {
            QuickLauncherHotKeyStore.reset()
        } else {
            QuickLauncherHotKeyStore.set(keyCode: keyCode, carbonModifiers: carbonModifiers)
        }
        if !onChange() {
            refusal = .unavailable
            if hadOverride {
                QuickLauncherHotKeyStore.set(keyCode: previous.code, carbonModifiers: previous.modifiers)
            } else {
                QuickLauncherHotKeyStore.reset()
            }
            _ = onChange()
        } else {
            owner.saveApproval(approved)
        }
        launcherDisplay = QuickLauncherHotKey.display
    }
}
