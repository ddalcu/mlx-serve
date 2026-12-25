import XCTest
import Carbon.HIToolbox
@testable import MLXCore

/// The recorder's capture rules and the display map they lean on. The AppKit
/// event plumbing (performKeyEquivalent, first-responder handoff) is not
/// testable here — these pin the decisions it feeds.
final class HotKeyRecorderTests: XCTestCase {
    func testShortcutSettingsFollowActualActivation() {
        XCTAssertEqual(ShortcutSettingsMode(enabled: false, rejected: false), .hidden)
        XCTAssertEqual(ShortcutSettingsMode(enabled: false, rejected: true), .recovery)
        XCTAssertEqual(ShortcutSettingsMode(enabled: true, rejected: true), .editor)
        XCTAssertEqual(ShortcutSettingsMode(enabled: true, rejected: false), .editor)
    }

    func testAComboNeedsAModifierAndADisplayableKey() {
        XCTAssertEqual(HotKeyCapture.verdict(keyCode: UInt32(kVK_ANSI_K), modifiers: 0),
                       .needsModifier)
        // F13 has no name in the display map, so binding it would render as
        // "Key 105" everywhere the combo is shown.
        XCTAssertEqual(HotKeyCapture.verdict(keyCode: UInt32(kVK_F13), modifiers: UInt32(cmdKey)),
                       .unmapped)
        XCTAssertEqual(HotKeyCapture.verdict(keyCode: UInt32(kVK_ANSI_K),
                                             modifiers: UInt32(cmdKey | shiftKey)),
                       .captured(keyCode: UInt32(kVK_ANSI_K), modifiers: UInt32(cmdKey | shiftKey)))
    }

    /// Punctuation is recordable, so it has to display as itself — the
    /// "Key 47" fallback is for combos stored by older builds only.
    func testPunctuationKeysDisplayAsThemselves() {
        XCTAssertEqual(HotKeyDisplay.string(keyCode: UInt32(kVK_ANSI_Period),
                                            carbonModifiers: UInt32(cmdKey)), "⌘.")
        XCTAssertEqual(HotKeyDisplay.keySymbol(UInt32(kVK_ANSI_Semicolon)), ";")
        XCTAssertTrue(HotKeyDisplay.hasName(UInt32(kVK_ANSI_Grave)))
    }
}

extension HotKeyRecorderTests {
    func testConflictsUseBothSavedBindingsAndEnabledSystemShortcuts() {
        let space = ShortcutChord(code: 49, modifiers: 256)
        let other = ShortcutChord(code: 49, modifiers: 4096)
        var row: [String: Any] = [kHISymbolicHotKeyCode: 49, kHISymbolicHotKeyModifiers: 256, kHISymbolicHotKeyEnabled: false]
        XCTAssertEqual(space.conflict(other: space, system: []), .otherBinding)
        XCTAssertNil(space.conflict(other: other, system: [row]))
        row[kHISymbolicHotKeyEnabled] = true
        XCTAssertEqual(space.conflict(other: other, system: [row]), .system)
        XCTAssertNil(ShortcutChord(code: 0, modifiers: 768).conflict(other: other, system: [row]))
    }
}

extension HotKeyRecorderTests {
    func testRegistrationConflictIsReportedBeforeChangingSavedShortcut() {
        let saved = ShortcutChord(code: 0, modifiers: 768)
        let candidate = ShortcutChord(code: 2, modifiers: 6144)
        let launcher = ShortcutChord(code: 49, modifiers: 4096)
        XCTAssertEqual(candidate.checkChange(from: saved, other: launcher, system: [], available: { false }), .unavailable)
        XCTAssertNil(candidate.checkChange(from: saved, other: launcher, system: [], available: { true }))
        XCTAssertNil(saved.checkChange(from: saved, other: launcher, system: [], available: { XCTFail(); return false }))
        XCTAssertEqual(launcher.checkChange(from: saved, other: launcher, system: [], available: { XCTFail(); return true }), .otherBinding)
    }
}

extension HotKeyRecorderTests {
    // Duplicate registrations always fail within one process. Use a second process to reproduce a missed exclusive binding.
    @MainActor func testExclusiveShortcutInAnotherProcessIsRejectedUntilRelease() async throws {
        let chord = ShortcutChord(code: UInt32(kVK_F18), modifiers: UInt32(controlKey | optionKey | shiftKey | cmdKey))
        let child = Process()
        let ready = Pipe(), finish = Pipe()
        child.executableURL = URL(fileURLWithPath: "/usr/bin/swift")
        child.arguments = ["-e", """
            import AppKit
            import Carbon.HIToolbox
            _ = NSApplication.shared
            var ref: EventHotKeyRef?
            let id = EventHotKeyID(signature: 0x54455354, id: 1)
            let status = RegisterEventHotKey(\(chord.code), \(chord.modifiers), id,
                GetEventDispatcherTarget(), UInt32(kEventHotKeyExclusive), &ref)
            guard status == noErr, let ref else { exit(77) }
            FileHandle.standardOutput.write(Data([1]))
            _ = readLine()
            UnregisterEventHotKey(ref)
            """]
        child.standardOutput = ready
        child.standardInput = finish
        try child.run()
        let acquired = ready.fileHandleForReading.readData(ofLength: 1) == Data([1])
        if acquired {
            XCTAssertFalse(chord.availableForRegistration())
        }
        finish.fileHandleForWriting.closeFile()
        child.waitUntilExit()
        if child.terminationStatus == 77 { throw XCTSkip("Global shortcut unavailable in this session") }
        XCTAssertEqual(child.terminationStatus, 0)
        XCTAssertTrue(acquired)
        XCTAssertTrue(chord.availableForRegistration())
        XCTAssertTrue(chord.availableForRegistration())
    }
}

extension HotKeyRecorderTests {
    func testDisabledShortcutIsDormantUntilActivation() {
        let key = ShortcutChord(code: 40, modifiers: 6656)
        let system: [[String: Any]] = [[kHISymbolicHotKeyEnabled: true, kHISymbolicHotKeyCode: 40, kHISymbolicHotKeyModifiers: 6656]]
        XCTAssertNil(key.checkChange(from: nil, other: key, enabled: false, system: system, available: { XCTFail(); return false }))
        XCTAssertNil(key.checkChange(from: nil, other: nil, system: [], available: { true }))
        XCTAssertEqual(key.checkChange(from: nil, other: key, system: [], available: { XCTFail(); return true }), .otherBinding)
        XCTAssertEqual(key.checkChange(from: nil, other: nil, system: system, available: { XCTFail(); return true }), .system)
        XCTAssertEqual(key.checkChange(from: nil, other: nil, system: [], available: { false }), .unavailable)
    }
}

extension HotKeyRecorderTests {
    func testActivationRechecksSavedKeyBeforeInstallingIt() {
        let key = ShortcutChord(code: 40, modifiers: 6656)
        var registrations = 0
        func install() -> Bool { registrations += 1; return true }
        XCTAssertEqual(key.activate(other: key, system: [], available: { true }, register: install), .otherBinding)
        XCTAssertEqual(key.activate(other: nil, system: [], available: { false }, register: install), .unavailable)
        XCTAssertEqual(registrations, 0)
        XCTAssertEqual(key.activate(other: nil, system: [], available: { true }, register: { false }), .unavailable)
        XCTAssertNil(key.activate(other: nil, system: [], available: { true }, register: install))
        XCTAssertEqual(registrations, 1)
    }
}

extension HotKeyRecorderTests {
    func testSystemExceptionOnlyAppliesToTheConfirmedShortcut() {
        let key = ShortcutChord(code: 49, modifiers: 4096)
        let other = ShortcutChord(code: 49, modifiers: 256)
        let system: [[String: Any]] = [key, other].map {
            [kHISymbolicHotKeyCode: $0.code, kHISymbolicHotKeyModifiers: $0.modifiers, kHISymbolicHotKeyEnabled: true]
        }
        XCTAssertEqual(key.checkChange(from: nil, other: nil, system: system, approved: other, available: { true }), .system)
        XCTAssertNil(key.checkChange(from: other, other: nil, system: system, approved: key, available: { true }))
        XCTAssertEqual(key.checkChange(from: nil, other: key, system: system, approved: key, available: { true }), .otherBinding)
        XCTAssertEqual(key.activate(other: key, system: system, approved: key, available: { true }, register: { XCTFail(); return true }), .otherBinding)
        XCTAssertNil(key.activate(other: nil, system: system, approved: key, available: { true }, register: { true }))
        XCTAssertEqual(key.activate(other: nil, system: system, approved: key, available: { true }, register: { false }), .unavailable)
        XCTAssertEqual(key.activate(other: nil, system: [], approved: key, available: { false }, register: { true }), .unavailable)
    }
}

extension HotKeyRecorderTests {
    func testSystemApprovalIsScopedToOneFeatureAndCanBeCleared() throws {
        let name = UUID().uuidString
        let store = try XCTUnwrap(UserDefaults(suiteName: name))
        defer { store.removePersistentDomain(forName: name) }
        let key = ShortcutChord(code: 49, modifiers: 4096)
        ShortcutOwner.launcher.saveApproval(key, in: store)
        XCTAssertEqual(ShortcutOwner.launcher.approval(in: store), key)
        XCTAssertNil(ShortcutOwner.dictation.approval(in: store))
        ShortcutOwner.launcher.saveApproval(nil, in: store)
        XCTAssertNil(ShortcutOwner.launcher.approval(in: store))
    }
}
