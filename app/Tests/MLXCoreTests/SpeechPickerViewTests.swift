import SwiftUI
import XCTest
@testable import MLXCore

/// The controls Settings and the Voice pane actually draw for a speech model.
@MainActor
final class SpeechPickerViewTests: XCTestCase {

    private func row(_ id: String, arch: String, _ fields: [String: Any]) -> ModelInfo {
        var json: [String: Any] = ["id": id, "modality": "speech", "capabilities": ["audio"], "meta": ["architecture": arch]]
        json.merge(fields) { $1 }
        return APIClient.parseModelInfo(json)
    }

    /// What each menu shows as picked, and what each text box holds.
    private func controls(_ view: some View) async throws -> (menus: [String], typed: [String]) {
        // SwiftUI builds its accessibility tree only once something asks for it.
        let enhanced = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        NSApplication.shared.accessibilitySetValue(true, forAttribute: enhanced)
        defer { NSApplication.shared.accessibilitySetValue(false, forAttribute: enhanced) }
        let host = NSHostingView(rootView: view.frame(width: 500, height: 400))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 500, height: 400),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        defer { window.close() }
        // The speaker list arrives from a `.task`.
        for _ in 0..<20 {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(10))
        }
        var menus: [String] = [], typed: [String] = []
        func walk(_ element: Any) {
            guard let object = element as? NSObject else { return }
            func get(_ key: String) -> Any? {
                object.responds(to: NSSelectorFromString(key)) ? object.value(forKey: key) : nil
            }
            if get("accessibilityRole") as? String == NSAccessibility.Role.popUpButton.rawValue {
                menus.append(get("accessibilityValue") as? String ?? "")
            }
            (get("accessibilityChildren") as? [Any])?.forEach(walk)
        }
        func fields(_ view: NSView) {
            if let field = view as? NSTextField, field.isEditable { typed.append(field.stringValue) }
            view.subviews.forEach(fields)
        }
        walk(host)
        fields(host)
        return (menus, typed)
    }

    func testAKokoroBlendCanBeTypedAndASavedOneShows() async throws {
        let kokoro = row("org/kokoro", arch: "kokoro", ["voices": ["af_bella", "af_sky"], "voice_cloning": false])
        let settings = try await controls(CustomVoiceFields(
            config: .constant(CustomVoice(model: kokoro.name, voice: "af_bella,af_sky")), models: [kokoro]))
        XCTAssertTrue(settings.typed.contains("af_bella,af_sky"), "\(settings)")
    }

    func testAPackThatNeedsNoVoiceShowsDefault() async throws {
        let ming = row("org/ming", arch: "dense", ["voices": ["US_Emma"], "voice_cloning": false])
        let settings = try await controls(CustomVoiceFields(config: .constant(CustomVoice(model: ming.name)), models: [ming]))
        XCTAssertTrue(settings.menus.contains("Default"), "\(settings)")
        let choices = SpeechChoices(.mingTTS8bit.asCustom(id: ming.name), lanModel: nil, rows: [ming])
        let pane = try await controls(SpeechVoicePickers(choices: choices, voice: .constant(nil), language: .constant(nil)))
        XCTAssertEqual(pane.menus, ["Default"])
    }

    func testOneReportedLanguageStillGetsAMenu() async throws {
        let pack = row("org/tts", arch: "qwen3_tts", ["languages": ["english"], "voice_cloning": true])
        let english = SpeechChoices.languageName("english")
        let settings = try await controls(CustomVoiceFields(
            config: .constant(CustomVoice(model: pack.name, language: "english")), models: [pack]))
        XCTAssertTrue(settings.menus.contains(english), "\(settings)")
        let choices = SpeechChoices(.qwen3TTS06B8bit.asCustom(id: pack.name), lanModel: nil, rows: [pack])
        let pane = try await controls(SpeechVoicePickers(choices: choices, voice: .constant(nil), language: .constant("english")))
        XCTAssertEqual(pane.menus, [english])
    }
}
