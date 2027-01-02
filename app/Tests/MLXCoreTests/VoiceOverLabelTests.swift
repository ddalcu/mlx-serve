import AppKit
import AVFoundation
import SwiftUI
import XCTest
@testable import MLXCore

/// Reads the accessibility tree VoiceOver reads, from hosted views.
@MainActor
final class VoiceOverLabelTests: XCTestCase {
    private let flag = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")

    override func setUp() async throws { NSApplication.shared.accessibilitySetValue(true, forAttribute: flag) }
    override func tearDown() async throws { NSApplication.shared.accessibilitySetValue(false, forAttribute: flag) }

    private func elements(_ view: some View) throws -> [NSObject] {
        let window = NSWindow(contentRect: CGRect(x: 0, y: 0, width: 600, height: 300), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: view)
        window.layoutIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        func all(_ object: NSObject) -> [NSObject] {
            [object] + ((read(object, "accessibilityChildren") as? [NSObject]) ?? []).flatMap(all)
        }
        return all(try XCTUnwrap(window.contentView))
    }

    private func read(_ object: NSObject, _ key: String) -> Any? {
        object.responds(to: NSSelectorFromString(key)) ? object.value(forKey: key) : nil
    }

    private func role(_ object: NSObject) -> String { (read(object, "accessibilityRole") as? String) ?? "" }
    private func label(_ object: NSObject) -> String { (read(object, "accessibilityLabel") as? String) ?? "" }
    private func title(of object: NSObject) -> String? {
        (read(object, "accessibilityTitleUIElement") as? NSObject).flatMap { read($0, "accessibilityValue") as? String }
    }

    func testASettingsControlTakesItsRowsTitleAndItsNeighbourKeepsItsOwnName() throws {
        let row = SettingsRow(title: "Log to file", explainer: "Why.") {
            HStack {
                Toggle("", isOn: .constant(false)).labelsHidden().toggleStyle(.switch)
                Button("Reveal") {}
            }
        }
        let tree = try elements(row)
        let toggle = try XCTUnwrap(tree.first { role($0) == "AXCheckBox" })
        XCTAssertEqual(title(of: toggle), "Log to file")
        XCTAssertTrue(tree.contains { role($0) == "AXButton" && label($0) == "Reveal" })
    }

    func testAMessageSaysWhoSaidIt() throws {
        let tree = try elements(MessageBubble(message: ChatMessage(role: .user, content: "Hello there")))
        XCTAssertTrue(tree.contains { label($0) == "You" }, "\(tree.map(label))")
    }

    func testSavedTaskTranscriptNamesTheToolAndSystem() throws {
        var result = ChatMessage(role: .system, content: "Done")
        result.toolCallId = "call-1"
        result.toolName = "readFile"
        let saved = try JSONDecoder().decode(ChatMessage.self, from: JSONEncoder().encode(result))
        let labels = try elements(MessageBubble(message: saved)).map(label)
        XCTAssertTrue(labels.contains(L10n.format("Tool: %@", "readFile")))
        XCTAssertFalse(labels.contains(L10n.text("Assistant")))

        let system = ChatMessage(role: .system, content: "Notice")
        XCTAssertTrue(try elements(MessageBubble(message: system)).map(label).contains(L10n.text("System")))
    }

    func testPaletteAnnouncementKeepsPublisherAndQuant() {
        func spoken(_ publisher: String, _ detail: String) -> String {
            ModelPaletteRow(tag: "local", title: "Qwen 3", author: publisher,
                            detail: detail, section: "", searchText: "").spokenLabel
        }
        XCTAssertEqual(spoken("mlx-community", "Q4_K_M"), "mlx-community, Qwen 3, Q4_K_M")
        XCTAssertNotEqual(spoken("mlx-community", "Q4_K_M"), spoken("other", "Q4_K_M"))
        XCTAssertEqual(spoken("", ""), "Qwen 3")
    }

    func testAGeneratedPictureIsNamedByItsPrompt() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).png")
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 4, pixelsHigh: 4, bitsPerSample: 8,
                                                    samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let tree = try elements(ChatMediaAttachmentView(ref: ChatMediaRef(kind: .image, path: url.path, prompt: "A red fox")))
        XCTAssertTrue(tree.contains { role($0) == "AXButton" && label($0) == "A red fox" }, "\(tree.map { (role($0), label($0)) })")
    }

    func testTheMessageFieldHasAName() throws {
        let field = GrowingTextEditor(text: .constant(""), isFocused: .constant(false), measuredHeight: .constant(30),
                                      isIdle: true, onSend: {})
        let tree = try elements(field.frame(width: 300, height: 40))
        XCTAssertTrue(tree.contains { role($0) == "AXTextArea" && label($0) == "Message" }, "\(tree.map { (role($0), label($0)) })")
    }

    func testTheDrawnSeekBarIsASliderWithAPosition() throws {
        let tree = try elements(Color.red.frame(width: 200, height: 20)
            .seekAccessibility(AudioClipPlayer.shared, path: "/tmp/none.wav", total: 90))
        let slider = try XCTUnwrap(tree.first { role($0) == "AXSlider" }, "\(tree.map(role))")
        XCTAssertEqual(read(slider, "accessibilityValueDescription") as? String
                       ?? read(slider, "accessibilityValue") as? String, "0:00 of 1:30")
    }

    func testSeekSliderEndsAtTheDurationOfASubsecondClip() throws {
        let tree = try elements(Color.red.frame(width: 200, height: 20)
            .seekAccessibility(AudioClipPlayer(), path: "/tmp/short.wav", total: 0.5))
        let slider = try XCTUnwrap(tree.first { role($0) == "AXSlider" })
        XCTAssertEqual(read(slider, "accessibilityMaxValue") as? Double, 0.5)
    }

    func testMovingTheSeekBarUpdatesItsPositionAtOnce() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 8000, channels: 1))
        let silence = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8000 * 30))
        silence.frameLength = silence.frameCapacity
        do { try AVAudioFile(forWriting: url, settings: format.settings).write(from: silence) }

        let player = AudioClipPlayer()
        player.play(url.path)
        player.togglePause()
        defer { player.stop() }
        let tree = try elements(Color.red.frame(width: 200, height: 20)
            .seekAccessibility(player, path: url.path, total: 30))
        let slider = try XCTUnwrap(tree.first { role($0) == "AXSlider" }, "\(tree.map(role))")
        for expected in ["0:05 of 0:30", "0:10 of 0:30"] {
            let increment = NSSelectorFromString("accessibilityPerformIncrement")
            XCTAssertTrue(slider.responds(to: increment))
            slider.perform(increment)
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            XCTAssertEqual(read(slider, "accessibilityValueDescription") as? String, expected)
        }
    }

    func testASeekBarWithNothingLoadedIsOff() throws {
        for (path, total) in [("", 0.0), ("/tmp/short.wav", 2), ("/tmp/not-loaded.wav", 90)] {
            let tree = try elements(Color.red.frame(width: 200, height: 20)
                .seekAccessibility(AudioClipPlayer(), path: path, total: total))
            let slider = try XCTUnwrap(tree.first { role($0) == "AXSlider" }, "\(tree.map(role))")
            XCTAssertEqual(read(slider, "isAccessibilityEnabled") as? Bool ?? read(slider, "accessibilityEnabled") as? Bool, false, path)
        }
    }

    private func parameterRow(_ field: GenerationField, _ value: GenerationDefaults.Value) throws -> [NSObject] {
        try elements(GenerationParameterRow(field: field, mode: .enabled, value: value, hasInheritedValue: false,
                                            inheritance: "Inherit", allowsForce: true,
                                            setMode: { _ in }, setValue: { _ in }).frame(width: 560))
    }

    func testAParameterPickerTakesItsRowsTitle() throws {
        for field in [GenerationField.thinking, .effort] {
            let tree = try parameterRow(field, field.defaultValue)
            let picker = try XCTUnwrap(tree.first { role($0) == "AXPopUpButton" }, "\(tree.map(role))")
            XCTAssertEqual(label(picker), field.title)
        }
    }

    func testASliderReadsTheNumberItStandsFor() throws {
        let tree = try parameterRow(.maxTokens, .number(4096))
        let slider = try XCTUnwrap(tree.first { role($0) == "AXSlider" }, "\(tree.map(role))")
        XCTAssertEqual(read(slider, "accessibilityValueDescription") as? String
                       ?? (read(slider, "accessibilityValue") as? NSObject)?.description, "4096")
    }

    func testALockedPlaylistRowIsNotAButton() throws {
        for locked in [false, true] {
            let tree = try elements(MlxAmpPlaylist(width: 550, height: 250, paths: ["/nowhere/Song.wav"], current: nil,
                                                   locked: locked, onPlay: { _ in }, onStop: {}))
            let row = try XCTUnwrap(tree.first { label($0).contains("Song") || (read($0, "accessibilityValue") as? String)?.contains("Song") == true },
                                    "\(tree.map { (role($0), label($0)) })")
            XCTAssertEqual(role(row) == "AXButton", !locked, role(row))
        }
    }
}
