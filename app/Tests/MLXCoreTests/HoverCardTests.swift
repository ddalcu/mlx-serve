import AppKit
import SwiftUI
import XCTest
@testable import MLXCore

@MainActor
final class HoverCardTests: XCTestCase {
    private let screen = CGRect(x: 0, y: 0, width: 1000, height: 800)
    private let card = CGSize(width: 250, height: 60)

    private func origin(_ x: CGFloat, _ y: CGFloat, side: CGFloat = 20) -> CGPoint {
        HoverCard.origin(card: card, control: CGRect(x: x, y: y, width: side, height: side), screen: screen)
    }

    // MARK: - Placement (y points up)

    func testTheCardSitsAboveTheControlOnItsLeftEdge() {
        XCTAssertEqual(origin(300, 400), CGPoint(x: 300, y: 428))
    }

    func testTheCardFlipsBelowWhenThereIsNoRoomAbove() {
        XCTAssertEqual(origin(300, 712), CGPoint(x: 300, y: 740), "exactly enough room above")
        XCTAssertEqual(origin(300, 713), CGPoint(x: 300, y: 645))
    }

    func testTheCardStaysOnScreenAtEveryEdge() {
        for x in stride(from: CGFloat(-10), through: 995, by: 15) {
            for y in stride(from: CGFloat(-10), through: 795, by: 15) {
                XCTAssertTrue(screen.contains(CGRect(origin: origin(x, y), size: card)), "control at \(x), \(y)")
            }
        }
    }

    func testRemovingAClipRecordedHereSaysItIsDeleted() throws {
        XCTAssertNotNil(HoverCard.removeAttachment(ChatAudio(name: ChatAudio.recordingName, pcm: Data())).warning)
        XCTAssertNil(HoverCard.removeAttachment(ChatAudio(name: "Recording.wav", pcm: Data())).warning)

        let pcm = [Float](repeating: 0.1, count: 1600).withUnsafeBufferPointer { Data(buffer: $0) }
        let recorded = try AudioReference.normalizedReferenceWav(fromRecordedPCM: pcm)
        let chosen = try AudioReference.normalizedReferenceWav(fromFile: recorded)
        defer { for url in [recorded, chosen] { try? FileManager.default.removeItem(at: url) } }
        XCTAssertNotNil(HoverCard.clearReference(recorded).warning)
        XCTAssertNil(HoverCard.clearReference(chosen).warning, "a chosen file's original stays")
    }

    func testRemovingAVoiceClipWarnsOnlyWhenItWasRecordedHere() {
        XCTAssertNotNil(HoverCard.removeVoiceClip(label: AudioReference.recordedLabel).warning)
        XCTAssertNil(HoverCard.removeVoiceClip(label: "me.wav").warning)
    }

    func testRegenerateWarnsOnlyWhenTheLastTurnUsedTools() {
        var call = ChatMessage(role: .assistant, content: "")
        call.toolCalls = [MLXCore.SerializedToolCall(id: "1", name: "readFile", arguments: "{}")]
        let ask = ChatMessage(role: .user, content: "hi"), reply = ChatMessage(role: .assistant, content: "hello")
        XCTAssertNotNil(HoverCard.regenerateWarning([ask, call, reply]))
        XCTAssertNil(HoverCard.regenerateWarning([ask, call, reply, ask, reply]))
    }

    func testStoppingTheSandboxSaysEverythingInItStops() {
        XCTAssertEqual(HoverCard.stopSandbox.warning?.contains("everything"), true)
    }

    /// A window spread over two displays: the card belongs on the control's one.
    func testTheCardUsesTheScreenUnderTheMiddleOfTheControl() {
        let screens = [(frame: CGRect(x: 0, y: 0, width: 1000, height: 800),
                        visible: CGRect(x: 0, y: 0, width: 1000, height: 775)),
                       (frame: CGRect(x: 1000, y: 0, width: 1000, height: 800),
                        visible: CGRect(x: 1000, y: 40, width: 1000, height: 735))]
        func area(_ x: CGFloat) -> CGRect? {
            HoverCard.visibleArea(under: CGRect(x: x, y: 400, width: 20, height: 20), screens: screens)
        }
        XCTAssertEqual(area(1500), screens[1].visible)
        XCTAssertEqual(area(985), screens[0].visible, "middle still on the first")
        XCTAssertEqual(area(995), screens[1].visible, "middle past the edge")
        XCTAssertNil(area(5000), "off every screen: the caller falls back")
    }

    // MARK: - Red lines

    func testAClickThatDeletesOrStopsSomethingSaysSo() {
        let cards: [HoverCard] = [.deleteChat, .deleteTask, .pauseSession, .closePausedSession, .endSession(asksFirst: false),
                                  .stopProcess("bg1"), .cancelSong,
                                  .removeProvider(ProviderEntry(name: "", url: "http://x")),
                                  .removeProvider(ProviderEntry(name: "", url: "", apiKeyEnv: "KEY"))]
        for card in cards {
            XCTAssertFalse(card.warning?.isEmpty ?? true, card.title)
        }
        XCTAssertNil(HoverCard.endSession(asksFirst: true).warning)
        XCTAssertNil(HoverCard.removeProvider(ProviderEntry()).warning)
        XCTAssertTrue(HoverCard.deleteTask.warning?.contains("files") == true)
    }

    // MARK: - Accessibility

    /// `.help` used to give VoiceOver its words; the card has to keep doing it.
    func testTheControlKeepsALabelAHintAndItsState() throws {
        let app = NSApplication.shared
        let flag = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        app.accessibilitySetValue(true, forAttribute: flag)
        defer { app.accessibilitySetValue(false, forAttribute: flag) }

        let button = Button {} label: { Image(systemName: "trash") }
            .buttonStyle(.plain)
            .hoverCard(HoverCard(title: "Delete task", body: "Removes it.", state: .init(isOn: true, color: .blue),
                                 warning: "This can't be undone."))
        let window = makeWindow(NSHostingView(rootView: button))
        let host = try XCTUnwrap(window.contentView)
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        let control = try XCTUnwrap(host.accessibilityChildren()?.first as? NSObject)
        XCTAssertEqual(control.value(forKey: "accessibilityLabel") as? String, "Delete task")
        XCTAssertEqual(control.value(forKey: "accessibilityHelp") as? String, "Removes it. This can't be undone.")
        XCTAssertEqual(control.value(forKey: "accessibilityValue") as? String, "ON")
    }

    // MARK: - Hover

    /// A greyed-out icon is where the explanation matters most.
    func testADisabledControlStillGetsItsCardButTakesNoClick() throws {
        var clicks = 0
        let button = Button { clicks += 1 } label: { Color.red.frame(width: 100, height: 100) }
            .buttonStyle(.plain)
            .hoverCard("Send")
        for disabled in [false, true] {
            clicks = 0
            var heard = false
            let window = makeWindow(NSHostingView(rootView: button.disabled(disabled).onHover { heard = heard || $0 }))
            // SwiftUI only tracks the pointer in a window that is on.
            window.setFrameOrigin(CGPoint(x: -4000, y: -4000))
            window.orderFrontRegardless()
            defer { window.orderOut(nil) }
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            let host = try XCTUnwrap(window.contentView)
            XCTAssertNil(anchor(in: host))

            let shows = try showsCard(over: host)
            // A busy Mac can keep simulated events from every view in the window.
            try XCTSkipUnless(heard, "no pointer events reached the window")
            XCTAssertTrue(shows, "disabled: \(disabled)")

            window.sendEvent(try mouse(.leftMouseDown, in: window))
            window.sendEvent(try mouse(.leftMouseUp, in: window))
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            XCTAssertEqual(clicks, disabled ? 0 : 1)
        }
    }

    private func mouse(_ type: NSEvent.EventType, x: CGFloat = 50, in window: NSWindow) throws -> NSEvent {
        try XCTUnwrap(NSEvent.mouseEvent(with: type, location: CGPoint(x: x, y: 50), modifierFlags: [],
                                         timestamp: ProcessInfo.processInfo.systemUptime,
                                         windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                         clickCount: 1, pressure: 0))
    }

    /// The two events the pointer sends on its way in.
    private func pointAt(_ host: NSView, x: CGFloat) throws {
        let window = try XCTUnwrap(host.window)
        let area = try XCTUnwrap(host.trackingAreas.first)
        host.mouseEntered(with: try XCTUnwrap(NSEvent.enterExitEvent(
            with: .mouseEntered, location: CGPoint(x: x, y: 50), modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
            eventNumber: 0, trackingNumber: Int(bitPattern: Unmanaged.passUnretained(area).toOpaque()),
            userData: nil)))
        host.mouseMoved(with: try mouse(.mouseMoved, x: x, in: window))
    }

    /// Keeps the pointer moving until the card's anchor is there: a window that is
    /// still settling can miss an event and then ignores a repeat of it.
    private func showsCard(over host: NSView) throws -> Bool {
        let deadline = Date().addingTimeInterval(8)
        var x: CGFloat = 20
        while anchor(in: host) == nil, Date() < deadline {
            x = x < 80 ? x + 1 : 20
            try pointAt(host, x: x)
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        }
        return anchor(in: host) != nil
    }

    private func anchor(in view: NSView) -> HoverCardAnchorView? {
        view as? HoverCardAnchorView ?? view.subviews.lazy.compactMap { self.anchor(in: $0) }.first
    }

    // MARK: - Dismissal

    private func makeWindow(_ content: NSView) -> NSWindow {
        let window = NSWindow(contentRect: CGRect(x: 0, y: 0, width: 100, height: 100), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = content
        window.layoutIfNeeded()
        return window
    }

    /// Neither a menu nor a lost focus sends a hover exit.
    func testAMenuOrALostFocusCancelsTheCard() {
        for name in [NSMenu.didBeginTrackingNotification, NSWindow.didResignKeyNotification,
                     NSApplication.didResignActiveNotification] {
            let anchor = HoverCardAnchorView(card: HoverCard(title: "Close"))
            let window = makeWindow(anchor)
            NotificationCenter.default.post(name: name, object: name == NSWindow.didResignKeyNotification ? window : nil)
            RunLoop.main.run(until: Date().addingTimeInterval(HoverCard.hoverDelay + 0.1))
            XCTAssertFalse(anchor.state.shown, name.rawValue)
            anchor.end()
        }
    }

    func testAControlThatDisappearsTakesItsCardWithIt() {
        let anchor = HoverCardAnchorView(card: HoverCard(title: "Close"))
        let window = makeWindow(anchor)
        window.contentView = nil
        RunLoop.main.run(until: Date().addingTimeInterval(HoverCard.hoverDelay + 0.1))
        XCTAssertFalse(anchor.state.shown)
    }

    /// The card lies over the controls it explains.
    func testTheCardNeverTakesAClickOrTheKeyboard() {
        XCTAssertTrue(HoverCardPanel.shared.ignoresMouseEvents)
        XCTAssertFalse(HoverCardPanel.shared.canBecomeKey)
    }

    func testTheCardIsAWindowThatFollowsItsControlsWindow() {
        let window = makeWindow(NSView())
        let panel = HoverCardPanel.shared
        panel.show(HoverCard(title: "Close"), over: CGRect(x: 300, y: 300, width: 20, height: 20), of: window)
        XCTAssertTrue(panel.parent === window)
        XCTAssertLessThan(panel.frame.width, 100, "a lone title hugs its text")
        panel.show(HoverCard(title: "Close", body: "Why."), over: CGRect(x: 300, y: 300, width: 20, height: 20), of: window)
        XCTAssertEqual(panel.frame.width, HoverCardView.width)
        panel.hide()
        XCTAssertNil(panel.parent)
        XCTAssertFalse(panel.isVisible)
    }

    func testAPendingRevealIsCancelledByADismiss() {
        var state = HoverCardState()
        let token = state.hoverBegan()
        state.dismiss()
        // The delayed reveal fires AFTER the menu opened — it must not put the
        // card back up on top of it.
        XCTAssertFalse(state.reveal(token: token))
        XCTAssertFalse(state.shown)
    }

    func testARevealThatIsStillCurrentShowsTheCard() {
        var state = HoverCardState()
        let token = state.hoverBegan()
        XCTAssertTrue(state.reveal(token: token))
        XCTAssertTrue(state.shown)
    }

    func testDismissHidesACardThatIsAlreadyUp() {
        var state = HoverCardState()
        _ = state.reveal(token: state.hoverBegan())
        XCTAssertTrue(state.shown)
        state.dismiss()
        XCTAssertFalse(state.shown)
    }

    /// Re-entering after a dismiss must work — a stale token can't be allowed to
    /// permanently wedge the control's card off.
    func testHoveringAgainAfterADismissStillShowsTheCard() {
        var state = HoverCardState()
        _ = state.hoverBegan()
        state.dismiss()
        XCTAssertTrue(state.reveal(token: state.hoverBegan()))
    }
}
