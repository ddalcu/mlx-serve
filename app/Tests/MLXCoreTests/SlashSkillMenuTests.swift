import XCTest
import SwiftUI
@testable import MLXCore

/// The composer's "/" menu, drawn.
@MainActor
final class SlashSkillMenuTests: XCTestCase {

    private let matches = [SkillSummary(name: "music3", description: "Write a caption plus lyrics"),
                           SkillSummary(name: "review", description: "Review the current changes")]

    /// A 300x220 window whose bottom 80pt is the field, with room above it for the menu. Ordered in far
    /// off-screen: a window that never was takes no clicks.
    private func window(onPick: @escaping (SkillSummary) -> Void = { _ in }) -> NSWindow {
        let root = VStack(spacing: 0) {
            Color.clear.frame(height: 140)
            Color.blue.frame(height: 80)
                .slashSkillMenu(matches: matches, selection: 0, onPick: onPick)
        }
        .frame(width: 300, height: 220)
        let window = NSWindow(contentRect: NSRect(x: -20000, y: -20000, width: 300, height: 220), styleMask: [.borderless],
                              backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: root)
        window.orderFrontRegardless()
        addTeardownBlock { window.orderOut(nil) }
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        return window
    }

    /// The menu hangs above the field it completes, never over the text being typed.
    func testTheMenuHangsAboveTheField() throws {
        let host = try XCTUnwrap(window().contentView)
        let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: rep)
        let scale = CGFloat(rep.pixelsWide) / host.bounds.width
        func color(_ x: CGFloat, _ y: CGFloat) -> NSColor? {
            rep.colorAt(x: Int(x * scale), y: Int(y * scale))?.usingColorSpace(.sRGB)
        }
        // Against the field's own colour at its bottom edge, so any appearance passes.
        XCTAssertEqual(color(150, 180), try XCTUnwrap(color(150, 215)), "the field shows through")
        // A glass card paints no fill into a cached bitmap, so its rows are the ink. The
        // field's top edge is at 140 and the menu hangs 8pt above it, spanning the field's width.
        let rows = (0 ..< 140).filter { y in (0 ..< 300).contains { x in (color(CGFloat(x), CGFloat(y))?.alphaComponent ?? 0) > 0.05 } }
        let top = try XCTUnwrap(rows.min(), "the menu draws above the field")
        let bottom = try XCTUnwrap(rows.max(), "the menu draws above the field")
        XCTAssertGreaterThan(top, 50, "the menu stays compact above the field")
        XCTAssertGreaterThan(bottom, 119, "the menu hangs at the gap, not floating away from the field")
        XCTAssertLessThan(bottom, 133, "the menu clears the field it completes")
        let cols = (0 ..< 300).filter { x in (0 ..< 140).contains { y in (color(CGFloat(x), CGFloat(y))?.alphaComponent ?? 0) > 0.05 } }
        XCTAssertLessThan(try XCTUnwrap(cols.min()), 40, "the menu aligns to the field's leading edge")
        XCTAssertGreaterThan(try XCTUnwrap(cols.max()), 200, "the menu spans across the field")
        XCTAssertLessThan(color(150, 136)?.alphaComponent ?? 0, 0.05, "the 8pt gap above the field stays clear")
    }

    /// A row hanging outside the field's bounds still takes the click.
    func testARowAboveTheFieldTakesTheClick() {
        var picked: [String] = []
        let window = window(onPick: { picked.append($0.name) })
        for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
            window.sendEvent(NSEvent.mouseEvent(with: type, location: NSPoint(x: 150, y: 220 - 120), modifierFlags: [],
                                                timestamp: ProcessInfo.processInfo.systemUptime,
                                                windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                                clickCount: 1, pressure: 1)!)
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        }
        XCTAssertEqual(picked, ["review"], "the last row, 12pt above the field")
    }
}
