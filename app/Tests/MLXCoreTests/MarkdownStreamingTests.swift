import AppKit
import SwiftUI
import XCTest
@testable import MLXCore

/// A streaming reply updates its text view in place, and must end up exactly as a
/// freshly drawn one would.
@MainActor
final class MarkdownStreamingTests: XCTestCase {

    @MainActor
    private struct Screen {
        let host = NSHostingView(rootView: AnyView(EmptyView()))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 800, height: 600),
                              styleMask: [.titled], backing: .buffered, defer: false)

        init() {
            _ = NSApplication.shared
            window.contentView = host
        }

        func show(_ source: String) throws -> NSTextView {
            host.rootView = AnyView(ScrollView { MarkdownText(source, streaming: true).frame(width: 700) })
            host.layoutSubtreeIfNeeded()
            func textView(in view: NSView) -> NSTextView? {
                view as? NSTextView ?? view.subviews.lazy.compactMap(textView).first
            }
            return try XCTUnwrap(textView(in: host))
        }
    }

    /// The text of each text table: its cells must share one `NSTextTable`.
    private func tables(in string: NSAttributedString) -> [String] {
        var order: [ObjectIdentifier] = []
        var text: [ObjectIdentifier: String] = [:]
        string.enumerateAttribute(.paragraphStyle, in: NSRange(location: 0, length: string.length)) { value, range, _ in
            guard let block = (value as? NSParagraphStyle)?.textBlocks.first as? NSTextTableBlock else { return }
            let id = ObjectIdentifier(block.table)
            if text[id] == nil { order.append(id) }
            text[id, default: ""] += (string.string as NSString).substring(with: range)
        }
        return order.compactMap { text[$0] }
    }

    func testASelectionSurvivesTheReplyGrowing() throws {
        let screen = Screen()
        let start = "| a | b |\n|---|---|\n| 1 | 2 |\n\nThe first paragraph.\n\nThe second"
        let view = try screen.show(start)
        let selection = (view.string as NSString).range(of: "first")
        view.setSelectedRange(selection)

        let grown = try screen.show(start + " one goes on.\n\n> a quote")

        XCTAssertEqual(grown, view)
        XCTAssertEqual(view.selectedRange(), selection)
    }

    func testEveryStreamingStepMatchesAFreshDraw() throws {
        let reply = """
        ## Title

        A **bold** and `code` paragraph with a [link](https://example.com).

        - one
        - two
          - nested

        | name | value |
        |---|---|
        | a | 1 |
        | a much longer cell than any before it | 2 |

        > quoted
        > more

        ---

        Between the tables.

        | x | y |
        |---|---|
        | 3 | 4 |

        The end.
        """
        let chars = Array(reply)
        let streaming = Screen()
        for end in stride(from: 3, through: chars.count + 2, by: 3) {
            let part = String(chars[0..<min(end, chars.count)])
            let updated = try streaming.show(part)
            let fresh = Screen()
            let drawn = try fresh.show(part)
            let a = try XCTUnwrap(updated.textStorage), b = try XCTUnwrap(drawn.textStorage)
            XCTAssertEqual(a.string, b.string, "at \(end)")
            XCTAssertTrue(a.isEqual(to: b), "attributes at \(end)")
            XCTAssertEqual(tables(in: a), tables(in: b), "at \(end)")
            XCTAssertEqual(updated.intrinsicContentSize.height, drawn.intrinsicContentSize.height, "at \(end)")
        }
    }
}
