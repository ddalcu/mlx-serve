import AppKit
import XCTest
@testable import MLXCore

final class LaTeXRenderingTests: XCTestCase {
    private var appDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func values(
        for key: NSAttributedString.Key,
        in attributed: NSAttributedString
    ) -> [Any] {
        var found: [Any] = []
        attributed.enumerateAttribute(
            key,
            in: NSRange(location: 0, length: attributed.length)
        ) { value, _, _ in
            if let value { found.append(value) }
        }
        return found
    }

    func testInlineFormulaRendersAsANativeAttachment() {
        let source = #"Euler: $e^{i\pi}+1=0$."#
        let rendered = MarkdownText.attributedString(for: source)

        XCTAssertEqual(values(for: .attachment, in: rendered).count, 1)
        XCTAssertEqual(
            values(for: .mlxLaTeXSource, in: rendered) as? [String],
            [#"$e^{i\pi}+1=0$"#]
        )
        XCTAssertEqual(LaTeXCopyText.string(from: rendered), source)
    }

    func testStreamingReusesTheImageButKeepsEachSpellingForCopy() throws {
        func render(_ raw: String, _ theme: LaTeXTheme = .light, _ size: CGFloat = 16) throws -> NSImage {
            let result = try XCTUnwrap(InlineLaTeXRenderer.attributedAttachment(
                latex: "x^2", raw: raw, theme: theme, fontSize: size
            ))
            XCTAssertEqual(LaTeXCopyText.string(from: result), raw)
            let attachment = try XCTUnwrap(result.attribute(.attachment, at: 0, effectiveRange: nil) as? NSTextAttachment)
            return try XCTUnwrap(attachment.image)
        }
        let first = try render("$x^2$")
        XCTAssertTrue(try render(#"\(x^2\)"#) === first)
        XCTAssertFalse(try render("$x^2$", .dark) === first)
        XCTAssertGreaterThan(try render("$x^2$", .light, 24).size.height, first.size.height)
    }

    func testInlineFormulaRendersInsideATableCell() {
        // Exercises the MarkdownTableView → renderInline path: a cell string
        // containing an inline LaTeX formula must produce an attachment with
        // the correct source, mirroring the deleted
        // testInlineFormulaRendersInsideAMarkdownTable that used the old
        // attributedString(for:) path which no longer renders tables.
        let cellText = "$\\text{e}^{i\\pi} + 1 = 0$"
        let rendered = MarkdownText.renderInline(cellText, theme: .light)

        XCTAssertEqual(values(for: .attachment, in: rendered).count, 1)
        XCTAssertEqual(
            values(for: .mlxLaTeXSource, in: rendered) as? [String],
            [#"$\text{e}^{i\pi} + 1 = 0$"#]
        )
        XCTAssertEqual(LaTeXCopyText.string(from: rendered), cellText)
    }

    func testParenthesizedDollarFormulaWithTextCommandRendersInAHeading() {
        let source = #"## 1. Euler's Identity ($\text{e}^{i\pi} + 1 = 0$)"#
        let rendered = MarkdownText.attributedString(for: source)

        XCTAssertEqual(values(for: .attachment, in: rendered).count, 1)
        XCTAssertEqual(
            values(for: .mlxLaTeXSource, in: rendered) as? [String],
            [#"$\text{e}^{i\pi} + 1 = 0$"#]
        )
    }

    func testInvalidFormulaFallsBackToItsExactSource() {
        let source = #"Broken $\frac{$ stays readable."#
        let rendered = MarkdownText.attributedString(for: source)

        XCTAssertTrue(values(for: .attachment, in: rendered).isEmpty)
        XCTAssertTrue(values(for: .mlxLaTeXSource, in: rendered).isEmpty)
        XCTAssertEqual(rendered.string, source)
    }

    func testDisplayLayout() throws {
        func image(_ source: String) throws -> NSImage {
            try XCTUnwrap(LaTeXRenderer.render(source, theme: .light, fontSize: 20, display: true)?.image, source)
        }
        let x = try image("x").size
        for source in [
            #"\int_0^1 x^2\,dx"#, #"\sum_{i=1}^n i"#, #"x_i^{j+1}"#,
            #"\frac{-b\pm\sqrt{b^2-4ac}}{2a}"#, #"\begin{pmatrix}1&2\\3&4\end{pmatrix}"#,
            #"\begin{align*}a &= b+c \\ d &= e\end{align*}"#,
            #"\boxed{\left(\frac{1}{x}\right)^2}"#,
        ] {
            let size = try image(source).size
            XCTAssertGreaterThan(size.height, x.height, source)
            XCTAssertGreaterThan(size.width, x.width, source)
        }
        XCTAssertGreaterThan(try image(#"\frac{1}{\frac{2}{3}}"#).size.height,
                             try image(#"\frac{1}{2}"#).size.height)
    }

    func testUnsupportedIncompleteAndExcessiveInputDeclinesTheWholeFormula() {
        for source in [
            "", "x^", "x^2^3", "x}", #"\frac{"#, #"\frac{1}"#, #"\sqrt{}"#,
            #"\unknown{x}"#, #"\left(x"#, #"\begin{matrix}a\end{cases}"#,
            #"\mathrm{x^2}"#, #"\!\!\!\!x+1"#,
            String(repeating: "{", count: 100) + "x" + String(repeating: "}", count: 100),
            String(repeating: "x", count: 10_000),
        ] {
            XCTAssertNil(LaTeXRenderer.render(source, theme: .light, fontSize: 20, display: true), source)
        }
        let source = #"Unknown $\unknown{x}$."#
        XCTAssertEqual(MarkdownText.attributedString(for: source).string, source)
    }

    func testCopyRehydratesOnlyTheSelectedEquation() {
        let attributed = NSMutableAttributedString(string: "before \u{FFFC} after")
        attributed.addAttribute(
            .mlxLaTeXSource,
            value: #"\(x^2\)"#,
            range: NSRange(location: 7, length: 1)
        )

        XCTAssertEqual(
            LaTeXCopyText.string(from: attributed, range: NSRange(location: 7, length: 1)),
            #"\(x^2\)"#
        )
        XCTAssertEqual(
            LaTeXCopyText.string(from: attributed, range: NSRange(location: 0, length: 8)),
            #"before \(x^2\)"#
        )
    }

    func testMessageBubbleScopesRichRenderingToAssistantResponses() throws {
        let chat = try String(
            contentsOf: appDirectory.appendingPathComponent("Sources/MLXServe/Views/ChatView.swift"),
            encoding: .utf8
        )
        let pattern = #"if message\.role == \.assistant \{(?s:.*?)MarkdownText\(message\.content(?s:.*?)\} else \{(?s:.*?)Text\(message\.content\)"#
        XCTAssertNotNil(
            chat.range(of: pattern, options: .regularExpression),
            "assistant answers use MarkdownText/LaTeX while the user's own prompt remains plain Text"
        )
    }
}
