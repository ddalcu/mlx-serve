import AppKit
import XCTest
@testable import MLXCore

/// The terminal's parser and grid (pure: bytes in, cells out), its key map, colors and the renderer's scroll detection.
final class TerminalScreenTests: XCTestCase {

    private func screen(_ s: String, cols: Int = 20, rows: Int = 5) -> TerminalScreen {
        let t = TerminalScreen(cols: cols, rows: rows)
        t.feed(Array(s.utf8))
        return t
    }

    func testTextLineFeedsAndWrapping() {
        XCTAssertEqual(screen("ab\r\ncd").text(), "ab\ncd\n\n\n")
        XCTAssertEqual(screen("abcdef", cols: 4, rows: 3).text(), "abcd\nef\n", "a full row wraps onto the next")
    }

    func testCursorMovesAndErases() {
        let t = screen("hello world\u{1b}[1;7HWORLD\u{1b}[1;3H\u{1b}[K")
        XCTAssertEqual(t.text().split(separator: "\n", omittingEmptySubsequences: false).first, "he", "CSI K erases to the end of the line")
        XCTAssertEqual(t.cx, 2)
    }

    func testSGRColorsAndReset() {
        let t = screen("\u{1b}[31ma\u{1b}[38;2;1;2;3mb\u{1b}[1;48;5;200mc\u{1b}[0md")
        let row = t.absLine(t.abs(0))
        XCTAssertEqual(row[0].fg, TerminalCell.indexed | 1)
        XCTAssertEqual(row[1].fg, 0x010203)
        XCTAssertEqual(row[2].bg, TerminalCell.indexed | 200)
        XCTAssertTrue(row[2].bold)
        XCTAssertEqual(row[3], { var c = TerminalCell(); c.ch = UInt32(UInt8(ascii: "d")); return c }())
    }

    func testTheAltScreenRestoresTheMainOne() {
        let t = screen("main\u{1b}[?1049h\u{1b}[Hfull screen")
        XCTAssertTrue(t.text().hasPrefix("full screen"))
        t.feed(Array("\u{1b}[?1049l".utf8))
        XCTAssertTrue(t.text().hasPrefix("main"))
        XCTAssertEqual(t.cx, 4, "the cursor comes back where it was")
    }

    func testScrollbackIsCappedAtTwentyThousandLines() {
        let t = TerminalScreen(cols: 10, rows: 4)
        for i in 0..<25_000 { t.feed(Array("\(i)\r\n".utf8)) }
        XCTAssertLessThanOrEqual(t.history.count, TerminalScreen.scrollback)
        XCTAssertGreaterThan(t.history.count, TerminalScreen.scrollback - 2_000)
        XCTAssertEqual(t.absLine(t.history.count - 1).first?.ch, UInt32(UInt8(ascii: "2")), "the newest lines are kept")
    }

    func testAWideCharacterTakesTwoCells() {
        let t = screen("漢x")
        let row = t.absLine(t.abs(0))
        XCTAssertEqual(row[0].ch, 0x6F22)
        XCTAssertEqual(row[1].ch, 0, "its right half")
        XCTAssertEqual(row[2].ch, UInt32(UInt8(ascii: "x")))
    }

    func testACombiningMarkJoinsTheCharacterBeforeIt() {
        XCTAssertTrue(screen("cafe\u{301} ok").text().hasPrefix("café ok"), "NFD text (macOS file names) shows composed")
    }

    func testQueriesAreAnswered() {
        let t = TerminalScreen(cols: 20, rows: 5)
        var replies: [String] = []
        t.reply = { replies.append(String(decoding: $0, as: UTF8.self)) }
        t.feed(Array("ab\u{1b}[6n\u{1b}[c".utf8))
        XCTAssertEqual(replies, ["\u{1b}[1;3R", "\u{1b}[?1;2c"])
    }

    func testACSIParameterFloodIsCappedAndTheParserStillResynchronizes() {
        let t = TerminalScreen(cols: 20, rows: 5)
        t.feed(Array(("\u{1b}[" + String(repeating: "0;", count: 100) + "31mx").utf8))
        let row = t.absLine(t.abs(0))
        XCTAssertEqual(row[0].fg, TerminalCell.defFG, "the 31 past the parameter cap is dropped, not kept")
        XCTAssertEqual(row[0].ch, UInt32(UInt8(ascii: "x")), "the final byte still ends the sequence")
        let u = screen("\u{1b}[32mz")
        XCTAssertEqual(u.absLine(u.abs(0))[0].fg, TerminalCell.indexed | 2, "a fresh sequence after the flood applies normally")
    }

    func testOSC52SetsTheClipboard() {
        let t = TerminalScreen(cols: 20, rows: 5)
        var got: String?
        t.onClipboard = { got = $0 }
        t.feed(Array("\u{1b}]52;c;\(Data("copied".utf8).base64EncodedString())\u{07}".utf8))
        XCTAssertEqual(got, "copied")
    }

    func testTheCursorShapeFollowsDECSCUSR() {
        XCTAssertEqual(screen("\u{1b}[5 q").cursorStyle, 5, "CSI Ps SP q: vim's insert-mode bar")
    }

    func testResizeKeepsTheCursorRowOnScreen() {
        let t = screen("1\r\n2\r\n3\r\n4\r\n5", cols: 10, rows: 6)
        t.resize(10, 3)
        XCTAssertEqual(t.text(), "3\n4\n5")
        XCTAssertEqual(t.cy, 2)
    }

    func testSGRMouseReports() {
        let t = screen("\u{1b}[?1000h\u{1b}[?1006h")
        XCTAssertEqual(t.mouseMode, 1000)
        XCTAssertEqual(String(decoding: t.mouseReport(0, 4, 2, true), as: UTF8.self), "\u{1b}[<0;5;3M")
        XCTAssertEqual(String(decoding: t.mouseReport(0, 4, 2, false), as: UTF8.self), "\u{1b}[<0;5;3m")
    }

    // MARK: view statics

    func testScrollShiftFindsOutputThatScrolledUp() {
        func row(_ c: Character) -> [TerminalCell] { var cell = TerminalCell(); cell.ch = c.unicodeScalars.first!.value; return [cell] }
        let drawn = ["a", "b", "c", "d"].map { row(Character($0)) }
        XCTAssertEqual(CPUTerminalView.scrollShift(drawn: drawn, now: ["b", "c", "d", "e"].map { row(Character($0)) }), 1)
        XCTAssertEqual(CPUTerminalView.scrollShift(drawn: drawn, now: ["c", "d", "x", "y"].map { row(Character($0)) }), 2)
        XCTAssertNil(CPUTerminalView.scrollShift(drawn: drawn, now: drawn), "nothing moved")
        XCTAssertNil(CPUTerminalView.scrollShift(drawn: drawn, now: ["z", "b", "c", "d"].map { row(Character($0)) }), "an edit in place is redrawn, not moved")
    }

    func testKeysThatAreNotTextSendTheirSequences() {
        XCTAssertEqual(CPUTerminalView.keyBytes(keyCode: 126, modifiers: [], appCursor: false), "\u{1b}[A")
        XCTAssertEqual(CPUTerminalView.keyBytes(keyCode: 126, modifiers: [], appCursor: true), "\u{1b}OA", "application cursor mode")
        XCTAssertEqual(CPUTerminalView.keyBytes(keyCode: 123, modifiers: .option, appCursor: false), "\u{1b}b", "⌥← jumps a word")
        XCTAssertEqual(CPUTerminalView.keyBytes(keyCode: 48, modifiers: .shift, appCursor: false), "\u{1b}[Z")
        XCTAssertEqual(CPUTerminalView.keyBytes(keyCode: 51, modifiers: [], appCursor: false), "\u{7f}")
        XCTAssertNil(CPUTerminalView.keyBytes(keyCode: 0, modifiers: .option, appCursor: false), "letters type text: ⌥ keeps the layout's character (#692)")
    }

    func testCellColorsResolveIndexesTheCubeAndInverse() {
        let ansi = TerminalPalette.xterm
        var cell = TerminalCell()
        cell.fg = TerminalCell.indexed | 1
        XCTAssertEqual(TerminalPalette.colors(cell, fg: 0xffffff, bg: 0, ansi: ansi).fg, ansi[1])
        cell.fg = TerminalCell.indexed | 196
        XCTAssertEqual(TerminalPalette.colors(cell, fg: 0xffffff, bg: 0, ansi: ansi).fg, 0xff0000, "196 is the cube's red")
        cell.inverse = true
        XCTAssertEqual(TerminalPalette.colors(cell, fg: 0xffffff, bg: 0x111111, ansi: ansi).bg, 0xff0000)
    }
}
