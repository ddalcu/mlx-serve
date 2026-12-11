import Foundation

// The terminal slice of iTherm (github.com/ddalcu/itherm, MIT, same author): the VT/xterm parser and the screen grid.
// Pure: bytes in, cells out; replies to queries and clipboard sets leave through closures.

/// One character cell. Colors: an RGB value, a 256-color index (`indexed |`), or the default markers.
struct TerminalCell: Equatable {
    static let defFG: UInt32 = 0x100_0000, defBG: UInt32 = 0x200_0000
    static let indexed: UInt32 = 0x400_0000  // | a 256-color index; 0...15 are looked up in the theme when drawn

    var ch: UInt32 = 32  // 0: the right half of a wide character
    var fg = defFG, bg = defBG
    var bold = false, faint = false, italic = false, strike = false, inverse = false
    var ul = 0  // the underline: 0 none, 1 line, 2 double, 3 curly, 4 dotted, 5 dashed
    var cursor = 0  // the cell the cursor sits on: 1 an underline, 2 a bar (a block is drawn inverse)
    var selected = false  // set only on the view's copies of rows, never in the grid
}

final class TerminalScreen {
    /// Lines kept above the screen.
    static let scrollback = 20_000

    var cols: Int, rows: Int
    private(set) var g: [[TerminalCell]], other: [[TerminalCell]]  // active screen and the inactive one (main/alt)
    private(set) var history: [[TerminalCell]] = []
    private(set) var alt = false
    var scrollOff = 0  // lines the view is scrolled back
    private(set) var cx = 0, cy = 0
    private var wrap = false, top = 0, bot: Int
    private var pen = TerminalCell(), saved = (0, 0, TerminalCell())
    private(set) var cursorOn = true, appCursor = false, bracketed = false
    private var graphics = false
    private(set) var mouseMode = 0, sgrMouse = false  // 0 off, 9 press only, 1000 press/release, 1002 +drag, 1003 +motion
    private(set) var cursorStyle = 0  // DECSCUSR: 0/1/2 block, 3/4 underline, 5/6 bar
    private(set) var focusReport = false
    private(set) var sync = false  // 2026: hold drawing until the frame is whole
    private(set) var pal: [UInt32?] = Array(repeating: nil, count: 16)  // OSC 4 overrides of the theme's 16
    private(set) var dfg: UInt32?, dbg: UInt32?  // OSC 10/11

    /// Answers to queries (cursor position, device attributes): bytes for the program.
    var reply: ([UInt8]) -> Void = { _ in }
    /// OSC 52: a program (often over ssh) sets the clipboard.
    var onClipboard: (String) -> Void = { _ in }

    private enum State { case ground, esc, csi, osc, str, charset(Bool) }
    private var state = State.ground
    private var params: [Int] = [], num = -1, priv: UInt8 = 0, inter: UInt8 = 0
    private var subs: [Bool] = [], subLast = false  // which parameter followed a ':' (SGR sub-parameters)
    private var osc: [UInt8] = []
    private var u8need = 0, u8cp: UInt32 = 0, lastCh: UInt32 = 32

    init(cols: Int, rows: Int) {
        self.cols = cols; self.rows = rows; bot = rows - 1
        g = Array(repeating: Array(repeating: TerminalCell(), count: cols), count: rows); other = g
    }

    func feed<S: Sequence>(_ bytes: S) where S.Element == UInt8 { for b in bytes { byte(b) } }

    func resize(_ c: Int, _ r: Int) {
        guard c != cols || r != rows else { return }
        let shift = max(0, cy - (r - 1))  // keep the cursor row on screen
        if !alt { pushHistory(g.prefix(shift)) }
        func remap(_ old: [[TerminalCell]], _ sh: Int) -> [[TerminalCell]] {
            (0..<r).map { y in
                var row = Array((y + sh < old.count ? old[y + sh] : []).prefix(c))
                row.append(contentsOf: repeatElement(TerminalCell(), count: c - row.count))
                return row
            }
        }
        g = remap(g, shift); other = remap(other, 0)
        cols = c; rows = r; cy -= shift; cx = min(cx, c - 1); top = 0; bot = r - 1; wrap = false
        saved.0 = min(saved.0, c - 1); saved.1 = min(saved.1, r - 1)
    }

    /// Line i of scrollback followed by the screen ("absolute" rows, used by selection).
    func absLine(_ i: Int) -> [TerminalCell] {
        i < 0 ? [] : i < history.count ? history[i] : i - history.count < rows ? g[i - history.count] : []
    }

    /// Absolute row shown at view row y.
    func abs(_ y: Int) -> Int { history.count - scrollOff + y }

    /// The screen's text, trailing blanks trimmed (tests, accessibility).
    func text() -> String {
        g.map { row in
            var s = String(String.UnicodeScalarView(row.compactMap { $0.ch == 0 ? nil : Unicode.Scalar($0.ch) }))
            while s.hasSuffix(" ") { s.removeLast() }
            return s
        }.joined(separator: "\n")
    }

    /// The bytes a mouse event (button code incl. modifier/motion bits) at cell x,y reports to the program.
    func mouseReport(_ b: Int, _ x: Int, _ y: Int, _ press: Bool) -> [UInt8] {
        if sgrMouse { return Array("\u{1b}[<\(b);\(x + 1);\(y + 1)\(press ? "M" : "m")".utf8) }
        let code = press ? b : b & ~3 | 3  // legacy encoding can't say which button was released
        return [0x1B, 0x5B, 0x4D, UInt8(32 + code), UInt8(min(33 + x, 255)), UInt8(min(33 + y, 255))]
    }

    // MARK: - Parser

    private func byte(_ b: UInt8) {
        switch state {
        case .ground: ground(b)
        case .esc: escape(b)
        case .csi: csi(b)
        case .osc:
            if b == 7 || b == 0x1B { oscDone(); state = b == 7 ? .ground : .esc }  // BEL or ESC \ ends it
            else if osc.count < 1 << 14 { osc.append(b) }  // long enough for an OSC 52 clipboard set
        case .str: if b == 7 { state = .ground } else if b == 0x1B { state = .esc }  // DCS/APC/PM: ignored
        case .charset(let g0): if g0 { graphics = b == UInt8(ascii: "0") }; state = .ground
        }
    }

    private func ground(_ b: UInt8) {
        if u8need > 0 {
            if b & 0xC0 == 0x80 {
                u8cp = u8cp << 6 | UInt32(b & 0x3F); u8need -= 1
                if u8need == 0 { put(u8cp) }
                return
            }
            u8need = 0; put(0xFFFD)
        }
        switch b {
        case 0x1B: state = .esc
        case 0x0D: cx = 0; wrap = false
        case 0x0A, 0x0B, 0x0C: lineFeed(); wrap = false
        case 0x08: cx = max(0, cx - 1); wrap = false
        case 0x09: cx = min(cols - 1, (cx / 8 + 1) * 8)
        case 0x20..<0x7F: put(UInt32(b))
        case 0xC0..<0xE0: u8cp = UInt32(b & 0x1F); u8need = 1
        case 0xE0..<0xF0: u8cp = UInt32(b & 0x0F); u8need = 2
        case 0xF0..<0xF8: u8cp = UInt32(b & 0x07); u8need = 3
        case 0x80...: put(0xFFFD)
        default: break  // other C0 controls (BEL included)
        }
    }

    private func escape(_ b: UInt8) {
        state = .ground
        switch Unicode.Scalar(b) {
        case "[": params.removeAll(); subs.removeAll(); subLast = false; num = -1; priv = 0; inter = 0; state = .csi
        case "]": osc.removeAll(); state = .osc
        case "P", "X", "^", "_": state = .str
        case "(": state = .charset(true)
        case ")", "*", "+": state = .charset(false)
        case "7": saveCursor()
        case "8": restoreCursor()
        case "D": lineFeed()
        case "E": cx = 0; lineFeed()
        case "M": if cy == top { scrollDown(top, 1) } else { cy = max(0, cy - 1) }
        case "c": reset()
        default: break
        }
    }

    /// CSI parameters kept per sequence: past this the rest are consumed but dropped, so a `;` flood
    /// cannot grow `params`/`subs` without bound. No real sequence carries anywhere near this many.
    private static let maxCSIParams = 32

    private func appendParam(_ v: Int) {
        guard params.count < Self.maxCSIParams else { return }
        params.append(v); subs.append(subLast)
    }

    private func csi(_ b: UInt8) {
        switch b {
        case 0x30...0x39: num = min(max(num, 0) * 10 + Int(b - 0x30), 99999)
        case 0x3B: appendParam(num); subLast = false; num = -1
        case 0x3A: appendParam(max(num, 0)); subLast = true; num = -1  // ':' opens a sub-parameter
        case 0x3C...0x3F: priv = b
        case 0x20...0x2F: inter = b
        case 0x40...0x7E: appendParam(num); state = .ground; dispatch(Unicode.Scalar(b))
        case 0x1B: state = .esc
        default: break
        }
    }

    private func arg(_ i: Int, _ def: Int = 1) -> Int {
        let v = i < params.count ? params[i] : -1
        return v > 0 ? v : def
    }

    private func dispatch(_ f: Unicode.Scalar) {
        if inter != 0 {
            if inter == UInt8(ascii: " "), f == "q" { cursorStyle = max(0, params.first ?? 0) }  // DECSCUSR
            return
        }
        if priv == UInt8(ascii: "?") {
            if f == "h" || f == "l" { for p in params { mode(p, f == "h") } }
            return
        }
        if priv != 0 { return }
        let n = arg(0)
        if f != "m" { wrap = false }
        switch f {
        case "A": cy = max(0, cy - n)
        case "B", "e": cy = min(rows - 1, cy + n)
        case "C", "a": cx = min(cols - 1, cx + n)
        case "D": cx = max(0, cx - n)
        case "E": cy = min(rows - 1, cy + n); cx = 0
        case "F": cy = max(0, cy - n); cx = 0
        case "G", "`": cx = min(cols - 1, n - 1)
        case "d": cy = min(rows - 1, n - 1)
        case "H", "f": cy = min(rows - 1, arg(0) - 1); cx = min(cols - 1, arg(1) - 1)
        case "J":
            switch arg(0, 0) {
            case 0: erase(cy, cx, cols); for y in cy + 1..<rows { erase(y, 0, cols) }
            case 1: for y in 0..<cy { erase(y, 0, cols) }; erase(cy, 0, cx + 1)
            default:
                for y in 0..<rows { erase(y, 0, cols) }
                if arg(0, 0) == 3 { history.removeAll(); scrollOff = 0 }
            }
        case "K":
            switch arg(0, 0) {
            case 0: erase(cy, cx, cols)
            case 1: erase(cy, 0, cx + 1)
            default: erase(cy, 0, cols)
            }
        case "L": if (top...bot).contains(cy) { scrollDown(cy, n); cx = 0 }
        case "M": if (top...bot).contains(cy) { scrollUp(cy, n); cx = 0 }
        case "@": let k = min(n, cols - cx); g[cy].insert(contentsOf: blanks(k), at: cx); g[cy].removeLast(k)
        case "P": let k = min(n, cols - cx); g[cy].removeSubrange(cx..<cx + k); g[cy].append(contentsOf: blanks(k))
        case "X": erase(cy, cx, cx + n)
        case "S": scrollUp(top, n)
        case "T": if params.count == 1 { scrollDown(top, n) }
        case "b": for _ in 0..<min(n, cols * rows) { put(lastCh) }
        case "m": sgr()
        case "r":
            top = min(rows - 1, arg(0) - 1); bot = min(rows - 1, arg(1, rows) - 1)
            if top >= bot { top = 0; bot = rows - 1 }
            cx = 0; cy = 0
        case "s": saveCursor()
        case "u": restoreCursor()
        case "n":
            if arg(0, 0) == 6 { reply(Array("\u{1b}[\(cy + 1);\(cx + 1)R".utf8)) } else if arg(0, 0) == 5 { reply(Array("\u{1b}[0n".utf8)) }
        case "c": reply(Array("\u{1b}[?1;2c".utf8))
        default: break
        }
    }

    private func mode(_ p: Int, _ on: Bool) {
        switch p {
        case 1: appCursor = on
        case 25: cursorOn = on
        case 1004: focusReport = on
        case 2026: sync = on
        case 47, 1047: setAlt(on)
        case 1048: if on { saveCursor() } else { restoreCursor() }
        case 1049: if on { saveCursor(); setAlt(true) } else { setAlt(false); restoreCursor() }
        case 2004: bracketed = on
        case 9, 1000, 1002, 1003: mouseMode = on ? p : 0
        case 1006: sgrMouse = on
        default: break
        }
    }

    private func sgr() {
        var i = 0
        while i < params.count {
            let v = max(params[i], 0)
            if i > 0, subs[i] { i += 1; continue }  // a sub-parameter of what we just read, or of something we ignore
            switch v {
            case 0: pen = TerminalCell()
            case 1: pen.bold = true
            case 2: pen.faint = true
            case 3: pen.italic = true
            case 4:  // 4:n picks the style: 1 line, 2 double, 3 curly, 4 dotted, 5 dashed, 0 off
                pen.ul = 1
                if i + 1 < params.count, subs[i + 1] { pen.ul = min(max(params[i + 1], 0), 5); i += 1 }
            case 7: pen.inverse = true
            case 9: pen.strike = true
            case 21: pen.ul = 2
            case 22: pen.bold = false; pen.faint = false
            case 23: pen.italic = false
            case 24: pen.ul = 0
            case 27: pen.inverse = false
            case 29: pen.strike = false
            case 30...37: pen.fg = TerminalCell.indexed | UInt32(v - 30)
            case 39: pen.fg = TerminalCell.defFG
            case 40...47: pen.bg = TerminalCell.indexed | UInt32(v - 40)
            case 49: pen.bg = TerminalCell.defBG
            case 90...97: pen.fg = TerminalCell.indexed | UInt32(v - 82)
            case 100...107: pen.bg = TerminalCell.indexed | UInt32(v - 92)
            case 38, 48, 58:  // 58 colors the underline: read past it, it is not drawn
                var color: UInt32?
                if i + 2 < params.count, params[i + 1] == 5 {
                    color = TerminalCell.indexed | UInt32(min(max(params[i + 2], 0), 255)); i += 2
                } else if i + 4 < params.count, params[i + 1] == 2 {
                    var j = i + 2  // "38;2;r;g;b"
                    // "38:2::r:g:b" has a colorspace id before the rgb
                    if subs[i + 1], (i + 1..<params.count).prefix(while: { subs[$0] }).count >= 5 { j = i + 3 }
                    if j + 2 < params.count {
                        let c = params[j...j + 2].map { UInt32(min(max($0, 0), 255)) }
                        color = c[0] << 16 | c[1] << 8 | c[2]; i = j + 2
                    }
                }
                if let color, v != 58 { if v == 38 { pen.fg = color } else { pen.bg = color } }
            default: break
            }
            i += 1
        }
    }

    /// OSC 4/10/11 recolor (104/110/111 reset), 52 sets the clipboard; titles and notifications are not shown.
    private func oscDone() {
        let s = String(decoding: osc, as: UTF8.self)
        let semi = s.firstIndex(of: ";") ?? s.endIndex
        guard let n = Int(s[s.startIndex..<semi]) else { return }
        let arg = s[semi...].dropFirst()
        switch n {
        case 4:
            let p = arg.split(separator: ";", maxSplits: 1, omittingEmptySubsequences: false)
            if p.count == 2, let i = Int(p[0]), (0..<16).contains(i), !p[1].hasPrefix("?") { pal[i] = Self.parseColor(p[1]) }
        case 10: if !arg.hasPrefix("?") { dfg = Self.parseColor(arg) }
        case 11: if !arg.hasPrefix("?") { dbg = Self.parseColor(arg) }
        case 104: pal = Array(repeating: nil, count: 16)
        case 110: dfg = nil
        case 111: dbg = nil
        case 52:
            let p = arg.split(separator: ";", maxSplits: 1, omittingEmptySubsequences: false)
            if p.count == 2, let d = Data(base64Encoded: String(p[1]), options: [.ignoreUnknownCharacters]),
               let text = String(data: d, encoding: .utf8), !text.isEmpty { onClipboard(text) }
        default: break
        }
    }

    /// "#rrggbb" or "rgb:rr/gg/bb" (one to four hex digits a component).
    static func parseColor(_ s: Substring) -> UInt32? {
        let parts: [Substring]
        if s.hasPrefix("#") {
            let h = s.dropFirst()
            guard h.count == 6 else { return nil }
            parts = [h.prefix(2), h.dropFirst(2).prefix(2), h.dropFirst(4)]
        } else if s.hasPrefix("rgb:") {
            parts = Array(s.dropFirst(4).split(separator: "/", maxSplits: 2, omittingEmptySubsequences: false))
        } else { return nil }
        guard parts.count == 3 else { return nil }
        var v: UInt32 = 0
        for p in parts {
            guard let x = UInt32(p, radix: 16) else { return nil }
            v = v << 8 | min(p.count == 1 ? x * 17 : p.count == 2 ? x : x >> ((p.count - 2) * 4), 255)
        }
        return v
    }

    // MARK: - Grid

    // DEC special graphics (ESC ( 0), old ncurses line drawing: maps 0x60...0x7e.
    private static let acs = "◆▒␉␌␍␊°±␤␋┘┐┌└┼⎺⎻─⎼⎽├┤┴┬│≤≥π≠£·".unicodeScalars.map { $0.value }

    private func put(_ c0: UInt32) {
        var c = c0
        if graphics, (0x60...0x7E).contains(c) { c = Self.acs[Int(c - 0x60)] }
        let w = c < 0x7F ? 1 : Self.width(c)
        guard w > 0 else { combine(c); return }
        if wrap || cx + w > cols { cx = 0; lineFeed() }
        wrap = false
        var cell = pen; cell.ch = c
        g[cy][cx] = cell
        if w == 2 && cx + 1 < cols { cell.ch = 0; g[cy][cx + 1] = cell }  // right half of a wide char
        lastCh = c
        if cx + w >= cols { cx = cols - 1; wrap = true } else { cx += w }
    }

    private static let utf8 = newlocale(LC_CTYPE_MASK, "en_US.UTF-8", nil)

    /// Cells a character takes. wcwidth knows wide characters only in a UTF-8 locale: this thread's, for the call
    /// alone (the app's own locale stays as it is).
    private static func width(_ c: UInt32) -> Int {
        let previous = uselocale(utf8)
        defer { uselocale(previous) }
        return Int(wcwidth(wchar_t(c)))
    }

    /// A zero-width mark joins the character before it when the two compose to one (NFD text: macOS file names).
    private func combine(_ mark: UInt32) {
        let x = wrap ? cx : cx - 1
        guard x >= 0, let base = Unicode.Scalar(g[cy][x].ch), let m = Unicode.Scalar(mark) else { return }
        let joined = String(String.UnicodeScalarView([base, m])).precomposedStringWithCanonicalMapping.unicodeScalars
        if joined.count == 1, let s = joined.first { g[cy][x].ch = s.value }
    }

    private func lineFeed() {
        if cy != bot { cy = min(rows - 1, cy + 1); return }
        if top == 0 && !alt {
            pushHistory(g.prefix(1))
            if scrollOff > 0 { scrollOff += 1 }  // keep a scrolled-back view still
            scrollOff = min(scrollOff, history.count)
        }
        scrollUp(top, 1)
    }

    private func pushHistory(_ lines: ArraySlice<[TerminalCell]>) {
        history.append(contentsOf: lines)
        if history.count > Self.scrollback { history.removeFirst(history.count - Self.scrollback + 1_000) }  // trim in steps
    }

    private var blank: TerminalCell { var c = TerminalCell(); c.bg = pen.bg; return c }
    private func blanks(_ n: Int) -> [TerminalCell] { Array(repeating: blank, count: n) }
    private func erase(_ y: Int, _ from: Int, _ to: Int) { for x in stride(from: from, to: min(cols, to), by: 1) { g[y][x] = blank } }
    private func scrollUp(_ t: Int, _ n: Int) { for _ in 0..<min(n, bot - t + 1) { g.remove(at: t); g.insert(blanks(cols), at: bot) } }
    private func scrollDown(_ t: Int, _ n: Int) { for _ in 0..<min(n, bot - t + 1) { g.remove(at: bot); g.insert(blanks(cols), at: t) } }
    private func saveCursor() { saved = (cx, cy, pen) }
    private func restoreCursor() { (cx, cy, pen) = saved; cx = min(cx, cols - 1); cy = min(cy, rows - 1); wrap = false }

    private func setAlt(_ on: Bool) {
        guard on != alt else { return }
        swap(&g, &other); alt = on; scrollOff = 0
        if on { g = Array(repeating: Array(repeating: TerminalCell(), count: cols), count: rows) }
    }

    private func reset() {
        pen = TerminalCell(); alt = false; scrollOff = 0
        g = Array(repeating: Array(repeating: TerminalCell(), count: cols), count: rows); other = g
        cx = 0; cy = 0; wrap = false; top = 0; bot = rows - 1
        cursorOn = true; appCursor = false; bracketed = false; graphics = false; mouseMode = 0; sgrMouse = false
        cursorStyle = 0; focusReport = false; sync = false
        pal = Array(repeating: nil, count: 16); dfg = nil; dbg = nil
    }
}
