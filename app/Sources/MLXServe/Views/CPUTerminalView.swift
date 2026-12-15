import AppKit

/// One terminal drawn on the CPU (the view half of iTherm's terminal, MIT, same author): rows are rasterized by CoreText
/// into bitmaps shared with the window server (IOSurfaces) kept between frames, so a frame redraws only the rows that
/// changed and moves scrolled output up with a memmove; no per-frame Core Animation work.
final class CPUTerminalView: NSView, NSTextInputClient {
    let screen: TerminalScreen
    /// Input for the program (keys, paste, mouse reports).
    var send: ([UInt8]) -> Void = { _ in }
    /// The grid changed size to fit the view.
    var onResize: (Int, Int) -> Void = { _, _ in }

    /// The palette: default text and ground, the 16 ANSI colors (RGB 0xRRGGBB).
    var fg: UInt32 = 0xd0d0d0 { didSet { restyle() } }
    var bg: UInt32 = 0x1c1c1c { didSet { restyle() } }
    var ansi: [UInt32] = TerminalPalette.xterm { didSet { restyle() } }
    var backgroundNSColor: NSColor { Self.nsColor(screen.dbg ?? bg) }

    private let font = AppType.monospaced(.body) as CTFont
    private let boldFont = AppType.monospaced(.body, weight: .bold) as CTFont
    private var italFont = AppType.monospaced(.body) as CTFont
    private var boldItalFont = AppType.monospaced(.body, weight: .bold) as CTFont
    private var cw: CGFloat = 8, ch: CGFloat = 16, ascent: CGFloat = 12
    private let pad: CGFloat = 6
    private var buffers: [Buffer] = []  // one on screen, one or two being drawn or still read by the window server
    private var glyphs: [UInt64: (CTFont, CGGlyph)] = [:]
    private var lastDraw = 0.0, wheel: CGFloat = 0, lastMouse = (-1, -1)
    private var selA: (Int, Int)?, selB = (0, 0), selUnit = 1  // (absolute row, col); unit: 1 char, 2 word, 3 line
    private var marked = ""  // IME composition in progress

    /// A bitmap shared with the window server, and the rows it shows as drawn ([] = draw it).
    private final class Buffer {
        let surface: IOSurface, c: CGContext
        var drawn: [[TerminalCell]] = []
        init(_ surface: IOSurface, _ c: CGContext) { self.surface = surface; self.c = c }
    }

    init(screen: TerminalScreen) {
        self.screen = screen
        super.init(frame: .zero)
        wantsLayer = true
        layerContentsRedrawPolicy = .onSetNeedsDisplay
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect], owner: self))
        registerForDraggedTypes([.fileURL, .string])
        metrics()
    }

    required init?(coder: NSCoder) { nil }

    override func viewDidChangeBackingProperties() { metrics() }  // another scale: snap cells to its pixels

    private func metrics() {
        let s = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        var m: UniChar = 77, gl: CGGlyph = 0
        CTFontGetGlyphsForCharacters(font, &m, &gl, 1)
        cw = ceil(CTFontGetAdvancesForGlyphs(font, .horizontal, &gl, nil, 1) * s) / s
        ch = ceil((CTFontGetAscent(font) + CTFontGetDescent(font) + CTFontGetLeading(font)) * s) / s
        ascent = CTFontGetAscent(font)
        func ital(_ f: CTFont) -> CTFont {  // a synthetic oblique keeps the advance: the cell stays one cell
            var shear = CGAffineTransform(1, 0, 0.22, 1, 0, 0)
            return withUnsafePointer(to: &shear) { CTFontCreateWithGraphicsFont(CTFontCopyGraphicsFont(f, nil), CTFontGetSize(f), $0, nil) }
        }
        italFont = ital(font); boldItalFont = ital(boldFont)
        glyphs.removeAll(); restyle()
    }

    private func restyle() { buffers.removeAll(); needsDisplay = true }

    /// Columns and rows that fit.
    var gridSize: (cols: Int, rows: Int) {
        (max(2, Int((bounds.width - 2 * pad) / cw)), max(1, Int((bounds.height - 2 * pad) / ch)))
    }

    override func setFrameSize(_ s: NSSize) {
        super.setFrameSize(s)
        let (c, r) = gridSize
        if c != screen.cols || r != screen.rows { screen.resize(c, r); onResize(c, r) }
        needsDisplay = true
    }

    // MARK: keys

    override var acceptsFirstResponder: Bool { true }
    override func becomeFirstResponder() -> Bool { focused(true); return true }
    override func resignFirstResponder() -> Bool { focused(false); return true }
    private func focused(_ on: Bool) { if screen.focusReport { send(Array((on ? "\u{1b}[I" : "\u{1b}[O").utf8)) }; needsDisplay = true }

    override func keyDown(with e: NSEvent) {
        let m = e.modifierFlags
        if m.contains(.command) { return }  // ⌘ shortcuts belong to the menus
        if !hasMarkedText(), let out = Self.keyBytes(keyCode: e.keyCode, modifiers: m, appCursor: screen.appCursor) {
            type(out)
            return
        }
        interpretKeyEvents([e])  // text, IME and dead keys arrive in insertText
    }

    /// The bytes a non-text key sends; nil for keys that type text.
    static func keyBytes(keyCode: UInt16, modifiers m: NSEvent.ModifierFlags, appCursor: Bool) -> String? {
        let ss3 = appCursor ? "\u{1b}O" : "\u{1b}["
        switch keyCode {
        case 126: return ss3 + "A"
        case 125: return ss3 + "B"
        case 124: return m.contains(.option) ? "\u{1b}f" : ss3 + "C"  // ⌥→ / ⌥← jump words
        case 123: return m.contains(.option) ? "\u{1b}b" : ss3 + "D"
        case 115: return "\u{1b}[H"
        case 119: return "\u{1b}[F"
        case 116: return "\u{1b}[5~"
        case 121: return "\u{1b}[6~"
        case 117: return "\u{1b}[3~"
        case 51: return "\u{7f}"
        case 36, 76: return "\r"
        case 53: return "\u{1b}"
        case 48: return m.contains(.shift) ? "\u{1b}[Z" : "\t"
        default: return nil
        }
    }

    private func type(_ s: String) {
        // AppKit's function keys (U+F700...U+F8FF) are not text for the program
        let text = String(String.UnicodeScalarView(s.unicodeScalars.filter { !(0xF700...0xF8FF).contains($0.value) }))
        guard !text.isEmpty else { return }
        screen.scrollOff = 0; selA = nil
        send(Array(text.utf8))
    }

    // NSTextInputClient: what the keyboard and input methods type. Control keys reach doCommand.
    func insertText(_ string: Any, replacementRange: NSRange) {
        marked = ""
        type((string as? NSAttributedString)?.string ?? string as? String ?? "")
    }
    override func doCommand(by selector: Selector) {
        if let e = NSApp.currentEvent, e.type == .keyDown, let c = e.characters, !c.isEmpty { type(c) }  // ⌃C and friends
    }
    func setMarkedText(_ string: Any, selectedRange: NSRange, replacementRange: NSRange) {
        marked = (string as? NSAttributedString)?.string ?? string as? String ?? ""
    }
    func unmarkText() { marked = "" }
    func selectedRange() -> NSRange { NSRange(location: NSNotFound, length: 0) }
    func markedRange() -> NSRange { marked.isEmpty ? NSRange(location: NSNotFound, length: 0) : NSRange(location: 0, length: marked.utf16.count) }
    func hasMarkedText() -> Bool { !marked.isEmpty }
    func attributedSubstring(forProposedRange range: NSRange, actualRange: NSRangePointer?) -> NSAttributedString? { nil }
    func validAttributesForMarkedText() -> [NSAttributedString.Key] { [] }
    func characterIndex(for point: NSPoint) -> Int { NSNotFound }
    func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer?) -> NSRect {
        // the candidate window opens at the cursor
        let r = NSRect(x: pad + CGFloat(screen.cx) * cw, y: bounds.height - pad - CGFloat(screen.cy + 1) * ch, width: cw, height: ch)
        return window?.convertToScreen(convert(r, to: nil)) ?? r
    }

    // MARK: clipboard and drops

    @objc func paste(_ sender: Any?) {
        if let s = NSPasteboard.general.string(forType: .string) { paste(s) }
    }

    private func paste(_ s: String) {
        let text = s.replacingOccurrences(of: "\r\n", with: "\r").replacingOccurrences(of: "\n", with: "\r")
        screen.scrollOff = 0
        send(Array((screen.bracketed ? "\u{1b}[200~" + text + "\u{1b}[201~" : text).utf8))
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let pb = sender.draggingPasteboard
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            let special = Set(" \t\\'\"`$!&*()[]{}<>|;?#~=")
            paste(urls.map { $0.path.map { special.contains($0) ? "\\\($0)" : "\($0)" }.joined() + " " }.joined())
        } else if let s = pb.string(forType: .string) {
            paste(s)
        } else { return false }
        return true
    }

    @objc func copy(_ sender: Any?) {
        guard let (s, e) = selRange() else { return }
        let text = (s.0...e.0).map { r in
            let row = screen.absLine(r), from = r == s.0 ? s.1 : 0, to = min(r == e.0 ? e.1 : Int.max, row.count - 1)
            var line = ""
            if from <= to { for c in row[from...to] where c.ch != 0 { line.unicodeScalars.append(Unicode.Scalar(c.ch) ?? " ") } }
            while line.hasSuffix(" ") { line.removeLast() }
            return line
        }.joined(separator: "\n")
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    @objc override func selectAll(_ sender: Any?) {
        selA = (0, 0); selB = (screen.abs(screen.rows - 1), screen.cols - 1); selUnit = 3
        needsDisplay = true
    }

    /// Ordered selection bounds, grown to words or lines for double and triple clicks; nil when nothing is selected.
    private func selRange() -> ((Int, Int), (Int, Int))? {
        guard let a = selA else { return nil }
        var (s, e) = a < selB ? (a, selB) : (selB, a)
        switch selUnit {
        case 1: if s == e { return nil }
        case 2: s.1 = wordEdge(screen.absLine(s.0), s.1, -1); e.1 = wordEdge(screen.absLine(e.0), e.1, 1)
        default: s.1 = 0; e.1 = Int.max
        }
        return (s, e)
    }

    private func wordEdge(_ row: [TerminalCell], _ x: Int, _ dir: Int) -> Int {
        func isWord(_ c: UInt32) -> Bool { c == 0 || c > 32 && !"'\"`()[]{}<>,;|".unicodeScalars.contains { $0.value == c } }
        guard x < row.count else { return x }
        let word = isWord(row[x].ch)
        var i = x
        while row.indices.contains(i + dir), isWord(row[i + dir].ch) == word { i += dir }
        return i
    }

    // MARK: mouse

    override func resetCursorRects() { addCursorRect(bounds, cursor: .iBeam) }

    /// The cell under the mouse, clamped to the grid.
    private func cellAt(_ e: NSEvent) -> (Int, Int) {
        let p = convert(e.locationInWindow, from: nil)
        return (min(max(Int((p.x - pad) / cw), 0), screen.cols - 1), min(max(Int((bounds.height - p.y - pad) / ch), 0), screen.rows - 1))
    }

    /// Forwards a mouse event to the program when it asked for them; false: it is ours (selection). ⇧ or ⌥ selects anyway.
    private func report(_ e: NSEvent, _ button: Int, press: Bool = true, motion: Bool = false) -> Bool {
        guard screen.mouseMode != 0, e.modifierFlags.isDisjoint(with: [.shift, .option]) else { return false }
        let (x, y) = cellAt(e)
        if motion {  // 1002 wants drags, 1003 all movement; only when the cell changes
            guard screen.mouseMode == 1003 || (screen.mouseMode == 1002 && button != 3), (x, y) != lastMouse else { return true }
        } else if !press && screen.mouseMode == 9 { return true }
        lastMouse = (x, y)
        send(screen.mouseReport(button | (motion ? 32 : 0) | (e.modifierFlags.contains(.control) ? 16 : 0), x, y, press))
        return true
    }

    override func mouseDown(with e: NSEvent) {
        window?.makeFirstResponder(self)
        if report(e, 0) { return }
        let (x, y) = cellAt(e)
        selA = (screen.abs(y), x); selB = (screen.abs(y), x); selUnit = e.clickCount
        needsDisplay = true
    }

    override func mouseDragged(with e: NSEvent) {
        if report(e, 0, motion: true) { return }
        guard selA != nil else { return }
        let (x, y) = cellAt(e)
        selB = (screen.abs(y), x)
        needsDisplay = true
    }

    override func mouseUp(with e: NSEvent) { _ = report(e, 0, press: false) }
    override func rightMouseDown(with e: NSEvent) { if !report(e, 2) { super.rightMouseDown(with: e) } }
    override func rightMouseUp(with e: NSEvent) { _ = report(e, 2, press: false) }
    override func otherMouseDown(with e: NSEvent) { _ = report(e, 1) }
    override func otherMouseUp(with e: NSEvent) { _ = report(e, 1, press: false) }
    override func mouseMoved(with e: NSEvent) { _ = report(e, 3, motion: true) }

    override func scrollWheel(with e: NSEvent) {
        wheel += e.hasPreciseScrollingDeltas ? e.scrollingDeltaY / ch : e.scrollingDeltaY
        let lines = Int(wheel)
        wheel -= CGFloat(lines)
        guard lines != 0 else { return }
        if screen.mouseMode != 0 {  // wheel = buttons 64/65
            let (x, y) = cellAt(e)
            for _ in 0..<Swift.abs(lines) { send(screen.mouseReport(lines > 0 ? 64 : 65, x, y, true)) }
        } else if screen.alt {  // full-screen programs without mouse support (less, man): arrow keys
            send(Array(String(repeating: (screen.appCursor ? "\u{1b}O" : "\u{1b}[") + (lines > 0 ? "A" : "B"), count: Swift.abs(lines)).utf8))
        } else {
            screen.scrollOff = min(max(screen.scrollOff + lines, 0), screen.history.count)
            needsDisplay = true
        }
    }

    // MARK: rendering (CPU only)

    override var wantsUpdateLayer: Bool { true }
    override func updateLayer() { render() }

    /// The screen changed: draw now if a frame is due (a flood of output can keep the run loop from idling), else soon.
    func dirty() {
        guard CACurrentMediaTime() - lastDraw > 1.0 / 60, window != nil else { needsDisplay = true; return }
        render()
        needsDisplay = false  // drawn: the flush must not draw it again
        CATransaction.flush()
    }

    func render() {
        guard let layer, let win = window else { return }
        lastDraw = CACurrentMediaTime()
        let s = win.backingScaleFactor
        let pw = Int(bounds.width * s), ph = Int(bounds.height * s)
        guard pw > 0, ph > 0 else { return }
        // draw into a buffer neither on screen nor still read by the window server
        buffers.removeAll { $0.c.width != pw || $0.c.height != ph }
        let onScreen = layer.contents as AnyObject?
        guard let b = buffers.first(where: { $0.surface !== onScreen && !$0.surface.isInUse }) ?? (buffers.count < 3 ? newBuffer(pw, ph, s) : nil) else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0 / 60) { [weak self] in self?.needsDisplay = true }  // the window server is behind
            return
        }
        b.surface.lock(options: [], seed: nil)
        defer { b.surface.unlock(options: [], seed: nil); layer.contents = b.surface }
        b.c.textMatrix = CGAffineTransform(scaleX: 1, y: -1)
        if b.drawn.count != screen.rows {  // a new buffer or grid: start over
            fill(b.c, 0, 0, bounds.width, bounds.height, screen.dbg ?? bg)
            b.drawn = Array(repeating: [], count: screen.rows)
        }
        drawGrid(b, s)
    }

    private func newBuffer(_ pw: Int, _ ph: Int, _ s: CGFloat) -> Buffer? {
        guard let surface = IOSurface(properties: [.width: pw, .height: ph, .bytesPerElement: 4, .pixelFormat: 0x4247_5241 /* BGRA */]),
              let c = CGContext(data: surface.baseAddress, width: pw, height: ph, bitsPerComponent: 8, bytesPerRow: surface.bytesPerRow,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { return nil }
        c.translateBy(x: 0, y: CGFloat(ph))
        c.scaleBy(x: s, y: -s)  // draw in points with a top-left origin
        buffers.append(Buffer(surface, c))
        return buffers.last
    }

    /// The rows as this frame shows them: the screen (or scrollback), the cursor and the selection.
    private func frameRows() -> [[TerminalCell]] {
        let sel = selRange(), focused = window?.firstResponder === self
        return (0..<screen.rows).map { y in
            let a = screen.abs(y)
            var line = screen.absLine(a)
            if line.count > screen.cols { line = Array(line.prefix(screen.cols)) }
            if screen.cursorOn && screen.scrollOff == 0 && y == screen.cy && screen.cx < line.count {
                if screen.cursorStyle >= 5 || !focused { line[screen.cx].cursor = 2 }  // a bar (and when unfocused)
                else if screen.cursorStyle >= 3 { line[screen.cx].cursor = 1 }
                else { line[screen.cx].inverse.toggle() }
            }
            if let sel, sel.0.0 <= a, a <= sel.1.0 {
                for x in line.indices where sel.0 <= (a, x) && (a, x) <= sel.1 { line[x].selected = true }
            }
            return line
        }
    }

    private func drawGrid(_ b: Buffer, _ s: CGFloat) {
        let now = frameRows(), rows = now.count
        if let k = Self.scrollShift(drawn: b.drawn, now: now) {  // output scrolled k lines: move the pixels, not the rows
            let c = b.c, bpr = c.bytesPerRow, rowPx = Int((ch * s).rounded())
            let base = c.data! + Int((pad * s).rounded()) * bpr, width = Int((bounds.width * s).rounded()) * 4
            for line in 0..<(rows - k) * rowPx { memmove(base + line * bpr, base + (line + k * rowPx) * bpr, width) }
            b.drawn = Array(b.drawn[k...]) + repeatElement([], count: k)
        }
        let p = palette()
        for y in 0..<rows where now[y] != b.drawn[y] {
            drawRow(b.c, now[y], pad + CGFloat(y) * ch, p)
            b.drawn[y] = now[y]
        }
    }

    /// How many lines `now` scrolled since `drawn`, when moving the drawn pixels up saves redrawing rows; nil otherwise.
    /// Rows share storage with the screen's (copy-on-write), so an unchanged row compares equal at once.
    static func scrollShift(drawn: [[TerminalCell]], now: [[TerminalCell]]) -> Int? {
        let rows = now.count
        guard drawn.count == rows, rows > 1, now[0] != drawn[0] else { return nil }
        func matches(_ k: Int) -> Int { (0..<rows - k).filter { now[$0] == drawn[$0 + k] }.count }
        guard let k = (1..<rows).first(where: { now[0] == drawn[$0] }), matches(k) > matches(0) else { return nil }
        return k
    }

    private func palette() -> (fg: UInt32, bg: UInt32, sel: UInt32, ansi: [UInt32]) {
        (screen.dfg ?? fg, screen.dbg ?? bg, TerminalPalette.mix(bg, ansi[4], 0.4), ansi.enumerated().map { i, c in screen.pal[i] ?? c })
    }

    private func drawRow(_ c: CGContext, _ line: [TerminalCell], _ top: CGFloat, _ p: (fg: UInt32, bg: UInt32, sel: UInt32, ansi: [UInt32])) {
        let rect = CGRect(x: 0, y: top, width: bounds.width, height: ch)
        fill(c, rect.minX, rect.minY, rect.width, rect.height, p.bg)
        c.saveGState(); defer { c.restoreGState() }
        c.clip(to: rect)  // glyphs must not leave marks in rows that won't be redrawn
        let colors = line.map { cell -> (fg: UInt32, bg: UInt32) in
            let (f, back) = TerminalPalette.colors(cell, fg: p.fg, bg: p.bg, ansi: p.ansi)
            return (fg: f, bg: cell.selected ? p.sel : back)
        }
        var x = 0
        while x < line.count {  // backgrounds first, one fill per run of a color
            var e = x + 1
            while e < line.count && colors[e].bg == colors[x].bg { e += 1 }
            if colors[x].bg != p.bg { fill(c, pad + CGFloat(x) * cw, top, CGFloat(e - x) * cw, ch, colors[x].bg) }
            x = e
        }
        var gs: [CGGlyph] = [], ps: [CGPoint] = []
        var runFont = font, runColor: UInt32 = 0
        func flush() {  // glyphs batched into runs of one font and color
            guard !gs.isEmpty else { return }
            setColor(c, runColor)
            CTFontDrawGlyphs(runFont, gs, ps, gs.count, c)
            gs.removeAll(keepingCapacity: true); ps.removeAll(keepingCapacity: true)
        }
        for (x, cell) in line.enumerated() {
            let left = pad + CGFloat(x) * cw, f = colors[x].fg, uy = top + ascent + 1
            switch cell.ul {
            case 1: fill(c, left, uy, cw, 1, f)
            case 2: fill(c, left, uy, cw, 1, f); fill(c, left, uy + 2, cw, 1, f)
            case 3: for dx in 0..<Int(cw.rounded()) { fill(c, left + CGFloat(dx), uy + 1 + (sin(CGFloat(dx) / cw * 2 * .pi)).rounded(), 1, 1, f) }
            case 4: for dx in stride(from: 0, to: Int(cw.rounded()), by: 2) { fill(c, left + CGFloat(dx), uy, 1, 1, f) }
            case 5: for dx in stride(from: 0, to: Int(cw.rounded()), by: 4) { fill(c, left + CGFloat(dx), uy, 2, 1, f) }
            default: break
            }
            if cell.strike { fill(c, left, top + ascent * 0.45, cw, 1, f) }
            if cell.cursor == 1 { fill(c, left, top + ch - 2, cw, 2, f) } else if cell.cursor == 2 { fill(c, left, top, 2, ch, f) }
            guard cell.ch > 32 else { continue }
            let (gf, gl) = glyph(cell.ch, cell.bold, cell.italic)
            if gf !== runFont || f != runColor { flush(); runFont = gf; runColor = f }
            gs.append(gl); ps.append(CGPoint(x: left, y: -(top + ascent)))
        }
        flush()
    }

    private func glyph(_ ch: UInt32, _ bold: Bool, _ italic: Bool) -> (CTFont, CGGlyph) {
        let key = UInt64(ch) | (bold ? 1 << 31 : 0) | (italic ? 1 << 32 : 0)
        if let hit = glyphs[key] { return hit }
        let s = String(Unicode.Scalar(ch).map(Character.init) ?? "?")
        let u = Array(s.utf16)
        var gs = [CGGlyph](repeating: 0, count: u.count)
        var f = bold ? (italic ? boldItalFont : boldFont) : italic ? italFont : font
        if !CTFontGetGlyphsForCharacters(f, u, &gs, u.count) {  // not in the font: a CoreText fallback
            let size = CTFontGetSize(f)
            f = CTFontCreateForString(f, s as CFString, CFRange(location: 0, length: u.count))
            // a text symbol (⏺ ✳ ✔ ⚠) is drawn in a text font, as Terminal.app does, not as a cell-wide emoji picture
            if (CTFontCopyPostScriptName(f) as String).contains("Emoji"), Unicode.Scalar(ch)?.properties.isEmojiPresentation == false,
               let t = ["Menlo", "Apple Symbols", "STIX Two Math"].lazy.map({ CTFontCreateWithName($0 as CFString, size, nil) })
                   .first(where: { CTFontGetGlyphsForCharacters($0, u, &gs, u.count) }) { f = t }
            CTFontGetGlyphsForCharacters(f, u, &gs, u.count)
        }
        glyphs[key] = (f, gs[0])
        return (f, gs[0])
    }

    private func setColor(_ c: CGContext, _ rgb: UInt32) {
        c.setFillColor(red: CGFloat(rgb >> 16 & 255) / 255, green: CGFloat(rgb >> 8 & 255) / 255, blue: CGFloat(rgb & 255) / 255, alpha: 1)
    }

    private func fill(_ c: CGContext, _ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ rgb: UInt32) {
        setColor(c, rgb)
        c.fill(CGRect(x: x, y: y, width: w, height: h))
    }

    static func nsColor(_ rgb: UInt32) -> NSColor {
        NSColor(srgbRed: CGFloat(rgb >> 16 & 255) / 255, green: CGFloat(rgb >> 8 & 255) / 255, blue: CGFloat(rgb & 255) / 255, alpha: 1)
    }
}

/// Cell colors to RGB (pure).
enum TerminalPalette {
    static let xterm: [UInt32] = [0x000000, 0xcd3131, 0x0dbc79, 0xe5e510, 0x2472c8, 0xbc3fbc, 0x11a8cd, 0xe5e5e5,
                                  0x666666, 0xf14c4c, 0x23d18b, 0xf5f543, 0x3b8eea, 0xd670d6, 0x29b8db, 0xffffff]

    /// xterm 256-color entries 16...255: a 6x6x6 cube, then 24 grays.
    static let cube: [UInt32] = {
        let lv: [UInt32] = [0, 95, 135, 175, 215, 255]
        var p: [UInt32] = []
        for r in lv { for g in lv { for b in lv { p.append(r << 16 | g << 8 | b) } } }
        for i in 0..<24 { let v = UInt32(8 + i * 10); p.append(v << 16 | v << 8 | v) }
        return p
    }()

    static func mix(_ a: UInt32, _ b: UInt32, _ t: Double) -> UInt32 {
        [16, 8, 0].reduce(0) { acc, sh in
            acc | UInt32((Double(a >> sh & 255) * (1 - t) + Double(b >> sh & 255) * t).rounded()) << sh
        }
    }

    /// A cell's text and ground, its terminal's defaults being fg and bg.
    static func colors(_ cell: TerminalCell, fg: UInt32, bg: UInt32, ansi: [UInt32]) -> (fg: UInt32, bg: UInt32) {
        func resolve(_ c: UInt32, _ def: UInt32) -> UInt32 {
            if c == TerminalCell.defFG || c == TerminalCell.defBG { return def }
            guard c & TerminalCell.indexed != 0 else { return c }  // truecolor
            let i = Int(c & 255)
            return i < 16 ? ansi[i] : cube[i - 16]
        }
        var (text, back) = (resolve(cell.fg, fg), resolve(cell.bg, bg))
        if cell.inverse { swap(&text, &back) }
        if cell.faint { text = mix(text, back, 0.5) }
        return (text, back)
    }
}
