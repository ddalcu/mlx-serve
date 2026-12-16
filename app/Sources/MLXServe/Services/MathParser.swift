import AppKit
import CoreText

/// Coordinates are points relative to the baseline, positive up. Only the
/// finished equation gets a bitmap. Child boxes draw into that same context.
struct MathBox {
    var width: CGFloat
    var above: CGFloat = 0
    var below: CGFloat = 0
    var draw: (CGContext, CGFloat, CGFloat) -> Void = { _, _, _ in }

    typealias Part = (box: MathBox, x: CGFloat, y: CGFloat)

    static func group(_ parts: [Part]) -> Self {
        var result = MathBox(width: 0)
        for (box, x, y) in parts {
            result.width = max(result.width, x + box.width)
            result.above = max(result.above, box.above + y)
            result.below = max(result.below, box.below - y)
        }
        result.draw = { ctx, x, y in
            for (box, dx, dy) in parts { box.draw(ctx, x + dx, y + dy) }
        }
        return result
    }

    private static let glyphs: NSCache<NSString, CTLine> = {
        let cache = NSCache<NSString, CTLine>()
        cache.countLimit = 128
        return cache
    }()

    private static func shape(_ text: String, _ size: CGFloat, _ italic: Bool) -> CTLine {
        let key = "\(size):\(italic):\(text)" as NSString
        if let line = glyphs.object(forKey: key) { return line }
        let font = CTFontCreateWithName((italic ? "TimesNewRomanPS-ItalicMT" : "TimesNewRomanPSMT") as CFString, size, nil)
        let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [
            .font: font, NSAttributedString.Key(kCTForegroundColorFromContextAttributeName as String): true,
        ]))
        if text.utf8.count <= 16 { glyphs.setObject(line, forKey: key) }
        return line
    }

    static func text(_ text: String, _ size: CGFloat, italic: Bool = false) -> Self {
        let line = shape(text, size, italic)
        let ink = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
        let pad = max(0, -ink.minX)
        let advance = CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
        return MathBox(width: pad + max(ink.maxX, advance), above: max(0, ink.maxY), below: max(0, -ink.minY)) { ctx, x, y in
            ctx.textPosition = CGPoint(x: x + pad, y: y)
            CTLineDraw(line, ctx)
        }
    }

    static func fraction(_ top: Self, _ bottom: Self, _ size: CGFloat) -> Self {
        let width = max(top.width, bottom.width) + size * 0.24
        let axis = size * 0.25
        let rule = MathBox(width: width) { ctx, x, y in
            ctx.fill(CGRect(x: x, y: y - size * 0.025, width: width, height: size * 0.05))
        }
        return group([(top, (width - top.width) / 2, axis + size * 0.16 + top.below),
                      (rule, 0, axis),
                      (bottom, (width - bottom.width) / 2, axis - size * 0.16 - bottom.above)])
    }

    func radical(_ size: CGFloat) -> Self {
        let offset = size * 0.85, top = above + size * 0.13
        return MathBox(width: width + offset + size * 0.08, above: top + 1, below: below + 1) { ctx, x, y in
            self.draw(ctx, x + offset, y)
            let low = y - self.below
            ctx.setLineWidth(max(0.7, size * 0.055))
            ctx.setLineJoin(.round)
            ctx.move(to: CGPoint(x: x + 0.05 * size, y: low + 0.31 * size))
            ctx.addLine(to: CGPoint(x: x + 0.22 * size, y: low + 0.41 * size))
            ctx.addLine(to: CGPoint(x: x + 0.4 * size, y: low))
            ctx.addLine(to: CGPoint(x: x + 0.75 * size, y: y + top))
            ctx.addLine(to: CGPoint(x: x + offset + self.width, y: y + top))
            ctx.strokePath()
        }
    }

    func scripts(upper: Self?, lower: Self?, centered: Bool, size: CGFloat) -> Self {
        let width = max(self.width, upper?.width ?? 0, lower?.width ?? 0)
        var parts: [Part] = [(self, centered ? (width - self.width) / 2 : 0, 0)]
        if let upper {
            let y = centered ? above + size * 0.18 : max(size * 0.42, above - size * 0.24)
            parts.append((upper, centered ? (width - upper.width) / 2 : self.width + size * 0.05, y + upper.below))
        }
        if let lower {
            let y = centered ? below + size * 0.18 + lower.above : max(size * 0.25, below + lower.above - size * 0.24)
            parts.append((lower, centered ? (width - lower.width) / 2 : self.width, -y))
        }
        return .group(parts)
    }

    func fenced(_ pair: String, _ size: CGFloat) -> Self {
        let center = (above - below) / 2
        let gap = size * 0.12
        func fence(_ char: Character) -> Self {
            let glyph = MathBox.text(String(char), max(size, (above + below) * 1.16))
            let scale = min(1, size * 0.55 / glyph.width)
            let dy = center - (glyph.above - glyph.below) / 2
            return MathBox(width: glyph.width * scale, above: glyph.above + dy, below: glyph.below - dy) { ctx, x, y in
                ctx.saveGState()
                ctx.translateBy(x: x, y: y + dy)
                ctx.scaleBy(x: scale, y: 1)
                glyph.draw(ctx, 0, 0)
                ctx.restoreGState()
            }
        }
        guard let first = pair.first else { return self }
        let left = fence(first)
        var parts: [Part] = [(left, 0, 0), (self, left.width + gap, 0)]
        if let last = pair.dropFirst().first { parts.append((fence(last), left.width + width + 2 * gap, 0)) }
        return .group(parts)
    }

    func boxed(_ size: CGFloat) -> Self {
        let pad = size * 0.25
        return MathBox(width: width + 2 * pad, above: above + pad, below: below + pad) { ctx, x, y in
            self.draw(ctx, x + pad, y)
            ctx.stroke(CGRect(x: x, y: y - self.below - pad, width: self.width + 2 * pad,
                              height: self.above + self.below + 2 * pad), width: size * 0.05)
        }
    }
}

/// A small TeX subset. Any unsupported command declines the entire formula.
struct MathParser {
    var input: Substring
    let display: Bool
    private var depth = 0
    private var remaining = 512
    private enum Failure: Error { case invalid }

    init(input: Substring, display: Bool) {
        self.input = input
        self.display = display
    }

    private static let symbols = [
        "alpha":"α", "beta":"β", "gamma":"γ", "delta":"δ", "epsilon":"ϵ", "varepsilon":"ε",
        "zeta":"ζ", "eta":"η", "theta":"θ", "iota":"ι", "kappa":"κ", "lambda":"λ", "mu":"μ",
        "nu":"ν", "xi":"ξ", "pi":"π", "rho":"ρ", "sigma":"σ", "tau":"τ", "upsilon":"υ",
        "phi":"ϕ", "varphi":"φ", "chi":"χ", "psi":"ψ", "omega":"ω", "Gamma":"Γ", "Delta":"Δ",
        "Theta":"Θ", "Lambda":"Λ", "Xi":"Ξ", "Pi":"Π", "Sigma":"Σ", "Phi":"Φ", "Psi":"Ψ", "Omega":"Ω",
        "cdot":"·", "times":"×", "div":"÷", "pm":"±", "mp":"∓", "le":"≤", "leq":"≤", "ge":"≥",
        "geq":"≥", "ne":"≠", "neq":"≠", "approx":"≈", "equiv":"≡", "propto":"∝", "infty":"∞",
        "partial":"∂", "nabla":"∇", "forall":"∀", "exists":"∃", "in":"∈", "notin":"∉",
        "subset":"⊂", "subseteq":"⊆", "cup":"∪", "cap":"∩", "emptyset":"∅", "to":"→",
        "rightarrow":"→", "leftarrow":"←", "Rightarrow":"⇒", "implies":"⇒", "iff":"⇔",
        "ldots":"…", "dots":"…", "cdots":"⋯", "circ":"∘", "ell":"ℓ", "langle":"⟨", "rangle":"⟩",
        "sum":"∑", "prod":"∏", "int":"∫", "oint":"∮", "vert":"|", "Vert":"‖", "|":"‖",
    ]
    private static let functions: Set<String> = [
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "ln", "log", "exp", "lim", "min", "max", "det", "gcd",
    ]

    private mutating func spaces() {
        while input.first?.isWhitespace == true { input.removeFirst() }
    }

    private mutating func take(_ token: String) -> Bool {
        guard input.hasPrefix(token) else { return false }
        input.removeFirst(token.count)
        return true
    }

    private mutating func literal() throws -> String {
        spaces()
        guard take("{"), let end = input.firstIndex(of: "}") else { throw Failure.invalid }
        let text = input[..<end]
        guard !text.isEmpty, !text.contains(where: { "{\\\n^_$%&#".contains($0) }) else { throw Failure.invalid }
        input = input[input.index(after: end)...]
        return String(text)
    }

    mutating func row(_ size: CGFloat) throws -> MathBox {
        var parts: [MathBox.Part] = []
        var x: CGFloat = 0
        spaces()
        while let c = input.first, c != "}", c != "&", !input.hasPrefix(#"\\"#), !input.hasPrefix(#"\end{"#) {
            if input.hasPrefix(#"\right"#), !input.hasPrefix(#"\rightarrow"#) { break }
            let limits = display && (input.hasPrefix(#"\sum"#) || input.hasPrefix(#"\prod"#) || input.hasPrefix(#"\lim"#))
            var base = try atom(size)
            spaces()
            var upper, lower: MathBox?
            while let mark = input.first, mark == "^" || mark == "_" {
                input.removeFirst()
                let script = try atom(max(7, size * 0.7))
                if mark == "^", upper == nil { upper = script }
                else if mark == "_", lower == nil { lower = script }
                else { throw Failure.invalid }
                spaces()
            }
            if upper != nil || lower != nil {
                base = base.scripts(upper: upper, lower: lower, centered: limits, size: size)
            }
            parts.append((base, x, 0))
            x += base.width
            guard x >= 0 else { throw Failure.invalid }
            if limits || (lower != nil && upper != nil) { x += size * 0.18 }
        }
        guard !parts.isEmpty else { throw Failure.invalid }
        return .group(parts)
    }

    private mutating func atom(_ size: CGFloat) throws -> MathBox {
        spaces()
        guard depth < 24, remaining > 0, let c = input.popFirst(), !"}^_&#$%".contains(c) else { throw Failure.invalid }
        remaining -= 1
        depth += 1
        defer { depth -= 1 }
        if c == "{" {
            let box = try row(size)
            guard take("}") else { throw Failure.invalid }
            return box
        }

        var symbol = c == "-" ? "−" : String(c)
        if c == "\\" {
            guard let first = input.first else { throw Failure.invalid }
            let name = first.isLetter ? String(input.prefix(while: \.isLetter)) : String(first)
            input.removeFirst(name.count)
            switch name {
            case "frac", "dfrac", "tfrac":
                let child = name == "dfrac" || (display && name == "frac" && depth == 1) ? size : max(7, size * 0.77)
                let top = try atom(child)
                return try .fraction(top, atom(child), size)
            case "sqrt":
                spaces()
                guard input.first != "[" else { throw Failure.invalid }
                return try atom(size).radical(size)
            case "boxed": return try atom(size).boxed(size)
            case "left":
                let left = try delimiter()
                let inner = try row(size)
                guard take(#"\right"#) else { throw Failure.invalid }
                return try inner.fenced(left + delimiter(), size)
            case "text", "mathrm", "operatorname": return try .text(literal(), size)
            case "begin": return try environment(size)
            case "quad": return MathBox(width: size)
            case "qquad": return MathBox(width: size * 2)
            case ",", ":", ";", " ": return MathBox(width: size * 0.18)
            case "!": return MathBox(width: -size * 0.16)
            case "{", "}", "%", "#", "$", "_", "&": symbol = name
            default:
                if Self.functions.contains(name) { return .text(name + " ", size) }
                guard let value = Self.symbols[name] else { throw Failure.invalid }
                symbol = value
            }
        }
        if "∑∏∫∮".contains(symbol) {
            let op = MathBox.text(symbol, size * (display ? 1.8 : 1.2))
            return .group([(op, 0, size * 0.25 - (op.above - op.below) / 2)])
        }
        if "=<>≤≥≠≈≡∝∈∉⊂⊆→←⇒⇔".contains(symbol) { return .text(" " + symbol + " ", size) }
        if "+−±∓×÷·∪∩".contains(symbol) { return .text(" " + symbol + " ", size) }
        return .text(symbol, size, italic: symbol.first?.isLowercase == true || c.isUppercase)
    }

    private mutating func delimiter() throws -> String {
        spaces()
        if take(#"\{"#) { return "{" }
        if take(#"\}"#) { return "}" }
        guard let c = input.popFirst(), "()[]|".contains(c) else { throw Failure.invalid }
        return String(c)
    }

    private mutating func environment(_ size: CGFloat) throws -> MathBox {
        let name = try literal()
        guard LaTeXSegmenter.displayEnvironments.contains(name), name != "array" else { throw Failure.invalid }
        var rows: [[MathBox]] = []
        var widths: [CGFloat] = []
        repeat {
            var cells: [MathBox] = []
            repeat {
                let cell = try row(size)
                if widths.count == cells.count { widths.append(0) }
                widths[cells.count] = max(widths[cells.count], cell.width)
                cells.append(cell)
            } while take("&")
            rows.append(cells)
        } while take(#"\\"#)
        guard take(#"\end{"# + name + "}") else { throw Failure.invalid }

        let aligned = name.hasPrefix("align") || name == "split"
        var parts: [MathBox.Part] = []
        var y: CGFloat = 0
        for cells in rows {
            var x: CGFloat = 0
            y -= cells.map(\.above).max() ?? 0
            for (i, cell) in cells.enumerated() {
                let offset = aligned ? (i.isMultiple(of: 2) ? widths[i] - cell.width : 0) : (widths[i] - cell.width) / 2
                parts.append((cell, x + offset, y))
                x += widths[i] + (aligned ? 0 : size)
            }
            y -= (cells.map(\.below).max() ?? 0) + size * 0.38
        }
        let grid = MathBox.group(parts)
        let axis = size * 0.25
        let fences = ["pmatrix":"()", "bmatrix":"[]", "vmatrix":"||", "Vmatrix":"‖‖", "cases":"{"]
        return MathBox.group([(grid, 0, axis + grid.below / 2)]).fenced(fences[name] ?? "", size)
    }
}
