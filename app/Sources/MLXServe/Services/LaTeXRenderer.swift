import AppKit
import CoreText

extension NSAttributedString.Key {
    /// Exact model output represented by an inline math attachment.
    static let mlxLaTeXSource = NSAttributedString.Key("com.dalcu.mlx-core.latex-source")
}

enum LaTeXTheme: String, Sendable {
    case light, dark
}

final class LaTeXRenderer {
    let image: NSImage
    let descent: CGFloat

    private init(image: NSImage, descent: CGFloat) {
        self.image = image
        self.descent = descent
    }

    // A growing prose run misses the Markdown cache on each token.
    private static let cache: NSCache<NSString, LaTeXRenderer> = {
        let cache = NSCache<NSString, LaTeXRenderer>()
        cache.countLimit = 128
        cache.totalCostLimit = 4 * 1024 * 1024
        return cache
    }()

    static func render(_ latex: String, theme: LaTeXTheme, fontSize: CGFloat, display: Bool) -> LaTeXRenderer? {
        guard (1...128).contains(fontSize), latex.utf8.count <= 4096 else { return nil }
        let key = "\(theme.rawValue):\(fontSize):\(display):\(latex)" as NSString
        if let hit = cache.object(forKey: key) { return hit }

        var parser = MathParser(input: latex[...], display: display)
        guard let box = try? parser.row(fontSize), parser.input.isEmpty else { return nil }
        guard box.width > 0, box.above + box.below > 0 else { return nil }
        let width = ceil(box.width) + 2
        let descent = ceil(box.below) + 1
        let height = ceil(box.above) + descent + 1
        guard width <= (display ? 8192 : 2048), height <= (display ? 4096 : 512),
              width * height <= 262144,
              let ctx = CGContext(data: nil, width: Int(width * 2), height: Int(height * 2),
                                  bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.scaleBy(x: 2, y: 2)
        let color = CGColor(gray: theme == .dark ? 1 : 0, alpha: 1)
        ctx.setFillColor(color)
        ctx.setStrokeColor(color)
        box.draw(ctx, 1, descent)
        guard let bitmap = ctx.makeImage() else { return nil }
        let image = NSImage(cgImage: bitmap, size: NSSize(width: width, height: height))
        image.accessibilityDescription = "LaTeX: \(latex)"
        let result = LaTeXRenderer(image: image, descent: descent)
        cache.setObject(result, forKey: key, cost: bitmap.bytesPerRow * bitmap.height)
        return result
    }
}

enum InlineLaTeXRenderer {
    static func attributedAttachment(
        latex: String, raw: String, theme: LaTeXTheme, fontSize: CGFloat = ChatMetrics.transcriptFontSize
    ) -> NSAttributedString? {
        guard let math = LaTeXRenderer.render(latex, theme: theme, fontSize: fontSize, display: false) else { return nil }
        let attachment = NSTextAttachment()
        attachment.image = math.image
        attachment.bounds = NSRect(origin: CGPoint(x: 0, y: -math.descent), size: math.image.size)
        let result = NSMutableAttributedString(attachment: attachment)
        result.addAttribute(.mlxLaTeXSource, value: raw, range: NSRange(location: 0, length: result.length))
        return result
    }
}

enum LaTeXCopyText {
    static func string(
        from attributed: NSAttributedString,
        range requestedRange: NSRange? = nil
    ) -> String {
        let available = NSRange(location: 0, length: attributed.length)
        let selectedRange = requestedRange.map { NSIntersectionRange($0, available) } ?? available
        guard selectedRange.length > 0 else { return "" }

        let selected = attributed.attributedSubstring(from: selectedRange)
        let output = NSMutableString(string: selected.string)
        var replacements: [(NSRange, String)] = []
        selected.enumerateAttribute(
            .mlxLaTeXSource,
            in: NSRange(location: 0, length: selected.length)
        ) { value, range, _ in
            if let raw = value as? String {
                replacements.append((range, raw))
            }
        }
        for (range, raw) in replacements.reversed() {
            output.replaceCharacters(in: range, with: raw)
        }
        return output as String
    }
}
