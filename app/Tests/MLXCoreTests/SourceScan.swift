import Foundation
import XCTest

/// Shared machinery for the source-scan guards.
///
/// Every scan in this target has the same first problem: the thing it greps for
/// is also the thing the code COMMENTS about. `DialogDefaultActionTests` tripped
/// over a comment in the old sandbox window that discussed `.alert(`; the Escape
/// guard counted a doc comment explaining why there are only two
/// `.keyboardShortcut(.cancelAction)` claims as a third claim. One stripper, so
/// the next scan starts from code.
enum SourceScan {

    /// Replace comments with spaces, leaving string literals — and every
    /// offset — intact.
    ///
    /// Two Swift constructs it deliberately does not model, because nothing in
    /// this target uses them near a scanned needle: NESTED block comments
    /// (`/* /* */ */` — legal Swift, and this ends the outer one at the first
    /// `*/`) and multi-line `"""` literals (each `"` flips the string state, so
    /// a delimiter's three quotes leave it flipped). If a scan ever starts
    /// failing for a reason that has nothing to do with what it checks, look
    /// here first.
    static func strippingComments(_ source: String) -> String {
        var bytes = Array(source.utf8)
        let n = bytes.count
        var i = 0
        var inString = false, inLine = false, inBlock = false
        let quote: UInt8 = 0x22
        let slash: UInt8 = 0x2F
        let star: UInt8 = 0x2A
        let backslash: UInt8 = 0x5C
        let newline: UInt8 = 0x0A
        let space: UInt8 = 0x20
        while i < n {
            let c = bytes[i]
            let next: UInt8 = i + 1 < n ? bytes[i + 1] : 0
            if inLine {
                if c == newline { inLine = false } else { bytes[i] = space }
            } else if inBlock {
                if c == star && next == slash {
                    inBlock = false
                    bytes[i] = space
                    bytes[i + 1] = space
                    i += 2
                    continue
                }
                if c != newline { bytes[i] = space }
            } else if inString {
                if c == backslash && i + 1 < n { i += 2; continue }
                if c == quote { inString = false }
            } else if c == slash && next == slash {
                inLine = true
                bytes[i] = space
                bytes[i + 1] = space
                i += 2
                continue
            } else if c == slash && next == star {
                inBlock = true
                bytes[i] = space
                bytes[i + 1] = space
                i += 2
                continue
            } else if c == quote {
                inString = true
            }
            i += 1
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// How many times `needle` occurs.
    static func count(_ needle: String, in source: String) -> Int {
        source.components(separatedBy: needle).count - 1
    }

    /// From `marker` to the end of the declaration it opens — the first line
    /// that closes at a method's own indentation.
    ///
    /// Use this rather than `prefix(n)` on the remainder: `strippingComments`
    /// preserves every OFFSET (it blanks comment characters rather than
    /// removing them), so a fixed character window shrinks as soon as someone
    /// writes a long explanation inside the function, and the scan starts
    /// failing for a reason that has nothing to do with what it checks.
    /// Returns the rest of the file when no close is found, which keeps a
    /// mis-anchored scan loud rather than vacuous.
    static func declarationBody(from marker: String, in source: String) -> String? {
        guard let start = source.range(of: marker) else { return nil }
        let rest = String(source[start.lowerBound...])
        guard let end = rest.range(of: "\n    }\n") else { return rest }
        return String(rest[..<end.upperBound])
    }

    /// A file under `app/Sources/MLXServe`, comments stripped. `file` is the
    /// path relative to that root.
    ///
    /// An unreadable path FAILS rather than returning empty. A scan whose
    /// source is `""` still passes every "this needle appears zero times"
    /// assertion — so a renamed or moved file would turn a guard into a
    /// permanent green tick, which is the one failure mode a source scan
    /// cannot afford (same reason `declarationBody` returns the rest of the
    /// file instead of nothing when it finds no close).
    static func source(_ file: String, from testFilePath: String,
                       line: UInt = #line) -> String {
        let url = URL(fileURLWithPath: testFilePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/\(file)")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            XCTFail("source scan could not read \(file) at \(url.path) — the file "
                    + "moved or was renamed, and an empty source passes every "
                    + "zero-count assertion silently", line: line)
            return ""
        }
        return strippingComments(text)
    }
}
