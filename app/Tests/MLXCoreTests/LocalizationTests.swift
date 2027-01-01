import XCTest
@testable import MLXCore

/// The zh-Hans catalog and the lookups it feeds.
///
/// The catalog is read from the source tree (`#filePath`) rather than the test
/// bundle: SwiftPM excludes `Sources/MLXServe/Resources`, which `app/build.sh`
/// copies into the app bundle's `Contents/Resources` — the same place
/// `Bundle.main` (and therefore SwiftUI's own literal lookup) reads it from.
final class LocalizationTests: XCTestCase {

    private static let catalogURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // MLXCoreTests
        .deletingLastPathComponent()   // Tests
        .deletingLastPathComponent()   // app
        .appendingPathComponent("Sources/MLXServe/Resources/zh-Hans.lproj/Localizable.strings")

    private static let specifier = try! NSRegularExpression(
        pattern: #"%(?:\d+\$)?[-+ #0]*\d*(?:\.\d+)?(?:ll|l|h|hh|z|t|q)?[dioufFeEgGxXcs@p%]"#)

    private func catalog() throws -> [(key: String, value: String)] {
        let text = try String(contentsOf: Self.catalogURL, encoding: .utf8)
        return text.split(separator: "\n").compactMap { line -> (String, String)? in
            let line = line.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("\""), let (key, rest) = Self.takeQuoted(line.dropFirst()) else { return nil }
            let tail = rest.trimmingCharacters(in: .whitespaces)
            guard tail.hasPrefix("=") else { return nil }
            let afterEquals = tail.dropFirst().trimmingCharacters(in: .whitespaces)
            guard afterEquals.hasPrefix("\""), let (value, _) = Self.takeQuoted(afterEquals.dropFirst()) else { return nil }
            return (key, value)
        }
    }

    /// Reads one `"…"` literal, honouring backslash escapes, and returns it with the remainder.
    private static func takeQuoted(_ text: Substring) -> (String, Substring)? {
        var out = "", escaped = false
        var index = text.startIndex
        while index < text.endIndex {
            let ch = text[index]
            if escaped {
                switch ch {
                case "n": out.append("\n")
                case "t": out.append("\t")
                case "\\", "\"": out.append(ch)
                default: out.append("\\"); out.append(ch)
                }
                escaped = false
            } else if ch == "\\" {
                escaped = true
            } else if ch == "\"" {
                return (out, text[text.index(after: index)...])
            } else {
                out.append(ch)
            }
            index = text.index(after: index)
        }
        return nil
    }

    func testVoiceAndInterfaceCopyInBothCatalogs() throws {
        let decision = QuickLauncherLogic.submitDecision(text: "Hi", serverRunning: false, composer: .idle)
        guard case let .blocked(reason) = decision else { return XCTFail("Expected offline notice") }
        let keys = ["Terminal Clipboard", "Transcription model", "Voice chat silence", "%.1f s",
                    "How long hands-free voice chat waits after you stop speaking before sending your turn.",
                    "Let programs in a terminal set your clipboard (OSC 52, e.g. a yank over ssh). Off keeps anything printed in a pane — a sandbox guest's output included — from replacing it.",
                    reason, ServerOptions.TranscribeEngine.combo.label, HotKeyDisplay.keySymbol(49),
                    "Key %u"]
        let resources = Self.catalogURL.deletingLastPathComponent().deletingLastPathComponent()
        for lang in ["zh-Hans", "ko"] {
            let data = try Data(contentsOf: resources.appendingPathComponent("\(lang).lproj/Localizable.strings"))
            let entries = try XCTUnwrap(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String])
            for key in keys {
                XCTAssertNotNil(entries[key], "\(lang): \(key)")
            }
        }
    }

    func testDictationCopyInBothCatalogs() throws {
        let keys = [VoicePreflight.shortMessage(for: .microphoneDenied), "Change shortcut…",
                    "System dictation", "Dictation shortcut", "Choose a shortcut to dictate in any app.",
                    "Recording mode", "Hold to talk", "Toggle recording", "Refine dictation", "Editing instructions",
                    "Preparing microphone…", "Listening…", "Transcribing…", "Refining…", "Insert unavailable",
                    "No speech detected", "No transcript returned", "Microphone in use", "Secure input is active",
                    "Start the server first", "Shortcut unavailable", "%@ was not enabled (%@). %@"]
        let resources = Self.catalogURL.deletingLastPathComponent().deletingLastPathComponent()
        for lang in ["zh-Hans", "ko"] {
            let data = try Data(contentsOf: resources.appendingPathComponent("\(lang).lproj/Localizable.strings"))
            let entries = try XCTUnwrap(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String])
            for key in keys {
                XCTAssertNotNil(entries[key], "\(lang): \(key)")
            }
            let launcher = try XCTUnwrap(entries["Quick Launcher"])
            XCTAssertTrue(entries["Already assigned to Quick Launcher."]?.contains(launcher) == true, lang)
        }
    }

    func testCatalogParsesAndEveryEntryHasText() throws {
        let entries = try catalog()
        XCTAssertGreaterThan(entries.count, 500, "the zh-Hans catalog looks truncated")
        for (key, value) in entries {
            XCTAssertFalse(key.isEmpty, "empty key")
            XCTAssertFalse(value.trimmingCharacters(in: .whitespaces).isEmpty, "empty translation for \(key)")
            XCTAssertNotEqual(key, value, "\(key) is listed but not translated")
        }
    }

    func testCatalogIsChinese() throws {
        let entries = try catalog()
        let withoutCJK = entries.filter { entry in
            !entry.value.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
        }
        // Model-variant labels ("Gemma 4 E2B (4-bit)") and "API key" stay
        // Latin by design; anything else without Chinese is a leftover.
        XCTAssertLessThanOrEqual(withoutCJK.count, 25,
                                 "untranslated: \(withoutCJK.map(\.key).prefix(12))")
    }

    func testPlaceholdersSurviveTranslation() throws {
        for (key, value) in try catalog() {
            let keySpecs = Self.specs(key), valueSpecs = Self.specs(value)
            for spec in valueSpecs {
                XCTAssertTrue(keySpecs.contains(spec),
                              "\(key) → \(value): translation adds \(spec)")
            }
            XCTAssertLessThanOrEqual(valueSpecs.count, keySpecs.count,
                                     "\(key) → \(value): more placeholders than the source string")
        }
    }

    func testChineseModelBrowserFooter() throws {
        let bundle = try XCTUnwrap(Bundle(path: Self.catalogURL.deletingLastPathComponent().path))
        let space = bundle.localizedString(forKey: "%@ available", value: nil, table: nil)
        XCTAssertEqual(String(format: space, "5.54 TB"), "可用空间 5.54 TB")
        for (count, key) in [(1, "%lld model on disk"), (22, "%lld models on disk")] {
            let format = bundle.localizedString(forKey: key, value: nil, table: nil)
            XCTAssertEqual(String(format: format, Int64(count)), "\(count) 个本地模型")
        }
    }

    /// The file is a working table: resolving it through a bundle returns the
    /// same strings the catalog declares, escapes and all.
    ///
    /// A catalog that fails to parse resolves every key to itself, so the
    /// lookup is asserted for every entry and never excused: `value: nil`
    /// makes a miss return the key, which this compares against the entry.
    func testCatalogResolvesThroughBundle() throws {
        let bundle = try XCTUnwrap(Bundle(path: Self.catalogURL.deletingLastPathComponent().path),
                                   "zh-Hans.lproj does not load as a bundle")
        for (key, value) in try catalog() {
            XCTAssertEqual(bundle.localizedString(forKey: key, value: nil, table: nil), value,
                           "bundle lookup disagrees with the catalog for \(key)")
        }
    }

    func testUnknownKeysAndFormattingFallBackToEnglish() {
        XCTAssertEqual(L10n.text("Not a key in any catalog"), "Not a key in any catalog")
        XCTAssertEqual(L10n.text("orientation.landscape", fallback: "Landscape"), "Landscape")
        XCTAssertEqual(L10n.format("Download %@ (%lld MB)", "flux", 512), "Download flux (512 MB)")
    }

    // MARK: - Lookup plumbing

    /// Every Swift file under `Sources`, by name and text (cached once per test run).
    private static let cachedSourceFiles: [(name: String, text: String)] = {
        let root = catalogURL
            .deletingLastPathComponent()  // zh-Hans.lproj
            .deletingLastPathComponent()  // Resources
            .deletingLastPathComponent()  // MLXServe
            .deletingLastPathComponent()  // Sources
        let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)!
        return walker.compactMap { element in
            guard let url = element as? URL, url.pathExtension == "swift",
                  let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
            return (url.lastPathComponent, text)
        }
    }()

    private static func sourceFiles() throws -> [(name: String, text: String)] {
        cachedSourceFiles
    }

    private static let cachedCallIndices: [(name: String, index: [String: [String]])] = {
        cachedSourceFiles.map { (name: $0.name, index: callIndex(in: $0.text)) }
    }()

    /// Every call in one file, keyed by callee: `row(` → "row", `L10n.text(` →
    /// "L10n.text". Argument text keeps balanced parens, so a nested call cannot
    /// truncate the scan, and identifier boundaries are honoured — `row(` never
    /// matches `someRow(`. Built once per file: scanning per helper is what made
    /// this test take 18 seconds.
    private static func callIndex(in text: String) -> [String: [String]] {
        let bytes = Array(text.utf8)
        let n = bytes.count
        var index: [String: [String]] = [:]
        var cursor = 0
        func isIdentStart(_ b: UInt8) -> Bool {
            (b >= 0x41 && b <= 0x5A) || (b >= 0x61 && b <= 0x7A) || b == 0x5F
        }
        func isIdentCont(_ b: UInt8) -> Bool {
            isIdentStart(b) || (b >= 0x30 && b <= 0x39)
        }
        while cursor < n {
            guard isIdentStart(bytes[cursor]) else {
                cursor += 1
                continue
            }
            var end = cursor + 1
            while end < n {
                let b = bytes[end]
                if isIdentCont(b) {
                    end += 1
                } else if b == 0x2E && end + 1 < n && isIdentStart(bytes[end + 1]) {
                    end += 1
                } else {
                    break
                }
            }
            guard end < n, bytes[end] == 0x28 else {
                cursor = end
                continue
            }
            var depth = 0
            var close = end
            while close < n {
                let b = bytes[close]
                if b == 0x28 { depth += 1 }
                else if b == 0x29 {
                    depth -= 1
                    if depth == 0 { break }
                }
                close += 1
            }
            if close < n {
                let name = String(decoding: bytes[cursor..<end], as: UTF8.self)
                let args = String(decoding: bytes[(end + 1)..<close], as: UTF8.self)
                index[name, default: []].append(args)
            }
            // Keep walking INSIDE the argument list: most L10n calls are nested
            // in Text(...)/Label(...) and would otherwise be skipped.
            cursor = end + 1
        }
        return index
    }

    /// `_ title: String` → `("_", "title")`; `label: String = ""` → `("label", "label")`.
    private static func parameters(_ signature: String) -> [(label: String, parameter: String)] {
        var parts: [String] = []
        var depth = 0
        var current = ""
        for character in signature {
            switch character {
            case "(", "<", "[":
                depth += 1
                current.append(character)
            case ")", ">", "]":
                depth -= 1
                current.append(character)
            case "," where depth == 0:
                parts.append(current)
                current = ""
            default:
                current.append(character)
            }
        }
        parts.append(current)
        return parts.compactMap { part in
            guard let colon = part.firstIndex(of: ":") else { return nil }
            let tokens = part[..<colon].split(separator: " ").map(String.init)
            guard let first = tokens.first else { return nil }
            return (first, tokens.count > 1 ? tokens[tokens.count - 1] : first)
        }
    }

    /// Helpers whose body looks one of their parameters up in the catalog:
    /// the function name, that parameter, and the external label call sites use.
    ///
    /// `field<Content: View>(_ title: String, …)` looks `title` up like any
    /// other helper, so the generic clause is optional here.
    private static func lookupHelpers(
        in files: [(name: String, text: String)]
    ) -> [(name: String, label: String)] {
        let lookup = try! NSRegularExpression(
            pattern: #"L10n\.(?:text|format)\(\s*([A-Za-z_]\w*)\s*[,)]"#)
        let definition = try! NSRegularExpression(
            pattern: #"func\s+(\w+)\s*(?:<[^>]*>)?\s*\(([^)]*)\)"#)
        var seen = Set<String>()
        var out: [(String, String)] = []
        for file in files {
            let ns = file.text as NSString
            for match in lookup.matches(in: file.text, range: NSRange(location: 0, length: ns.length)) {
                let parameter = ns.substring(with: match.range(at: 1))
                let before = NSRange(location: 0, length: match.range.location)
                guard let definition = definition.matches(in: file.text, range: before).last else { continue }
                let name = ns.substring(with: definition.range(at: 1))
                let signature = ns.substring(with: definition.range(at: 2))
                for (label, candidate) in parameters(signature) where candidate == parameter {
                    if seen.insert("\(name)(\(parameter))").inserted {
                        out.append((name, label))
                    }
                }
            }
        }
        return out
    }

    /// The literal passed as `label` — or positionally when the parameter is
    /// unlabelled — inside one call's argument text.
    private static func literalArgument(_ arguments: String, label: String) -> String? {
        if label == "_" {
            let trimmed = arguments.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("\"") else { return nil }
            return takeQuoted(trimmed.dropFirst()).map(\.0)
        }
        let pattern = try! NSRegularExpression(
            pattern: #"\b\#(NSRegularExpression.escapedPattern(for: label)):\s*\""#)
        let ns = arguments as NSString
        guard let match = pattern.firstMatch(in: arguments, range: NSRange(location: 0, length: ns.length))
        else { return nil }
        let rest = arguments[Range(match.range, in: arguments)!.upperBound...]
        return takeQuoted(rest).map(\.0)
    }

    // MARK: - Lookup guards

    /// A key has to be *written* at the call site: a literal, an expression that
    /// carries one, a plain member path (a runtime label the catalog may name),
    /// or an allow-listed producer. Anything else — a formatted number, a
    /// duration, a size, a path assembled from parts — is a value the table can
    /// never hold, so the lookup is dead work. Checking transform spellings
    /// alone is what let `state?.percentFormatted ?? ""` through: nothing there
    /// is uppercased, wrapped or formatted, it simply cannot be a key.
    func testEveryLookupArgumentCanBeAKey() throws {
        var calls = 0
        var offenders: [String] = []
        for file in Self.cachedCallIndices {
            for arguments in (file.index["L10n.text"] ?? []) + (file.index["L10n.format"] ?? []) {
                calls += 1
                let key = Self.firstArgument(arguments)
                if Self.looksLikeValue(key) {
                    offenders.append("\(file.name): L10n(\(key.trimmingCharacters(in: .whitespacesAndNewlines)))")
                }
            }
        }
        XCTAssertGreaterThan(calls, 200, "the scan stopped matching L10n call sites")
        XCTAssertTrue(offenders.isEmpty,
                      "lookup arguments that can never be a key:\n\(offenders.joined(separator: "\n"))")
    }

    /// The first argument of a call, split at a top-level comma and honouring
    /// string literals, so a comma inside copy does not truncate it.
    private static func firstArgument(_ arguments: String) -> String {
        let characters = Array(arguments)
        var depth = 0
        var index = 0
        while index < characters.count {
            let character = characters[index]
            if character == "\"" {
                var cursor = index + 1
                while cursor < characters.count, characters[cursor] != "\"" {
                    cursor += characters[cursor] == "\\" ? 2 : 1
                }
                index = cursor
            } else if "([{".contains(character) {
                depth += 1
            } else if ")]}".contains(character) {
                depth -= 1
            } else if character == ",", depth == 0 {
                return String(characters[0..<index])
            }
            index += 1
        }
        return arguments
    }

    private static func looksLikeValue(_ key: String) -> Bool {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        // A transformed value can never be a key, whatever else it contains.
        for transform in ["String(", ".uppercased(", ".lowercased(", ".capitalized", ".formatted("]
        where trimmed.contains(transform) { return true }
        if isLiteral(trimmed) || isPlainPath(trimmed) || containsLiteral(trimmed) { return false }
        return !labelProducers.contains { trimmed.contains($0) }
    }

    /// `"…"` with something in it and no interpolation.
    private static func isLiteral(_ text: String) -> Bool {
        guard text.hasPrefix("\"") else { return false }
        guard let (body, _) = takeQuoted(text.dropFirst()) else { return false }
        return !body.isEmpty && !body.contains("\\(")
    }

    /// `title`, `m.lanDisplayName`, `state?.percentFormatted`.
    private static func isPlainPath(_ text: String) -> Bool {
        let allowed = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.? ")
        return !text.isEmpty && text.allSatisfy { allowed.contains($0) } && !text.contains("??")
    }

    /// `copied ? "Copied" : "Copy"` — a literal spelling the value out.
    private static func containsLiteral(_ text: String) -> Bool {
        var rest = Substring(text)
        while let quote = rest.firstIndex(of: "\"") {
            guard let (body, remainder) = takeQuoted(rest[rest.index(after: quote)...]) else { break }
            if !body.isEmpty && !body.contains("\\(") { return true }
            rest = remainder
        }
        return false
    }

    /// Producers whose branches do yield catalog keys — model and variant
    /// labels, tool names, preflight copy, status lines. Adding an entry needs
    /// the same evidence as adding a key: a branch that resolves in the table.
    private static let labelProducers = [
        "actionLabel", "actionTitle", "buttonLabel", "caption",
        "defect?.explanation", "detail", "displayName",
        "engineExplainer", "label", "lead", "modeLabel", "modelPickerLabel", "placeholder", "pretty",
        "run.summary ?? run.status.label", "shortMessage", "startupModelLabel", "statusLine", "title",
    ]

    /// Every string literal that reaches an `L10n` lookup through a helper
    /// parameter has to exist in the catalog. Scoped to one helper in one file
    /// it missed `sectionLabel` in another — this walks the helpers out of the
    /// sources instead of a hand-written list.
    ///
    /// An *interpolated* literal is checked the same way, and can never pass:
    /// the helper looks its parameter up in the table, so a caller that builds
    /// the sentence first (`fileChip(detail: "PDF · \(count) chars")`) hands the
    /// lookup a finished string no key can match. The format has to run at the
    /// producer (`L10n.format`) and the helper render the resolved text — that
    /// is the defect this arm of the test exists to catch.
    ///
    /// `latinLabels` are values that are deliberately rendered in Latin — HTTP
    /// verbs, sampling symbols and the two statistical headers the rung table
    /// shares with its own "n = sessions behind each row" footnote, where the
    /// lookup falls through to the literal by design.
    func testEveryLiteralReachingALookupHelperIsTranslated() throws {
        let files = try Self.sourceFiles()
        let calls = Self.cachedCallIndices
        let keys = Set(try catalog().map(\.key))
        let latinLabels: Set<String> = ["BASE", "Top-p", "TTFT", "n"]
        var sites = 0
        var missing: [String] = []
        for helper in Self.lookupHelpers(in: files) {
            for file in calls {
                for arguments in file.index[helper.name] ?? [] {
                    guard let literal = Self.literalArgument(arguments, label: helper.label) else { continue }
                    sites += 1
                    if latinLabels.contains(literal) || keys.contains(literal) { continue }
                    missing.append("\(file.name): \"\(literal)\" reaching \(helper.name)")
                }
            }
        }
        XCTAssertGreaterThan(sites, 30, "the scan stopped finding literal call sites")
        XCTAssertTrue(missing.isEmpty,
                      "literals reaching a lookup with no catalog entry:\n\(missing.joined(separator: "\n"))")
    }

    // MARK: - Producer coverage

    /// `LocalizationTests` walks the call sites; the tests below walk the
    /// VALUES. A producer whose result a view renders verbatim — or hands to a
    /// lookup as a whole — has to emit a string the catalog keys on, and the
    /// only way to see that from here is to ask the producer.
    ///
    /// `L10n` resolves through `Bundle.main`, which carries no catalog in a
    /// test bundle, so a producer that formats correctly comes back as the
    /// English template with its values substituted. Putting each value back as
    /// its placeholder recovers exactly the key the catalog has to hold.

    /// Notation, not copy: protocol names, units and the two statistical
    /// headers the rung table shares with its own "n = sessions behind each
    /// row" footnote. Everything else a Chinese interface shows has an entry.
    private static let latinNotation: Set<String> = [
        "ds4", "llama.cpp", "MTP", "PLD", "DFlash", "KV 8-bit", "KV 4-bit",
        "TTFT", "n",
    ]

    /// The keys a produced value can stand for: the value itself, the same
    /// string with each number put back as `%lld`, and both with the caller's
    /// text values put back as their placeholders.
    private static func candidates(_ produced: String,
                                   _ values: [(value: String, spec: String)] = []) -> [String] {
        let ordered = values.sorted { $0.value.count > $1.value.count }
        func substitute(_ text: String) -> String {
            ordered.reduce(text) { $0.replacingOccurrences(of: $1.value, with: $1.spec) }
        }
        let digits = numberPlaceholders(produced)
        return [produced, digits, substitute(produced), substitute(digits)]
    }

    /// `"ctx 48K"` → `"ctx %lldK"`: the template keeps everything but the value.
    private static func numberPlaceholders(_ text: String) -> String {
        var out = "", index = text.startIndex
        while index < text.endIndex {
            if text[index].isNumber {
                while index < text.endIndex, text[index].isNumber { index = text.index(after: index) }
                out += "%lld"
            } else {
                out.append(text[index])
                index = text.index(after: index)
            }
        }
        return out
    }

    private func assertResolves(_ produced: String, _ label: String,
                                values: [(value: String, spec: String)] = [],
                                keys: Set<String>,
                                file: StaticString = #filePath, line: UInt = #line) {
        guard !Self.latinNotation.contains(produced) else { return }
        let found = Self.candidates(produced, values)
        XCTAssertTrue(found.contains { keys.contains($0) },
                      "\(label): \"\(produced)\" matches no catalog key (tried \(found))",
                      file: file, line: line)
    }

    /// The benchmark window's own chrome: the pane picker, the rung table's
    /// headers, the detail sheet's settings row and the summary chips — every
    /// one of them was rendered by a `Text(String)` overload that never looked
    /// anything up.
    func testBenchmarkWindowValuesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))

        // Headers are uppercased AFTER the lookup, so the key is the source
        // spelling; `TTFT` and `n` are notation and stay Latin.
        let headers = ["Rung", "Prompt", "Prefill", "Decode", "Max", "Max decode", "TTFT", "Ctx", "n"]

        // One dictionary per chip branch, including the ds4 / llama.cpp
        // engines and the two drafter spellings.
        let chipSettings: [[String: String]] = [
            ["engine": "mlx", "kv_quant": "off"],
            ["engine": "mlx", "kv_quant": "8", "decode_attn_quant": "true",
             "pld_default_on": "true", "mtp_default_on": "false",
             "drafter": "dflash", "n_ctx": "49152"],
            ["engine": "mlx", "kv_quant": "4", "mtp_default_on": "true", "drafter": "eagle"],
            ["engine": "ds4", "kv_quant": "8", "mtp_default_on": "true"],
            ["engine": "llama", "kv_quant": "4", "mtp_default_on": "true"],
        ]

        let values = BenchmarkView.Pane.allCases.map(\.rawValue)
            + headers
            + BenchmarkSettings.labels.map(\.label)
            + chipSettings.flatMap(BenchmarkSettings.summaryChips)
        for value in values {
            assertResolves(value, "benchmark window", keys: keys)
        }
    }

    /// The run's status line: the view renders it verbatim, so the sentences
    /// that interpolate format at the producer. `.failed` carries the server's
    /// own words and is deliberately left alone.
    func testBenchmarkPhaseCopyResolvesInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        typealias Phase = BenchmarkRunner.Phase
        // Values that cannot appear inside the sentence's own words.
        let phases: [Phase] = [
            .idle, .calibrating, .warmup(rung: "RUNG"),
            .running(rung: "RUNG", run: 21, of: 37), .drift(run: 21, of: 37),
            .stopping, .cancelled, .done,
        ]
        for phase in phases {
            assertResolves(phase.localizedText, "\(phase)", values: [("RUNG", "%@")], keys: keys)
        }
    }

    /// The machine cell and the drift cell: both are rendered verbatim, so both
    /// producers resolve their copy (the chip can be the word "Unknown").
    func testBenchmarkHardwareAndDriftResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))

        let machine = BenchmarkHardware(chip: "Chip", gpuCores: 42, ramGB: 64,
                                        osVersion: "27.0", onBattery: false)
        assertResolves(machine.displayName, "displayName", values: [("Chip", "%@")], keys: keys)
        XCTAssertTrue(keys.contains(BenchmarkHardware.unknown.chip),
                      "\"\(BenchmarkHardware.unknown.chip)\" is what the unknown machine renders")

        // `.unknown` never reaches the grid — it only picks the colour — so the
        // three verdicts `summary` can print are the ones that need an entry.
        for verdict: BenchmarkDrift.Verdict in [.steady, .degraded, .improved] {
            XCTAssertTrue(keys.contains(verdict.rawValue),
                          "drift verdict \"\(verdict.rawValue)\" has no catalog entry")
        }
        assertResolves(BenchmarkDrift.summary(first: nil, last: nil, percent: nil),
                       "drift summary (not measured)", keys: keys)
        // The formatted sentence escapes its literal percent sign (`%%`), which
        // a produced value cannot show, so the format is checked as spelled.
        XCTAssertTrue(keys.contains("%.1f → %.1f tok/s (%@%.1f%%, %@)"),
                      "the drift summary's format has no catalog entry")
    }

    /// The music pane's dropdowns are producer tables: the BPM anchors, the
    /// vocal languages, the key moods and the built-in starter titles.
    func testMusicProducerTablesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))

        for value in MusicOptions.bpms.map(\.label) + MusicOptions.languages.map(\.label) {
            assertResolves(value, "music dropdown", keys: keys)
        }

        // `keyLabel` formats the association onto the musical key, so the
        // separator is a key of its own and the mood is another.
        XCTAssertTrue(keys.contains("%@ — %@"), "the key-mood separator has no catalog entry")
        for (key, _) in MusicOptions.keyMoods {
            let produced = MusicOptions.keyLabel(key)
            let parts = produced.components(separatedBy: " — ")
            XCTAssertEqual(parts.count, 2, "keyLabel(\"\(key)\") → \"\(produced)\"")
            XCTAssertTrue(keys.contains(parts[1]),
                          "key mood \"\(parts[1])\" has no catalog entry")
        }

        for value in MusicPrompt.builtinStyles.map(\.title) + MusicPrompt.music3Styles.map(\.title) {
            assertResolves(value, "music starter", keys: keys)
        }
    }

    /// The marketplace renders an input's `helpText` through `L10n.text`, so a
    /// wording change must re-key every catalog that translates it.
    func testMCPInputHelpTextResolvesInEveryCatalog() throws {
        let ado = try XCTUnwrap(MCPCatalog.entry(for: "azure-devops"))
        let help = try XCTUnwrap(ado.inputs.first { $0.id == "ado_pat" }?.helpText)
        let resources = Self.catalogURL.deletingLastPathComponent().deletingLastPathComponent()
        for lang in ["zh-Hans", "ko"] {
            let data = try Data(contentsOf: resources.appendingPathComponent("\(lang).lproj/Localizable.strings"))
            let entries = try XCTUnwrap(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String])
            XCTAssertNotNil(entries[help], "\(lang): the Azure DevOps PAT help text has no entry")
        }
    }

    /// The image pane's resolution menu is a producer table too.
    func testImageResolutionLabelsResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        for value in ImageModelPreset.qwenImage21_8bit.resolutions.map(\.label) {
            assertResolves(value, "resolution option", keys: keys)
        }
    }

    /// The "Thinking…" line's word. All 34 are shown in a Chinese interface, so
    /// all 34 need an entry — the list is a producer, not chrome.
    func testWhimsyListResolvesInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        let missing = GeneratingIndicator.whimsies.filter { !keys.contains($0) }
        XCTAssertFalse(GeneratingIndicator.whimsies.isEmpty, "the whimsy list is not reachable")
        XCTAssertTrue(missing.isEmpty, "whimsies with no catalog entry: \(missing)")
    }

    /// Row tooltips and delete confirmations: every branch is rendered verbatim.
    func testModelBrowserProducerValuesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        // Distinctive name/path: neither is a substring of the other, so the
        // recovered template is unambiguous.
        let model = LocalModel(id: "org/MdL", name: "MdL", path: "/models/org/MdL",
                               sizeFormatted: "1 GB", modelType: "mlx",
                               source: .custom, kind: .base)

        for state in [ModelUseState.idle, .inUse, .loading, .selected] where !state.help.isEmpty {
            assertResolves(state.help, "model state help", keys: keys)
        }
        // The location phrase is a key of its own — the sentence interpolates it.
        let locations = ["in MLX-Serve\u{2019}s own models folder",
                         "in LM Studio\u{2019}s models folder",
                         "in the Hugging Face cache, where models share files",
                         "in MTPLX\u{2019}s models folder", "in Osaurus\u{2019}s models folder",
                         "in a custom folder you added"]
        for source in LocalModelSource.allCases {
            let row = LocalModel(id: model.id, name: model.name, path: model.path,
                                 sizeFormatted: model.sizeFormatted,
                                 modelType: model.modelType, source: source, kind: .base)
            assertResolves(ModelRowActions.lockHelp(row), "lock help (\(source))",
                           values: locations.map { ($0, "%@") }, keys: keys)
            assertResolves(ModelRowActions.deleteMessage(row), "delete message (\(source))",
                           values: [("/models/org/MdL", "%@"), ("MdL", "%@")], keys: keys)
        }
        for defect in ModelDefect.allCases {
            let row = LocalModel(id: model.id, name: model.name, path: model.path,
                                 sizeFormatted: model.sizeFormatted,
                                 modelType: model.modelType, source: .mlxServe, kind: .base,
                                 defect: defect)
            assertResolves(ModelRowActions.deleteMessage(row), "delete message (\(defect))",
                           values: [(defect.explanation, "%@"), ("/models/org/MdL", "%@")],
                           keys: keys)
        }
        XCTAssertTrue(keys.contains(ModelRowActions.revealHelp(model)), "reveal help")
        XCTAssertTrue(keys.contains(
            ModelRowActions.revealHelp(LocalModel(id: model.id, name: model.name, path: model.path,
                                                  sizeFormatted: model.sizeFormatted,
                                                  modelType: model.modelType, source: .mlxServe,
                                                  kind: .base, quantFile: "model-Q4.gguf"))),
                      "reveal help (a quant file)")
    }

    /// The media panes' progress and failure lines, the quant menus and the
    /// video pane's audio-source picker.
    func testMediaProducerValuesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))

        for stage in ["encode", "prefill", "frames", "diffuse", "decode"] {
            assertResolves(MediaSSE.stageLabel(stage), "stage label (\(stage))", keys: keys)
        }
        let progress = MediaGenProgress(kind: .image, step: 7, total: 30,
                                        message: "Composing", startedAt: Date())
        assertResolves(progress.detailText, "media progress",
                       values: [("Composing", "%@")], keys: keys)

        let onDisk = [GgufQuant(filename: "model-Q4_K_M.gguf", label: "Q4_K_M")]
        assertResolves(GgufQuantMenuModel.buttonLabel(onDisk: [], failed: false, hasPartial: false),
                       "quant button", keys: keys)
        // A single quant's label is the file's own name — Latin either way — so
        // only the count branch carries copy.
        XCTAssertEqual(GgufQuantMenuModel.buttonLabel(onDisk: onDisk, failed: false, hasPartial: false),
                       "✓ %@".replacingOccurrences(of: "%@", with: "Q4_K_M"))
        assertResolves(GgufQuantMenuModel.buttonLabel(onDisk: onDisk + onDisk, failed: false, hasPartial: false),
                       "quant button", keys: keys)
        let variants = [MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 0)]
        assertResolves(MlxVariantMenuModel.buttonLabel(onDisk: variants + variants, failed: false, hasPartial: false),
                       "variant button", keys: keys)
    }

    /// Voice mode's notice card, the sidebar's delete confirmation and the two
    /// sentences the agent picker shows about a model that is not reachable.
    func testVoiceAndChatProducerValuesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))

        for issue: VoicePreflight.Issue in [.microphoneDenied, .asrMissing, .nemotronMissing] {
            assertResolves(VoicePreflight.shortMessage(for: issue), "voice short message", keys: keys)
            assertResolves(VoicePreflight.detail(for: issue), "voice detail", keys: keys)
            assertResolves(VoicePreflight.actionLabel(for: issue), "voice action", keys: keys)
        }

        assertResolves(SidebarDeleteConfirm.title(count: 1), "delete one chat", keys: keys)
        assertResolves(SidebarDeleteConfirm.title(count: 42), "delete many chats", keys: keys)

        // A pinned LAN id whose peer is not on the network is the one branch
        // that hands a sentence to the picker.
        let pin = "model@peer"
        let decision = AgentModelSwitch.decide(modelPath: pin, selectedModelPath: "",
                                               downloadedPaths: [], lanModelIds: [])
        guard case .unavailable(let reason) = decision else {
            return XCTFail("\(pin) did not decide as unavailable: \(decision)")
        }
        assertResolves(reason, "unreachable model", values: [(pin, "%@")], keys: keys)
    }

    /// The Decisions pane's Clef copy. The choice example is one interpolated
    /// literal, so its catalog key carries `%@`.
    func testClefDecisionPaneCopyResolvesInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        assertResolves("Clef Decisions", "pane title", keys: keys)
        assertResolves("Clef reads the state and all questions together, then scores their allowed options jointly. It returns probabilities for routing, triage, labeling and scoring.",
                       "clef description", keys: keys)
        assertResolves("Answers carry the chosen value and per-option `probabilities`; choice and score add a `confidence`.",
                       "answer note", keys: keys)
        assertResolves("**choice** picks one of your options.\n`%@`", "choice example", keys: keys)
        assertResolves("Pick a decision model in Models → Downloaded and press Use.", "empty state", keys: keys)
    }

    /// The app menu's own Quit item replaces the system one, which macOS localized for us.
    func testQuitCommandCopyResolvesInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        for copy in ["Quit MLX-Serve", "Keep running when I press ⌘Q",
                     "⌘Q closes the window and the server keeps running. Quit in the menu bar still stops both."] {
            assertResolves(copy, "quit command", keys: keys)
        }
    }

    /// The exact spans exist so a line that already hedges can state the time it
    /// saves precisely. Hedge them too and the cluster summary says 约 twice; drop
    /// it from the hedged keys and the estimate stops reading as an estimate.
    func testExactSpansTranslateWithoutTheHedge() throws {
        let zh = Dictionary(try catalog(), uniquingKeysWith: { first, _ in first })
        for span in ["%lld sec", "%lld min", "%lld h", "%lld h %lld min"] {
            let exact = try XCTUnwrap(zh[span], "missing: \(span)")
            let hedged = try XCTUnwrap(zh["about \(span)"], "missing: about \(span)")
            XCTAssertFalse(exact.contains("约"), span)
            XCTAssertTrue(hedged.contains("约"), "about \(span)")
        }
    }

    /// Quality tiers, section resets, update summaries, resolution menus, and
    /// every server-flag title/explainer must resolve in the zh-Hans catalog.
    func testInterpolatedAndFieldUiCopyResolvesInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        for copy in [
            "server default",
            "instructions",
            "key",
            "value",
            "default",
            "Update from %@: %lld file, %@",
            "Update from %@: %lld files, %@",
            "KV cache stored at %@-bit",
            "%@ — %lld layers, %lld-dim",
            "%@ loaded — faster decode via speculative decoding",
            "Assistant drafter",
            "%@ context",
            "Comma-separated tags: language or genre, instruments, mood, lead vocal — e.g. \"English, indie pop, bright acoustic guitar, soft drums, warm lead vocal\".",
            "A few short tags, one of each kind it needs: genre (just one), timbre, gender, mood, instrument, scene, region, topic — e.g. \"pop,bright,female,happy,piano\".",
            "Strength. Negative values reverse the effect; type a value to go past the slider (±%lld max).",
            "Strength. Type a value to go past the slider (%lld max); tick Negative to go below 0.",
        ] {
            assertResolves(copy, "ui copy", keys: keys)
        }

        for preset in QualityPreset.allCases {
            assertResolves(preset.label, "quality preset (\(preset.rawValue))", keys: keys)
        }
        for category in SettingsCategory.allCases {
            assertResolves(category.title, "settings category title", keys: keys)
            assertResolves(category.sidebarLabel, "settings sidebar label", keys: keys)
        }
        for selection: SettingsSelection in [.all] + SettingsCategory.allCases.map(SettingsSelection.category) {
            let sectionName: String? = if case .category(let c) = selection { c.sidebarLabel } else { nil }
            let vals = sectionName.map { [($0, "%@")] } ?? []
            assertResolves(SettingsReset.buttonLabel(selection), "settings reset button", values: vals, keys: keys)
            assertResolves(SettingsReset.confirmTitle(selection), "settings reset title", values: vals, keys: keys)
            assertResolves(SettingsReset.confirmMessage(selection), "settings reset message", values: vals, keys: keys)
        }
        for section in ModelBrowserSection.allCases {
            assertResolves(section.title, "model browser section", keys: keys)
        }
        for tool in AgentToolKind.allCases {
            assertResolves(tool.displayName, "agent tool", keys: keys)
        }
        for format: VideoPromptFormat in [.ltx, .h3Base, .h3Reference] {
            assertResolves(H3PromptExamples.templatesTitle(for: format), "video templates title", keys: keys)
            if let hint = H3PromptExamples.hint(for: format, prompt: "short") {
                let first = format == .h3Base ? (H3PromptExamples.baseSections.first ?? "")
                    : format == .h3Reference ? (H3PromptExamples.referenceSections.first ?? "") : ""
                let vals = first.isEmpty ? [] : [(first, "%@")]
                assertResolves(hint, "video prompt hint", values: vals, keys: keys)
            }
        }
        if let first = H3PromptExamples.baseSections.first,
           let hint = H3PromptExamples.hint(for: .h3Base, prompt: "\(first) brief") {
            assertResolves(hint, "h3 base short hint", keys: keys)
        }
        if let first = H3PromptExamples.referenceSections.first {
            if let hint = H3PromptExamples.hint(for: .h3Reference, prompt: "\(first) brief") {
                assertResolves(hint, "h3 ref missing retention_analysis", keys: keys)
            }
            if let hint = H3PromptExamples.hint(for: .h3Reference, prompt: "\(first) retention_analysis: brief") {
                assertResolves(hint, "h3 ref short hint", keys: keys)
            }
        }

        assertResolves(PackUpdateCheck.summary([]), "pack update summary empty", keys: keys)
        for sample: [UpdateResult] in [
            [.update(.init(files: 1, bytes: 1, replaces: 0))],
            [.update(.init(files: 1, bytes: 1, replaces: 0)), .update(.init(files: 1, bytes: 1, replaces: 0))],
            [.localCopy],
            [.localCopy, .localCopy],
            [.skipped("no repo")],
            [.inaccessible],
            [.failed],
        ] {
            assertResolves(PackUpdateCheck.summary(sample), "pack update summary", keys: keys)
        }
        let sources: [LocalModelSource] = [.lmStudio, .huggingFace, .mtplx, .osaurus]
        let unchecked = sources.map { source -> (LocalModel, UpdateResult) in
            let m = LocalModel(id: source.rawValue, name: "MdL", path: "/tmp/m", sizeFormatted: "1 GB",
                               modelType: "mlx", source: source, kind: .base)
            guard case .skipped(let why) = PackUpdateCheck.target(for: m, marker: nil, drafterOff: false) else { return (m, .failed) }
            assertResolves(why, "pack skip reason", keys: keys)
            return (m, .skipped(why))
        }
        XCTAssertFalse(unchecked.contains { $0.1 == .failed })
        for result: UpdateResult in [.upToDate, .localCopy, .skipped("managed by MTPLX"), .inaccessible, .failed] {
            for count in [1, 7] {
                let models = (0..<count).map {
                    LocalModel(id: "\($0)", name: "MdL", path: "/tmp/m", sizeFormatted: "1 GB",
                               modelType: "mlx", source: .mlxServe, kind: .base)
                }
                let checks = Dictionary(uniqueKeysWithValues: models.map { ($0.id, UpdateCheck(result: result)) })
                for line in PackUpdateCheck.noUpdatesMessage(checks, models: models).components(separatedBy: "\n")
                where !line.isEmpty && !line.hasPrefix("MdL") {
                    assertResolves(line, "pack no-updates line", keys: keys)
                }
            }
        }
        assertResolves(PackUpdateCheck.noUpdatesMessage([:], models: []), "pack nothing checked", keys: keys)
        for result: UpdateResult in [.failed, .skipped("managed by MTPLX"), .inaccessible] {
            guard let tag = PackUpdateCheck.uncheckedTag(result) else { XCTFail("no row tag for \(result)"); continue }
            assertResolves(tag.label, "pack row tag", keys: keys)
        }
        assertResolves(PackUpdateCheck.uncheckedTag(.failed)?.help ?? "", "pack failed tag help", keys: keys)
        assertResolves(PackUpdateCheck.uncheckedTag(.inaccessible)?.help ?? "", "pack inaccessible tag help", keys: keys)
        for (files, replaces) in [(1, 0), (2, 1), (2, 2)] {
            let m = LocalModel(id: "org/MdL", name: "MdL", path: "/tmp/m",
                               sizeFormatted: "1 GB", modelType: "mlx", source: .mlxServe, kind: .base)
            let check = UpdateCheck(
                result: .update(.init(files: files, bytes: 1_000_000_000, replaces: replaces)),
                repo: "org/MdL", selection: .chat(drafter: false))
            let items = replaces == 2 ? [(m, check), (m, check)] : [(m, check)]
            for line in PackUpdateCheck.sweepMessage(items).components(separatedBy: "\n") where !line.isEmpty {
                assertResolves(line, "pack sweep line",
                               values: [("MdL", "%@"), ("%lld.%lld GB", "%@")], keys: keys)
            }
        }
        for (name, field) in ServerOptions.serverFlagFields {
            assertResolves(field.title, "server flag title (\(name))", keys: keys)
            assertResolves(field.explainer, "server flag explainer (\(name))", keys: keys)
        }
        assertResolves(ContextSizeDisplay.formatTokens(0), "context auto label", keys: keys)
        assertResolves("Off", "memory picker off option", keys: keys)
        assertResolves("%@ context, KV %@", "live context row", keys: keys)
        assertResolves("Native multi-token-prediction head loaded — faster decode via speculative decoding",
                       "MTP badge help", keys: keys)
        assertResolves("Could not reset generation defaults: %@", "reset failure", keys: keys)
        assertResolves("Update failed: %@", "update failed", keys: keys)
        assertResolves("Releases are published at github.com/%@/releases.", "releases url note", keys: keys)
        let rows = Dictionary(uniqueKeysWithValues: try catalog().map { ($0.key, $0.value) })
        XCTAssertEqual(rows["Next"], "下一首")
        for copy in ["orientation.landscape", "Square", "Portrait",
                     "Matching %@", "the source image", "source size",
                     "largest", "large", "medium", "small", "smallest"] {
            assertResolves(copy, "resolution menu copy", keys: keys)
        }
        for preset in VideoModelPreset.all {
            for r in preset.resolutions {
                if let ratio = r.ratio, ratio.contains(where: \.isLetter) {
                    assertResolves(ratio, "video ratio (\(preset.id))", keys: keys)
                }
                if let note = r.note {
                    assertResolves(note, "video resolution note (\(preset.id))", keys: keys)
                }
            }
        }
    }

    /// The capability tooltip's lines: the number formats at the producer and the
    /// suffix is a lookup of its own, so each half needs an entry.
    func testCapabilityTipLinesResolveInTheCatalog() throws {
        let keys = Set(try catalog().map(\.key))
        let suffixes = [" (our estimate)", " (with its built-in draft head)"]
        for suffix in suffixes {
            XCTAssertTrue(keys.contains(suffix), "capability tip suffix \"\(suffix)\" has no entry")
        }
        for pick in RecommendedModelPick.allCatalogs {
            for line in CapabilityTip.lines(for: pick) {
                let head = suffixes.reduce(line) { $0.replacingOccurrences(of: $1, with: "") }
                assertResolves(head, "capability tip (\(pick.id))", keys: keys)
            }
        }
    }

    private static func specs(_ text: String) -> [String] {
        let range = NSRange(text.startIndex..., in: text)
        return specifier.matches(in: text, range: range).compactMap {
            Range($0.range, in: text).map { String(text[$0]) }
        }
    }
}
