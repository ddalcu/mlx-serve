import AppKit
import SwiftUI
import XCTest
@testable import MLXCore

/// One ladder for the app's text: the system's own styles, never under the
/// floor, reached only through `Font.app(_:)`.
///
/// Why a ladder and not the system styles themselves: macOS has no dynamic
/// type. `NSFont.preferredFont(forTextStyle:)` hands every user the same
/// numbers, and `.dynamicTypeSize(_:)` — an iOS environment — does not move a
/// semantic font here at all: a `Text` at `.body` renders the same height from
/// `.xSmall` through `.accessibility4`. So a semantic style buys a NAME, not a
/// size that follows anyone, and the numbers the app renders are the ones in
/// `AppType`.
///
/// The chat transcript is the one deliberate exception and keeps its own
/// four-step picker (`ChatTextSize`): it is the only text a user chooses a size
/// for, and snapping its ladder would collapse the gap between prose and code
/// that its own comment documents.
final class SystemTypeTests: XCTestCase {

    // MARK: - The ladder

    /// The two rules the ladder exists to keep: whole points, never under the
    /// floor. Whatever a view renders has to pass both.
    func testEveryStepIsWholeAndNeverBelowTheFloor() {
        XCTAssertEqual(AppType.table.count, 11, "a step was added without saying so here")
        for step in AppType.table {
            XCTAssertTrue(
                AppType.isLegal(step.pointSize),
                "\(step.style) is \(step.pointSize): sizes are whole points, at least \(AppType.floor)"
            )
        }
        XCTAssertFalse(AppType.isLegal(12.5), "fractional")
        XCTAssertFalse(AppType.isLegal(8), "under the floor")
        XCTAssertTrue(AppType.isLegal(AppType.floor), "the floor itself is legal")
    }

    /// The ladder is anchored to the platform, not to taste: each step is the
    /// system's size for the style it names, floored. When macOS moves one this fails — which is the signal to
    /// re-derive `AppType.table`, not to let the app drift on its own.
    func testEveryStepIsTheSystemStyleItNames() {
        for step in AppType.table {
            let live = NSFont.preferredFont(forTextStyle: appKitStyle(for: step.style)).pointSize
            XCTAssertEqual(live, step.system, accuracy: 0.01, """
                macOS now renders this style at \(live)pt; AppType.table says \(step.system). \
                Re-derive the ladder: the system size, floor \(AppType.floor).
                """)
            XCTAssertEqual(step.pointSize, max(live, AppType.floor), accuracy: 0.01,
                           "\(step.style): \(step.pointSize) is not the system's \(live)pt floored")
        }
    }

    /// Every step the app can ask for is on the table, so `pointSize(for:)`
    /// never falls back to the floor for a name the app actually uses.
    ///
    /// A call may name a step (`.app(.body)`) or a ROLE (`.app(.rowTitle)`).
    /// Both are the ladder: a role is the sentence for what a piece of text IS,
    /// and it resolves to a step that has to be on the table like any other. The
    /// point of accepting both is that a view states its intent either way, and
    /// neither spelling can escape the floor.
    func testEveryStepTheAppAsksForIsOnTheTable() throws {
        let used = try usedStyles()
        XCTAssertFalse(used.isEmpty, "the scan found no steps — it is not walking the tree")
        let known = Set(AppType.table.map { "\($0.style)" })
        let roles: [String: AppType.Role] = [
            "pageTitle": .pageTitle, "sectionTitle": .sectionTitle, "rowTitle": .rowTitle,
            "explainer": .explainer, "value": .value, "annotation": .annotation,
        ]
        for name in used.sorted() {
            if let role = roles[name] {
                XCTAssertTrue(known.contains("\(role.step)"),
                              "role \(name) asks for \(role.step), which is not in AppType.table")
                XCTAssertTrue(AppType.isLegal(AppType.pointSize(for: role.step)),
                              "role \(name) lands on an illegal size")
            } else {
                XCTAssertTrue(known.contains(name), "\(name) is neither a step in AppType.table nor a role")
            }
        }
    }

    // MARK: - The floor, and the roles that sit on it

    /// macOS's own sizes are the ladder; only what sits under the floor moves.
    func testTheLadderMatchesMacOSAboveTheFloor() {
        for step in AppType.table where step.system >= AppType.floor {
            XCTAssertEqual(step.pointSize, step.system,
                           "\(step.style) renders \(step.pointSize)pt, macOS says \(step.system)pt")
        }
        XCTAssertEqual(AppType.pointSize(for: .body), 13, "body is 13 on macOS, like Notes and Finder")
    }

    func testTheFloorIsTheSmallestTextTheAppIsAllowedToRender() {
        XCTAssertEqual(AppType.floor, 11, "10pt captions are raised, nothing else moves")
        XCTAssertFalse(AppType.isLegal(10))
        XCTAssertTrue(AppType.isLegal(11))
        XCTAssertTrue(AppType.isLegal(13))
    }

    func testEveryRoleLandsOnARealStep() {
        let roles: [(String, AppType.Role)] = [
            ("pageTitle", .pageTitle), ("sectionTitle", .sectionTitle),
            ("rowTitle", .rowTitle), ("explainer", .explainer),
            ("value", .value), ("annotation", .annotation),
        ]
        for (name, role) in roles {
            XCTAssertTrue(AppType.table.contains { $0.style == role.step },
                          "\(name) asks for \(role.step), which is not on the ladder")
            XCTAssertTrue(AppType.isLegal(AppType.pointSize(for: role.step)),
                          "\(name) lands on an illegal size")
        }
    }

    func testTheRolesReadAsAScaleFromBigToSmall() {
        let sizes = [AppType.Role.pageTitle, .sectionTitle, .rowTitle, .explainer, .value, .annotation]
            .map { AppType.pointSize(for: $0.step) }
        for (bigger, smaller) in zip(sizes, sizes.dropFirst()) {
            XCTAssertGreaterThanOrEqual(bigger, smaller, "the role scale is out of order")
        }
        XCTAssertGreaterThan(sizes[0], sizes.last!, "a page title and an annotation should differ")
    }

    // MARK: - The call sites

    /// A stated point size is the one thing that puts a number on screen the
    /// ladder does not know about. The exceptions are geometry and symbols, and
    /// they are listed rather than inferred.
    func testNoPointSizeIsStatedForText() throws {
        // Geometry in the transcript renderer: a 1pt glyph gives a table rule
        // its height, a 6pt one the blank line between blocks. Neither is text,
        // so neither is on the ladder.
        let geometry: [(file: String, needle: String)] = [
            ("Views/ChatView.swift", "NSFont.systemFont(ofSize: 1)"),
            ("Views/ChatView.swift", "NSFont.systemFont(ofSize: 6)"),
        ]
        let pattern = try NSRegularExpression(pattern: #"(?:\.system\(size:|ofSize:)\s*[0-9]"#)
        var offenders: [String] = []
        for (file, stripped) in try parsedSwiftSources().map({ ($0.file, $0.stripped) }) {
            let lines = stripped.components(separatedBy: "\n")
            for (index, line) in lines.enumerated() {
                let range = NSRange(line.startIndex..., in: line)
                guard pattern.firstMatch(in: line, range: range) != nil else { continue }
                if geometry.contains(where: { $0.file == file && line.contains($0.needle) }) { continue }
                // A size on an SF Symbol is a mark, not text: a glyph scales
                // with the control around it and has no semantic step to name.
                // The `Image(` is on one of the three lines above the `.font`.
                let window = lines[max(0, index - 3)...index].joined(separator: "\n")
                if window.contains("Image(") { continue }
                offenders.append("\(file):\(index + 1): \(line.trimmingCharacters(in: .whitespaces))")
            }
        }
        XCTAssertTrue(offenders.isEmpty, """
            A point size is stated for text:
            \(offenders.joined(separator: "\n"))

            Text takes a step from the ladder — `.app(.body)`,
            `.app(.caption2, weight: .medium)` — or, on the AppKit side, a
            number from `AppType`. What stays a literal is geometry (the 1pt
            and 6pt spacers) and symbols on an `Image`.
            """)
    }

    /// Every text size goes through `Font.app`, so the ladder can be
    /// re-derived in one place. A bare `.font(.body)` is the hole this closes:
    /// it reads as a semantic style and is the one that silently drifts.
    func testEveryTextFontCallGoesThroughTheLadder() throws {
        let pattern = try NSRegularExpression(
            pattern: #"\.font\(\.(largeTitle|title2|title3|title|headline|body|callout|subheadline|footnote|caption1|caption2|caption)\b"#)
        var offenders: [String] = []
        for parsed in try parsedSwiftSources() {
            for (index, line) in parsed.lines.enumerated() {
                let range = NSRange(line.startIndex..., in: line)
                guard pattern.firstMatch(in: line, range: range) != nil else { continue }
                offenders.append("\(parsed.file):\(index + 1): \(line.trimmingCharacters(in: .whitespaces))")
            }
        }
        XCTAssertTrue(offenders.isEmpty, """
            A view states its text size as a bare system style:
            \(offenders.joined(separator: "\n"))

            `.font(.body)` renders whatever macOS says that is today. Name the
            step through the ladder instead: `.font(.app(.body))`.
            """)
    }

    // MARK: - The transcript

    /// Text that states NO size at all renders at the platform default — 13pt on
    /// macOS, an odd number the ladder does not contain — so it is off-scale by
    /// construction. `.font()` on an ANCESTOR fixes that, and SwiftUI does
    /// propagate it (measured: a `Text` inside `VStack { … }.font(…)` renders
    /// at the ancestor's size), which is why the check walks outward.
    ///
    /// Two places it deliberately does not look, because a lexical scan cannot
    /// see them and a false positive on correct code is worse than a miss:
    ///
    /// * **A project helper.** `footerBar` sets `.app(.caption)` on its own
    ///   HStack 160 lines away from every call site; a scan sees the call and
    ///   not the container. So text lexically inside a call to a capitalized
    ///   name that is not a known SwiftUI/AppKit view is left alone — the
    ///   helper may be the thing that sets the font.
    /// * **AppKit draws it.** A menu item, an `Alert`'s title or its buttons
    ///   are `NSMenuItem`/`NSAlert` text: `.font()` does not reach them on this
    ///   platform, so demanding one would be demanding a lie. Keyed on the
    ///   OWNING construct — is this text inside a `Menu` / `Alert` /
    ///   `confirmationDialog` / `CommandMenu` — rather than on the copy, so a
    ///   rewording or a catalogue wrap does not turn the entry into a false
    ///   offender whose message points at the wrong thing.
    func testEveryStatedTextNamesASize() throws {
        /// Surfaces AppKit draws itself, where a font modifier cannot reach.
        let appKitSurfaces: Set<String> = [
            "Alert", "Menu", "confirmationDialog", "CommandMenu", "CommandGroup", "MenuBarExtra",
        ]
        /// A VIEW whose text is menu content by contract: it builds no chrome
        /// of its own, it is only ever handed to a menu, so nothing inside it
        /// can be sized. Named as a type, not as the copy it renders, so
        /// rewording survives — and `testTheMenuContentViewStaysInAMenu` fails if
        /// a call site ever stops being one, which is the moment this entry
        /// stops being true.
        let menuContentViews: Set<String> = ["CLILauncherMenuItems"]
        let knownContainers: Set<String> = [
            "VStack", "HStack", "ZStack", "Group", "Section", "List", "Form", "LazyVStack",
            "LazyVGrid", "Grid", "Table", "TableColumn", "ScrollView", "ScrollViewReader",
            "Menu", "Button", "Toggle", "Label", "Text", "TextField", "SecureField", "TextEditor",
            "Picker", "Link", "NavigationSplitView", "NavigationStack", "NavigationLink",
            "TabView", "Divider", "Spacer", "Color", "Image", "ProgressView", "Gauge", "Canvas",
            "ControlGroup", "DisclosureGroup", "SettingsRow", "EmptyView", "AnyView", "TupleView",
            "_ConditionalContent", "ConditionalContent", "Optional", "ForEach", "Alert",
            "confirmationDialog", "ContentUnavailableView", "ViewThatFits", "LabeledContent",
            "MenuBarExtra", "Form", "List", "Table", "GridRow", "FlowLayout", "AttachmentFlowLayout",
        ]
        let offenders = try bareStatedText(knownContainers: knownContainers, appKitSurfaces: appKitSurfaces,
                                          menuContentViews: menuContentViews)
        XCTAssertTrue(offenders.isEmpty, """
            Text with no size of its own, and no ancestor that sets one:
            \(offenders.joined(separator: "\n"))

            It renders at the platform default (13pt on macOS), which is not on
            the ladder. Either give it a step — `.app(.callout)`, or the step its
            neighbours use — or set one on the container it lives in. Text inside
            a project helper or on an AppKit surface is not reported: the helper
            may be the thing that sets the size, and a menu item or an Alert is
            drawn by AppKit.
            """)
    }

    // MARK: - The transcript

    /// The chat-only size picker is untouched by the ladder and still moves the
    /// transcript: the setting is the user's, and one who set Extra Large must
    /// still get Extra Large after this change.
    func testTheTranscriptStillFollowsItsOwnSizeSetting() {
        let original = UserDefaults.standard.object(forKey: InterfacePrefKey.textSize)
        defer {
            if let original { UserDefaults.standard.set(original, forKey: InterfacePrefKey.textSize) }
            else { UserDefaults.standard.removeObject(forKey: InterfacePrefKey.textSize) }
        }
        UserDefaults.standard.set(ChatTextSize.small.rawValue, forKey: InterfacePrefKey.textSize)
        let small = ChatMetrics.transcriptFontSize
        UserDefaults.standard.set(ChatTextSize.xlarge.rawValue, forKey: InterfacePrefKey.textSize)
        let large = ChatMetrics.transcriptFontSize
        XCTAssertEqual(small, ChatTextSize.small.proseSize)
        XCTAssertEqual(large, ChatTextSize.xlarge.proseSize)
        XCTAssertLessThan(small, large, "the setting still has to move the transcript")
    }

    // MARK: - Helpers

    private static let statedSkipRegex = try! NSRegularExpression(
        pattern: "\\.tag\\(|prompt:\\s*Text\\(|accessibility(Text|Label|Value|Hint)|\\.help\\(\"")
    private static let statedTextRegex = try! NSRegularExpression(pattern: "\\b(?:Text|Label)\\(\\s*\"")
    private static let helperCallRegex = try! NSRegularExpression(pattern: #"\b([A-Z][A-Za-z0-9_]*)\s*[({]"#)
    private static let insideCallRegex = try! NSRegularExpression(pattern: #"\b([A-Za-z_][A-Za-z0-9_]*)\s*[({]"#)
    private static let insideDeclRegex = try! NSRegularExpression(
        pattern: #"\b(?:struct|class|enum|extension)\s+([A-Za-z_][A-Za-z0-9_]*)"#)
    private static let appKitCallRegex = try! NSRegularExpression(
        pattern: #"\b([A-Z][A-Za-z0-9_]*|confirmationDialog)\s*[({]"#)
    private static let declLineRegex = try! NSRegularExpression(
        pattern: #"^\s*(?:@\w+\s+)*(?:(?:public|private|fileprivate|internal|final|indirect|@\w+)\s+)*(struct|class|enum|extension|actor|protocol|func|init|subscript|var|let|case)\b"#)

    /// Every `Text`/`Label` that names no size and has no ancestor block that
    /// does — reported as `file:line: text`, with the project-helper case
    /// skipped (see `testEveryStatedTextNamesASize` for why it must be).
    private func bareStatedText(knownContainers: Set<String>, appKitSurfaces: Set<String>,
                              menuContentViews: Set<String>) throws -> [String] {
        // A statement whose text is visible on screen. `.tag(…)`, a TextField's
        // `prompt:` and `.help()` are drawn by the control or never drawn.
        let skip = Self.statedSkipRegex
        let stated = Self.statedTextRegex
        var found: [String] = []
        for parsed in try parsedSwiftSources() {
            let file = parsed.file
            let lines = parsed.lines
            let depths = parsed.depths
            for i in 0..<lines.count {
                let line = lines[i]
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") { continue }
                let range = NSRange(line.startIndex..., in: line)
                guard stated.firstMatch(in: line, range: range) != nil else { continue }
                if skip.firstMatch(in: line, range: range) != nil { continue }
                // Its own chain: the next two lines, which is where a trailing
                // `.font(…)` / `.app(…)` on the same expression lands.
                if (i..<min(i + 3, lines.count)).contains(where: {
                    lines[$0].contains(".font(") || lines[$0].contains(".app(")
                }) { continue }
                if Self.ancestorSetsSize(lines: lines, depths: depths, at: i) { continue }
                if Self.insideProjectHelper(lines: lines, depths: depths, at: i, known: knownContainers) { continue }
                if Self.onAppKitSurface(lines: lines, depths: depths, at: i, surfaces: appKitSurfaces) { continue }
                if Self.inside(lines: lines, depths: depths, at: i, opening: menuContentViews) { continue }
                found.append("\(file):\(i + 1): \(trimmed)")
            }
        }
        return found
    }

    /// Depth of each line, counted before the line's own braces.
    private static func braceDepths(_ lines: [String]) -> [Int] {
        var depth = 0
        return lines.map { line in
            let here = depth
            depth += line.reduce(0) { $1 == "{" ? $0 + 1 : ($1 == "}" ? $0 - 1 : $0) }
            return here
        }
    }

    /// Is the line lexically inside a call to a capitalized name that is NOT a
    /// known SwiftUI/AppKit view? That call is a project helper, and a helper is
    /// allowed to set the font on itself — `footerBar` is, in fact, exactly
    /// that. Returns true (skip) for those, false for a plain container chain.
    /// Is the line lexically inside a call to a capitalized name that is NOT a
    /// known SwiftUI/AppKit view? That call is a project helper, and a helper is
    /// allowed to set the font on itself — `footerBar` is, in fact, exactly
    /// that. Returns true (skip) for those, false for a plain container chain.
    private static func insideProjectHelper(lines: [String], depths: [Int],
                                            at index: Int, known: Set<String>) -> Bool {
        let call = helperCallRegex
        var level = depths[index]
        var j = index - 1
        while j >= 0 {
            while j >= 0 && depths[j] >= level { j -= 1 }
            guard j >= 0 else { break }
            let openers = (0...j).reversed().filter { depths[$0] == level - 1 }
            guard let open = openers.first(where: { lines[$0].contains("{") }) else { level -= 1; j -= 1; continue }
            // A declaration is not a call. `struct PaneTitle: View {` matches the
            // call regex on `View`, and reading that as a project helper would
            // swallow EVERY bare Text in the file — the scan would pass vacuously,
            // which is the one failure mode it cannot afford.
            if Self.isDeclaration(lines[open]) { return false }
            let range = NSRange(lines[open].startIndex..., in: lines[open])
            if let m = call.firstMatch(in: lines[open], range: range),
               let nameRange = Range(m.range(at: 1), in: lines[open]) {
                let name = String(lines[open][nameRange])
                if !known.contains(name) { return true }
            }
            level -= 1
            j -= 1
            if level <= 0 { break }
        }
        return false
    }

    /// Is any enclosing block opened by one of `names`? Used for a view that
    /// is menu content by contract, where the surface is decided by the CALLER.
    ///
    /// Matches two shapes, because a type names itself in two: a call
    /// (`chipMenu(item) { … }`, any identifier — a lowercase helper is as
    /// likely as a capitalized view) and its own declaration
    /// (`struct CLILauncherMenuItems: View {`, the name before the colon). The
    /// call-site check is what proves the surface; the declaration check is
    /// what lets the scan recognise the text as belonging to that type at all.
    private static func inside(lines: [String], depths: [Int], at index: Int, opening names: Set<String>) -> Bool {
        let call = insideCallRegex
        let decl = insideDeclRegex
        func lineNames(_ text: String) -> Bool {
            if let m = call.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
               let r = Range(m.range(at: 1), in: text), names.contains(String(text[r])) { return true }
            if let m = decl.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
               let r = Range(m.range(at: 1), in: text), names.contains(String(text[r])) { return true }
            return false
        }
        // A surface built as a VALUE names itself on the line the statement
        // starts, not on any line that opens a brace:
        //     return Alert(title: Text("Agents"), message: Text(text),
        //                  dismissButton: .default(Text("OK")))
        // The walk below only ever visits lines that OPEN a block, and this
        // expression opens none — so the statement's own first line is checked
        // directly.
        var up = index
        var seen = 0
        while up >= 0 && seen < 3 {
            if lineNames(lines[up]) { return true }
            if up == index || !lines[up].trimmingCharacters(in: .whitespaces).hasSuffix(",") { break }
            up -= 1; seen += 1
        }
        var level = depths[index]
        while level > 0 {
            guard let open = (0..<index).reversed().first(where: { depths[$0] == level - 1 && lines[$0].contains("{") })
            else { return false }
            if lineNames(lines[open]) { return true }
            // A call written across lines puts its name on the line that opens
            // the paren and its brace on a later one:
            //     .confirmationDialog(
            //         "…", isPresented: $x
            //     ) { … } message: { … }
            // The `message:` block's brace line names nothing, so without
            // looking back over the paren continuation an alert's own text reads
            // as unlabelled — which is the one surface it is allowed to be.
            var back = open
            var looked = 0
            while back > 0 && looked < 4 {
                back -= 1; looked += 1
                if lineNames(lines[back]) { return true }
            }
            level -= 1
        }
        return false
    }

    /// The exemption above is a claim about the CALL SITES: `CLILauncherMenuItems`
    /// draws no chrome of its own and is only ever handed to a menu, so a font
    /// modifier inside it would be ignored. This is what keeps that claim honest
    /// — a new call site outside a menu fails here rather than quietly making
    /// the guard skip text that IS rendered by SwiftUI.
    func testTheMenuContentViewStaysInAMenu() throws {
        let menus: Set<String> = ["Menu", "CommandMenu", "CommandGroup", "chipMenu", "sidebarMenu"]
        var escaped: [String] = []
        for parsed in try parsedSwiftSources() {
            let lines = parsed.lines
            let depths = parsed.depths
            for i in 0..<lines.count where lines[i].contains("CLILauncherMenuItems(") {
                if !Self.inside(lines: lines, depths: depths, at: i, opening: menus) {
                    escaped.append("\(parsed.file):\(i + 1): \(lines[i].trimmingCharacters(in: .whitespaces))")
                }
            }
        }
        XCTAssertTrue(escaped.isEmpty, """
            CLILauncherMenuItems is rendered outside a menu:
            \(escaped.joined(separator: "\n"))

            Its text is skipped by the stated-text guard because the menus it
            lives in are drawn by AppKit. Somewhere else, SwiftUI draws it and
            the size matters — either name the step there, or drop the entry from
            `menuContentViews`.
            """)
    }

    /// Is this text on a surface AppKit draws itself — inside a `Menu`, an
    /// `Alert`, a `confirmationDialog`, a `CommandMenu`? Keyed on the construct
    /// rather than the copy, so rewording the string (or wrapping it in
    /// `L10n.text`) cannot turn an entry into a false offender.
    private static func onAppKitSurface(lines: [String], depths: [Int],
                                        at index: Int, surfaces: Set<String>) -> Bool {
        let call = appKitCallRegex
        if let m = call.firstMatch(in: lines[index], range: NSRange(lines[index].startIndex..., in: lines[index])),
           let r = Range(m.range(at: 1), in: lines[index]), surfaces.contains(String(lines[index][r])) {
            return true
        }
        func names(_ text: String) -> Bool {
            let range = NSRange(text.startIndex..., in: text)
            guard let m = call.firstMatch(in: text, range: range),
                  let r = Range(m.range(at: 1), in: text) else { return false }
            return surfaces.contains(String(text[r]))
        }
        // A surface built as a VALUE names itself where the statement starts and
        // opens no brace for the walk below to find:
        //     return Alert(title: Text("Agents"), message: Text(text),
        //                  dismissButton: .default(Text("OK")))
        for back in 1...3 where index - back >= 0 {
            if names(lines[index - back]) { return true }
        }
        var level = depths[index]
        while level > 0 {
            guard let open = (0..<index).reversed().first(where: { depths[$0] == level - 1 && lines[$0].contains("{") })
            else { return false }
            let range = NSRange(lines[open].startIndex..., in: lines[open])
            if let m = call.firstMatch(in: lines[open], range: range),
               let r = Range(m.range(at: 1), in: lines[open]), surfaces.contains(String(lines[open][r])) {
                return true
            }
            // A call written across lines puts its name on the line that opens
            // the paren and its brace on a later one:
            //     .confirmationDialog(
            //         "…", isPresented: $x
            //     ) { … } message: { … }
            var back = open
            var looked = 0
            while back > 0 && looked < 4 {
                back -= 1; looked += 1
                if names(lines[back]) { return true }
            }
            level -= 1
        }
        return false
    }

    /// Does an enclosing block set a size? The block's own lines count, AND the
    /// two lines after its closing brace — SwiftUI's own idiom is a trailing
    /// modifier on the container:
    ///
    ///     Button { } label: { Text("Check Now") }
    ///         .font(.app(.callout))
    ///
    /// so a scan that only reads a block's interior reports every one of them.
    private static func ancestorSetsSize(lines: [String], depths: [Int], at index: Int) -> Bool {
        var level = depths[index]
        while level > 0 {
            guard let open = (0..<index).reversed().first(where: { depths[$0] == level - 1 && lines[$0].contains("{") })
            else { return false }
            let close = (index..<lines.count).first(where: { depths[$0] < level }) ?? lines.count - 1
            // The trailing-modifier idiom only: a font on the block's own last
            // line or within two lines of its closing brace, which is where a
            // container carries one. Scanning the WHOLE block let an unrelated
            // sibling's `.app(…)` vouch for a bare Text elsewhere in the same
            // body — a false negative, and the reason 62 real offenders sat in
            // main with the guard green.
            let tail = lines[max(open, close - 1)...min(close + 2, lines.count - 1)].joined(separator: "\n")
            if tail.contains(".font(") || tail.contains(".app(") { return true }
            level -= 1
        }
        return false
    }

    /// Does this line open a type, function or stored property rather than call
    /// anything?
    private static func isDeclaration(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("//") || trimmed.hasPrefix("*") { return true }
        return declLineRegex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)) != nil
    }

    /// Every step named at a call site, spelled as `Font.TextStyle` prints.
    private func usedStyles() throws -> Set<String> {
        let pattern = try NSRegularExpression(pattern: #"\.app\(\.([a-zA-Z0-9]+)"#)
        var used: Set<String> = []
        for parsed in try parsedSwiftSources() {
            let code = parsed.stripped
            for match in pattern.matches(in: code, range: NSRange(code.startIndex..., in: code)) {
                guard let range = Range(match.range(at: 1), in: code) else { continue }
                used.insert(String(code[range]))
            }
        }
        return used
    }

    private struct ParsedSource {
        let file: String
        let stripped: String
        let lines: [String]
        let depths: [Int]
    }

    private static let cachedSwiftSources: [(String, String)]? = {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // MLXCoreTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // app
            .appendingPathComponent("Sources/MLXServe")
        guard let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else {
            return nil
        }
        var files: [(String, String)] = []
        for case let url as URL in walker where url.pathExtension == "swift" {
            guard let code = try? String(contentsOf: url, encoding: .utf8) else { continue }
            let path = url.path.replacingOccurrences(of: root.path + "/", with: "")
            files.append((path, code))
        }
        return files
    }()

    private static let cachedParsedSources: [ParsedSource]? = {
        cachedSwiftSources?.map { file, code in
            let stripped = SourceScan.strippingComments(code)
            let lines = stripped.components(separatedBy: "\n")
            return ParsedSource(file: file, stripped: stripped, lines: lines, depths: braceDepths(lines))
        }
    }()

    private func parsedSwiftSources() throws -> [ParsedSource] {
        let parsed = try XCTUnwrap(Self.cachedParsedSources, "no source tree")
        XCTAssertGreaterThan(parsed.count, 100, "the walk read \(parsed.count) files — it is not walking the tree")
        return parsed
    }

    /// Every Swift file under the app's source root, by relative path.
    private func swiftSources() throws -> [(String, String)] {
        let files = try XCTUnwrap(Self.cachedSwiftSources, "no source tree")
        // A scan that reads nothing passes every zero-count assertion, so the
        // walk itself is part of what is under test.
        XCTAssertGreaterThan(files.count, 100, "the walk read \(files.count) files — it is not walking the tree")
        return files
    }

    /// The AppKit style behind each SwiftUI one. macOS calls the first title
    /// `title1` and its only caption `caption1`; `title` and `caption` are the
    /// same two rows under the names SwiftUI uses.
    private static let appKit: [(Font.TextStyle, NSFont.TextStyle)] = [
        (.largeTitle, .largeTitle), (.title, .title1), (.title2, .title2), (.title3, .title3),
        (.headline, .headline), (.body, .body), (.callout, .callout), (.subheadline, .subheadline),
        (.footnote, .footnote), (.caption, .caption1), (.caption2, .caption2),
    ]

    private func appKitStyle(for style: Font.TextStyle) -> NSFont.TextStyle {
        Self.appKit.first { $0.0 == style }?.1 ?? .body
    }
}
