import XCTest
@testable import MLXCore

/// Unit tests for the Settings sidebar — the category list, engine badges,
/// and how selection and the search field interact.
///
/// SwiftUI can't be exercised directly, so (exactly as with `SettingsSearch`)
/// every *decision* lives in a pure model and the views only ask it questions.
///
/// The load-bearing invariant: **search text and a category selection never
/// coexist.** Typing forces the selection back to All; picking a category clears
/// the search. Otherwise a user lands on "Server" with a stale query still
/// narrowing it and sees an empty pane with no visible explanation.
final class SettingsCategoryTests: XCTestCase {

    func testAllEngineSettingsStayReachable() {
        for selfUpdate in [true, false] {
            let categories = SettingsCategory.visible(selfUpdate: selfUpdate)
            for section in [SettingsCategory.memory, .performance, .specDecode, .engines, .neuralEngine] {
                XCTAssertTrue(categories.contains(section))
            }
        }
    }

    func testLoadedEngineBadgesUseTheServerReportedEngine() {
        for (name, badge) in ["mlx": "MLX", "mlx-gguf": "MLX GGUF", "llama": "llama.cpp",
                              "splash": "Splash", "sushi": "Sushi", "ane": "ANE", "plugin": "Plugin"] {
            let model = APIClient.parseModelInfo(["id": "a", "loaded": true, "meta": ["engine": name]])
            XCTAssertEqual(model.engine.badge, badge)
        }
    }

    func testEngineBadgesDescribeTheSettingIndependentOfWhatIsLoaded() {
        let fields = ServerOptions.serverFlagFields
        for key in ["kvQuant", "hotPrefixCacheEnabled", "prefixCacheEntries", "prefixCacheMem", "pleGather",
                    "batchedDecode", "decodeAttnQuant", "enablePrefixCacheDisk", "prefixCacheDisk", "prefillChunk"] {
            XCTAssertEqual(fields[key]?.engines, [.mlx, .mlxGguf], key)
        }
        XCTAssertEqual(SettingsCategory.specDecode.applicableEngines, [.mlx, .mlxGguf])
        XCTAssertEqual(fields["maxConcurrent"]?.engines, [.mlx, .mlxGguf, .splash])
        XCTAssertEqual(fields["enableSplash"]?.engines, [.splash])
        XCTAssertEqual(fields["mlxGguf"]?.engines, [.mlxGguf])
        XCTAssertEqual(fields["llamaCacheEntries"]?.engines, [.llama])
        XCTAssertEqual(fields["aneSlots"]?.engines, [.ane])
        XCTAssertEqual(fields["maxResidentModels"]?.engines, [])
        XCTAssertEqual(fields["tokenizeCacheEntries"]?.engines, [])
    }

    func testSettingsSearchMatchesBadgeAndSettingTogether() throws {
        let field = try XCTUnwrap(ServerOptions.serverFlagFields["maxConcurrent"])
        for query in ["splash concurrent", "mlx-gguf concurrent", "MLX GGUF requests"] {
            XCTAssertTrue(SettingsSearch.matches(query: query, in: [field.title], engines: field.engines))
        }
        XCTAssertFalse(SettingsSearch.matches(query: "sushi concurrent", in: [field.title], engines: field.engines))
    }

    func testSectionBadgesAreSearchableWithChildRows() {
        let section = SettingsCategory.specDecode
        let result = SettingsSearch.section(query: "MLX recall", title: section.title, engines: section.applicableEngines)
        XCTAssertTrue(SettingsSearch.matches(query: result.childQuery, in: ["Enable Recall"]))
        XCTAssertFalse(SettingsSearch.matches(query: result.childQuery, in: ["Enable PLD"]))
    }

    /// The Mac App Store updates the app itself — that section isn't built, so
    /// it must not be listed.
    func testUpdatesCategoryFollowsTheBuildFeature() {
        XCTAssertTrue(SettingsCategory.visible(selfUpdate: true).contains(.updates))
        XCTAssertFalse(SettingsCategory.visible(selfUpdate: false).contains(.updates))
    }

    /// Sidebar order must match the order the sections render in, or clicking
    /// down the list scrolls the form around at random.
    func testSidebarOrderMatchesRenderOrder() {
        XCTAssertEqual(SettingsCategory.visible(selfUpdate: true), [
            .server, .memory, .lanSharing, .providers, .specDecode, .performance,
            .neuralEngine, .engines, .requestDefaults, .interface, .voice, .sandbox, .messaging, .backup, .updates, .about,
        ])
    }

    // MARK: - Selection ↔ search interaction (the invariant)

    func testTypingASearchForcesSelectionBackToAll() {
        XCTAssertEqual(SettingsSelection.afterQueryEdit(query: "prefix cache", current: .category(.server)), .all)
        XCTAssertEqual(SettingsSelection.afterQueryEdit(query: "kv", current: .category(.voice)), .all)
    }

    /// Clearing the field must NOT yank the user back to All — otherwise picking
    /// a category (which clears the search) would immediately undo itself.
    func testClearingTheSearchLeavesTheSelectionAlone() {
        XCTAssertEqual(SettingsSelection.afterQueryEdit(query: "", current: .category(.server)), .category(.server))
        XCTAssertEqual(SettingsSelection.afterQueryEdit(query: "   ", current: .category(.server)), .category(.server))
    }

    // MARK: - What a selection shows

    func testAllShowsEverySection() {
        for c in SettingsCategory.allCases {
            XCTAssertTrue(SettingsSelection.all.shows(c))
        }
    }

    func testACategoryShowsOnlyItself() {
        let sel = SettingsSelection.category(.server)
        XCTAssertTrue(sel.shows(.server))
        XCTAssertFalse(sel.shows(.voice))
        XCTAssertFalse(sel.shows(.performance))
    }

    // MARK: - Titles

    /// Sidebar labels and section headers share the same source.
    func testEveryCategoryHasATitleAndASidebarLabel() {
        for c in SettingsCategory.allCases {
            XCTAssertFalse(c.title.isEmpty)
            XCTAssertFalse(c.sidebarLabel.isEmpty)
            XCTAssertFalse(c.icon.isEmpty)
        }
        XCTAssertEqual(SettingsCategory.specDecode.title, "Speculative Decoding")
        XCTAssertEqual(SettingsCategory.specDecode.sidebarLabel, "Speculative Decoding")
    }

    // MARK: - Source audit (class guard)

    /// CLASS GUARD: every settings section must declare a `category:`, never a
    /// raw `title:` string. A section without a category has no sidebar entry —
    /// it would be silently unreachable whenever anything but "All Settings" is
    /// selected, and its title could drift from the sidebar's.
    func testEverySettingsSectionDeclaresACategory() throws {
        let source = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/Views/SettingsView.swift")
        let body = try String(contentsOf: source, encoding: .utf8)

        // Declarations wrap: `SettingsSection(` on one line, `category:` on the
        // next — so look at the call, not a single line.
        let lines = body.split(separator: "\n", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        var offenders: [String] = []
        for (i, l) in lines.enumerated() {
            if l.hasPrefix("//") || l.contains("struct ") { continue }
            guard l.contains("SettingsSection(") else { continue }
            let declaration = lines[i...min(i + 2, lines.count - 1)].joined(separator: " ")
            if !declaration.contains("category:") {
                offenders.append(declaration)
            }
        }
        XCTAssertTrue(offenders.isEmpty, """
            Every SettingsSection must be declared with `category:` so it has a \
            sidebar entry (and one source of truth for its title). Offenders:
            \(offenders.joined(separator: "\n"))
            """)
    }
}
