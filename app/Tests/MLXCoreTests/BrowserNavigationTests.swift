import XCTest
import AppKit
@testable import MLXCore

final class BrowserURLResolutionTests: XCTestCase {
    func testTargetsResolveToTheSchemeTheyMean() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try "<html></html>".write(to: dir.appendingPathComponent("index.html"), atomically: true, encoding: .utf8)
        let wd = dir.path
        let cases: [(String, String)] = [
            ("https://example.com", "https://example.com"),
            ("http://example.com/x", "http://example.com/x"),
            ("example.com", "https://example.com"),
            ("localhost:3000", "http://localhost:3000"),
            ("127.0.0.1:8080/app", "http://127.0.0.1:8080/app"),
            ("file:///tmp/a.html", "file:///tmp/a.html"),
            ("/tmp/a.html", "file:///tmp/a.html"),
            ("index.html", "file://\(wd)/index.html"),
            ("./index.html", "file://\(wd)/index.html"),
        ]
        for (input, want) in cases {
            XCTAssertEqual(BrowserManager.resolveURL(input, workingDirectory: wd)?.absoluteString, want, input)
        }
        XCTAssertEqual(BrowserManager.resolveURL("missing.html", workingDirectory: wd)?.absoluteString, "https://missing.html")
        XCTAssertNil(BrowserManager.resolveURL("", workingDirectory: nil))
    }

    /// Loading a `javascript:` URL runs it in the page that is up, so a plain "navigate" could act on a signed-in site.
    func testScriptURLsAreNotNavigable() {
        for raw in ["javascript://%0Avoid(0)", "JavaScript://x%0Avoid(0)", " javascript://x "] {
            XCTAssertNil(BrowserManager.resolveURL(raw, workingDirectory: nil), raw)
        }
    }
}

/// The URL bar reads what the manager publishes: link clicks, back/forward and
/// same-document pushState all have to land there, not only tool navigations.
@MainActor
final class BrowserPublishedStateTests: XCTestCase {
    func testUrlAndTitleFollowEveryNavigationIncludingPushState() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appendingPathComponent("p.html")
        try "<html><head><title>Pushy</title></head><body></body></html>".write(to: file, atomically: true, encoding: .utf8)
        let m = BrowserManager.shared
        _ = try await m.load(file)
        XCTAssertEqual(m.currentURL, file.absoluteString)
        XCTAssertEqual(m.pageTitle, "Pushy")
        _ = try await m.evaluateJS("history.pushState({}, '', '?tab=2'); document.title = 'Pushy 2'; 1")
        // URL and title arrive as separate KVO notifications, in either order.
        for _ in 0..<100 where m.currentURL != file.absoluteString + "?tab=2" || m.pageTitle != "Pushy 2" {
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertEqual(m.currentURL, file.absoluteString + "?tab=2")
        XCTAssertEqual(m.pageTitle, "Pushy 2")
    }

    /// Bar: under confinement or the sandbox, browse reads no local page outside the folder.
    func testAConfinedBrowseReadsLocalPagesOnlyInsideItsFolder() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let root = base.appendingPathComponent("root")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        try "inside-marker".write(to: root.appendingPathComponent("in.txt"), atomically: true, encoding: .utf8)
        let secret = base.appendingPathComponent("secret.txt")
        try "outside-marker".write(to: secret, atomically: true, encoding: .utf8)

        func browse(_ handler: BrowseHandler, _ parameters: [String: String]) async -> String {
            do { return try await handler.execute(parameters: parameters, workingDirectory: root.path) }
            catch { return "Error: \(error.localizedDescription)" }
        }
        let confined = BrowseHandler(confined: true, sandboxEnabled: { false })
        let sandboxed = BrowseHandler(sandboxEnabled: { true })
        for handler in [confined, sandboxed] {
            let inside = await browse(handler, ["url": "in.txt"])
            XCTAssertTrue(inside.contains("inside-marker"), inside)
            for target in [secret.path, secret.absoluteString, "FILE://" + secret.path, "../secret.txt"] {
                let out = await browse(handler, ["url": target])
                XCTAssertFalse(out.contains("outside-marker"), "\(target): \(out)")
            }
        }

        // A page someone else left up is no way in.
        _ = try await BrowserManager.shared.load(secret)
        for action in ["readText", "readHTML", "extractText", "navigate"] {
            let out = await browse(confined, ["action": action])
            XCTAssertTrue(out.contains("outside the workspace"), "\(action): \(out)")
        }

        let attended = await browse(BrowseHandler(sandboxEnabled: { false }), ["url": secret.path])
        XCTAssertTrue(attended.contains("outside-marker"), attended)
    }

    func testLoadReturnsTheNewPagesTitleWhenTheTitleObserverIsLate() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let m = BrowserManager.shared
        m.dropsTitleKVOForTest = true
        defer { m.dropsTitleKVOForTest = false }
        for title in ["First", "Second"] {
            let file = dir.appendingPathComponent("\(title).html")
            try "<html><head><title>\(title)</title></head><body></body></html>".write(to: file, atomically: true, encoding: .utf8)
            _ = try await m.load(file)
            XCTAssertEqual(m.pageTitle, title)
        }
    }
}
