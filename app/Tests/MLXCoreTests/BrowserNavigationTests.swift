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

    /// Stop (and the timeouts, which wait the same way) must get the turn back from a
    /// page that never answers.
    func testStopReturnsFromAPageThatNeverAnswers() async throws {
        // A callback that never comes: the deadline answers for it.
        do {
            _ = try await firstResult(within: 0.2, orTimeout: "stuck") {
                await withUnsafeContinuation { (_: UnsafeContinuation<Void, Never>) in }
            }
            XCTFail("returned a result nobody produced")
        } catch {
            XCTAssertEqual(error.localizedDescription, "stuck")
        }

        // Listens and never accepts: the connection opens, no response comes.
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { Darwin.close(fd) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        try withUnsafeMutablePointer(to: &address) {
            try $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                guard Darwin.bind(fd, $0, length) == 0, listen(fd, 4) == 0, getsockname(fd, $0, &length) == 0 else {
                    throw XCTSkip("cannot listen on loopback here")
                }
            }
        }
        let url = "http://127.0.0.1:\(UInt16(bigEndian: address.sin_port))/"
        let turn = Task { try await BrowserManager.shared.navigate(to: url) }
        try await Task.sleep(nanoseconds: 1_000_000_000)
        let stopped = Date()
        turn.cancel()
        let outcome = await turn.result
        XCTAssertLessThan(Date().timeIntervalSince(stopped), 5)
        guard case .failure(let error) = outcome else { return XCTFail("navigated nowhere: \(outcome)") }
        XCTAssertTrue(error is CancellationError, "\(error)")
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
