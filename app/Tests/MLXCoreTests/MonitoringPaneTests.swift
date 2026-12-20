import SwiftUI
import WebKit
import XCTest
@testable import MLXCore

/// The Monitoring mode shows the web console's own Monitoring view, so the app
/// carries no second monitor to keep in step with `app-web/`.
@MainActor
final class MonitoringPaneTests: XCTestCase {

    func testTheMonitorOpensTheConsolesMonitorView() {
        XCTAssertEqual(MonitorConsole.url(baseURL: "http://127.0.0.1:8002")?.absoluteString,
                       "http://127.0.0.1:8002/#monitor")
        XCTAssertEqual(MonitorConsole.url(baseURL: "http://127.0.0.1:8002/")?.absoluteString,
                       "http://127.0.0.1:8002/#monitor")
    }

    func testTheModelGateDoesNotCoverTheMonitor() {
        XCTAssertFalse(ChatWorkspace.gateShouldPresent(gateIsBlocking: true, cancelled: false,
                                                       workspace: .monitoring, welcomePresented: false))
    }

    private func hosted(_ server: ServerManager) -> NSHostingView<some View> {
        let host = NSHostingView(rootView: MonitoringPane().environmentObject(server))
        host.frame = NSRect(x: 0, y: 0, width: 600, height: 400)
        host.layoutSubtreeIfNeeded()
        return host
    }

    private func webView(in view: NSView) -> WKWebView? {
        if let web = view as? WKWebView { return web }
        return view.subviews.lazy.compactMap { self.webView(in: $0) }.first
    }

    private func settle(_ host: NSView) {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        host.layoutSubtreeIfNeeded()
    }

    func testAStoppedServerShowsNoConsole() {
        let server = ServerManager()
        for status in [ServerStatus.stopped, .starting, .error("x")] {
            server.status = status
            XCTAssertNil(webView(in: hosted(server)), "\(status)")
        }
        server.status = .running
        XCTAssertNotNil(webView(in: hosted(server)))
    }

    func testAStrictKeyShowsNoConsoleItCouldNotAuthenticate() {
        let server = ServerManager()
        server.status = .running
        server.loopbackNeedsKey = true
        XCTAssertNil(webView(in: hosted(server)))
    }

    func testARestartOnTheSamePortLoadsAFreshPage() throws {
        let server = ServerManager()
        server.status = .running
        let host = hosted(server)
        let first = try XCTUnwrap(webView(in: host))
        server.status = .starting
        settle(host)
        XCTAssertNil(webView(in: host))
        server.status = .running
        settle(host)
        let second = try XCTUnwrap(webView(in: host))
        XCTAssertFalse(first === second)
    }

    func testAnotherPortOrHostReloadsAndTheConsolesOwnRoutesDoNot() throws {
        let target = try XCTUnwrap(MonitorConsole.url(baseURL: "http://localhost:8002"))
        XCTAssertFalse(MonitorConsole.needsLoad(shown: URL(string: "http://localhost:8002/#chat"), target: target))
        XCTAssertTrue(MonitorConsole.needsLoad(shown: URL(string: "http://localhost:8003/#monitor"), target: target))
        XCTAssertTrue(MonitorConsole.needsLoad(shown: URL(string: "http://127.0.0.1:8002/#monitor"), target: target))
        XCTAssertTrue(MonitorConsole.needsLoad(shown: URL(string: "https://localhost:8002/#monitor"), target: target))
        XCTAssertTrue(MonitorConsole.needsLoad(shown: nil, target: target))
    }
}
