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
        XCTAssertTrue(ChatWorkspace.monitoring.isMonitoring)
        XCTAssertFalse(ChatWorkspace.conversation.isMonitoring)
    }
}
