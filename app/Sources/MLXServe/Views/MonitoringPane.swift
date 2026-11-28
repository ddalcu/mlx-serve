import SwiftUI
import WebKit

enum MonitorConsole {
    /// The console's Monitoring view on this server (`#monitor` is its public route).
    static func url(baseURL: String) -> URL? {
        EndpointsSection.rootURL(baseURL).flatMap { URL(string: $0.absoluteString + "#monitor") }
    }
}

/// The web console's Monitoring view inside the chat window.
struct MonitoringPane: View {
    @EnvironmentObject var server: ServerManager

    var body: some View {
        if case .running = server.status, let url = MonitorConsole.url(baseURL: server.baseURL) {
            ConsoleWebView(url: url)
        } else {
            ContentUnavailableView {
                Label(L10n.text("Server is not running"), systemImage: "chart.xyaxis.line")
            } description: {
                Text(L10n.text("Start the server to see its live metrics."))
            }
        }
    }
}

private struct ConsoleWebView: NSViewRepresentable {
    let url: URL

    func makeNSView(context: Context) -> WKWebView {
        let view = WKWebView()
        view.load(URLRequest(url: url))
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        // A restart on another port is a new server; the console's own links stay put.
        if view.url?.host != url.host || view.url?.port != url.port {
            view.load(URLRequest(url: url))
        }
    }
}
