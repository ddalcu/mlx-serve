import SwiftUI
import WebKit

enum MonitorConsole {
    /// The console's Monitoring view on this server (`#monitor` is its public route).
    static func url(baseURL: String) -> URL? {
        EndpointsSection.rootURL(baseURL).flatMap { URL(string: $0.absoluteString + "#monitor") }
    }

    /// A page from another scheme, host or port belongs to another server (the same port can come back with TLS
    /// toggled); the console's own routes stay put.
    static func needsLoad(shown: URL?, target: URL) -> Bool {
        shown?.scheme != target.scheme || shown?.host != target.host || shown?.port != target.port
    }
}

/// The web console's Monitoring view inside the chat window.
struct MonitoringPane: View {
    @EnvironmentObject var server: ServerManager

    var body: some View {
        if case .running = server.status, server.loopbackNeedsKey {
            ContentUnavailableView {
                Label(L10n.text("Monitoring needs the API key"), systemImage: "lock")
            } description: {
                Text(L10n.text("With --api-key-strict this pane cannot sign in. Open the web console in a browser and enter the key there."))
            }
        } else if case .running = server.status, let url = MonitorConsole.url(baseURL: server.baseURL) {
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
        // A restart on the same port passes through a status that is not running, which drops this view.
        if MonitorConsole.needsLoad(shown: view.url, target: url) {
            view.load(URLRequest(url: url))
        }
    }
}
