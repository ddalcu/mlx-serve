import XCTest
@testable import MLXCore

/// Who gets to own a bot with an empty allow-list, driven through the bridge's message handler.
@MainActor
final class TelegramPairingTests: XCTestCase {

    /// Answers every Bot API call locally and keeps what the bot said.
    private final class StubTelegram: URLProtocol {
        nonisolated(unsafe) static var sent: [String] = []
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            var body = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                var buffer = [UInt8](repeating: 0, count: 4096)
                while stream.hasBytesAvailable {
                    let n = stream.read(&buffer, maxLength: buffer.count)
                    if n <= 0 { break }
                    body.append(contentsOf: buffer[0..<n])
                }
                stream.close()
            }
            if let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
               let text = json["text"] as? String {
                Self.sent.append(text)
            }
            let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(#"{"ok":true}"#.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }

    private func message(_ chatId: Int64, _ text: String) -> TelegramUpdate {
        TelegramUpdate(updateId: 1, chatId: chatId, text: text, senderName: "x", attachment: nil)
    }

    func testAStrangerCannotAdoptTheBot() async {
        _ = NSApplication.shared   // AppState's launch wiring reads NSApp
        StubTelegram.sent = []
        let app = AppState(startServerAtLaunch: false)
        let saved = app.serverOptions
        defer { app.serverOptions = saved }
        app.serverOptions.telegram = .init()
        let bridge = TelegramBridge(appState: app)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubTelegram.self]
        bridge.session = URLSession(configuration: configuration)

        await bridge.handle(message(666, "hi"), token: "1:x")
        XCTAssertEqual(app.serverOptions.telegram.allowedChatIds, [], "a stranger became the owner: \(StubTelegram.sent)")

        let code = bridge.pairingCode
        await bridge.handle(message(42, code), token: "1:x")
        XCTAssertEqual(app.serverOptions.telegram.allowedChatIds, [42])
        XCTAssertNotEqual(bridge.pairingCode, code, "a spent code must not adopt the next chat")
        XCTAssertEqual(StubTelegram.sent.count, 2, "the code itself is not a prompt: \(StubTelegram.sent)")
    }
}
