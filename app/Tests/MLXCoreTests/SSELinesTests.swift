import XCTest
@testable import MLXCore

final class SSELinesTests: XCTestCase {
    /// The server's JSON keeps U+2028, U+2029 and U+0085 raw, and they do not end a stream line.
    func testUnicodeSeparatorsInAChunkSurviveTheStream() async throws {
        let text = "a\u{2028}b\u{2029}c\u{0085}d"
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"\(text)\"}}]}\r\n\r\ndata: [DONE]\n\n"
        let bytes = AsyncStream<UInt8> { continuation in
            for byte in body.utf8 { continuation.yield(byte) }
            continuation.finish()
        }
        let (events, continuation) = AsyncThrowingStream<SSEEvent, Error>.makeStream()
        try await APIClient.consumeChatLines(bytes.sseLines, continuation: continuation)
        continuation.finish()
        var content = ""
        var done = false
        for try await event in events {
            if case .content(let piece) = event { content += piece }
            if case .done = event { done = true }
        }
        XCTAssertEqual(content, text)
        XCTAssertTrue(done, "a CRLF line must end like an LF one")
    }
}
