import XCTest
@testable import MLXCore

/// The picker's languages are the server's (`src/plugins/omnivoice/languages.zig`): a language only one side
/// knows is either missing from the picker or a named 400 on Generate.
final class OmniVoiceLanguagesTests: XCTestCase {
    func testThePickerListsExactlyTheServersLanguages() throws {
        let zig = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("src/plugins/omnivoice/languages.zig")
        let text = try String(contentsOf: zig, encoding: .utf8)
        let row = try NSRegularExpression(pattern: #"\.\{ \.id = "([^"]*)", \.name = "([^"]*)" \}"#)
        let ns = text as NSString
        let server = Set(row.matches(in: text, range: NSRange(location: 0, length: ns.length)).map {
            OmniVoiceLanguages.Language(id: ns.substring(with: $0.range(at: 1)), name: ns.substring(with: $0.range(at: 2)))
        })
        XCTAssertEqual(server.count, 646, "the server's table changed shape")
        XCTAssertEqual(Set(OmniVoiceLanguages.all), server)
        XCTAssertEqual(OmniVoiceLanguages.all.count, server.count, "a language listed twice")
    }
}
