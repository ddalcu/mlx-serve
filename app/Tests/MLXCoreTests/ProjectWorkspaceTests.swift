import Foundation
import XCTest
@testable import MLXCore

final class ProjectWorkspaceTests: XCTestCase {
    func testMissingProjectDoesNotFallBackOrRecreateTheFolder() {
        let parent = FileManager.default.temporaryDirectory
        let missing = parent.appendingPathComponent(UUID().uuidString).path
        XCTAssertThrowsError(try ChatTurnEngine.agentWorkingDirectory(projectRoot: missing, fallback: parent.path)) {
            let notice = ChatErrorNotice.from($0)
            XCTAssertEqual(notice.kind, .generic)
            XCTAssertTrue(notice.detail.contains(missing))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: missing))
    }

    func testProjectReplacedByAnOrdinaryFileCannotStartATurn() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: file, options: .withoutOverwriting)
        defer { try? FileManager.default.removeItem(at: file) }
        XCTAssertThrowsError(try ChatTurnEngine.agentWorkingDirectory(projectRoot: file.path, fallback: nil))
    }

    func testExistingProjectWinsAndAStandaloneChatKeepsItsOwnDefault() throws {
        let root = FileManager.default.temporaryDirectory.path
        let custom = (root as NSString).appendingPathComponent(UUID().uuidString)
        XCTAssertEqual(try ChatTurnEngine.agentWorkingDirectory(projectRoot: root, fallback: custom), root)
        XCTAssertEqual(try ChatTurnEngine.agentWorkingDirectory(projectRoot: nil, fallback: custom), custom)
        XCTAssertNil(try ChatTurnEngine.agentWorkingDirectory(projectRoot: nil, fallback: nil))
    }
}
