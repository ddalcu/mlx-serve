import XCTest
@testable import MLXCore

/// Guards that recursive listFiles prunes heavy/hidden dirs, caps visited entries, and honours cancellation.
final class ListFilesHandlerTests: XCTestCase {

    private func makeRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("listfiles-\(UUID().uuidString)", isDirectory: true)
            .resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        return root
    }

    private func touch(_ url: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("x".utf8).write(to: url)
    }

    func testRecursiveSkipsHiddenAndPrunedDirectories() async throws {
        let root = try makeRoot()
        try touch(root.appendingPathComponent("visible/keep.png"))
        try touch(root.appendingPathComponent(".git/objects/skip.png"))
        try touch(root.appendingPathComponent(".venv3d/lib/skip.png"))
        try touch(root.appendingPathComponent("node_modules/pkg/skip.png"))
        try touch(root.appendingPathComponent("sub/venv/skip.png"))
        try touch(root.appendingPathComponent("sub/build/skip.png"))

        let out = try await ListFilesHandler().execute(
            parameters: ["path": ".", "pattern": "**/*.png", "recursive": "true"],
            workingDirectory: root.path
        )

        XCTAssertTrue(out.contains("visible/keep.png"), out)
        XCTAssertFalse(out.contains(".git"), out)
        XCTAssertFalse(out.contains(".venv3d"), out)
        XCTAssertFalse(out.contains("node_modules"), out)
        XCTAssertFalse(out.contains("sub/venv"), out)
        XCTAssertFalse(out.contains("sub/build"), out)
    }

    func testRecursiveExplicitlyTargetingHiddenDirectoryStillListsIt() async throws {
        let root = try makeRoot()
        try touch(root.appendingPathComponent(".config/nested/item.txt"))

        let out = try await ListFilesHandler().execute(
            parameters: ["path": ".config", "pattern": "**/*.txt", "recursive": "true"],
            workingDirectory: root.path
        )

        XCTAssertTrue(out.contains("nested/item.txt"), out)
    }

    func testRecursiveStopsAtMaxVisitedEntriesAndReportsIt() async throws {
        let root = try makeRoot()
        for i in 0..<40 {
            try touch(root.appendingPathComponent("dir/file_\(i).txt"))
        }

        let handler = ListFilesHandler(maxVisited: 10)
        let emptyOut = try await handler.execute(
            parameters: ["path": ".", "pattern": "**/*.webp", "recursive": "true"],
            workingDirectory: root.path
        )
        XCTAssertTrue(emptyOut.contains("stopped after scanning 10 entries"), emptyOut)

        let hitRoot = try makeRoot()
        for i in 0..<4 {
            try touch(hitRoot.appendingPathComponent("hit_\(i).png"))
        }
        let hitOut = try await ListFilesHandler(maxVisited: 2).execute(
            parameters: ["path": ".", "pattern": "**/*.png", "recursive": "true"],
            workingDirectory: hitRoot.path
        )
        XCTAssertTrue(hitOut.contains("[... stopped after scanning 2 entries"), hitOut)
    }

    func testRecursiveRespectsTaskCancellation() async throws {
        let root = try makeRoot()
        for i in 0..<25 {
            try touch(root.appendingPathComponent("dir/file_\(i).txt"))
        }

        let task = Task {
            try await ListFilesHandler().execute(
                parameters: ["path": ".", "pattern": "**/*.webp", "recursive": "true"],
                workingDirectory: root.path
            )
        }
        task.cancel()

        do {
            _ = try await task.value
            XCTFail("expected CancellationError when task is already cancelled")
        } catch is CancellationError {
            // Expected.
        }
    }
}
