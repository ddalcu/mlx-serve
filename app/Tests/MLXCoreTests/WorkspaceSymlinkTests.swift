import XCTest
@testable import MLXCore

/// A symlink inside the workspace must not be a door out of it for the file tools.
final class WorkspaceSymlinkTests: XCTestCase {
    private var base: URL!
    private var workspace: URL!
    private var outside: URL!

    override func setUpWithError() throws {
        base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        workspace = base.appendingPathComponent("ws")
        outside = base.appendingPathComponent("outside")
        let fm = FileManager.default
        try fm.createDirectory(at: workspace.appendingPathComponent("sub"), withIntermediateDirectories: true)
        try fm.createDirectory(at: outside, withIntermediateDirectories: true)
        try "outside-marker".write(to: outside.appendingPathComponent("secret.txt"), atomically: true, encoding: .utf8)
        try "inside-marker".write(to: workspace.appendingPathComponent("sub/in.txt"), atomically: true, encoding: .utf8)
        try link("absolute", to: outside.path)
        try link("relative", to: "../outside")
        try link("chained", to: "relative")
        try link("dangling", to: outside.appendingPathComponent("new.txt").path)
        try link("loop", to: "loop")
        try link("inner", to: "sub")
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: base)
    }

    private func link(_ name: String, to target: String) throws {
        try FileManager.default.createSymbolicLink(atPath: workspace.appendingPathComponent(name).path,
                                                   withDestinationPath: target)
    }

    private func run(_ tool: any ToolHandler, _ parameters: [String: String], in root: URL? = nil) async -> String {
        do { return try await tool.execute(parameters: parameters, workingDirectory: (root ?? workspace).path) }
        catch { return "Error: \(error.localizedDescription)" }
    }

    func testFileToolsRefuseALinkThatLeavesTheWorkspace() async throws {
        let read = ReadFileHandler(readableRoots: [])
        for path in ["absolute/secret.txt", "relative/secret.txt", "chained/secret.txt",
                     workspace.path + "/absolute/secret.txt", "loop"] {
            let out = await run(read, ["path": path])
            XCTAssertTrue(out.hasPrefix("Error"), "read \(path): \(out)")
            XCTAssertFalse(out.contains("outside-marker"), "read \(path): \(out)")
        }
        for path in ["absolute/planted.txt", "chained/deep/planted.txt", "dangling"] {
            for append in ["false", "true"] {
                _ = await run(WriteFileHandler(), ["path": path, "content": "planted", "append": append])
            }
        }
        _ = await run(EditFileHandler(), ["path": "absolute/secret.txt", "find": "outside", "replace": "edited"])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: outside.path), ["secret.txt"])
        XCTAssertEqual(try String(contentsOf: outside.appendingPathComponent("secret.txt"), encoding: .utf8), "outside-marker")

        let searched = await run(SearchFilesHandler(), ["path": "absolute", "pattern": "marker"])
        XCTAssertFalse(searched.contains("outside-marker"), searched)
        let listed = await run(ListFilesHandler(), ["path": "relative"])
        XCTAssertFalse(listed.contains("secret.txt"), listed)
    }

    func testLinksThatStayInsideStillWork() async throws {
        let inner = await run(ReadFileHandler(), ["path": "inner/in.txt"])
        XCTAssertTrue(inner.contains("inside-marker"), inner)

        // The workspace itself may be reached through a link.
        let alias = base.appendingPathComponent("alias")
        try FileManager.default.createSymbolicLink(atPath: alias.path, withDestinationPath: workspace.path)
        for path in ["sub/in.txt", workspace.path + "/sub/in.txt", "inner/in.txt"] {
            let out = await run(ReadFileHandler(), ["path": path], in: alias)
            XCTAssertTrue(out.contains("inside-marker"), "\(path): \(out)")
        }
        let written = await run(WriteFileHandler(), ["path": "inner/new/made.txt", "content": "x"], in: alias)
        XCTAssertFalse(written.hasPrefix("Error"), written)

        // A skill folder the user linked into the skills root stays readable.
        let skills = base.appendingPathComponent("skills")
        try FileManager.default.createDirectory(at: skills, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: skills.appendingPathComponent("mine").path,
                                                   withDestinationPath: outside.path)
        let skill = await run(ReadFileHandler(readableRoots: [skills.path]),
                              ["path": skills.path + "/mine/secret.txt"])
        XCTAssertTrue(skill.contains("outside-marker"), skill)
    }
}
