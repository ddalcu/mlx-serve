import XCTest
@testable import MLXCore

/// The bar: a Linux tree whose names differ only in case (ncurses' terminfo aliases) unpacks intact on the guest's volume.
final class CaseSensitiveVolumeTests: XCTestCase {
    private var base: URL!

    override func setUpWithError() throws {
        base = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("csv-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    }

    override func tearDown() {
        CaseSensitiveVolume.detach(base.appendingPathComponent("mnt"))
        try? FileManager.default.removeItem(at: base)
    }

    /// Lay down terminfo's entry and its upper-case alias the way tar does (unlink, then symlink); read the entry back.
    private func aliasKeepsItsTarget(in root: URL) throws -> Bool {
        let fm = FileManager.default
        let entry = root.appendingPathComponent("n/ncr260vt300wpp")
        let alias = root.appendingPathComponent("N/NCR260VT300WPP")
        try fm.createDirectory(at: entry.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("terminfo".utf8).write(to: entry)
        try fm.createDirectory(at: alias.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? fm.removeItem(at: alias)
        try fm.createSymbolicLink(atPath: alias.path, withDestinationPath: "../n/ncr260vt300wpp")
        return (try? Data(contentsOf: entry)) == Data("terminfo".utf8)
    }

    func testACaseAliasKeepsItsTargetOnTheVolume() throws {
        let mountPoint = base.appendingPathComponent("mnt")
        try FileManager.default.createDirectory(at: mountPoint, withIntermediateDirectories: true)
        // Off the main thread with no run loop, as the app provisions: a URL keeps its cached "not case-sensitive".
        let bundle = base.appendingPathComponent("v.sparsebundle")
        var result: Result<URL, Error>!
        let done = expectation(description: "mounted")
        Thread.detachNewThread {
            _ = try? mountPoint.resourceValues(forKeys: [.volumeSupportsCaseSensitiveNamesKey])
            result = Result { try CaseSensitiveVolume.ensureMounted(bundle: bundle, mountPoint: mountPoint) }
            done.fulfill()
        }
        wait(for: [done], timeout: 60)
        let mnt = try result.get()
        XCTAssertTrue(CaseSensitiveVolume.isCaseSensitive(mnt))
        XCTAssertTrue(try aliasKeepsItsTarget(in: mnt))
    }

    func testTheHostDiskLosesTheSameTree() throws {
        try XCTSkipIf(CaseSensitiveVolume.isCaseSensitive(base), "this Mac's disk is case-sensitive")
        XCTAssertFalse(try aliasKeepsItsTarget(in: base))
    }

    func testMountingTwiceReusesTheMountAndDetachUnmounts() throws {
        let bundle = base.appendingPathComponent("v.sparsebundle"), mnt = base.appendingPathComponent("mnt")
        try CaseSensitiveVolume.ensureMounted(bundle: bundle, mountPoint: mnt)
        try Data("kept".utf8).write(to: mnt.appendingPathComponent("f"))
        try CaseSensitiveVolume.ensureMounted(bundle: bundle, mountPoint: mnt)
        XCTAssertEqual(try Data(contentsOf: mnt.appendingPathComponent("f")), Data("kept".utf8))
        CaseSensitiveVolume.detach(mnt)
        XCTAssertFalse(CaseSensitiveVolume.isCaseSensitive(mnt))
        try CaseSensitiveVolume.ensureMounted(bundle: bundle, mountPoint: mnt)
        XCTAssertEqual(try Data(contentsOf: mnt.appendingPathComponent("f")), Data("kept".utf8), "the bundle keeps the guest across mounts")
    }
}
